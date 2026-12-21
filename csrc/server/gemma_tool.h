#pragma once
// Included by tool_parse.h after ParsedToolCall.
namespace pdx::server {

// Gemma native calls use bare keys and a distinct string delimiter. Convert
// structurally, since punctuation, newlines and JSON quotes are legal data.
class GemmaCall {
    static constexpr View delim = R"(<|"|>)";
    View s;
    std::string args;

    void space() {
        auto i = s.find_first_not_of(" \r\n\t");
        s.remove_prefix(i == View::npos ? s.size() : i);
    }
    bool eat(View v) {
        space();
        if (!s.starts_with(v))
            return false;
        s.remove_prefix(v.size());
        return true;
    }
    bool string() {
        if (eat(delim)) {
            size_t n = s.find(delim);
            demand(n != View::npos, "unterminated Gemma string");
            quote(args, s.substr(0, n));
            s.remove_prefix(n + delim.size());
            return true;
        }
        if (!s.starts_with('"'))
            return false;
        // Accept a conventional quoted JSON string too. The final JSON
        // validation checks its escapes and Unicode surrogate pairing.
        for (size_t n = 1; n < s.size(); ++n) {
            if (s[n] == '\\')
                ++n;
            else if (s[n] == '"') {
                args += s.substr(0, n + 1);
                s.remove_prefix(n + 1);
                return true;
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }
    void value(unsigned depth) {
        demand(depth <= 48, "Gemma call nesting");
        space();
        bool obj = s.starts_with('{');
        if (obj || s.starts_with('[')) {
            args += s.front();
            s.remove_prefix(1);
            View end = obj ? "}" : "]";
            if (!eat(end)) {
                for (;;) {
                    if (obj) {
                        if (!string()) {
                            size_t n = s.find_first_of(":{},[]");
                            demand(n != View::npos && s[n] == ':', "missing key");
                            auto k = trim(s.substr(0, n));
                            demand(!k.empty(), "empty key");
                            quote(args, k);
                            s.remove_prefix(n);
                        }
                        demand(eat(":"), "missing colon");
                        args += ':';
                    }
                    value(depth + 1);
                    if (eat(end))
                        break;
                    demand(eat(","), "missing comma");
                    args += ',';
                }
            }
            args += end;
        } else if (!string()) {
            size_t n = s.find_first_of(" \t\r\n,]}");
            demand(n && n != View::npos, "missing literal");
            args += s.substr(0, n);
            s.remove_prefix(n);
        }
    }

  public:
    explicit GemmaCall(View raw) : s(raw) {}
    bool parse(uint64_t turn, int idx, ParsedToolCall &out) {
        try {
            if (!eat("call:"))
                return false;
            auto brace = s.find('{');
            if (brace == View::npos)
                return false;
            auto name = trim(s.substr(0, brace));
            if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRS"
                                                       "TUVWXYZ0123456789_.-") != View::npos)
                return false;
            s.remove_prefix(brace);
            value(0);
            space();
            if (!s.empty())
                return false;
            std::string check(args);
            Json json(4096);
            json.parse(check.data(), check.size());
            out = {"call_" + std::to_string(turn) + "_" + std::to_string(idx), std::string(name),
                   std::move(args)};
            return true;
        } catch (const std::runtime_error &) {
            return false;
        }
    }
};

class GemmaOutput {
    bool reasoning, header = false, capture = false;
    std::string prefix, call;

  public:
    explicit GemmaOutput(bool prompt_in_thought = false) : reasoning(prompt_in_thought) {}
    enum class Kind { Text, Reasoning, Control, Tool, Stop };
    std::string text;
    Kind push(int id, View piece, uint64_t turn, int idx, ParsedToolCall &out) {
        text.clear();
        if (id == 1 || id == 106 || id == 50)
            return Kind::Stop;
        if (capture) {
            if (id != 49) {
                demand(call.size() + piece.size() <= max_input_bytes, "Gemma call too large");
                call += piece;
                return Kind::Control;
            }
            capture = false;
            if (GemmaCall(call).parse(turn, idx, out))
                return Kind::Tool;
            text = "<|tool_call>" + call + "<tool_call|>";
            return Kind::Text;
        }
        if (id == 48 || id == 100 || id == 101) {
            prefix.clear();
            header = reasoning = id == 100;
            capture = id == 48;
            if (capture)
                call.clear();
            return Kind::Control;
        }
        if (header) {
            constexpr View marker = "thought\n";
            prefix += piece;
            if (prefix.size() < marker.size() && marker.starts_with(prefix))
                return Kind::Control;
            if (prefix.starts_with(marker))
                prefix.erase(0, marker.size());
            header = false;
            text.swap(prefix);
            if (text.empty())
                return Kind::Control;
        } else {
            text = piece;
        }
        return reasoning ? Kind::Reasoning : Kind::Text;
    }
};

} // namespace pdx::server
