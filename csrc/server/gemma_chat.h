#pragma once
#include "json.h"
#include <algorithm>

namespace pdx::server::gemma4_detail {
constexpr View delim = R"(<|"|>)";

inline void literal(std::string &out, View v) {
    out += delim;
    out += v;
    out += delim;
}

inline View field(const Json &j, int i, View key) {
    int n = j.field(i, key);
    return n < 0 || j[n].type == 'n' ? View{} : j.str(n);
}

inline bool nonempty(const Json &j, int i, char type) {
    if (i < 0 || j[i].type == 'n')
        return false;
    demand(j[i].type == type, "invalid Gemma chat field");
    return j[i].end > i + 1;
}

// Jinja dictsort is stable and case insensitive for ASCII schema keys.
inline std::vector<int> keys(const Json &j, int i) {
    std::vector<int> order;
    for (int n = i + 1; n < j[i].end; n = j[n].end)
        order.push_back(n);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        auto x = j[a].key, y = j[b].key;
        return std::lexicographical_compare(
            x.begin(), x.end(), y.begin(), y.end(), [](unsigned char a, unsigned char b) {
                auto lower = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
                return lower(a) < lower(b);
            });
    });
    return order;
}

inline void argument(const Json &j, int i, std::string &out, bool escape_keys = false) {
    if (i < 0) {
        out += "null";
        return;
    }
    auto &node = j[i];
    if (node.type == '{') {
        out += '{';
        for (int n : keys(j, i)) {
            if (out.back() != '{')
                out += ',';
            if (escape_keys)
                literal(out, j[n].key);
            else
                out += j[n].key;
            out += ':';
            argument(j, n, out, escape_keys);
        }
        out += '}';
    } else if (node.type == '[') {
        out += '[';
        for (int n = i + 1; n < node.end; n = j[n].end) {
            if (n != i + 1)
                out += ',';
            argument(j, n, out, escape_keys);
        }
        out += ']';
    } else if (node.type == '"') {
        literal(out, node.text);
    } else {
        out += node.text;
    }
}

// Preserve the post-PR35 field order on canonical declarations. Extend the
// schema at its original nesting level for constraints omitted by the Jinja
// template, e.g. minimum, maximum, default, enum on non-strings and anyOf.
enum class Schema { Root, Property, Items };

inline void schema(const Json &j, int i, std::string &out, Schema kind) {
    if (j[i].type != '{')
        return argument(j, i, out, true);
    auto order = keys(j, i);
    if (kind != Schema::Items) {
        auto rank = [](View k) {
            if (k == "description")
                return 0;
            if (k == "enum")
                return 1;
            if (k == "items")
                return 2;
            if (k == "nullable")
                return 3;
            if (k == "properties")
                return 4;
            if (k == "required")
                return 5;
            if (k == "type")
                return 7;
            return 6;
        };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return rank(j[a].key) < rank(j[b].key); });
    }
    auto type = [&](View s) {
        out += delim;
        for (char c : s)
            out += char(c >= 'a' && c <= 'z' ? c - 32 : c);
        out += delim;
    };
    out += '{';
    bool first = true;
    auto start = [&](View key) {
        if (!first)
            out += ',';
        first = false;
        out += key;
        out += ':';
    };
    for (int n : order) {
        auto k = j[n].key;
        if (kind != Schema::Items &&
            ((k == "description" && j[n].text.empty()) || (k == "required" && j[n].end == n + 1) ||
             (k == "properties" && kind == Schema::Root && j[n].end == n + 1)))
            continue;
        if (k == "type" && kind == Schema::Property && j[n].text == "object" &&
            j.field(i, "properties") < 0) {
            start("properties");
            out += "{}";
        }
        start(k);
        if (k == "type" && j[n].type == '"')
            type(j[n].text);
        else if (k == "type" && j[n].type == '[') {
            out += '[';
            for (int p = n + 1; p < j[n].end; p = j[p].end) {
                if (p != n + 1)
                    out += ',';
                type(j.str(p));
            }
            out += ']';
        } else if (k == "properties" && j[n].type == '{') {
            out += '{';
            for (int p : keys(j, n)) {
                if (out.back() != '{')
                    out += ',';
                out += j[p].key;
                out += ':';
                schema(j, p, out, Schema::Property);
            }
            out += '}';
        } else if (k == "items" || k == "additionalProperties") {
            schema(j, n, out, Schema::Items);
        } else if ((k == "anyOf" || k == "oneOf" || k == "allOf") && j[n].type == '[') {
            out += '[';
            for (int p = n + 1; p < j[n].end; p = j[p].end) {
                if (p != n + 1)
                    out += ',';
                schema(j, p, out, Schema::Property);
            }
            out += ']';
        } else
            argument(j, n, out, true);
    }
    out += '}';
}

inline void declaration(const Json &j, int tool, std::string &out) {
    int f = j.field(tool, "function");
    if (f < 0)
        f = tool;
    out += "<|tool>declaration:";
    out += j.str(j.field(f, "name"));
    out += "{description:";
    literal(out, field(j, f, "description"));
    for (View k : {"parameters", "response"}) {
        int p = j.field(f, k);
        if (!nonempty(j, p, '{'))
            continue;
        out += ',';
        out += k;
        out += ':';
        schema(j, p, out, Schema::Root);
    }
    out += "}<tool|>";
}

inline void tool_call(const Json &j, int call, std::string &out, std::string &buf) {
    int f = j.field(call, "function");
    out += "<|tool_call>call:";
    out += j.str(j.field(f, "name"));
    int a = j.field(f, "arguments");
    if (a < 0 || j[a].type == 'n')
        out += "{}";
    else if (j[a].type == '"') {
        // OpenAI transmits arguments as a JSON string. Upstream Jinja
        // requires that the caller deserialize this to a mapping first.
        buf = j.str(a);
        Json args(4096);
        args.parse(buf.data(), buf.size());
        demand(args[0].type == '{', "Gemma tool arguments must be an object");
        argument(args, 0, out);
    } else {
        demand(j[a].type == '{', "Gemma tool arguments must be an object");
        argument(j, a, out);
    }
    out += "<tool_call|>";
}

inline View marker(View type) {
    if (type == "image" || type == "image_url")
        return "<|image|>";
    if (type == "audio" || type == "input_audio")
        return "<|audio|>";
    demand(type == "text", "unsupported Gemma content part");
    return {};
}

inline void tool_response(const Json &j, View name, int body, std::string &out, bool openai) {
    out += "<|tool_response>response:";
    out += name.empty() ? View("unknown") : name;
    bool parts = openai && body >= 0 && j[body].type == '[';
    if (body >= 0 && j[body].type == '{')
        argument(j, body, out);
    else {
        out += "{value:";
        if (parts) {
            out += delim;
            for (int n = body + 1; n < j[body].end; n = j[n].end)
                if (field(j, n, "type") == "text")
                    out += field(j, n, "text");
            out += delim;
        } else
            argument(j, body, out);
        out += '}';
    }
    out += "<tool_response|>";
    if (parts)
        for (View group : {"<|image|>", "<|audio|>"})
            for (int n = body + 1; n < j[body].end; n = j[n].end)
                if (marker(field(j, n, "type")) == group)
                    out += group;
}

inline void content(const Json &j, int i, bool model, std::string &out, std::string &buf) {
    auto text = [&](View s) {
        if (!model) {
            out += trim(s);
            return;
        }
        buf.clear();
        while (!s.empty()) {
            auto close = s.find("<channel|>");
            auto part = s.substr(0, close);
            buf += part.substr(0, part.find("<|channel>"));
            if (close == View::npos)
                break;
            s.remove_prefix(close + View("<channel|>").size());
        }
        out += trim(buf);
    };
    if (i < 0 || j[i].type == 'n')
        return;
    if (j[i].type == '"')
        return text(j.str(i));
    demand(j[i].type == '[', "invalid Gemma message");
    // Processor contract: stable partition by modality, never by media URL.
    for (View group : {"<|image|>", "", "<|audio|>"})
        for (int n = i + 1; n < j[i].end; n = j[n].end) {
            auto m = marker(field(j, n, "type"));
            if (m != group)
                continue;
            if (m.empty())
                text(j.str(j.field(n, "text")));
            else
                out += m;
        }
}

inline bool think(const Json &j) {
    int opts = j.field(0, "chat_template_kwargs");
    auto option = [&](View key) {
        int n = j.field(0, key);
        return n < 0 || j[n].type == 'n' ? j.field(opts, key) : n;
    };
    int re = option("reasoning_effort"), et = option("enable_thinking");
    bool enable = false, has_effort = re >= 0 && j[re].type != 'n';
    if (has_effort) {
        auto v = j.str(re);
        enable = v == "minimal" || v == "low" || v == "medium" || v == "high" || v == "xhigh" || v == "max";
        demand(enable || v == "none" || v == "off", "unexpected Gemma reasoning effort");
    }
    if (et >= 0 && j[et].type != 'n') {
        bool flag = j.boolean(et, false);
        demand(!has_effort || enable == flag, "conflicting Gemma thinking settings");
        enable = flag;
    }
    return enable;
}
} // namespace pdx::server::gemma4_detail

namespace pdx::server {
// Google Gemma 4 canonical template, 2026-07-09 (post PR #35).
inline void render_chat_gemma4(const Json &j, int messages, bool &thinking, std::string &prompt,
                               std::string &buffer, bool /*openai_wire*/ = false) {
    using namespace gemma4_detail;
    demand(nonempty(j, messages, '['), "messages must be a nonempty array");
    auto role = [&](int m) { return j.str(j.field(m, "role")); };
    int first = messages + 1, end = j[messages].end;
    int tools = j.field(0, "tools"), choice = j.field(0, "tool_choice");
    bool use_tools =
        nonempty(j, tools, '[') && !(choice >= 0 && j[choice].type == '"' && j[choice].text == "none");
    bool system = role(first) == "system" || role(first) == "developer";
    thinking = think(j);
    prompt = "<bos>";
    if (system || use_tools || thinking) {
        prompt += "<|turn>system\n";
        if (thinking)
            prompt += "<|think|>\n";
        if (system) {
            int c = j.field(first, "content");
            if (c >= 0 && j[c].type == '[') {
                for (int n = c + 1; n < j[c].end; n = j[n].end) {
                    prompt += trim(j.str(j.field(n, "text")));
                    prompt += ' ';
                }
            } else
                prompt += trim(j.str(c));
            first = j[first].end;
        }
        if (use_tools)
            for (int t = tools + 1; t < j[tools].end; t = j[t].end)
                declaration(j, t, prompt);
        prompt += "<turn|>\n";
    }
    int last_user = -1;
    for (int m = first; m < end; m = j[m].end)
        if (role(m) == "user")
            last_user = m;
    bool prev_model = false, calls = false, responses = false;
    for (int m = first; m < end; m = j[m].end) {
        auto r = role(m);
        if (r == "tool")
            continue;
        bool model = r == "assistant";
        demand(model || r == "user" || r == "system" || r == "developer", "unsupported Gemma message role");
        if (!model || !prev_model) {
            prompt += "<|turn>";
            prompt += model ? View("model") : r;
            prompt += '\n';
        }
        int tc = j.field(m, "tool_calls"), tr = j.field(m, "tool_responses");
        calls = nonempty(j, tc, '[');
        responses = nonempty(j, tr, '[');
        // Match preserve_thinking=true: retain the current turn and prior
        // assistant tool calls, but never replay older answer-only traces.
        if (model && (m > last_user || calls)) {
            View reasoning = field(j, m, "reasoning");
            if (reasoning.empty())
                reasoning = field(j, m, "reasoning_content");
            if (!reasoning.empty()) {
                prompt += "<|channel>thought\n";
                prompt += reasoning;
                prompt += "\n<channel|>";
            }
        }
        if (calls)
            for (int t = tc + 1; t < j[tc].end; t = j[t].end)
                tool_call(j, t, prompt, buffer);
        int next = j[m].end;
        while (next < end && role(next) == "tool")
            next = j[next].end;
        if (responses) {
            for (int t = tr + 1; t < j[tr].end; t = j[t].end)
                tool_response(j, field(j, t, "name"), j.field(t, "response"), prompt, false);
        } else if (calls) {
            for (int f = j[m].end; f < next; f = j[f].end) {
                auto name = field(j, f, "name"), id = field(j, f, "tool_call_id");
                for (int t = tc + 1; t < j[tc].end; t = j[t].end)
                    if (field(j, t, "id") == id)
                        name = field(j, j.field(t, "function"), "name");
                tool_response(j, name, j.field(f, "content"), prompt, true);
                responses = true;
            }
        }
        size_t start = prompt.size();
        content(j, j.field(m, "content"), model, prompt, buffer);
        bool continuation = model && next < end && role(next) == "assistant" && (!calls || responses);
        if (calls && !responses)
            prompt += "<|tool_response>";
        else if (!continuation && !(responses && start == prompt.size() && next == end))
            prompt += "<turn|>\n";
        prev_model = model;
    }
    if (!calls && !responses) {
        prompt += "<|turn>model\n";
        if (!thinking)
            prompt += "<|channel>thought\n<channel|>";
    } else if (responses && thinking)
        prompt += "<|channel>thought\n";
}
} // namespace pdx::server
