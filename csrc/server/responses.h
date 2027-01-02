#pragma once
#include "tool_parse.h"
#include <algorithm>
#include <array>
#include <cstring>

namespace pdx::server {

// Only the inference worker accesses the store, including DELETE. Compact on
// eviction so a single large request can use all remaining history space.
class ResponseStore {
    struct Entry {
        char id[64]{};
        size_t begin = 0, length = 0;
    };
    std::array<Entry, 16> slots{};
    size_t count = 0, used = 0;
    std::array<char, (4u << 20) - sizeof(slots) - 2 * sizeof(size_t)> bytes{};

    void remove(size_t i) {
        const auto e = slots[i];
        std::memmove(bytes.data() + e.begin, bytes.data() + e.begin + e.length, used - e.begin - e.length);
        used -= e.length;
        std::memset(bytes.data() + used, 0, e.length);
        for (++i; i < count; ++i) {
            slots[i - 1] = slots[i];
            slots[i - 1].begin -= e.length;
        }
        slots[--count] = {};
    }

  public:
    View get(View id) const {
        for (size_t i = 0; i < count; ++i)
            if (id == slots[i].id)
                return {bytes.data() + slots[i].begin, slots[i].length};
        return {};
    }
    bool erase(View id) {
        for (size_t i = 0; i < count; ++i)
            if (id == slots[i].id) {
                remove(i);
                return true;
            }
        return false;
    }
    bool put(View id, View history) {
        if (id.empty() || id.size() >= sizeof(Entry::id) || id.find('\0') != View::npos || history.empty() ||
            history.size() > bytes.size())
            return false;
        erase(id);
        while (count == slots.size() || used + history.size() > bytes.size())
            remove(0);
        auto &e = slots[count++];
        std::memcpy(e.id, id.data(), id.size());
        e.begin = used;
        e.length = history.size();
        std::memcpy(bytes.data() + used, history.data(), history.size());
        used += history.size();
        return true;
    }
};
static_assert(sizeof(ResponseStore) <= (4u << 20));

namespace wire {
inline View field(const Json &j, int i, View name, View fallback = {}) {
    int p = j.field(i, name);
    return p < 0 || j[p].type == 'n' ? fallback : j.str(p);
}
inline void property(std::string &out, View key, const Json &j, int node) {
    if (out.back() != '{')
        out += ',';
    quote(out, key);
    out += ':';
    compact_json(j, node, out);
}
inline View part_type(const Json &j, int p) {
    if (j[p].type == '"')
        return "text";
    demand(j[p].type == '{', "invalid content part");
    return field(j, p, "type", "text");
}
inline bool is_text(View t) { return t == "text" || t == "input_text" || t == "output_text"; }
inline View text(const Json &j, int p) {
    if (j[p].type == '"')
        return j.str(p);
    int v = j.field(p, "text");
    return j.str(v < 0 ? j.field(p, "content") : v);
}
inline void parts(const Json &j, int i, std::string &out, bool tool) {
    demand(i >= 0, "missing message content");
    if (j[i].type == '"') {
        quote(out, j.str(i));
        return;
    }
    demand(j[i].type == '[', "expected string or content array");
    if (tool) {
        bool only_text = true;
        for (int p = i + 1; p < j[i].end; p = j[p].end)
            only_text &= is_text(part_type(j, p));
        if (only_text) {
            std::string joined;
            for (int p = i + 1; p < j[i].end; p = j[p].end)
                joined += text(j, p);
            quote(out, joined);
            return;
        }
    }
    out += '[';
    for (int p = i + 1; p < j[i].end; p = j[p].end) {
        if (p != i + 1)
            out += ',';
        View type = part_type(j, p);
        if (is_text(type)) {
            out += R"({"type":"text","text":)";
            quote(out, text(j, p));
            out += '}';
        } else if (type == "input_image") {
            out += R"({"type":"image_url","image_url":{"url":)";
            quote(out, j.str(j.field(p, "image_url")));
            for (View k : {"detail", "visual_token_budget"}) {
                int n = j.field(p, k);
                if (n >= 0)
                    property(out, k, j, n);
            }
            out += "}}";
        } else {
            demand(type == "image_url" || type == "image" || type == "input_audio", "unsupported content part");
            compact_json(j, p, out);
        }
    }
    out += ']';
}

inline void call(std::string &s, View id, View name, View args) {
    demand(!name.empty() && !id.empty(), "missing function name or call_id");
    s += R"({"id":)";
    quote(s, id);
    s += R"(,"type":"function","function":{"name":)";
    quote(s, name);
    s += R"(,"arguments":)";
    quote(s, args);
    s += "}}";
}

inline void tools(const Json &j, int t, std::string &s) {
    demand(j[t].type == '[', "tools must be an array");
    s += '[';
    for (int f = t + 1; f < j[t].end; f = j[f].end) {
        const auto kind = field(j, f, "type", "function");
        // Codex exec advertises its interactive-only prompt even with
        // request_user_input disabled. Never offer it as a local function.
        if (kind == "namespace" && field(j, f, "name") == "message_user") {
            const int a = j.field(f, "tools");
            if (a >= 0 && j[a].type == '[' && a + 1 < j[a].end && j[a + 1].end == j[a].end &&
                field(j, a + 1, "type") == "function" && field(j, a + 1, "name") == "request_user_input")
                continue;
        }
        demand(kind == "function", "expected a function tool");
        int fn = j.field(f, "function");
        if (!field(j, fn < 0 ? f : fn, "name").size())
            throw std::runtime_error("expected tool name");
        if (s.back() != '[')
            s += ',';
        if (fn >= 0)
            compact_json(j, f, s);
        else {
            s += R"({"type":"function","function":{)";
            for (int p = f + 1; p < j[f].end; p = j[p].end)
                if (j[p].key != "type")
                    property(s, j[p].key, j, p);
            s += "}}";
        }
    }
    s += ']';
}

// Chat only needs a rewrite for array-shaped tool results. Mixed media
// stays in the array so the normal multimodal admission checks still apply.
inline bool normalize_chat(const Json &j, std::string &s) {
    int m = j.field(0, "messages");
    demand(m >= 0 && j[m].type == '[', "messages must be an array");
    auto rewrite = [&](int n) {
        int c = j.field(n, "content");
        return field(j, n, "role") == "tool" && c >= 0 && j[c].type == '[';
    };
    int first = m + 1;
    while (first < j[m].end && !rewrite(first))
        first = j[first].end;
    if (first >= j[m].end)
        return false;
    s = "{";
    for (int i = 1; i < j[0].end; i = j[i].end)
        if (i != m)
            property(s, j[i].key, j, i);
    if (s.size() > 1)
        s += ',';
    s += R"("messages":[)";
    for (int n = m + 1; n < j[m].end; n = j[n].end) {
        if (n != m + 1)
            s += ',';
        if (!rewrite(n)) {
            compact_json(j, n, s);
            continue;
        }
        s += R"({"content":)";
        parts(j, j.field(n, "content"), s, true);
        for (int k = n + 1; k < j[n].end; k = j[k].end)
            if (j[k].key != "content")
                property(s, j[k].key, j, k);
        s += '}';
    }
    s += "]}";
    return true;
}
} // namespace wire

// Recorded offsets delimit the normalized input *before* in-place JSON
// unescaping. Instructions are scoped to this response, not inherited.
struct HistoryRange {
    size_t start = 0, length = 0;
};
inline HistoryRange normalize_responses(const Json &j, ResponseStore &store, std::string &out) {
    demand(j[0].type == '{', "expected object");
    out = "{";
    for (View k : {"model", "store", "stream", "temperature", "top_p", "top_k", "seed", "tool_choice",
                   "parallel_tool_calls", "metadata", "speculative_k", "speculative_mode", "presence_penalty",
                   "frequency_penalty", "previous_response_id", "reasoning", "text", "instructions",
                   "max_output_tokens"}) {
        int v = j.field(0, k);
        if (v >= 0 && j[v].type != 'n')
            wire::property(out, k, j, v);
    }
    int maximum = j.field(0, "max_output_tokens");
    if (maximum >= 0 && j[maximum].type != 'n')
        wire::property(out, "max_tokens", j, maximum);
    auto effort = j.field(j.field(0, "reasoning"), "effort");
    if (effort < 0)
        effort = j.field(0, "reasoning_effort");
    if (effort >= 0 && j[effort].type != 'n')
        wire::property(out, "reasoning_effort", j, effort);
    int tools = j.field(0, "tools"), choice = j.field(0, "tool_choice");
    if (tools >= 0 && j[tools].type != 'n' &&
        !(choice >= 0 && j[choice].type == '"' && j[choice].text == "none")) {
        if (out.size() > 1)
            out += ',';
        out += R"("tools":)";
        wire::tools(j, tools, out);
    }
    if (out.size() > 1)
        out += ',';
    out += R"("messages":[)";
    int format = j.field(j.field(0, "text"), "format");
    auto type = wire::field(j, format, "type", "text");
    demand(type == "text" || type == "json_object" || type == "json_schema", "unsupported text format");
    auto instructions = wire::field(j, 0, "instructions");
    std::string extra;
    if (type == "json_object")
        extra = "Respond with a JSON object.";
    if (type == "json_schema") {
        int schema = j.field(format, "schema");
        demand(schema >= 0 && j[schema].type == '{', "missing JSON schema");
        extra = "Respond with JSON matching this schema: ";
        compact_json(j, schema, extra);
    }
    if (choice >= 0 && j[choice].type == '{') {
        auto name = wire::field(j, choice, "name", wire::field(j, j.field(choice, "function"), "name"));
        demand(!name.empty(), "invalid tool_choice");
        extra += "\nCall only the function ";
        extra += name;
        extra += '.';
    } else if (choice >= 0 && j[choice].type == '"') {
        View v = j.str(choice);
        demand(v == "auto" || v == "none" || v == "required", "invalid tool_choice");
        if (v == "required")
            extra += "\nCall a function.";
    }
    if (!instructions.empty() || !extra.empty()) {
        out += R"({"role":"system","content":)";
        quote(out, extra.empty() ? instructions : View(std::string(instructions) + "\n" + extra));
        out += "},";
    }
    size_t start = out.size();
    int prev = j.field(0, "previous_response_id");
    if (prev >= 0 && j[prev].type != 'n') {
        auto past = store.get(j.str(prev));
        demand(!past.empty(), "previous_response_not_found");
        out += past;
    }
    auto comma = [&]() {
        if (out.size() != start)
            out += ',';
    };
    int input = j.field(0, "input");
    demand(input >= 0, "missing input");
    if (j[input].type == '"') {
        comma();
        out += R"({"role":"user","content":)";
        quote(out, j.str(input));
        out += '}';
    } else {
        demand(j[input].type == '[', "invalid input");
        std::string thought;
        for (int i = input + 1; i < j[input].end; i = j[i].end) {
            demand(j[i].type == '{', "invalid input item");
            auto kind = wire::field(j, i, "type", "message");
            if (kind == "reasoning") {
                int summary = j.field(i, "summary");
                if (summary >= 0 && j[summary].type == '[')
                    for (int p = summary + 1; p < j[summary].end; p = j[p].end)
                        thought += wire::text(j, p);
                continue;
            }
            comma();
            if (kind == "function_call_output") {
                out += R"({"role":"tool","tool_call_id":)";
                quote(out, j.str(j.field(i, "call_id")));
                out += R"(,"content":)";
                wire::parts(j, j.field(i, "output"), out, true);
            } else {
                bool fn = kind == "function_call";
                demand(fn || kind == "message", "unsupported input item");
                auto role = fn ? View("assistant") : j.str(j.field(i, "role"));
                demand(role == "assistant" || role == "user" || role == "system" || role == "developer",
                       "invalid role");
                out += R"({"role":)";
                quote(out, role);
                if (role == "assistant") {
                    if (thought.empty())
                        thought = wire::field(j, i, "reasoning_content");
                    if (!thought.empty()) {
                        out += R"(,"reasoning_content":)";
                        quote(out, thought);
                    }
                }
                thought.clear();
                if (fn) {
                    out += R"(,"content":"","tool_calls":[)";
                    for (;;) {
                        wire::call(out, j.str(j.field(i, "call_id")), j.str(j.field(i, "name")),
                                   j.str(j.field(i, "arguments")));
                        int next = j[i].end;
                        if (next >= j[input].end || wire::field(j, next, "type") != "function_call")
                            break;
                        i = next;
                        out += ',';
                    }
                    out += ']';
                } else {
                    out += R"(,"content":)";
                    wire::parts(j, j.field(i, "content"), out, false);
                }
            }
            out += '}';
        }
    }
    demand(out.size() > start, "empty input");
    HistoryRange r{start, out.size() - start};
    out += "]}";
    return r;
}
} // namespace pdx::server
