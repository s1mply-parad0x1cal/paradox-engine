#pragma once
#include "responses.h"
#include <ctime>
#include <sys/random.h>

namespace pdx::server {

// One writer per decoder. Both JSON and SSE use the same ordered output
// items. A switch of channels finishes the current item before opening another.
class ResponseEvents {
    using Write = bool (*)(int, View);
    Write send;
    int fd = -1;
    bool stream = false;
    int index = 0, sequence = 0;
    std::string rid, item_id, model, options, output, part, item, text, frame;
    enum class Channel { None, Reasoning, Text } channel = Channel::None;
    std::time_t created = 0;

    void start(View type) {
        frame = "event: ";
        frame += type;
        frame += "\ndata: {\"type\":";
        quote(frame, type);
        frame += R"(,"sequence_number":)";
        frame += std::to_string(sequence++);
    }
    bool emit() {
        frame += "}\n\n";
        return send(fd, frame);
    }
    void at_item(View type, bool text_index = false) {
        start(type);
        frame += R"(,"output_index":)";
        frame += std::to_string(index);
        frame += R"(,"item_id":)";
        quote(frame, item_id);
        if (text_index)
            frame += channel == Channel::Reasoning ? R"(,"summary_index":0)" : R"(,"content_index":0)";
    }
    bool publish_item(bool done) {
        if (done) {
            if (index)
                output += ',';
            output += item;
        }
        if (!stream)
            return true;
        start(done ? "response.output_item.done" : "response.output_item.added");
        frame += R"(,"output_index":)";
        frame += std::to_string(index);
        frame += R"(,"item":)";
        frame += item;
        return emit();
    }
    bool part_event(bool done) {
        bool reasoning = channel == Channel::Reasoning;
        part = reasoning ? R"({"type":"summary_text","text":)"
                         : R"({"type":"output_text","annotations":[],"logprobs":[],"text":)";
        quote(part, text);
        part += '}';
        if (!stream)
            return true;
        at_item(reasoning
                    ? (done ? "response.reasoning_summary_part.done" : "response.reasoning_summary_part.added")
                    : (done ? "response.content_part.done" : "response.content_part.added"),
                true);
        frame += R"(,"part":)";
        frame += part;
        return emit();
    }
    bool text_item(bool done, bool incomplete = false) {
        item = R"({"id":)";
        quote(item, item_id);
        item += R"(,"status":)";
        quote(item, done ? (incomplete ? "incomplete" : "completed") : "in_progress");
        item += channel == Channel::Reasoning ? R"(,"type":"reasoning","summary":[)"
                                              : R"(,"type":"message","role":"assistant","content":[)";
        if (done)
            item += part;
        item += "]}";
        return publish_item(done);
    }
    bool close_text(bool incomplete = false) {
        if (channel == Channel::None)
            return true;
        if (stream) {
            at_item(channel == Channel::Reasoning ? "response.reasoning_summary_text.done"
                                                  : "response.output_text.done",
                    true);
            frame += R"(,"text":)";
            quote(frame, text);
            if (channel == Channel::Text)
                frame += R"(,"logprobs":[])";
            if (!emit())
                return false;
        }
        if (!part_event(true) || !text_item(true, incomplete))
            return false;
        ++index;
        channel = Channel::None;
        return true;
    }
    void make_id(View prefix) {
        item_id = prefix;
        item_id += View(rid).substr(5);
        item_id += '_';
        item_id += std::to_string(index);
    }
    void object(std::string &dst, View status, bool terminal) {
        dst += R"({"object":"response","id":)";
        quote(dst, rid);
        dst += R"(,"created_at":)";
        dst += std::to_string(created);
        dst += R"(,"model":)";
        quote(dst, model);
        dst += R"(,"status":)";
        quote(dst, status);
        dst += store && status != "failed" ? R"(,"store":true)" : R"(,"store":false)";
        dst += options;
        dst += R"(,"error":)";
        dst += status == "failed" ? R"({"code":"server_error","message":"Generation aborted"})" : "null";
        dst += R"(,"incomplete_details":)";
        dst += status == "incomplete" ? R"({"reason":"max_output_tokens"})" : "null";
        dst += R"(,"output":[)";
        dst += output;
        dst += "],\"usage\":";
        if (!terminal)
            dst += "null";
        else {
            dst += R"({"input_tokens":)";
            dst += std::to_string(input);
            dst += R"(,"input_tokens_details":{"cached_tokens":)";
            dst += std::to_string(cached);
            dst += R"(},"output_tokens":)";
            dst += std::to_string(generated);
            dst += R"(,"output_tokens_details":{"reasoning_tokens":)";
            dst += std::to_string(thought);
            dst += R"(},"total_tokens":)";
            dst += std::to_string(input + generated);
            dst += '}';
            if (!retrieval_metadata.empty() && status != "failed") {
                dst += R"(,"retrieval":)";
                dst += retrieval_metadata;
            }
        }
        dst += '}';
    }
    bool lifecycle(View name, View status, bool terminal) {
        start(name);
        frame += R"(,"response":)";
        object(frame, status, terminal);
        return emit();
    }

  public:
    int input = 0, cached = 0, generated = 0, thought = 0;
    View retrieval_metadata;
    bool enabled = false, store = false;
    explicit ResponseEvents(Write w) : send(w) {
        for (auto *s : {&options, &output, &part, &item, &text, &frame})
            prefault(*s, 1 << 20);
    }
    View id() const { return rid; }
    void reset(int client, const Json &j, View model_id) {
        fd = client;
        retrieval_metadata = {};
        stream = j.boolean(j.field(0, "stream"), false);
        store = j.boolean(j.field(0, "store"), true);
        channel = Channel::None;
        output.clear();
        text.clear();
        frame.clear();
        input = cached = generated = thought = index = sequence = 0;
        model = model_id;
        created = std::time(nullptr);
        unsigned char bytes[16];
        demand(::getrandom(bytes, sizeof(bytes), 0) == sizeof(bytes), "response ID unavailable");
        rid = "resp_";
        constexpr char digits[] = "0123456789abcdef";
        for (auto b : bytes) {
            rid += digits[b >> 4];
            rid += digits[b & 15];
        }
        options.clear();
        for (auto [key, fallback] : {std::pair<View, View>{"instructions", "null"},
                                     {"previous_response_id", "null"},
                                     {"metadata", "{}"},
                                     {"tool_choice", "\"auto\""},
                                     {"parallel_tool_calls", "true"},
                                     {"text", R"({"format":{"type":"text"}})"},
                                     {"max_output_tokens", "null"},
                                     {"reasoning", "null"},
                                     {"temperature", "null"},
                                     {"top_p", "null"}}) {
            options += ',';
            quote(options, key);
            options += ':';
            int n = j.field(0, key);
            if (n >= 0)
                compact_json(j, n, options);
            else
                options += fallback;
        }
        options += R"(,"tools":[)";
        int t = j.field(0, "tools");
        if (t >= 0)
            for (int i = t + 1; i < j[t].end; i = j[i].end) {
                if (i != t + 1)
                    options += ',';
                int f = j.field(i, "function");
                options += R"({"type":"function")";
                if (f >= 0)
                    for (int k = f + 1; k < j[f].end; k = j[k].end)
                        if (j[k].key != "type")
                            wire::property(options, j[k].key, j, k);
                options += '}';
            }
        options += ']';
    }
    bool begin() {
        return !stream || (lifecycle("response.created", "in_progress", false) &&
                           lifecycle("response.in_progress", "in_progress", false));
    }
    bool delta(bool reasoning, View bytes) {
        auto target = reasoning ? Channel::Reasoning : Channel::Text;
        if (channel != target) {
            if (!close_text())
                return false;
            channel = target;
            make_id(reasoning ? "rs_" : "msg_");
            text.clear();
            if (!text_item(false) || !part_event(false))
                return false;
        }
        demand(text.size() + bytes.size() <= 4 * max_input_bytes, "response too large");
        text += bytes;
        if (!stream)
            return true;
        at_item(reasoning ? "response.reasoning_summary_text.delta" : "response.output_text.delta", true);
        frame += R"(,"delta":)";
        quote(frame, bytes);
        if (!reasoning)
            frame += R"(,"logprobs":[])";
        return emit();
    }
    bool tool(const ParsedToolCall &tc) {
        if (!close_text())
            return false;
        make_id("fc_");
        auto send_item = [&](bool done) {
            item = R"({"type":"function_call","id":)";
            quote(item, item_id);
            item += R"(,"call_id":)";
            quote(item, tc.id);
            item += R"(,"name":)";
            quote(item, tc.name);
            item += R"(,"status":)";
            quote(item, done ? "completed" : "in_progress");
            item += R"(,"arguments":)";
            quote(item, done ? View(tc.arguments) : View{});
            item += '}';
            return publish_item(done);
        };
        if (stream) {
            if (!send_item(false))
                return false;
            at_item("response.function_call_arguments.delta");
            frame += R"(,"delta":)";
            quote(frame, tc.arguments);
            if (!emit())
                return false;
            at_item("response.function_call_arguments.done");
            frame += R"(,"name":)";
            quote(frame, tc.name);
            frame += R"(,"arguments":)";
            quote(frame, tc.arguments);
            if (!emit())
                return false;
        }
        if (!send_item(true))
            return false;
        ++index;
        return true;
    }
    bool finish(View status, std::string &body) {
        if (!close_text(status != "completed"))
            return false;
        if (stream)
            return lifecycle(status == "completed" ? "response.completed"
                             : status == "failed"  ? "response.failed"
                                                   : "response.incomplete",
                             status, true);
        body.clear();
        object(body, status, true);
        return true;
    }
};
} // namespace pdx::server
