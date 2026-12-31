#include "handler.h"

namespace pdx::server {

void Handler::prepare_response(int fd) {
    auto range = normalize_responses(json, store, wire);
    history.clear();
    if (range.length < max_input_bytes && json.boolean(json.field(0, "store"), true))
        history.assign(wire, range.start, range.length);
    json.parse(wire.data(), wire.size());
    events.reset(fd, json, engine.model_id());
}

void Handler::delete_response(int fd, View id) {
    if (!store.erase(id)) {
        reply(fd, "404 Not Found", R"({"error":{"type":"invalid_request_error","message":"Unknown response","code":"response_not_found"}})");
        return;
    }
    packet = R"({"object":"response.deleted","deleted":true,"id":)";
    quote(packet, id);
    packet += '}';
    reply(fd, "200 OK", packet);
}

void Handler::persist(View answer, View thought, const std::vector<ParsedToolCall> &calls) {
    if (!events.store || history.empty()) {
        events.store = false;
        return;
    }
    history += R"(,{"role":"assistant","content":)";
    quote(history, answer);
    if (!thought.empty()) {
        history += R"(,"reasoning_content":)";
        quote(history, thought);
    }
    if (!calls.empty()) {
        history += R"(,"tool_calls":[)";
        for (const auto &tc : calls) {
            if (&tc != &calls.front())
                history += ',';
            wire::call(history, tc.id, tc.name, tc.arguments);
        }
        history += ']';
    }
    history += '}';
    events.store = store.put(events.id(), history);
}

bool Handler::finish_response(int fd, bool stream, bool aborted, bool stopped,
                              const std::vector<ParsedToolCall> &calls) {
    if (!aborted)
        persist(content, reasoning, calls);
    View status = aborted ? "failed" : (!stopped && calls.empty() ? "incomplete" : "completed");
    return events.finish(status, response) && (stream || reply(fd, "200 OK", response));
}

} // namespace pdx::server
