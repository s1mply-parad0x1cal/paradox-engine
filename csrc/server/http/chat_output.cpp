#include "handler.h"
#include <ctime>

namespace pdx::server {

void Handler::envelope(std::string &s, bool stream) {
    s = "{\"id\":\"chatcmpl-";
    char id[32];
    auto [p, ec] = std::to_chars(id, id + 32, turn);
    s.append(id, p);
    s += "\",\"created\":";
    char now[32];
    auto [t, err] = std::to_chars(now, now + 32, std::time(nullptr));
    s.append(now, t);
    s += ",\"model\":";
    quote(s, engine.model_id());
    s += ",\"object\":\"chat.completion";
    if (stream)
        s += ".chunk";
    s += "\",\"choices\":[{\"index\":0,";
}

bool Handler::event(int fd, View key, View value, const char *finish, View metadata) {
    if (fd < 0)
        return true;
    if (events.enabled)
        return events.delta(key == "reasoning_content", value);
    envelope(packet, true);
    packet += "\"delta\":{";
    if (!key.empty()) {
        quote(packet, key);
        packet += ':';
        quote(packet, value);
    }
    packet += "},\"finish_reason\":";
    if (finish)
        quote(packet, finish);
    else
        packet += "null";
    packet += "}]";
    if (!metadata.empty()) {
        packet += R"(,"retrieval":)";
        packet += metadata;
    }
    packet += '}';
    return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
}

bool Handler::tool_call_event(int fd, int idx, const ParsedToolCall &tc) {
    if (fd < 0)
        return true;
    if (events.enabled)
        return events.tool(tc);
    envelope(packet, true);
    packet += "\"delta\":{\"tool_calls\":[{\"index\":";
    packet += std::to_string(idx);
    packet += ",\"id\":";
    quote(packet, tc.id);
    packet += ",\"type\":\"function\",\"function\":{\"name\":";
    quote(packet, tc.name);
    packet += ",\"arguments\":";
    quote(packet, tc.arguments);
    packet += "}}]},\"finish_reason\":null}]}";
    return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
}

bool Handler::usage_event(int fd, size_t prompt_toks, int generated, int cached) {
    if (fd < 0)
        return true;
    packet = "{\"id\":\"chatcmpl-";
    packet += std::to_string(turn);
    packet += "\",\"created\":";
    packet += std::to_string(std::time(nullptr));
    packet += ",\"model\":";
    quote(packet, engine.model_id());
    packet += ",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":";
    packet += std::to_string(prompt_toks);
    packet += ",\"completion_tokens\":";
    packet += std::to_string(generated);
    packet += ",\"total_tokens\":";
    packet += std::to_string(prompt_toks + size_t(generated));
    packet += ",\"prompt_tokens_details\":{\"cached_tokens\":";
    packet += std::to_string(cached);
    packet += R"(},"completion_tokens_details":{"reasoning_tokens":)";
    packet += std::to_string(reasoning_tokens);
    packet += "}}}";
    return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
}

bool Handler::finish_chat(int fd, const ChatRequest &request, const char *finish, int generated, int cached,
                          const std::vector<ParsedToolCall> &calls) {
    if (request.stream)
        return event(fd, {}, {}, finish) &&
               (!request.include_usage || usage_event(fd, tokens.size(), generated, cached)) &&
               send_all(fd, "data: [DONE]\n\n");

    envelope(response, false);
    response += "\"message\":{\"role\":\"assistant\",\"content\":";
    if (!calls.empty() && content.empty())
        response += "null";
    else
        quote(response, content);
    response += ",\"reasoning_content\":";
    quote(response, reasoning);
    if (!calls.empty()) {
        response += ",\"tool_calls\":[";
        for (size_t idx = 0; idx < calls.size(); ++idx) {
            if (idx)
                response += ',';
            response += "{\"id\":";
            quote(response, calls[idx].id);
            response += ",\"type\":\"function\",\"function\":{\"name\":";
            quote(response, calls[idx].name);
            response += ",\"arguments\":";
            quote(response, calls[idx].arguments);
            response += "}}";
        }
        response += ']';
    }
    response += "},\"finish_reason\":";
    quote(response, finish);
    char tail[256];
    int tln = snprintf(tail, sizeof(tail),
                       "}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
                       "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}}",
                       tokens.size(), generated, tokens.size() + generated, cached, reasoning_tokens);
    response += bounded_snprintf_view(tail, sizeof(tail), tln);
    reply(fd, "200 OK", response);
    return true;
}

} // namespace pdx::server
