// Shared adapter round-trip independent of model weights and the token source.
#include "chat_template.h"
#include "gemma_chat.h"
#include "responses.h"
#include <cassert>
#include <iostream>
#include <memory>

using namespace pdx::server;

int main() {
    auto store = std::make_unique<ResponseStore>();
    const std::string block(2 << 20, 'x');
    assert(store->put("resp_1", block));
    assert(store->put("resp_2", block));
    assert(store->get("resp_1").empty() && store->get("resp_2") == block);
    assert(!store->put("resp_big", std::string(4 << 20, 'x')));
    assert(store->erase("resp_2"));
    Json j(1024);
    for (View effort : {"none", "minimal", "low", "medium", "high", "xhigh"}) {
        std::string input = R"({"instructions":"test","reasoning":{"effort":")";
        input += effort;
        input += R"(","summary":"auto"},"tools":[{"type":"function","name":"read","strict":true,
            "parameters":{"type":"object","properties":{"p":{"minimum":1,"maximum":10,
            "default":4,"enum":[1,4],"oneOf":[{"type":"integer"}],"anyOf":[{"type":"number"}]}},
            "required":["p"],"additionalProperties":false}}],
            "input":[{"role":"developer","content":[{"type":"input_text","text":"dev-first"}]},
            {"role":"developer","content":"dev-second"},{"role":"user","content":"read"},{"type":"reasoning",
            "summary":[{"type":"summary_text","text":"prior-thought"}]},
            {"type":"function_call","call_id":"call_1","name":"read","arguments":"{\"p\":4}"},
            {"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"alpha"},
            {"type":"text","text":"beta"}]}]})";
        j.parse(input.data(), input.size());
        std::string normalized, buf, prompt;
        normalize_responses(j, *store, normalized);
        j.parse(normalized.data(), normalized.size());
        int m = j.field(0, "messages");
        for (View family : {"qwen35", "qwen4", "muse", "gemma"}) {
            bool thinking = effort != "none";
            if (family == "qwen35")
                render_chat(j, m, thinking, prompt, buf, true);
            else if (family == "qwen4")
                render_chat_qwen4(j, m, thinking, prompt, buf, true);
            else if (family == "muse")
                render_chat_muse_atem(j, m, prompt, buf, true);
            else
                render_chat_gemma4(j, m, thinking, prompt, buf, true);
            for (View token : {"dev-first", "dev-second", "prior-thought", "alphabeta", "minimum", "maximum", "default", "enum", "oneOf",
                               "anyOf", "required", "additionalProperties"}) {
                if (prompt.find(token) == View::npos) {
                    std::cerr << family << ' ' << effort << " missing " << token << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "24/24 schema and reasoning histories, bounded eviction PASS\n";
}
