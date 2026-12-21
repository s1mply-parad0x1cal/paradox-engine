#include "gemma_chat.h"
#include "tokenizer.h"
#include "tool_parse.h"
#include <iostream>
using namespace pdx::server;

// Line-delimited fixture driver. The Python harness owns the pinned Jinja
// oracle and tokenizer, independent of this code.
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    Tokenizer tok(argv[1], 262144);
    demand(tok.is_gemma4(), "auto detection");
    Json j(32768);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string out, prompt, buf, decoded;
        try {
            j.parse(line.data(), line.size());
            bool thinking = false;
            int gen = j.field(0, "generation");
            if (gen >= 0)
                prompt = j.str(gen);
            else
                render_chat_gemma4(j, j.field(0, "messages"), thinking, prompt, buf, true);
            std::vector<int> ids;
            tok.encode(prompt, ids);
            out = "{\"prompt\":";
            quote(out, prompt);
            out += ",\"ids\":[";
            GemmaOutput parser(j.boolean(j.field(0, "open_thought"), false));
            ParsedToolCall call;
            int nt = 0;
            bool stopped = false;
            std::string answer, thought, calls;
            for (int id : ids) {
                if (out.back() != '[')
                    out += ',';
                out += std::to_string(id);
                decoded += tok.piece(id);
                if (gen < 0 || stopped)
                    continue;
                using Kind = GemmaOutput::Kind;
                switch (parser.push(id, tok.piece(id), 97, nt, call)) {
                case Kind::Text:
                    answer += parser.text;
                    break;
                case Kind::Reasoning:
                    thought += parser.text;
                    break;
                case Kind::Stop:
                    stopped = true;
                    break;
                case Kind::Control:
                    break;
                case Kind::Tool:
                    if (nt++)
                        calls += ',';
                    calls += "[";
                    quote(calls, call.id);
                    calls += ',';
                    quote(calls, call.name);
                    calls += ',';
                    calls += call.arguments;
                    calls += ']';
                    break;
                }
            }
            out += "],\"decoded\":";
            quote(out, decoded);
            out += ",\"answer\":";
            quote(out, answer);
            out += ",\"thought\":";
            quote(out, thought);
            out += ",\"calls\":[" + calls + "]}";
        } catch (const std::exception &e) {
            out = "{\"error\":";
            quote(out, e.what());
            out += '}';
        }
        std::cout << out << '\n';
    }
}
