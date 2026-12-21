// Loopback integration tests use the real listener, renderer and Handler. Only
// the model is synthetic. One line of token IDs permits one turn to run.
#include "server.h"
#include "telemetry.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

namespace pdx::server {
Traffic traffic() { return {}; }
void report_exit_traffic() {}

class Stub final : public Engine {
    std::vector<int> prompt, output;
    size_t cursor = 0;
    int cached = 0;

public:
    std::string_view model_id() const override { return "stub"; }
    int max_context() const override { return 65536; }
    int cached_prefix() const override { return cached; }
    EngineInfo info() const override {
        EngineInfo result;
        result.chat_family = chat_template_family();
        result.model_id = model_id();
        result.max_ctx = max_context();
        return result;
    }
    int begin(std::span<const int> ids, int, sampling::Params, int) override {
        std::string line;
        if (!std::getline(std::cin, line))
            throw std::runtime_error("request interrupted");
        cached = int(std::mismatch(ids.begin(), ids.end(), prompt.begin(), prompt.end()).first - ids.begin());
        prompt.assign(ids.begin(), ids.end());
        std::ofstream capture("prompt");
        for (int id : prompt)
            capture << id << ' ';
        capture.close();
        output.clear();
        cursor = 0;
        std::istringstream stream(line);
        for (int id; stream >> id;)
            output.push_back(id);
        return cached;
    }
    int next(int *out) override {
        *out = cursor < output.size() ? output[cursor++] : 248046;
        return 1;
    }
};
} // namespace pdx::server

int main(int argc, char **argv) {
    using namespace pdx::server;
    auto opts = options(argc, argv);
    serve(listen_local(0), opts, [](const Options &) -> Engine * { return new Stub; });
}
