// The real loopback handler consumes deterministic one-ID branches from
// stdin. This worker never touches a device or loads a model.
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

struct Worker final : Engine {
    std::vector<int> prefix, reply, previous;
    size_t cursor = 0;
    std::string_view model_id() const override { return "stub"; }
    int max_context() const override { return 131072; }
    int begin(std::span<const int> ids, int checkpoint, sampling::Params, int) override {
        if (checkpoint <= 0 || size_t(checkpoint) >= ids.size() || ids[checkpoint - 1] != 248045)
            throw std::runtime_error("invalid chat boundary");
        // Report a cache hit only for exact repeats. Exercise usage propagation
        // without simulating any of the runtime's device checkpoints.
        bool repeated = std::equal(ids.begin(), ids.end(), previous.begin(), previous.end());
        previous.assign(ids.begin(), ids.end());
        std::ofstream capture("chat_ids");
        for (int id : ids)
            capture << id << ' ';
        reply = {111, 107};
        cursor = 0;
        return repeated ? int(ids.size()) : 0;
    }
    int begin_copy(std::span<const int> ids, int boundary, int shared, bool first) override {
        if (shared <= 0 || shared >= boundary || ids[boundary - 1] != 248045 || ids.front() != 248045)
            throw std::runtime_error("invalid branch boundary");
        previous.clear();
        if (first)
            prefix.assign(ids.begin(), ids.begin() + shared);
        else if (!std::equal(prefix.begin(), prefix.end(), ids.begin(), ids.begin() + shared))
            throw std::runtime_error("changed prefix");
        std::ofstream capture("prompts", std::ios::app);
        for (int id : ids)
            capture << id << ' ';
        capture << '\n';
        std::string line;
        if (!std::getline(std::cin, line))
            throw std::runtime_error("no test output");
        std::istringstream s(line);
        reply.clear();
        for (int id; s >> id;)
            reply.push_back(id);
        cursor = 0;
        return first ? 0 : shared;
    }
    int next(int *out) override {
        *out = cursor < reply.size() ? reply[cursor++] : 248046;
        return 1;
    }
};
}

int main(int argc, char **argv) {
    using namespace pdx::server;
    auto opts = options(argc, argv);
    serve(listen_local(0), opts, [](Options &) -> Engine * { return new Worker; });
}
