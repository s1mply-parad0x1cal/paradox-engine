// Host-only contract test. Link the real replay and append entry points to
// these deterministic operations. No device runtime, model or sensor is used.
#include "gemma_qualify.h"
#include "qwen9b_qualify.h"
#include <cassert>
#include <cstdlib>

namespace pdx::runtime {
struct Runtime {
    int ring = 4096, pos = 0, k = -1;
    bool paced = false, poll = false;
    sampling::Params params{};
    Tokens chunks;
    string events;
};

void qual::reset(Runtime &r) {
    r.events += 'R';
    r.pos = 0;
}
void qual::sync(Runtime &r) { r.events += 'S'; }

qual::Qwen::Qwen(Runtime &rt)
    : r(rt), ring(r.ring), hidden(0), vocab(0), prefill_chunk(512), state_bytes(0), conv_bytes(0),
      kv_row_bytes(0), coexist(r.paced), poll_interrupt(r.poll) {}

void qual::Qwen::warm_graph(int k, bool hot, int bound, bool launch) const {
    assert(launch && bound == ring + 1 && hot == (k != 0));
    r.k = k;
    r.events += 'W';
}
void fill(Runtime &r, const Tokens &tokens, int end, bool draft) {
    assert(r.paced && end == r.ring - 584 && tokens.size() == size_t(end + 513) && draft == (r.k != 0));
    r.pos = end;
    r.events += 'F';
}
void qual::Qwen::prefill(const int *, int count, int pos, bool draft) const {
    assert(!coexist && pos == r.pos && count == 512 && draft == (r.k != 0));
    r.pos += count;
    r.events += 'P';
}
void qual::Qwen::read_root(int &id) const {
    id = 42;
    r.events += 'T';
}
Tokens generate(Runtime &r, const Tokens &prompt, int n, int k, bool hot, bool graphs, bool prepared,
                Clock::time_point *) {
    assert(r.pos == r.ring - 72 && prompt.back() == 42 && n == 64 && k == r.k);
    assert(hot == (k != 0) && graphs && prepared);
    r.events += 'G';
    return {};
}

qual::Gemma::Gemma(Runtime &rt)
    : r(rt), ring(r.ring), hidden(0), layers(0), vocab(0), position(r.pos), coexist(r.paced),
      config(r.params), swa(nullptr), swa_bytes(0) {}

void qual::Gemma::prefill(const int *ids, int count, int start) const {
    assert(start == r.pos && ids[0] == start % 3 && count > 0);
    position += count;
    r.chunks.push_back(count);
    r.events += 'P';
}

template<class Fn> void rejected(Fn fn) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
} // namespace pdx::runtime

int main(int argc, char **argv) {
    using namespace pdx::runtime;
    assert(argc == 2);
    if (setenv("PDX_PANEL_HOTSPOT", argv[1], 1))
        return 1;
    const std::vector<Row> rows = {{{0, 1}, {}}, {{2}, {}}};
    for (int k : {0, 6}) {
        Runtime r;
        qwen9b_replay(r, rows, k);
        assert(r.events == "WRRFPTSG" && r.k == k);
    }
    Runtime r;
    rejected([&] { qwen9b_replay(r, rows, 4); });
    r.ring = 4095;
    rejected([&] { qwen9b_replay(r, rows, 0); });
    assert(r.events.empty());
    const auto ids = gemma_inputs(rows, 1025);
    gemma_append(r, ids, 1025);
    assert(r.chunks == Tokens({512, 512, 1}) && r.events == "PSPSPS");
    rejected([&] { gemma_append(r, ids, 1024); });
    rejected([&] { gemma_append(r, ids, 1026); });
    assert(r.pos == 1025 && r.events == "PSPSPS");
}
