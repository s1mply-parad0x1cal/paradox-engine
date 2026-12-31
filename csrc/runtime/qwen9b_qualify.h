#pragma once
#include "qualification.h"

namespace pdx::runtime::qual {

// Borrowed for one offline command. The caller owns device state and the
// stream. The returned addresses are device addresses, never host pointers.
struct Qwen {
    Runtime &r;
    int ring, hidden, vocab, prefill_chunk;
    size_t state_bytes, conv_bytes, kv_row_bytes;
    bool &coexist, &poll_interrupt;

    explicit Qwen(Runtime &runtime);
    void prefill(const int *ids, int count, int pos, bool draft) const;
    void oracle_prefill(const int *ids, int pos) const;
    void read_root(int &id) const;
    void read_logits(float *dst, int count, int first = -1) const;
    void warm_graph(int k, bool hot, int bound, bool launch) const;
    void step(int k, bool hot) const;
    const float *hidden_rows() const;
    const void *state() const;
    const void *convolution() const;
    const void *kv(int layer, int start, bool value) const;
};

} // namespace pdx::runtime::qual
