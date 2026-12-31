#pragma once
#include "qualification.h"
#include "../server/sampling.h"

namespace pdx::runtime::qual {

struct Gemma {
    struct Layer {
        uint8_t *ring;
        int capacity, bytes;
    };
    Runtime &r;
    int ring, hidden, layers, vocab;
    int &position;
    bool &coexist;
    const sampling::Params &config;
    uint8_t *swa;
    size_t swa_bytes;

    explicit Gemma(Runtime &runtime);
    Layer layout(int layer) const;
    void configure(sampling::Params params) const;
    void validate(int k) const;
    void check_canaries() const;
    void prefill(const int *ids, int count, int start) const;
    void head() const;
    void read_root(int &id) const;
    void upload(const int *ids, int count) const;
    Verdict single_step() const;
    Verdict verify_nine(const int *forced) const;
    void poison(void *dst, size_t bytes) const;
    void restore_swa(const void *src) const;
    const void *last() const;
    const void *hist() const;
    const void *cursor() const;
};

} // namespace pdx::runtime::qual
