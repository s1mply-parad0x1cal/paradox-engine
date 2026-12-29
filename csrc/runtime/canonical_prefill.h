#pragma once

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace pdx {

// Fragments release contiguous tokens from an immutable prompt. Keep the
// unsubmitted tail there, rather than copying IDs into another staging area.
// A flush is a semantic boundary (e.g. the final assistant header), never
// a transport read boundary. 10..63 rows cannot use the prefill kernels.
class CanonicalPrefill {
    int limit_, pending_ = 0;

  public:
    explicit CanonicalPrefill(int limit) : limit_(limit) {
        if (limit < 64 || limit > 512 || limit % 64)
            throw std::invalid_argument("invalid prefill tile");
    }
    int pending() const { return pending_; }
    template <class Submit> void append(int count, Submit &&submit) {
        if (count < 0)
            throw std::invalid_argument("invalid prefill fragment");
        while (count >= limit_ - pending_) {
            count -= limit_ - pending_;
            pending_ = 0;
            submit(limit_);
        }
        pending_ += count;
    }
    template <class Submit> void flush(Submit &&submit) {
        while (pending_) {
            int m = pending_ >= 64 ? pending_ : std::min(pending_, 9);
            pending_ -= m;
            submit(m);
        }
    }

    // The general checkpoint stores BF16 GDN state. Coexistence can only
    // rewind there when the next tile also starts from BF16.
    int checkpoint(int boundary, bool coexist) const {
        int stride = coexist ? std::lcm(512, limit_) : limit_;
        return boundary - boundary % stride;
    }
};

// A Qwen WY block has 64 rows. A continuation inside a 512-row launch
// must use the original FP32 accumulator and finish that launch first.
// Fewer than 64 rows would select the different short-step arithmetic.
struct QwenTile {
    bool resume = false;
    bool capture = false;
    static constexpr int rows = 64;
    static constexpr int floor(int pos) { return pos - pos % rows; }
    static constexpr int end(int pos) { return pos - pos % 512 + 512; }
    static constexpr bool can_resume(int pos, int boundary) {
        return pos > 0 && pos % rows == 0 && pos % 512 != 0 && boundary - pos >= rows;
    }

    // Scratch 5, in MiB. Each FP32 plane spans 2 MiB. Leave the
    // canonical checkpoint [64,93), sampler [96,114) and speculative
    // overflow rows [144,170) untouched.
    static constexpr int state_mib(int layer) {
        return layer < 11 ? 42 + 2 * layer : layer < 13 ? 140 + 2 * (layer - 11) : 170 + 2 * (layer - 13);
    }
    static constexpr int conv_mib = 93, hidden_mib = 95, exact_mib = 114;
};
} // namespace pdx
