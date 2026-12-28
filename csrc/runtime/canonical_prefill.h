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

    // Only whole ingestion tiles can be shared with a cold continuation.
    // Coexistence also carries unsaved FP32 intermediates between tiles
    // until the next 512-row boundary. Replaying a short tail is cheaper
    // than growing the single static arena to hold a second checkpoint.
    int checkpoint(int boundary, bool coexist) const {
        int stride = coexist ? std::lcm(512, limit_) : limit_;
        return boundary - boundary % stride;
    }
};
} // namespace pdx
