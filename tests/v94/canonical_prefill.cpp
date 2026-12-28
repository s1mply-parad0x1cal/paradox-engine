#include "../../csrc/runtime/canonical_prefill.h"
#include <cassert>
#include <random>
#include <vector>

// V0.9.3 arithmetic schedule for a complete semantic segment.
static std::vector<int> reference(int end, int limit) {
    std::vector<int> expected;
    while (end > 0) {
        int m = end >= 64 ? std::min(end, limit) : std::min(end, 9);
        expected.push_back(m);
        end -= m;
    }
    return expected;
}

int main() {
    std::mt19937 rng(94);
    for (int limit = 64; limit <= 512; limit += 64) {
        pdx::CanonicalPrefill input(limit);
        std::vector<int> result;
        auto submit = [&](int m) {
            assert(m > 0 && m <= limit && (m <= 9 || m >= 64));
            result.push_back(m);
        };
        for (auto m : {75, 9, 7, 421})
            input.append(m, submit);
        input.flush(submit);
        assert(result == reference(512, limit));
        for (int n = 1; n <= 4096; ++n) {
            result.clear();
            for (int i = 0; i < n;) {
                int m = std::min(n - i, 1 + int(rng() % 777));
                input.append(m, submit);
                i += m;
                assert(input.pending() == i % limit);
            }
            input.flush(submit);
            assert(result == reference(n, limit));
            for (bool coexist : {false, true}) {
                int saved = input.checkpoint(int(rng() % n), coexist);
                assert(saved % limit == 0 && (!coexist || saved % 512 == 0));
                auto warm = reference(n - saved, limit);
                assert(std::equal(result.begin() + saved / limit, result.end(), warm.begin(), warm.end()));
            }
        }
    }
}
