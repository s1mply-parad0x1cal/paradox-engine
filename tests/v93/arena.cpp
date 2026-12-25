// CPU-only arena and indexing checks against the shipping Qwen3.5-9B image.
#include "pdx_image.h"
#include <algorithm>
#include <cassert>
#include <iostream>

int main(int argc, char **argv) {
    assert(argc == 2);
    const pdx::MappedPdxImage image(argv[1]);
    assert(image.meta.is_qwen9b() && image.meta.shape.context == 32768);
    for (int ctx : {1, 511, 512, 513, 4097, 32767, 32768, 32769, 64000, 65536, 65537, 131071, 131072}) {
        auto m = image.meta;
        m.size_qwen9b_context(ctx);
        const int cap = std::max(ctx, 512);
        assert(m.shape.context == cap);
        assert(m.hybrid_state[0].bytes == ((size_t(cap) * 9 * 2 * 1088 + 4095) & ~size_t(4095)));
        size_t end = image.size;
        for (const auto *slab : {&m.hybrid_state, &m.scratchpad})
            for (const auto &s : *slab) {
                assert(s.offset == end && s.offset % 4096 == 0);
                end += s.bytes;
            }
        assert(end == m.arena_bytes);
        if (ctx == 32768) assert(end == 5169451008ull);
        if (ctx == 65536) assert(end == 5875675136ull);
        if (ctx == 131072) assert(end == 7302000640ull);
        // Each valid 32-key leading alignment across a wrap, including the
        // two-split HIP reduction and the co-resident tentative KV.
        for (int p = cap - 32; p <= cap + 128; ++p) {
            const size_t tiles = (p + 512 + 31) / 32 - std::max(0, p - cap + 1) / 32;
            const size_t packed = tiles * 4 * (64 * 32 + 8 * 256 + 8 * 32 + 8) * 4;
            const size_t partial = 512 * 16 * 2 * (2 + 256) * 4;
            assert(packed + partial + (4 << 20) <= m.scratchpad[6].bytes);
        }
        for (int p = 0; p < 3 * cap; ++p)
            assert(pdx::qwen_ring_row(p, cap) == unsigned(p % cap));
        std::cout << ctx << ' ' << m.arena_bytes << '\n';
    }
    auto rejects = [](pdx::PdxImageMetadata m, int ctx) {
        try {
            m.size_qwen9b_context(ctx);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    };
    for (int ctx : {-1, 0, 131073, 262144})
        assert(rejects(image.meta, ctx));
    auto malformed = image.meta;
    malformed.scratchpad[7].offset -= 4096;
    assert(rejects(malformed, 65536));
    malformed = image.meta;
    malformed.hybrid_state[0].bytes += 4096;
    assert(rejects(malformed, 131072));
    assert(image.meta.arena_bytes == 5169451008ull);
}
