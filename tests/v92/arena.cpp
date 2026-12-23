// CPU-only validation of the pinned Gemma layout, including unaligned contexts.
#include "pdx_image.h"
#include <cassert>
#include <iostream>

int main(int argc, char **argv) {
    assert(argc == 2);
    const pdx::MappedPdxImage image(argv[1]);
    assert(image.meta.shape.context == 262144);
    for (int ctx : {1, 511, 1024, 4097, 32768, 65536, 131072, 262143, 262144}) {
        auto m = image.meta;
        m.size_gemma_context(ctx);
        const size_t saved = (262144ull - ctx) * 8 * 544 / 4096 * 4096;
        assert(m.shape.context == ctx && m.arena_bytes == 10566828032ull - saved);
        assert(m.hybrid_state.at(1).bytes == 1140850688ull - saved);
        size_t end = image.size;
        for (const auto *slices : {&m.hybrid_state, &m.scratchpad}) {
            for (auto s : *slices) {
                assert(s.offset >= end && s.offset % 256 == 0);
                end = s.offset + s.bytes;
                assert(end <= m.arena_bytes);
            }
        }
        assert(m.arena_bytes - end < 4096);
        std::cout << ctx << ' ' << m.arena_bytes << '\n';
    }
    for (int ctx : {-1, 0, 262145}) {
        auto m = image.meta;
        try {
            m.size_gemma_context(ctx);
            return 1;
        } catch (const std::runtime_error &) {}
    }
}
