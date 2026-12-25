#include "profile.h"
#include <cassert>

int main() {
    const auto amd = pdx::load_and_validate_profile("profiles/gfx1030.json");
    const auto nv = pdx::load_and_validate_profile("profiles/sm_61.json");
    constexpr size_t gib = 1ull << 30;
    assert(amd.qwen9b_default(16 * gib) == 131072);
    assert(amd.qwen9b_default(8 * gib) == 65536);
    assert(nv.qwen9b_default(8 * gib) == 65536);
    assert(nv.qwen9b_default(16 * gib) == 65536);
    assert(nv.qwen9b_default(6 * gib) == 32768);
    // Legacy profiles have no override.
    auto legacy = pdx::load_and_validate_profile("profiles/gfx1031.json");
    assert(legacy.qwen9b_default(16 * gib) == 131072);
    legacy.qwen35_9b_context = 32768;
    assert(legacy.qwen9b_default(16 * gib) == 32768);
}
