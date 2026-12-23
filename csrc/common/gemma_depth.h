#pragma once
#include <stdexcept>
#include <string_view>

namespace pdx::gemma {
inline int parse_depth(std::string_view value) {
    if (value == "auto") return -1;
    if (value == "0" || value == "1" || value == "2" || value == "4") return value[0] - '0';
    throw std::runtime_error("spec-depth must be auto, 0, 1, 2 or 4");
}

// V9.2-A k-train.json. Nearest measured cursor on a log2 scale.
// Geometric midpoints between 4K/32K and 128K/256K, rounded up.
inline constexpr int cursor_depth(int position) {
    if (position <= 0) return 0;
    if (position < 11586) return 4;
    return position < 185364 ? 2 : 1;
}
}
