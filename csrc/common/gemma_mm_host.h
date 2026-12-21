#pragma once
#include "audio_io.h"
#include "image_io.h"
#include <fstream>
#include <utility>

namespace pdx::gemma_mm {

constexpr size_t file_size = 104828928, arena_size = 170213376;
constexpr int tokens = 1120, model_width = 3840, patch_width = 6912;

inline std::vector<uint8_t> read_bytes(const char *path, size_t max_size) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    auto n = f.tellg();
    if (!f || n <= 0 || size_t(n) > max_size)
        throw std::runtime_error("missing or oversize Gemma media input");
    std::vector<uint8_t> data(static_cast<size_t>(n));
    if (!f.seekg(0).read(reinterpret_cast<char *>(data.data()), n))
        throw std::runtime_error("short Gemma media read");
    return data;
}

inline void validate(const std::vector<uint8_t> &image, std::string_view parent) {
    PdxvDiskHeader h{};
    if (image.size() != file_size)
        throw std::runtime_error("wrong Gemma PDXV file size");
    std::memcpy(&h, image.data(), sizeof(h));
    const auto *directory = image.data() + 4096;
    if (std::memcmp(h.magic, "PDXVIS1", 8) || h.version != 1 || h.file_bytes != file_size ||
        h.vision_arena_bytes != arena_size || !h.directory_bytes || h.directory_bytes > 61440 ||
        Sha256::hash(directory, h.directory_bytes) != h.directory_sha)
        throw std::runtime_error("invalid Gemma PDXV header");
    uLongf len = 65536;
    std::string descriptor(len, '\0');
    if (uncompress(reinterpret_cast<Bytef *>(descriptor.data()), &len, directory, h.directory_bytes) != Z_OK)
        throw std::runtime_error("invalid Gemma PDXV directory");
    descriptor.resize(len);
    constexpr std::string_view key = "\"parent_pdx_sha256\":\"";
    auto pos = descriptor.find(key);
    if (pos == std::string::npos || parent.size() != 64 ||
        parent.find_first_not_of("0123456789abcdef") != std::string_view::npos ||
        descriptor.compare(pos + key.size(), 64, parent) != 0)
        throw std::runtime_error("Gemma PDXV parent mismatch");
    // The v1 Gemma operator has frozen BF16 weights and static scratch offsets.
    // Bind all fields (including the 11 tensor CRCs) to the canonical P1R
    // directory, allowing only a new, independently verified parent digest.
    descriptor.replace(pos + key.size(), 64, 64, '0');
    auto matches = [](const void *p, size_t n, std::string_view expected) {
        const auto hex = Sha256::hex(Sha256::hash(p, n));
        return std::string_view(hex.data(), hex.size()) == expected;
    };
    if (!matches(descriptor.data(), len, "77f8d38d7092e44c8ea46d9c996af86866f68612d24f7a1cab02619d8ce793f9") ||
        !matches(image.data() + 65536, file_size - 65536, "b6594972c61c77f25574bba870ca6ecab816833235faee32520862f3f66af6b7"))
        throw std::runtime_error("unsupported GEMMA4_UNIFIED_MM layout or BF16 payload");
}

inline std::pair<int, int> grid(int height, int width, int budget) {
    if (height <= 0 || width <= 0 || height > image::kMaxImageDimension || width > image::kMaxImageDimension ||
        uint64_t(height) * width > image::kMaxImagePixels ||
        (budget != 70 && budget != 140 && budget != 280 && budget != 560 && budget != 1120))
        throw std::runtime_error("invalid Gemma dimensions or visual token budget");
    const double scale = std::sqrt(double(budget * 48 * 48) / (width * height));
    int h = int(scale * height / 48), w = int(scale * width / 48);
    if (!h)
        return {1, std::min(width / height, budget)};
    if (!w)
        return {std::min(height / width, budget), 1};
    if (h * w > budget)
        throw std::runtime_error("Gemma visual grid exceeds budget");
    return {h, w};
}

// Match the sealed uint8 antialiased bicubic resize: distinct fixed-point
// coefficient precision per axis and uint8 saturation between passes.
struct Resampler {
    struct Span { int first, count, offset; };
    std::vector<Span> spans;
    std::vector<int> coeff;
    int bits = 0;

    void reset(int src, int dst, std::vector<double> &w) {
        spans.clear();
        coeff.clear();
        w.clear();
        bits = 0;
        double ratio = double(src) / dst, support = std::max(1., ratio);
        double peak = 0;
        for (int i = 0; i < dst; ++i) {
            const double center = (i + .5) * ratio;
            int lo = std::max(0, int(center - 2 * support + .5));
            int hi = std::min(src, int(center + 2 * support + .5));
            spans.push_back({lo, hi - lo, int(w.size())});
            double sum = 0;
            for (int p = lo; p < hi; ++p) {
                double x = std::abs((p + .5 - center) / support);
                double a = x < 1 ? ((1.5*x - 2.5)*x)*x + 1 :
                           x < 2 ? ((-.5*x + 2.5)*x - 4)*x + 2 : 0;
                sum += a;
                w.push_back(a);
            }
            for (size_t j = spans.back().offset; j < w.size(); ++j) {
                w[j] /= sum;
                peak = std::max(peak, w[j]);
            }
        }
        while (bits < 22 && peak * (1 << (bits + 1)) + .5 < 32768.)
            ++bits;
        for (double v : w)
            coeff.push_back(int(std::round(v * (1 << bits))));
    }

    void pixel(const uint8_t *p, int stride, int index, uint8_t *dst) const {
        auto [first, count, offset] = spans[index];
        const int half = 1 << (bits - 1);
        int r = half, g = half, b = half;
        for (int k = 0; k < count; ++k) {
            const auto *s = p + (first + k) * stride;
            int a = coeff[offset + k];
            r += a * s[0];
            g += a * s[1];
            b += a * s[2];
        }
        dst[0] = uint8_t(std::clamp(r >> bits, 0, 255));
        dst[1] = uint8_t(std::clamp(g >> bits, 0, 255));
        dst[2] = uint8_t(std::clamp(b >> bits, 0, 255));
    }
};

// Reuse CPU resize storage across HTTP requests, including budget changes.
// Each output axis has at most tokens*48 entries. A bicubic footprint
// contains at most 4*max(src,dst)+dst taps over the entire axis.
struct ResizeScratch {
    Resampler horizontal, vertical;
    std::vector<double> weights;
    std::vector<uint8_t> tmp;

    void init() {
        constexpr size_t axis = tokens * 48;
        for (auto *a : {&horizontal, &vertical}) {
            a->spans.resize(axis);
            a->coeff.resize(5 * axis);
        }
        weights.resize(5 * axis);
        // height * resized_width <= 48 * sqrt(tokens * input_pixels).
        tmp.resize(3 * 48 * size_t(std::ceil(std::sqrt(double(tokens) * image::kMaxImagePixels))));
    }
};

inline int patchify(image::RgbImageView view, int budget, float *out, int32_t *xy, ResizeScratch &scratch) {
    const auto [gh, gw] = grid(view.height, view.width, budget);
    if (!view.data || view.size < size_t(view.height) * view.width * 3 || !out || !xy)
        throw std::runtime_error("invalid Gemma RGB buffer");
    const int h = gh * 48, w = gw * 48;
    auto &horizontal = scratch.horizontal;
    auto &vertical = scratch.vertical;
    auto &tmp = scratch.tmp;
    if (size_t(view.height) * w * 3 > tmp.size())
        throw std::runtime_error("Gemma resize buffer too small");
    horizontal.reset(view.width, w, scratch.weights);
    vertical.reset(view.height, h, scratch.weights);
    for (int y = 0; y < view.height; ++y)
        for (int x = 0; x < w; ++x)
            horizontal.pixel(view.data + y * view.width * 3, 3, x, tmp.data() + (y * w + x) * 3);
    for (int i = 0; i < gh * gw; ++i) {
        xy[2 * i] = i % gw;
        xy[2 * i + 1] = i / gw;
    }
    // Gathering 3x3 neighbouring 16x16 HWC tiles and merging their
    // corresponding axes is exactly a direct 48x48 HWC patch gather.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t rgb[3];
            vertical.pixel(tmp.data() + x * 3, w * 3, y, rgb);
            float *pixel = out + (y / 48 * gw + x / 48) * patch_width + (y % 48 * 48 + x % 48) * 3;
            for (int c = 0; c < 3; ++c)
                pixel[c] = float(rgb[c]) * (1.f / 255);
        }
    }
    return gh * gw;
}

} // namespace pdx::gemma_mm
