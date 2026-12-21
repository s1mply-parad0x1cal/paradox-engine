#pragma once

#include "../backends/backend.h"
#include "../common/gemma_mm_host.h"
#include "pdx_v2_kernels.cuh"
#include <iomanip>
#include <sstream>

namespace pdx::gemma_mm {

using v2::v2_bf;
using v2::v2_from_bf;

// LayerNorm at every vision boundary, or weightless RMS before the final
// vision/audio projection. Biases and coordinates are in the frozen BF16 image.
__global__ void normalize(float *x, int width, const uint16_t *gain, const uint16_t *bias,
                          const uint16_t *table = nullptr, const int32_t *xy = nullptr) {
    x += blockIdx.x * width;
    float mean = 0;
    if (gain) {
        for (int i = threadIdx.x; i < width; i += 256)
            mean += v2_bf(x[i]);
        mean = v2::v2_block_sum<256>(mean) / width;
    }
    float sq = 0;
    for (int i = threadIdx.x; i < width; i += 256) {
        const float a = v2_bf(x[i]) - mean;
        sq = fmaf(a, a, sq);
    }
    const float inv = rsqrtf(v2::v2_block_sum<256>(sq) / width + (gain ? 1.e-5f : 1.e-6f));
    for (int i = threadIdx.x; i < width; i += 256) {
        float y = (v2_bf(x[i]) - mean) * inv;
        if (gain)
            y = fmaf(y, v2_from_bf(gain[i]), v2_from_bf(bias[i]));
        if (table) {
            const int u = xy[2 * blockIdx.x], v = xy[2 * blockIdx.x + 1];
            float pos = v2_from_bf(table[(2 * u) * width + i]) +
                        v2_from_bf(table[(2 * v + 1) * width + i]);
            y = v2_bf(y) + v2_bf(pos);
        }
        x[i] = v2_bf(y);
    }
}

// 128x128 block, K tile 16. The three projection widths are multiples of
// 16. Only M has a tail. Each thread streams eight BF16 weights and eight
// widened activations into transposed LDS, then computes an 8x8 outer product.
__global__ void __launch_bounds__(256) project(const float *__restrict__ x, const uint16_t *__restrict__ w,
                                              const uint16_t *bias, int count, int width, float *out) {
    __shared__ __align__(16) float lhs[16][132], rhs[16][132];
    const int t = threadIdx.x, lane = t / 2, k = (t % 2) * 8;
    const int m = 128 * blockIdx.y, n = 128 * blockIdx.x;
    const int mi = (t / 16) * 4, ni = (t % 16) * 4;
    float acc[8][8] = {};
#pragma unroll 1
    for (int base = 0; base < width; base += 16) {
        float vals[8];
        v2::v2_unpack_bf16x8(*reinterpret_cast<const uint4 *>(w + (n + lane) * width + base + k), vals);
        float4 a = {}, b = {};
        if (m + lane < count) {
            const auto *p = reinterpret_cast<const float4 *>(x + (m + lane) * width + base + k);
            a = p[0];
            b = p[1];
        }
        const float inputs[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            lhs[k + j][lane] = inputs[j];
            rhs[k + j][lane] = vals[j];
        }
        __syncthreads();
#pragma unroll 4
        for (int q = 0; q < 16; ++q) {
            const auto u = *reinterpret_cast<const float4 *>(&lhs[q][mi]);
            const auto v = *reinterpret_cast<const float4 *>(&lhs[q][mi + 64]);
            const auto r = *reinterpret_cast<const float4 *>(&rhs[q][ni]);
            const auto s = *reinterpret_cast<const float4 *>(&rhs[q][ni + 64]);
            const float xx[] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
            const float ww[] = {r.x, r.y, r.z, r.w, s.x, s.y, s.z, s.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(xx[i], ww[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = m + mi + i % 4 + 64 * (i / 4);
        if (row < count) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = n + ni + j % 4 + 64 * (j / 4);
                out[row * model_width + col] = v2_bf(acc[i][j] + (bias ? v2_from_bf(bias[col]) : 0.f));
            }
        }
    }
}

class Engine {
    uint8_t *base_ = nullptr;
    backend::Stream stream_{};
    backend::Event start_{}, stop_{};
    std::vector<float> input_;
    ResizeScratch resize_;
    int32_t xy_[2 * tokens]{};
    int rows_ = 0;
    bool vision_ = false;
    float elapsed_ = 0;
    size_t h2d_ = 0;

    const uint16_t *bf(size_t offset) const { return reinterpret_cast<const uint16_t *>(base_ + offset); }

public:
    Engine() = default;
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;
    ~Engine() { reset(); }

    bool active() const { return base_ != nullptr; }
    size_t arena_bytes() const { return active() ? arena_size : 0; }
    float last_ms() const { return elapsed_; }
    size_t last_h2d() const { return h2d_; }
    const float *output() const {
        return rows_ ? reinterpret_cast<const float *>(base_ + file_size + 48181248) : nullptr;
    }

    void reset() noexcept {
        if (start_)
            (void)backend::event_destroy(start_);
        if (stop_)
            (void)backend::event_destroy(stop_);
        if (base_)
            (void)backend::free_device(base_);
        start_ = stop_ = {};
        base_ = nullptr;
        rows_ = 0;
    }

    void init(const char *path, std::string_view parent, backend::Stream stream) {
        if (active())
            throw std::runtime_error("Gemma PDXV already loaded");
        auto bytes = read_bytes(path, file_size);
        validate(bytes, parent);
        input_.resize(tokens * patch_width);
        resize_.init();
        stream_ = stream;
        try {
            PDX_CHECK(backend::malloc_device(reinterpret_cast<void **>(&base_), arena_size));
            PDX_CHECK(backend::memcpy_h2d_async(base_, bytes.data(), bytes.size(), stream_));
            PDX_CHECK(backend::memset_async(base_ + file_size, 0, arena_size - file_size, stream_));
            PDX_CHECK(backend::stream_sync(stream_));
#ifdef __HIP_PLATFORM_AMD__
            PDX_CHECK(hipEventCreate(&start_));
            PDX_CHECK(hipEventCreate(&stop_));
#else
            PDX_CHECK(cudaEventCreate(&start_));
            PDX_CHECK(cudaEventCreate(&stop_));
#endif
        } catch (...) {
            reset();
            throw;
        }
    }

    int image(pdx::image::RgbImageView rgb, int budget = 280) {
        if (!active())
            throw std::runtime_error("Gemma image requires --vision");
        vision_ = true;
        rows_ = 0;
        rows_ = patchify(rgb, budget, input_.data(), xy_, resize_);
        replay();
        return rows_;
    }

    int audio(const uint8_t *bytes, size_t n) {
        if (!active())
            throw std::runtime_error("Gemma audio requires --vision");
        vision_ = false;
        rows_ = 0;
        const auto wav = pdx::audio::parse_wav(bytes, n);
        wav.decode(input_.data(), input_.size());
        rows_ = int(wav.frames());
        replay();
        return rows_;
    }

    void replay() {
        if (!rows_)
            throw std::runtime_error("Gemma MM input missing");
        auto *scratch = base_ + file_size;
        auto *input = reinterpret_cast<float *>(scratch);
        auto *xy = reinterpret_cast<int32_t *>(scratch + 30965760);
        auto *hidden = reinterpret_cast<float *>(scratch + 30978048);
        auto *out = reinterpret_cast<float *>(scratch + 48181248);
        h2d_ = size_t(rows_) * (vision_ ? patch_width : 640) * sizeof(float);
        PDX_CHECK(backend::memcpy_h2d_async(input, input_.data(), h2d_, stream_));
        if (vision_) {
            const size_t bytes = rows_ * 2 * sizeof(int32_t);
            PDX_CHECK(backend::memcpy_h2d_async(xy, xy_, bytes, stream_));
            h2d_ += bytes;
        }
        const dim3 blocks(model_width / 128, (rows_ + 127) / 128);
        PDX_CHECK(backend::event_record(start_, stream_));
        if (vision_) {
            normalize<<<rows_, 256, 0, stream_>>>(input, patch_width, bf(17276416), bf(17290240));
            project<<<blocks, 256, 0, stream_>>>(input, bf(17338368), bf(65536), rows_, patch_width, hidden);
            normalize<<<rows_, 256, 0, stream_>>>(hidden, model_width, bf(17304064), bf(17311744), bf(73216), xy);
            normalize<<<rows_, 256, 0, stream_>>>(hidden, model_width, bf(17319424), bf(17327104));
            normalize<<<rows_, 256, 0, stream_>>>(hidden, model_width, nullptr, nullptr);
            project<<<blocks, 256, 0, stream_>>>(hidden, bf(70422528), nullptr, rows_, model_width, out);
        } else {
            normalize<<<rows_, 256, 0, stream_>>>(input, 640, nullptr, nullptr);
            project<<<blocks, 256, 0, stream_>>>(input, bf(99913728), nullptr, rows_, 640, out);
        }
        PDX_CHECK(backend::event_record(stop_, stream_));
        PDX_CHECK(backend::event_sync(stop_));
#ifdef __HIP_PLATFORM_AMD__
        PDX_CHECK(hipEventElapsedTime(&elapsed_, start_, stop_));
#else
        PDX_CHECK(cudaEventElapsedTime(&elapsed_, start_, stop_));
#endif
    }

    // Offline paired test only. Reuse the exact same output slab as the
    // native splice so the callback receives identical lifetimes and strides.
    void reference(const std::string &path) {
        const auto n = size_t(rows_) * model_width * sizeof(float);
        auto bytes = read_bytes(path.c_str(), n);
        if (bytes.size() != n)
            throw std::runtime_error("wrong Gemma reference embedding size");
        PDX_CHECK(backend::memcpy_h2d_async(base_ + file_size + 48181248, bytes.data(), n, stream_));
        PDX_CHECK(backend::stream_sync(stream_));
    }

    // Only the offline probe reads device results back.
    void dump(const std::string &prefix) const {
        std::vector<float> results(size_t(rows_) * model_width);
        PDX_CHECK(backend::memcpy_d2h_async(results.data(), output(), results.size() * 4, stream_));
        PDX_CHECK(backend::stream_sync(stream_));
        auto write = [&](const char *suffix, const void *data, size_t bytes) {
            std::ofstream f(prefix + suffix, std::ios::binary);
            if (!f.write(static_cast<const char *>(data), bytes).flush())
                throw std::runtime_error("Gemma MM evaluation write failed");
        };
        write(".f32", results.data(), results.size() * 4);
        write(".input", input_.data(), rows_ * (vision_ ? patch_width : 640) * sizeof(float));
        if (vision_)
            write(".xy", xy_, rows_ * 2 * sizeof(int32_t));
    }
};

// Local qualification manifest: one "label budget path" per line (budget 0 = WAV).
template<class Visit>
void fixtures(Engine &mm, const char *manifest_path, Visit visit) {
    std::ifstream manifest(manifest_path);
    if (!manifest)
        throw std::runtime_error("cannot open Gemma MM evaluation files");
    std::string line, label, path;
    int budget, count = 0;
    while (std::getline(manifest, line)) {
        std::istringstream fields(line);
        if (!(fields >> label >> budget >> std::ws) || !std::getline(fields, path) ||
            label.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-") != std::string::npos)
            throw std::runtime_error("bad Gemma MM manifest");
        auto bytes = read_bytes(path.c_str(), budget ? image::kMaxEncodedImageBytes : audio::max_wav_bytes);
        int rows;
        if (budget) {
            auto img = image::decode_image_rgb(bytes.data(), bytes.size());
            rows = mm.image({img.width, img.height, img.rgb.data(), img.rgb.size()}, budget);
        } else {
            rows = mm.audio(bytes.data(), bytes.size());
        }
        visit(label, budget, rows);
        ++count;
    }
    if (!count || !manifest.eof())
        throw std::runtime_error("incomplete Gemma MM manifest");
}

inline int evaluate(Engine &mm, const char *manifest_path, const char *outdir) {
    std::ofstream times(std::string(outdir) + "/timings.txt");
    fixtures(mm, manifest_path, [&](const std::string &label, int, int rows) {
        times << label << ' ' << rows << ' ' << mm.last_h2d() << ' ' << std::setprecision(9) << mm.last_ms();
        for (int i = 0; i < 7; ++i) {
            mm.replay();
            times << ' ' << mm.last_ms();
        }
        times << '\n';
        mm.dump(std::string(outdir) + "/" + label);
    });
    if (!times.flush())
        throw std::runtime_error("incomplete Gemma MM evaluation");
    return 0;
}

// The callback starts fresh for every prompt, consumes an unscaled soft
// span already in text space and returns the last post-softcap vocabulary row.
template<class Callback>
int logits(Engine &mm, const char *manifest_path, const char *outdir, Callback callback) {
    fixtures(mm, manifest_path, [&](const std::string &label, int budget, int rows) {
        const auto prefix = std::string(outdir) + "/" + label;
        auto raw = read_bytes((prefix + ".ids").c_str(), 4096 * sizeof(int));
        if (raw.size() % sizeof(int))
            throw std::runtime_error("bad Gemma MM prompt length");
        std::vector<int> ids(raw.size() / sizeof(int));
        std::memcpy(ids.data(), raw.data(), raw.size());
        const int slot = budget ? 258880 : 258881;
        const int first = int(std::find(ids.begin(), ids.end(), slot) - ids.begin());
        if (first < 1 || first + rows >= int(ids.size()) ||
            ids[first - 1] != (budget ? 255999 : 256000) || ids[first + rows] != (budget ? 258882 : 258883))
            throw std::runtime_error("missing Gemma MM span delimiters");
        for (int i = 0; i < int(ids.size()); ++i) {
            const bool soft = i >= first && i < first + rows;
            if (unsigned(ids[i]) >= 262144 ||
                (soft ? ids[i] != slot : ids[i] == 258880 || ids[i] == 258881))
                throw std::runtime_error("bad Gemma MM token span");
        }
        for (bool reference : {false, true}) {
            if (reference)
                mm.reference(prefix + ".reference");
            std::vector<float> result(262144);
            callback(ids, first, rows, mm.output(), bool(budget), result.data());
            std::ofstream f(prefix + (reference ? ".ref_logits" : ".logits"), std::ios::binary);
            if (!f.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float)).flush())
                throw std::runtime_error("Gemma MM logits write failed");
        }
    });
    return 0;
}

} // namespace pdx::gemma_mm
