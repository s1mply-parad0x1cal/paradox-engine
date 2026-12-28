#pragma once

#include "gemma_mm.h"
#include "v2_device_primitives.cuh"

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

void Engine::reset() noexcept {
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

void Engine::init(const char *path, std::string_view parent, backend::Stream stream) {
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

int Engine::image(pdx::image::RgbImageView rgb, int budget) {
    if (!active())
        throw std::runtime_error("Gemma image requires --vision");
    vision_ = true;
    rows_ = 0;
    rows_ = patchify(rgb, budget, input_.data(), xy_, resize_);
    replay();
    return rows_;
}

int Engine::audio(const uint8_t *bytes, size_t n) {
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

void Engine::replay() {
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
void Engine::reference(const std::string &path) {
    const auto n = size_t(rows_) * model_width * sizeof(float);
    auto bytes = read_bytes(path.c_str(), n);
    if (bytes.size() != n)
        throw std::runtime_error("wrong Gemma reference embedding size");
    PDX_CHECK(backend::memcpy_h2d_async(base_ + file_size + 48181248, bytes.data(), n, stream_));
    PDX_CHECK(backend::stream_sync(stream_));
}

// Only the offline probe reads device results back.
void Engine::dump(const std::string &prefix) const {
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

} // namespace pdx::gemma_mm
