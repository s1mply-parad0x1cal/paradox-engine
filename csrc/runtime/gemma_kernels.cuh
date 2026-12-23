#pragma once
#include "pdx_v2_kernels.cuh"

// The tied table stays BF16. Only the input embedding uses the rounded BF16
// scale and BF16 product. Multimodal vectors enter after this operation.
namespace pdx::gemma {
using namespace pdx::v2;
constexpr int hidden = 3840, vocab = 262144;

__global__ void embed(const int *ids, const U16 *table, float *out) {
    const int token = ids[blockIdx.x];
    for (int i = threadIdx.x; i < hidden; i += 256)
        out[blockIdx.x * hidden + i] = v2_bf(v2_from_bf(table[token * hidden + i]) * 62.f);
}

__global__ void norm(const float *x, const U16 *gain, float *dst, int width, bool residual,
                     const U16 *scalar = nullptr) {
    x += blockIdx.x * width;
    dst += blockIdx.x * width;
    float sq = 0;
    for (int i = threadIdx.x; i < width; i += 256)
        sq += x[i] * x[i];
    float inv = rsqrtf(v2_block_sum<256>(sq) / float(width) + 1.e-6f);
    float scale = scalar ? v2_from_bf(*scalar) : 1.f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float y = x[i] * inv * v2_from_bf(gain[i]);
        dst[i] = residual ? (dst[i] + y) * scale : y;
    }
}

__global__ void geglu(const float *gu, float *out, int width) {
    int i = blockIdx.x * 256 + threadIdx.x;
    gu += blockIdx.y * width * 2;
    float x = gu[i];
    out[blockIdx.y * width + i] = .5f * x * (1.f + tanhf(.7978845608028654f *
        (x + .044715f * x * x * x))) * gu[width + i];
}

// One wave owns a vocabulary row, streaming the weights once for all
// speculative slots. The FP32 reduction tree is independent of M.
template<int M>
__global__ void tied_head(const U16 *table, const float *x, float *out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    float acc[M] = {};
#if defined(__gfx1030__)
    // Only the M=5 verify path won all four rotations on Navi 21.
    constexpr int unroll_factor = M == 5 ? 3 : 1;
#pragma unroll unroll_factor
#else
#pragma unroll 1
#endif
    for (int i = lane * 8; i < hidden; i += 256) {
        const uint4 v = *reinterpret_cast<const uint4 *>(table + row * hidden + i);
        const unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v2_from_bf(U16(words[j]));
            const float b = v2_from_bf(U16(words[j] >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                int idx = m * hidden + i + j * 2;
                acc[m] += a * x[idx];
                acc[m] += b * x[idx + 1];
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float score = v2_warp_sum(acc[m]);
        if (lane == 0)
            out[m * vocab + row] = 30.f * tanhf(score / 30.f);
    }
}

__global__ void save_prefix(const float *hidden_row, float *last, Cursor *cursor, int end) {
    for (int i = threadIdx.x; i < hidden; i += 256)
        last[i] = hidden_row[i];
    if (threadIdx.x == 0)
        cursor->pos = end;
}
} // namespace pdx::gemma
