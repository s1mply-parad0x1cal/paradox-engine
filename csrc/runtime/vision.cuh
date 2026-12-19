#pragma once
#include "../common/image_io.h"
#include "../common/pdx_math.h"
#include "../common/pdxv_image.h"
#include "pdx_v2_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace pdx::vision {

#ifdef __HIP_PLATFORM_AMD__
using vis_stream_t = hipStream_t;
inline void vis_check(hipError_t err, const char *what) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
}
inline void vis_malloc(void **p, size_t n) { vis_check(hipMalloc(p, n), "hipMalloc VISION_ARENA"); }
inline void vis_free(void *p) { if (p) (void)hipFree(p); }
inline void vis_h2d(void *dst, const void *src, size_t n) { vis_check(hipMemcpy(dst, src, n, hipMemcpyHostToDevice), "hipMemcpy H2D"); }
inline void vis_d2h(void *dst, const void *src, size_t n) { vis_check(hipMemcpy(dst, src, n, hipMemcpyDeviceToHost), "hipMemcpy D2H"); }
inline void vis_memset(void *dst, int val, size_t n, vis_stream_t s) { vis_check(hipMemsetAsync(dst, val, n, s), "hipMemsetAsync"); }
inline void vis_sync(vis_stream_t s) { vis_check(hipStreamSynchronize(s), "hipStreamSynchronize"); }
inline void vis_device_sync() { vis_check(hipDeviceSynchronize(), "hipDeviceSynchronize"); }
inline void vis_set_device(int dev) { if (dev >= 0) vis_check(hipSetDevice(dev), "hipSetDevice"); }
PDX_DEVICE float vis_f16_to_f32(uint16_t u) {
    union { uint16_t bits; _Float16 h; } c{u};
    return float(c.h);
}
PDX_DEVICE uint16_t vis_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}
PDX_DEVICE float vis_bf16_to_f32(uint16_t u) {
    return __uint_as_float(uint32_t(u) << 16);
}
#else
using vis_stream_t = cudaStream_t;
inline void vis_check(cudaError_t err, const char *what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
inline void vis_malloc(void **p, size_t n) { vis_check(cudaMalloc(p, n), "cudaMalloc VISION_ARENA"); }
inline void vis_free(void *p) { if (p) (void)cudaFree(p); }
inline void vis_h2d(void *dst, const void *src, size_t n) { vis_check(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice), "cudaMemcpy H2D"); }
inline void vis_d2h(void *dst, const void *src, size_t n) { vis_check(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost), "cudaMemcpy D2H"); }
inline void vis_memset(void *dst, int val, size_t n, vis_stream_t s) { vis_check(cudaMemsetAsync(dst, val, n, s), "cudaMemsetAsync"); }
inline void vis_sync(vis_stream_t s) { vis_check(cudaStreamSynchronize(s), "cudaStreamSynchronize"); }
inline void vis_device_sync() { vis_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }
inline void vis_set_device(int dev) { if (dev >= 0) vis_check(cudaSetDevice(dev), "cudaSetDevice"); }
PDX_DEVICE float vis_f16_to_f32(uint16_t u) { return __half2float(__ushort_as_half(u)); }
PDX_DEVICE uint16_t vis_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}
PDX_DEVICE float vis_bf16_to_f32(uint16_t u) {
    return __uint_as_float(uint32_t(u) << 16);
}
#endif

// ---------------------------------------------------------------------------
// Device Kernels (zero spills, masked warps, zero dynamic allocations)
// ---------------------------------------------------------------------------

PDX_DEVICE float vis_portable_tanh(float x) {
    float ax = fabsf(x);
    if (ax > 10.0f)
        return (x < 0.0f) ? -1.0f : 1.0f;
    float e2 = pdx::portable_exp(-2.0f * ax);
    float r = (1.0f - e2) / (1.0f + e2);
    return (x < 0.0f) ? -r : r;
}

PDX_DEVICE float vis_portable_erf(float x) {
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) *
                         t * pdx::portable_exp(-ax * ax);
    return (x < 0.0f) ? -y : y;
}

// Unpack row-packed Q6 ([rows, blocks, 24] u32 + [rows, blocks] f16 scales) into FP32 [tile_rows, cols_pad]
// Grid: dim3(blocks, tile_rows), Block: 128 threads (1 weight per thread, w[24] staged in smem).
__global__ void vis_dequant_r24_f32_k(
    const uint32_t *words, const uint16_t *scales, float *out_f32,
    int row_start, int tile_rows, int blocks, int cols_pad) {
    __shared__ uint32_t sw[24];
    const int kb = int(blockIdx.x);
    const int r = row_start + int(blockIdx.y);
    const int t = int(threadIdx.x);
    const int wr = (r * blocks + kb);
    if (t < 24)
        sw[t] = words[wr * 24 + t];
    __syncthreads();

    const int bit = t * 6;
    const int wi = bit >> 5;
    const int rem = bit & 31;
    uint32_t u6;
    if (rem <= 26) {
        u6 = (sw[wi] >> (26 - rem)) & 63u;
    } else {
        uint32_t hi = (sw[wi] & ((1u << (32 - rem)) - 1u)) << (rem - 26);
        uint32_t lo = sw[wi + 1] >> (58 - rem);
        u6 = hi | lo;
    }
    int32_t q = int32_t(u6 << 26) >> 26;
    float s = vis_f16_to_f32(scales[wr]);
    out_f32[int(blockIdx.y) * cols_pad + kb * 128 + t] = float(q) * s;
}

PDX_DEVICE uint32_t vis_extract_s16_r16(const uint32_t *sw, int p_bits) {
    const int wi = p_bits >> 5;
    const int rem = p_bits & 31;
    if (rem == 0)
        return sw[wi - 1] & 0xFFFFu;
    const int prev_i = (wi == 0) ? 15 : (wi - 1);
    return ((sw[prev_i] << rem) | (sw[wi] >> (32 - rem))) & 0xFFFFu;
}

// Fused coalesced rate=16 trellis unpack + 128-pt FWHT + inverse diagonal * sign.
// Grid: dim3(blocks, tile_rows / 32), Block: 128 threads (4 warps of 32).
__global__ void vis_unpack_r16_fwht128_f32_k(
    const uint32_t *words, const uint16_t *scales, const float *transform_blob,
    float *out_f32, int tile_start, int total_tiles, int blocks, int cols_pad) {
    __shared__ uint32_t sw[32][17];
    __shared__ float ssc[32];
    __shared__ float sbuf[4][128];

    const int kb = int(blockIdx.x);
    const int local_tile = int(blockIdx.y);
    const int phys_tile = tile_start + local_tile;
    const int t = int(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;

    const uint32_t *tile_ptr = words + ((kb * total_tiles + phys_tile) * 16) * 32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = j * 128 + t;
        sw[idx & 31][idx >> 5] = tile_ptr[idx];
    }
    if (t < 32)
        ssc[t] = vis_f16_to_f32(scales[(kb * total_tiles + phys_tile) * 32 + t]);
    __syncthreads();

    const auto *bits = reinterpret_cast<const uint8_t *>(transform_blob + cols_pad);
    float ds[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int col = kb * 128 + u * 32 + lane;
        const float sgn = ((bits[col >> 3] >> (col & 7)) & 1u) ? -1.0f : 1.0f;
        ds[u] = transform_blob[col] * sgn;
    }

    #pragma unroll 1
    for (int p = 0; p < 8; ++p) {
        const int r_in_tile = p * 4 + warp;
        const float sc = ssc[r_in_tile];
        const int base = lane * 16;
        const uint32_t s0 = vis_extract_s16_r16(sw[r_in_tile], base + 4);
        const uint32_t s1 = vis_extract_s16_r16(sw[r_in_tile], base + 8);
        const uint32_t s2 = vis_extract_s16_r16(sw[r_in_tile], base + 12);
        const uint32_t s3 = vis_extract_s16_r16(sw[r_in_tile], base + 16);
        sbuf[warp][lane * 4 + 0] = float(pdx::decode_1mad_i8(s0)) * sc;
        sbuf[warp][lane * 4 + 1] = float(pdx::decode_1mad_i8(s1)) * sc;
        sbuf[warp][lane * 4 + 2] = float(pdx::decode_1mad_i8(s2)) * sc;
        sbuf[warp][lane * 4 + 3] = float(pdx::decode_1mad_i8(s3)) * sc;
        __syncthreads();

        #pragma unroll 1
        for (int step = 1; step < 128; step <<= 1) {
            float v[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = lane + u * 32;
                const float a = sbuf[warp][k];
                const float b = sbuf[warp][k ^ step];
                v[u] = ((k & step) == 0) ? (a + b) : (b - a);
            }
            __syncthreads();
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = lane + u * 32;
                sbuf[warp][k] = v[u];
            }
            __syncthreads();
        }

        float *row_out = out_f32 + size_t(local_tile * 32 + r_in_tile) * size_t(cols_pad) + kb * 128;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int k = lane + u * 32;
            row_out[k] = sbuf[warp][k] * ds[u];
        }
        __syncthreads();
    }
}

// Apply 128-pt FWHT + inverse diagonal * sign in shared memory to produce FP32 [tile_rows, cols_pad].
// Grid: dim3(blocks, tile_rows), Block: 128.
__global__ void vis_fwht128_scale_f32_k(
    const float *tmp_f32, const float *transform_blob, float *out_f32, int blocks, int cols_pad) {
    __shared__ float buf[128];
    const int kb = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int k = int(threadIdx.x);
    const int col = kb * 128 + k;
    buf[k] = tmp_f32[r * cols_pad + col];
    __syncthreads();

    #pragma unroll 1
    for (int step = 1; step < 128; step <<= 1) {
        const float a = buf[k];
        const float b = buf[k ^ step];
        __syncthreads();
        buf[k] = ((k & step) == 0) ? (a + b) : (b - a);
        __syncthreads();
    }
    const float diag = transform_blob[col];
    const auto *bits = reinterpret_cast<const uint8_t *>(transform_blob + cols_pad);
    const float sgn = ((bits[col >> 3] >> (col & 7)) & 1u) ? -1.0f : 1.0f;
    out_f32[r * cols_pad + col] = buf[k] * diag * sgn;
}

// Vectorized 64x64 shared-memory register-tiled FP32 GEMM (4x4 outputs/thread, BK=16, float4 LDS/LDG):
// Out[M, out_stride] = X_chunk[M, K_act] @ W_tile_f32[tile_rows, K_pad]^T (+ bias).
// Grid: dim3((tile_rows + 63) / 64, (M + 63) / 64), Block: dim3(16, 16).
__global__ void vis_matmul_f32w_tile_k(
    const float *X, const float *W_f32, const void *bias, bool bias_is_f16,
    float *Out, int M, int K_act, int K_pad, int row_start, int tile_rows, int out_stride, int act_mode) {
    __shared__ alignas(16) float As_T[16][68];
    __shared__ alignas(16) float Bs[16][68];
    const int tx = int(threadIdx.x); // 0..15
    const int ty = int(threadIdx.y); // 0..15
    const int tid = ty * 16 + tx;    // 0..255
    const int m0 = int(blockIdx.y) * 64;
    const int n0 = int(blockIdx.x) * 64;
    const int ld_r = tid >> 2;       // 0..63
    const int ld_c4 = (tid & 3) * 4; // 0, 4, 8, 12
    const bool x_vec4 = ((K_act & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
    const bool w_vec4 = ((K_act & 3) == 0) && ((K_pad & 3) == 0) && ((reinterpret_cast<uintptr_t>(W_f32) & 15u) == 0);

    float acc[4][4] = {{0.0f}};
    const int k_tiles = (K_act + 15) / 16;

    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int gk = kt * 16 + ld_c4;
        const int gm = m0 + ld_r;
        float4 xv = {0.0f, 0.0f, 0.0f, 0.0f};
        if (gm < M) {
            if (x_vec4 && gk + 3 < K_act) {
                xv = *reinterpret_cast<const float4 *>(&X[size_t(gm) * size_t(K_act) + gk]);
            } else {
                const float *xr = X + size_t(gm) * size_t(K_act) + gk;
                if (gk < K_act) xv.x = xr[0];
                if (gk + 1 < K_act) xv.y = xr[1];
                if (gk + 2 < K_act) xv.z = xr[2];
                if (gk + 3 < K_act) xv.w = xr[3];
            }
        }
        As_T[ld_c4 + 0][ld_r] = xv.x;
        As_T[ld_c4 + 1][ld_r] = xv.y;
        As_T[ld_c4 + 2][ld_r] = xv.z;
        As_T[ld_c4 + 3][ld_r] = xv.w;

        const int rn = n0 + ld_r;
        float4 wv = {0.0f, 0.0f, 0.0f, 0.0f};
        if (rn < tile_rows) {
            if (w_vec4 && gk + 3 < K_act) {
                wv = *reinterpret_cast<const float4 *>(&W_f32[size_t(rn) * size_t(K_pad) + gk]);
            } else {
                const float *wr = W_f32 + size_t(rn) * size_t(K_pad) + gk;
                if (gk < K_act) wv.x = wr[0];
                if (gk + 1 < K_act) wv.y = wr[1];
                if (gk + 2 < K_act) wv.z = wr[2];
                if (gk + 3 < K_act) wv.w = wr[3];
            }
        }
        Bs[ld_c4 + 0][ld_r] = wv.x;
        Bs[ld_c4 + 1][ld_r] = wv.y;
        Bs[ld_c4 + 2][ld_r] = wv.z;
        Bs[ld_c4 + 3][ld_r] = wv.w;
        __syncthreads();

        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            const float4 a = *reinterpret_cast<const float4 *>(&As_T[k][ty * 4]);
            const float4 b = *reinterpret_cast<const float4 *>(&Bs[k][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                #pragma unroll
                for (int v = 0; v < 4; ++v)
                    acc[u][v] = fmaf(av[u], bv[v], acc[u][v]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int r_loc = n0 + tx * 4 + v;
        if (r_loc >= tile_rows)
            continue;
        const int r_glob = row_start + r_loc;
        float bv = 0.0f;
        if (bias != nullptr) {
            bv = bias_is_f16 ? vis_f16_to_f32(static_cast<const uint16_t *>(bias)[r_glob])
                             : static_cast<const float *>(bias)[r_glob];
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int gm = m0 + ty * 4 + u;
            if (gm < M) {
                float val = acc[u][v] + bv;
                if (act_mode == 1) { // GELU erf
                    val = 0.5f * val * (1.0f + vis_portable_erf(val * 0.7071067811865475f));
                } else if (act_mode == 2) { // GELU tanh
                    float t = 0.7978845608028654f * (val + 0.044715f * val * val * val);
                    val = 0.5f * val * (1.0f + vis_portable_tanh(t));
                }
                Out[size_t(gm) * size_t(out_stride) + r_glob] = val;
            }
        }
    }
}

__global__ void vis_f32_to_bf16_arr_k(const float *src, uint16_t *dst, int n) {
    int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n)
        dst[i] = vis_f32_to_bf16_rn(src[i]);
}

__global__ void vis_add_resid_chunk_k(float *dst, const float *delta, int row_off, int rows, int cols) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx < rows * cols)
        dst[row_off * cols + idx] += delta[idx];
}

// Block-128 FWHT + symmetric Q8 quantization for immutable per-layer LN1 snapshots when multi-tile
// attention cannot fit a full FP32 LN1 buffer alongside K/V tiles inside VISION_SCRATCH.
// Grid: dim3(blocks, rows), Block: 128.
__global__ void vis_quantize_q8_128_k(
    const float *src_f32, int8_t *dst_q8, float *dst_scale, int row_off, int rows, int dim) {
    __shared__ float sbuf[128];
    __shared__ float smax[128];
    const int kb = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (r >= rows)
        return;
    const int blocks = (dim + 127) / 128;
    const int col = kb * 128 + tid;
    sbuf[tid] = (col < dim) ? src_f32[size_t(r) * size_t(dim) + col] : 0.0f;
    __syncthreads();
    #pragma unroll 1
    for (int step = 1; step < 128; step <<= 1) {
        const float a = sbuf[tid];
        const float b = sbuf[tid ^ step];
        __syncthreads();
        sbuf[tid] = ((tid & step) == 0) ? (a + b) : (b - a);
        __syncthreads();
    }
    const float val = sbuf[tid];
    smax[tid] = fabsf(val);
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s)
            smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float amax = smax[0];
    const float q_scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (col < dim) {
        float qf = rintf(val * inv_scale);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        dst_q8[size_t(row_off + r) * size_t(dim) + col] = static_cast<int8_t>(int(qf));
    }
    if (tid == 0)
        dst_scale[size_t(row_off + r) * size_t(blocks) + kb] = q_scale * (1.0f / 128.0f);
}

// Grid: dim3(blocks, rows), Block: 128.
__global__ void vis_dequant_q8_128_k(
    const int8_t *src_q8, const float *src_scale, float *dst_f32, int row_off, int rows, int dim) {
    __shared__ float sbuf[128];
    const int kb = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (r >= rows)
        return;
    const int blocks = (dim + 127) / 128;
    const int col = kb * 128 + tid;
    const float sc = src_scale[size_t(row_off + r) * size_t(blocks) + kb];
    sbuf[tid] = (col < dim) ? (float(src_q8[size_t(row_off + r) * size_t(dim) + col]) * sc) : 0.0f;
    __syncthreads();
    #pragma unroll 1
    for (int step = 1; step < 128; step <<= 1) {
        const float a = sbuf[tid];
        const float b = sbuf[tid ^ step];
        __syncthreads();
        sbuf[tid] = ((tid & step) == 0) ? (a + b) : (b - a);
        __syncthreads();
    }
    if (col < dim)
        dst_f32[size_t(r) * size_t(dim) + col] = sbuf[tid];
}

__global__ void vis_geglu_tanh_mul_k(const float *gate_pre, float *up_in_place, int n) {
    int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n)
        return;
    float g = gate_pre[i];
    float u = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    float gelu = 0.5f * g * (1.0f + vis_portable_tanh(u));
    up_in_place[i] *= gelu;
}

// Generic RMSNorm / LayerNorm over [rows, dim] chunk: FP32 src, gamma f32 or f16, beta f32 or f16.
// Grid: rows, Block: 256.
__global__ void vis_norm_k(
    const float *src, float *dst, const void *gamma, bool gamma_f16, const void *beta, bool beta_f16,
    int row_off, int rows, int dim, float eps, bool do_layernorm) {
    const int r = int(blockIdx.x);
    if (r >= rows)
        return;
    const int t = int(threadIdx.x);
    const int base = (row_off + r) * dim;

    float sum = 0.0f;
    if (do_layernorm) {
        #pragma unroll 1
        for (int c = t; c < dim; c += int(blockDim.x))
            sum += src[base + c];
        sum = pdx::v2::v2_block_sum<256>(sum);
    }
    const float mean = do_layernorm ? (sum / float(dim)) : 0.0f;

    float sq = 0.0f;
    #pragma unroll 1
    for (int c = t; c < dim; c += int(blockDim.x)) {
        float v = src[base + c] - mean;
        sq += v * v;
    }
    sq = pdx::v2::v2_block_sum<256>(sq);
    const float inv = pdx::portable_rsqrt(sq / float(dim) + eps);

    const float *gf = static_cast<const float *>(gamma);
    const uint16_t *gh = static_cast<const uint16_t *>(gamma);
    const float *bf = static_cast<const float *>(beta);
    const uint16_t *bh = static_cast<const uint16_t *>(beta);
    #pragma unroll 1
    for (int c = t; c < dim; c += int(blockDim.x)) {
        float v = (src[base + c] - mean) * inv;
        if (gamma != nullptr)
            v *= (gamma_f16 ? vis_f16_to_f32(gh[c]) : gf[c]);
        if (beta != nullptr)
            v += (beta_f16 ? vis_f16_to_f32(bh[c]) : bf[c]);
        dst[r * dim + c] = v;
    }
}

// Per-head RMSNorm on [rows, nh * hd] (Gemma4 Q/K norm with weight, V norm unscaled). Grid: rows * nh, Block: 32.
__global__ void vis_head_rmsnorm_k(float *data, const float *gamma, int rows, int nh, int hd, float eps) {
    const int idx = int(blockIdx.x);
    if (idx >= rows * nh)
        return;
    const int t = int(threadIdx.x);
    float *vec = data + idx * hd;
    float sq = 0.0f;
    #pragma unroll 1
    for (int c = t; c < hd; c += 32) {
        float v = vec[c];
        sq += v * v;
    }
    sq = pdx::v2::v2_warp_sum(sq);
    const float inv = pdx::portable_rsqrt(sq / float(hd) + eps);
    #pragma unroll 1
    for (int c = t; c < hd; c += 32) {
        float v = vec[c] * inv;
        if (gamma != nullptr)
            v *= gamma[c];
        vec[c] = v;
    }
}

// Unified 2D RoPE on [rows, nh, hd] (mode: 0=GEMMA4_NEOX, 1=QWEN_MROPE, 2=PE_PAIR)
// inv_freq contains hd/4 (mode 0,2) or hd/4 (mode 1) precomputed double frequencies. Zero stack frame.
// Grid: dim3(rows, nh), Block: 64.
__global__ void vis_rope_2d_k(
    float *buf, const int32_t *pos_a, const int32_t *pos_b, const double *inv_freq, int row_off,
    int nh, int hd, int mode) {
    const int r = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int t = int(threadIdx.x);
    float *v = buf + (r * nh + h) * hd;
    const int tok = row_off + r;
    const double pa = double(pos_a[tok]);
    const double pb = double(pos_b[tok]);

    const int half = hd / 2;
    const int qtr = half / 2;
    if (t >= half)
        return;

    if (mode == 0) { // GEMMA4 NeoX on two halves [0..half), [half..hd)
        const bool second = (t >= qtr);
        const int k = second ? (t - qtr) : t;
        const double pos = second ? pb : pa;
        const int base = second ? half : 0;
        float s, c;
        pdx::portable_sincos(pos * inv_freq[k], s, c);
        float x1 = v[base + k], x2 = v[base + qtr + k];
        v[base + k] = x1 * c - x2 * s;
        v[base + qtr + k] = x2 * c + x1 * s;
    } else if (mode == 1) { // QWEN_MROPE: pa=pos_y, pb=pos_x, pairs (i, i + hd/2)
        const bool is_x = (t >= qtr);
        const int p = is_x ? (t - qtr) : t;
        const double pos = is_x ? pb : pa;
        float s, c;
        pdx::portable_sincos(pos * inv_freq[p], s, c);
        float x0 = v[t], x1 = v[t + half];
        v[t] = x0 * c - x1 * s;
        v[t + half] = x0 * s + x1 * c;
    } else { // PE_VIT: pair rotation (2k, 2k+1) inside each half
        const bool second = (t >= qtr);
        const int k = second ? (t - qtr) : t;
        const double pos = second ? pb : pa;
        const int i0 = (second ? half : 0) + 2 * k;
        float s, c;
        pdx::portable_sincos(pos * inv_freq[k], s, c);
        float x0 = v[i0], x1 = v[i0 + 1];
        v[i0] = x0 * c - x1 * s;
        v[i0 + 1] = x0 * s + x1 * c;
    }
}

// Copy K/V chunks from interleaved QKV into K_tile/V_tile [kv_tile, nh*hd] FP32
__global__ void vis_scatter_qkv_qwen_k(
    const float *qkv, int dst_row_off, int chunk_rows, int n_embd,
    float *K_tile, float *V_tile) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= chunk_rows * n_embd)
        return;
    int r = idx / n_embd;
    int c = idx - r * n_embd;
    int src_row = r * (3 * n_embd);
    int g = (dst_row_off + r) * n_embd + c;
    K_tile[g] = qkv[src_row + n_embd + c];
    V_tile[g] = qkv[src_row + 2 * n_embd + c];
}

__global__ void vis_extract_q_qwen_k(const float *qkv, float *Q_out, int rows, int n_embd) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= rows * n_embd)
        return;
    int r = idx / n_embd;
    int c = idx - r * n_embd;
    Q_out[idx] = qkv[r * (3 * n_embd) + c];
}

__global__ void vis_copy_f32_slice_k(const float *src_chunk, float *dst_all, int row_off, int rows, int n_embd) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx < rows * n_embd)
        dst_all[row_off * n_embd + idx] = src_chunk[idx];
}

// Shared-memory tiled FlashAttention-2 in FP32 (BQ=32, BK=16, Block=256, 0 warp intrinsics).
// Grid: dim3((chunk_rows + 31) / 32, nh), Block: 256. Handles hd up to 128.
// Uses CTA-wide binary search on monotonically non-decreasing win_id[] when window-masked.
template<int Dim = 0>
__global__ void vis_flash_attn_k(
    const float *Q_chunk, const float *K_tile, const float *V_tile,
    const int32_t *win_id, float *ctx_chunk, float *m_buf, float *l_buf,
    int chunk_off, int chunk_rows, int k_off, int k_len, bool is_first_k, bool is_last_k,
    int nh, int n_kv_heads, int runtime_hd, float scale) {
    constexpr int stride = Dim ? Dim : 128;
    const int hd = Dim ? Dim : runtime_hd;
    // Adjacent lanes read different K rows at the same dimension. An odd
    // float4 pitch distributes them over LDS banks. Preserve the original
    // reduction order and the generic path for arbitrary head widths.
    __shared__ alignas(16) float Qs[32][stride];
    __shared__ alignas(16) float KV[16][Dim ? Dim + 4 : stride];
    __shared__ float Ps[32][17];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];
    __shared__ int s_qwin[32];
    __shared__ int s_kwin[16];

    const int q0 = int(blockIdx.x) * 32;
    const int h = int(blockIdx.y);
    const int kv_h = (h * n_kv_heads) / nh;
    const int tid = int(threadIdx.x); // 0..255
    const int n_embd = nh * hd;
    const int kv_embd = n_kv_heads * hd;
    const int hd_pad4 = (hd + 3) & ~3;
    const int col4 = tid & 31;     // 0..31 -> d_base = 0,4,..,124
    const int q_grp = tid >> 5;    // 0..7 -> rows q_grp*4 + 0..3
    const int d_base = col4 * 4;

    // Load Qs[32][stride] cooperatively (4 rows per q_grp, 4 dims per thread)
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = q_grp * 4 + u;
        const int qr = q0 + r;
        float4 qv = {0.0f, 0.0f, 0.0f, 0.0f};
        if (qr < chunk_rows && d_base < hd) {
            const float *qp = Q_chunk + size_t(qr) * size_t(n_embd) + h * hd + d_base;
            qv.x = qp[0];
            if (d_base + 1 < hd) qv.y = qp[1];
            if (d_base + 2 < hd) qv.z = qp[2];
            if (d_base + 3 < hd) qv.w = qp[3];
        }
        if (d_base < stride) *reinterpret_cast<float4 *>(&Qs[r][d_base]) = qv;
    }

    float4 o[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = q_grp * 4 + u;
        const int qr = q0 + r;
        float4 ov = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_first_k && qr < chunk_rows && d_base < hd) {
            const float *cp = ctx_chunk + size_t(qr) * size_t(n_embd) + h * hd + d_base;
            ov.x = cp[0];
            if (d_base + 1 < hd) ov.y = cp[1];
            if (d_base + 2 < hd) ov.z = cp[2];
            if (d_base + 3 < hd) ov.w = cp[3];
        }
        o[u] = ov;
    }

    if (tid < 32) {
        const int qr = q0 + tid;
        if (qr < chunk_rows) {
            s_m[tid] = is_first_k ? -1e30f : m_buf[qr * nh + h];
            s_l[tid] = is_first_k ? 0.0f : l_buf[qr * nh + h];
            s_qwin[tid] = win_id ? win_id[chunk_off + qr] : 0;
        } else {
            s_m[tid] = -1e30f;
            s_l[tid] = 0.0f;
            s_qwin[tid] = -1;
        }
        s_alpha[tid] = 1.0f;
    }

    int kt_beg = 0;
    int kt_end = k_len;
    if (win_id != nullptr && q0 < chunk_rows && k_len > 0) {
        const int q_last = min(chunk_rows - 1, q0 + 31);
        const int win_min = win_id[chunk_off + q0];
        const int win_max = win_id[chunk_off + q_last];
        if (win_id[k_off] > win_max || win_id[k_off + k_len - 1] < win_min) {
            kt_beg = 0;
            kt_end = 0;
        } else {
            int lo = 0, hi = k_len;
            #pragma unroll 1
            for (int it = 0; it < 15 && lo < hi; ++it) {
                int mid = (lo + hi) >> 1;
                if (win_id[k_off + mid] < win_min)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            kt_beg = lo;
            lo = kt_beg;
            hi = k_len;
            #pragma unroll 1
            for (int it = 0; it < 15 && lo < hi; ++it) {
                int mid = (lo + hi) >> 1;
                if (win_id[k_off + mid] <= win_max)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            kt_end = lo;
        }
    } else if (q0 >= chunk_rows) {
        kt_beg = 0;
        kt_end = 0;
    }
    __syncthreads();

    const int qi0 = tid >> 4; // 0..15
    const int kj = tid & 15;  // 0..15
    const int ld_kr = tid >> 5;   // 0..7
    const int ld_kd = (tid & 31) * 4;

    #pragma unroll 1
    for (int kb = kt_beg; kb < kt_end; kb += 16) {
        // 1. Load K_tile[kb..kb+15] into KV[16][Dim ? Dim + 4 : stride]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int kr = ld_kr + s * 8;
            const int gk = kb + kr;
            float4 kv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gk < kt_end && ld_kd < hd) {
                const float *kp = K_tile + size_t(gk) * size_t(kv_embd) + kv_h * hd + ld_kd;
                kv.x = kp[0];
                if (ld_kd + 1 < hd) kv.y = kp[1];
                if (ld_kd + 2 < hd) kv.z = kp[2];
                if (ld_kd + 3 < hd) kv.w = kp[3];
            }
            if (ld_kd < stride) *reinterpret_cast<float4 *>(&KV[kr][ld_kd]) = kv;
        }
        if (tid < 16) {
            const int gk = kb + tid;
            s_kwin[tid] = (gk < kt_end) ? (win_id ? win_id[k_off + gk] : 0) : -2;
        }
        __syncthreads();

        // 2. Compute Q @ K^T scores for (qi0, kj) and (qi0 + 16, kj)
        const bool kv_valid = (kb + kj < kt_end);
        const int kw = s_kwin[kj];
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < hd_pad4; d += 4) {
            const float4 k4 = *reinterpret_cast<const float4 *>(&KV[kj][d]);
            const float4 q04 = *reinterpret_cast<const float4 *>(&Qs[qi0][d]);
            const float4 q14 = *reinterpret_cast<const float4 *>(&Qs[qi0 + 16][d]);
            s0 = fmaf(q04.x, k4.x, s0);
            s0 = fmaf(q04.y, k4.y, s0);
            s0 = fmaf(q04.z, k4.z, s0);
            s0 = fmaf(q04.w, k4.w, s0);
            s1 = fmaf(q14.x, k4.x, s1);
            s1 = fmaf(q14.y, k4.y, s1);
            s1 = fmaf(q14.z, k4.z, s1);
            s1 = fmaf(q14.w, k4.w, s1);
        }
        const bool ok0 = kv_valid && (q0 + qi0 < chunk_rows) && (!win_id || s_qwin[qi0] == kw);
        const bool ok1 = kv_valid && (q0 + qi0 + 16 < chunk_rows) && (!win_id || s_qwin[qi0 + 16] == kw);
        Ps[qi0][kj] = ok0 ? (s0 * scale) : -1e30f;
        Ps[qi0 + 16][kj] = ok1 ? (s1 * scale) : -1e30f;
        __syncthreads();

        // 3. Overlap online softmax update (tid < 32) with V_tile load (all 256 threads)
        if (tid < 32) {
            float m_blk = -1e30f;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                m_blk = fmaxf(m_blk, Ps[tid][j]);
            if (m_blk <= -1e29f) {
                s_alpha[tid] = 1.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    Ps[tid][j] = 0.0f;
            } else {
                const float m_old = s_m[tid];
                const float m_new = fmaxf(m_old, m_blk);
                const float alpha = (m_old <= -1e29f) ? 0.0f : expf(m_old - m_new);
                float l_add = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float sc = Ps[tid][j];
                    const float pv = (sc <= -1e29f) ? 0.0f : expf(sc - m_new);
                    Ps[tid][j] = pv;
                    l_add += pv;
                }
                s_l[tid] = s_l[tid] * alpha + l_add;
                s_m[tid] = m_new;
                s_alpha[tid] = alpha;
            }
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int vr = ld_kr + s * 8;
            const int gk = kb + vr;
            float4 vv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gk < kt_end && ld_kd < hd) {
                const float *vp = V_tile + size_t(gk) * size_t(kv_embd) + kv_h * hd + ld_kd;
                vv.x = vp[0];
                if (ld_kd + 1 < hd) vv.y = vp[1];
                if (ld_kd + 2 < hd) vv.z = vp[2];
                if (ld_kd + 3 < hd) vv.w = vp[3];
            }
            if (ld_kd < stride) *reinterpret_cast<float4 *>(&KV[vr][ld_kd]) = vv;
        }
        __syncthreads();

        // 4. Rescale and accumulate P @ V into registers
        if (d_base < hd) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float a = s_alpha[q_grp * 4 + u];
                o[u].x *= a;
                o[u].y *= a;
                o[u].z *= a;
                o[u].w *= a;
            }
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                const float4 v4 = *reinterpret_cast<const float4 *>(&KV[j][d_base]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float p = Ps[q_grp * 4 + u][j];
                    o[u].x = fmaf(p, v4.x, o[u].x);
                    o[u].y = fmaf(p, v4.y, o[u].y);
                    o[u].z = fmaf(p, v4.z, o[u].z);
                    o[u].w = fmaf(p, v4.w, o[u].w);
                }
            }
        }
        __syncthreads();
    }

    if (d_base < hd) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = q_grp * 4 + u;
            const int qr = q0 + r;
            if (qr < chunk_rows) {
                const float inv_l = is_last_k ? ((s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f) : 1.0f;
                float *cp = ctx_chunk + size_t(qr) * size_t(n_embd) + h * hd + d_base;
                cp[0] = o[u].x * inv_l;
                if (d_base + 1 < hd) cp[1] = o[u].y * inv_l;
                if (d_base + 2 < hd) cp[2] = o[u].z * inv_l;
                if (d_base + 3 < hd) cp[3] = o[u].w * inv_l;
            }
        }
    }
    if (!is_last_k && tid < 32 && q0 + tid < chunk_rows) {
        const int qr = q0 + tid;
        m_buf[qr * nh + h] = s_m[tid];
        l_buf[qr * nh + h] = s_l[tid];
    }
}

// Only specialize aligned checkpoint layouts. The generic fallback also
// covers non-multiple-of-four dimensions and Gemma.
static inline void vis_tiled_attention(
    const float *q, const float *k, const float *v, const int32_t *windows,
    float *out, float *maxima, float *denoms, int c0, int cn, int k0, int kn,
    bool first, bool last, int heads, int hd, float scale, vis_stream_t stream) {
    auto launch = [&]<int Dim>() {
        vis_flash_attn_k<Dim><<<dim3((cn + 31) / 32, heads), 256, 0, stream>>>(
            q, k, v, windows, out, maxima, denoms, c0, cn, k0, kn, first, last, heads, heads, hd, scale);
    };
    if (hd == 72) launch.template operator()<72>();
    else if (hd == 96) launch.template operator()<96>();
    else launch.template operator()<0>();
}

// Gemma4 PatchEmbedder + PosTable (RGB CHW [3, H, W] -> x[n_p, H])
__global__ void vis_patch_gemma4_k(
    const float *chw, const uint16_t *pe_w, const uint16_t *pos_tbl, float *x_out,
    int gh, int gw, int ps, int hidden, int pos_size) {
    const int p = int(blockIdx.x);
    const int py = p / gw;
    const int px = p - py * gw;
    const int H_px = gh * ps;
    const int W_px = gw * ps;
    const int plane = H_px * W_px;
    const int patch_k = 3 * ps * ps;

    for (int d = int(threadIdx.x); d < hidden; d += int(blockDim.x)) {
        const uint16_t *w_row = pe_w + d * patch_k;
        float acc = 0.0f;
        int k_idx = 0;
        #pragma unroll 1
        for (int c = 0; c < 3; ++c) {
            #pragma unroll 1
            for (int dy = 0; dy < ps; ++dy) {
                const int iy = py * ps + dy;
                #pragma unroll 1
                for (int dx = 0; dx < ps; ++dx) {
                    const int ix = px * ps + dx;
                    float pix = chw[c * plane + iy * W_px + ix] * 2.0f - 1.0f;
                    acc = fmaf(pix, vis_f16_to_f32(w_row[k_idx++]), acc);
                }
            }
        }
        float px_e = vis_f16_to_f32(pos_tbl[(0 * pos_size + px) * hidden + d]);
        float py_e = vis_f16_to_f32(pos_tbl[(1 * pos_size + py) * hidden + d]);
        x_out[p * hidden + d] = acc + px_e + py_e;
    }
}

// Qwen PatchEmbedder (temporal duplicated + (ty,tx,dy,dx) ordering) + bilinear align_corners pos_embed
__global__ void vis_patch_qwen_k(
    const float *chw, const uint16_t *pw, const float *pb, const uint16_t *pos_tbl, float *x_out,
    int gh, int gw, int ms, int ps, int tp, int hidden, int pos_side) {
    const int tok = int(blockIdx.x);
    const int gw_m = gw / ms;
    const int m2 = ms * ms;
    const int b_id = tok / m2;
    const int rem = tok - b_id * m2;
    const int ty = b_id / gw_m;
    const int tx = b_id - ty * gw_m;
    const int dy = rem / ms;
    const int dx = rem - dy * ms;
    const int py = ty * ms + dy;
    const int px = tx * ms + dx;

    const int H_px = gh * ps;
    const int W_px = gw * ps;
    const int plane = H_px * W_px;
    const int c_stride = tp * ps * ps;
    const int patch_k = 3 * c_stride;

    const float sy = (gh > 1) ? float(py) * float(pos_side - 1) / float(gh - 1) : 0.0f;
    const float sx = (gw > 1) ? float(px) * float(pos_side - 1) / float(gw - 1) : 0.0f;
    const int y0 = min(pos_side - 1, int(floorf(sy)));
    const int x0 = min(pos_side - 1, int(floorf(sx)));
    const int y1 = min(pos_side - 1, y0 + 1);
    const int x1 = min(pos_side - 1, x0 + 1);
    const float fy = sy - float(y0);
    const float fx = sx - float(x0);

    for (int d = int(threadIdx.x); d < hidden; d += int(blockDim.x)) {
        const uint16_t *w_row = pw + d * patch_k;
        float acc = pb[d];
        #pragma unroll 1
        for (int c = 0; c < 3; ++c) {
            #pragma unroll 1
            for (int r = 0; r < ps; ++r) {
                const int iy = py * ps + r;
                #pragma unroll 1
                for (int q = 0; q < ps; ++q) {
                    const int ix = px * ps + q;
                    const float pix = chw[c * plane + iy * W_px + ix];
                    // Same image duplicated across tp temporal frames
                    #pragma unroll 1
                    for (int t_i = 0; t_i < tp; ++t_i) {
                        int wi = c * c_stride + t_i * ps * ps + r * ps + q;
                        acc = fmaf(pix, vis_f16_to_f32(w_row[wi]), acc);
                    }
                }
            }
        }
        float p00 = vis_f16_to_f32(pos_tbl[(y0 * pos_side + x0) * hidden + d]);
        float p01 = vis_f16_to_f32(pos_tbl[(y0 * pos_side + x1) * hidden + d]);
        float p10 = vis_f16_to_f32(pos_tbl[(y1 * pos_side + x0) * hidden + d]);
        float p11 = vis_f16_to_f32(pos_tbl[(y1 * pos_side + x1) * hidden + d]);
        float pos_v = (p00 * (1.0f - fx) + p01 * fx) * (1.0f - fy) + (p10 * (1.0f - fx) + p11 * fx) * fy;
        x_out[tok * hidden + d] = acc + pos_v;
    }
}

// PE_VIT PatchEmbedder written directly into sp_perm order with H/W-swapped bilinear pos_embed
__global__ void vis_patch_pe_k(
    const float *chw, const uint16_t *pw, const uint16_t *pos_tbl, const int32_t *sp_perm,
    float *x_out, int gh, int gw, int ps, int tp, int hidden, int pos_h, int pos_w) {
    const int dst_tok = int(blockIdx.x);
    const int orig = sp_perm[dst_tok];
    const int py = orig / gw;
    const int px = orig - py * gw;

    const int H_px = gh * ps;
    const int W_px = gw * ps;
    const int plane = H_px * W_px;
    const int c_stride = tp * ps * ps;
    const int patch_k = 3 * c_stride;

    const int p_y = orig / gh;
    const int p_x = orig - p_y * gh;
    const float sh = (float(p_y) + 0.5f) * float(pos_h) / float(gw) - 0.5f;
    const float sw = (float(p_x) + 0.5f) * float(pos_w) / float(gh) - 0.5f;
    const int iy = int(floorf(sh));
    const int ix = int(floorf(sw));
    const int y0 = max(0, min(pos_h - 1, iy));
    const int y1 = max(0, min(pos_h - 1, iy + 1));
    const int x0 = max(0, min(pos_w - 1, ix));
    const int x1 = max(0, min(pos_w - 1, ix + 1));
    const float wy1_raw = sh - float(iy);
    const float wy0_raw = 1.0f - wy1_raw;
    const float wx1_raw = sw - float(ix);
    const float wx0_raw = 1.0f - wx1_raw;
    const float wy0 = (iy >= 0 && iy < pos_h) ? fmaxf(0.0f, wy0_raw) : 0.0f;
    const float wy1 = (iy + 1 >= 0 && iy + 1 < pos_h) ? fmaxf(0.0f, wy1_raw) : 0.0f;
    const float wx0 = (ix >= 0 && ix < pos_w) ? fmaxf(0.0f, wx0_raw) : 0.0f;
    const float wx1 = (ix + 1 >= 0 && ix + 1 < pos_w) ? fmaxf(0.0f, wx1_raw) : 0.0f;

    for (int d = int(threadIdx.x); d < hidden; d += int(blockDim.x)) {
        const uint16_t *w_row = pw + d * patch_k;
        float acc = 0.0f;
        #pragma unroll 1
        for (int c = 0; c < 3; ++c) {
            #pragma unroll 1
            for (int r = 0; r < ps; ++r) {
                const int img_y = py * ps + r;
                #pragma unroll 1
                for (int q = 0; q < ps; ++q) {
                    const int img_x = px * ps + q;
                    const float pix = chw[c * plane + img_y * W_px + img_x];
                    #pragma unroll 1
                    for (int t_i = 0; t_i < tp; ++t_i) {
                        int wi = ((t_i * 3 + c) * ps + r) * ps + q;
                        acc = fmaf(pix, vis_f16_to_f32(w_row[wi]), acc);
                    }
                }
            }
        }
        float p00 = vis_f16_to_f32(pos_tbl[(y0 * pos_w + x0) * hidden + d]);
        float p01 = vis_f16_to_f32(pos_tbl[(y0 * pos_w + x1) * hidden + d]);
        float p10 = vis_f16_to_f32(pos_tbl[(y1 * pos_w + x0) * hidden + d]);
        float p11 = vis_f16_to_f32(pos_tbl[(y1 * pos_w + x1) * hidden + d]);
        float pos_v = (p00 * wx0 + p01 * wx1) * wy0 + (p10 * wx0 + p11 * wx1) * wy1;
        x_out[dst_tok * hidden + d] = acc + pos_v;
    }
}

// Gemma4 3x3 average pool * sqrt(hidden) followed by unscaled RMSNorm -> pool_out [n_out, hidden]
__global__ void vis_pool_gemma4_k(
    const float *x, const float *std_bias, const float *std_scale, float *out,
    int gh, int gw, int ks, int hidden, float eps) {
    const int o = int(blockIdx.x);
    const int ow = gw / ks;
    const int oy = o / ow;
    const int ox = o - oy * ow;
    const int t = int(threadIdx.x);
    const float scale = sqrtf(float(hidden)) / float(ks * ks);

    float sq = 0.0f;
    #pragma unroll 1
    for (int d = t; d < hidden; d += int(blockDim.x)) {
        float acc = 0.0f;
        #pragma unroll 1
        for (int dy = 0; dy < ks; ++dy) {
            #pragma unroll 1
            for (int dx = 0; dx < ks; ++dx)
                acc += x[((oy * ks + dy) * gw + (ox * ks + dx)) * hidden + d];
        }
        float v = acc * scale;
        if (std_bias != nullptr && std_scale != nullptr)
            v = (v - std_bias[d]) * std_scale[d];
        out[o * hidden + d] = v;
        sq += v * v;
    }
    sq = pdx::v2::v2_block_sum<256>(sq);
    const float inv = pdx::portable_rsqrt(sq / float(hidden) + eps);
    #pragma unroll 1
    for (int d = t; d < hidden; d += int(blockDim.x))
        out[o * hidden + d] *= inv;
}

// PE_VIT pixel-shuffle gather + channel-outer reorder -> float out[n_out_chunk, ds*ds*hidden]
__global__ void vis_pixel_shuffle_pe_k(
    const float *x_sp, const int32_t *inv_perm, float *out_chunk,
    int out_off, int out_rows, int gh, int gw, int ds, int hidden) {
    (void)out_rows;
    const int r_loc = int(blockIdx.x);
    const int o = out_off + r_loc;
    const int ow = gw / ds;
    const int oy = o / ow;
    const int ox = o - oy * ow;
    const int m2 = ds * ds;
    const int flat_dim = hidden * m2;

    for (int i = int(threadIdx.x); i < flat_dim; i += int(blockDim.x)) {
        const int c = i / m2;
        const int s = i - c * m2;
        const int ry = s / ds;
        const int rx = s - ry * ds;
        const int orig = (oy * ds + ry) * gw + (ox * ds + rx);
        const int sp_idx = inv_perm[orig];
        out_chunk[r_loc * flat_dim + i] = x_sp[sp_idx * hidden + c];
    }
}

// ---------------------------------------------------------------------------
// Host Engine + Cross-Device (--vision-device) Pipe Bridge
// ---------------------------------------------------------------------------

#include "vision_trace.inc"

class VisionEngine {
  public:
    VisionEngine() = default;
    ~VisionEngine() { reset(); }
    VisionEngine(const VisionEngine &) = delete;
    VisionEngine &operator=(const VisionEngine &) = delete;

    void reset() {
        if (worker_pid_ > 0) {
            uint32_t quit_cmd = 0xFFFFFFFFu;
            (void)write_exact(pipe_w_, &quit_cmd, sizeof(quit_cmd));
            close(pipe_w_);
            close(pipe_r_);
            int st = 0;
            (void)waitpid(worker_pid_, &st, 0);
            worker_pid_ = -1;
            pipe_w_ = -1;
            pipe_r_ = -1;
        }
        if (arena_ != nullptr) {
            vis_free(arena_);
            arena_ = nullptr;
        }
        mapped_.reset();
        device_bdf_.clear();
        active_ = false;
        is_worker_ = false;
    }

    VisionTrace trace;
    bool is_active() const { return active_; }
    bool is_cross_device() const { return worker_pid_ > 0; }
    bool has_local_arena() const { return arena_ != nullptr; }
    uint8_t *scratch_ptr() const {
        return (arena_ && mapped_) ? static_cast<uint8_t *>(arena_) + mapped_->meta.scratch_slab.offset : nullptr;
    }
    size_t scratch_bytes() const { return (arena_ && mapped_) ? mapped_->meta.scratch_slab.bytes : 0; }
    uint64_t arena_bytes() const { return mapped_ ? mapped_->meta.vision_arena_bytes : 0; }
    std::string vision_operator() const { return mapped_ ? mapped_->meta.vision_operator : std::string(); }
    const std::string &device_bdf() const { return device_bdf_; }
    pid_t worker_pid() const { return worker_pid_; }
    const uint8_t *header_sha256() const { return mapped_ ? mapped_->header.directory_sha.data() : nullptr; }
    int image_token_id() const { return mapped_ ? mapped_->meta.special_tokens.image_id : -1; }
    void compute_image_grid(int height, int width, int &n_tok, int &gh, int &gw) const {
        if (!mapped_) {
            n_tok = gh = gw = 0;
            return;
        }
        pdx::image::compute_visual_grid(height, width, mapped_->meta, n_tok, gh, gw);
    }
    const pdx::PdxvMetadata &meta() const { return mapped_->meta; }

    struct ScratchPlan {
        bool valid = false;
        bool multi_tile = false;
        bool ln1_is_q8 = false;
        int deq_rows = 0;
        int chunk_sz = 0;
        int kv_tile = 0;
        size_t after_x_off = 0;
        size_t union_off = 0;
        size_t ln1_bytes = 0;
        size_t peak_bytes = 0;
        size_t scratch_cap = 0;
    };

    static ScratchPlan plan_scratch_budget(const pdx::PdxvMetadata &m, int oh, int ow,
                                           int force_kv_tile = 0, bool force_ln1_q8 = false) {
        ScratchPlan plan{};
        const auto &pp = m.preprocessor;
        if (pp.patch_size <= 0 || oh <= 0 || ow <= 0 || (oh % pp.patch_size) != 0 || (ow % pp.patch_size) != 0)
            return plan;
        const int gh = oh / pp.patch_size;
        const int gw = ow / pp.patch_size;
        const int n_tok = gh * gw;
        const int H = m.hidden_size;
        const int I = m.intermediate_size;
        const size_t sc_cap = m.scratch_slab.bytes;
        plan.scratch_cap = sc_cap;
        if (n_tok <= 0 || H <= 0 || sc_cap == 0)
            return plan;

        size_t off = 0;
        auto sim_bump = [&](size_t bytes) {
            off = align256(off) + bytes;
        };
        sim_bump(size_t(n_tok) * size_t(H) * sizeof(float)); // d_x
        sim_bump(size_t(n_tok) * sizeof(int32_t));           // d_pa
        sim_bump(size_t(n_tok) * sizeof(int32_t));           // d_pb
        sim_bump(64 * sizeof(double));                       // d_inv_freq
        if (m.vision_operator == "PE_VIT") {
            sim_bump(size_t(n_tok) * sizeof(int32_t)); // d_sp
            sim_bump(size_t(n_tok) * sizeof(int32_t)); // d_inv
            sim_bump(size_t(n_tok) * sizeof(int32_t)); // d_win
        }
        plan.after_x_off = off;

        const size_t chw_peak = align256(off) + size_t(3) * size_t(oh) * size_t(ow) * sizeof(float);
        if (chw_peak > sc_cap)
            return plan;

        const int max_cols_pad = ((std::max({H, I, H * pp.merge_size * pp.merge_size, 4096, m.d_model}) + 127) / 128) * 128;
        const size_t kv_row_b = 2ull * size_t(m.num_kv_heads) * size_t(m.head_dim) * sizeof(float);
        const int mlp_dim = std::max(I, H * pp.merge_size * pp.merge_size);
        const bool need_mlp_b = (m.vision_operator == "GEMMA4_BIDIR_VIT");
        const int ln1_blocks = (H + 127) / 128;
        const size_t ln1_f32_b = align256(size_t(n_tok) * size_t(H) * sizeof(float));
        const size_t ln1_q8_b = align256(size_t(n_tok) * size_t(H)) +
                                align256(size_t(n_tok) * size_t(ln1_blocks) * sizeof(float));
        const size_t min_kv_rows = size_t(std::min(n_tok, 64));
        const size_t pref_kv_rows = size_t(std::min(n_tok, 256));
        const int min_forced = (force_kv_tile > 0 && force_kv_tile < n_tok) ? force_kv_tile : 0;

        const std::pair<int, int> cands[] = {
            {512, 1024}, {256, 1024}, {256, 512}, {128, 512}, {128, 256}, {128, 128}, {64, 128}, {64, 64}
        };
        for (const auto &[cand_deq, cand_chunk] : cands) {
            int c = std::min(n_tok, cand_chunk);
            int d = cand_deq;
            off = plan.after_x_off;
            sim_bump(size_t(d) * max_cols_pad * sizeof(float));                                              // dequant_f32
            sim_bump(size_t(c) * H * sizeof(float));                                                         // d_h_chunk
            sim_bump(std::max(size_t(c) * 3 * size_t(H), size_t(288) * size_t(m.d_model)) * sizeof(float));  // d_q_chunk
            sim_bump(size_t(c) * H * sizeof(float));                                                         // d_kv_tmp
            sim_bump(size_t(c) * H * sizeof(float));                                                         // d_ctx_acc
            sim_bump(size_t(c) * m.num_heads * sizeof(float));                                               // d_m_buf
            sim_bump(size_t(c) * m.num_heads * sizeof(float));                                               // d_l_buf
            sim_bump(size_t(std::max(288, c)) * size_t(m.d_model) * sizeof(uint16_t));                       // d_out_bf16
            const size_t u_base = align256(off);
            if (u_base >= sc_cap)
                continue;
            const size_t u_cap = sc_cap - u_base;
            size_t mlp_b = align256(size_t(c) * size_t(mlp_dim) * sizeof(float));
            if (need_mlp_b)
                mlp_b += align256(size_t(c) * size_t(I) * sizeof(float));
            if (mlp_b > u_cap)
                continue;

            const size_t single_kv_b = 2ull * align256(size_t(n_tok) * size_t(m.num_kv_heads) * size_t(m.head_dim) * sizeof(float));
            if (min_forced == 0 && single_kv_b <= u_cap) {
                plan.valid = true;
                plan.multi_tile = false;
                plan.ln1_is_q8 = false;
                plan.deq_rows = d;
                plan.chunk_sz = c;
                plan.kv_tile = n_tok;
                plan.union_off = u_base;
                plan.ln1_bytes = 0;
                plan.peak_bytes = u_base + std::max(mlp_b, single_kv_b);
                return plan;
            }

            // Multi-tile path: keep layer's attention input immutable inside [u_base, sc_cap).
            auto try_multi = [&](bool use_q8, size_t need_min_rows) -> bool {
                const size_t ln1_b = use_q8 ? ln1_q8_b : ln1_f32_b;
                if (ln1_b >= u_cap)
                    return false;
                const size_t rem = u_cap - ln1_b;
                const size_t kv_half_align = 256ull;
                if (rem < 2ull * kv_half_align)
                    return false;
                size_t fit_rows = (rem - 2ull * kv_half_align) / kv_row_b;
                if (fit_rows > size_t(n_tok))
                    fit_rows = size_t(n_tok);
                if (fit_rows < need_min_rows)
                    return false;
                int tile = int(fit_rows);
                if (min_forced > 0 && min_forced < tile)
                    tile = min_forced;
                else if (tile < n_tok && tile >= 64)
                    tile = (tile / 64) * 64;
                if (tile <= 0)
                    return false;
                const size_t kv_b = 2ull * align256(size_t(tile) * size_t(m.num_kv_heads) * size_t(m.head_dim) * sizeof(float));
                if (ln1_b + kv_b > u_cap)
                    return false;
                plan.valid = true;
                plan.multi_tile = true;
                plan.ln1_is_q8 = use_q8;
                plan.deq_rows = d;
                plan.chunk_sz = c;
                plan.kv_tile = tile;
                plan.union_off = u_base;
                plan.ln1_bytes = ln1_b;
                plan.peak_bytes = u_base + std::max(mlp_b, ln1_b + kv_b);
                return true;
            };

            if (!force_ln1_q8 && try_multi(false, pref_kv_rows))
                return plan;
            if (try_multi(true, pref_kv_rows))
                return plan;
            if (!force_ln1_q8 && try_multi(false, min_kv_rows))
                return plan;
            if (try_multi(true, min_kv_rows))
                return plan;
        }
        return plan;
    }

    static bool verify_scratch_budget(const pdx::PdxvMetadata &m, int oh, int ow) {
        return plan_scratch_budget(m, oh, ow).valid;
    }

    void init(const std::string &pdxv_path, const std::string &vision_device,
              const std::string &expected_parent_sha, bool allow_dev_mismatch,
              vis_stream_t stream, const std::string &self_exe_path = {},
              const std::string &trunk_pci_bdf = {}) {
        reset();
        if (pdxv_path.empty())
            return;

        mapped_ = std::make_unique<pdx::MappedPdxvImage>(pdxv_path.c_str(), expected_parent_sha, allow_dev_mismatch);
        stream_ = stream;

        const std::string sel_low = to_lower(vision_device);
        const std::string trunk_low = to_lower(trunk_pci_bdf);
        if (!sel_low.empty() && sel_low != "auto" && sel_low != "same") {
            bool want_peer_worker = false;
            bool want_cuda = false;
#ifdef __HIP_PLATFORM_AMD__
            const bool self_is_cuda = false;
#else
            const bool self_is_cuda = true;
#endif
            want_cuda = self_is_cuda;

            if (sel_low.rfind("cuda:", 0) == 0) {
                want_cuda = true;
                want_peer_worker = !self_is_cuda;
            } else if (sel_low.rfind("hip:", 0) == 0) {
                want_cuda = false;
                want_peer_worker = self_is_cuda;
            } else if (sel_low.find(':') != std::string::npos) {
                // Explicit PCI BDF: verify sysfs device exists and check exact vendor + BDF identity.
                std::string p = "/sys/bus/pci/devices/" + sel_low + "/vendor";
                FILE *f = std::fopen(p.c_str(), "r");
                if (!f)
                    throw std::runtime_error("unresolved --vision-device PCI BDF: " + vision_device);
                char buf[32]{};
                size_t nr = std::fread(buf, 1, sizeof(buf) - 1, f);
                std::fclose(f);
                (void)nr;
                uint32_t vendor = static_cast<uint32_t>(std::strtoul(buf, nullptr, 16));
                if (vendor == 0x10deu) {
                    want_cuda = true;
                } else if (vendor == 0x1002u) {
                    want_cuda = false;
                } else {
                    throw std::runtime_error("unsupported GPU vendor for --vision-device: " + vision_device);
                }
                if (want_cuda != self_is_cuda) {
                    want_peer_worker = true;
                } else if (!trunk_low.empty() && sel_low != trunk_low) {
                    // Same backend, DIFFERENT PCI BDF -> spawn dedicated worker on that exact device!
                    want_peer_worker = true;
                }
            } else {
                // Unknown bare selector (fail fast instead of silently falling back to trunk GPU)
                throw std::runtime_error("invalid --vision-device selector (use same, auto, cuda:<idx>, hip:<idx>, or PCI BDF): " + vision_device);
            }

            if (want_peer_worker) {
                device_bdf_ = vision_device;
                spawn_worker(pdxv_path, vision_device, self_exe_path, want_cuda);
                bf16_stage_.assign(size_t(2048) * size_t(std::max(1, mapped_->meta.d_model)), 0);
                active_ = true;
                return;
            }
        }
        device_bdf_ = trunk_pci_bdf;

        // Same-GPU (or same-backend ordinal/BDF) execution inside a single contiguous VISION_ARENA allocation (alloc=1, free=1)
        vis_malloc(&arena_, mapped_->meta.vision_arena_bytes);
        constexpr size_t kChunk = 4u * 1024u * 1024u;
        for (size_t off = 0; off < mapped_->meta.file_bytes; off += kChunk) {
            size_t n = std::min(kChunk, size_t(mapped_->meta.file_bytes) - off);
            vis_h2d(static_cast<uint8_t *>(arena_) + off, mapped_->data + off, n);
        }
        if (mapped_->meta.vision_arena_bytes > mapped_->meta.file_bytes) {
            vis_memset(static_cast<uint8_t *>(arena_) + mapped_->meta.file_bytes, 0,
                       size_t(mapped_->meta.vision_arena_bytes - mapped_->meta.file_bytes), stream_);
        }
        vis_device_sync();
        build_entry_map();
        resample_stage_.assign(3 * 1024 * 1024, 0.0f);
        chw_stage_.assign(3 * 1024 * 1024, 0.0f);
        bf16_stage_.assign(size_t(2048) * size_t(std::max(1, mapped_->meta.d_model)), 0);
        idx_stage_.assign(5 * 4096, 0);
        active_ = true;
    }

    // Encode raw RGB view directly into caller-owned BF16 buffer [n_out * d_model]
    void encode_rgb_bf16_view_into(pdx::image::RgbImageView img, std::vector<uint16_t> &dst, int &n_out,
                                   int *grid_h_out = nullptr, int *grid_w_out = nullptr) {
        if (!active_)
            throw std::runtime_error("VisionEngine::encode_rgb_bf16 called without --vision");
        if (worker_pid_ > 0) {
            encode_via_worker_into(img, dst, n_out, grid_h_out, grid_w_out);
            return;
        }
        trace.image_start();
        auto start = VisionTrace::Clock::now();
        int oh = 0, ow = 0;
        pdx::image::preprocess_image_chw_view_into(img, mapped_->meta, oh, ow, resample_stage_, chw_stage_);
        const auto &pp = mapped_->meta.preprocessor;
        const int factor = (mapped_->meta.vision_operator == "GEMMA4_BIDIR_VIT")
            ? std::max(1, pp.patch_size * pp.pooling_kernel_size)
            : std::max(1, pp.patch_size * pp.merge_size);
        if (grid_h_out) *grid_h_out = oh / factor;
        if (grid_w_out) *grid_w_out = ow / factor;
        double resize = VisionTrace::since(start);
        auto encode = VisionTrace::Clock::now();
        encode_chw_stage_on_gpu(chw_stage_.size(), oh, ow, dst, n_out);
        if (trace.enabled) trace.image_end(resize, VisionTrace::since(encode), dst.size() * sizeof(uint16_t));
    }

    // Encode raw RGB bytes into [n_out, d_model] BF16 visual embeddings on host
    std::vector<uint16_t> encode_rgb_bf16(const pdx::image::RgbImage &img, int &n_out,
                                          int *grid_h_out = nullptr, int *grid_w_out = nullptr) {
        std::vector<uint16_t> out;
        encode_rgb_bf16_view_into({img.width, img.height, img.rgb.data(), img.rgb.size()}, out, n_out, grid_h_out, grid_w_out);
        return out;
    }

    // Convenience FP32 view converted from BF16 output
    std::vector<float> encode_rgb(const pdx::image::RgbImage &img, int &n_out,
                                  int *grid_h_out = nullptr, int *grid_w_out = nullptr) {
        auto bf = encode_rgb_bf16(img, n_out, grid_h_out, grid_w_out);
        std::vector<float> out(bf.size());
        for (size_t i = 0; i < bf.size(); ++i) {
            uint32_t u = uint32_t(bf[i]) << 16;
            std::memcpy(&out[i], &u, sizeof(float));
        }
        return out;
    }

    // Persistent worker loop invoked via --vision-worker --vision <pdxv> --device <pci_bdf>
    int run_worker_loop(const std::string &pdxv_path, vis_stream_t stream, const std::string &worker_bdf = {}) {
        struct ReadyMsg {
            int32_t ok;
            uint32_t pid;
            uint64_t arena_bytes;
            char bdf[32];
        } ready{};
        try {
            init(pdxv_path, "same", "", true, stream, {}, worker_bdf);
            ready.ok = 0;
            ready.pid = uint32_t(getpid());
            ready.arena_bytes = arena_bytes();
            std::strncpy(ready.bdf, worker_bdf.c_str(), sizeof(ready.bdf) - 1);
            if (!write_exact(STDOUT_FILENO, &ready, sizeof(ready))) {
                reset();
                return 1;
            }
        } catch (...) {
            ready.ok = -1;
            ready.pid = uint32_t(getpid());
            (void)write_exact(STDOUT_FILENO, &ready, sizeof(ready));
            reset();
            return 1;
        }
        while (true) {
            uint32_t hdr[3]{}; // [width, height, payload_bytes]
            if (!read_exact(STDIN_FILENO, hdr, sizeof(hdr)))
                break;
            if (hdr[0] == 0xFFFFFFFFu)
                break;
            pdx::image::RgbImage img{};
            img.width = int(hdr[0]);
            img.height = int(hdr[1]);
            img.rgb.resize(hdr[2]);
            if (hdr[2] > 0 && !read_exact(STDIN_FILENO, img.rgb.data(), hdr[2]))
                break;
            int n_out = 0, gh_m = 0, gw_m = 0;
            int32_t ok = 0;
            std::vector<uint16_t> emb;
            try {
                emb = encode_rgb_bf16(img, n_out, &gh_m, &gw_m);
            } catch (...) {
                ok = -1;
            }
            uint32_t resp[4]{uint32_t(ok), uint32_t(n_out), uint32_t(gh_m), uint32_t(gw_m)};
            if (!write_exact(STDOUT_FILENO, resp, sizeof(resp)))
                break;
            if (ok == 0 && !emb.empty()) {
                if (!write_exact(STDOUT_FILENO, emb.data(), emb.size() * sizeof(uint16_t)))
                    break;
            }
        }
        reset();
        return 0;
    }

  private:
    bool active_ = false;
    bool is_worker_ = false;
    int deq_rows_ = 128;
    void *arena_ = nullptr;
    vis_stream_t stream_ = nullptr;
    std::unique_ptr<pdx::MappedPdxvImage> mapped_;
    std::string device_bdf_;
    std::vector<pdx::PdxvTensorDesc> entries_;
    std::vector<float> resample_stage_;
    std::vector<float> chw_stage_;
    std::vector<uint16_t> bf16_stage_;
    std::vector<int32_t> idx_stage_;
    pid_t worker_pid_ = -1;
    int pipe_w_ = -1;
    int pipe_r_ = -1;

    static std::string to_lower(std::string_view sv) {
        std::string out(sv);
        for (char &c : out)
            if (c >= 'A' && c <= 'Z')
                c = char(c - 'A' + 'a');
        return out;
    }

    static bool same_backend_device(const std::string &sel) {
        std::string low = to_lower(sel);
        if (low.rfind("cuda:", 0) == 0) {
#ifdef __HIP_PLATFORM_AMD__
            return false;
#else
            return true;
#endif
        }
        if (low.rfind("hip:", 0) == 0) {
#ifdef __HIP_PLATFORM_AMD__
            return true;
#else
            return false;
#endif
        }
        std::string p = "/sys/bus/pci/devices/" + low + "/vendor";
        FILE *f = std::fopen(p.c_str(), "r");
        if (!f)
            return true; // fall back to same-backend index handling
        char buf[32]{};
        size_t nr = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        (void)nr;
        uint32_t vendor = static_cast<uint32_t>(std::strtoul(buf, nullptr, 16));
#ifdef __HIP_PLATFORM_AMD__
        return vendor == 0x1002u;
#else
        return vendor == 0x10deu;
#endif
    }

    static bool write_exact(int fd, const void *buf, size_t len) {
        const auto *p = static_cast<const uint8_t *>(buf);
        size_t off = 0;
        while (off < len) {
            ssize_t w = write(fd, p + off, len - off);
            if (w <= 0)
                return false;
            off += size_t(w);
        }
        return true;
    }

    static bool read_exact(int fd, void *buf, size_t len) {
        auto *p = static_cast<uint8_t *>(buf);
        size_t off = 0;
        while (off < len) {
            ssize_t r = read(fd, p + off, len - off);
            if (r <= 0)
                return false;
            off += size_t(r);
        }
        return true;
    }

    static std::string locate_peer_binary(const std::string &self_exe, bool want_cuda, bool allow_self_same_backend) {
        if (const char *env = std::getenv("PDX_VISION_WORKER"); env && *env)
            return std::string(env);
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path self = self_exe.empty() ? fs::read_symlink("/proc/self/exe", ec) : fs::path(self_exe);
        fs::path dir = self.parent_path();
        if (allow_self_same_backend && fs::exists(self, ec))
            return self.string();
        const char *tag = want_cuda ? "paradox-run-cuda" : "paradox-run-hip";
        for (const fs::path &cand : {dir / tag, dir.parent_path() / tag}) {
            if (fs::exists(cand, ec))
                return cand.string();
        }
        static constexpr const char *kCudaSubs[] = {"cuda-sm_61", "cuda-sm_75", "cuda-sm_86", "cuda-sm_89", "cuda-sm_120"};
        static constexpr const char *kHipSubs[] = {"hip-gfx1030", "hip-gfx1031", "hip-gfx1100", "hip-gfx1101", "hip-gfx1201"};
        if (want_cuda) {
            for (const char *sub : kCudaSubs) {
                for (const fs::path &cand : {dir.parent_path() / sub / "paradox-run", dir / sub / "paradox-run"}) {
                    if (fs::exists(cand, ec))
                        return cand.string();
                }
            }
        } else {
            for (const char *sub : kHipSubs) {
                for (const fs::path &cand : {dir.parent_path() / sub / "paradox-run", dir / sub / "paradox-run"}) {
                    if (fs::exists(cand, ec))
                        return cand.string();
                }
            }
        }
        throw std::runtime_error(std::string("cannot locate peer ") + (want_cuda ? "CUDA" : "HIP") +
                                 " binary for --vision-device (set PDX_VISION_WORKER)");
    }

    void spawn_worker(const std::string &pdxv_path, const std::string &vision_device,
                      const std::string &self_exe, bool want_cuda) {
#ifdef __HIP_PLATFORM_AMD__
        const bool same_backend = !want_cuda;
#else
        const bool same_backend = want_cuda;
#endif
        std::string bin = locate_peer_binary(self_exe, want_cuda, same_backend);
        int to_child[2]{-1, -1}, from_child[2]{-1, -1};
        if (pipe(to_child) != 0 || pipe(from_child) != 0)
            throw std::runtime_error("pipe() failed for --vision-device worker");
        pid_t pid = fork();
        if (pid < 0) {
            close(to_child[0]); close(to_child[1]); close(from_child[0]); close(from_child[1]);
            throw std::runtime_error("fork() failed for --vision-device worker");
        }
        if (pid == 0) {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[0]); close(to_child[1]); close(from_child[0]); close(from_child[1]);
            std::vector<const char *> argv{bin.c_str(), "--vision-worker", "--vision", pdxv_path.c_str(), "--device", vision_device.c_str(), nullptr};
            execv(bin.c_str(), const_cast<char *const *>(argv.data()));
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        pipe_w_ = to_child[1];
        pipe_r_ = from_child[0];
        worker_pid_ = pid;

        struct ReadyMsg {
            int32_t ok;
            uint32_t pid;
            uint64_t arena_bytes;
            char bdf[32];
        } ready{};
        if (!read_exact(pipe_r_, &ready, sizeof(ready)) || ready.ok != 0) {
            reset();
            throw std::runtime_error("--vision-device worker failed to initialize on " + vision_device);
        }
        if (ready.bdf[0] != '\0')
            device_bdf_ = std::string(ready.bdf);
    }

    void encode_via_worker_into(pdx::image::RgbImageView img, std::vector<uint16_t> &dst, int &n_out,
                                int *grid_h_out = nullptr, int *grid_w_out = nullptr) {
        uint32_t hdr[3]{uint32_t(img.width), uint32_t(img.height), uint32_t(img.size)};
        auto send = VisionTrace::Clock::now();
        if (!write_exact(pipe_w_, hdr, sizeof(hdr)) || (img.size > 0 && !write_exact(pipe_w_, img.data, img.size)))
            throw std::runtime_error("failed writing image to --vision-device worker");
        double send_ms = VisionTrace::since(send);
        uint32_t resp[4]{};
        if (!read_exact(pipe_r_, resp, sizeof(resp)) || int32_t(resp[0]) != 0)
            throw std::runtime_error("--vision-device worker returned encoding error");
        auto receive = VisionTrace::Clock::now();
        n_out = int(resp[1]);
        if (grid_h_out) *grid_h_out = int(resp[2]);
        if (grid_w_out) *grid_w_out = int(resp[3]);
        int dm = mapped_->meta.d_model;
        dst.resize(size_t(n_out) * size_t(dm));
        if (!dst.empty() && !read_exact(pipe_r_, dst.data(), dst.size() * sizeof(uint16_t)))
            throw std::runtime_error("truncated embedding response from --vision-device worker");
        if (trace.enabled)
            std::fprintf(stderr, R"(PDX_IPC {"rgb_bytes":%zu,"bf16_bytes":%zu,"write_ms":%.6f,"read_ms":%.6f})" "\n",
                         img.size, dst.size() * sizeof(uint16_t), send_ms, VisionTrace::since(receive));
    }

    void build_entry_map() {
        entries_ = mapped_->meta.tensors;
    }

    const pdx::PdxvTensorDesc *find_opt(const std::string &name) const {
        for (const auto &e : entries_)
            if (e.name == name)
                return &e;
        return nullptr;
    }

    const pdx::PdxvTensorDesc &find(const std::string &name) const {
        const auto *e = find_opt(name);
        if (!e)
            throw std::runtime_error("Missing PDXV tensor: " + name);
        return *e;
    }

    template <typename T>
    const T *dev_ptr(const pdx::PdxvTensorDesc &e) const {
        return reinterpret_cast<const T *>(static_cast<const uint8_t *>(arena_) + e.offset);
    }

    const uint16_t *dev_scales(const pdx::PdxvTensorDesc &e) const {
        return reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(arena_) + e.scales_offset);
    }

    static size_t align256(size_t n) { return ((n + 255) / 256) * 256; }

    // Dequantize & multiply Out[M, rows] = X[M, K_act] @ W[rows, cols]^T (+ optional bias) in FP32
    void linear_tiled(
        const float *X, float *Out, int M, int K_act, const pdx::PdxvTensorDesc &w_desc,
        const pdx::PdxvTensorDesc *bias_desc, float *dequant_f32, int out_stride, int act_mode = 0) {
        if (!trace.merger)
            trace.begin(trace.kv ? VisionTrace::KV : VisionTrace::Linear, stream_);
        const int rows = w_desc.rows;
        const int c_pad = ((w_desc.cols + 127) / 128) * 128;
        const int blocks = c_pad / 128;
        const uint32_t *w_ptr = dev_ptr<uint32_t>(w_desc);
        const uint16_t *s_ptr = dev_scales(w_desc);
        const void *b_ptr = bias_desc ? static_cast<const uint8_t *>(arena_) + bias_desc->offset : nullptr;
        const bool b_f16 = bias_desc && (bias_desc->kind == "f16");
        const int row_tile = deq_rows_;

        for (int r0 = 0; r0 < rows; r0 += row_tile) {
            int cur_r = std::min(row_tile, rows - r0);
            if (w_desc.rate == 24) {
                vis_dequant_r24_f32_k<<<dim3(blocks, cur_r), 128, 0, stream_>>>(
                    w_ptr, s_ptr, dequant_f32, r0, cur_r, blocks, c_pad);
                if (w_desc.order == 1) {
                    const float *tb = transform_for_weight(w_desc);
                    vis_fwht128_scale_f32_k<<<dim3(blocks, cur_r), 128, 0, stream_>>>(
                        dequant_f32, tb, dequant_f32, blocks, c_pad);
                }
            } else {
                const int total_tiles = rows / 32;
                const int tile_start = r0 / 32;
                const int tile_cnt = cur_r / 32;
                const float *tb = transform_for_weight(w_desc);
                vis_unpack_r16_fwht128_f32_k<<<dim3(blocks, tile_cnt), 128, 0, stream_>>>(
                    w_ptr, s_ptr, tb, dequant_f32, tile_start, total_tiles, blocks, c_pad);
            }
            dim3 grid((cur_r + 63) / 64, (M + 63) / 64);
            dim3 blk(16, 16);
            vis_matmul_f32w_tile_k<<<grid, blk, 0, stream_>>>(
                X, dequant_f32, b_ptr, b_f16, Out, M, K_act, c_pad, r0, cur_r, out_stride, act_mode);
        }
        if (!trace.merger) trace.end(stream_);
    }

    const float *transform_for_weight(const pdx::PdxvTensorDesc &w) const {
        if (!w.group.empty())
            return dev_ptr<float>(find("@transform/" + w.group));
        std::string gname;
        auto pos = w.name.find("layers.");
        if (pos != std::string::npos) {
            auto dot = w.name.find('.', pos + 7);
            std::string lid = w.name.substr(pos + 7, dot - (pos + 7));
            if (w.name.find("q_proj") != std::string::npos || w.name.find("k_proj") != std::string::npos ||
                w.name.find("v_proj") != std::string::npos)
                gname = "@transform/vis." + lid + ".attn_in";
            else if (w.name.find("attn.proj") != std::string::npos)
                gname = "@transform/vis." + lid + ".attn_out";
            else if (w.name.find("mlp.fc1") != std::string::npos)
                gname = "@transform/vis." + lid + ".mlp_in";
            else if (w.name.find("mlp.fc2") != std::string::npos)
                gname = "@transform/vis." + lid + ".mlp_down";
        }
        return dev_ptr<float>(find(gname));
    }

    void encode_chw_stage_on_gpu(size_t chw_elems, int oh, int ow, std::vector<uint16_t> &dst, int &n_out) {
        const auto &m = mapped_->meta;
        const auto &pp = m.preprocessor;
        uint8_t *sc = static_cast<uint8_t *>(arena_) + m.scratch_slab.offset;
        size_t sc_cap = m.scratch_slab.bytes;
        size_t off = 0;
        auto bump = [&](size_t bytes) -> uint8_t * {
            off = align256(off);
            if (off + bytes > sc_cap)
                throw std::runtime_error("VISION_SCRATCH budget exceeded");
            uint8_t *p = sc + off;
            off += bytes;
            return p;
        };

        const int gh = oh / pp.patch_size;
        const int gw = ow / pp.patch_size;
        const int n_tok = gh * gw;
        const int H = m.hidden_size;
        const int I = m.intermediate_size;

        const int max_cols_pad = ((std::max({H, I, H * pp.merge_size * pp.merge_size, 4096, m.d_model}) + 127) / 128) * 128;
        int deq_rows = 128;

        // Allocate persistent FP32 token buffer + index arrays first, then transient d_chw which is reclaimed after patchify
        float *d_x = reinterpret_cast<float *>(bump(size_t(n_tok) * H * sizeof(float)));
        int32_t *d_pa = reinterpret_cast<int32_t *>(bump(size_t(n_tok) * sizeof(int32_t)));
        int32_t *d_pb = reinterpret_cast<int32_t *>(bump(size_t(n_tok) * sizeof(int32_t)));
        double *d_inv_freq = reinterpret_cast<double *>(bump(64 * sizeof(double)));
        {
            const int half = m.head_dim / 2;
            const int qtr = half / 2;
            double h_inv_freq[64];
            for (int k = 0; k < 64; ++k)
                h_inv_freq[k] = 1.0;
            for (int k = 0; k < qtr; ++k) {
                h_inv_freq[k] = (m.vision_operator == "QWEN_MROPE_VIT")
                    ? std::pow(double(m.rope_theta), -double(k) / (double(half) * 0.5))
                    : std::pow(double(m.rope_theta), -double(2 * k) / double(half));
            }
            vis_h2d(d_inv_freq, h_inv_freq, sizeof(h_inv_freq));
        }
        int32_t *d_sp = nullptr, *d_inv = nullptr, *d_win = nullptr;
        if (size_t(5) * size_t(n_tok) > idx_stage_.size())
            idx_stage_.assign(size_t(5) * size_t(n_tok), 0);
        int32_t *s_pa = idx_stage_.data();
        int32_t *s_pb = s_pa + n_tok;
        int32_t *s_sp = s_pb + n_tok;
        int32_t *s_inv = s_sp + n_tok;
        int32_t *s_win = s_inv + n_tok;
        if (m.vision_operator == "PE_VIT") {
            const int win = pp.pos_emb_h;
            int sp_len = 0;
            int wid = 0;
            for (int wy = 0; wy < (gh + win - 1) / win; ++wy) {
                for (int wx = 0; wx < (gw + win - 1) / win; ++wx) {
                    int cnt = 0;
                    for (int hh = 0; hh < win; ++hh) {
                        for (int ww = 0; ww < win; ++ww) {
                            int gy = wy * win + hh, gx = wx * win + ww;
                            if (gy < gh && gx < gw) {
                                s_win[sp_len] = wid;
                                s_sp[sp_len] = gy * gw + gx;
                                sp_len++;
                                cnt++;
                            }
                        }
                    }
                    if (cnt > 0)
                        wid++;
                }
            }
            for (int i = 0; i < n_tok; ++i) {
                int orig = s_sp[i];
                s_pa[i] = (orig % gw) + 1;
                s_pb[i] = (orig / gw) + 1;
                s_inv[orig] = i;
            }
            d_sp = reinterpret_cast<int32_t *>(bump(size_t(n_tok) * sizeof(int32_t)));
            d_inv = reinterpret_cast<int32_t *>(bump(size_t(n_tok) * sizeof(int32_t)));
            d_win = reinterpret_cast<int32_t *>(bump(size_t(n_tok) * sizeof(int32_t)));
            vis_h2d(d_pa, s_pa, size_t(n_tok) * 4);
            vis_h2d(d_pb, s_pb, size_t(n_tok) * 4);
            vis_h2d(d_sp, s_sp, size_t(n_tok) * 4);
            vis_h2d(d_inv, s_inv, size_t(n_tok) * 4);
            vis_h2d(d_win, s_win, size_t(n_tok) * 4);
        }

        const size_t after_x_off = off;
        {
            float *d_chw = reinterpret_cast<float *>(bump(chw_elems * sizeof(float)));
            vis_h2d(d_chw, chw_stage_.data(), chw_elems * sizeof(float));
            if (m.vision_operator == "GEMMA4_BIDIR_VIT") {
                for (int y = 0; y < gh; ++y)
                    for (int x = 0; x < gw; ++x) {
                        s_pa[y * gw + x] = x;
                        s_pb[y * gw + x] = y;
                    }
                vis_h2d(d_pa, s_pa, size_t(n_tok) * 4);
                vis_h2d(d_pb, s_pb, size_t(n_tok) * 4);
                std::string vt = find_opt("vision_tower.patch_embedder.input_proj.weight") ? "vision_tower." : "model.vision_tower.";
                vis_patch_gemma4_k<<<n_tok, 256, 0, stream_>>>(
                    d_chw, dev_ptr<uint16_t>(find(vt + "patch_embedder.input_proj.weight")),
                    dev_ptr<uint16_t>(find(vt + "patch_embedder.position_embedding_table")),
                    d_x, gh, gw, pp.patch_size, H, pp.position_embedding_size);
            } else if (m.vision_operator == "QWEN_MROPE_VIT") {
                const int ms = pp.merge_size;
                for (int ty = 0; ty < gh / ms; ++ty)
                    for (int tx = 0; tx < gw / ms; ++tx)
                        for (int dy = 0; dy < ms; ++dy)
                            for (int dx = 0; dx < ms; ++dx) {
                                int idx = ((ty * (gw / ms) + tx) * ms + dy) * ms + dx;
                                s_pa[idx] = ty * ms + dy;
                                s_pb[idx] = tx * ms + dx;
                            }
                vis_h2d(d_pa, s_pa, size_t(n_tok) * 4);
                vis_h2d(d_pb, s_pb, size_t(n_tok) * 4);
                const std::string vp = "model.visual.";
                vis_patch_qwen_k<<<n_tok, 256, 0, stream_>>>(
                    d_chw, dev_ptr<uint16_t>(find(vp + "patch_embed.proj.weight")),
                    dev_ptr<float>(find(vp + "patch_embed.proj.bias")),
                    dev_ptr<uint16_t>(find(vp + "pos_embed.weight")),
                    d_x, gh, gw, ms, pp.patch_size, pp.temporal_patch_size, H, pp.pos_emb_h);
            } else {
                const std::string vp = "model.vision_tower.";
                vis_patch_pe_k<<<n_tok, 256, 0, stream_>>>(
                    d_chw, dev_ptr<uint16_t>(find(vp + "patch_embedder.patch_embedding.weight")),
                    dev_ptr<uint16_t>(find(vp + "patch_embedder.position_embedding_table.weight")),
                    d_sp, d_x, gh, gw, pp.patch_size, pp.temporal_patch_size, H, pp.pos_emb_h, pp.pos_emb_w);
            }
        }
        // Reclaim d_chw scratch space immediately (stream FIFO guarantees patch kernel completed before subsequent ops)
        off = after_x_off;

        int force_kv_tile = 0;
        if (const char *env = std::getenv("PDX_VISION_FORCE_KV_TILE"); env && *env) {
            int parsed = std::atoi(env);
            if (parsed > 0 && parsed < n_tok)
                force_kv_tile = parsed;
        }
        bool force_ln1_q8 = false;
        if (const char *env = std::getenv("PDX_VISION_FORCE_LN1_Q8"); env && env[0] == '1')
            force_ln1_q8 = true;

        const ScratchPlan plan = plan_scratch_budget(m, oh, ow, force_kv_tile, force_ln1_q8);
        if (!plan.valid) {
            throw std::runtime_error(
                "VISION_SCRATCH budget exceeded: shape " + std::to_string(oh) + "x" + std::to_string(ow) +
                " (" + std::to_string(n_tok) + " tokens, H=" + std::to_string(H) +
                ") cannot fit inside " + std::to_string(sc_cap) + " bytes without buffer overlap");
        }
        deq_rows = plan.deq_rows;
        const int chunk_sz = plan.chunk_sz;
        const int kv_tile = plan.kv_tile;
        const bool multi_tile = plan.multi_tile;
        const bool ln1_is_q8 = plan.ln1_is_q8;
        deq_rows_ = deq_rows;
        trace.rows = n_tok;
        trace.tile = kv_tile;
        trace.chunk = chunk_sz;

        float *dequant_f32 = reinterpret_cast<float *>(bump(size_t(deq_rows) * max_cols_pad * sizeof(float)));

        float *d_h_chunk = reinterpret_cast<float *>(bump(size_t(chunk_sz) * H * sizeof(float)));
        float *d_q_chunk = reinterpret_cast<float *>(
            bump(std::max(size_t(chunk_sz) * 3 * size_t(H), size_t(288) * size_t(m.d_model)) * sizeof(float)));
        float *d_kv_tmp = reinterpret_cast<float *>(bump(size_t(chunk_sz) * H * sizeof(float)));
        float *d_ctx_acc = reinterpret_cast<float *>(bump(size_t(chunk_sz) * H * sizeof(float)));
        float *d_m_buf = reinterpret_cast<float *>(bump(size_t(chunk_sz) * m.num_heads * sizeof(float)));
        float *d_l_buf = reinterpret_cast<float *>(bump(size_t(chunk_sz) * m.num_heads * sizeof(float)));
        uint16_t *d_out_bf16 = reinterpret_cast<uint16_t *>(
            bump(size_t(std::max(288, chunk_sz)) * size_t(m.d_model) * sizeof(uint16_t)));

        const int mlp_dim = std::max(I, H * pp.merge_size * pp.merge_size);
        const bool need_mlp_b = (m.vision_operator == "GEMMA4_BIDIR_VIT");
        // (d_mlp_a, d_mlp_b) and (d_ln1_*, d_K, d_V) have disjoint lifetimes: share union_off safely.
        const size_t union_off = align256(off);
        off = union_off;
        float *d_mlp_a = reinterpret_cast<float *>(bump(size_t(chunk_sz) * size_t(mlp_dim) * sizeof(float)));
        float *d_mlp_b = need_mlp_b
            ? reinterpret_cast<float *>(bump(size_t(chunk_sz) * I * sizeof(float)))
            : nullptr;
        const size_t after_mlp_off = off;

        off = union_off;
        float *d_ln1_f32 = nullptr;
        int8_t *d_ln1_q8 = nullptr;
        float *d_ln1_scale = nullptr;
        const int ln1_blocks = (H + 127) / 128;
        if (multi_tile) {
            if (!ln1_is_q8) {
                d_ln1_f32 = reinterpret_cast<float *>(bump(size_t(n_tok) * size_t(H) * sizeof(float)));
            } else {
                d_ln1_q8 = reinterpret_cast<int8_t *>(bump(size_t(n_tok) * size_t(H)));
                d_ln1_scale = reinterpret_cast<float *>(bump(size_t(n_tok) * size_t(ln1_blocks) * sizeof(float)));
            }
        }
        float *d_K = reinterpret_cast<float *>(bump(size_t(kv_tile) * m.num_kv_heads * m.head_dim * sizeof(float)));
        float *d_V = reinterpret_cast<float *>(bump(size_t(kv_tile) * m.num_kv_heads * m.head_dim * sizeof(float)));
        off = std::max(off, after_mlp_off);

        // Snapshot LN1(d_x) for the entire layer BEFORE any vis_add_resid_chunk_k mutates d_x (multi-tile RAW fix).
        auto snapshot_ln1 = [&](const pdx::PdxvTensorDesc &nw, const pdx::PdxvTensorDesc *nb, bool do_ln) {
            if (!multi_tile)
                return;
            for (int r0 = 0; r0 < n_tok; r0 += chunk_sz) {
                int rn = std::min(chunk_sz, n_tok - r0);
                if (!ln1_is_q8) {
                    vis_norm_k<<<rn, 256, 0, stream_>>>(
                        d_x, d_ln1_f32 + size_t(r0) * size_t(H),
                        dev_ptr<void>(nw), false, nb ? dev_ptr<void>(*nb) : nullptr, false,
                        r0, rn, H, m.eps, do_ln);
                } else {
                    vis_norm_k<<<rn, 256, 0, stream_>>>(
                        d_x, d_h_chunk,
                        dev_ptr<void>(nw), false, nb ? dev_ptr<void>(*nb) : nullptr, false,
                        r0, rn, H, m.eps, do_ln);
                    vis_quantize_q8_128_k<<<dim3(ln1_blocks, rn), 128, 0, stream_>>>(
                        d_h_chunk, d_ln1_q8, d_ln1_scale, r0, rn, H);
                }
            }
        };
        auto get_ln1_rows = [&](int row_off, int rn, const pdx::PdxvTensorDesc &nw,
                                const pdx::PdxvTensorDesc *nb, bool do_ln) -> const float * {
            if (!multi_tile) {
                vis_norm_k<<<rn, 256, 0, stream_>>>(
                    d_x, d_h_chunk, dev_ptr<void>(nw), false, nb ? dev_ptr<void>(*nb) : nullptr, false,
                    row_off, rn, H, m.eps, do_ln);
                return d_h_chunk;
            }
            if (!ln1_is_q8)
                return d_ln1_f32 + size_t(row_off) * size_t(H);
            vis_dequant_q8_128_k<<<dim3(ln1_blocks, rn), 128, 0, stream_>>>(
                d_ln1_q8, d_ln1_scale, d_h_chunk, row_off, rn, H);
            return d_h_chunk;
        };

        auto finish_bf16_slice = [&](const float *d_out_f32, int row_off, int n_rows) {
            const size_t n_el = size_t(n_rows) * size_t(m.d_model);
            vis_f32_to_bf16_arr_k<<<(n_el + 255) / 256, 256, 0, stream_>>>(
                d_out_f32, d_out_bf16, int(n_el));
            if (n_el > bf16_stage_.size())
                bf16_stage_.assign(n_el, 0);
            if (trace.merger) trace.end(stream_);
            vis_sync(stream_);
            auto copy_start = VisionTrace::Clock::now();
            vis_d2h(bf16_stage_.data(), d_out_bf16, n_el * sizeof(uint16_t));
            std::memcpy(dst.data() + size_t(row_off) * size_t(m.d_model),
                        bf16_stage_.data(), n_el * sizeof(uint16_t));
            trace.d2h_ms += VisionTrace::since(copy_start);
        };

        if (m.vision_operator == "GEMMA4_BIDIR_VIT") {
            std::string vt = find_opt("vision_tower.patch_embedder.input_proj.weight") ? "vision_tower." : "model.vision_tower.";
            std::string ev = find_opt("embed_vision.embedding_projection.weight") ? "embed_vision." : "model.embed_vision.";

            for (int l = 0; l < m.depth; ++l) {
                std::string lp = vt + "encoder.layers." + std::to_string(l) + ".";
                if (!find_opt(lp + "input_layernorm.weight"))
                    lp = vt + "layers." + std::to_string(l) + ".";

                const auto &ln1 = find(lp + "input_layernorm.weight");
                const auto &kn = find(lp + "self_attn.k_norm.weight");
                const auto &qn = find(lp + "self_attn.q_norm.weight");
                const auto &kw = find(lp + "self_attn.k_proj.linear.weight");
                const auto &vw = find(lp + "self_attn.v_proj.linear.weight");
                const auto &qw = find(lp + "self_attn.q_proj.linear.weight");
                const auto &ow_w = find(lp + "self_attn.o_proj.linear.weight");
                const auto &pan = find(lp + "post_attention_layernorm.weight");

                snapshot_ln1(ln1, nullptr, false);
                auto compute_kv_tile_gemma4 = [&](int k0, int kn_tot) {
                    for (int s0 = 0; s0 < kn_tot; s0 += chunk_sz) {
                        int sn = std::min(chunk_sz, kn_tot - s0);
                        const float *h_in = get_ln1_rows(k0 + s0, sn, ln1, nullptr, false);
                        linear_tiled(h_in, d_kv_tmp, sn, H, kw, nullptr, dequant_f32, H);
                        vis_head_rmsnorm_k<<<sn * m.num_kv_heads, 32, 0, stream_>>>(d_kv_tmp, dev_ptr<float>(kn), sn, m.num_kv_heads, m.head_dim, m.eps);
                        vis_rope_2d_k<<<dim3(sn, m.num_kv_heads), 64, 0, stream_>>>(d_kv_tmp, d_pa, d_pb, d_inv_freq, k0 + s0, m.num_kv_heads, m.head_dim, 0);
                        vis_copy_f32_slice_k<<<(sn * H + 255) / 256, 256, 0, stream_>>>(d_kv_tmp, d_K, s0, sn, H);

                        linear_tiled(h_in, d_kv_tmp, sn, H, vw, nullptr, dequant_f32, H);
                        vis_head_rmsnorm_k<<<sn * m.num_kv_heads, 32, 0, stream_>>>(d_kv_tmp, nullptr, sn, m.num_kv_heads, m.head_dim, m.eps);
                        vis_copy_f32_slice_k<<<(sn * H + 255) / 256, 256, 0, stream_>>>(d_kv_tmp, d_V, s0, sn, H);
                    }
                };

                int loaded_k0 = -1;
                if (n_tok <= kv_tile) {
                    compute_kv_tile_gemma4(0, n_tok);
                    loaded_k0 = 0;
                }

                std::vector<int> active_k0;
                active_k0.reserve(size_t((n_tok + kv_tile - 1) / kv_tile));
                for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                    int cn = std::min(chunk_sz, n_tok - c0);
                    const float *q_in = get_ln1_rows(c0, cn, ln1, nullptr, false);
                    linear_tiled(q_in, d_q_chunk, cn, H, qw, nullptr, dequant_f32, H);
                    vis_head_rmsnorm_k<<<cn * m.num_heads, 32, 0, stream_>>>(d_q_chunk, dev_ptr<float>(qn), cn, m.num_heads, m.head_dim, m.eps);
                    vis_rope_2d_k<<<dim3(cn, m.num_heads), 64, 0, stream_>>>(d_q_chunk, d_pa, d_pb, d_inv_freq, c0, m.num_heads, m.head_dim, 0);
                    active_k0.clear();
                    for (int k0 = 0; k0 < n_tok; k0 += kv_tile)
                        active_k0.push_back(k0);
                    const int n_act = int(active_k0.size());
                    if (n_act > 1 && loaded_k0 == active_k0.back())
                        std::reverse(active_k0.begin(), active_k0.end());
                    for (int ti = 0; ti < n_act; ++ti) {
                        int k0 = active_k0[ti];
                        int kn_tot = std::min(kv_tile, n_tok - k0);
                        if (loaded_k0 != k0) {
                            compute_kv_tile_gemma4(k0, kn_tot);
                            loaded_k0 = k0;
                        }
                        vis_flash_attn_k<<<dim3((cn + 31) / 32, m.num_heads), 256, 0, stream_>>>(
                            d_q_chunk, d_K, d_V, nullptr, d_ctx_acc, d_m_buf, d_l_buf,
                            c0, cn, k0, kn_tot, ti == 0, ti + 1 == n_act,
                            m.num_heads, m.num_kv_heads, m.head_dim, 1.0f);
                    }
                    linear_tiled(d_ctx_acc, d_h_chunk, cn, H, ow_w, nullptr, dequant_f32, H);
                    vis_norm_k<<<cn, 256, 0, stream_>>>(d_h_chunk, d_kv_tmp, dev_ptr<void>(pan), false, nullptr, false, 0, cn, H, m.eps, false);
                    vis_add_resid_chunk_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_x, d_kv_tmp, c0, cn, H);
                }

                const auto &pfn = find(lp + "pre_feedforward_layernorm.weight");
                const auto &gw_w = find(lp + "mlp.gate_proj.linear.weight");
                const auto &uw_w = find(lp + "mlp.up_proj.linear.weight");
                const auto &dw_w = find(lp + "mlp.down_proj.linear.weight");
                const auto &pfno = find(lp + "post_feedforward_layernorm.weight");
                for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                    int cn = std::min(chunk_sz, n_tok - c0);
                    vis_norm_k<<<cn, 256, 0, stream_>>>(d_x, d_h_chunk, dev_ptr<void>(pfn), false, nullptr, false, c0, cn, H, m.eps, false);
                    linear_tiled(d_h_chunk, d_mlp_a, cn, H, gw_w, nullptr, dequant_f32, I);
                    linear_tiled(d_h_chunk, d_mlp_b, cn, H, uw_w, nullptr, dequant_f32, I);
                    vis_geglu_tanh_mul_k<<<(cn * I + 255) / 256, 256, 0, stream_>>>(d_mlp_a, d_mlp_b, cn * I);
                    linear_tiled(d_mlp_b, d_h_chunk, cn, I, dw_w, nullptr, dequant_f32, H);
                    vis_norm_k<<<cn, 256, 0, stream_>>>(d_h_chunk, d_kv_tmp, dev_ptr<void>(pfno), false, nullptr, false, 0, cn, H, m.eps, false);
                    vis_add_resid_chunk_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_x, d_kv_tmp, c0, cn, H);
                }
                vis_sync(stream_);
            }

            const int ks = pp.pooling_kernel_size;
            n_out = (gh / ks) * (gw / ks);
            const auto *sb = find_opt(vt + "std_bias");
            const auto *ss = find_opt(vt + "std_scale");
            vis_pool_gemma4_k<<<n_out, 256, 0, stream_>>>(
                d_x, sb ? dev_ptr<float>(*sb) : nullptr, ss ? dev_ptr<float>(*ss) : nullptr,
                d_q_chunk, gh, gw, ks, H, m.eps);
            const auto &proj_w = find(ev + "embedding_projection.weight");
            linear_tiled(d_q_chunk, d_mlp_a, n_out, H, proj_w, nullptr, dequant_f32, m.d_model);
            dst.resize(size_t(n_out) * size_t(m.d_model));
            finish_bf16_slice(d_mlp_a, 0, n_out);
            return;
        }

        if (m.vision_operator == "QWEN_MROPE_VIT") {
            const int ms = pp.merge_size;
            const std::string vp = "model.visual.";
            const float attn_scale = 1.0f / sqrtf(float(m.head_dim));
            for (int l = 0; l < m.depth; ++l) {
                std::string bp = vp + "blocks." + std::to_string(l) + ".";
                const auto &n1w = find(bp + "norm1.weight");
                const auto &n1b = find(bp + "norm1.bias");
                const auto &qkvw = find(bp + "attn.qkv.weight");
                const auto &qkvb = find(bp + "attn.qkv.bias");
                const auto &projw = find(bp + "attn.proj.weight");
                const auto &projb = find(bp + "attn.proj.bias");
                const auto &n2w = find(bp + "norm2.weight");
                const auto &n2b = find(bp + "norm2.bias");
                const auto &fc1w = find(bp + "mlp.linear_fc1.weight");
                const auto &fc1b = find(bp + "mlp.linear_fc1.bias");
                const auto &fc2w = find(bp + "mlp.linear_fc2.weight");
                const auto &fc2b = find(bp + "mlp.linear_fc2.bias");

                snapshot_ln1(n1w, &n1b, true);
                auto compute_kv_tile_qwen = [&](int k0, int kn_tot) {
                    trace.kv_rows += kn_tot;
                    trace.kv = true;
                    for (int s0 = 0; s0 < kn_tot; s0 += chunk_sz) {
                        int sn = std::min(chunk_sz, kn_tot - s0);
                        const float *h_in = get_ln1_rows(k0 + s0, sn, n1w, &n1b, true);
                        linear_tiled(h_in, d_q_chunk, sn, H, qkvw, &qkvb, dequant_f32, 3 * H);
                        vis_scatter_qkv_qwen_k<<<(sn * H + 255) / 256, 256, 0, stream_>>>(d_q_chunk, s0, sn, H, d_K, d_V);
                        vis_rope_2d_k<<<dim3(sn, m.num_heads), 64, 0, stream_>>>(d_K + size_t(s0) * H, d_pa, d_pb, d_inv_freq, k0 + s0, m.num_heads, m.head_dim, 1);
                    }
                    trace.kv = false;
                };

                int loaded_k0 = -1;
                if (n_tok <= kv_tile) {
                    compute_kv_tile_qwen(0, n_tok);
                    loaded_k0 = 0;
                }

                std::vector<int> active_k0;
                active_k0.reserve(size_t((n_tok + kv_tile - 1) / kv_tile));
                for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                    int cn = std::min(chunk_sz, n_tok - c0);
                    const float *q_in = get_ln1_rows(c0, cn, n1w, &n1b, true);
                    linear_tiled(q_in, d_q_chunk, cn, H, qkvw, &qkvb, dequant_f32, 3 * H);
                    vis_extract_q_qwen_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_q_chunk, d_kv_tmp, cn, H);
                    vis_rope_2d_k<<<dim3(cn, m.num_heads), 64, 0, stream_>>>(d_kv_tmp, d_pa, d_pb, d_inv_freq, c0, m.num_heads, m.head_dim, 1);
                    active_k0.clear();
                    for (int k0 = 0; k0 < n_tok; k0 += kv_tile)
                        active_k0.push_back(k0);
                    const int n_act = int(active_k0.size());
                    if (n_act > 1 && loaded_k0 == active_k0.back())
                        std::reverse(active_k0.begin(), active_k0.end());
                    for (int ti = 0; ti < n_act; ++ti) {
                        int k0 = active_k0[ti];
                        int kn_tot = std::min(kv_tile, n_tok - k0);
                        if (loaded_k0 != k0) {
                            compute_kv_tile_qwen(k0, kn_tot);
                            loaded_k0 = k0;
                        }
                        trace.begin(VisionTrace::Attention, stream_);
                        vis_tiled_attention(
                            d_kv_tmp, d_K, d_V, nullptr, d_ctx_acc, d_m_buf, d_l_buf,
                            c0, cn, k0, kn_tot, ti == 0, ti + 1 == n_act,
                            m.num_heads, m.head_dim, attn_scale, stream_);
                        trace.end(stream_);
                    }
                    linear_tiled(d_ctx_acc, d_h_chunk, cn, H, projw, &projb, dequant_f32, H);
                    vis_add_resid_chunk_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_x, d_h_chunk, c0, cn, H);
                }
                for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                    int cn = std::min(chunk_sz, n_tok - c0);
                    vis_norm_k<<<cn, 256, 0, stream_>>>(d_x, d_h_chunk, dev_ptr<void>(n2w), false, dev_ptr<void>(n2b), false, c0, cn, H, m.eps, true);
                    linear_tiled(d_h_chunk, d_mlp_a, cn, H, fc1w, &fc1b, dequant_f32, I, 2);
                    linear_tiled(d_mlp_a, d_kv_tmp, cn, I, fc2w, &fc2b, dequant_f32, H);
                    vis_add_resid_chunk_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_x, d_kv_tmp, c0, cn, H);
                }
                vis_sync(stream_);
                trace.drain();
            }

            const auto &mnw = find(vp + "merger.norm.weight");
            const auto &mnb = find(vp + "merger.norm.bias");
            const auto &m1w = find(vp + "merger.linear_fc1.weight");
            const auto &m1b = find(vp + "merger.linear_fc1.bias");
            const auto &m2w = find(vp + "merger.linear_fc2.weight");
            const auto &m2b = find(vp + "merger.linear_fc2.bias");
            const int m_dim = H * ms * ms;
            n_out = n_tok / (ms * ms);
            dst.resize(size_t(n_out) * size_t(m.d_model));
            const int out_chunk = std::max(1, (chunk_sz / (ms * ms)));
            trace.merger = true;
            for (int o0 = 0; o0 < n_out; o0 += out_chunk) {
                trace.begin(VisionTrace::Merger, stream_);
                int on = std::min(out_chunk, n_out - o0);
                int tok0 = o0 * (ms * ms);
                int tokn = on * (ms * ms);
                vis_norm_k<<<tokn, 256, 0, stream_>>>(d_x, d_h_chunk, dev_ptr<void>(mnw), false, dev_ptr<void>(mnb), false, tok0, tokn, H, m.eps, true);
                linear_tiled(d_h_chunk, d_mlp_a, on, m_dim, m1w, &m1b, dequant_f32, m_dim, 1);
                linear_tiled(d_mlp_a, d_q_chunk, on, m_dim, m2w, &m2b, dequant_f32, m.d_model, 0);
                finish_bf16_slice(d_q_chunk, o0, on);
            }
            return;
        }

        // PE_VIT
        {
            const int ds = pp.merge_size;
            const std::string vp = "model.vision_tower.";
            const auto &lnpre_w = find(vp + "ln_pre.weight");
            const auto &lnpre_b = find(vp + "ln_pre.bias");
            for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                int cn = std::min(chunk_sz, n_tok - c0);
                vis_norm_k<<<cn, 256, 0, stream_>>>(d_x, d_h_chunk, dev_ptr<void>(lnpre_w), false, dev_ptr<void>(lnpre_b), false, c0, cn, H, m.eps, true);
                vis_copy_f32_slice_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_h_chunk, d_x, c0, cn, H);
            }

            const float attn_scale = 1.0f / sqrtf(float(m.head_dim));
            for (int l = 0; l < m.depth; ++l) {
                std::string lp = vp + "layers." + std::to_string(l) + ".";
                const auto &n1w = find(lp + "norm1.weight");
                const auto &n1b = find(lp + "norm1.bias");
                const auto &qw = find(lp + "attn.q_proj.weight");
                const auto &qb = find(lp + "attn.q_proj.bias");
                const auto &kw = find(lp + "attn.k_proj.weight");
                const auto &kb = find(lp + "attn.k_proj.bias");
                const auto &vw = find(lp + "attn.v_proj.weight");
                const auto &vb = find(lp + "attn.v_proj.bias");
                const auto &ow_w = find(lp + "attn.proj.weight");
                const auto &ob = find(lp + "attn.proj.bias");
                const auto &n2w = find(lp + "norm2.weight");
                const auto &n2b = find(lp + "norm2.bias");
                const auto &fc1w = find(lp + "mlp.fc1.weight");
                const auto &fc1b = find(lp + "mlp.fc1.bias");
                const auto &fc2w = find(lp + "mlp.fc2.weight");
                const auto &fc2b = find(lp + "mlp.fc2.bias");

                snapshot_ln1(n1w, &n1b, true);
                auto compute_kv_tile_pe = [&](int k0, int kn_tot) {
                    trace.kv_rows += kn_tot;
                    trace.kv = true;
                    for (int s0 = 0; s0 < kn_tot; s0 += chunk_sz) {
                        int sn = std::min(chunk_sz, kn_tot - s0);
                        const float *h_in = get_ln1_rows(k0 + s0, sn, n1w, &n1b, true);
                        linear_tiled(h_in, d_kv_tmp, sn, H, kw, &kb, dequant_f32, H);
                        vis_rope_2d_k<<<dim3(sn, m.num_heads), 64, 0, stream_>>>(d_kv_tmp, d_pa, d_pb, d_inv_freq, k0 + s0, m.num_heads, m.head_dim, 1);
                        vis_copy_f32_slice_k<<<(sn * H + 255) / 256, 256, 0, stream_>>>(d_kv_tmp, d_K, s0, sn, H);

                        linear_tiled(h_in, d_kv_tmp, sn, H, vw, &vb, dequant_f32, H);
                        vis_copy_f32_slice_k<<<(sn * H + 255) / 256, 256, 0, stream_>>>(d_kv_tmp, d_V, s0, sn, H);
                    }
                    trace.kv = false;
                };

                int loaded_k0 = -1;
                if (n_tok <= kv_tile) {
                    compute_kv_tile_pe(0, n_tok);
                    loaded_k0 = 0;
                }

                bool is_global = (l < int(m.layer_types.size())) ? (m.layer_types[l] != 0) : (l == m.depth - 1 || ((l + 1) % 4 == 0));
                std::vector<int> active_k0;
                active_k0.reserve(size_t((n_tok + kv_tile - 1) / kv_tile));
                for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                    int cn = std::min(chunk_sz, n_tok - c0);
                    const float *q_in = get_ln1_rows(c0, cn, n1w, &n1b, true);
                    linear_tiled(q_in, d_q_chunk, cn, H, qw, &qb, dequant_f32, H);
                    vis_rope_2d_k<<<dim3(cn, m.num_heads), 64, 0, stream_>>>(d_q_chunk, d_pa, d_pb, d_inv_freq, c0, m.num_heads, m.head_dim, 1);
                    active_k0.clear();
                    for (int k0 = 0; k0 < n_tok; k0 += kv_tile) {
                        int kn_tot = std::min(kv_tile, n_tok - k0);
                        bool overlap = is_global ||
                                       (s_win[k0] <= s_win[c0 + cn - 1] && s_win[k0 + kn_tot - 1] >= s_win[c0]);
                        if (overlap)
                            active_k0.push_back(k0);
                    }
                    const int n_act = int(active_k0.size());
                    if (n_act > 1 && loaded_k0 == active_k0.back())
                        std::reverse(active_k0.begin(), active_k0.end());
                    for (int ti = 0; ti < n_act; ++ti) {
                        int k0 = active_k0[ti];
                        int kn_tot = std::min(kv_tile, n_tok - k0);
                        if (loaded_k0 != k0) {
                            compute_kv_tile_pe(k0, kn_tot);
                            loaded_k0 = k0;
                        }
                        trace.begin(VisionTrace::Attention, stream_);
                        vis_tiled_attention(
                            d_q_chunk, d_K, d_V, is_global ? nullptr : d_win, d_ctx_acc, d_m_buf, d_l_buf,
                            c0, cn, k0, kn_tot, ti == 0, ti + 1 == n_act,
                            m.num_heads, m.head_dim, attn_scale, stream_);
                        trace.end(stream_);
                    }
                    linear_tiled(d_ctx_acc, d_h_chunk, cn, H, ow_w, &ob, dequant_f32, H);
                    vis_add_resid_chunk_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_x, d_h_chunk, c0, cn, H);
                }

                for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                    int cn = std::min(chunk_sz, n_tok - c0);
                    vis_norm_k<<<cn, 256, 0, stream_>>>(d_x, d_h_chunk, dev_ptr<void>(n2w), false, dev_ptr<void>(n2b), false, c0, cn, H, m.eps, true);
                    linear_tiled(d_h_chunk, d_mlp_a, cn, H, fc1w, &fc1b, dequant_f32, I, 1);
                    linear_tiled(d_mlp_a, d_kv_tmp, cn, I, fc2w, &fc2b, dequant_f32, H);
                    vis_add_resid_chunk_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_x, d_kv_tmp, c0, cn, H);
                }
                vis_sync(stream_);
                trace.drain();
            }

            const auto &lnpost_w = find(vp + "ln_post.weight");
            const auto &lnpost_b = find(vp + "ln_post.bias");
            for (int c0 = 0; c0 < n_tok; c0 += chunk_sz) {
                int cn = std::min(chunk_sz, n_tok - c0);
                vis_norm_k<<<cn, 256, 0, stream_>>>(d_x, d_h_chunk, dev_ptr<void>(lnpost_w), false, dev_ptr<void>(lnpost_b), false, c0, cn, H, m.eps, true);
                vis_copy_f32_slice_k<<<(cn * H + 255) / 256, 256, 0, stream_>>>(d_h_chunk, d_x, c0, cn, H);
            }
            vis_sync(stream_);

            const auto &a1w = find("model.vision_adapter.fc1.weight");
            const auto &a2w = find("model.vision_adapter.fc2.weight");
            const auto &pw = find("model.vision_projection.weight");
            n_out = (gh / ds) * (gw / ds);
            const int flat_dim = H * ds * ds; // 6144
            const int out_chunk = std::max(1, std::min({n_out, chunk_sz, 288}));
            dst.resize(size_t(n_out) * size_t(m.d_model));
            trace.merger = true;
            for (int o0 = 0; o0 < n_out; o0 += out_chunk) {
                trace.begin(VisionTrace::Merger, stream_);
                int on = std::min(out_chunk, n_out - o0);
                vis_pixel_shuffle_pe_k<<<on, 256, 0, stream_>>>(d_x, d_inv, d_mlp_a, o0, on, gh, gw, ds, H);
                linear_tiled(d_mlp_a, d_q_chunk, on, flat_dim, a1w, nullptr, dequant_f32, 4096, 1);
                linear_tiled(d_q_chunk, d_mlp_a, on, 4096, a2w, nullptr, dequant_f32, 4096, 1);
                linear_tiled(d_mlp_a, d_q_chunk, on, 4096, pw, nullptr, dequant_f32, m.d_model, 0);
                finish_bf16_slice(d_q_chunk, o0, on);
            }
            return;
        }
    }
};

} // namespace pdx::vision
