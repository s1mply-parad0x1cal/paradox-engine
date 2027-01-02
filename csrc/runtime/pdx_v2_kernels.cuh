#pragma once
#include "v2_kv_formats.cuh"

namespace pdx::v2 {

PDX_DEVICE float v2_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

PDX_DEVICE float v2_silu(float x) { return x * v2_sigmoid(x); }

PDX_DEVICE float v2_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

PDX_DEVICE float v2_qsa_inv_freq(int pair) {
    switch (pair) {
    case 0: return 1.0f;
    case 1: return 0.604296386f;
    case 2: return 0.365174145f;
    case 3: return 0.220673397f;
    case 4: return 0.133352146f;
    case 5: return 0.0805842131f;
    case 6: return 0.0486967526f;
    case 7: return 0.0294272732f;
    case 8: return 0.0177827943f;
    case 9: return 0.0107460786f;
    case 10: return 0.00649381662f;
    case 11: return 0.0039241896f;
    case 12: return 0.00237137382f;
    case 13: return 0.00143301266f;
    case 14: return 0.000865964335f;
    case 15: return 0.000523299095f;
    case 16: return 0.000316227786f;
    case 17: return 0.0001910953f;
    case 18: return 0.000115478193f;
    case 19: return 6.97830546e-05f;
    case 20: return 4.21696532e-05f;
    case 21: return 2.54829665e-05f;
    case 22: return 1.53992642e-05f;
    case 23: return 9.3057206e-06f;
    case 24: return 5.62341347e-06f;
    case 25: return 3.39820826e-06f;
    case 26: return 2.0535249e-06f;
    case 27: return 1.24093776e-06f;
    case 28: return 7.49894241e-07f;
    case 29: return 4.53158378e-07f;
    case 30: return 2.73841977e-07f;
    case 31: return 1.65481708e-07f;
    default: return 0.0f;
    }
}

PDX_DEVICE float v2_conv_shift_tap(const float *raw, int stride, int c, int count, int offset_from_end,
                                   float h0, float h1, float h2, bool round_bf16) {
    int t = count - offset_from_end;
    if (t >= 0) {
        float v = raw[size_t(t) * stride + c];
        return round_bf16 ? v2_bf(v) : v;
    }
    int hi = 3 + t;
    return hi == 0 ? h0 : (hi == 1 ? h1 : h2);
}

PDX_DEVICE void v2_sincos(float ang, float &s, float &c) {
#if defined(__CUDACC__)
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    double d = static_cast<double>(ang);
    double r = d - kTwoPi * rint(d * kInvTwoPi);
    __sincosf(static_cast<float>(r), &s, &c);
#else
    c = cosf(ang);
    s = sinf(ang);
#endif
}

PDX_DEVICE float v2_fp16_to_f32(U16 h) {
#if defined(__CUDACC__)
    return __half2float(__ushort_as_half(h));
#elif defined(__HIP_DEVICE_COMPILE__)
    union {
        uint16_t u;
        _Float16 f;
    } c{h};
    return static_cast<float>(c.f);
#else
    return pdx::ref::fp16_to_f32(h);
#endif
}

PDX_DEVICE void v2_emit_q8(float (&v)[4], int *x, float *dx, int block) {
    int packed = 0;
    float scale = 0.0f;
    pdx::fwht128_q8_warp(v, packed, scale);
    x[block * 32 + (threadIdx.x & 31)] = packed;
    if ((threadIdx.x & 31) == 0)
        dx[block] = scale;
}

// -----------------------------------------------------------------------------
// Compact Data Structures
// -----------------------------------------------------------------------------

struct V2QsaLayerState {
    void *kv_ring_k;         // [ring_cap] rows of kv_row_bytes
    void *kv_ring_v;         // [ring_cap] rows of kv_row_bytes
    void *kv_tent_k;         // [9] rows of kv_row_bytes
    void *kv_tent_v;         // [9] rows of kv_row_bytes
    void *k_pool;            // [(ring_cap / 4) * 128] U16 (BF16) or float (FP32)
    float *k_raw_ring;       // [16 * 128]
    float *k_raw_tent;       // [9 * 128]
    const U16 *idx_norm_k;   // [128]
    int kv_row_bytes;        // 1024 (FP16), 544 (Q8), or 288 (Q4)
    int ring_cap;            // per-layer KV ring capacity (RING for target, mtp_ring for MTP)
};

struct V2GdnLayerState {
    float *state;            // [32 * 128 * 128] FP32
    float *conv_hist;        // [3 * 8192] FP32
    float *j_qkv;            // [9 * 8192] FP32 (post-conv normalized QKV for state replay)
    float *j_raw_qkv;        // [9 * 8192] FP32 (pre-conv BF16-rounded QKV for conv_hist commit)
    float2 *j_ab;            // [9 * 32] FP32
    const U16 *conv_w;       // [8192 * 4] BF16
    const U16 *in_a;         // [32 * 2048] BF16
    const U16 *in_b;         // [32 * 2048] BF16
    const U16 *dt_bias;      // [32] BF16
    const U16 *a_log;        // [32] BF16
    const U16 *norm_w;       // [128] BF16
};

// -----------------------------------------------------------------------------
// General Utilities & HyperConnections
// -----------------------------------------------------------------------------

__global__ void v2_round_bf16_k(float *data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        data[i] = v2_bf(data[i]);
}

__global__ void v2_bf16_to_f32_k(const U16 *in_bf16, float *out_f32, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out_f32[i] = v2_from_bf(in_bf16[i]);
}

__global__ void v2_broadcast_streams_k(const float *emb_f32, U16 *res_hc, int m, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * hidden)
        return;
    int t = i / hidden;
    int d = i % hidden;
    U16 val = v2_bits_bf(emb_f32[i]);
    for (int s = 0; s < 4; ++s)
        res_hc[(t * 4 + s) * hidden + d] = val;
}

__global__ void v2_fwht_q8_from_f32_k(const float *in_f32, const float *diag, int *x, float *dx, int m, int K) {
    int quad = blockIdx.x * blockDim.x + threadIdx.x;
    int qpt = K / 4;
    if (quad >= m * qpt)
        return;
    int t = quad / qpt;
    int j = (quad % qpt) * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = in_f32[size_t(t) * K + j + i] * diag[j + i];
    v2_emit_q8(v, x, dx, quad >> 5);
}

__global__ void v2_fwht_q8_from_bf16_k(const U16 *in_bf16, const float *diag, int *x, float *dx, int m, int K) {
    int quad = blockIdx.x * blockDim.x + threadIdx.x;
    int qpt = K / 4;
    if (quad >= m * qpt)
        return;
    int t = quad / qpt;
    int j = (quad % qpt) * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = v2_from_bf(in_bf16[size_t(t) * K + j + i]) * diag[j + i];
    v2_emit_q8(v, x, dx, quad >> 5);
}

// Per-stream zero-centered RMSNorm producing FP32 xn[m, 8192], optionally fusing prior block combine.
// Grid: dim3(4, m), Block: 256 (8 KiB smem). Pass const_cast<U16*>(res_hc) when prev_block_out == nullptr.
__global__ void v2_hc_norm_k(U16 *res_hc, const float *prev_block_out, const float *prev_inject,
                             const U16 *w_norm, float *xn, int hidden) {
    __shared__ float row[2048];
    int s = blockIdx.x;
    int t = blockIdx.y;
    const size_t row_off = size_t(t * 4 + s) * hidden;
    U16 *src = res_hc + row_off;
    const U16 *wn = w_norm + size_t(s) * hidden;
    float *dst = xn + row_off;
    float sq = 0.0f;
    if (prev_block_out != nullptr) {
        const float w = 2.0f * v2_sigmoid(prev_inject[t * 4 + s]);
        const float *p_row = prev_block_out + size_t(t) * hidden;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            float pv = v2_bf(p_row[d]);
            U16 nb = v2_bits_bf(v2_from_bf(src[d]) + pv * w);
            src[d] = nb;
            float v = v2_from_bf(nb);
            row[d] = v;
            sq = fmaf(v, v, sq);
        }
    } else {
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = v2_from_bf(src[d]);
            row[d] = v;
            sq = fmaf(v, v, sq);
        }
    }
    float inv = rsqrtf(v2_block_sum<256>(sq) / float(hidden) + 1e-6f);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x)
        dst[d] = row[d] * inv * (1.0f + v2_from_bf(wn[d]));
}

PDX_DEVICE int8_t v2_i8_from_word(int word, int byte_idx) {
    return static_cast<int8_t>((word >> (byte_idx << 3)) & 0xFF);
}

// Unpack uint4 (8 BF16s) into float[8]
// Q8_0 [256, 8192] down mix + optional fused block inject [4, 8192].
// Grid: dim3(w_inject ? 68 : 64, m), Block: 128 (4 warps/CTA -> high CU occupancy at m=1 and m=7).
__global__ void v2_hc_down_k(const float *xn, const int8_t *w_i8, const U16 *s_f16, float *lo,
                             const U16 *w_inject, float *inject_out, int hc_dim, int m) {
    int t = blockIdx.y;
    if (t >= m)
        return;

    if (blockIdx.x >= 64) {
        int s = blockIdx.x - 64;
        const U16 *wr = w_inject + size_t(s) * hc_dim;
        const float *xr = xn + size_t(t) * hc_dim;
        if (m <= 9) {
            float s0 = 0.0f;
            for (int i4 = threadIdx.x * 4; i4 < hc_dim; i4 += 512) {
                float4 xv = *reinterpret_cast<const float4 *>(xr + i4);
                uint2 wu = *reinterpret_cast<const uint2 *>(wr + i4);
                s0 = fmaf(xv.x, v2_from_bf(static_cast<U16>(wu.x & 0xFFFFu)), s0);
                s0 = fmaf(xv.y, v2_from_bf(static_cast<U16>(wu.x >> 16)), s0);
                s0 = fmaf(xv.z, v2_from_bf(static_cast<U16>(wu.y & 0xFFFFu)), s0);
                s0 = fmaf(xv.w, v2_from_bf(static_cast<U16>(wu.y >> 16)), s0);
            }
            float tot = v2_block_sum<128>(s0);
            if (threadIdx.x == 0)
                inject_out[t * 4 + s] = tot * 0.25f;
            return;
        }
        __shared__ float partial8[8];
        float s_lo = 0.0f, s_hi = 0.0f;
        for (int i = threadIdx.x; i < hc_dim; i += 256) {
            s_lo = fmaf(xr[i], v2_from_bf(wr[i]), s_lo);
            if (i + 128 < hc_dim)
                s_hi = fmaf(xr[i + 128], v2_from_bf(wr[i + 128]), s_hi);
        }
        s_lo = v2_warp_sum(s_lo);
        s_hi = v2_warp_sum(s_hi);
        if ((threadIdx.x & 31) == 0) {
            partial8[threadIdx.x >> 5] = s_lo;
            partial8[(threadIdx.x >> 5) + 4] = s_hi;
        }
        __syncthreads();
        float tot = (threadIdx.x < 8) ? partial8[threadIdx.x] : 0.0f;
        tot = v2_warp_sum(tot);
        if (threadIdx.x == 0)
            inject_out[t * 4 + s] = tot * 0.25f;
        return;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    const int blocks = hc_dim >> 5;
    const int8_t *wr = w_i8 + size_t(row) * hc_dim;
    const U16 *sr = s_f16 + size_t(row) * blocks;
    const float *xrow = xn + size_t(t) * hc_dim;
    float s0 = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        float sc = v2_fp16_to_f32(sr[b]);
        const int *wi = reinterpret_cast<const int *>(wr + b * 32);
        const int4 q0 = reinterpret_cast<const int4 *>(wi)[0];
        const int4 q1 = reinterpret_cast<const int4 *>(wi)[1];
        const int words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const float4 *xp = reinterpret_cast<const float4 *>(xrow + b * 32);
        float bsum = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xp[g];
            int wd = words[g];
            bsum = fmaf(v2_bf(float(v2_i8_from_word(wd, 0)) * sc), xv.x, bsum);
            bsum = fmaf(v2_bf(float(v2_i8_from_word(wd, 1)) * sc), xv.y, bsum);
            bsum = fmaf(v2_bf(float(v2_i8_from_word(wd, 2)) * sc), xv.z, bsum);
            bsum = fmaf(v2_bf(float(v2_i8_from_word(wd, 3)) * sc), xv.w, bsum);
        }
        s0 += bsum;
    }
    s0 = v2_warp_sum(s0);
    if (lane == 0)
        lo[size_t(t) * 256 + row] = v2_silu(s0 * 0.25f);
}

// Q8_0 [8192, 256] up mix + sigmoid + 4-stream collapse -> BF16 mixed[m, 2048].
// Grid: dim3(hidden / 8, m), Block: 256 (1 KiB smem -> max WGP occupancy).
__global__ void v2_hc_up_collapse_k(const float *xn, const float *lo, const int8_t *w_i8, const U16 *s_f16,
                                    float *mixed_out, int hidden, int m) {
    __shared__ float s_lo[256];
    int t = blockIdx.y;
    if (t >= m)
        return;
    s_lo[threadIdx.x] = lo[size_t(t) * 256 + threadIdx.x];
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 8 + wid;
    int stream_idx = lane >> 3; // 0..3
    int k_blk = lane & 7;       // 0..7
    int row = stream_idx * hidden + d;

    float sc = v2_fp16_to_f32(s_f16[size_t(row) * 8 + k_blk]);
    const int *wi = reinterpret_cast<const int *>(w_i8 + size_t(row) * 256 + k_blk * 32);
    const int4 q0 = reinterpret_cast<const int4 *>(wi)[0];
    const int4 q1 = reinterpret_cast<const int4 *>(wi)[1];
    const int words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

    const float *lo_p = s_lo + k_blk * 32;
    float dot = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        int wd = words[g];
        dot = fmaf(v2_bf(float(v2_i8_from_word(wd, 0)) * sc), lo_p[g * 4 + 0], dot);
        dot = fmaf(v2_bf(float(v2_i8_from_word(wd, 1)) * sc), lo_p[g * 4 + 1], dot);
        dot = fmaf(v2_bf(float(v2_i8_from_word(wd, 2)) * sc), lo_p[g * 4 + 2], dot);
        dot = fmaf(v2_bf(float(v2_i8_from_word(wd, 3)) * sc), lo_p[g * 4 + 3], dot);
    }
    dot += v2_shfl_xor(dot, 1);
    dot += v2_shfl_xor(dot, 2);
    dot += v2_shfl_xor(dot, 4);

    float contrib = (k_blk == 0) ? (xn[size_t(t * 4 + stream_idx) * hidden + d] * v2_sigmoid(dot)) : 0.0f;
    contrib += v2_shfl_xor(contrib, 8);
    contrib += v2_shfl_xor(contrib, 16);

    float mval = v2_bf(contrib * 0.25f);
    if (lane == 0)
        mixed_out[size_t(t) * hidden + d] = mval;
}

// Block inject weights: w_inject[4, 8192] BF16 -> inject[m, 4] float. Grid: dim3(4, m), Block: 256.
__global__ void v2_hc_inject_k(const float *xn, const U16 *w_inject, float *inject, int hc_dim) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    const float *xr = xn + size_t(t) * hc_dim;
    const U16 *wr = w_inject + size_t(s) * hc_dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hc_dim; i += blockDim.x)
        sum = fmaf(xr[i], v2_from_bf(wr[i]), sum);
    sum = v2_block_sum<256>(sum);
    if (threadIdx.x == 0)
        inject[t * 4 + s] = sum * 0.25f;
}

// Combine block_out (f32, bf16-rounded) into res_hc[m, 4, hidden] U16. Grid: dim3(hidden / 256, m), Block: 256.
__global__ void v2_hc_combine_k(U16 *res_hc, const float *block_out, const float *inject, int m, int hidden) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m || d >= hidden)
        return;
    float out_v = v2_bf(block_out[size_t(t) * hidden + d]);
    const float *inj = inject + t * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t idx = size_t(t * 4 + s) * hidden + d;
        float w = 2.0f * v2_sigmoid(inj[s]);
        res_hc[idx] = v2_bits_bf(v2_from_bf(res_hc[idx]) + out_v * w);
    }
}

// -----------------------------------------------------------------------------
// Layer-1 PLE / Engram (ENGRAM_8B_8T)
// -----------------------------------------------------------------------------

// Stage 1: RMSNorm(+1) on key_raw & res_hc -> gate -> gated = val * gate -> normed(+1)
// Grid: dim3(4, m), Block: 256. Uses 16 KiB smem.
__global__ void v2_ple_gate_norm_k(const float *key_raw, const float *val_raw, const U16 *res_hc,
                                   const U16 *norm_key, const U16 *norm_query, const U16 *norm_conv,
                                   float *gated_out, float *normed_out, int hidden) {
    __shared__ float kbuf[2048];
    __shared__ float qbuf[2048];
    int s = blockIdx.x;
    int t = blockIdx.y;
    size_t off = size_t(t * 4 + s) * hidden;

    float ksq = 0.0f, qsq = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float kv = v2_bf(key_raw[off + d]);
        float qv = v2_from_bf(res_hc[off + d]);
        kbuf[d] = kv;
        qbuf[d] = qv;
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    float kinv = rsqrtf(v2_block_sum<256>(ksq) / float(hidden) + 1e-6f);
    float qinv = rsqrtf(v2_block_sum<256>(qsq) / float(hidden) + 1e-6f);

    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float kn = v2_bf(kbuf[d] * kinv * (1.0f + v2_from_bf(norm_key[size_t(s) * hidden + d])));
        float qn = v2_bf(qbuf[d] * qinv * (1.0f + v2_from_bf(norm_query[size_t(s) * hidden + d])));
        dot = fmaf(kn, qn, dot);
    }
    float sval = v2_block_sum<256>(dot) * rsqrtf(float(hidden));
    float sgn = (sval == 0.0f) ? 0.0f : ((sval > 0.0f) ? 1.0f : -1.0f);
    float gate = v2_sigmoid(sgn * sqrtf(fmaxf(fabsf(sval), 1e-6f)));

    float gsq = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float gv = v2_bf(val_raw[size_t(t) * hidden + d]) * gate;
        kbuf[d] = gv;
        gated_out[off + d] = gv;
        gsq = fmaf(gv, gv, gsq);
    }
    float ginv = rsqrtf(v2_block_sum<256>(gsq) / float(hidden) + 1e-6f);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x)
        normed_out[off + d] = kbuf[d] * ginv * (1.0f + v2_from_bf(norm_conv[size_t(s) * hidden + d]));
}

// Stage 2: Dilated-3 causal K=4 conv1d + silu + combine into res_hc.
// Grid: dim3(8192 / 256, m), Block: 256.
__global__ void v2_ple_conv_combine_k(U16 *res_hc, const float *gated_in, const float *normed_in,
                                      const float *conv_hist, const U16 *conv_w, const pdx::Cursor *cur,
                                      int fixed_pos, int m, int hc_dim) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m || c >= hc_dim)
        return;
    int base = (fixed_pos >= 0) ? fixed_pos : cur->pos;
    int p = base + t;
    float acc = 0.0f;
#pragma unroll
    for (int k_tap = 0; k_tap < 4; ++k_tap) {
        int lookback = (3 - k_tap) * 3; // 9, 6, 3, 0
        int tp = t - lookback;
        float x = 0.0f;
        if (tp >= 0) {
            x = normed_in[size_t(tp) * hc_dim + c];
        } else if (p - lookback >= 0) {
            int slot = (p - lookback) % 9;
            x = conv_hist[size_t(slot) * hc_dim + c];
        }
        acc = fmaf(x, v2_from_bf(conv_w[size_t(c) * 4 + k_tap]), acc);
    }
    size_t idx = size_t(t) * hc_dim + c;
    float combined = v2_from_bf(res_hc[idx]) + gated_in[idx] + v2_silu(acc);
    res_hc[idx] = v2_bits_bf(combined);
}

struct V2PdxeVramParams {
    const uint8_t *rows;
    uint32_t mode;      // 1 = PDXE_HOST_Q6 (104 B/row), 2 = PDXE_HOST_Q4 (72 B/row)
    uint32_t row_bytes; // 104 or 72
    int32_t eos_token_id;
    int32_t heads_per;
    uint64_t mults[3];
    uint64_t head_offsets[16];
    uint64_t head_vocabs[16];
};

PDX_DEVICE float v2_fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return __uint_as_float(f32);
}

// Zero-spill Wave32/warp on-device Engram gather for --pdxe-vram.
// Grid: dim3(16, m), Block: 32 (one 32-lane warp per (head, token)).
__global__ void v2_pdxe_vram_gather_k(V2PdxeVramParams p, const int32_t *ids, const int32_t *ple_tok_hist,
                                      U16 *ple_out, int m) {
    const int hi = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (i >= m || hi >= 16 || lane >= 32)
        return;

    const int32_t tok0 = ids[i];
    const int32_t raw_p1 = (i - 1 >= 0) ? ids[i - 1] : ple_tok_hist[0];
    const int32_t raw_p2 = (i - 2 >= 0) ? ids[i - 2] : (i == 1 ? ple_tok_hist[0] : ple_tok_hist[1]);
    const bool cut1 = (raw_p1 < 0) || (raw_p1 == p.eos_token_id);
    const int32_t ctx1 = cut1 ? p.eos_token_id : raw_p1;
    const bool cut2 = cut1 || (raw_p2 < 0) || (raw_p2 == p.eos_token_id);
    const int32_t ctx2 = cut2 ? p.eos_token_id : raw_p2;

    uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(tok0)) * p.mults[0];
    mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx1)) * p.mults[1];
    if (hi >= p.heads_per)
        mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx2)) * p.mults[2];
    const uint64_t row = (mixed % p.head_vocabs[hi]) + p.head_offsets[hi];

    const uint8_t *src = p.rows + size_t(row) * size_t(p.row_bytes);
    const uint16_t *scales_h = reinterpret_cast<const uint16_t *>(src);
    const uint32_t *words = reinterpret_cast<const uint32_t *>(src + 8);
    U16 *dst = ple_out + size_t(i) * 2048u + size_t(hi) * 128u;

    if (p.mode == 2) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = v2_fp16_to_fp32(scales_h[g]);
            const uint32_t *w = words + g * 4;
            const uint32_t u = (w[lane >> 3] >> ((lane & 7) * 4)) & 0xFu;
            const int q = static_cast<int>(u) - 8;
            dst[g * 32 + lane] = v2_bits_bf(static_cast<float>(q) * sc);
        }
    } else {
        const int bit = 6 * lane;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = v2_fp16_to_fp32(scales_h[g]);
            const uint32_t *w = words + g * 6;
            uint32_t u = w[wi] >> sh;
            if (sh > 26)
                u |= (w[wi + 1] << (32 - sh));
            const int q = static_cast<int>(u & 0x3Fu) - 32;
            dst[g * 32 + lane] = v2_bits_bf(static_cast<float>(q) * sc);
        }
    }
}

__global__ void v2_ple_commit_k(float *conv_hist, const float *normed_in, int base_pos, const pdx::Cursor *cur,
                                int fixed_count, int hc_dim, int32_t *ple_tok_hist = nullptr,
                                const int32_t *ids = nullptr) {
    int count = fixed_count ? fixed_count : cur->count;
    int pos = cur ? cur->pos : base_pos;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0 && ple_tok_hist != nullptr && ids != nullptr && count > 0) {
        int32_t p1 = ple_tok_hist[0];
        ple_tok_hist[1] = (count >= 2) ? ids[count - 2] : p1;
        ple_tok_hist[0] = ids[count - 1];
    }
    if (idx >= count * hc_dim)
        return;
    int t = idx / hc_dim;
    if (t < count - 9)
        return;
    int c = idx % hc_dim;
    int slot = (pos + t) % 9;
    conv_hist[size_t(slot) * hc_dim + c] = normed_in[idx];
}

// -----------------------------------------------------------------------------
// GDN_2_1 (FP32 state & conv history, plain linear_attn.norm, sigmoid(z))
// -----------------------------------------------------------------------------

// Compute a, b from BF16 weights -> (decay, beta), plus fused FWHT-Q8 for vl.in in blockIdx.x >= value_heads.
// Grid: dim3(value_heads + n_fwht, m), Block: 128.
__global__ void v2_gdn_gates_k(const float *x, const U16 *in_a, const U16 *in_b,
                               const U16 *dt_bias, const U16 *a_log, float2 *ab,
                               const float *in_diag, int *in_q8, float *in_dx, int hidden, int m) {
    int vh = blockIdx.x;
    int t = blockIdx.y;
    if (t >= m)
        return;

    int value_heads = 32; // matches Qwen4-35B-A3B & synthetic L3
    if (vh >= value_heads) {
        int quad_in_tok = (vh - value_heads) * 128 + threadIdx.x;
        int qpt = hidden >> 2;
        if (quad_in_tok >= qpt)
            return;
        int j = quad_in_tok * 4;
        float4 xv = *reinterpret_cast<const float4 *>(x + size_t(t) * hidden + j);
        float4 dv = *reinterpret_cast<const float4 *>(in_diag + j);
        float v[4] = {xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w};
        v2_emit_q8(v, in_q8, in_dx, t * (hidden >> 7) + (quad_in_tok >> 5));
        return;
    }

    const U16 *ar = in_a + size_t(vh) * hidden;
    const U16 *br = in_b + size_t(vh) * hidden;
    const float *xr = x + size_t(t) * hidden;
    float sa0 = 0.0f, sb0 = 0.0f;
    if (m <= 9) {
        for (int d = threadIdx.x * 8; d < hidden; d += 128 * 8) {
            uint4 au = *reinterpret_cast<const uint4 *>(ar + d);
            uint4 bu = *reinterpret_cast<const uint4 *>(br + d);
            float4 x0 = *reinterpret_cast<const float4 *>(xr + d);
            float4 x1 = *reinterpret_cast<const float4 *>(xr + d + 4);
            float aw[8], bw[8];
            v2_unpack_bf16x8(au, aw);
            v2_unpack_bf16x8(bu, bw);
            float xv[8] = {v2_bf(x0.x), v2_bf(x0.y), v2_bf(x0.z), v2_bf(x0.w),
                           v2_bf(x1.x), v2_bf(x1.y), v2_bf(x1.z), v2_bf(x1.w)};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sa0 = fmaf(xv[i], aw[i], sa0);
                sb0 = fmaf(xv[i], bw[i], sb0);
            }
        }
    } else {
        for (int d = threadIdx.x; d < hidden; d += 128) {
            float xv = v2_bf(xr[d]);
            sa0 = fmaf(xv, v2_from_bf(ar[d]), sa0);
            sb0 = fmaf(xv, v2_from_bf(br[d]), sb0);
        }
    }
    sa0 = v2_block_sum<128>(sa0);
    sb0 = v2_block_sum<128>(sb0);
    if (threadIdx.x == 0) {
        float g = -expf(v2_from_bf(a_log[vh])) * v2_softplus(sa0 + v2_from_bf(dt_bias[vh]));
        ab[size_t(t) * 32 + vh] = make_float2(expf(g), v2_sigmoid(sb0));
    }
}

// Conv1d(K=4) + silu + fused L2-norm of Q [0..15] & K [16..31] in conv_out [m, 8192].
// Grid: dim3(conv_width / 128, m), Block: 128.
__global__ void v2_gdn_conv_l2norm_k(const float *qkv_raw, const float *conv_hist, const U16 *conv_w,
                                     float *conv_out, float *save_raw_out, int m, int conv_width,
                                     int qkvz_stride, int key_heads) {
    int blk = blockIdx.x;
    int t = blockIdx.y;
    int c = blk * 128 + threadIdx.x;
    if (t >= m || c >= conv_width)
        return;
    float acc = 0.0f;
#pragma unroll
    for (int k_tap = 0; k_tap < 4; ++k_tap) {
        int tp = t - (3 - k_tap);
        float v = (tp >= 0) ? v2_bf(qkv_raw[size_t(tp) * qkvz_stride + c])
                            : conv_hist[size_t(3 + tp) * conv_width + c];
        if (k_tap == 3 && save_raw_out != nullptr)
            save_raw_out[size_t(t) * conv_width + c] = v;
        acc = fmaf(v, v2_from_bf(conv_w[size_t(c) * 4 + k_tap]), acc);
    }
    float sv = v2_silu(acc);
    if (blk < 2 * key_heads) {
        float inv = rsqrtf(v2_block_sum<128>(sv * sv) + 1e-6f);
        if (blk < key_heads)
            inv *= rsqrtf(128.0f);
        sv *= inv;
    }
    conv_out[size_t(t) * conv_width + c] = sv;
}

__global__ void v2_gdn_conv_shift_k(const float *qkv_raw, float *conv_hist, int count, int conv_width, int qkvz_stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_width)
        return;
    float h0 = conv_hist[0 * conv_width + c];
    float h1 = conv_hist[1 * conv_width + c];
    float h2 = conv_hist[2 * conv_width + c];
    float n0 = v2_conv_shift_tap(qkv_raw, qkvz_stride, c, count, 3, h0, h1, h2, true);
    float n1 = v2_conv_shift_tap(qkv_raw, qkvz_stride, c, count, 2, h0, h1, h2, true);
    float n2 = v2_conv_shift_tap(qkv_raw, qkvz_stride, c, count, 1, h0, h1, h2, true);
    conv_hist[0 * conv_width + c] = n0;
    conv_hist[1 * conv_width + c] = n1;
    conv_hist[2 * conv_width + c] = n2;
}

// Register-resident FP32 GDN recurrent scan for single layer (prefill m>9 commits state, verify m<=9 keeps state immutable).
// Grid: dim3(32, 8), Block: 128 -> vd_split=8 (16 vd cols per CTA), 4 k_groups x 32 lanes per k_group.
// Each thread holds exactly 16 FP32 state elements in registers -> 0 spills across all 10 architectures!
__global__ void v2_gdn_scan_k(float *state, const float *conv_out, const float2 *ab, float *outs,
                              int m, int conv_width, bool write_back) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_red[4][32]; // reduction over 4 kd-groups (each group = 32 lanes -> max 16 cols)
    __shared__ float s_delta[16];

    const int vh = blockIdx.x;      // 0..31
    const int kh = vh >> 1;         // v_per_k = 2
    const int vd0 = blockIdx.y * 16;
    const int kg = threadIdx.x >> 5;   // 0..3 (32 kd elements per group)
    const int lane = threadIdx.x & 31; // 0..31 -> active for cols 0..15 and parity kd 0..31
    const int col = lane & 15;         // 0..15

    float *layer_s = state + (size_t(vh) * 128 + kg * 32) * 128 + vd0;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        // Thread (kg, lane) loads 16 vd elements? Wait: 16 cols * 32 kd = 512 elements per k_group -> 32 threads * 16 = 512!
        // Map lane (0..31) to kd_local = lane, wait then across columns i=0..15 we can't cross-reduce columns!
        // Instead map col = lane & 15 (0..15), half = lane >> 4 (0 or 1 -> 16 kd rows per half, total 32 kd rows per k_group!).
        s[i] = layer_s[(size_t((lane >> 4) * 16 + i) * 128) + col];
    }

    const int vd_half = lane >> 4; // 0..1
    for (int t = 0; t < m; ++t) {
        const float *co = conv_out + size_t(t) * conv_width;
        s_q[threadIdx.x] = co[kh * 128 + threadIdx.x];
        s_k[threadIdx.x] = co[2048 + kh * 128 + threadIdx.x];
        if (threadIdx.x < 16)
            s_v[threadIdx.x] = co[4096 + vh * 128 + vd0 + threadIdx.x];
        const float2 g = ab[size_t(t) * 32 + vh];
        __syncthreads();

        float kv = 0.0f;
        int kd_base = kg * 32 + vd_half * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            s[i] *= g.x;
            kv = fmaf(s[i], s_k[kd_base + i], kv);
        }
        kv += v2_shfl_xor(kv, 16); // combine vd_half 0 and 1 inside the same warp!
        if (lane < 16)
            s_red[kg][lane] = kv;
        __syncthreads();

        float tot_kv = 0.0f;
        if (threadIdx.x < 16) {
            tot_kv = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col];
            s_delta[col] = (s_v[col] - tot_kv) * g.y;
        }
        __syncthreads();

        float delta = s_delta[col];
        float out_p = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            s[i] = fmaf(s_k[kd_base + i], delta, s[i]);
            out_p = fmaf(s[i], s_q[kd_base + i], out_p);
        }
        out_p += v2_shfl_xor(out_p, 16);
        if (lane < 16)
            s_red[kg][lane] = out_p;
        __syncthreads();

        if (threadIdx.x < 16)
            outs[(size_t(t) * 32 + vh) * 128 + vd0 + col] =
                s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col];
        __syncthreads();
    }

    if (write_back) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
            layer_s[(size_t((lane >> 4) * 16 + i) * 128) + col] = s[i];
    }
}

// Batched multi-layer GDN state + conv commit for m <= 9 decode/verify across all n_gdn layers simultaneously.
// Grid: dim3(32, 8, n_gdn), Block: 128.
__global__ void v2_gdn_commit_all_k(const V2GdnLayerState *layers, const pdx::Cursor *cur, int conv_width) {
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_red[4][32];
    __shared__ float s_delta[16];

    const int count = cur->count;
    if (count <= 0)
        return;
    const int layer = blockIdx.z;
    const V2GdnLayerState &L = layers[layer];
    const int vh = blockIdx.x;
    const int kh = vh >> 1;
    const int vd0 = blockIdx.y * 16;
    const int kg = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane & 15;
    const int vd_half = lane >> 4;
    const int kd_base = kg * 32 + vd_half * 16;

    float *layer_s = L.state + (size_t(vh) * 128 + kg * 32) * 128 + vd0;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        s[i] = layer_s[(size_t(vd_half * 16 + i) * 128) + col];

    for (int t = 0; t < count; ++t) {
        const float *co = L.j_qkv + size_t(t) * conv_width;
        s_k[threadIdx.x] = co[2048 + kh * 128 + threadIdx.x];
        if (threadIdx.x < 16)
            s_v[threadIdx.x] = co[4096 + vh * 128 + vd0 + threadIdx.x];
        const float2 g = L.j_ab[size_t(t) * 32 + vh];
        __syncthreads();

        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            s[i] *= g.x;
            kv = fmaf(s[i], s_k[kd_base + i], kv);
        }
        kv += v2_shfl_xor(kv, 16);
        if (lane < 16)
            s_red[kg][lane] = kv;
        __syncthreads();

        if (threadIdx.x < 16) {
            float tot_kv = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col];
            s_delta[col] = (s_v[col] - tot_kv) * g.y;
        }
        __syncthreads();

        float delta = s_delta[col];
#pragma unroll
        for (int i = 0; i < 16; ++i)
            s[i] = fmaf(s_k[kd_base + i], delta, s[i]);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 16; ++i)
        layer_s[(size_t(vd_half * 16 + i) * 128) + col] = s[i];
}

__global__ void v2_gdn_save_raw_k(const float *qkv_raw, float *j_raw_qkv, int m, int conv_width, int qkvz_stride) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m && c < conv_width)
        j_raw_qkv[size_t(t) * conv_width + c] = v2_bf(qkv_raw[size_t(t) * qkvz_stride + c]);
}

__global__ void v2_gdn_commit_conv_all_k(const V2GdnLayerState *layers, const pdx::Cursor *cur, int conv_width) {
    int count = cur->count;
    int layer = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_width || count <= 0)
        return;
    const V2GdnLayerState &L = layers[layer];
    float h0 = L.conv_hist[0 * conv_width + c];
    float h1 = L.conv_hist[1 * conv_width + c];
    float h2 = L.conv_hist[2 * conv_width + c];
    float n0 = v2_conv_shift_tap(L.j_raw_qkv, conv_width, c, count, 3, h0, h1, h2, false);
    float n1 = v2_conv_shift_tap(L.j_raw_qkv, conv_width, c, count, 2, h0, h1, h2, false);
    float n2 = v2_conv_shift_tap(L.j_raw_qkv, conv_width, c, count, 1, h0, h1, h2, false);
    L.conv_hist[0 * conv_width + c] = n0;
    L.conv_hist[1 * conv_width + c] = n1;
    L.conv_hist[2 * conv_width + c] = n2;
}

// GDN norm + sigmoid(z) + fused vl.out FWHT-Q8 (1 warp = 128 dims = 1 value head).
// Grid: dim3((value_heads + 3) / 4, m), Block: 128. Static smem: 2048 B (warp-private, 0 __syncthreads).
__global__ void v2_gdn_norm_gate_fwht_k(const float *outs, const float *z_raw, const U16 *norm_w,
                                        const float *out_diag, int *out_q8, float *out_dx,
                                        int m, int value_heads, int conv_width, int qkvz_stride) {
    __shared__ float s_o[4][128];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vh = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (t >= m || vh >= value_heads)
        return;

    int d0 = lane * 4;
    size_t o_off = (size_t(t) * value_heads + vh) * 128 + d0;
    size_t z_off = size_t(t) * qkvz_stride + conv_width + vh * 128 + d0;
    float4 ov = *reinterpret_cast<const float4 *>(outs + o_off);
    float4 zv = *reinterpret_cast<const float4 *>(z_raw + z_off);
    uint2 nwu = *reinterpret_cast<const uint2 *>(norm_w + d0);
    float4 dv = *reinterpret_cast<const float4 *>(out_diag + vh * 128 + d0);

    float o[4] = {ov.x, ov.y, ov.z, ov.w};
    float z[4] = {v2_bf(zv.x), v2_bf(zv.y), v2_bf(zv.z), v2_bf(zv.w)};
    float nw[4] = {v2_from_bf(static_cast<U16>(nwu.x & 0xFFFFu)), v2_from_bf(static_cast<U16>(nwu.x >> 16)),
                   v2_from_bf(static_cast<U16>(nwu.y & 0xFFFFu)), v2_from_bf(static_cast<U16>(nwu.y >> 16))};
    float d[4] = {dv.x, dv.y, dv.z, dv.w};

    float inv;
    if (m <= 9) {
        float sq = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
        inv = rsqrtf(v2_warp_sum(sq) / 128.0f + 1e-6f);
    } else {
        s_o[wid][d0 + 0] = o[0];
        s_o[wid][d0 + 1] = o[1];
        s_o[wid][d0 + 2] = o[2];
        s_o[wid][d0 + 3] = o[3];
#if defined(__CUDACC__)
        __syncwarp(0xFFFFFFFFu);
#endif
        float s0 = s_o[wid][0 * 32 + lane];
        float s1 = s_o[wid][1 * 32 + lane];
        float s2 = s_o[wid][2 * 32 + lane];
        float s3 = s_o[wid][3 * 32 + lane];
        float p0 = v2_warp_sum(s0 * s0);
        float p1 = v2_warp_sum(s1 * s1);
        float p2 = v2_warp_sum(s2 * s2);
        float p3 = v2_warp_sum(s3 * s3);
        inv = rsqrtf(((p0 + p2) + (p1 + p3)) / 128.0f + 1e-6f);
    }
    // NOTE: Qwen4 linear_attn.norm.weight uses plain w (NOT 1 + w) and sigmoid(z)!
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = v2_bf(o[i] * inv * nw[i] * v2_sigmoid(z[i])) * d[i];

    v2_emit_q8(v, out_q8, out_dx, t * value_heads + vh);
}

// -----------------------------------------------------------------------------
// QSA_8_1_IDX4 (Indexer + Pool + Radix Top-512 + Stage-2 Split-K Sparse Attention)
// -----------------------------------------------------------------------------

// Project [m, hidden] x index_qk_proj[640, hidden] -> qk_buf[m, 640] + fused vl.in FWHT-Q8 in blockIdx.x >= 80.
// Grid: dim3(640 / 8 + n_fwht, m), Block: 256 (8 warps, 1 warp per output row).
__global__ void v2_qsa_index_proj_k(const float *x, const U16 *qk_proj_w, float *qk_buf,
                                    const float *in_diag, int *in_q8, float *in_dx, int m, int hidden) {
    int t = blockIdx.y;
    if (t >= m)
        return;

    if (blockIdx.x >= 80) {
        int quad_in_tok = (blockIdx.x - 80) * 256 + threadIdx.x;
        int qpt = hidden >> 2;
        if (quad_in_tok >= qpt)
            return;
        int j = quad_in_tok * 4;
        float4 xv = *reinterpret_cast<const float4 *>(x + size_t(t) * hidden + j);
        float4 dv = *reinterpret_cast<const float4 *>(in_diag + j);
        float v[4] = {xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w};
        v2_emit_q8(v, in_q8, in_dx, t * (hidden >> 7) + (quad_in_tok >> 5));
        return;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    const U16 *wr = qk_proj_w + size_t(row) * hidden;
    const float *xr = x + size_t(t) * hidden;
    float s0 = 0.0f;
    for (int d = lane * 8; d < hidden; d += 256) {
        uint4 wu = *reinterpret_cast<const uint4 *>(wr + d);
        float4 x0 = *reinterpret_cast<const float4 *>(xr + d);
        float4 x1 = *reinterpret_cast<const float4 *>(xr + d + 4);
        float w[8];
        v2_unpack_bf16x8(wu, w);
        float xv[8] = {v2_bf(x0.x), v2_bf(x0.y), v2_bf(x0.z), v2_bf(x0.w),
                       v2_bf(x1.x), v2_bf(x1.y), v2_bf(x1.z), v2_bf(x1.w)};
#pragma unroll
        for (int i = 0; i < 8; ++i)
            s0 = fmaf(xv[i], w[i], s0);
    }
    s0 = v2_warp_sum(s0);
    if (lane == 0)
        qk_buf[size_t(t) * 640 + row] = v2_bf(s0);
}

// Transform q_idx[m, 4, 128] (0..3), stage k_raw (4), and build k_pool blocks (5 .. 5+max_new_blks-1).
// Grid: dim3(5 + max_new_blks, m), Block: 128.
template <bool KPOOL_BF16 = true>
__global__ void v2_qsa_idx_q_k(const float *qk_buf, const U16 *q_norm, V2QsaLayerState qs,
                               void *k_pool_tent, const pdx::Cursor *cur, int fixed_pos, int mtp_offset,
                               float *q_idx_out, int m, int tent_slot, bool commit_direct, int ring) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int d = threadIdx.x; // 0..127

    if (h >= 5) {
        if (t != 0)
            return;
        int b_rel = h - 5;
        int tent_base = commit_direct ? base : (base - tent_slot);
        int end_p = base + m - 1;
        if (end_p < 3)
            return;
        int b_min = tent_base >> 2;
        int b_max = (end_p - 3) >> 2;
        int b = b_min + b_rel;
        if (b > b_max)
            return;
        __shared__ float s_blk[128];
        float sum = 0.0f;
#pragma unroll
        for (int off = 0; off < 4; ++off) {
            int tp = 4 * b + off;
            float v = 0.0f;
            if (tp >= base)
                v = qk_buf[size_t(tp - base) * 640 + 512 + d];
            else if (!commit_direct && tp >= tent_base)
                v = qs.k_raw_tent[size_t(tp - tent_base) * 128 + d];
            else
                v = qs.k_raw_ring[size_t(tp & 15) * 128 + d];
            sum += v;
        }
        float mean = sum * 0.25f;
        float inv = rsqrtf(v2_block_sum<128>(mean * mean) / 128.0f + 1e-6f);
        float kn = v2_bf(mean * inv * (1.0f + v2_from_bf(qs.idx_norm_k[d])));
        s_blk[d] = kn;
        __syncthreads();

        float out_v = kn;
        if (d < 64) {
            int pair = d & 31;
            float x0 = s_blk[pair];
            float x1 = s_blk[pair + 32];
            float freq = v2_qsa_inv_freq(pair);
            float ang = float(4 * b) * freq;
            float c = 0.0f, s = 0.0f;
            v2_sincos(ang, s, c);
            out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        if constexpr (KPOOL_BF16) {
            if (commit_direct)
                static_cast<U16 *>(qs.k_pool)[size_t(b % (ring >> 2)) * 128 + d] = v2_bits_bf(out_v);
            else
                static_cast<U16 *>(k_pool_tent)[size_t(b_rel) * 128 + d] = v2_bits_bf(out_v);
        } else {
            if (commit_direct)
                static_cast<float *>(qs.k_pool)[size_t(b % (ring >> 2)) * 128 + d] = out_v;
            else
                static_cast<float *>(k_pool_tent)[size_t(b_rel) * 128 + d] = out_v;
        }
        return;
    }

    if (t >= m)
        return;
    int pos = base + t;
    if (h == 4) {
        if (!commit_direct)
            qs.k_raw_tent[size_t(tent_slot + t) * 128 + d] = qk_buf[size_t(t) * 640 + 512 + d];
        return;
    }

    const float *in = qk_buf + size_t(t) * 640 + h * 128;
    float *out = q_idx_out + (size_t(t) * 4 + h) * 128;

    float v = in[d];
    float inv = rsqrtf(v2_block_sum<128>(v * v) / 128.0f + 1e-6f);
    float vn = v2_bf(v * inv * (1.0f + v2_from_bf(q_norm[d])));
    __shared__ float s_v[128];
    s_v[d] = vn;
    __syncthreads();

    if (d < 64) {
        int pair = d & 31;
        float x0 = s_v[pair];
        float x1 = s_v[pair + 32];
        float freq = v2_qsa_inv_freq(pair);
        float ang = float(pos) * freq;
        float c = 0.0f, s = 0.0f;
        v2_sincos(ang, s, c);
        float rv = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        out[d] = v2_bf(rv);
    } else {
        out[d] = vn;
    }
}

__global__ void v2_qsa_idx_k_ring_update_k(const float *qk_buf, V2QsaLayerState qs, const pdx::Cursor *cur,
                                           int fixed_pos, int mtp_offset, int m) {
    int t = (m > 16 ? m - 16 : 0) + blockIdx.x;
    if (t >= m)
        return;
    int d = threadIdx.x; // 0..127
    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int pos = base + t;
    qs.k_raw_ring[size_t(pos & 15) * 128 + d] = qk_buf[size_t(t) * 640 + 512 + d];
}

// Prepare main Q [m, 16, 256] (FP32, BF16-rounded) and store/quantize K, V to FP16/Q8/Q4 rows.
// Grid: dim3(16 + 4, m), Block: 256 (0..15: Q head, 16..17: K head, 18..19: V head)
template <int KV_BITS = 8>
__global__ void v2_qsa_prepare_heads_k(const float *raw, const U16 *qn, const U16 *kn, const pdx::Cursor *cur,
                                       int fixed_pos, int mtp_offset, V2QsaLayerState qs, float *q_out,
                                       int m, int tent_slot, bool commit_direct, int ring,
                                       const int32_t *mrope_thw = nullptr) {
    __shared__ float s_vec[256];
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..255
    if (t >= m)
        return;
    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int pos = base + t;
    const int rope_delta = reinterpret_cast<const int32_t *>(cur)[8];
    const float *in = raw + size_t(t) * 9216; // 8192 (q+gate) + 512 (k) + 512 (v)

    if (h < 16) {
        // Interleaved q_proj output: [16, 2, 256] -> q is h*512 + d
        float v = v2_bf(in[h * 512 + d]);
        float inv = rsqrtf(v2_block_sum<256>(v * v) / 256.0f + 1e-6f);
        float vn = v2_bf(v * inv * (1.0f + v2_from_bf(qn[d])));
        s_vec[d] = vn;
        __syncthreads();
        float ro = vn;
        if (d < 64) {
            int pair = d & 31;
            int p_tok = pos + rope_delta;
            if (mrope_thw) {
                int comp = (pair % 3 == 1) ? 1 : ((pair % 3 == 2 && pair < 30) ? 2 : 0);
                p_tok = mrope_thw[comp * m + t];
            }
            float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            float freq = v2_qsa_inv_freq(pair);
            float ang = float(p_tok) * freq;
            float c = 0.0f, s = 0.0f;
        v2_sincos(ang, s, c);
            ro = v2_bf((d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c));
        }
        q_out[(size_t(t) * 16 + h) * 256 + d] = ro;
        return;
    }

    int is_v = (h >= 18);
    int kvh = h & 1;
    float v = v2_bf(in[8192 + (is_v ? 512 : 0) + kvh * 256 + d]);
    float val = v;
    if (!is_v) {
        float inv = rsqrtf(v2_block_sum<256>(v * v) / 256.0f + 1e-6f);
        float vn = v2_bf(v * inv * (1.0f + v2_from_bf(kn[d])));
        s_vec[d] = vn;
        __syncthreads();
        val = vn;
        if (d < 64) {
            int pair = d & 31;
            int p_tok = pos + rope_delta;
            if (mrope_thw) {
                int comp = (pair % 3 == 1) ? 1 : ((pair % 3 == 2 && pair < 30) ? 2 : 0);
                p_tok = mrope_thw[comp * m + t];
            }
            float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            float freq = v2_qsa_inv_freq(pair);
            float ang = float(p_tok) * freq;
            float c = 0.0f, s = 0.0f;
        v2_sincos(ang, s, c);
            val = v2_bf((d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c));
        }
    }
    constexpr size_t kRowBytes = pdx::qsa_kv_row_bytes(KV_BITS);
    uint8_t *dst = nullptr;
    if (commit_direct) {
        int slot = pos % ring;
        dst = static_cast<uint8_t *>(is_v ? qs.kv_ring_v : qs.kv_ring_k) + size_t(slot) * kRowBytes;
    } else {
        dst = static_cast<uint8_t *>(is_v ? qs.kv_tent_v : qs.kv_tent_k) + size_t(tent_slot + t) * kRowBytes;
    }
    v2_store_kv_vec256<KV_BITS>(dst, kvh, d, val);
}

// Score k_pool blocks for token t.
// Grid: dim3(grid_x, m), Block: 256 (8 warps; each warp scores 1 block per loop step).
template <bool KPOOL_BF16 = true>
__global__ void v2_qsa_score_blks_k(const float *q_idx, V2QsaLayerState qs, const void *k_pool_tent,
                                    const pdx::Cursor *cur, int fixed_pos, int mtp_offset, float *scores_out,
                                    int m, int tent_slot, bool commit_direct, int ring) {
    __shared__ alignas(16) float sq[4 * 128]; // 2 KiB
    int t = blockIdx.y;
    if (t >= m)
        return;
    for (int i = threadIdx.x; i < 512; i += blockDim.x)
        sq[i] = q_idx[size_t(t) * 512 + i];
    __syncthreads();

    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int tent_base = commit_direct ? base : (base - tent_slot);
    int qpos = base + t;
    int live_oldest = commit_direct ? (base + m - ring) : (qpos - ring + 1);
    int vis_start = (live_oldest > 0) ? live_oldest : 0;
    int first_blk = (vis_start + 3) >> 2;
    int end_blk = (qpos + 1) >> 2;
    int nv = end_blk - first_blk;
    if ((qpos - vis_start + 1) <= 2051 || nv <= 512)
        return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b_min_tent = tent_base >> 2;
    const int pool_cap = ring >> 2;

    const float4 q0 = reinterpret_cast<const float4 *>(sq + 0 * 128)[lane];
    const float4 q1 = reinterpret_cast<const float4 *>(sq + 1 * 128)[lane];
    const float4 q2 = reinterpret_cast<const float4 *>(sq + 2 * 128)[lane];
    const float4 q3 = reinterpret_cast<const float4 *>(sq + 3 * 128)[lane];
    const float inv_sqrt128 = rsqrtf(128.0f);

    for (int b_off = (blockIdx.x * 8 + wid); b_off < nv; b_off += gridDim.x * 8) {
        int b = first_blk + b_off;
        float4 kv;
        if constexpr (KPOOL_BF16) {
            const U16 *kb = (!commit_direct && b >= b_min_tent)
                                ? (static_cast<const U16 *>(k_pool_tent) + size_t(b - b_min_tent) * 128)
                                : (static_cast<const U16 *>(qs.k_pool) + size_t(b % pool_cap) * 128);
            uint2 kv_u = reinterpret_cast<const uint2 *>(kb)[lane];
            kv = make_float4(v2_from_bf(static_cast<U16>(kv_u.x & 0xFFFFu)),
                             v2_from_bf(static_cast<U16>(kv_u.x >> 16)),
                             v2_from_bf(static_cast<U16>(kv_u.y & 0xFFFFu)),
                             v2_from_bf(static_cast<U16>(kv_u.y >> 16)));
        } else {
            const float *kb = (!commit_direct && b >= b_min_tent)
                                  ? (static_cast<const float *>(k_pool_tent) + size_t(b - b_min_tent) * 128)
                                  : (static_cast<const float *>(qs.k_pool) + size_t(b % pool_cap) * 128);
            kv = reinterpret_cast<const float4 *>(kb)[lane];
        }
        float d0 = q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
        float d1 = q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w;
        float d2 = q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w;
        float d3 = q3.x * kv.x + q3.y * kv.y + q3.z * kv.z + q3.w * kv.w;
        d0 = v2_warp_sum(d0);
        d1 = v2_warp_sum(d1);
        d2 = v2_warp_sum(d2);
        d3 = v2_warp_sum(d3);
        if (lane == 0) {
            float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * inv_sqrt128;
            scores_out[size_t(t) * pool_cap + b_off] = sc;
        }
    }
}

PDX_DEVICE uint32_t v2_float_order_key(float x) {
    uint32_t b = __float_as_uint(x);
    return (static_cast<int32_t>(b) < 0) ? ~b : (b ^ 0x80000000u);
}

// Deterministic radix top-512 over nv block scores + 8-warp parallel ascending emission. Zero local arrays.
// Grid: m, Block: 256.
__global__ void v2_qsa_topk_select_k(const float *scores_in, const pdx::Cursor *cur, int fixed_pos, int mtp_offset,
                                     int *sel_counts, int *sel_keys, int m, int ring, int max_sel_stride,
                                     bool commit_direct = false) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];

    int t = blockIdx.x;
    if (t >= m)
        return;
    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int qpos = base + t;
    int live_oldest = commit_direct ? (base + m - ring) : (qpos - ring + 1);
    int vis_start = (live_oldest > 0) ? live_oldest : 0;
    int first_blk = (vis_start + 3) >> 2;
    int end_blk = (qpos + 1) >> 2;
    int nv = end_blk - first_blk;
    int *keys_out = sel_keys + size_t(t) * max_sel_stride;

    if ((qpos - vis_start + 1) <= 2051 || nv <= 512) {
        int n = qpos - vis_start + 1;
        if (threadIdx.x == 0)
            sel_counts[t] = -n; // negative marks contiguous range [vis_start .. qpos]!
        return;
    }

    const int pool_cap = ring >> 2;
    const float *sc = scores_in + size_t(t) * pool_cap;
    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_rem = 512u; // find 512th largest
    }
    __syncthreads();

    // 4-pass 8-bit MSB-to-LSB radix selection for k-th largest
    for (int pass = 3; pass >= 0; --pass) {
        hist[threadIdx.x] = 0u;
        __syncthreads();
        const int shift = pass * 8;
        const uint32_t prefix_mask = (pass == 3) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            uint32_t ok = v2_float_order_key(sc[i]);
            if ((ok & prefix_mask) == s_prefix)
                atomicAdd(&hist[(ok >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t r = s_rem;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= r) {
                    s_prefix |= (uint32_t(b) << shift);
                    s_rem = r;
                    break;
                }
                r -= c;
            }
        }
        __syncthreads();
    }

    // 8-warp parallel deterministic ascending emission -> bit-identical to single-warp scan!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t pivot_key = s_prefix;
    const uint32_t prior_mask = (1u << lane) - 1u;
    const int total_words = (nv + 31) >> 5;
    const int words_per_warp = (total_words + 7) >> 3;
    const int w_beg = wid * words_per_warp;
    int w_end = (wid + 1) * words_per_warp;
    if (w_end > total_words)
        w_end = total_words;

    uint32_t my_gt = 0u, my_eq = 0u;
    for (int w = w_beg; w < w_end; ++w) {
        int i = (w << 5) + lane;
        bool in_range = (i < nv);
        uint32_t ok = in_range ? v2_float_order_key(sc[i]) : 0u;
        my_gt += __popc(v2_ballot(in_range && (ok > pivot_key)));
        my_eq += __popc(v2_ballot(in_range && (ok == pivot_key)));
    }
    if (lane == 0) {
        s_gt[wid] = my_gt;
        s_eq[wid] = my_eq;
    }
    __syncthreads();

    uint32_t gt_tot = 0u, gt_before = 0u, eq_before = 0u;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        gt_tot += s_gt[u];
        if (u < wid) {
            gt_before += s_gt[u];
            eq_before += s_eq[u];
        }
    }
    const uint32_t eq_need_tot = (gt_tot >= 512u) ? 0u : (512u - gt_tot);
    const uint32_t rem_eq_before = (eq_need_tot > eq_before) ? (eq_need_tot - eq_before) : 0u;
    const uint32_t my_eq_taken_max = (my_eq < rem_eq_before) ? my_eq : rem_eq_before;
    uint32_t eq_taken = 0u;
    uint32_t out_blks = gt_before + ((eq_before < eq_need_tot) ? eq_before : eq_need_tot);

    for (int w = w_beg; w < w_end; ++w) {
        int i = (w << 5) + lane;
        bool in_range = (i < nv);
        uint32_t ok = in_range ? v2_float_order_key(sc[i]) : 0u;
        bool is_gt = in_range && (ok > pivot_key);
        bool is_eq = in_range && (ok == pivot_key);

        uint32_t eq_mask = v2_ballot(is_eq);
        uint32_t eq_rank = __popc(eq_mask & prior_mask);
        bool take = is_gt || (is_eq && (eq_taken + eq_rank < my_eq_taken_max));

        uint32_t take_mask = v2_ballot(take);
        uint32_t slot = out_blks + __popc(take_mask & prior_mask);
        if (take && slot < 512u) {
            int b = first_blk + i;
            *reinterpret_cast<int4 *>(keys_out + slot * 4) = make_int4(4 * b + 0, 4 * b + 1, 4 * b + 2, 4 * b + 3);
        }
        uint32_t batch_eq = __popc(eq_mask);
        uint32_t add_eq = (my_eq_taken_max > eq_taken) ? ((batch_eq < (my_eq_taken_max - eq_taken)) ? batch_eq : (my_eq_taken_max - eq_taken)) : 0u;
        eq_taken += add_eq;
        out_blks += __popc(take_mask);
    }

    if (wid == 0 && lane == 0) {
        int out_n = 512 * 4;
        for (int kp = vis_start; kp < 4 * first_blk; ++kp)
            keys_out[out_n++] = kp;
        for (int kp = 4 * end_blk; kp <= qpos; ++kp)
            keys_out[out_n++] = kp;
        sel_counts[t] = out_n;
    }
}

// Fast vectorized Stage 2 Split-K sparse attention across FP16/Q8/Q4 KV rows (0 B LDS, coalesced vector loads).
template <int KV_BITS = 8>
__global__ void v2_qsa_attn_split_fast_k(const float *q_in, V2QsaLayerState qs, const int *sel_counts,
                                         const int *sel_keys, const pdx::Cursor *cur, int fixed_pos, int mtp_offset,
                                         float *part_m, float *part_l, float *part_o, int m, int tent_slot,
                                         int ring, int max_sel_stride, int n_splits, bool commit_direct = false) {
    int kvh = blockIdx.x;    // 0..1
    int t = blockIdx.y;
    int sp = blockIdx.z;
    if (t >= m)
        return;

    int wid = threadIdx.x >> 5; // 0..7 -> qh = kvh*8 + wid
    int lane = threadIdx.x & 31;
    int qh = kvh * 8 + wid;
    int d0 = lane * 8;
    int grp = lane >> 2;     // 0..7 (all 8 dims in lane share one fp16 scale)

    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int tent_base = commit_direct ? base : (base - tent_slot);
    int qpos = base + t;
    int live_oldest = commit_direct ? (base + m - ring) : (qpos - ring + 1);
    int vis_start = (live_oldest > 0) ? live_oldest : 0;
    int sc = sel_counts[t];
    int n_keys = (sc < 0) ? (-sc) : sc;
    int start = (n_keys * sp) / n_splits;
    int stop = (n_keys * (sp + 1)) / n_splits;

    size_t part_idx = (size_t(t) * 16 + qh) * n_splits + sp;
    if (start >= stop) {
        if (lane == 0) {
            part_m[part_idx] = -FLT_MAX;
            part_l[part_idx] = 0.0f;
        }
        *reinterpret_cast<float4 *>(part_o + part_idx * 256 + d0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4 *>(part_o + part_idx * 256 + d0 + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float4 qv0 = *reinterpret_cast<const float4 *>(q_in + (size_t(t) * 16 + qh) * 256 + d0);
    const float4 qv1 = *reinterpret_cast<const float4 *>(q_in + (size_t(t) * 16 + qh) * 256 + d0 + 4);
    const float qscale = rsqrtf(256.0f);
    const float q0 = qv0.x * qscale, q1 = qv0.y * qscale, q2 = qv0.z * qscale, q3 = qv0.w * qscale;
    const float q4 = qv1.x * qscale, q5 = qv1.y * qscale, q6 = qv1.z * qscale, q7 = qv1.w * qscale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    const int *tkeys = sel_keys + size_t(t) * max_sel_stride;
    constexpr size_t kRowBytes = pdx::qsa_kv_row_bytes(KV_BITS);

    for (int i = start; i < stop; ++i) {
        int kp = (sc < 0) ? (vis_start + i) : tkeys[i];
        if (commit_direct && kp > qpos)
            continue;
        const bool is_tent = (!commit_direct && kp >= tent_base);
        const size_t row_off = size_t(is_tent ? (kp - tent_base) : (kp % ring)) * kRowBytes;
        const uint8_t *kr_ptr = static_cast<const uint8_t *>(is_tent ? qs.kv_tent_k : qs.kv_ring_k) + row_off;
        const uint8_t *vr_ptr = static_cast<const uint8_t *>(is_tent ? qs.kv_tent_v : qs.kv_ring_v) + row_off;

        if constexpr (KV_BITS == 16) {
            const auto *kr_row = reinterpret_cast<const QsaKvRowFp16 *>(kr_ptr);
            const auto *vr_row = reinterpret_cast<const QsaKvRowFp16 *>(vr_ptr);
            uint4 ku = *reinterpret_cast<const uint4 *>(&kr_row->h[kvh][d0]);
            float dot = q0 * v2_fp16_to_f32(static_cast<U16>(ku.x & 0xFFFFu));
            dot = fmaf(q1, v2_fp16_to_f32(static_cast<U16>(ku.x >> 16)), dot);
            dot = fmaf(q2, v2_fp16_to_f32(static_cast<U16>(ku.y & 0xFFFFu)), dot);
            dot = fmaf(q3, v2_fp16_to_f32(static_cast<U16>(ku.y >> 16)), dot);
            dot = fmaf(q4, v2_fp16_to_f32(static_cast<U16>(ku.z & 0xFFFFu)), dot);
            dot = fmaf(q5, v2_fp16_to_f32(static_cast<U16>(ku.z >> 16)), dot);
            dot = fmaf(q6, v2_fp16_to_f32(static_cast<U16>(ku.w & 0xFFFFu)), dot);
            dot = fmaf(q7, v2_fp16_to_f32(static_cast<U16>(ku.w >> 16)), dot);
            float score = v2_warp_sum(dot);

            uint4 vu = *reinterpret_cast<const uint4 *>(&vr_row->h[kvh][d0]);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
            float w = expf(score - m_new);
            l_sum = l_sum * alpha + w;
            o0 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.x & 0xFFFFu)), o0 * alpha);
            o1 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.x >> 16)), o1 * alpha);
            o2 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.y & 0xFFFFu)), o2 * alpha);
            o3 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.y >> 16)), o3 * alpha);
            o4 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.z & 0xFFFFu)), o4 * alpha);
            o5 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.z >> 16)), o5 * alpha);
            o6 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.w & 0xFFFFu)), o6 * alpha);
            o7 = fmaf(w, v2_fp16_to_f32(static_cast<U16>(vu.w >> 16)), o7 * alpha);
            m_max = m_new;
        } else if constexpr (KV_BITS == 4) {
            const auto *kr_row = reinterpret_cast<const QsaKvRowQ4 *>(kr_ptr);
            const auto *vr_row = reinterpret_cast<const QsaKvRowQ4 *>(vr_ptr);
            uint32_t kpk = *reinterpret_cast<const uint32_t *>(&kr_row->q[kvh][lane * 4]);
            float sc_k = v2_fp16_to_f32(kr_row->s[kvh][grp]);
            float dot = q0 * (float(int((kpk >> 0) & 0xFu) - 8) * sc_k);
            dot = fmaf(q1, float(int((kpk >> 4) & 0xFu) - 8) * sc_k, dot);
            dot = fmaf(q2, float(int((kpk >> 8) & 0xFu) - 8) * sc_k, dot);
            dot = fmaf(q3, float(int((kpk >> 12) & 0xFu) - 8) * sc_k, dot);
            dot = fmaf(q4, float(int((kpk >> 16) & 0xFu) - 8) * sc_k, dot);
            dot = fmaf(q5, float(int((kpk >> 20) & 0xFu) - 8) * sc_k, dot);
            dot = fmaf(q6, float(int((kpk >> 24) & 0xFu) - 8) * sc_k, dot);
            dot = fmaf(q7, float(int((kpk >> 28) & 0xFu) - 8) * sc_k, dot);
            float score = v2_warp_sum(dot);

            uint32_t vpk = *reinterpret_cast<const uint32_t *>(&vr_row->q[kvh][lane * 4]);
            float sc_v = v2_fp16_to_f32(vr_row->s[kvh][grp]);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
            float w = expf(score - m_new);
            float wv = w * sc_v;
            l_sum = l_sum * alpha + w;
            o0 = fmaf(wv, float(int((vpk >> 0) & 0xFu) - 8), o0 * alpha);
            o1 = fmaf(wv, float(int((vpk >> 4) & 0xFu) - 8), o1 * alpha);
            o2 = fmaf(wv, float(int((vpk >> 8) & 0xFu) - 8), o2 * alpha);
            o3 = fmaf(wv, float(int((vpk >> 12) & 0xFu) - 8), o3 * alpha);
            o4 = fmaf(wv, float(int((vpk >> 16) & 0xFu) - 8), o4 * alpha);
            o5 = fmaf(wv, float(int((vpk >> 20) & 0xFu) - 8), o5 * alpha);
            o6 = fmaf(wv, float(int((vpk >> 24) & 0xFu) - 8), o6 * alpha);
            o7 = fmaf(wv, float(int((vpk >> 28) & 0xFu) - 8), o7 * alpha);
            m_max = m_new;
        } else {
            const auto *kr_row = reinterpret_cast<const QsaKvRow *>(kr_ptr);
            const auto *vr_row = reinterpret_cast<const QsaKvRow *>(vr_ptr);
            int2 kq = *reinterpret_cast<const int2 *>(&kr_row->q[kvh][d0]);
            float sc_k = v2_fp16_to_f32(kr_row->s[kvh][grp]);
            float dot = q0 * (float(v2_i8_from_word(kq.x, 0)) * sc_k);
            dot = fmaf(q1, float(v2_i8_from_word(kq.x, 1)) * sc_k, dot);
            dot = fmaf(q2, float(v2_i8_from_word(kq.x, 2)) * sc_k, dot);
            dot = fmaf(q3, float(v2_i8_from_word(kq.x, 3)) * sc_k, dot);
            dot = fmaf(q4, float(v2_i8_from_word(kq.y, 0)) * sc_k, dot);
            dot = fmaf(q5, float(v2_i8_from_word(kq.y, 1)) * sc_k, dot);
            dot = fmaf(q6, float(v2_i8_from_word(kq.y, 2)) * sc_k, dot);
            dot = fmaf(q7, float(v2_i8_from_word(kq.y, 3)) * sc_k, dot);
            float score = v2_warp_sum(dot);

            int2 vq = *reinterpret_cast<const int2 *>(&vr_row->q[kvh][d0]);
            float sc_v = v2_fp16_to_f32(vr_row->s[kvh][grp]);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
            float w = expf(score - m_new);
            float wv = w * sc_v;
            l_sum = l_sum * alpha + w;
            o0 = fmaf(wv, float(v2_i8_from_word(vq.x, 0)), o0 * alpha);
            o1 = fmaf(wv, float(v2_i8_from_word(vq.x, 1)), o1 * alpha);
            o2 = fmaf(wv, float(v2_i8_from_word(vq.x, 2)), o2 * alpha);
            o3 = fmaf(wv, float(v2_i8_from_word(vq.x, 3)), o3 * alpha);
            o4 = fmaf(wv, float(v2_i8_from_word(vq.y, 0)), o4 * alpha);
            o5 = fmaf(wv, float(v2_i8_from_word(vq.y, 1)), o5 * alpha);
            o6 = fmaf(wv, float(v2_i8_from_word(vq.y, 2)), o6 * alpha);
            o7 = fmaf(wv, float(v2_i8_from_word(vq.y, 3)), o7 * alpha);
            m_max = m_new;
        }
    }

    if (lane == 0) {
        part_m[part_idx] = m_max;
        part_l[part_idx] = l_sum;
    }
    *reinterpret_cast<float4 *>(part_o + part_idx * 256 + d0) = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4 *>(part_o + part_idx * 256 + d0 + 4) = make_float4(o4, o5, o6, o7);
}

// Stage 2 Split-K sparse attention over selected keys (GQA-8 grouped, coalesced strided, 0 __syncthreads()).
// Grid: dim3(2, m, n_splits), Block: 256 (8 warps = 8 Q heads per KV head; 32 lanes x 8 strided groups = 256 head_dim).
__global__ void v2_qsa_attn_split_k(const float *q_in, V2QsaLayerState qs, const int *sel_counts,
                                    const int *sel_keys, const pdx::Cursor *cur, int fixed_pos, int mtp_offset,
                                    float *part_m, float *part_l, float *part_o, int m, int tent_slot,
                                    bool commit_direct, int ring, int max_sel_stride, int n_splits) {
    int kvh = blockIdx.x;    // 0..1
    int t = blockIdx.y;
    int sp = blockIdx.z;
    if (t >= m)
        return;

    int wid = threadIdx.x >> 5; // 0..7 -> qh = kvh*8 + wid
    int lane = threadIdx.x & 31;
    int qh = kvh * 8 + wid;

    int base = (fixed_pos >= 0 ? fixed_pos : cur->pos) - mtp_offset;
    int tent_base = commit_direct ? base : (base - tent_slot);
    int qpos = base + t;
    int live_oldest = commit_direct ? (base + m - ring) : (qpos - ring + 1);
    int vis_start = (live_oldest > 0) ? live_oldest : 0;
    int sc = sel_counts[t];
    int n_keys = (sc < 0) ? (-sc) : sc;
    int start = (n_keys * sp) / n_splits;
    int stop = (n_keys * (sp + 1)) / n_splits;

    size_t part_idx = (size_t(t) * 16 + qh) * n_splits + sp;
    if (start >= stop) {
        if (lane == 0) {
            part_m[part_idx] = -FLT_MAX;
            part_l[part_idx] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
            part_o[part_idx * 256 + s * 32 + lane] = 0.0f;
        return;
    }

    const float qscale = rsqrtf(256.0f);
    const float *qp = q_in + (size_t(t) * 16 + qh) * 256;
    float q[8];
    float o[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        q[s] = qp[s * 32 + lane] * qscale;
        o[s] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    const int *tkeys = sel_keys + size_t(t) * max_sel_stride;

    for (int i = start; i < stop; ++i) {
        int kp = (sc < 0) ? (vis_start + i) : tkeys[i];
        const QsaKvRow *kr_row = (!commit_direct && kp >= tent_base)
                                     ? (static_cast<const QsaKvRow *>(qs.kv_tent_k) + (kp - tent_base))
                                     : (static_cast<const QsaKvRow *>(qs.kv_ring_k) + (kp % ring));
        const QsaKvRow *vr_row = (!commit_direct && kp >= tent_base)
                                     ? (static_cast<const QsaKvRow *>(qs.kv_tent_v) + (kp - tent_base))
                                     : (static_cast<const QsaKvRow *>(qs.kv_ring_v) + (kp % ring));

        float ws[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float kd = float(kr_row->q[kvh][s * 32 + lane]) * v2_fp16_to_f32(kr_row->s[kvh][s]);
            ws[s] = v2_warp_sum(q[s] * kd);
        }
        float a04 = ws[0] + ws[4];
        float a26 = ws[2] + ws[6];
        float a15 = ws[1] + ws[5];
        float a37 = ws[3] + ws[7];
        float score = (a04 + a26) + (a15 + a37);

        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = l_sum * alpha + w;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float vd = float(vr_row->q[kvh][s * 32 + lane]) * v2_fp16_to_f32(vr_row->s[kvh][s]);
            o[s] = fmaf(w, vd, o[s] * alpha);
        }
        m_max = m_new;
    }

    if (lane == 0) {
        part_m[part_idx] = m_max;
        part_l[part_idx] = l_sum;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s)
        part_o[part_idx * 256 + s * 32 + lane] = o[s];
}

// Reduce Stage 2 splits + apply sigmoid(gate) + BF16 round + fused vl.out FWHT-Q8 (1 warp = 128 dims).
// Grid: dim3(8, cur_m), Block: 128 (4 warps per CTA -> 32 chunks of 128 dims = 16 heads * 256 dims).
__global__ void v2_qsa_attn_reduce_fwht_k(const float *part_m, const float *part_l, const float *part_o,
                                          const float *raw, const float *out_diag, int *out_q8, float *out_dx,
                                          int m, int n_splits) {
    int t = blockIdx.y;
    if (t >= m)
        return;
    int blk128 = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int qh = blk128 >> 1;
    int d0 = (blk128 & 1) * 128 + lane * 4;

    size_t base_p = (size_t(t) * 16 + qh) * n_splits;
    float m_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp)
        m_max = fmaxf(m_max, part_m[base_p + sp]);

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (m_max > -FLT_MAX) {
        for (int sp = 0; sp < n_splits; ++sp) {
            float ls = part_l[base_p + sp];
            if (ls > 0.0f) {
                float w = expf(part_m[base_p + sp] - m_max);
                float4 po = *reinterpret_cast<const float4 *>(part_o + (base_p + sp) * 256 + d0);
                l_tot += ls * w;
                o0 += po.x * w;
                o1 += po.y * w;
                o2 += po.z * w;
                o3 += po.w * w;
            }
        }
    }
    float4 g = *reinterpret_cast<const float4 *>(raw + size_t(t) * 9216 + qh * 512 + 256 + d0);
    float4 d = *reinterpret_cast<const float4 *>(out_diag + qh * 256 + d0);
    float c0 = (l_tot > 0.0f) ? (o0 / l_tot) : 0.0f;
    float c1 = (l_tot > 0.0f) ? (o1 / l_tot) : 0.0f;
    float c2 = (l_tot > 0.0f) ? (o2 / l_tot) : 0.0f;
    float c3 = (l_tot > 0.0f) ? (o3 / l_tot) : 0.0f;
    float v[4];
    v[0] = v2_bf(c0 * v2_sigmoid(v2_bf(g.x))) * d.x;
    v[1] = v2_bf(c1 * v2_sigmoid(v2_bf(g.y))) * d.y;
    v[2] = v2_bf(c2 * v2_sigmoid(v2_bf(g.z))) * d.z;
    v[3] = v2_bf(c3 * v2_sigmoid(v2_bf(g.w))) * d.w;
    v2_emit_q8(v, out_q8, out_dx, t * 32 + blk128);
}

// Commit accepted tentative QSA KV rows + raw indexer keys + completed k_pool blocks across all QSA layers.
// Grid: dim3(n_qsa_layers, 1), Block: 256.
template <bool KPOOL_BF16 = true>
__global__ void v2_qsa_commit_kv_k(const V2QsaLayerState *layers, int n_layers, const pdx::Cursor *cur,
                                   int ring, int mtp_layer_idx) {
    __shared__ float s_blk[128];
    int l = blockIdx.x;
    if (l >= n_layers)
        return;
    int count = cur->count;
    int pos = cur->pos - (l == mtp_layer_idx ? 1 : 0);
    if (count <= 0 || pos < 0)
        return;
    const V2QsaLayerState &qs = layers[l];
    const int l_ring = (qs.ring_cap > 0) ? qs.ring_cap : ring;

    // Copy accepted KV rows (K & V, kv_row_bytes aligned to 16 B) & k_raw
    const int row_words = qs.kv_row_bytes >> 2;
    for (int t = 0; t < count; ++t) {
        int dst_slot = (pos + t) % l_ring;
        const int *sk = reinterpret_cast<const int *>(static_cast<const uint8_t *>(qs.kv_tent_k) + size_t(t) * qs.kv_row_bytes);
        int *dk = reinterpret_cast<int *>(static_cast<uint8_t *>(qs.kv_ring_k) + size_t(dst_slot) * qs.kv_row_bytes);
        const int *sv = reinterpret_cast<const int *>(static_cast<const uint8_t *>(qs.kv_tent_v) + size_t(t) * qs.kv_row_bytes);
        int *dv = reinterpret_cast<int *>(static_cast<uint8_t *>(qs.kv_ring_v) + size_t(dst_slot) * qs.kv_row_bytes);
        for (int i = threadIdx.x; i < row_words; i += blockDim.x) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        if (threadIdx.x < 128)
            qs.k_raw_ring[size_t((pos + t) & 15) * 128 + threadIdx.x] = qs.k_raw_tent[size_t(t) * 128 + threadIdx.x];
    }
    __syncthreads();

    int end_p = pos + count - 1;
    if (end_p < 3)
        return;
    int b_min = pos >> 2;
    int b_max = (end_p - 3) >> 2;
    int pool_cap = l_ring >> 2;
    for (int b = b_min; b <= b_max; ++b) {
        if (threadIdx.x < 128) {
            int d = threadIdx.x;
            float sum = 0.0f;
#pragma unroll
            for (int off = 0; off < 4; ++off)
                sum += qs.k_raw_ring[size_t((4 * b + off) & 15) * 128 + d];
            s_blk[d] = sum * 0.25f;
        }
        __syncthreads();
        float sq = (threadIdx.x < 128) ? (s_blk[threadIdx.x] * s_blk[threadIdx.x]) : 0.0f;
        float inv = rsqrtf(v2_block_sum<256>(sq) / 128.0f + 1e-6f);
        if (threadIdx.x < 128) {
            int d = threadIdx.x;
            float kn = v2_bf(s_blk[d] * inv * (1.0f + v2_from_bf(qs.idx_norm_k[d])));
            s_blk[d] = kn;
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            int d = threadIdx.x;
            float out_v = s_blk[d];
            if (d < 64) {
                int pair = d & 31;
                float x0 = s_blk[pair], x1 = s_blk[pair + 32];
                float freq = v2_qsa_inv_freq(pair);
                float ang = float(4 * b) * freq;
                float c = 0.0f, s = 0.0f;
        v2_sincos(ang, s, c);
                out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            if constexpr (KPOOL_BF16)
                static_cast<U16 *>(qs.k_pool)[size_t(b % pool_cap) * 128 + d] = v2_bits_bf(out_v);
            else
                static_cast<float *>(qs.k_pool)[size_t(b % pool_cap) * 128 + d] = out_v;
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// MOE_256_8_1 (Router, Active-Expert Decode, Bucketed Grouped-GEMM, Combine)
// -----------------------------------------------------------------------------

// Compute router_logits[m, 256] + shared_expert_gate[m] + FWHT-Q8(mixed_in).
// Grid: dim3(32 + 1 + n_fwht, m), Block: 256 (32 router CTAs x 8 warps + 1 sh_gate + 2 FWHT).
__global__ void v2_moe_router_logits_k(const float *x, const U16 *gate_w, const U16 *sh_gate_w,
                                       float *logits_out, float *sh_gate_out,
                                       const float *diag, int *x_q8, float *x_dx, int hidden, int m) {
    int t = blockIdx.y;
    if (t >= m)
        return;

    if (blockIdx.x >= 33) {
        const int quad_in_tok = (blockIdx.x - 33) * 256 + threadIdx.x;
        const int qpt = hidden >> 2;
        if (quad_in_tok >= qpt)
            return;
        const int j = quad_in_tok * 4;
        float4 xv = *reinterpret_cast<const float4 *>(x + size_t(t) * hidden + j);
        float4 dv = *reinterpret_cast<const float4 *>(diag + j);
        float v[4] = {xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w};
        int glob_quad = t * qpt + quad_in_tok;
        v2_emit_q8(v, x_q8, x_dx, glob_quad >> 5);
        return;
    }

    const float *xr = x + size_t(t) * hidden;
    if (blockIdx.x == 32) {
        float a0 = 0.0f;
        if (m <= 9) {
            for (int d = threadIdx.x * 8; d < hidden; d += 256 * 8) {
                uint4 wu = *reinterpret_cast<const uint4 *>(sh_gate_w + d);
                float4 x0 = *reinterpret_cast<const float4 *>(xr + d);
                float4 x1 = *reinterpret_cast<const float4 *>(xr + d + 4);
                float w[8];
                v2_unpack_bf16x8(wu, w);
                float xv[8] = {v2_bf(x0.x), v2_bf(x0.y), v2_bf(x0.z), v2_bf(x0.w),
                               v2_bf(x1.x), v2_bf(x1.y), v2_bf(x1.z), v2_bf(x1.w)};
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    a0 = fmaf(xv[i], w[i], a0);
            }
        } else {
            for (int d = threadIdx.x; d < hidden; d += 256)
                a0 = fmaf(v2_bf(xr[d]), v2_from_bf(sh_gate_w[d]), a0);
        }
        a0 = v2_block_sum<256>(a0);
        if (threadIdx.x == 0)
            sh_gate_out[t] = v2_sigmoid(a0);
        return;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 8 + wid;
    const U16 *wr = gate_w + size_t(e) * hidden;
    float a0 = 0.0f;
    if (m <= 9) {
        for (int d = lane * 8; d < hidden; d += 256) {
            uint4 wu = *reinterpret_cast<const uint4 *>(wr + d);
            float4 x0 = *reinterpret_cast<const float4 *>(xr + d);
            float4 x1 = *reinterpret_cast<const float4 *>(xr + d + 4);
            float w[8];
            v2_unpack_bf16x8(wu, w);
            float xv[8] = {v2_bf(x0.x), v2_bf(x0.y), v2_bf(x0.z), v2_bf(x0.w),
                           v2_bf(x1.x), v2_bf(x1.y), v2_bf(x1.z), v2_bf(x1.w)};
#pragma unroll
            for (int i = 0; i < 8; ++i)
                a0 = fmaf(xv[i], w[i], a0);
        }
    } else {
        for (int d = lane; d < hidden; d += 32)
            a0 = fmaf(v2_bf(xr[d]), v2_from_bf(wr[d]), a0);
    }
    a0 = v2_warp_sum(a0);
    if (lane == 0)
        logits_out[size_t(t) * 256 + e] = a0;
}

// Parallel 8-round softmax + exact top-8 selection + normalized weights (lowest expert ID wins ties).
// Grid: m, Block: 256 (1 thread per expert).
__global__ void v2_moe_topk_k(const float *logits_in, int *topk_ids, float *topk_w) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    __shared__ int s_win[8];
    int t = blockIdx.x;
    int e = threadIdx.x;
    int lane = e & 31;
    int wid = e >> 5;

    float val = logits_in[size_t(t) * 256 + e];
    float mx = v2_block_max<256>(val);
    float ex = expf(val - mx);
    float sum = v2_block_sum<256>(ex);
    float my_p = ex / sum;

    int chosen[8];
    float w[8];
    float wsum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float p = my_p;
        int id = e;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float op = v2_shfl_xor(p, d);
            int oid = static_cast<int>(v2_shfl_xor_u(static_cast<unsigned>(id), d));
            if (op > p || (op == p && oid < id)) {
                p = op;
                id = oid;
            }
        }
        if (lane == 0) {
            s_val[wid] = p;
            s_idx[wid] = id;
        }
        __syncthreads();
        if (wid == 0) {
            float wp = (lane < 8) ? s_val[lane] : -2.0f;
            int wi = (lane < 8) ? s_idx[lane] : 256;
#pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                float op = v2_shfl_xor(wp, d);
                int oid = static_cast<int>(v2_shfl_xor_u(static_cast<unsigned>(wi), d));
                if (op > wp || (op == wp && oid < wi)) {
                    wp = op;
                    wi = oid;
                }
            }
            if (lane == 0) {
                chosen[k] = wi;
                w[k] = wp;
                wsum += wp;
                s_win[k] = wi;
            }
        }
        __syncthreads();
        if (e == s_win[k])
            my_p = -2.0f;
    }

    if (e == 0) {
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_ids[t * 8 + k] = chosen[k];
            topk_w[t * 8 + k] = w[k] * inv_w;
        }
    }
}

template <int B_QUADS, int P_BITS>
PDX_DEVICE uint32_t v2_extract_state16_ptr(const uint32_t *tw) {
    constexpr int kWordIdx = P_BITS >> 5;
    constexpr int kRem = P_BITS & 31;
    if constexpr (kRem == 0) {
#if defined(__CUDACC__)
        return __ldg(tw + (kWordIdx - 1) * 32) & 0xFFFFu;
#else
        return tw[(kWordIdx - 1) * 32] & 0xFFFFu;
#endif
    } else {
        constexpr int kPrevIdx = (kWordIdx == 0) ? (B_QUADS - 1) : (kWordIdx - 1);
#if defined(__CUDACC__)
        const uint32_t prev_w = __ldg(tw + kPrevIdx * 32);
        const uint32_t curr_w = __ldg(tw + kWordIdx * 32);
        return __funnelshift_l(curr_w, prev_w, kRem) & 0xFFFFu;
#elif defined(__HIP_DEVICE_COMPILE__)
        const uint32_t prev_w = tw[kPrevIdx * 32];
        const uint32_t curr_w = tw[kWordIdx * 32];
        return __builtin_amdgcn_alignbit(prev_w, curr_w, 32u - kRem) & 0xFFFFu;
#else
        const uint32_t prev_w = tw[kPrevIdx * 32];
        const uint32_t curr_w = tw[kWordIdx * 32];
        return ((prev_w << kRem) | (curr_w >> (32 - kRem))) & 0xFFFFu;
#endif
    }
}

template <int RATE, int Q_IDX>
PDX_DEVICE int32_t v2_decode_quad_ptr(const uint32_t *tw) {
    using Sched = pdx::QuadSchedule<RATE>;
    constexpr int kBase = Q_IDX * RATE;
    const uint32_t s0 = v2_extract_state16_ptr<RATE, kBase + Sched::b0>(tw);
    const uint32_t s1 = v2_extract_state16_ptr<RATE, kBase + Sched::b0 + Sched::b1>(tw);
    const uint32_t s2 = v2_extract_state16_ptr<RATE, kBase + Sched::b0 + Sched::b1 + Sched::b2>(tw);
    const uint32_t s3 = v2_extract_state16_ptr<RATE, kBase + RATE>(tw);
    return pdx::pack_i8x4(pdx::decode_1mad_i8(s0), pdx::decode_1mad_i8(s1),
                          pdx::decode_1mad_i8(s2), pdx::decode_1mad_i8(s3));
}

template <int RATE, int Q_IDX>
PDX_DEVICE void v2_dot_quad_ptr_step(const uint32_t *tw, const int *x_k, int32_t &acc) {
    int32_t p = v2_decode_quad_ptr<RATE, Q_IDX>(tw);
    acc = pdx::dp4a_s8(p, x_k[Q_IDX], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr ((Q_IDX & 3) == 3)
        __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int RATE, int... QS>
PDX_DEVICE void v2_dot_32_quads_ptr(const uint32_t *tw, const int *x_k, int32_t &acc,
                                    std::integer_sequence<int, QS...>) {
    (v2_dot_quad_ptr_step<RATE, QS>(tw, x_k, acc), ...);
}

template <int RATE, int Q_IDX>
PDX_DEVICE void v2_dot_quad_grp_step(const uint32_t *tw, const int (*s_x)[32], int n_len,
                                     int32_t &ai0, int32_t &ai1, int32_t &ai2, int32_t &ai3) {
    int32_t p = v2_decode_quad_ptr<RATE, Q_IDX>(tw);
    ai0 = pdx::dp4a_s8(p, s_x[0][Q_IDX], ai0);
    if (n_len > 1)
        ai1 = pdx::dp4a_s8(p, s_x[1][Q_IDX], ai1);
    if (n_len > 2)
        ai2 = pdx::dp4a_s8(p, s_x[2][Q_IDX], ai2);
    if (n_len > 3)
        ai3 = pdx::dp4a_s8(p, s_x[3][Q_IDX], ai3);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr ((Q_IDX & 3) == 3)
        __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int RATE, int... QS>
PDX_DEVICE void v2_dot_32_quads_grp(const uint32_t *tw, const int (*s_x)[32], int n_len,
                                    int32_t &ai0, int32_t &ai1, int32_t &ai2, int32_t &ai3,
                                    std::integer_sequence<int, QS...>) {
    (v2_dot_quad_grp_step<RATE, QS>(tw, s_x, n_len, ai0, ai1, ai2, ai3), ...);
}

#if defined(__HIP_DEVICE_COMPILE__)
#define PDX_MOE_WAVES __attribute__((amdgpu_waves_per_eu(6, 16)))
#else
#define PDX_MOE_WAVES
#endif

template <int POLICY>
struct V2MoeWeightStream {
#if defined(__HIP_DEVICE_COMPILE__)
    pdx::WeightStream<POLICY> ws;
    PDX_DEVICE V2MoeWeightStream(const uint32_t *tile_base, int lane) : ws(tile_base, lane) {}
    PDX_DEVICE uint32_t load(int wi) const { return ws.load(wi); }
#else
    const uint32_t *words;
    PDX_DEVICE V2MoeWeightStream(const uint32_t *tile_base, int lane) : words(tile_base + lane) {}
    PDX_DEVICE uint32_t load(int wi) const {
#if defined(__CUDACC__)
        return __ldg(words + wi * 32);
#else
        return words[wi * 32];
#endif
    }
#endif
};

template <int B_QUADS, int P_BITS, int POLICY>
PDX_DEVICE uint32_t v2_extract_state16_policy(V2MoeWeightStream<POLICY> ws) {
    constexpr int kWordIdx = P_BITS >> 5;
    constexpr int kRem = P_BITS & 31;
    if constexpr (kRem == 0) {
        return ws.load(kWordIdx - 1) & 0xFFFFu;
    } else {
        constexpr int kPrevIdx = (kWordIdx == 0) ? (B_QUADS - 1) : (kWordIdx - 1);
        const uint32_t prev_w = ws.load(kPrevIdx);
        const uint32_t curr_w = ws.load(kWordIdx);
#if defined(__CUDACC__)
        return __funnelshift_l(curr_w, prev_w, kRem) & 0xFFFFu;
#elif defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_alignbit(prev_w, curr_w, 32u - kRem) & 0xFFFFu;
#else
        return ((prev_w << kRem) | (curr_w >> (32 - kRem))) & 0xFFFFu;
#endif
    }
}

template <int RATE, int Q_IDX, int POLICY>
PDX_DEVICE int32_t v2_decode_quad_policy(V2MoeWeightStream<POLICY> ws) {
    using Sched = pdx::QuadSchedule<RATE>;
    constexpr int kBase = Q_IDX * RATE;
    const uint32_t s0 = v2_extract_state16_policy<RATE, kBase + Sched::b0, POLICY>(ws);
    const uint32_t s1 = v2_extract_state16_policy<RATE, kBase + Sched::b0 + Sched::b1, POLICY>(ws);
    const uint32_t s2 = v2_extract_state16_policy<RATE, kBase + Sched::b0 + Sched::b1 + Sched::b2, POLICY>(ws);
    const uint32_t s3 = v2_extract_state16_policy<RATE, kBase + RATE, POLICY>(ws);
    return pdx::pack_i8x4(pdx::decode_1mad_i8(s0), pdx::decode_1mad_i8(s1),
                          pdx::decode_1mad_i8(s2), pdx::decode_1mad_i8(s3));
}

template <int RATE, int Q_IDX, int POLICY>
PDX_DEVICE void v2_dot_quad_policy_step(V2MoeWeightStream<POLICY> ws, const int *x_k, int32_t &acc) {
    int32_t p = v2_decode_quad_policy<RATE, Q_IDX, POLICY>(ws);
    acc = pdx::dp4a_s8(p, x_k[Q_IDX], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr ((Q_IDX & 3) == 3)
        __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int RATE, int POLICY, int... QS>
PDX_DEVICE void v2_dot_32_quads_policy(const uint32_t *tile_base, int lane, const int *x_k, int32_t &acc,
                                       std::integer_sequence<int, QS...>) {
    V2MoeWeightStream<POLICY> ws(tile_base, lane);
    (v2_dot_quad_policy_step<RATE, QS, POLICY>(ws, x_k, acc), ...);
}

// Active-expert decode GEMM (m == 1): touches ONLY active experts (pair in 0 .. 7).
// Grid: dim3(N / 32, m * 8), Block: NW * 32 (NW warps split K_blocks; 32 lanes per warp = 32 output rows).
template <int RATE, int NW, int POLICY = 0>
__global__ __launch_bounds__(NW * 32) PDX_MOE_WAVES
void v2_moe_active_gemm_k(const uint8_t *bank_base, size_t expert_stride_bytes, size_t scale_offset,
                          const int *topk_ids, const int *x_q8, const float *dx, float *out,
                          int N, int K_blocks, bool pair_indexed_x) {
    __shared__ float s_red[NW][32];
    __shared__ int s_x[NW][32];
    int nt = blockIdx.x;
    int pair = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = nt * 32 + lane;
    int eid = topk_ids[pair];
    int tok_x = pair_indexed_x ? pair : (pair >> 3);

    const uint8_t *ebase = bank_base + size_t(eid) * expert_stride_bytes;
    const uint32_t *ewords = reinterpret_cast<const uint32_t *>(ebase);
    const U16 *escales = reinterpret_cast<const U16 *>(ebase + scale_offset);
    int n_tiles = N >> 5;

    float acc_f = 0.0f;
    for (int kb = wid; kb < K_blocks; kb += NW) {
        int tile = kb * n_tiles + nt;
        const uint32_t *tile_base = ewords + size_t(tile) * RATE * 32;
        U16 sc16 = escales[tile * 32 + lane];
        float dx_val = dx[tok_x * K_blocks + kb];

        const int *x_row = x_q8 + (tok_x * K_blocks + kb) * 32;
        s_x[wid][lane] = x_row[lane];
#if defined(__CUDACC__)
        __syncwarp(0xFFFFFFFFu);
#endif
        int32_t acc_i = 0;
        v2_dot_32_quads_policy<RATE, POLICY>(tile_base, lane, s_x[wid], acc_i, std::make_integer_sequence<int, 32>{});
#if defined(__CUDACC__)
        __syncwarp(0xFFFFFFFFu);
#endif
        acc_f = pdx::accumulate_block_epilogue(acc_i, sc16, dx_val, acc_f);
    }
    s_red[wid][lane] = acc_f;
    __syncthreads();
    if (wid == 0) {
        float tot = s_red[0][lane];
#pragma unroll
        for (int w = 1; w < NW; ++w)
            tot += s_red[w][lane];
        out[size_t(pair) * N + row] = tot;
    }
}

// Build expert work tiles (eid, start, len) with configurable tile_cap (4 for decode/verify, 16 for prefill).
struct MoeWorkTile {
    int eid;
    int start;
    int len;
};

__global__ void v2_moe_build_tiles_k(const int *topk_ids, int total_pairs, int *bucket_counts,
                                     int *bucket_offs, int *sorted_pairs, MoeWorkTile *tiles,
                                     int *num_tiles, int tile_cap) {
    __shared__ int s_counts[256];
    __shared__ int s_offs[256];
    int tid = threadIdx.x;
    s_counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += blockDim.x)
        atomicAdd(&s_counts[topk_ids[i]], 1);
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int t_cnt = 0;
        for (int e = 0; e < 256; ++e) {
            int c = s_counts[e];
            s_offs[e] = acc;
            bucket_counts[e] = c;
            bucket_offs[e] = acc;
            for (int off = 0; off < c; off += tile_cap) {
                int len = (c - off < tile_cap) ? (c - off) : tile_cap;
                tiles[t_cnt++] = {e, acc + off, len};
            }
            acc += c;
        }
        bucket_offs[256] = acc;
        *num_tiles = t_cnt;
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += blockDim.x) {
        int e = topk_ids[i];
        int slot = atomicAdd(&s_offs[e], 1);
        sorted_pairs[slot] = i;
    }
}

// Active-expert grouped decode/verify GEMM (2 <= m <= 9, tile_cap = 4):
// Decodes weight trellis ONCE per (kb, quad) across 1..4 pairs hitting the same expert,
// reducing NW warps in exact 0..NW-1 order -> 100% bit-exact with m=1 v2_moe_active_gemm_k!
template <int RATE, int NW>
__global__ __launch_bounds__(NW * 32) PDX_MOE_WAVES
void v2_moe_active_grouped_k(const uint8_t *bank_base, size_t expert_stride_bytes, size_t scale_offset,
                             const MoeWorkTile *tiles, const int *num_tiles, const int *sorted_pairs,
                             const int *x_q8, const float *dx, float *out,
                             int N, int K_blocks, bool pair_indexed_x) {
    int tidx = blockIdx.y;
    if (tidx >= *num_tiles)
        return;

    __shared__ int s_x[NW][4][32];
    __shared__ float s_red[4][NW][32];
    __shared__ int s_pair[4];

    MoeWorkTile wt = tiles[tidx];
    if (threadIdx.x < wt.len)
        s_pair[threadIdx.x] = sorted_pairs[wt.start + threadIdx.x];
    __syncthreads();

    int n_len = wt.len;
    int p0 = s_pair[0];
    int p1 = (n_len > 1) ? s_pair[1] : p0;
    int p2 = (n_len > 2) ? s_pair[2] : p0;
    int p3 = (n_len > 3) ? s_pair[3] : p0;
    int tx0 = pair_indexed_x ? p0 : (p0 >> 3);
    int tx1 = pair_indexed_x ? p1 : (p1 >> 3);
    int tx2 = pair_indexed_x ? p2 : (p2 >> 3);
    int tx3 = pair_indexed_x ? p3 : (p3 >> 3);

    int nt = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = nt * 32 + lane;
    int n_tiles = N >> 5;

    const uint8_t *ebase = bank_base + size_t(wt.eid) * expert_stride_bytes;
    const uint32_t *ewords = reinterpret_cast<const uint32_t *>(ebase);
    const U16 *escales = reinterpret_cast<const U16 *>(ebase + scale_offset);

    float af0 = 0.0f, af1 = 0.0f, af2 = 0.0f, af3 = 0.0f;
    for (int kb = wid; kb < K_blocks; kb += NW) {
        int tile = kb * n_tiles + nt;
        const uint32_t *tw = ewords + size_t(tile) * RATE * 32 + lane;
        U16 sc16 = escales[tile * 32 + lane];

        s_x[wid][0][lane] = x_q8[(tx0 * K_blocks + kb) * 32 + lane];
        if (n_len > 1) s_x[wid][1][lane] = x_q8[(tx1 * K_blocks + kb) * 32 + lane];
        if (n_len > 2) s_x[wid][2][lane] = x_q8[(tx2 * K_blocks + kb) * 32 + lane];
        if (n_len > 3) s_x[wid][3][lane] = x_q8[(tx3 * K_blocks + kb) * 32 + lane];
#if defined(__CUDACC__)
        __syncwarp(0xFFFFFFFFu);
#endif
        int32_t ai0 = 0, ai1 = 0, ai2 = 0, ai3 = 0;
        v2_dot_32_quads_grp<RATE>(tw, s_x[wid], n_len, ai0, ai1, ai2, ai3, std::make_integer_sequence<int, 32>{});
#if defined(__CUDACC__)
        __syncwarp(0xFFFFFFFFu);
#endif
        af0 = pdx::accumulate_block_epilogue(ai0, sc16, dx[tx0 * K_blocks + kb], af0);
        if (n_len > 1) af1 = pdx::accumulate_block_epilogue(ai1, sc16, dx[tx1 * K_blocks + kb], af1);
        if (n_len > 2) af2 = pdx::accumulate_block_epilogue(ai2, sc16, dx[tx2 * K_blocks + kb], af2);
        if (n_len > 3) af3 = pdx::accumulate_block_epilogue(ai3, sc16, dx[tx3 * K_blocks + kb], af3);
    }

    s_red[0][wid][lane] = af0;
    if (n_len > 1) s_red[1][wid][lane] = af1;
    if (n_len > 2) s_red[2][wid][lane] = af2;
    if (n_len > 3) s_red[3][wid][lane] = af3;
    __syncthreads();

    if (wid == 0) {
        float t0 = s_red[0][0][lane];
#pragma unroll
        for (int w = 1; w < NW; ++w)
            t0 += s_red[0][w][lane];
        out[size_t(p0) * N + row] = t0;
        if (n_len > 1) {
            float t1 = s_red[1][0][lane];
#pragma unroll
            for (int w = 1; w < NW; ++w)
                t1 += s_red[1][w][lane];
            out[size_t(p1) * N + row] = t1;
        }
        if (n_len > 2) {
            float t2 = s_red[2][0][lane];
#pragma unroll
            for (int w = 1; w < NW; ++w)
                t2 += s_red[2][w][lane];
            out[size_t(p2) * N + row] = t2;
        }
        if (n_len > 3) {
            float t3 = s_red[3][0][lane];
#pragma unroll
            for (int w = 1; w < NW; ++w)
                t3 += s_red[3][w][lane];
            out[size_t(p3) * N + row] = t3;
        }
    }
}

// Prefill Grouped-GEMM: unpacks expert tile into 4 KiB smem ONCE across up to 16 tokens in tile!
// Grid: dim3(N / 32, max_work_tiles), Block: 128 (4 warps; 32 threads unpack row-by-row, dot pairs in parallel).
template <int RATE>
__global__ void v2_moe_grouped_gemm_k(const uint8_t *bank_base, size_t expert_stride_bytes, size_t scale_offset,
                                      const MoeWorkTile *tiles, const int *num_tiles, const int *sorted_pairs,
                                      const int *x_q8, const float *dx, float *out, int N, int K_blocks,
                                      bool pair_indexed_x) {
    __shared__ int32_t s_q[32][32]; // 4 KiB decoded int8x4 for 32 rows x 32 quads
    __shared__ U16 s_sc[32];
    __shared__ int s_pair[16];
    __shared__ float s_acc[16][32]; // 2 KiB accumulators for up to 16 tokens x 32 rows

    int nt = blockIdx.x;
    int tidx = blockIdx.y;
    if (tidx >= *num_tiles)
        return;

    MoeWorkTile wt = tiles[tidx];
    if (threadIdx.x < wt.len)
        s_pair[threadIdx.x] = sorted_pairs[wt.start + threadIdx.x];
    for (int i = threadIdx.x; i < wt.len * 32; i += blockDim.x)
        s_acc[i >> 5][i & 31] = 0.0f;
    __syncthreads();

    const uint8_t *ebase = bank_base + size_t(wt.eid) * expert_stride_bytes;
    const uint32_t *ewords = reinterpret_cast<const uint32_t *>(ebase);
    const U16 *escales = reinterpret_cast<const U16 *>(ebase + scale_offset);
    int n_tiles = N >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int kb = 0; kb < K_blocks; ++kb) {
        if (wid == 0) {
            int tile = kb * n_tiles + nt;
            const uint32_t *tw = ewords + size_t(tile) * RATE * 32 + lane;
            s_sc[lane] = escales[tile * 32 + lane];
            auto store_quad = [&](auto q_ic) {
                constexpr int Q = decltype(q_ic)::value;
                s_q[lane][Q] = v2_decode_quad_ptr<RATE, Q>(tw);
            };
            [&]<int... QS>(std::integer_sequence<int, QS...>) {
                (store_quad(std::integral_constant<int, QS>{}), ...);
            }(std::make_integer_sequence<int, 32>{});
        }
        __syncthreads();

        // All 4 warps compute tokens ti = wid, wid+4, wid+8, wid+12
        for (int ti = wid; ti < wt.len; ti += 4) {
            int pair = s_pair[ti];
            int tok_x = pair_indexed_x ? pair : (pair >> 3);
            const int *x_row = x_q8 + (tok_x * K_blocks + kb) * 32;
            int32_t acc_i = 0;
#pragma unroll 8
            for (int q = 0; q < 32; ++q)
                acc_i = pdx::dp4a_s8(s_q[lane][q], x_row[q], acc_i);
            float dx_val = dx[tok_x * K_blocks + kb];
            s_acc[ti][lane] = pdx::accumulate_block_epilogue(acc_i, s_sc[lane], dx_val, s_acc[ti][lane]);
        }
        __syncthreads();
    }

    int row = nt * 32 + lane;
    for (int ti = wid; ti < wt.len; ti += 4)
        out[size_t(s_pair[ti]) * N + row] = s_acc[ti][lane];
}

// Fused SwiGLU + BF16 round + diag * FWHT-128 Q8 prologue for BOTH shared & routed experts.
// Grid: sh_blks + exp_blks, Block: 128.
__global__ void v2_moe_both_swiglu_q8_k(const float *sh_gu, const float *sh_diag, int *sh_q8, float *sh_dx,
                                        int m, int sh_inter, int sh_blks,
                                        const float *exp_gu, const float *exp_diag, int *exp_q8, float *exp_dx,
                                        int pairs, int exp_inter) {
    if (blockIdx.x < sh_blks) {
        int quad = blockIdx.x * blockDim.x + threadIdx.x;
        int qpt = sh_inter >> 2;
        if (quad >= m * qpt)
            return;
        int t = quad / qpt;
        int j = (quad % qpt) * 4;
        float4 g = *reinterpret_cast<const float4 *>(sh_gu + size_t(t) * (2 * sh_inter) + j);
        float4 u = *reinterpret_cast<const float4 *>(sh_gu + size_t(t) * (2 * sh_inter) + sh_inter + j);
        float4 d = *reinterpret_cast<const float4 *>(sh_diag + j);
        float v[4] = {
            v2_bf(v2_silu(v2_bf(g.x)) * v2_bf(u.x)) * d.x,
            v2_bf(v2_silu(v2_bf(g.y)) * v2_bf(u.y)) * d.y,
            v2_bf(v2_silu(v2_bf(g.z)) * v2_bf(u.z)) * d.z,
            v2_bf(v2_silu(v2_bf(g.w)) * v2_bf(u.w)) * d.w,
        };
        v2_emit_q8(v, sh_q8, sh_dx, quad >> 5);
        return;
    }
    int quad = (blockIdx.x - sh_blks) * blockDim.x + threadIdx.x;
    int qpt = exp_inter >> 2;
    if (quad >= pairs * qpt)
        return;
    int p = quad / qpt;
    int j = (quad % qpt) * 4;
    float4 g = *reinterpret_cast<const float4 *>(exp_gu + size_t(p) * (2 * exp_inter) + j);
    float4 u = *reinterpret_cast<const float4 *>(exp_gu + size_t(p) * (2 * exp_inter) + exp_inter + j);
    float4 d = *reinterpret_cast<const float4 *>(exp_diag + j);
    float v[4] = {
        v2_bf(v2_silu(v2_bf(g.x)) * v2_bf(u.x)) * d.x,
        v2_bf(v2_silu(v2_bf(g.y)) * v2_bf(u.y)) * d.y,
        v2_bf(v2_silu(v2_bf(g.z)) * v2_bf(u.z)) * d.z,
        v2_bf(v2_silu(v2_bf(g.w)) * v2_bf(u.w)) * d.w,
    };
    v2_emit_q8(v, exp_q8, exp_dx, quad >> 5);
}

// Deterministic 8-way MoE sum + shared_expert * sh_gate -> BF16 block_out[m, 2048].
__global__ void v2_moe_reduce_combine_k(const float *expert_dn, const float *topk_w, const float *sh_out,
                                        const float *sh_gate, float *out, int m, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * hidden)
        return;
    int t = idx / hidden;
    int d = idx % hidden;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float ev = v2_bf(expert_dn[size_t(t * 8 + k) * hidden + d]);
        acc = fmaf(ev, topk_w[t * 8 + k], acc);
    }
    float sh = v2_bf(sh_out[size_t(t) * hidden + d]) * sh_gate[t];
    out[idx] = v2_bf(acc + sh);
}

// -----------------------------------------------------------------------------
// MTP Graft (MTP_GRAFT_1L) & Helpers
// -----------------------------------------------------------------------------

// Normalize next_tok_emb[m, 2048] and prev_hc[m, 4, 2048] (BF16) -> BF16-rounded FP32 norm_emb & norm_hid.
// Grid: dim3(5, m), Block: 256 (0..3 = prev_hc streams, 4 = next_tok_emb)
__global__ void v2_mtp_prenorm_k(const float *emb_f32, const U16 *prev_hc, const U16 *emb_norm_w,
                                 const U16 *hid_norm_w, float *norm_emb_out, float *norm_hid_out, int hidden) {
    __shared__ float row[2048];
    int slot = blockIdx.x; // 0..4
    int t = blockIdx.y;
    float sq = 0.0f;
    if (slot < 4) {
        const U16 *src = prev_hc + size_t(t * 4 + slot) * hidden;
        const U16 *wn = hid_norm_w + size_t(slot) * hidden;
        float *dst = norm_hid_out + size_t(t * 4 + slot) * hidden;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = v2_from_bf(src[d]);
            row[d] = v;
            sq = fmaf(v, v, sq);
        }
        float inv = rsqrtf(v2_block_sum<256>(sq) / float(hidden) + 1e-6f);
        for (int d = threadIdx.x; d < hidden; d += blockDim.x)
            dst[d] = v2_bf(row[d] * inv * (1.0f + v2_from_bf(wn[d])));
    } else {
        const float *src = emb_f32 + size_t(t) * hidden;
        float *dst = norm_emb_out + size_t(t) * hidden;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = v2_bf(src[d]);
            row[d] = v;
            sq = fmaf(v, v, sq);
        }
        float inv = rsqrtf(v2_block_sum<256>(sq) / float(hidden) + 1e-6f);
        for (int d = threadIdx.x; d < hidden; d += blockDim.x)
            dst[d] = v2_bf(row[d] * inv * (1.0f + v2_from_bf(emb_norm_w[d])));
    }
}

__global__ void v2_mtp_sum_hc_k(const float *fc_emb, const float *fc_hid, U16 *mtp_res_hc, int m, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * 4 * hidden)
        return;
    int t = idx / (4 * hidden);
    int d = idx % hidden;
    float e = v2_bf(fc_emb[size_t(t) * hidden + d]);
    float h = v2_bf(fc_hid[idx]);
    mtp_res_hc[idx] = v2_bits_bf(e + h);
}

// Shift pre-mixer trunk/mtp hidden states for verify/prefill MTP input:
// prev[0] = last_hc, prev[1..m-1] = trunk_hc[0..m-2]. Grid: m * (4 * hidden / 256), Block: 256.
__global__ void v2_shift_hc_k(const U16 *last_hc, const U16 *trunk_hc, U16 *prev_out, int m, int hc_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * hc_dim)
        return;
    int t = idx / hc_dim;
    int c = idx % hc_dim;
    prev_out[idx] = (t == 0) ? last_hc[c] : trunk_hc[size_t(t - 1) * hc_dim + c];
}

__global__ void v2_finish_step_hc_k(pdx::Cursor *cur, const pdx::Verdict *vote, const U16 *trunk_hc, U16 *last_hc,
                                    int *root_id, int hc_dim) {
    int count = vote->count;
    for (int i = threadIdx.x; i < hc_dim; i += blockDim.x)
        last_hc[i] = trunk_hc[size_t(count - 1) * hc_dim + i];
    if (threadIdx.x == 0) {
        cur->pos += count;
        *root_id = vote->ids[count - 1];
    }
}

// Host-callable dispatch launchers usable from both CUDA & HIP
inline void launch_moe_active_gemm(const uint8_t *bank_base, size_t stride, size_t sc_off, const int *topk_ids,
                                   const int *x_q8, const float *dx, float *out, int m_pairs, int N, int K_blocks,
                                   int rate, bool pair_indexed_x,
#if defined(__CUDACC__)
                                   cudaStream_t s,
#else
                                   hipStream_t s,
#endif
                                   int cache_policy = 0) {
    dim3 g((N + 31) / 32, m_pairs);
    auto disp = [&](auto nw_tag, auto pol_tag) {
        constexpr int NW = decltype(nw_tag)::value;
        constexpr int POL = decltype(pol_tag)::value;
        switch (rate) {
        case 8:  v2_moe_active_gemm_k<8, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 9:  v2_moe_active_gemm_k<9, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 10: v2_moe_active_gemm_k<10, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 11: v2_moe_active_gemm_k<11, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 12: v2_moe_active_gemm_k<12, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 13: v2_moe_active_gemm_k<13, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 14: v2_moe_active_gemm_k<14, NW, POL><<<g, NW * 32, 0, s>>>(bank_base, stride, sc_off, topk_ids, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        default: break;
        }
    };
    auto disp_pol = [&](auto nw_tag) {
#if defined(__CUDACC__)
        (void)cache_policy;
        disp(nw_tag, std::integral_constant<int, 0>{});
#else
        switch (cache_policy) {
        case 1: disp(nw_tag, std::integral_constant<int, 1>{}); break;
        case 2: disp(nw_tag, std::integral_constant<int, 2>{}); break;
        case 3: disp(nw_tag, std::integral_constant<int, 3>{}); break;
        default: disp(nw_tag, std::integral_constant<int, 0>{}); break;
        }
#endif
    };
    if (K_blocks >= 8) disp_pol(std::integral_constant<int, 8>{});
    else disp_pol(std::integral_constant<int, 4>{});
}

inline void launch_moe_active_grouped(const uint8_t *bank_base, size_t stride, size_t sc_off, const MoeWorkTile *tiles,
                                      const int *num_tiles, const int *sorted_pairs, const int *x_q8, const float *dx,
                                      float *out, int m_pairs, int N, int K_blocks, int rate, bool pair_indexed_x,
#if defined(__CUDACC__)
                                      cudaStream_t s
#else
                                      hipStream_t s
#endif
) {
    dim3 g((N + 31) / 32, m_pairs);
    if (K_blocks >= 8) {
        switch (rate) {
        case 8:  v2_moe_active_grouped_k<8, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 9:  v2_moe_active_grouped_k<9, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 10: v2_moe_active_grouped_k<10, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 11: v2_moe_active_grouped_k<11, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 12: v2_moe_active_grouped_k<12, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 13: v2_moe_active_grouped_k<13, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 14: v2_moe_active_grouped_k<14, 8><<<g, 256, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        default: break;
        }
    } else {
        switch (rate) {
        case 8:  v2_moe_active_grouped_k<8, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 9:  v2_moe_active_grouped_k<9, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 10: v2_moe_active_grouped_k<10, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 11: v2_moe_active_grouped_k<11, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 12: v2_moe_active_grouped_k<12, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 13: v2_moe_active_grouped_k<13, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        case 14: v2_moe_active_grouped_k<14, 4><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
        default: break;
        }
    }
}

inline void launch_moe_grouped_gemm(const uint8_t *bank_base, size_t stride, size_t sc_off, const MoeWorkTile *tiles,
                                    const int *num_tiles, const int *sorted_pairs, const int *x_q8, const float *dx,
                                    float *out, int m_pairs, int N, int K_blocks, int rate, bool pair_indexed_x,
#if defined(__CUDACC__)
                                    cudaStream_t s
#else
                                    hipStream_t s
#endif
) {
    int max_tiles = (m_pairs < 256 ? m_pairs : 256) + (m_pairs / 16) + 32;
    dim3 g((N + 31) / 32, max_tiles);
    switch (rate) {
    case 8:  v2_moe_grouped_gemm_k<8><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    case 9:  v2_moe_grouped_gemm_k<9><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    case 10: v2_moe_grouped_gemm_k<10><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    case 11: v2_moe_grouped_gemm_k<11><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    case 12: v2_moe_grouped_gemm_k<12><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    case 13: v2_moe_grouped_gemm_k<13><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    case 14: v2_moe_grouped_gemm_k<14><<<g, 128, 0, s>>>(bank_base, stride, sc_off, tiles, num_tiles, sorted_pairs, x_q8, dx, out, N, K_blocks, pair_indexed_x); break;
    default: break;
    }
}

} // namespace pdx::v2
