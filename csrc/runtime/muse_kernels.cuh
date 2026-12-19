#pragma once
#include "../common/pdx_descriptors.h"
#include "../common/pdx_math.h"
#include "pdx_v2_kernels.cuh"
#include <cfloat>
#include <cstdint>

namespace pdx::muse {

using pdx::v2::U16;
using pdx::v2::v2_bf;
using pdx::v2::v2_bits_bf;
using pdx::v2::v2_block_max;
using pdx::v2::v2_block_sum;
using pdx::v2::v2_emit_q8;
using pdx::v2::v2_fp16_to_f32;
using pdx::v2::v2_from_bf;
using pdx::v2::v2_sigmoid;
using pdx::v2::v2_silu;
using pdx::v2::v2_warp_max;
using pdx::v2::v2_warp_sum;

static constexpr int kHidden = 6656;
static constexpr int kHiddenBlocks = 52;
static constexpr int kInter = 19968;
static constexpr int kVocab = 202048;
static constexpr int kNq = 32;
static constexpr int kNkv = 2;
static constexpr int kDflashNkv = 8;
static constexpr int kHd = 128;
static constexpr int kSwaWindow = 2048;
static constexpr int kDflashLayers = 5;
static constexpr int kDflashBlockSize = 16;
static constexpr int kDflashMaskId = 201818;
static constexpr float kQkScale = 3.87f;
static constexpr float kPreEps = 1e-5f;
static constexpr float kPostEps = 1e-8f;
static constexpr float kAttnScale = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float kOutMul = 0.19611613513818404f;
static constexpr float kSoftcap = 20.0f;

// Exact FP64 NeoX RoPE frequency table (theta = 500000.0, head_dim = 128).
static __device__ __constant__ double kRopeFreq5e5[64] = {
    1.00000000000000000e+00, 8.14617233856544720e-01, 6.63601237696088475e-01, 5.40581004635766971e-01,
    4.40366602671780460e-01, 3.58730223751289878e-01, 2.92227822573015106e-01, 2.38053820480350731e-01,
    1.93922744748685760e-01, 1.57972809909043194e-01, 1.28687373432650520e-01, 1.04830952177969963e-01,
    8.53971002857656092e-02, 6.95659496141603217e-02, 5.66696214452910504e-02, 4.61640502654605198e-02,
    3.76060309308639332e-02, 3.06345208932240418e-02, 2.49554086705586937e-02, 2.03291059809701524e-02,
    1.65604400809944464e-02, 1.34904198902267482e-02, 1.09895285345398257e-02, 8.95225933619439931e-03,
    7.29266473721710932e-03, 5.94073037567496680e-03, 4.83942134571989282e-03, 3.94227603011665633e-03,
    3.21144599475259090e-03, 2.61609925292503528e-03, 2.13111953691196530e-03, 1.73604670217686568e-03,
    1.41421356237309503e-03, 1.15204274026278080e-03, 9.38473870357380241e-04, 7.64496988317174661e-04,
    6.22772421914595986e-04, 5.07321147662209205e-04, 4.13272549985516503e-04, 3.36658941498042060e-04,
    2.74248175676207299e-04, 2.23407290259555741e-04, 1.81991428814625464e-04, 1.48253354326570463e-04,
    1.20769737411465043e-04, 9.83811094237089097e-05, 8.01429472224797935e-05, 6.52858259794875475e-05,
    5.31829589694498832e-05, 4.33237549239993763e-05, 3.52922773964672333e-05, 2.87496973892079957e-05,
    2.34199989614093415e-05, 1.90783347708664263e-05, 1.55415402976323441e-05, 1.26604065671272808e-05,
    1.03133853772124596e-05, 8.40146146768134995e-06, 6.84397530115492753e-06, 5.57522022840933937e-06,
    4.54167048060786952e-06, 3.69972304400070692e-06, 3.01385815213917120e-06, 2.45514079113160887e-06,
};

// Q8_0 (group=32, FP16 scale) KV row for 2 KV heads x 128 dim = 272 bytes.
struct alignas(16) MuseKvRow2 {
    int8_t q[2][128];
    U16 s[2][4];
};
static_assert(sizeof(MuseKvRow2) == 272, "MuseKvRow2 must be 272 bytes");

// Q8_0 (group=32, FP16 scale) KV row for 8 DFlash KV heads x 128 dim = 1088 bytes.
struct alignas(16) MuseKvRow8 {
    int8_t q[8][128];
    U16 s[8][4];
};
static_assert(sizeof(MuseKvRow8) == 1088, "MuseKvRow8 must be 1088 bytes");

struct MuseAttnState {
    MuseKvRow2 *kv_ring_k;
    MuseKvRow2 *kv_ring_v;
    int ring_cap;
    bool is_swa;
};

struct MuseDFlashState {
    MuseKvRow8 *kv_ring_k;
    MuseKvRow8 *kv_ring_v;
};

// -----------------------------------------------------------------------------
// BANDED_HEAD Embedding Decode (exact support for any hidden % 128 == 0, e.g. 6656)
// -----------------------------------------------------------------------------

PDX_DEVICE U16 f32_to_fp16_bits(float x) {
#if defined(__CUDACC__)
    return __half_as_ushort(__float2half_rn(x));
#elif defined(__HIP_DEVICE_COMPILE__)
    union {
        _Float16 f;
        uint16_t u;
    } c{static_cast<_Float16>(x)};
    return c.u;
#else
    (void)x;
    return 0;
#endif
}

PDX_DEVICE int muse_embed_bit_width(int rate, int i) {
    if (rate == 24) return 6;
    if (i == 0) return (rate >= 13) ? 4 : ((rate >= 9) ? 3 : 2);
    if (i == 1) return (rate >= 15) ? 4 : ((rate >= 11) ? 3 : 2);
    if (i == 2) return (rate >= 14) ? 4 : ((rate >= 10) ? 3 : 2);
    return (rate == 16) ? 4 : ((rate >= 12) ? 3 : 2);
}

PDX_DEVICE int muse_embed_code(const uint32_t *p, int rate, int end) {
    int word = (end - 1) >> 5;
    int shift = end - (word << 5);
    uint32_t z = p[word * 32];
    if (shift != 32) {
        int prev_w = word ? (word - 1) : (rate - 1);
        uint32_t prev = p[prev_w * 32];
#if defined(__CUDACC__)
        z = __funnelshift_l(z, prev, shift);
#elif defined(__HIP_DEVICE_COMPILE__)
        z = __builtin_amdgcn_alignbit(prev, z, 32u - unsigned(shift));
#else
        z = (prev << shift) | (z >> (32 - shift));
#endif
    }
    return (rate == 24) ? (static_cast<int>(z << 26) >> 26) : pdx::decode_1mad_i8(z & 0xFFFFu);
}

// Each warp decodes one 128-element FWHT block for one token.
// Grid: (m * (hidden / 128) + 7) / 8, Block: 256 (8 warps per CTA).
__global__ void muse_embedding_k(const int *ids, const int *map, pdx::Section hot, pdx::Section tail,
                                 const float *diag, U16 *out_bf16, int m, int hidden, int mask_id_override,
                                 int first_token_override) {
    int quad = blockIdx.x * blockDim.x + threadIdx.x;
    int qpt = hidden >> 2;
    if (quad >= m * qpt)
        return;
    int blocks = hidden >> 7;
    int lane = quad & 31;
    int kb = (quad >> 5) % blocks;
    int t = quad / qpt;
    int tok = (mask_id_override >= 0) ? ((t == 0) ? first_token_override : mask_id_override) : ids[t];
    int r = map[tok];
    pdx::Section s = (r < hot.rows) ? hot : tail;
    if (r >= hot.rows)
        r -= hot.rows;
    int tile = kb * (s.rows >> 5) + (r >> 5);
    const uint32_t *p = s.words + size_t(tile) * s.rate * 32 + (r & 31);
    float scale = v2_fp16_to_f32(s.scales[tile * 32 + (r & 31)]);
    int end = lane * s.rate;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        end += muse_embed_bit_width(s.rate, i);
        v[i] = float(muse_embed_code(p, s.rate, end)) * scale;
    }
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float other = pdx::v2::v2_shfl_xor(v[i], mask);
            v[i] = (lane & mask) ? (other - v[i]) : (v[i] + other);
        }
    }
    int col_base = (quad % qpt) * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out_bf16[size_t(t) * hidden + col_base + i] = v2_bits_bf(v[i] * diag[col_base + i]);
}

// -----------------------------------------------------------------------------
// Zero-Spill Register-Tiled 6656-Wide Norms (256 threads * 26 elements/thread)
// -----------------------------------------------------------------------------

// Parameterless input_embd_norm: rms_norm_unscaled(in_bf16, 1e-5) -> out_bf16
__global__ void muse_embd_rmsnorm_k(const U16 *in_bf16, U16 *out_bf16, int hidden) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const U16 *src = in_bf16 + size_t(t) * hidden;
    U16 *dst = out_bf16 + size_t(t) * hidden;
    float reg[26];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        float v = (j < hidden) ? v2_from_bf(src[j]) : 0.0f;
        reg[k] = v;
        sq = fmaf(v, v, sq);
    }
    float inv = pdx::portable_rsqrt(v2_block_sum<256>(sq) / float(hidden) + kPreEps);
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        if (j < hidden)
            dst[j] = v2_bits_bf(reg[k] * inv);
    }
}

// Pre-norm with (1 + w) scaling: BF16 -> BF16-rounded FP32 buffer for projection/gates.
__global__ void muse_rmsnorm_1p_k(const U16 *in_bf16, const U16 *w_bf16, float *out_f32, float eps, int hidden) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const U16 *src = in_bf16 + size_t(t) * hidden;
    float *dst = out_f32 + size_t(t) * hidden;
    float reg[26];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        float v = (j < hidden) ? v2_from_bf(src[j]) : 0.0f;
        reg[k] = v;
        sq = fmaf(v, v, sq);
    }
    float inv = pdx::portable_rsqrt(v2_block_sum<256>(sq) / float(hidden) + eps);
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        if (j < hidden)
            dst[j] = v2_bf(reg[k] * inv * (1.0f + v2_from_bf(w_bf16[j])));
    }
}

// Post-norm residual update: res_bf16[j] = bf16(res_bf16[j] + bf16_rounded(norm_1p(in_f32[j], w, eps)))
__global__ void muse_postnorm_res_1p_k(U16 *res_bf16, const float *in_f32, const U16 *w_bf16, float eps, int hidden) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    U16 *res = res_bf16 + size_t(t) * hidden;
    const float *src = in_f32 + size_t(t) * hidden;
    float reg[26];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        float v = (j < hidden) ? v2_bf(src[j]) : 0.0f;
        reg[k] = v;
        sq = fmaf(v, v, sq);
    }
    float inv = pdx::portable_rsqrt(v2_block_sum<256>(sq) / float(hidden) + eps);
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        if (j < hidden) {
            float o = reg[k] * inv * (1.0f + v2_from_bf(w_bf16[j]));
            res[j] = v2_bits_bf(v2_from_bf(res[j]) + o);
        }
    }
}

// Zero-shift RMSNorm: v2_bf(x * rsqrt(...) * float(w[j])) -> float *out_f32
__global__ void muse_rmsnorm_0shift_k(const U16 *in_bf16, const U16 *w_bf16, float *out_f32, float eps, int hidden) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const U16 *src = in_bf16 + size_t(t) * hidden;
    float *dst = out_f32 + size_t(t) * hidden;
    float reg[26];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        float v = (j < hidden) ? v2_from_bf(src[j]) : 0.0f;
        reg[k] = v;
        sq = fmaf(v, v, sq);
    }
    float inv = pdx::portable_rsqrt(v2_block_sum<256>(sq) / float(hidden) + eps);
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int j = tid + k * 256;
        if (j < hidden)
            dst[j] = v2_bf(reg[k] * inv * v2_from_bf(w_bf16[j]));
    }
}

__global__ void muse_residual_add_bf16_k(U16 *res_bf16, const float *add_f32, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        res_bf16[i] = v2_bits_bf(v2_from_bf(res_bf16[i]) + v2_bf(add_f32[i]));
}

__global__ void muse_capture_tap_k(const U16 *res_bf16, U16 *taps_bf16, int m, int hidden, int tap_slot,
                                   int num_taps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * hidden)
        return;
    int t = i / hidden;
    int d = i % hidden;
    taps_bf16[(size_t(t) * num_taps + tap_slot) * hidden + d] = res_bf16[i];
}

__global__ void muse_swiglu_q8_k(const float *gu_f32, const float *diag, int *x_q8, float *dx, int m, int inter) {
    int quad = blockIdx.x * blockDim.x + threadIdx.x;
    int qpt = inter >> 2;
    if (quad >= m * qpt)
        return;
    int t = quad / qpt;
    int j = (quad % qpt) * 4;
    float4 g = *reinterpret_cast<const float4 *>(gu_f32 + size_t(t) * (2 * inter) + j);
    float4 u = *reinterpret_cast<const float4 *>(gu_f32 + size_t(t) * (2 * inter) + inter + j);
    float4 d = *reinterpret_cast<const float4 *>(diag + j);
    float v[4] = {
        v2_bf(v2_silu(v2_bf(g.x)) * v2_bf(u.x)) * d.x,
        v2_bf(v2_silu(v2_bf(g.y)) * v2_bf(u.y)) * d.y,
        v2_bf(v2_silu(v2_bf(g.z)) * v2_bf(u.z)) * d.z,
        v2_bf(v2_silu(v2_bf(g.w)) * v2_bf(u.w)) * d.w,
    };
    v2_emit_q8(v, x_q8, dx, quad >> 5);
}

// -----------------------------------------------------------------------------
// Trunk QKV Prep (32Q/2KV, hd=128, scaleless Q/K norm, *3.87, NeoX RoPE, Q8 KV)
// -----------------------------------------------------------------------------

// Raw attn_in output layout per token (stride = 8704):
//   [0..255]:     k_proj (2 * 128)
//   [256..511]:   v_proj (2 * 128)
//   [512..4607]:  q_proj (32 * 128)
//   [4608..8703]: gate_proj (32 * 128)
// Grid: dim3(36, m), Block: 128 (h=0..31 -> Q, h=32..33 -> K_batch, h=34..35 -> V_batch).
__global__ void muse_trunk_prep_qkv_k(const float *raw, const pdx::Cursor *cur, int fixed_pos, bool is_swa,
                                      float *q_out, MuseKvRow2 *batch_k, MuseKvRow2 *batch_v) {
    __shared__ float sh_dim[128];
    __shared__ float sh_warp[4];
    int h_blk = blockIdx.x;
    int m_idx = blockIdx.y;
    int d = threadIdx.x; // 0..127
    int wid = d >> 5;
    int lane = d & 31;
    const float *tok_raw = raw + size_t(m_idx) * 8704;
    int abs_pos = (fixed_pos >= 0 ? fixed_pos : cur->pos) + m_idx;

    if (h_blk < 32) {
        float val = v2_bf(tok_raw[512 + h_blk * 128 + d]);
        float ws = v2_warp_sum(val * val);
        if (lane == 0)
            sh_warp[wid] = ws;
        __syncthreads();
        float sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            sq += sh_warp[w];
        float inv = pdx::portable_rsqrt(sq * (1.0f / 128.0f) + kPreEps);
        float qn = val * inv * kQkScale;
        if (is_swa) {
            sh_dim[d] = qn;
            __syncthreads();
            float s = 0.0f, c = 1.0f;
            pdx::portable_sincos(double(abs_pos) * kRopeFreq5e5[d & 63], s, c);
            float mate = sh_dim[d ^ 64];
            qn = (d < 64) ? (qn * c - mate * s) : (qn * c + mate * s);
        }
        q_out[size_t(m_idx) * 4096 + h_blk * 128 + d] = qn;
        return;
    }

    if (h_blk < 34) {
        int kv_h = h_blk - 32;
        float val = v2_bf(tok_raw[kv_h * 128 + d]);
        float ws = v2_warp_sum(val * val);
        if (lane == 0)
            sh_warp[wid] = ws;
        __syncthreads();
        float sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            sq += sh_warp[w];
        float inv = pdx::portable_rsqrt(sq * (1.0f / 128.0f) + kPreEps);
        float kn = val * inv;
        if (is_swa) {
            sh_dim[d] = kn;
            __syncthreads();
            float s = 0.0f, c = 1.0f;
            pdx::portable_sincos(double(abs_pos) * kRopeFreq5e5[d & 63], s, c);
            float mate = sh_dim[d ^ 64];
            kn = (d < 64) ? (kn * c - mate * s) : (kn * c + mate * s);
        }
        float amax = v2_warp_max(fabsf(kn));
        U16 sc_bits = f32_to_fp16_bits(amax * (1.0f / 127.0f));
        float scale_f = v2_fp16_to_f32(sc_bits);
        float inv_q = (scale_f > 0.0f) ? (127.0f / amax) : 0.0f;
        int qv = __float2int_rn(kn * inv_q);
        qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
        batch_k[m_idx].q[kv_h][d] = static_cast<int8_t>(qv);
        if (lane == 0)
            batch_k[m_idx].s[kv_h][wid] = (scale_f > 0.0f) ? sc_bits : 0u;
        return;
    }

    int kv_h = h_blk - 34;
    float vn = v2_bf(tok_raw[256 + kv_h * 128 + d]);
    float amax = v2_warp_max(fabsf(vn));
    U16 sc_bits = f32_to_fp16_bits(amax * (1.0f / 127.0f));
    float scale_f = v2_fp16_to_f32(sc_bits);
    float inv_q = (scale_f > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(vn * inv_q);
    qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
    batch_v[m_idx].q[kv_h][d] = static_cast<int8_t>(qv);
    if (lane == 0)
        batch_v[m_idx].s[kv_h][wid] = (scale_f > 0.0f) ? sc_bits : 0u;
}

// -----------------------------------------------------------------------------
// Trunk Split-KV Gated Flash-Decoding (32Q / 2KV, hd = 128, zero spills)
// -----------------------------------------------------------------------------

// Each CTA handles 8 Q heads (group_q_blk = 0..3 -> Q heads [8*g..8*g+7]) for 1 token and 1 split.
// KV head = blockIdx.x >> 1. Grid: dim3(4, m, n_splits), Block: 128 (d = 0..127).
__global__ void muse_attn_split_k(const float *q_in, MuseAttnState st, const MuseKvRow2 *batch_k,
                                  const MuseKvRow2 *batch_v, const pdx::Cursor *cur, int fixed_pos, int m,
                                  float *part_m, float *part_l, float *part_o, int n_splits) {
    (void)m;
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_ws[8][4];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_alpha[8];
    __shared__ float sh_beta[8];

    int gblk = blockIdx.x; // 0..3 (covers 8 Q heads each)
    int t = blockIdx.y;    // 0..m-1
    int sp = blockIdx.z;   // 0..n_splits-1
    int d = threadIdx.x;   // 0..127
    int wid = d >> 5;
    int lane = d & 31;
    int kv_h = gblk >> 1;
    int q_base = gblk * 8;

    int base_pos = (fixed_pos >= 0) ? fixed_pos : cur->pos;
    int q_pos = base_pos + t;

    int ring_lo = st.is_swa ? (q_pos - (kSwaWindow - 1)) : (q_pos - st.ring_cap);
    if (ring_lo < 0)
        ring_lo = 0;
    int ring_hi = base_pos; // exclusive in ring (< base_pos)
    int ring_n = (ring_hi > ring_lo) ? (ring_hi - ring_lo) : 0;
    int batch_lo = ring_hi;
    int batch_hi = q_pos + 1; // inclusive of self t
    int batch_lo_clamped = (batch_lo < ring_lo) ? ring_lo : batch_lo;
    int batch_n = (batch_hi > batch_lo_clamped) ? (batch_hi - batch_lo_clamped) : 0;
    int tot_kv = ring_n + batch_n;

    int kv_begin = (tot_kv * sp) / n_splits;
    int kv_end = (tot_kv * (sp + 1)) / n_splits;

    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int qi = 0; qi < 8; ++qi) {
        q_reg[qi] = q_in[size_t(t) * 4096 + (q_base + qi) * 128 + d];
        o_reg[qi] = 0.0f;
    }
    if (d < 8) {
        sh_m[d] = -FLT_MAX;
        sh_l[d] = 0.0f;
    }
    __syncthreads();

    for (int ki = kv_begin; ki < kv_end; ++ki) {
        const MuseKvRow2 *rk;
        const MuseKvRow2 *rv;
        if (ki < ring_n) {
            int p_abs = ring_lo + ki;
            int slot = p_abs % st.ring_cap;
            rk = st.kv_ring_k + slot;
            rv = st.kv_ring_v + slot;
        } else {
            int p_abs = batch_lo_clamped + (ki - ring_n);
            int b_idx = p_abs - base_pos;
            rk = batch_k + b_idx;
            rv = batch_v + b_idx;
        }
        float ks = v2_fp16_to_f32(rk->s[kv_h][wid]);
        float vs = v2_fp16_to_f32(rv->s[kv_h][wid]);
        sh_k[d] = float(rk->q[kv_h][d]) * ks;
        sh_v[d] = float(rv->q[kv_h][d]) * vs;
        __syncthreads();

        float kv = sh_k[d];
#pragma unroll
        for (int qi = 0; qi < 8; ++qi) {
            float ws = v2_warp_sum(q_reg[qi] * kv);
            if (lane == 0)
                sh_ws[qi][wid] = ws;
        }
        __syncthreads();
        if (d < 8) {
            float sc = (sh_ws[d][0] + sh_ws[d][1] + sh_ws[d][2] + sh_ws[d][3]) * kAttnScale;
            float old_m = sh_m[d];
            float new_m = fmaxf(old_m, sc);
            float alpha = pdx::portable_exp_exact(old_m - new_m);
            float beta = pdx::portable_exp_exact(sc - new_m);
            sh_m[d] = new_m;
            sh_l[d] = sh_l[d] * alpha + beta;
            sh_alpha[d] = alpha;
            sh_beta[d] = beta;
        }
        __syncthreads();

        float vv = sh_v[d];
#pragma unroll
        for (int qi = 0; qi < 8; ++qi) {
            o_reg[qi] = fmaf(sh_beta[qi], vv, o_reg[qi] * sh_alpha[qi]);
        }
        __syncthreads();
    }

    if (d < 8) {
        size_t ml_idx = (size_t(t) * 32 + (q_base + d)) * n_splits + sp;
        part_m[ml_idx] = sh_m[d];
        part_l[ml_idx] = sh_l[d];
    }
#pragma unroll
    for (int qi = 0; qi < 8; ++qi) {
        int qh = q_base + qi;
        size_t ml_idx = (size_t(t) * 32 + qh) * n_splits + sp;
        part_o[ml_idx * 128 + d] = o_reg[qi];
    }
}

#ifdef PARADOX_BACKEND_HIP
// Global NoPE decode/verify: one Wave32 per (4 Q heads, token, split).
// Each group of eight lanes covers a 32-element scale group. Fold the
// 16,8 XOR steps locally, then the 4,2,1 butterfly within each octet.
// This keeps the original four warp sums and their left-to-right merge.
__global__ void muse_global_wave32_k(const float *q_in, MuseAttnState st,
                                     const MuseKvRow2 *batch_k, const MuseKvRow2 *batch_v,
                                     const pdx::Cursor *cur, int fixed_pos,
                                     float *part_m, float *part_l, float *part_o) {
    constexpr int splits = 16;
    int t = blockIdx.y, sp = blockIdx.z, q0 = blockIdx.x * 4;
    int lane = threadIdx.x, group = lane / 8, d = group * 32 + lane % 8;
    int kv = q0 / 16;
    int base = fixed_pos >= 0 ? fixed_pos : cur->pos;
    int pos = base + t;
    int lo = max(0, pos - st.ring_cap);
    int count = pos + 1 - lo;
    int begin = lo + (count * sp) / splits;
    int end = lo + (count * (sp + 1)) / splits;
    float q[4][4], out[4][4] = {};
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            q[h][j] = q_in[(t * 32 + q0 + h) * 128 + d + j * 8];

    float peak = -FLT_MAX, sum = 0.0f;
    // Keep every lane active through all shuffles. Only the owning four
    // lanes publish maxima and denominators, even for empty splits.
#pragma unroll 2
    for (int p = begin; p < end; ++p) {
        int slot = p & (st.ring_cap - 1); // Muse global ring is 65536 rows.
        const auto &rk = p < base ? st.kv_ring_k[slot] : batch_k[p - base];
        const auto &rv = p < base ? st.kv_ring_v[slot] : batch_v[p - base];
        float ks = v2_fp16_to_f32(rk.s[kv][group]);
        float vs = v2_fp16_to_f32(rv.s[kv][group]);
        float k[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k[j] = float(rk.q[kv][d + j * 8]) * ks;
            v[j] = float(rv.q[kv][d + j * 8]) * vs;
        }
        float partial = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = (q[h][0] * k[0] + q[h][2] * k[2]) + (q[h][1] * k[1] + q[h][3] * k[3]);
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1)
                dot += v2::v2_shfl_xor(dot, mask);
            if (lane % 4 == h)
                partial = dot;
        }
        int src = lane % 4;
        float score = (__shfl(partial, src, 32) + __shfl(partial, src + 8, 32) +
                       __shfl(partial, src + 16, 32) + __shfl(partial, src + 24, 32)) * kAttnScale;
        // One exponent is always exp(0) = 1. Preserve the exact double
        // exponential for the other and the original ordered recurrence.
        float scale = pdx::portable_exp_exact(-fabsf(score - peak));
        float alpha = score > peak ? scale : 1.0f;
        float beta = score > peak ? 1.0f : scale;
        peak = fmaxf(peak, score);
        sum = sum * alpha + beta;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float a = __shfl(alpha, h, 32), b = __shfl(beta, h, 32);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                out[h][j] = fmaf(b, v[j], out[h][j] * a);
        }
    }
    int index = (t * 32 + q0) * splits + sp;
    if (lane < 4) {
        part_m[index + lane * splits] = peak;
        part_l[index + lane * splits] = sum;
    }
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            part_o[(index + h * splits) * 128 + d + j * 8] = out[h][j];
}
#endif

// Batched Global Attention Split-KV for m > 16 prefill: 8 query tokens x 4 Q heads = 32 rows per CTA.
// Grid: dim3(8, (m + 7) / 8, n_splits), Block: 128 (d = 0..127).
__global__ void muse_attn_global_batch_split_k(const float *q_in, MuseAttnState st, const MuseKvRow2 *batch_k,
                                               const MuseKvRow2 *batch_v, const pdx::Cursor *cur, int fixed_pos,
                                               int m, float *part_m, float *part_l, float *part_o, int n_splits) {
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_ws[32][4];
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ float sh_alpha[32];
    __shared__ float sh_beta[32];
    __shared__ int sh_pbeg[32];
    __shared__ int sh_pend[32];

    int qblk = blockIdx.x;        // 0..7 (4 Q heads each; kv_h = qblk >> 2)
    int t_base = blockIdx.y * 8;  // token tile start
    int sp = blockIdx.z;          // 0..n_splits-1
    int d = threadIdx.x;          // 0..127
    int wid = d >> 5;
    int lane = d & 31;
    int kv_h = qblk >> 2;
    int q_base = qblk * 4;
    int t_cnt = (t_base + 8 <= m) ? 8 : (m - t_base);

    int base_pos = (fixed_pos >= 0) ? fixed_pos : cur->pos;

    if (d < 32) {
        int ti = d >> 2;
        if (ti < t_cnt) {
            int q_pos = base_pos + t_base + ti;
            int lo = q_pos - st.ring_cap;
            if (lo < 0)
                lo = 0;
            int tot = (q_pos + 1) - lo;
            sh_pbeg[d] = lo + (tot * sp) / n_splits;
            sh_pend[d] = lo + (tot * (sp + 1)) / n_splits;
        } else {
            sh_pbeg[d] = 0;
            sh_pend[d] = 0;
        }
        sh_m[d] = -FLT_MAX;
        sh_l[d] = 0.0f;
    }
    __syncthreads();

    float q_reg[32];
    float o_reg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        int ti = r >> 2;
        int qi = r & 3;
        q_reg[r] = (ti < t_cnt) ? q_in[size_t(t_base + ti) * 4096 + (q_base + qi) * 128 + d] : 0.0f;
        o_reg[r] = 0.0f;
    }

    int p_min = sh_pbeg[0];
    int p_max = sh_pend[(t_cnt - 1) * 4];

    for (int p_abs = p_min; p_abs < p_max; ++p_abs) {
        const MuseKvRow2 *rk = (p_abs < base_pos) ? (st.kv_ring_k + (p_abs % st.ring_cap)) : (batch_k + (p_abs - base_pos));
        const MuseKvRow2 *rv = (p_abs < base_pos) ? (st.kv_ring_v + (p_abs % st.ring_cap)) : (batch_v + (p_abs - base_pos));
        float ks = v2_fp16_to_f32(rk->s[kv_h][wid]);
        float vs = v2_fp16_to_f32(rv->s[kv_h][wid]);
        sh_k[d] = float(rk->q[kv_h][d]) * ks;
        sh_v[d] = float(rv->q[kv_h][d]) * vs;
        __syncthreads();

        float kv = sh_k[d];
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            float ws = v2_warp_sum(q_reg[r] * kv);
            if (lane == 0)
                sh_ws[r][wid] = ws;
        }
        __syncthreads();

        if (d < 32) {
            if (p_abs >= sh_pbeg[d] && p_abs < sh_pend[d]) {
                float sc = (sh_ws[d][0] + sh_ws[d][1] + sh_ws[d][2] + sh_ws[d][3]) * kAttnScale;
                float old_m = sh_m[d];
                float new_m = fmaxf(old_m, sc);
                float alpha = pdx::portable_exp_exact(old_m - new_m);
                float beta = pdx::portable_exp_exact(sc - new_m);
                sh_m[d] = new_m;
                sh_l[d] = sh_l[d] * alpha + beta;
                sh_alpha[d] = alpha;
                sh_beta[d] = beta;
            } else {
                sh_alpha[d] = 1.0f;
                sh_beta[d] = 0.0f;
            }
        }
        __syncthreads();

        float vv = sh_v[d];
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            if (sh_beta[r] != 0.0f || sh_alpha[r] != 1.0f)
                o_reg[r] = fmaf(sh_beta[r], vv, o_reg[r] * sh_alpha[r]);
        }
        __syncthreads();
    }

    if (d < 32) {
        int ti = d >> 2;
        int qi = d & 3;
        if (ti < t_cnt) {
            size_t ml_idx = (size_t(t_base + ti) * 32 + (q_base + qi)) * n_splits + sp;
            part_m[ml_idx] = sh_m[d];
            part_l[ml_idx] = sh_l[d];
        }
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        int ti = r >> 2;
        int qi = r & 3;
        if (ti < t_cnt) {
            size_t ml_idx = (size_t(t_base + ti) * 32 + (q_base + qi)) * n_splits + sp;
            part_o[ml_idx * 128 + d] = o_reg[r];
        }
    }
}

// Merge splits, apply * sigmoid(gate_proj), wrap in BF16-rounded FP32 for o_proj input.
// Grid: dim3(32, m), Block: 128.
__global__ void muse_attn_reduce_gate_k(const float *part_m, const float *part_l, const float *part_o,
                                        const float *raw, float *ctx_out, int n_splits) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    size_t base_ml = (size_t(t) * 32 + qh) * n_splits;
    float mg = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base_ml + sp] > 0.0f)
            mg = fmaxf(mg, part_m[base_ml + sp]);
    }
    float ls = 0.0f;
    float os = 0.0f;
    if (mg > -0.5f * FLT_MAX) {
        for (int sp = 0; sp < n_splits; ++sp) {
            float li = part_l[base_ml + sp];
            if (li > 0.0f) {
                float w = pdx::portable_exp_exact(part_m[base_ml + sp] - mg);
                ls += li * w;
                os = fmaf(w, part_o[(base_ml + sp) * 128 + d], os);
            }
        }
    }
    float ctx = (ls > 0.0f) ? (os / ls) : 0.0f;
    float gate = v2_sigmoid(v2_bf(raw[size_t(t) * 8704 + 4608 + qh * 128 + d]));
    ctx_out[size_t(t) * 4096 + qh * 128 + d] = v2_bf(ctx * gate);
}

// Copy accepted kv rows [0..n_copy-1] from batch_k/v to committed ring starting at abs_pos.
// If count_cur != nullptr, n_copy = count_cur->count; abs_pos = (fixed_pos >= 0) ? fixed_pos : count_cur->pos.
// Grid: dim3(max_n, num_layers), Block: 68 (or 128 for MuseKvRow2 = 68 uint32 words).
__global__ void muse_commit_trunk_kv_k(const MuseAttnState *states, const MuseKvRow2 *batch_k,
                                       const MuseKvRow2 *batch_v, const pdx::Cursor *cur, int fixed_pos,
                                       int fixed_count, int layer_stride) {
    int li = blockIdx.y;
    int i = blockIdx.x;
    int n_copy = (fixed_count >= 0) ? fixed_count : cur->count;
    if (i >= n_copy)
        return;
    int base_pos = (fixed_pos >= 0) ? fixed_pos : cur->pos;
    int slot = (base_pos + i) % states[li].ring_cap;
    const uint32_t *sk = reinterpret_cast<const uint32_t *>(batch_k + size_t(li) * layer_stride + i);
    const uint32_t *sv = reinterpret_cast<const uint32_t *>(batch_v + size_t(li) * layer_stride + i);
    uint32_t *dk = reinterpret_cast<uint32_t *>(states[li].kv_ring_k + slot);
    uint32_t *dv = reinterpret_cast<uint32_t *>(states[li].kv_ring_v + slot);
    int tid = threadIdx.x;
    if (tid < 68) {
        dk[tid] = sk[tid];
        dv[tid] = sv[tid];
    }
}

// -----------------------------------------------------------------------------
// MTP_DFLASH_16 Kernels (32Q / 8KV, 5 layers, bidirectional 16-slot block + 2048 SWA)
// -----------------------------------------------------------------------------

// Commit K & V projections from encoder outputs directly into DFlash layer KV ring.
// raw_kv layout: [k_proj (1024), v_proj (1024)] with stride 2048.
// Grid: dim3(16, m), Block: 128 (h=0..7 -> K, h=8..15 -> V).
__global__ void muse_df_commit_kv_k(const float *raw_kv, const U16 *k_norm_w, MuseKvRow8 *ring_k,
                                    MuseKvRow8 *ring_v, const pdx::Cursor *cur, int fixed_pos, int count) {
    __shared__ float sh_dim[128];
    __shared__ float sh_warp[4];
    int h_blk = blockIdx.x;
    int m_idx = blockIdx.y;
    if (m_idx >= count)
        return;
    int d = threadIdx.x;
    int wid = d >> 5;
    int lane = d & 31;
    int abs_pos = (fixed_pos >= 0 ? fixed_pos : cur->pos) + m_idx;
    int slot = abs_pos % kSwaWindow;
    const float *tok_raw = raw_kv + size_t(m_idx) * 2048;

    if (h_blk < 8) {
        int kh = h_blk;
        float val = v2_bf(tok_raw[kh * 128 + d]);
        float ws = v2_warp_sum(val * val);
        if (lane == 0)
            sh_warp[wid] = ws;
        __syncthreads();
        float sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            sq += sh_warp[w];
        float inv = pdx::portable_rsqrt(sq * (1.0f / 128.0f) + kPreEps);
        float kn = val * inv * v2_from_bf(k_norm_w[d]);
        sh_dim[d] = kn;
        __syncthreads();
        float s = 0.0f, c = 1.0f;
        pdx::portable_sincos(double(abs_pos) * kRopeFreq5e5[d & 63], s, c);
        float mate = sh_dim[d ^ 64];
        kn = (d < 64) ? (kn * c - mate * s) : (kn * c + mate * s);
        float amax = v2_warp_max(fabsf(kn));
        U16 sc_bits = f32_to_fp16_bits(amax * (1.0f / 127.0f));
        float scale_f = v2_fp16_to_f32(sc_bits);
        float inv_q = (scale_f > 0.0f) ? (127.0f / amax) : 0.0f;
        int qv = __float2int_rn(kn * inv_q);
        qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
        ring_k[slot].q[kh][d] = static_cast<int8_t>(qv);
        if (lane == 0)
            ring_k[slot].s[kh][wid] = (scale_f > 0.0f) ? sc_bits : 0u;
        return;
    }

    int kh = h_blk - 8;
    float vn = v2_bf(tok_raw[1024 + kh * 128 + d]);
    float amax = v2_warp_max(fabsf(vn));
    U16 sc_bits = f32_to_fp16_bits(amax * (1.0f / 127.0f));
    float scale_f = v2_fp16_to_f32(sc_bits);
    float inv_q = (scale_f > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(vn * inv_q);
    qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
    ring_v[slot].q[kh][d] = static_cast<int8_t>(qv);
    if (lane == 0)
        ring_v[slot].s[kh][wid] = (scale_f > 0.0f) ? sc_bits : 0u;
}

// Prepare 16-slot DFlash block Q, K, V (stride 6144: Q[4096], K[1024], V[1024]) -> q_out + bk_fp32/bv_fp32.
// Grid: dim3(48, 16), Block: 128 (0..31 = Q, 32..39 = K, 40..47 = V).
__global__ void muse_df_prep_block_qkv_k(const float *raw, const U16 *q_norm_w, const U16 *k_norm_w,
                                         const pdx::Cursor *cur, int fixed_pos, float *q_out, float *bk_out,
                                         float *bv_out) {
    __shared__ float sh_dim[128];
    __shared__ float sh_warp[4];
    int h_blk = blockIdx.x;
    int m_idx = blockIdx.y; // 0..15
    int d = threadIdx.x;
    int wid = d >> 5;
    int lane = d & 31;
    int base_pos = (fixed_pos >= 0) ? fixed_pos : cur->pos;
    int abs_pos = base_pos + m_idx;
    const float *tok_raw = raw + size_t(m_idx) * 6144;

    if (h_blk < 32) {
        float val = v2_bf(tok_raw[h_blk * 128 + d]);
        float ws = v2_warp_sum(val * val);
        if (lane == 0)
            sh_warp[wid] = ws;
        __syncthreads();
        float sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            sq += sh_warp[w];
        float inv = pdx::portable_rsqrt(sq * (1.0f / 128.0f) + kPreEps);
        float qn = val * inv * v2_from_bf(q_norm_w[d]);
        sh_dim[d] = qn;
        __syncthreads();
        float s = 0.0f, c = 1.0f;
        pdx::portable_sincos(double(abs_pos) * kRopeFreq5e5[d & 63], s, c);
        float mate = sh_dim[d ^ 64];
        q_out[size_t(m_idx) * 4096 + h_blk * 128 + d] = (d < 64) ? (qn * c - mate * s) : (qn * c + mate * s);
        return;
    }
    if (h_blk < 40) {
        int kh = h_blk - 32;
        float val = v2_bf(tok_raw[4096 + kh * 128 + d]);
        float ws = v2_warp_sum(val * val);
        if (lane == 0)
            sh_warp[wid] = ws;
        __syncthreads();
        float sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            sq += sh_warp[w];
        float inv = pdx::portable_rsqrt(sq * (1.0f / 128.0f) + kPreEps);
        float kn = val * inv * v2_from_bf(k_norm_w[d]);
        sh_dim[d] = kn;
        __syncthreads();
        float s = 0.0f, c = 1.0f;
        pdx::portable_sincos(double(abs_pos) * kRopeFreq5e5[d & 63], s, c);
        float mate = sh_dim[d ^ 64];
        bk_out[size_t(m_idx) * 1024 + kh * 128 + d] = (d < 64) ? (kn * c - mate * s) : (kn * c + mate * s);
        return;
    }
    int kh = h_blk - 40;
    bv_out[size_t(m_idx) * 1024 + kh * 128 + d] = v2_bf(tok_raw[5120 + kh * 128 + d]);
}

// DFlash Split-KV Attention (32Q / 8KV, 4 Q heads per CTA, bidirectional over 16 block slots + SWA context).
// Grid: dim3(8, 16, n_splits), Block: 128.
__global__ void muse_df_attn_split_k(const float *q_in, const MuseKvRow8 *ring_k, const MuseKvRow8 *ring_v,
                                     const float *bk_fp32, const float *bv_fp32, const pdx::Cursor *cur,
                                     int fixed_pos, float *part_m, float *part_l, float *part_o, int n_splits) {
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_ws[4][4];
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_alpha[4];
    __shared__ float sh_beta[4];

    int kv_h = blockIdx.x; // 0..7 (4 Q heads per KV head)
    int t = blockIdx.y;    // 0..15
    int sp = blockIdx.z;
    int d = threadIdx.x;
    int wid = d >> 5;
    int lane = d & 31;
    int q_base = kv_h * 4;

    int ctx_len = (fixed_pos >= 0) ? fixed_pos : cur->pos;
    int q_pos = ctx_len + t;
    int ctx_lo = q_pos - (kSwaWindow - 1);
    if (ctx_lo < 0)
        ctx_lo = 0;
    int ctx_n = (ctx_len > ctx_lo) ? (ctx_len - ctx_lo) : 0;
    int tot_kv = ctx_n + kDflashBlockSize;

    int kv_begin = (tot_kv * sp) / n_splits;
    int kv_end = (tot_kv * (sp + 1)) / n_splits;

    float q_reg[4], o_reg[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        q_reg[qi] = q_in[size_t(t) * 4096 + (q_base + qi) * 128 + d];
        o_reg[qi] = 0.0f;
    }
    if (d < 4) {
        sh_m[d] = -FLT_MAX;
        sh_l[d] = 0.0f;
    }
    __syncthreads();

    for (int ki = kv_begin; ki < kv_end; ++ki) {
        if (ki < ctx_n) {
            int slot = (ctx_lo + ki) % kSwaWindow;
            float ks = v2_fp16_to_f32(ring_k[slot].s[kv_h][wid]);
            float vs = v2_fp16_to_f32(ring_v[slot].s[kv_h][wid]);
            sh_k[d] = float(ring_k[slot].q[kv_h][d]) * ks;
            sh_v[d] = float(ring_v[slot].q[kv_h][d]) * vs;
        } else {
            int bi = ki - ctx_n;
            sh_k[d] = bk_fp32[size_t(bi) * 1024 + kv_h * 128 + d];
            sh_v[d] = bv_fp32[size_t(bi) * 1024 + kv_h * 128 + d];
        }
        __syncthreads();

        float kv = sh_k[d];
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            float ws = v2_warp_sum(q_reg[qi] * kv);
            if (lane == 0)
                sh_ws[qi][wid] = ws;
        }
        __syncthreads();
        if (d < 4) {
            float sc = (sh_ws[d][0] + sh_ws[d][1] + sh_ws[d][2] + sh_ws[d][3]) * kAttnScale;
            float old_m = sh_m[d];
            float new_m = fmaxf(old_m, sc);
            float alpha = pdx::portable_exp_exact(old_m - new_m);
            float beta = pdx::portable_exp_exact(sc - new_m);
            sh_m[d] = new_m;
            sh_l[d] = sh_l[d] * alpha + beta;
            sh_alpha[d] = alpha;
            sh_beta[d] = beta;
        }
        __syncthreads();

        float vv = sh_v[d];
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            o_reg[qi] = fmaf(sh_beta[qi], vv, o_reg[qi] * sh_alpha[qi]);
        }
        __syncthreads();
    }

    if (d < 4) {
        size_t ml_idx = (size_t(t) * 32 + q_base + d) * n_splits + sp;
        part_m[ml_idx] = sh_m[d];
        part_l[ml_idx] = sh_l[d];
    }
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        size_t ml_idx = (size_t(t) * 32 + q_base + qi) * n_splits + sp;
        part_o[ml_idx * 128 + d] = o_reg[qi];
    }
}

__global__ void muse_df_attn_reduce_k(const float *part_m, const float *part_l, const float *part_o, float *ctx_out,
                                      int n_splits) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    size_t base_ml = (size_t(t) * 32 + qh) * n_splits;
    float mg = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base_ml + sp] > 0.0f)
            mg = fmaxf(mg, part_m[base_ml + sp]);
    }
    float ls = 0.0f;
    float os = 0.0f;
    if (mg > -0.5f * FLT_MAX) {
        for (int sp = 0; sp < n_splits; ++sp) {
            float li = part_l[base_ml + sp];
            if (li > 0.0f) {
                float w = pdx::portable_exp_exact(part_m[base_ml + sp] - mg);
                ls += li * w;
                os = fmaf(w, part_o[(base_ml + sp) * 128 + d], os);
            }
        }
    }
    float ctx = (ls > 0.0f) ? (os / ls) : 0.0f;
    ctx_out[size_t(t) * 4096 + qh * 128 + d] = v2_bf(ctx);
}

// -----------------------------------------------------------------------------
// Softcapped LM Head, Argmax & N-Slot Lossless Verifier
// -----------------------------------------------------------------------------

__global__ void muse_softcap_k(float *logits, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        float z = logits[i] * kOutMul;
        logits[i] = kSoftcap * tanhf(z * (1.0f / kSoftcap));
    }
}

__global__ void muse_argmax_tiles_k(const float *logits, int rows, const int *omap, pdx::runtime::Best *tiles) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * 1024;
    int m_idx = blockIdx.y;
    const float *row_logits = logits + size_t(m_idx) * size_t(rows);
    float best_v = -FLT_MAX;
    int best_i = 0x7FFFFFFF;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = row0 + j * 256 + tid;
        if (r < rows) {
            float v = row_logits[r];
            int idx = omap ? omap[r] : r;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    bv[tid] = best_v;
    bi[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float va = bv[tid], vb = bv[tid + s];
            int ia = bi[tid], ib = bi[tid + s];
            if (vb > va || (vb == va && ib < ia)) {
                bv[tid] = vb;
                bi[tid] = ib;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        tiles[size_t(m_idx) * gridDim.x + blockIdx.x] = {bv[0], bi[0]};
}

__global__ void muse_argmax_final_k(const pdx::runtime::Best *tiles, int n_tiles, int *out_ids, int offset) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    int m_idx = blockIdx.x;
    int tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int best_i = 0x7FFFFFFF;
    for (int j = tid; j < n_tiles; j += 256) {
        auto tile = tiles[size_t(m_idx) * n_tiles + j];
        if (tile.value > best_v || (tile.value == best_v && tile.token < best_i)) {
            best_v = tile.value;
            best_i = tile.token;
        }
    }
    bv[tid] = best_v;
    bi[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float va = bv[tid], vb = bv[tid + s];
            int ia = bi[tid], ib = bi[tid + s];
            if (vb > va || (vb == va && ib < ia)) {
                bv[tid] = vb;
                bi[tid] = ib;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        out_ids[offset + m_idx] = bi[0];
}

// Compute DFlash confidence cutoff (if spec_p_min > 0): sets eff_k in [0..k_req] and fills ids_buf[0] = anchor_id.
// Grid: 1, Block: 256.
__global__ void muse_df_confidence_gate_k(const float *hot_logits, int hot_rows, const int *omap, int anchor_id,
                                          int k_req, float spec_p_min, int *ids_buf, int *eff_k_out) {
    (void)omap;
    int tid = threadIdx.x;
    if (tid == 0)
        ids_buf[0] = anchor_id;
    if (spec_p_min <= 0.0f) {
        if (tid == 0)
            *eff_k_out = k_req;
        return;
    }
    int eff = 0;
    for (int s = 0; s < k_req; ++s) {
        const float *row = hot_logits + size_t(s) * hot_rows;
        float mx_l = -FLT_MAX;
        for (int j = tid; j < hot_rows; j += 256)
            mx_l = fmaxf(mx_l, row[j]);
        float mx = v2_block_max<256>(mx_l);
        float z_l = 0.0f;
        for (int j = tid; j < hot_rows; j += 256)
            z_l += pdx::portable_exp_exact(row[j] - mx);
        float zsum = v2_block_sum<256>(z_l);
        float pmax = (zsum > 0.0f) ? (1.0f / zsum) : 0.0f;
        if (pmax < spec_p_min)
            break;
        ++eff;
    }
    if (tid == 0)
        *eff_k_out = eff;
}

__global__ void muse_verify_greedy_k(const int *draft_ids, const int *target_top, int k, pdx::MuseVerdict *verdict,
                                     pdx::Cursor *cur) {
    if (threadIdx.x != 0)
        return;
    int a = 0;
    while (a < k && target_top[a] == draft_ids[a + 1]) {
        verdict->ids[a] = draft_ids[a + 1];
        ++a;
    }
    verdict->ids[a] = target_top[a];
    verdict->count = a + 1;
    cur->count = a + 1;
}

__global__ void muse_f32_to_bf16_k(const float *in_f32, U16 *out_bf16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out_bf16[i] = v2_bits_bf(in_f32[i]);
}

__global__ void muse_fixed_one_k(pdx::MuseVerdict *vote) {
    if (threadIdx.x == 0)
        vote->count = 1;
}

__global__ void muse_finish_step_k(pdx::Cursor *cur, const pdx::MuseVerdict *vote, int *root_id) {
    if (threadIdx.x == 0) {
        int cnt = vote->count;
        cur->pos += cnt;
        *root_id = vote->ids[cnt - 1];
    }
}

} // namespace pdx::muse
