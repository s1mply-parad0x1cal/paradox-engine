#pragma once
#include <cstdint>
#include <bit>
#include <cmath>

#if defined(__CUDACC__)
  #include <cuda_fp16.h>
  #define PDX_DEVICE __device__ __forceinline__
#elif defined(__HIPCC__)
  #include <hip/hip_fp16.h>
  #include <hip/hip_runtime.h>
  #define PDX_DEVICE __device__ __forceinline__
#else
  #include <cmath>
  #define PDX_DEVICE inline
#endif

namespace pdx {

static constexpr uint32_t kLcgMul = 0x9E3779B9u;
static constexpr uint32_t kLcgAdd = 0x7F4A7C15u;
static constexpr float    kInvSqrt128 = 0.08838834764831845f;

// Canonical quad shifts (beta_0, beta_1, beta_2, beta_3) for B_QUADS in 8..16
template <int B_QUADS>
struct QuadSchedule {
    static_assert(B_QUADS >= 8 && B_QUADS <= 16, "Unsupported B_QUADS rate");
    static constexpr int b0 = (B_QUADS >= 13) ? 4 : ((B_QUADS >= 9)  ? 3 : 2);
    static constexpr int b1 = (B_QUADS >= 15) ? 4 : ((B_QUADS >= 11) ? 3 : 2);
    static constexpr int b2 = (B_QUADS >= 14) ? 4 : ((B_QUADS >= 10) ? 3 : 2);
    static constexpr int b3 = (B_QUADS == 16) ? 4 : ((B_QUADS >= 12) ? 3 : 2);
    static_assert(b0 + b1 + b2 + b3 == B_QUADS, "Quad bit sum mismatch");
};

// Signed int8x4 dot-product: acc + sum_{i=0..3} int8(a_i) * int8(b_i)
PDX_DEVICE int32_t dp4a_s8(int32_t a, int32_t b, int32_t acc) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, acc);
#elif defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#endif
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu);
        const int8_t bi = static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu);
        s += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return s;
#endif
}

// Pure-integer 1MAD -> int8 reconstruction in [-128, +127] (low 8 bits valid)
PDX_DEVICE int32_t decode_1mad_i8(uint32_t s16) {
    const uint32_t x = s16 * kLcgMul + kLcgAdd;
    const int32_t  z = dp4a_s8(static_cast<int32_t>(x), 0x01010101, 2);
    return z >> 2;  // C++20 guaranteed two's-complement arithmetic right shift
}

// Pack four reconstructed low bytes (q0, q1, q2, q3) into int8x4 (q3:q2:q1:q0)
PDX_DEVICE int32_t pack_i8x4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
#if defined(__CUDACC__)
    const uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
    const uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
    return static_cast<int32_t>(__byte_perm(p01, p23, 0x5410u));
#elif defined(__HIP_DEVICE_COMPILE__)
    // AMDGCN v_perm_b32: bytes 0..3 = src1 (2nd arg), bytes 4..7 = src0 (1st arg)
    const uint32_t p01 = __builtin_amdgcn_perm(static_cast<uint32_t>(q1), static_cast<uint32_t>(q0), 0x00000400u);
    const uint32_t p23 = __builtin_amdgcn_perm(static_cast<uint32_t>(q3), static_cast<uint32_t>(q2), 0x00000400u);
    return static_cast<int32_t>(__builtin_amdgcn_perm(p23, p01, 0x05040100u));
#else
    const uint32_t u = (static_cast<uint32_t>(q0) & 0xFFu) |
                       ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                       ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                       ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    return static_cast<int32_t>(u);
#endif
}

// Compile-time bit-window extractor (guards REM == 0 to prevent hardware shift-mod-32 trap)
template <int B_QUADS, int P_BITS>
PDX_DEVICE uint32_t extract_state16(const uint32_t (&w)[B_QUADS]) {
    constexpr int kWordIdx = P_BITS >> 5;
    constexpr int kRem     = P_BITS & 31;
    if constexpr (kRem == 0) {
        return w[kWordIdx - 1] & 0xFFFFu;
    } else {
        constexpr int kPrevIdx = (kWordIdx == 0) ? (B_QUADS - 1) : (kWordIdx - 1);
        const uint32_t prev_w  = w[kPrevIdx];
        const uint32_t curr_w  = w[kWordIdx];
#if defined(__CUDACC__)
        return __funnelshift_l(curr_w, prev_w, kRem) & 0xFFFFu;
#elif defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_alignbit(prev_w, curr_w, 32u - kRem) & 0xFFFFu;
#else
        return ((prev_w << kRem) | (curr_w >> (32 - kRem))) & 0xFFFFu;
#endif
    }
}

// Decode one ILP quad q_idx in 0..31 directly into packed int8x4
template <int B_QUADS, int Q_IDX>
PDX_DEVICE int32_t decode_quad_i8x4(const uint32_t (&w)[B_QUADS]) {
    using Sched = QuadSchedule<B_QUADS>;
    constexpr int kBase = Q_IDX * B_QUADS;
    const uint32_t s0 = extract_state16<B_QUADS, kBase + Sched::b0>(w);
    const uint32_t s1 = extract_state16<B_QUADS, kBase + Sched::b0 + Sched::b1>(w);
    const uint32_t s2 = extract_state16<B_QUADS, kBase + Sched::b0 + Sched::b1 + Sched::b2>(w);
    const uint32_t s3 = extract_state16<B_QUADS, kBase + B_QUADS>(w);

    return pack_i8x4(decode_1mad_i8(s0),
                     decode_1mad_i8(s1),
                     decode_1mad_i8(s2),
                     decode_1mad_i8(s3));
}

// Q6 has 24 words per 128 weights. Reuse the guarded extraction at the
// final bit of each six-bit field; retain and sign-extend only its low six bits.
template <int P_BITS>
PDX_DEVICE int32_t extract_q6(const uint32_t (&w)[24]) {
    return static_cast<int32_t>(extract_state16<24,P_BITS>(w) << 26) >> 26;
}

template <int Q_IDX>
PDX_DEVICE int32_t decode_q6_quad(const uint32_t (&w)[24]) {
    constexpr int start = 24 * Q_IDX;
    return pack_i8x4(extract_q6<start+6>(w), extract_q6<start+12>(w),
                     extract_q6<start+18>(w), extract_q6<start+24>(w));
}

// Deterministic IEEE-754 block epilogue: acc_f32 += (float(acc_i32) * scale_w) * d_x
PDX_DEVICE float accumulate_block_epilogue(int32_t acc_i32, uint16_t scale_fp16_bits, float d_x, float acc_f32) {
#if defined(__CUDACC__)
    const __half h = __ushort_as_half(scale_fp16_bits);
    const float prod = __fmul_rn(static_cast<float>(acc_i32), __half2float(h));
    return __fmaf_rn(prod, d_x, acc_f32);
#elif defined(__HIP_DEVICE_COMPILE__)
    union { uint16_t u; _Float16 f; } conv{scale_fp16_bits};
    const float prod = static_cast<float>(acc_i32) * static_cast<float>(conv.f);
    return fmaf(prod, d_x, acc_f32);
#else
    const float scale = static_cast<float>(std::bit_cast<_Float16>(scale_fp16_bits));
    const float prod = static_cast<float>(acc_i32) * scale;
    return std::fma(prod, d_x, acc_f32);
#endif
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// 0-ULP cross-backend IEEE-754 rsqrt & exp for bit-identical CUDA/HIP parity.
PDX_DEVICE float portable_rsqrt(float x) {
    return 1.0f / sqrtf(x);
}
PDX_DEVICE float portable_exp(float x) {
    if (x < -87.33654475f) return 0.0f;
    if (x > 88.72283905f) return INFINITY;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2_hi = 0.693145751953125f;
    constexpr float ln2_lo = 1.428606765330187e-6f;
    const float kf = rintf(x * inv_ln2);
    const int k = __float2int_rn(kf);
    const float r = fmaf(-kf, ln2_lo, fmaf(-kf, ln2_hi, x));
    float p = 1.3888889e-3f;
    p = fmaf(p, r, 8.3333338e-3f);
    p = fmaf(p, r, 4.1666668e-2f);
    p = fmaf(p, r, 1.6666667e-1f);
    p = fmaf(p, r, 5.0000000e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return p * __int_as_float((k + 127) << 23);
}
PDX_DEVICE float portable_exp_exact(float x) {
    if (x < -87.33654475f) return 0.0f;
    if (x > 88.72283905f) return INFINITY;
    return float(exp(double(x)));
}
// Inline zero-stack FP64 RoPE frequency table (theta = 1e7, rotary_dim = 64) and Cody-Waite
// degree-11 sincos: 0-ULP identical across CUDA & HIP and STACK:0 on all 10 architectures.
static __device__ __constant__ double kRopeFreq1e7[32] = {
    1.00000000000000000e+00, 6.04296390238132863e-01, 3.65174127254837722e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211298e-03, 3.92418975848453627e-03,
    2.37137370566165538e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582224e-05, 2.54829674797934641e-05, 1.53992652605949185e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318135e-07,
};
PDX_DEVICE void portable_sincos(double ang, float &out_sin, float &out_cos) {
    constexpr double inv_pi2 = 0.636619772367581343075535;
    constexpr double pi2_hi  = 1.57079632673412561417e+00;
    constexpr double pi2_mid = 6.07710050650619224932e-11;
    constexpr double pi2_lo  = 2.02226624879595063154e-21;
    const double kd = rint(ang * inv_pi2);
    const int q = static_cast<int>(static_cast<long long>(kd)) & 3;
    double r = fma(-kd, pi2_hi, ang);
    r = fma(-kd, pi2_mid, r);
    r = fma(-kd, pi2_lo, r);
    const double r2 = r * r;
    double sp = -1.0 / 39916800.0;
    sp = fma(sp, r2,  1.0 / 362880.0);
    sp = fma(sp, r2, -1.0 / 5040.0);
    sp = fma(sp, r2,  1.0 / 120.0);
    sp = fma(sp, r2, -1.0 / 6.0);
    const double s = fma(r * r2, sp, r);
    double cp = -1.0 / 3628800.0;
    cp = fma(cp, r2,  1.0 / 40320.0);
    cp = fma(cp, r2, -1.0 / 720.0);
    cp = fma(cp, r2,  1.0 / 24.0);
    cp = fma(cp, r2, -0.5);
    const double c = fma(r2, cp, 1.0);
    double ds = (q == 0) ? s : ((q == 1) ? c : ((q == 2) ? -s : -c));
    double dc = (q == 0) ? c : ((q == 1) ? -s : ((q == 2) ? -c : s));
    out_sin = static_cast<float>(ds);
    out_cos = static_cast<float>(dc);
}
PDX_DEVICE float warp_xor_shfl(float v, int lane_mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, lane_mask);
#else
    return __shfl_xor(v, lane_mask, 32);
#endif
}

// 32-lane zero-smem FWHT-128 + Q8_0_128 prologue (lane in 0..31 owns x[4*lane .. 4*lane+3])
PDX_DEVICE void fwht128_q8_warp(float (&v)[4], int32_t& out_x_i8x4, float& out_d_x) {
    // Stage 0 (stride 1)
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    // Stage 1 (stride 2)
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64 across 32 lanes)
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = warp_xor_shfl(v[i], mask);
            v[i] = upper ? (partner - v[i]) : (v[i] + partner);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, warp_xor_shfl(amax, mask));
    }

    out_d_x = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = __float2int_rn(v[0] * inv_d);
    const int32_t q1 = __float2int_rn(v[1] * inv_d);
    const int32_t q2 = __float2int_rn(v[2] * inv_d);
    const int32_t q3 = __float2int_rn(v[3] * inv_d);
    out_x_i8x4 = pack_i8x4(q0, q1, q2, q3);
}
#endif

// Host-only C++20 scalar reference implementations for cross-architecture parity checks.
namespace ref {

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t f32_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        return std::bit_cast<float>(f32_bits);
    }
    if (exp == 31) {
        const uint32_t f32_bits = sign | 0x7F800000u | (mant << 13);
        return std::bit_cast<float>(f32_bits);
    }
    const uint32_t f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(f32_bits);
}

inline int32_t dp4a_s8(int32_t a, int32_t b, int32_t acc) {
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu);
        const int8_t bi = static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu);
        s += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return s;
}

inline int32_t decode_1mad_i8(uint32_t s16) {
    const uint32_t x = (s16 & 0xFFFFu) * kLcgMul + kLcgAdd;
    const int32_t  z = dp4a_s8(static_cast<int32_t>(x), 0x01010101, 2);
    return z >> 2;
}

inline int32_t pack_i8x4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    const uint32_t u = (static_cast<uint32_t>(q0) & 0xFFu) |
                       ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                       ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                       ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    return static_cast<int32_t>(u);
}

template <int B_QUADS, int P_BITS>
inline uint32_t extract_state16(const uint32_t (&w)[B_QUADS]) {
    constexpr int kWordIdx = P_BITS >> 5;
    constexpr int kRem     = P_BITS & 31;
    if constexpr (kRem == 0) {
        return w[kWordIdx - 1] & 0xFFFFu;
    } else {
        constexpr int kPrevIdx = (kWordIdx == 0) ? (B_QUADS - 1) : (kWordIdx - 1);
        const uint32_t prev_w  = w[kPrevIdx];
        const uint32_t curr_w  = w[kWordIdx];
        return ((prev_w << kRem) | (curr_w >> (32 - kRem))) & 0xFFFFu;
    }
}

template <int B_QUADS, int Q_IDX>
inline int32_t decode_quad_i8x4(const uint32_t (&w)[B_QUADS]) {
    using Sched = QuadSchedule<B_QUADS>;
    constexpr int kBase = Q_IDX * B_QUADS;
    const uint32_t s0 = extract_state16<B_QUADS, kBase + Sched::b0>(w);
    const uint32_t s1 = extract_state16<B_QUADS, kBase + Sched::b0 + Sched::b1>(w);
    const uint32_t s2 = extract_state16<B_QUADS, kBase + Sched::b0 + Sched::b1 + Sched::b2>(w);
    const uint32_t s3 = extract_state16<B_QUADS, kBase + B_QUADS>(w);
    return pack_i8x4(decode_1mad_i8(s0),
                     decode_1mad_i8(s1),
                     decode_1mad_i8(s2),
                     decode_1mad_i8(s3));
}

template <int P_BITS>
inline int32_t extract_q6(const uint32_t (&w)[24]) {
    return static_cast<int32_t>(extract_state16<24, P_BITS>(w) << 26) >> 26;
}

template <int Q_IDX>
inline int32_t decode_q6_quad(const uint32_t (&w)[24]) {
    constexpr int start = 24 * Q_IDX;
    return pack_i8x4(extract_q6<start + 6>(w), extract_q6<start + 12>(w),
                     extract_q6<start + 18>(w), extract_q6<start + 24>(w));
}

inline float accumulate_block_epilogue(int32_t acc_i32, uint16_t scale_fp16_bits, float d_x, float acc_f32) {
    const float scale = fp16_to_f32(scale_fp16_bits);
    const float prod = static_cast<float>(acc_i32) * scale;
    return std::fma(prod, d_x, acc_f32);
}

} // namespace ref
} // namespace pdx
