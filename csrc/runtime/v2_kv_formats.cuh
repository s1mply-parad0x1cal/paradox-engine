#pragma once
#include "v2_device_primitives.cuh"

namespace pdx::v2 {

// Planar FP16 KV row for 2-head 256-dim QSA attention: 512 x U16 = 1024 B.
struct alignas(16) QsaKvRowFp16 {
    U16 h[2][256];
};
static_assert(sizeof(QsaKvRowFp16) == 1024, "QsaKvRowFp16 must be 1024 bytes");

// Planar symmetric Q8_0 KV row for 2-head 256-dim QSA attention: 512 int8 + 16 fp16 scales = 544 B.
struct alignas(16) QsaKvRow {
    int8_t q[2][256];
    U16 s[2][8];
};
static_assert(sizeof(QsaKvRow) == 544, "QsaKvRow must be 544 bytes");

// Exact-zero offset-8 u4 (q_signed = int(nib) - 8 in [-8, 7]) + per-32 FP16 scale = 288 B.
struct alignas(16) QsaKvRowQ4 {
    uint8_t q[2][128];
    U16 s[2][8];
};
static_assert(sizeof(QsaKvRowQ4) == 288, "QsaKvRowQ4 must be 288 bytes");

PDX_DEVICE U16 v2_f32_to_fp16(float x) {
#if defined(__CUDACC__)
    return __half_as_ushort(__float2half_rn(x));
#elif defined(__HIP_DEVICE_COMPILE__)
    union {
        uint16_t u;
        _Float16 f;
    } cvt{0};
    cvt.f = static_cast<_Float16>(x);
    return cvt.u;
#else
    return 0;
#endif
}

template <int KV_BITS>
PDX_DEVICE void v2_store_kv_vec256(void *row_ptr, int kvh, int d, float val) {
    if constexpr (KV_BITS == 16) {
        auto *dst = static_cast<QsaKvRowFp16 *>(row_ptr);
        dst->h[kvh][d] = v2_f32_to_fp16(val);
    } else if constexpr (KV_BITS == 4) {
        auto *dst = static_cast<QsaKvRowQ4 *>(row_ptr);
        float amax = v2_warp_max(fabsf(val));
        float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        int qi = __float2int_rn(val * inv_sc);
        qi = qi < -8 ? -8 : (qi > 7 ? 7 : qi);
        unsigned nib = static_cast<unsigned>(qi + 8) & 0xFu;
        unsigned hi_nib = v2_shfl_xor_u(nib, 1);
        if ((d & 1) == 0)
            dst->q[kvh][d >> 1] = static_cast<uint8_t>(nib | (hi_nib << 4));
        if ((d & 31) == 0)
            dst->s[kvh][d >> 5] = v2_f32_to_fp16(sc);
    } else {
        auto *dst = static_cast<QsaKvRow *>(row_ptr);
        float amax = v2_warp_max(fabsf(val));
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t qi = static_cast<int8_t>(__float2int_rn(val * inv_sc));
        dst->q[kvh][d] = qi;
        if ((d & 31) == 0)
            dst->s[kvh][d >> 5] = v2_f32_to_fp16(sc);
    }
}

} // namespace pdx::v2
