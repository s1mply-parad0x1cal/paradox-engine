#pragma once
#include "../common/pdx_descriptors.h"
#include "../common/pdx_math.h"
#include <cfloat>
#include <cstdint>

namespace pdx::v2 {

using U16 = uint16_t;

// -----------------------------------------------------------------------------
// Portable Wave32 CUDA / HIP primitives (zero unmasked CUDA warp collectives)
// -----------------------------------------------------------------------------

PDX_DEVICE U16 v2_bits_bf(float x) {
    unsigned b = __float_as_uint(x);
    return static_cast<U16>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

PDX_DEVICE float v2_from_bf(U16 x) { return __uint_as_float(static_cast<unsigned>(x) << 16); }

PDX_DEVICE float v2_bf(float x) { return v2_from_bf(v2_bits_bf(x)); }

PDX_DEVICE void v2_unpack_bf16x8(uint4 u, float (&w)[8]) {
    w[0] = v2_from_bf(static_cast<U16>(u.x & 0xFFFFu));
    w[1] = v2_from_bf(static_cast<U16>(u.x >> 16));
    w[2] = v2_from_bf(static_cast<U16>(u.y & 0xFFFFu));
    w[3] = v2_from_bf(static_cast<U16>(u.y >> 16));
    w[4] = v2_from_bf(static_cast<U16>(u.z & 0xFFFFu));
    w[5] = v2_from_bf(static_cast<U16>(u.z >> 16));
    w[6] = v2_from_bf(static_cast<U16>(u.w & 0xFFFFu));
    w[7] = v2_from_bf(static_cast<U16>(u.w >> 16));
}

PDX_DEVICE float v2_shfl_xor(float v, int mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#else
    return __shfl_xor(v, mask, 32);
#endif
}

PDX_DEVICE unsigned v2_shfl_xor_u(unsigned v, int mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#else
    return __shfl_xor(v, mask, 32);
#endif
}

PDX_DEVICE int v2_shfl_idx_i32(int v, int src_lane) {
#if defined(__CUDACC__)
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#else
    return __shfl(v, src_lane, 32);
#endif
}

PDX_DEVICE unsigned v2_ballot(bool pred) {
#if defined(__CUDACC__)
    return __ballot_sync(0xFFFFFFFFu, pred);
#else
    return static_cast<unsigned>(__ballot(pred));
#endif
}

PDX_DEVICE float v2_warp_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x += v2_shfl_xor(x, d);
    return x;
}

PDX_DEVICE float v2_warp_max(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x = fmaxf(x, v2_shfl_xor(x, d));
    return x;
}

template <int Threads>
PDX_DEVICE float v2_block_sum(float x) {
    __shared__ float partial[Threads / 32];
    x = v2_warp_sum(x);
    if ((threadIdx.x & 31) == 0)
        partial[threadIdx.x >> 5] = x;
    __syncthreads();
    x = (threadIdx.x < Threads / 32) ? partial[threadIdx.x] : 0.0f;
    x = v2_warp_sum(x);
    if (threadIdx.x == 0)
        partial[0] = x;
    __syncthreads();
    x = partial[0];
    __syncthreads();
    return x;
}

template <int Threads>
PDX_DEVICE float v2_block_max(float x) {
    __shared__ float partial[Threads / 32];
    x = v2_warp_max(x);
    if ((threadIdx.x & 31) == 0)
        partial[threadIdx.x >> 5] = x;
    __syncthreads();
    x = (threadIdx.x < Threads / 32) ? partial[threadIdx.x] : -FLT_MAX;
    x = v2_warp_max(x);
    if (threadIdx.x == 0)
        partial[0] = x;
    __syncthreads();
    x = partial[0];
    __syncthreads();
    return x;
}

} // namespace pdx::v2
