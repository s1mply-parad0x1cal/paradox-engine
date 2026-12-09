#pragma once
#include "../include/idp_trellis_common.h"

namespace pdx::sm61 {
// One warp owns 128 contiguous columns. The diagonal includes signs and normalization.
#ifndef PDX_PROJECTION_ONLY
static __global__ void fwht_q8(const float *input, const float *diagonal, int *packed,
                        float *dx, int blocks, int tokens) {
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (index >= blocks * tokens) return;
    const int lane = threadIdx.x & 31;
    const float4 x = reinterpret_cast<const float4 *>(input)[index * 32 + lane];
    const float4 d = reinterpret_cast<const float4 *>(diagonal)[(index % blocks) * 32 + lane];
    float v[4] = {x.x*d.x, x.y*d.y, x.z*d.z, x.w*d.w};
    int codes;
    float scale;
    fwht128_q8_warp(v, codes, scale);
    packed[index * 32 + lane] = codes;
    if (lane == 0) dx[index] = scale;
}
#endif
}
