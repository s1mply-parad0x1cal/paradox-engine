#pragma once
// Scalar FP32 contract shared by the two backends. Coefficients for the
// reduced sin/cos, exp conversion and tanh interval follow AMD OCML.
// Only nonnegative, bounded RoPE angles and finite encoder inputs apply.
namespace pdx::encoder {
PDX_DEVICE void rot_sincos(float x, float &s, float &c) {
    float n = rintf(x * __uint_as_float(0x3f22f983));
    float r = fmaf(n, __uint_as_float(0xbfc90fda), x);
    r = fmaf(n, __uint_as_float(0xb3a22168), r);
    r = fmaf(n, __uint_as_float(0xa7c234c4), r);
    float u = r * r;
    float sn = fmaf(__uint_as_float(0xb94c1982), u, __uint_as_float(0x3c0881c4));
    sn = fmaf(r, u * fmaf(sn, u, __uint_as_float(0xbe2aaa9d)), r);
    float cs = fmaf(__uint_as_float(0x37d75334), u, __uint_as_float(0xbab64f3b));
    cs = fmaf(cs, u, __uint_as_float(0x3d2aabf7));
    cs = fmaf(u, fmaf(cs, u, __uint_as_float(0xbf000004)), 1.f);
    int i = int(n);
    s = (i & 1) ? cs : sn;
    c = (i & 1) ? sn : cs;
    if (i & 2)
        s = -s;
    if ((i + 1) & 2)
        c = -c;
}

struct Cubic {
    float c, cl, b, bl, a, k;
};
static __device__ const Cubic polynomial[64] = {
#include "encoder_poly.inc"
};
PDX_DEVICE float approximate(int i, float x) {
    Cubic p = polynomial[i];
    float head = fmaf(p.b, x, p.c);
    float tail = fmaf(p.b, x, p.c - head) + p.cl;
    return head + fmaf(fmaf(fmaf(p.k, x, p.a), x, p.bl), x, tail);
}
PDX_DEVICE float exp_estimate(float x) {
    if (x < -103.97f)
        return 0;
    if (x >= 88.72284f)
        return INFINITY;
    float a = __uint_as_float(0x3fb8aa3b);
    float m = x * a;
    float e = fmaf(x, __uint_as_float(0x32a5705f), fmaf(x, a, -m));
    float n = rintf(m);
    float r = (m - n) + e;
    int b = int(floorf(r * 32));
    float result = approximate(b & 31, r * 64 - (2 * b + 1));
    return ldexpf(result, int(n) - 23 - (b < 0));
}

// Sparse ULP intervals, keyed solely by the scalar function argument.
// Each bin spans 1,024 consecutive FP32 values. The last entry whose
// start is <= the low ten bits contains the signed correction, if any.
PDX_DEVICE float rounded(const unsigned *table, unsigned arg, float est) {
    int key = arg & 1023;
    int lo = table[arg >> 10], hi = table[(arg >> 10) + 1];
    while (lo < hi) {
        int m = (lo + hi) / 2;
        unsigned v = table[m];
        if (key < int((v >> 10) & 1023))
            hi = m;
        else if (key > int(v & 1023))
            lo = m + 1;
        else
            return __int_as_float(__float_as_int(est) + (int(v) >> 24));
    }
    return est;
}

PDX_DEVICE float encoder_exp(float x, const unsigned *table) {
    if (x >= -0x1p-29f)
        return 1.f;
    if (x <= -104.f)
        return 0.f;
    return rounded(table + 1, __float_as_uint(-x) - 0x31000000, exp_estimate(x));
}
PDX_DEVICE float tanh_estimate(float x) {
    float t;
    if (x < .625f) {
        float h = x * x;
        float p = fmaf(h, __uint_as_float(0xbbbac73d), __uint_as_float(0x3ca908c9));
        p = fmaf(h, p, __uint_as_float(0xbd5c1c4e));
        p = fmaf(h, p, __uint_as_float(0x3e088382));
        p = fmaf(h, p, __uint_as_float(0xbeaaaa99));
        t = fmaf(h, p * x, x);
    } else if (x < 10.f) {
        uint32_t b = __float_as_uint(1.f + exp_estimate(x + x));
        int seg = (b >> 18) & 31;
        float r = float(int(b & 0x3ffff) - 131072) * 0x1p-17f;
        t = 1.f - ldexpf(approximate(32 + seg, r), 104 - int(b >> 23));
    } else
        t = 1.f;
    return t;
}
PDX_DEVICE float gelu(float a, const unsigned *table) {
    float u = 0.7978845608f * fmaf(.044715f, a * a * a, a);
    float x = fabsf(u), t = tanh_estimate(x);
    if (x >= .625f && x < 10.f)
        t = rounded(table + table[0], __float_as_uint(x) - 0x3f200000, t);
    return .5f * a * (1.f + copysignf(t, u));
}
} // namespace pdx::encoder
