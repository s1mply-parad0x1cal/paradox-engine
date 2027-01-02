#include "../../csrc/backends/backend.h"
#include "../../csrc/runtime/pdx_v2_kernels.cuh"
#include "../../csrc/server/sampling.h"
#include "../../csrc/server/telemetry.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pdx::primitives {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    float next_unit_signed() {
        int32_t v = static_cast<int32_t>(next_u32() >> 8) - (1 << 23);
        return static_cast<float>(v) * (1.0f / float(1 << 23));
    }
};

template <class T>
struct DevBuf {
    T *ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    explicit DevBuf(size_t n, bool zero = false) : count(n) {
        if (n > 0) {
            PDX_CHECK(pdx::backend::malloc_device(reinterpret_cast<void **>(&ptr), n * sizeof(T)));
            if (zero) {
                PDX_CHECK(pdx::backend::memset_device(ptr, 0, n * sizeof(T)));
                PDX_CHECK(pdx::backend::device_sync());
            }
        }
    }
    ~DevBuf() {
        if (ptr != nullptr)
            (void)pdx::backend::free_device(ptr);
    }
    void upload(const T *src, size_t n) {
        PDX_CHECK(pdx::backend::memcpy_h2d(ptr, src, n * sizeof(T)));
        PDX_CHECK(pdx::backend::device_sync());
    }
    void download(T *dst, size_t n, pdx::backend::Stream s) const {
        PDX_CHECK(pdx::backend::memcpy_d2h_async(dst, ptr, n * sizeof(T), s));
        PDX_CHECK(pdx::backend::stream_sync(s));
    }
    void zero(pdx::backend::Stream s) {
        if (count > 0) {
            PDX_CHECK(pdx::backend::memset_async(ptr, 0, count * sizeof(T), s));
            PDX_CHECK(pdx::backend::stream_sync(s));
        }
    }
};

struct Divergence {
    bool has_value = false;
    std::string test;
    size_t index = 0;
    std::string expected_hex;
    std::string actual_hex;
    uint32_t ulp_diff = 0;
};

struct TestResult {
    std::string name;
    bool passed = false;
    std::string detail;
    Divergence first_divergence{};
};

inline std::string hex_u32(uint32_t v) {
    std::ostringstream ss;
    ss << "0x" << std::hex << std::setw(8) << std::setfill('0') << v;
    return ss.str();
}

inline std::string hex_f32(float f) { return hex_u32(std::bit_cast<uint32_t>(f)); }

inline uint32_t f32_ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b))
        return 0xFFFFFFFFu;
    int32_t ia = std::bit_cast<int32_t>(a);
    int32_t ib = std::bit_cast<int32_t>(b);
    if (ia < 0)
        ia = int32_t(0x80000000u) - ia;
    if (ib < 0)
        ib = int32_t(0x80000000u) - ib;
    int64_t diff = int64_t(ia) - int64_t(ib);
    return static_cast<uint32_t>(diff < 0 ? -diff : diff);
}

inline uint16_t f32_to_bf16_ref(float x) {
    uint32_t b = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32_ref(uint16_t u) {
    return std::bit_cast<float>(static_cast<uint32_t>(u) << 16);
}

inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0)
        return static_cast<uint16_t>(sign);
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t r = (mant + 0x1000u) >> 13;
    if (r == 0x400u) {
        r = 0;
        ++exp;
    }
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | r);
}

// ---------------- Device Kernels ----------------

__global__ void k_1mad_exhaustive(int32_t *out_i8, int32_t *out_pack, int32_t *out_dot,
                                  const int32_t *acts, int inject_idx) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < 65536) {
        int32_t d = pdx::decode_1mad_i8(static_cast<uint32_t>(s));
        if (s == inject_idx)
            d ^= 1;
        out_i8[s] = d;
        if ((s & 3) == 0) {
            int32_t d0 = pdx::decode_1mad_i8(static_cast<uint32_t>(s + 0));
            int32_t d1 = pdx::decode_1mad_i8(static_cast<uint32_t>(s + 1));
            int32_t d2 = pdx::decode_1mad_i8(static_cast<uint32_t>(s + 2));
            int32_t d3 = pdx::decode_1mad_i8(static_cast<uint32_t>(s + 3));
            if (s == inject_idx)
                d0 ^= 1;
            int32_t p = pdx::pack_i8x4(d0, d1, d2, d3);
            out_pack[s >> 2] = p;
            out_dot[s >> 2] = pdx::dp4a_s8(p, acts[s >> 2], 17);
        }
    }
}

template <int B_QUADS>
__global__ void k_trellis_tile_dot(const uint32_t *words, const int32_t *acts, int32_t *out_dot, int num_tiles) {
    int tile = blockIdx.x;
    if (tile >= num_tiles)
        return;
    uint32_t w[B_QUADS];
    for (int i = 0; i < B_QUADS; ++i)
        w[i] = words[tile * B_QUADS + i];

    int32_t acc = 0;
    const int32_t *a = acts + tile * 32;
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 0>(w), a[0], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 1>(w), a[1], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 2>(w), a[2], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 3>(w), a[3], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 4>(w), a[4], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 5>(w), a[5], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 6>(w), a[6], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 7>(w), a[7], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 8>(w), a[8], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 9>(w), a[9], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 10>(w), a[10], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 11>(w), a[11], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 12>(w), a[12], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 13>(w), a[13], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 14>(w), a[14], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 15>(w), a[15], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 16>(w), a[16], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 17>(w), a[17], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 18>(w), a[18], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 19>(w), a[19], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 20>(w), a[20], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 21>(w), a[21], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 22>(w), a[22], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 23>(w), a[23], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 24>(w), a[24], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 25>(w), a[25], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 26>(w), a[26], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 27>(w), a[27], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 28>(w), a[28], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 29>(w), a[29], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 30>(w), a[30], acc);
    acc = pdx::dp4a_s8(pdx::decode_quad_i8x4<B_QUADS, 31>(w), a[31], acc);
    out_dot[tile] = acc;
}

__global__ void k_q6_tile_dot(const uint32_t *words, const int32_t *acts, int32_t *out_quads, int32_t *out_dot, int num_tiles) {
    int tile = blockIdx.x;
    if (tile >= num_tiles)
        return;
    uint32_t w[24];
    for (int i = 0; i < 24; ++i)
        w[i] = words[tile * 24 + i];
    const int32_t *a = acts + tile * 32;
    int32_t *oq = out_quads + tile * 32;
    int32_t acc = 0;
#define Q6_STEP(q)                                                                                                     \
    do {                                                                                                               \
        int32_t pq = pdx::decode_q6_quad<q>(w);                                                                        \
        oq[q] = pq;                                                                                                    \
        acc = pdx::dp4a_s8(pq, a[q], acc);                                                                             \
    } while (0)
    Q6_STEP(0); Q6_STEP(1); Q6_STEP(2); Q6_STEP(3); Q6_STEP(4); Q6_STEP(5); Q6_STEP(6); Q6_STEP(7);
    Q6_STEP(8); Q6_STEP(9); Q6_STEP(10); Q6_STEP(11); Q6_STEP(12); Q6_STEP(13); Q6_STEP(14); Q6_STEP(15);
    Q6_STEP(16); Q6_STEP(17); Q6_STEP(18); Q6_STEP(19); Q6_STEP(20); Q6_STEP(21); Q6_STEP(22); Q6_STEP(23);
    Q6_STEP(24); Q6_STEP(25); Q6_STEP(26); Q6_STEP(27); Q6_STEP(28); Q6_STEP(29); Q6_STEP(30); Q6_STEP(31);
#undef Q6_STEP
    out_dot[tile] = acc;
}

__global__ void k_fwht128_q8(const float *input, int32_t *out_packed, float *out_dx, int count) {
    int vec = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (vec >= count)
        return;
    int lane = threadIdx.x & 31;
    const float4 x = reinterpret_cast<const float4 *>(input)[vec * 32 + lane];
    float v[4] = {x.x, x.y, x.z, x.w};
    int32_t packed = 0;
    float dx = 0.0f;
    pdx::fwht128_q8_warp(v, packed, dx);
    out_packed[vec * 32 + lane] = packed;
    if (lane == 0)
        out_dx[vec] = dx;
}

__global__ void k_epilogue_sweep(const int32_t *acc_i32, const uint16_t *scales, const float *dx,
                                 const float *acc_f32, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = pdx::accumulate_block_epilogue(acc_i32[i], scales[i], dx[i], acc_f32[i]);
}

__global__ void k_fp16_sweep(float *out_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) {
        uint16_t hbits = static_cast<uint16_t>(i);
#if defined(__CUDACC__)
        out_f32[i] = __half2float(__ushort_as_half(hbits));
#else
        union {
            uint16_t u;
            _Float16 f;
        } conv{hbits};
        out_f32[i] = static_cast<float>(conv.f);
#endif
    }
}

__global__ void k_bf16_sweep(const float *in, uint16_t *out_u16, float *out_f32, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint16_t b = pdx::runtime::bits_bf(in[i]);
        out_u16[i] = b;
        out_f32[i] = pdx::runtime::from_bf(b);
    }
}

__global__ void k_rsqrt_sweep(const float *in, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
#if defined(__CUDACC__)
        out[i] = rsqrtf(in[i]);
#else
        out[i] = pdx::runtime::model_rsqrt(in[i]);
#endif
    }
}

__global__ void k_bench_copy_u4(const uint4 *__restrict__ src, uint4 *__restrict__ dst, size_t n_u4) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride)
        dst[i] = src[i];
}

__global__ void k_bench_l2_read_u4(const uint4 *__restrict__ src, uint32_t *__restrict__ sink,
                                   size_t mask_u4, int passes) {
    size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_threads = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    size_t n_u4 = mask_u4 + 1;
    for (int p = 0; p < passes; ++p) {
        size_t base = (size_t(p) * 131072ULL) & mask_u4;
        for (size_t i = tid; i < n_u4; i += total_threads) {
            uint4 v = src[(i + base) & mask_u4];
            acc ^= v.x + v.y + v.z + v.w;
        }
    }
    if (tid == 0 || acc == 0xFFFFFFFFu)
        sink[tid & 255] = acc;
}

__global__ void k_bench_dp4a_occ(int32_t seed_a, int32_t seed_b, int32_t *__restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t a0 = seed_a ^ tid;
    int32_t b0 = seed_b + tid * 0x01010101;
    int32_t acc0 = 1, acc1 = 2, acc2 = 3, acc3 = 4;
    for (int i = 0; i < iters; ++i) {
        int32_t ai = a0 ^ (i * 0x01010101);
        int32_t bi = b0 + (i * 0x03030303);
        acc0 = pdx::dp4a_s8(ai, bi, acc0);
        acc1 = pdx::dp4a_s8(ai ^ 0x11111111, bi, acc1);
        acc2 = pdx::dp4a_s8(ai, bi ^ 0x22222222, acc2);
        acc3 = pdx::dp4a_s8(ai ^ 0x33333333, bi ^ 0x44444444, acc3);
        acc0 = pdx::dp4a_s8(acc1, bi, acc0);
        acc1 = pdx::dp4a_s8(acc2, ai, acc1);
        acc2 = pdx::dp4a_s8(acc3, bi, acc2);
        acc3 = pdx::dp4a_s8(acc0, ai, acc3);
        acc0 = pdx::dp4a_s8(ai, acc1, acc0);
        acc1 = pdx::dp4a_s8(bi, acc2, acc1);
        acc2 = pdx::dp4a_s8(ai, acc3, acc2);
        acc3 = pdx::dp4a_s8(bi, acc0, acc3);
        acc0 = pdx::dp4a_s8(acc2, acc3, acc0);
        acc1 = pdx::dp4a_s8(acc3, acc0, acc1);
        acc2 = pdx::dp4a_s8(acc0, acc1, acc2);
        acc3 = pdx::dp4a_s8(acc1, acc2, acc3);
    }
    if ((tid & 63) == 0)
        out[tid >> 6] = acc0 ^ acc1 ^ acc2 ^ acc3;
}

// ---------------- Host References ----------------

template <int B_QUADS>
int32_t ref_trellis_tile_dot(const uint32_t *w_ptr, const int32_t *a) {
    uint32_t w[B_QUADS];
    for (int i = 0; i < B_QUADS; ++i)
        w[i] = w_ptr[i];
    int32_t acc = 0;
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 0>(w), a[0], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 1>(w), a[1], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 2>(w), a[2], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 3>(w), a[3], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 4>(w), a[4], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 5>(w), a[5], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 6>(w), a[6], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 7>(w), a[7], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 8>(w), a[8], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 9>(w), a[9], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 10>(w), a[10], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 11>(w), a[11], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 12>(w), a[12], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 13>(w), a[13], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 14>(w), a[14], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 15>(w), a[15], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 16>(w), a[16], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 17>(w), a[17], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 18>(w), a[18], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 19>(w), a[19], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 20>(w), a[20], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 21>(w), a[21], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 22>(w), a[22], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 23>(w), a[23], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 24>(w), a[24], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 25>(w), a[25], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 26>(w), a[26], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 27>(w), a[27], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 28>(w), a[28], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 29>(w), a[29], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 30>(w), a[30], acc);
    acc = pdx::ref::dp4a_s8(pdx::ref::decode_quad_i8x4<B_QUADS, 31>(w), a[31], acc);
    return acc;
}

template <int B_QUADS>
void run_rate_check(SplitMix64 &rng, pdx::backend::Stream s, TestResult &res) {
    constexpr int num_tiles = 32;
    std::vector<uint32_t> h_words(num_tiles * B_QUADS);
    std::vector<int32_t> h_acts(num_tiles * 32);
    for (auto &w : h_words)
        w = rng.next_u32();
    for (auto &a : h_acts)
        a = static_cast<int32_t>(rng.next_u32());
    DevBuf<uint32_t> d_words(h_words.size());
    DevBuf<int32_t> d_acts(h_acts.size());
    DevBuf<int32_t> d_dot(num_tiles);
    d_words.upload(h_words.data(), h_words.size());
    d_acts.upload(h_acts.data(), h_acts.size());
    k_trellis_tile_dot<B_QUADS><<<num_tiles, 1, 0, s>>>(d_words.ptr, d_acts.ptr, d_dot.ptr, num_tiles);
    std::vector<int32_t> got(num_tiles);
    d_dot.download(got.data(), num_tiles, s);
    for (int t = 0; t < num_tiles; ++t) {
        int32_t exp = ref_trellis_tile_dot<B_QUADS>(h_words.data() + t * B_QUADS, h_acts.data() + t * 32);
        if (got[t] != exp && !res.first_divergence.has_value) {
            res.first_divergence = {true, "trellis_rate_" + std::to_string(B_QUADS), size_t(t),
                                    hex_u32(uint32_t(exp)), hex_u32(uint32_t(got[t])), 0};
        }
    }
}

void ref_fwht128_q8(const float *in, int32_t *out_packed, float &out_dx) {
    float v[128];
    std::copy_n(in, 128, v);
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                float a = v[base + j];
                float b = v[base + j + stride];
                v[base + j] = a + b;
                v[base + j + stride] = a - b;
            }
        }
    }
    float amax = 0.0f;
    for (float x : v)
        amax = std::fmax(amax, std::fabs(x));
    out_dx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    std::fesetround(FE_TONEAREST);
    for (int lane = 0; lane < 32; ++lane) {
        int32_t q0 = static_cast<int32_t>(std::nearbyintf(v[lane * 4 + 0] * inv_d));
        int32_t q1 = static_cast<int32_t>(std::nearbyintf(v[lane * 4 + 1] * inv_d));
        int32_t q2 = static_cast<int32_t>(std::nearbyintf(v[lane * 4 + 2] * inv_d));
        int32_t q3 = static_cast<int32_t>(std::nearbyintf(v[lane * 4 + 3] * inv_d));
        out_packed[lane] = pdx::ref::pack_i8x4(q0, q1, q2, q3);
    }
}

int32_t ref_super_tile_dot(const uint32_t *tile_words, int rate, const int32_t *tile_acts) {
    if (rate == 24) {
        uint32_t w[24];
        std::copy_n(tile_words, 24, w);
        int32_t acc = 0;
#define REF_Q6(q) acc = pdx::ref::dp4a_s8(pdx::ref::decode_q6_quad<q>(w), tile_acts[q], acc)
        REF_Q6(0); REF_Q6(1); REF_Q6(2); REF_Q6(3); REF_Q6(4); REF_Q6(5); REF_Q6(6); REF_Q6(7);
        REF_Q6(8); REF_Q6(9); REF_Q6(10); REF_Q6(11); REF_Q6(12); REF_Q6(13); REF_Q6(14); REF_Q6(15);
        REF_Q6(16); REF_Q6(17); REF_Q6(18); REF_Q6(19); REF_Q6(20); REF_Q6(21); REF_Q6(22); REF_Q6(23);
        REF_Q6(24); REF_Q6(25); REF_Q6(26); REF_Q6(27); REF_Q6(28); REF_Q6(29); REF_Q6(30); REF_Q6(31);
#undef REF_Q6
        return acc;
    }
    switch (rate) {
    case 10: return ref_trellis_tile_dot<10>(tile_words, tile_acts);
    case 12: return ref_trellis_tile_dot<12>(tile_words, tile_acts);
    case 16: return ref_trellis_tile_dot<16>(tile_words, tile_acts);
    default: throw std::runtime_error("unsupported test rate");
    }
}

// ---------------- 7 Test Fixtures ----------------

TestResult test_1mad_exhaustive(uint64_t seed, int inject_idx, pdx::backend::Stream s) {
    TestResult res{"1mad_exhaustive_65536", false, "", {}};
    SplitMix64 rng(seed ^ 0x1111ULL);
    std::vector<int32_t> h_acts(16384);
    for (auto &a : h_acts)
        a = static_cast<int32_t>(rng.next_u32());
    DevBuf<int32_t> d_acts(h_acts.size()), d_i8(65536), d_pack(16384), d_dot(16384);
    d_acts.upload(h_acts.data(), h_acts.size());
    k_1mad_exhaustive<<<(65536 + 255) / 256, 256, 0, s>>>(d_i8.ptr, d_pack.ptr, d_dot.ptr, d_acts.ptr, inject_idx);
    std::vector<int32_t> g_i8(65536), g_pack(16384), g_dot(16384);
    d_i8.download(g_i8.data(), 65536, s);
    d_pack.download(g_pack.data(), 16384, s);
    d_dot.download(g_dot.data(), 16384, s);

    for (uint32_t state = 0; state < 65536; ++state) {
        int32_t exp = pdx::ref::decode_1mad_i8(state);
        if (g_i8[state] != exp) {
            res.first_divergence = {true, "decode_1mad_i8", state, hex_u32(uint32_t(exp)), hex_u32(uint32_t(g_i8[state])), 0};
            res.detail = "1MAD state mismatch";
            return res;
        }
    }
    for (uint32_t q = 0; q < 16384; ++q) {
        uint32_t base = q * 4;
        int32_t exp_p = pdx::ref::pack_i8x4(pdx::ref::decode_1mad_i8(base + 0), pdx::ref::decode_1mad_i8(base + 1),
                                            pdx::ref::decode_1mad_i8(base + 2), pdx::ref::decode_1mad_i8(base + 3));
        int32_t exp_d = pdx::ref::dp4a_s8(exp_p, h_acts[q], 17);
        if (g_pack[q] != exp_p) {
            res.first_divergence = {true, "pack_i8x4", q, hex_u32(uint32_t(exp_p)), hex_u32(uint32_t(g_pack[q])), 0};
            res.detail = "pack_i8x4 mismatch";
            return res;
        }
        if (g_dot[q] != exp_d) {
            res.first_divergence = {true, "dp4a_s8", q, hex_u32(uint32_t(exp_d)), hex_u32(uint32_t(g_dot[q])), 0};
            res.detail = "dp4a_s8 mismatch";
            return res;
        }
    }
    run_rate_check<8>(rng, s, res);
    run_rate_check<9>(rng, s, res);
    run_rate_check<10>(rng, s, res);
    run_rate_check<11>(rng, s, res);
    run_rate_check<12>(rng, s, res);
    run_rate_check<13>(rng, s, res);
    run_rate_check<14>(rng, s, res);
    run_rate_check<15>(rng, s, res);
    run_rate_check<16>(rng, s, res);
    if (res.first_divergence.has_value) {
        res.detail = "trellis super-tile mismatch";
        return res;
    }
    res.passed = true;
    res.detail = "65536 1MAD states + 9 trellis rates (8..16) 0-bit parity";
    return res;
}

TestResult test_q6_unpack_and_dot(uint64_t seed, pdx::backend::Stream s) {
    TestResult res{"q6_unpack_and_dot", false, "", {}};
    SplitMix64 rng(seed ^ 0x2222ULL);
    constexpr int num_tiles = 256;
    std::vector<uint32_t> h_words(num_tiles * 24);
    std::vector<int32_t> h_acts(num_tiles * 32);
    for (auto &w : h_words) w = rng.next_u32();
    for (auto &a : h_acts) a = static_cast<int32_t>(rng.next_u32());

    DevBuf<uint32_t> d_words(h_words.size());
    DevBuf<int32_t> d_acts(h_acts.size()), d_quads(num_tiles * 32), d_dot(num_tiles);
    d_words.upload(h_words.data(), h_words.size());
    d_acts.upload(h_acts.data(), h_acts.size());
    k_q6_tile_dot<<<num_tiles, 1, 0, s>>>(d_words.ptr, d_acts.ptr, d_quads.ptr, d_dot.ptr, num_tiles);
    std::vector<int32_t> g_quads(num_tiles * 32), g_dot(num_tiles);
    d_quads.download(g_quads.data(), g_quads.size(), s);
    d_dot.download(g_dot.data(), g_dot.size(), s);

    for (int t = 0; t < num_tiles; ++t) {
        uint32_t w[24];
        std::copy_n(h_words.data() + t * 24, 24, w);
        int32_t acc = 0;
        for (int q = 0; q < 32; ++q) {
            int32_t exp_q = 0;
            switch (q) {
            case 0: exp_q = pdx::ref::decode_q6_quad<0>(w); break;
            case 1: exp_q = pdx::ref::decode_q6_quad<1>(w); break;
            case 2: exp_q = pdx::ref::decode_q6_quad<2>(w); break;
            case 3: exp_q = pdx::ref::decode_q6_quad<3>(w); break;
            case 4: exp_q = pdx::ref::decode_q6_quad<4>(w); break;
            case 5: exp_q = pdx::ref::decode_q6_quad<5>(w); break;
            case 6: exp_q = pdx::ref::decode_q6_quad<6>(w); break;
            case 7: exp_q = pdx::ref::decode_q6_quad<7>(w); break;
            case 8: exp_q = pdx::ref::decode_q6_quad<8>(w); break;
            case 9: exp_q = pdx::ref::decode_q6_quad<9>(w); break;
            case 10: exp_q = pdx::ref::decode_q6_quad<10>(w); break;
            case 11: exp_q = pdx::ref::decode_q6_quad<11>(w); break;
            case 12: exp_q = pdx::ref::decode_q6_quad<12>(w); break;
            case 13: exp_q = pdx::ref::decode_q6_quad<13>(w); break;
            case 14: exp_q = pdx::ref::decode_q6_quad<14>(w); break;
            case 15: exp_q = pdx::ref::decode_q6_quad<15>(w); break;
            case 16: exp_q = pdx::ref::decode_q6_quad<16>(w); break;
            case 17: exp_q = pdx::ref::decode_q6_quad<17>(w); break;
            case 18: exp_q = pdx::ref::decode_q6_quad<18>(w); break;
            case 19: exp_q = pdx::ref::decode_q6_quad<19>(w); break;
            case 20: exp_q = pdx::ref::decode_q6_quad<20>(w); break;
            case 21: exp_q = pdx::ref::decode_q6_quad<21>(w); break;
            case 22: exp_q = pdx::ref::decode_q6_quad<22>(w); break;
            case 23: exp_q = pdx::ref::decode_q6_quad<23>(w); break;
            case 24: exp_q = pdx::ref::decode_q6_quad<24>(w); break;
            case 25: exp_q = pdx::ref::decode_q6_quad<25>(w); break;
            case 26: exp_q = pdx::ref::decode_q6_quad<26>(w); break;
            case 27: exp_q = pdx::ref::decode_q6_quad<27>(w); break;
            case 28: exp_q = pdx::ref::decode_q6_quad<28>(w); break;
            case 29: exp_q = pdx::ref::decode_q6_quad<29>(w); break;
            case 30: exp_q = pdx::ref::decode_q6_quad<30>(w); break;
            case 31: exp_q = pdx::ref::decode_q6_quad<31>(w); break;
            }
            if (g_quads[t * 32 + q] != exp_q) {
                res.first_divergence = {true, "decode_q6_quad", size_t(t * 32 + q),
                                        hex_u32(uint32_t(exp_q)), hex_u32(uint32_t(g_quads[t * 32 + q])), 0};
                res.detail = "Q6 quad mismatch";
                return res;
            }
            acc = pdx::ref::dp4a_s8(exp_q, h_acts[t * 32 + q], acc);
        }
        if (g_dot[t] != acc) {
            res.first_divergence = {true, "q6_dot", size_t(t), hex_u32(uint32_t(acc)), hex_u32(uint32_t(g_dot[t])), 0};
            res.detail = "Q6 dot mismatch";
            return res;
        }
    }
    res.passed = true;
    res.detail = "256 Q6 tiles (32,768 weights) 0-bit parity";
    return res;
}

TestResult test_folded_q8_and_linear_proj(uint64_t seed, const pdx::backend::OpDispatchTable &ops, pdx::backend::Stream s) {
    TestResult res{"folded_q8_and_linear_proj", false, "", {}};
    SplitMix64 rng(seed ^ 0x3333ULL);

    // 1. FWHT-128 + Q8 warp prologue
    constexpr int num_vecs = 128;
    std::vector<float> h_in(num_vecs * 128);
    for (auto &v : h_in) v = rng.next_unit_signed() * 8.0f;
    DevBuf<float> d_in(h_in.size()), d_dx(num_vecs);
    DevBuf<int32_t> d_packed(num_vecs * 32);
    d_in.upload(h_in.data(), h_in.size());
    k_fwht128_q8<<<(num_vecs + 3) / 4, 128, 0, s>>>(d_in.ptr, d_packed.ptr, d_dx.ptr, num_vecs);
    std::vector<int32_t> g_packed(num_vecs * 32);
    std::vector<float> g_dx(num_vecs);
    d_packed.download(g_packed.data(), g_packed.size(), s);
    d_dx.download(g_dx.data(), g_dx.size(), s);

    for (int v = 0; v < num_vecs; ++v) {
        int32_t exp_p[32];
        float exp_dx = 0.0f;
        ref_fwht128_q8(h_in.data() + v * 128, exp_p, exp_dx);
        if (std::bit_cast<uint32_t>(g_dx[v]) != std::bit_cast<uint32_t>(exp_dx)) {
            res.first_divergence = {true, "fwht128_q8_dx", size_t(v), hex_f32(exp_dx), hex_f32(g_dx[v]),
                                    f32_ulp_diff(exp_dx, g_dx[v])};
            res.detail = "FWHT Q8 scale mismatch";
            return res;
        }
        for (int l = 0; l < 32; ++l) {
            if (g_packed[v * 32 + l] != exp_p[l]) {
                res.first_divergence = {true, "fwht128_q8_code", size_t(v * 32 + l),
                                        hex_u32(uint32_t(exp_p[l])), hex_u32(uint32_t(g_packed[v * 32 + l])), 0};
                res.detail = "FWHT Q8 packed code mismatch";
                return res;
            }
        }
    }

    // 2. Epilogue sweep
    constexpr int n_epi = 4096;
    std::vector<int32_t> h_ai(n_epi);
    std::vector<uint16_t> h_sc(n_epi);
    std::vector<float> h_dx2(n_epi), h_af(n_epi), g_epi(n_epi);
    for (int i = 0; i < n_epi; ++i) {
        h_ai[i] = static_cast<int32_t>(rng.next_u32() % 40001u) - 20000;
        h_sc[i] = f32_to_fp16_bits(rng.next_unit_signed() * 0.5f);
        h_dx2[i] = rng.next_unit_signed() * 0.25f;
        h_af[i] = rng.next_unit_signed() * 4.0f;
    }
    DevBuf<int32_t> d_ai(n_epi);
    DevBuf<uint16_t> d_sc(n_epi);
    DevBuf<float> d_dx2(n_epi), d_af(n_epi), d_epi(n_epi);
    d_ai.upload(h_ai.data(), n_epi);
    d_sc.upload(h_sc.data(), n_epi);
    d_dx2.upload(h_dx2.data(), n_epi);
    d_af.upload(h_af.data(), n_epi);
    k_epilogue_sweep<<<(n_epi + 255) / 256, 256, 0, s>>>(d_ai.ptr, d_sc.ptr, d_dx2.ptr, d_af.ptr, d_epi.ptr, n_epi);
    d_epi.download(g_epi.data(), n_epi, s);
    for (int i = 0; i < n_epi; ++i) {
        float exp = pdx::ref::accumulate_block_epilogue(h_ai[i], h_sc[i], h_dx2[i], h_af[i]);
        if (std::bit_cast<uint32_t>(g_epi[i]) != std::bit_cast<uint32_t>(exp)) {
            res.first_divergence = {true, "accumulate_block_epilogue", size_t(i),
                                    hex_f32(exp), hex_f32(g_epi[i]), f32_ulp_diff(exp, g_epi[i])};
            res.detail = "epilogue FP32 bit mismatch";
            return res;
        }
    }

    // 3. Linear projections (split=1) across M in {1, 4, 8} and rates in {10, 12, 16, 24}
    constexpr int rows = 128, blocks = 4;
    for (int rate : {10, 12, 16, 24}) {
        const int row_tiles = rows / 32;
        const int total_tiles = blocks * row_tiles;
        std::vector<uint32_t> h_w(total_tiles * rate * 32);
        std::vector<uint16_t> h_wsc(total_tiles * 32);
        for (auto &w : h_w) w = rng.next_u32();
        for (auto &sc : h_wsc) sc = f32_to_fp16_bits(rng.next_unit_signed() * 0.25f);
        DevBuf<uint32_t> d_w(h_w.size());
        DevBuf<uint16_t> d_wsc(h_wsc.size());
        d_w.upload(h_w.data(), h_w.size());
        d_wsc.upload(h_wsc.data(), h_wsc.size());

        for (int m : {1, 4, 8}) {
            std::vector<int32_t> h_x(m * blocks * 32);
            std::vector<float> h_xdx(m * blocks);
            for (auto &x : h_x) x = static_cast<int32_t>(rng.next_u32());
            for (auto &d : h_xdx) d = rng.next_unit_signed() * 0.5f;

            DevBuf<int32_t> d_x(h_x.size());
            DevBuf<float> d_xdx(h_xdx.size()), d_out(m * rows, true);
            d_x.upload(h_x.data(), h_x.size());
            d_xdx.upload(h_xdx.data(), h_xdx.size());

            pdx::Projection proj{};
            proj.section[0] = {d_w.ptr, d_wsc.ptr, rows, rate};
            proj.sections = 1;
            proj.rows = rows;
            proj.blocks = blocks;
            proj.split = 1;
            proj.x = d_x.ptr;
            proj.dx = d_xdx.ptr;
            proj.output = d_out.ptr;
            pdx::Geometry grid{};
            PDX_CHECK(ops.configure_projection(proj, m, grid));
            PDX_CHECK(ops.launch_prepared(proj, m, grid, s));
            std::vector<float> g_out(m * rows);
            d_out.download(g_out.data(), g_out.size(), s);

            // Host reference matches physical [kb, row_tile, lane] accumulation order
            for (int t = 0; t < m; ++t) {
                for (int r = 0; r < rows; ++r) {
                    int rt = r / 32;
                    int lane = r % 32;
                    float acc = 0.0f;
                    for (int kb = 0; kb < blocks; ++kb) {
                        int tile_idx = kb * row_tiles + rt;
                        uint32_t lane_words[24]{};
                        for (int wi = 0; wi < rate; ++wi)
                            lane_words[wi] = h_w[tile_idx * rate * 32 + wi * 32 + lane];
                        const int32_t *x_blk = h_x.data() + (t * blocks + kb) * 32;
                        int32_t dot = ref_super_tile_dot(lane_words, rate, x_blk);
                        uint16_t sw = h_wsc[tile_idx * 32 + lane];
                        float dx_val = h_xdx[t * blocks + kb];
                        acc = pdx::ref::accumulate_block_epilogue(dot, sw, dx_val, acc);
                    }
                    float got = g_out[t * rows + r];
                    if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(acc)) {
                        res.first_divergence = {
                            true, "linear_proj_r" + std::to_string(rate) + "_m" + std::to_string(m),
                            size_t(t * rows + r), hex_f32(acc), hex_f32(got), f32_ulp_diff(acc, got)};
                        res.detail = "linear projection 0-ULP mismatch";
                        return res;
                    }
                }
            }
        }
    }
    {
        constexpr int rows = 64, blocks = 4, rate = 13, row_tiles = rows / 32;
        std::vector<uint32_t> h_w(blocks * row_tiles * rate * 32);
        std::vector<uint16_t> h_wsc(blocks * row_tiles * 32);
        std::vector<int32_t> h_x(blocks * 32);
        std::vector<float> h_xdx(blocks);
        for (auto &w : h_w) w = rng.next_u32();
        for (auto &sc : h_wsc) sc = f32_to_fp16_bits(0.01f + std::fabs(rng.next_unit_signed()) * 0.1f);
        for (auto &x : h_x) x = static_cast<int32_t>(rng.next_u32());
        for (auto &d : h_xdx) d = rng.next_unit_signed() * 0.5f;
        DevBuf<uint32_t> d_w(h_w.size());
        DevBuf<uint16_t> d_wsc(h_wsc.size());
        DevBuf<int32_t> d_x(h_x.size());
        DevBuf<float> d_xdx(h_xdx.size()), d_out(rows, true);
        d_w.upload(h_w.data(), h_w.size());
        d_wsc.upload(h_wsc.data(), h_wsc.size());
        d_x.upload(h_x.data(), h_x.size());
        d_xdx.upload(h_xdx.data(), h_xdx.size());
        std::vector<float> base_out(rows);
        for (int pol = 0; pol < 4; ++pol) {
            d_out.zero(s);
            pdx::Projection proj{};
            proj.section[0] = {d_w.ptr, d_wsc.ptr, rows, rate};
            proj.sections = 1;
            proj.rows = rows;
            proj.blocks = blocks;
            proj.split = 1;
            proj.x = d_x.ptr;
            proj.dx = d_xdx.ptr;
            proj.output = d_out.ptr;
            proj.cache_policy = pol;
            pdx::Geometry grid{};
            PDX_CHECK(ops.configure_projection(proj, 1, grid));
            PDX_CHECK(ops.launch_prepared(proj, 1, grid, s));
            std::vector<float> got(rows);
            d_out.download(got.data(), rows, s);
            if (pol == 0) {
                base_out = got;
            } else {
                for (int r = 0; r < rows; ++r) {
                    if (std::bit_cast<uint32_t>(got[r]) != std::bit_cast<uint32_t>(base_out[r])) {
                        res.first_divergence = {true, "cache_policy_" + std::to_string(pol), size_t(r),
                                                hex_f32(base_out[r]), hex_f32(got[r]), f32_ulp_diff(base_out[r], got[r])};
                        res.detail = "weight cache_policy diverged from temporal";
                        return res;
                    }
                }
            }
        }
    }
    res.passed = true;
    res.detail = "FWHT-128 Q8, epilogue (4096), split=1 linear projections (M=1,4,8 x R=10,12,16,24), and 4 cache policies 0-ULP";
    return res;
}

TestResult test_v2_kv_quant_rings(uint64_t seed, pdx::backend::Stream s) {
    TestResult res{"v2_kv_quant_rings_and_rollback", false, "", {}};
    SplitMix64 rng(seed ^ 0x5156ULL);

    constexpr int RING = 16, PREF = 21, TENT = 5, ACCEPT = 3, SPLITS = 4;
    std::vector<float> h_raw((PREF + TENT) * 9216);
    for (auto &x : h_raw) x = rng.next_unit_signed() * 0.65f;
    std::vector<uint16_t> h_qn(256, 0), h_kn(256, 0), h_ikn(128, 0);
    std::vector<float> h_diag(4096, 1.0f);
    DevBuf<float> d_raw(h_raw.size()), d_diag(4096);
    DevBuf<uint16_t> d_qn(256), d_kn(256), d_ikn(128);
    d_raw.upload(h_raw.data(), h_raw.size());
    d_diag.upload(h_diag.data(), 4096);
    d_qn.upload(h_qn.data(), 256);
    d_kn.upload(h_kn.data(), 256);
    d_ikn.upload(h_ikn.data(), 128);

    std::vector<float> fp16_ref_dx;
    for (int bits : {16, 8, 4}) {
        const int rb = int(pdx::qsa_kv_row_bytes(bits));
        DevBuf<uint8_t> d_rk(RING * rb, true), d_rv(RING * rb, true);
        DevBuf<uint8_t> d_tk(9 * rb, true), d_tv(9 * rb, true);
        DevBuf<uint16_t> d_kpool((RING / 4) * 128, true), d_kp_tent(6 * 128, true);
        DevBuf<float> d_kraw(16 * 128, true), d_ktent(9 * 128, true);
        DevBuf<float> d_qout((PREF + TENT) * 4096, true), d_qidx(PREF * 512, true);
        DevBuf<float> d_pm(16 * SPLITS), d_pl(16 * SPLITS), d_po(16 * SPLITS * 256);
        DevBuf<int> d_sc(1), d_sk(2064, true), d_oq8(32 * 32, true);
        DevBuf<float> d_odx(32, true);

        pdx::v2::V2QsaLayerState qs{d_rk.ptr, d_rv.ptr, d_tk.ptr, d_tv.ptr, d_kpool.ptr,
                                    d_kraw.ptr, d_ktent.ptr, d_ikn.ptr, rb, RING};
        constexpr int MTP_RING = 8;
        DevBuf<uint8_t> d_mtp_rk(MTP_RING * rb, true), d_mtp_rv(MTP_RING * rb, true);
        DevBuf<uint16_t> d_mtp_kpool((MTP_RING / 4) * 128, true);
        DevBuf<float> d_mtp_kraw(16 * 128, true);
        pdx::v2::V2QsaLayerState mtp_qs{d_mtp_rk.ptr, d_mtp_rv.ptr, d_tk.ptr, d_tv.ptr, d_mtp_kpool.ptr,
                                        d_mtp_kraw.ptr, d_ktent.ptr, d_ikn.ptr, rb, MTP_RING};
        pdx::v2::V2QsaLayerState h_pair[2]{qs, mtp_qs};
        DevBuf<pdx::v2::V2QsaLayerState> d_qs(2);
        d_qs.upload(h_pair, 2);

        int32_t h_cur_words[16]{};
        DevBuf<int32_t> d_cur_words(16, true);
        auto *d_cur = reinterpret_cast<pdx::Cursor *>(d_cur_words.ptr);

        auto launch_prep = [&](const float *raw_p, int fixed_pos, float *qo, int m, int tslot, bool direct) {
            if (bits == 16)
                pdx::v2::v2_qsa_prepare_heads_k<16><<<dim3(20, m), 256, 0, s>>>(raw_p, d_qn.ptr, d_kn.ptr, d_cur, fixed_pos, 0, qs, qo, m, tslot, direct, RING);
            else if (bits == 4)
                pdx::v2::v2_qsa_prepare_heads_k<4><<<dim3(20, m), 256, 0, s>>>(raw_p, d_qn.ptr, d_kn.ptr, d_cur, fixed_pos, 0, qs, qo, m, tslot, direct, RING);
            else
                pdx::v2::v2_qsa_prepare_heads_k<8><<<dim3(20, m), 256, 0, s>>>(raw_p, d_qn.ptr, d_kn.ptr, d_cur, fixed_pos, 0, qs, qo, m, tslot, direct, RING);
        };

        // 1. Direct prefill across ring wraparound (PREF = 21 > RING = 16, partial block 21 % 4 = 1)
        // using stream-ordered launches of at most RING tokens to prevent intra-grid slot write races.
        for (int p0 = 0; p0 < PREF; p0 += RING) {
            int cm = std::min(RING, PREF - p0);
            launch_prep(d_raw.ptr + p0 * 9216, p0, d_qout.ptr + p0 * 4096, cm, 0, true);
            pdx::v2::v2_qsa_idx_q_k<true><<<dim3(5 + 7, cm), 128, 0, s>>>(
                d_raw.ptr + p0 * 9216, d_ikn.ptr, qs, d_kp_tent.ptr, d_cur, p0, 0, d_qidx.ptr + p0 * 512, cm, 0, true, RING);
            pdx::v2::v2_qsa_idx_k_ring_update_k<<<16, 128, 0, s>>>(d_raw.ptr + p0 * 9216, qs, d_cur, p0, 0, cm);
        }

        // Snapshot ring slots that would be touched by rejected slots ACCEPT..TENT-1.
        std::vector<uint8_t> ring_before(RING * rb);
        d_rk.download(ring_before.data(), RING * rb, s);

        // 2. Tentative decode of TENT=5 tokens at pos=PREF, accepting only ACCEPT=3 (verifying rollback of 3..4
        // on both full target RING=16 and bounded MTP_RING=8 at pos=PREF-1).
        h_cur_words[0] = PREF;
        h_cur_words[1] = ACCEPT;
        d_cur_words.upload(h_cur_words, 16);
        launch_prep(d_raw.ptr + PREF * 9216, -1, d_qout.ptr + PREF * 4096, TENT, 0, false);
        pdx::v2::v2_qsa_commit_kv_k<true><<<2, 256, 0, s>>>(d_qs.ptr, 2, d_cur, RING, 1);

        std::vector<uint8_t> ring_after(RING * rb), mtp_after(MTP_RING * rb), tent_k(TENT * rb);
        d_rk.download(ring_after.data(), RING * rb, s);
        d_mtp_rk.download(mtp_after.data(), MTP_RING * rb, s);
        d_tk.download(tent_k.data(), TENT * rb, s);
        for (int rej = ACCEPT; rej < TENT; ++rej) {
            int slot = (PREF + rej) % RING;
            if (std::memcmp(ring_before.data() + slot * rb, ring_after.data() + slot * rb, rb) != 0) {
                res.detail = "rejected tentative KV slot mutated ring on bits=" + std::to_string(bits);
                return res;
            }
            int mslot = (PREF - 1 + rej) % MTP_RING;
            for (int b = 0; b < rb; ++b) {
                if (mtp_after[mslot * rb + b] != 0) {
                    res.detail = "rejected tentative KV slot mutated bounded MTP ring on bits=" + std::to_string(bits);
                    return res;
                }
            }
        }
        for (int acc = 0; acc < ACCEPT; ++acc) {
            int mslot = (PREF - 1 + acc) % MTP_RING;
            if (std::memcmp(mtp_after.data() + mslot * rb, tent_k.data() + acc * rb, rb) != 0) {
                res.detail = "accepted tentative KV slot missing in bounded MTP ring on bits=" + std::to_string(bits);
                return res;
            }
        }

        // 3. Attention query at new committed position PREF + ACCEPT - 1 over wrapped ring.
        h_cur_words[0] = PREF + ACCEPT - 1;
        h_cur_words[1] = 1;
        d_cur_words.upload(h_cur_words, 16);
        int neg_vis = -RING;
        d_sc.upload(&neg_vis, 1);
        const float *q_cur = d_qout.ptr + (PREF + ACCEPT - 1) * 4096;
        if (bits == 16)
            pdx::v2::v2_qsa_attn_split_fast_k<16><<<dim3(2, 1, SPLITS), 256, 0, s>>>(q_cur, qs, d_sc.ptr, d_sk.ptr, d_cur, PREF + ACCEPT - 1, 0, d_pm.ptr, d_pl.ptr, d_po.ptr, 1, 0, RING, 2064, SPLITS, true);
        else if (bits == 4)
            pdx::v2::v2_qsa_attn_split_fast_k<4><<<dim3(2, 1, SPLITS), 256, 0, s>>>(q_cur, qs, d_sc.ptr, d_sk.ptr, d_cur, PREF + ACCEPT - 1, 0, d_pm.ptr, d_pl.ptr, d_po.ptr, 1, 0, RING, 2064, SPLITS, true);
        else
            pdx::v2::v2_qsa_attn_split_fast_k<8><<<dim3(2, 1, SPLITS), 256, 0, s>>>(q_cur, qs, d_sc.ptr, d_sk.ptr, d_cur, PREF + ACCEPT - 1, 0, d_pm.ptr, d_pl.ptr, d_po.ptr, 1, 0, RING, 2064, SPLITS, true);
        pdx::v2::v2_qsa_attn_reduce_fwht_k<<<dim3(8, 1), 128, 0, s>>>(
            d_pm.ptr, d_pl.ptr, d_po.ptr, d_raw.ptr + (PREF + ACCEPT - 1) * 9216, d_diag.ptr, d_oq8.ptr, d_odx.ptr, 1, SPLITS);

        std::vector<float> got_dx(32);
        d_odx.download(got_dx.data(), 32, s);
        if (bits == 16) {
            fp16_ref_dx = got_dx;
        } else {
            float tol = (bits == 8) ? 0.03f : 0.20f;
            for (int b = 0; b < 32; ++b) {
                if (!std::isfinite(got_dx[b]) || std::fabs(got_dx[b] - fp16_ref_dx[b]) > tol * (std::fabs(fp16_ref_dx[b]) + 1e-2f)) {
                    res.first_divergence = {true, "kv_bits_" + std::to_string(bits), size_t(b),
                                            hex_f32(fp16_ref_dx[b]), hex_f32(got_dx[b]), f32_ulp_diff(fp16_ref_dx[b], got_dx[b])};
                    res.detail = "KV quant attention diverged beyond tolerance";
                    return res;
                }
            }
        }
    }
    res.passed = true;
    res.detail = "QSA FP16/Q8/Q4 (1024/544/288 B) ring wraparound, partial blocks, rollback, and split-K parity";
    return res;
}

TestResult test_bf16_fp16_rsqrt_sweep(uint64_t seed, pdx::backend::Stream s) {
    TestResult res{"bf16_fp16_rsqrt_ulp_sweep", false, "", {}};
    SplitMix64 rng(seed ^ 0x4444ULL);

    // 1. Exhaustive 65,536 FP16 -> FP32
    DevBuf<float> d_fp16_f32(65536);
    k_fp16_sweep<<<65536 / 256, 256, 0, s>>>(d_fp16_f32.ptr);
    std::vector<float> g_fp16(65536);
    d_fp16_f32.download(g_fp16.data(), 65536, s);
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0)
            continue; // skip NaN payload bit variations
        float exp = pdx::ref::fp16_to_f32(static_cast<uint16_t>(h));
        if (std::bit_cast<uint32_t>(g_fp16[h]) != std::bit_cast<uint32_t>(exp)) {
            res.first_divergence = {true, "fp16_to_f32", h, hex_f32(exp), hex_f32(g_fp16[h]),
                                    f32_ulp_diff(exp, g_fp16[h])};
            res.detail = "FP16->FP32 bit mismatch";
            return res;
        }
    }

    // 2. 65,536 BF16 round-trip
    constexpr int n_bf = 65536;
    std::vector<float> h_bf_in(n_bf), g_bf_f32(n_bf);
    std::vector<uint16_t> g_bf_u16(n_bf);
    for (int i = 0; i < n_bf; ++i)
        h_bf_in[i] = rng.next_unit_signed() * 100.0f;
    DevBuf<float> d_bf_in(n_bf), d_bf_f32(n_bf);
    DevBuf<uint16_t> d_bf_u16(n_bf);
    d_bf_in.upload(h_bf_in.data(), n_bf);
    k_bf16_sweep<<<n_bf / 256, 256, 0, s>>>(d_bf_in.ptr, d_bf_u16.ptr, d_bf_f32.ptr, n_bf);
    d_bf_u16.download(g_bf_u16.data(), n_bf, s);
    d_bf_f32.download(g_bf_f32.data(), n_bf, s);
    for (int i = 0; i < n_bf; ++i) {
        uint16_t exp_u = f32_to_bf16_ref(h_bf_in[i]);
        float exp_f = bf16_to_f32_ref(exp_u);
        if (g_bf_u16[i] != exp_u) {
            res.first_divergence = {true, "bits_bf", size_t(i), hex_u32(exp_u), hex_u32(g_bf_u16[i]), 0};
            res.detail = "BF16 rounding mismatch";
            return res;
        }
        if (std::bit_cast<uint32_t>(g_bf_f32[i]) != std::bit_cast<uint32_t>(exp_f)) {
            res.first_divergence = {true, "from_bf", size_t(i), hex_f32(exp_f), hex_f32(g_bf_f32[i]), 0};
            res.detail = "BF16->FP32 mismatch";
            return res;
        }
    }

    // 3. 16,384-value rsqrt ULP sweep across [2^-30, 2^30]
    constexpr int n_rsq = 16384;
    std::vector<float> h_rsq_in(n_rsq), g_rsq_out(n_rsq);
    for (int i = 0; i < n_rsq; ++i) {
        double u = double(rng.next_u64() >> 11) * 0x1p-53;
        double e = -30.0 + 60.0 * u;
        h_rsq_in[i] = static_cast<float>(std::exp2(e));
    }
    DevBuf<float> d_rsq_in(n_rsq), d_rsq_out(n_rsq);
    d_rsq_in.upload(h_rsq_in.data(), n_rsq);
    k_rsqrt_sweep<<<n_rsq / 256, 256, 0, s>>>(d_rsq_in.ptr, d_rsq_out.ptr, n_rsq);
    d_rsq_out.download(g_rsq_out.data(), n_rsq, s);

    uint32_t max_ulp = 0;
    for (int i = 0; i < n_rsq; ++i) {
        float exact = static_cast<float>(1.0 / std::sqrt(static_cast<double>(h_rsq_in[i])));
        uint32_t ulp = f32_ulp_diff(g_rsq_out[i], exact);
        max_ulp = std::max(max_ulp, ulp);
        if (ulp > 2) {
            res.first_divergence = {true, "rsqrt_ulp", size_t(i), hex_f32(exact), hex_f32(g_rsq_out[i]), ulp};
            res.detail = "rsqrt ULP > 2";
            return res;
        }
    }
    res.passed = true;
    res.detail = "65536 FP16 + 65536 BF16 0-bit exact; 16384 rsqrt max_ulp=" + std::to_string(max_ulp);
    return res;
}

TestResult test_gdn_state_update_and_rollback(uint64_t seed, const pdx::backend::OpDispatchTable &ops,
                                              pdx::backend::Stream s) {
    TestResult res{"gdn_state_update_and_rollback", false, "", {}};
    SplitMix64 rng(seed ^ 0x5555ULL);
    constexpr int L_G = pdx::runtime::shape::linear_layers; // 24
    constexpr int H_D = pdx::runtime::shape::hidden;        // 4096
    constexpr int VH = pdx::runtime::shape::value_heads;    // 32
    constexpr int QKVZ = pdx::runtime::shape::qkvz;         // 12288
    constexpr size_t ss = VH * 128 * 128;                   // 524288
    constexpr size_t cs = 3 * (2 * 16 * 128 + VH * 128);    // 24576

    DevBuf<uint16_t> d_states(size_t(9) * L_G * ss, true);
    DevBuf<uint16_t> d_conv(size_t(9) * L_G * cs, true);
    DevBuf<uint16_t> d_extra_s(size_t(L_G) * ss, true);
    DevBuf<uint16_t> d_extra_c(size_t(L_G) * cs, true);

    DevBuf<uint16_t> d_conv_w(8192 * 4), d_a(VH * H_D), d_b(VH * H_D), d_bias(VH);
    DevBuf<float> d_alog(VH), d_gain(128);

    std::vector<uint16_t> h_init_s(ss), h_init_c(cs), h_cw(8192 * 4), h_a(VH * H_D), h_b(VH * H_D), h_bias(VH);
    std::vector<float> h_alog(VH), h_gain(128);
    for (auto &x : h_init_s) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.25f);
    for (auto &x : h_init_c) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.25f);
    for (auto &x : h_cw) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.25f);
    for (auto &x : h_a) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.05f);
    for (auto &x : h_b) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.05f);
    for (auto &x : h_bias) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.1f);
    for (auto &x : h_alog) x = -0.5f + rng.next_unit_signed() * 0.25f;
    for (auto &x : h_gain) x = 1.0f + rng.next_unit_signed() * 0.1f;

    d_conv_w.upload(h_cw.data(), h_cw.size());
    d_a.upload(h_a.data(), h_a.size());
    d_b.upload(h_b.data(), h_b.size());
    d_bias.upload(h_bias.data(), h_bias.size());
    d_alog.upload(h_alog.data(), h_alog.size());
    d_gain.upload(h_gain.data(), h_gain.size());

    std::vector<float> h_norm(9 * H_D), h_raw(9 * QKVZ);
    for (auto &x : h_norm) x = rng.next_unit_signed() * 0.5f;
    for (auto &x : h_raw) x = rng.next_unit_signed() * 0.5f;

    DevBuf<float> d_norm(9 * H_D), d_raw(9 * QKVZ), d_out(9 * 4096);
    DevBuf<float2> d_ab(9 * VH);
    DevBuf<pdx::Cursor> d_cur(1, true);
    DevBuf<pdx::Verdict> d_vote(1, true);
    DevBuf<int> d_draft(9), d_target(9);

    pdx::runtime::Gdn g{d_states.ptr, d_conv.ptr, d_extra_s.ptr, d_extra_c.ptr,
                        d_conv_w.ptr, d_a.ptr, d_b.ptr, d_bias.ptr, d_alog.ptr, d_gain.ptr,
                        0, H_D, pdx::runtime::shape::key_heads, VH, L_G};

    std::vector<uint16_t> ref_s(ss), ref_c(cs), spec_s(ss), spec_c(cs);
    for (int count : {1, 3, 5, 9}) {
        // Reset committed slot 0
        d_states.zero(s);
        d_conv.zero(s);
        d_states.upload(h_init_s.data(), ss);
        d_conv.upload(h_init_c.data(), cs);

        // 1. Sequential greedy reference: count steps of m=1
        d_norm.upload(h_norm.data(), 9 * H_D);
        d_raw.upload(h_raw.data(), 9 * QKVZ);
        ops.fixed_count(d_cur.ptr, 1, s);
        for (int step = 0; step < count; ++step) {
            ops.gdn_gates(g, d_norm.ptr + step * H_D, d_ab.ptr, 1, s);
            ops.gdn_verify_9b(g, d_raw.ptr + step * QKVZ, d_ab.ptr, d_out.ptr, 1, s);
            ops.select_gdn_state(d_states.ptr, d_extra_s.ptr, int(ss), L_G, d_cur.ptr, L_G, s);
            ops.select_gdn_state(d_conv.ptr, d_extra_c.ptr, int(cs), L_G, d_cur.ptr, L_G, s);
        }
        d_states.download(ref_s.data(), ss, s);
        d_conv.download(ref_c.data(), cs, s);

        // 2. Speculative m=9 with perturbed suffix [count..8] + forced verifier rollback
        d_states.zero(s);
        d_conv.zero(s);
        d_states.upload(h_init_s.data(), ss);
        d_conv.upload(h_init_c.data(), cs);
        std::vector<float> p_norm = h_norm, p_raw = h_raw;
        for (int j = count; j < 9; ++j) {
            for (int c = 0; c < H_D; ++c) p_norm[j * H_D + c] += 3.5f;
            for (int c = 0; c < QKVZ; ++c) p_raw[j * QKVZ + c] -= 2.25f;
        }
        d_norm.upload(p_norm.data(), 9 * H_D);
        d_raw.upload(p_raw.data(), 9 * QKVZ);

        int h_draft[9], h_target[9];
        for (int j = 0; j < 9; ++j) {
            h_draft[j] = 100 + j;
            h_target[j] = (j < count - 1) ? (100 + j + 1) : (900 + j);
        }
        d_draft.upload(h_draft, 9);
        d_target.upload(h_target, 9);

        ops.gdn_gates(g, d_norm.ptr, d_ab.ptr, 9, s);
        ops.gdn_verify_9b(g, d_raw.ptr, d_ab.ptr, d_out.ptr, 9, s);
        ops.verify(d_draft.ptr, d_target.ptr, 8, d_vote.ptr, d_cur.ptr, s);
        ops.select_gdn_state(d_states.ptr, d_extra_s.ptr, int(ss), L_G, d_cur.ptr, L_G, s);
        ops.select_gdn_state(d_conv.ptr, d_extra_c.ptr, int(cs), L_G, d_cur.ptr, L_G, s);
        d_states.download(spec_s.data(), ss, s);
        d_conv.download(spec_c.data(), cs, s);

        for (size_t i = 0; i < ss; ++i) {
            if (spec_s[i] != ref_s[i]) {
                res.first_divergence = {true, "gdn_rollback_state_c" + std::to_string(count), i,
                                        hex_u32(ref_s[i]), hex_u32(spec_s[i]), 0};
                res.detail = "GDN rollback state mismatch";
                return res;
            }
        }
        for (size_t i = 0; i < cs; ++i) {
            if (spec_c[i] != ref_c[i]) {
                res.first_divergence = {true, "gdn_rollback_conv_c" + std::to_string(count), i,
                                        hex_u32(ref_c[i]), hex_u32(spec_c[i]), 0};
                res.detail = "GDN rollback conv history mismatch";
                return res;
            }
        }
    }
    res.passed = true;
    res.detail = "GDN state + conv1d 0-bit rollback parity for accepted_count in {1,3,5,9}";
    return res;
}

TestResult test_causal_split_kv_perturbation(uint64_t seed, const pdx::backend::OpDispatchTable &ops,
                                             pdx::backend::Stream s) {
    TestResult res{"causal_split_kv_perturbation", false, "", {}};
    SplitMix64 rng(seed ^ 0x6666ULL);
    constexpr int RING = pdx::runtime::shape::context;
    constexpr int QH = pdx::runtime::shape::query_heads;
    constexpr int QW = pdx::runtime::shape::query_width;
    constexpr int GQKV = pdx::runtime::shape::gated_qkv;
    constexpr int pos = 96;
    constexpr int m = 8;

    std::vector<pdx::runtime::KvRow> h_kv(pos);
    for (int t = 0; t < pos; ++t) {
        for (int h = 0; h < pdx::runtime::shape::kv_heads; ++h) {
            for (int i = 0; i < 64; ++i)
                h_kv[t].code[h][i] = static_cast<int32_t>(rng.next_u32());
            for (int i = 0; i < 8; ++i)
                h_kv[t].scale[h][i] = f32_to_fp16_bits(0.05f + std::fabs(rng.next_unit_signed()) * 0.1f);
        }
    }
    std::vector<uint16_t> h_qn(256), h_kn(256);
    for (auto &x : h_qn) x = f32_to_bf16_ref(1.0f + rng.next_unit_signed() * 0.2f);
    for (auto &x : h_kn) x = f32_to_bf16_ref(1.0f + rng.next_unit_signed() * 0.2f);

    std::vector<float> h_raw(m * GQKV);
    for (auto &x : h_raw) x = rng.next_unit_signed() * 0.5f;

    DevBuf<pdx::runtime::KvRow> d_k(RING, true), d_v(RING, true), d_tk(m + 1, true), d_tv(m + 1, true);
    d_k.upload(h_kv.data(), pos);
    d_v.upload(h_kv.data(), pos);
    DevBuf<uint16_t> d_qn(256), d_kn(256);
    d_qn.upload(h_qn.data(), 256);
    d_kn.upload(h_kn.data(), 256);

    pdx::Cursor h_cur{pos, m, 0, 0};
    DevBuf<pdx::Cursor> d_cur(1);
    d_cur.upload(&h_cur, 1);

    DevBuf<pdx::runtime::Query> d_q(m * QH, true);
    DevBuf<pdx::runtime::Partial> d_parts(size_t(m) * QH * 4, true);
    DevBuf<float> d_raw(m * GQKV), d_out(m * QW, true);

    pdx::runtime::Kv kv{d_k.ptr, d_v.ptr, d_tk.ptr, d_tv.ptr};

    pdx::AttnShape attn{QH, pdx::runtime::shape::kv_heads, RING, 256, 64};

    // Baseline run
    d_raw.upload(h_raw.data(), h_raw.size());
    ops.prepare_heads(d_raw.ptr, d_qn.ptr, d_kn.ptr, d_cur.ptr, 0, kv, d_q.ptr, m, attn, s, nullptr);
    ops.launch_attention(kv, d_q.ptr, d_cur.ptr, 0, pos + m, m, false, d_parts.ptr, d_raw.ptr, d_out.ptr, attn, s);
#ifdef __CUDACC__
    PDX_CHECK(cudaGetLastError());
#else
    PDX_CHECK(hipGetLastError());
#endif
    std::vector<float> out_base(m * QW);
    d_out.download(out_base.data(), out_base.size(), s);

    // Perturb suffix tokens [4..7] only
    std::vector<float> h_raw_pert = h_raw;
    for (int t = 4; t < m; ++t)
        for (int c = 0; c < GQKV; ++c)
            h_raw_pert[t * GQKV + c] += 1.75f * ((c & 1) ? 1.0f : -1.0f);

    d_tk.zero(s);
    d_tv.zero(s);
    d_out.zero(s);
    d_raw.upload(h_raw_pert.data(), h_raw_pert.size());
    ops.prepare_heads(d_raw.ptr, d_qn.ptr, d_kn.ptr, d_cur.ptr, 0, kv, d_q.ptr, m, attn, s, nullptr);
    ops.launch_attention(kv, d_q.ptr, d_cur.ptr, 0, pos + m, m, false, d_parts.ptr, d_raw.ptr, d_out.ptr, attn, s);
#ifdef __CUDACC__
    PDX_CHECK(cudaGetLastError());
#else
    PDX_CHECK(hipGetLastError());
#endif
    std::vector<float> out_pert(m * QW);
    d_out.download(out_pert.data(), out_pert.size(), s);

    // Prefix tokens 0..3 must be 0-bit identical
    for (int t = 0; t < 4; ++t) {
        for (int c = 0; c < QW; ++c) {
            size_t idx = size_t(t) * QW + c;
            if (std::bit_cast<uint32_t>(out_base[idx]) != std::bit_cast<uint32_t>(out_pert[idx])) {
                res.first_divergence = {true, "causal_prefix_leak", idx,
                                        hex_f32(out_base[idx]), hex_f32(out_pert[idx]),
                                        f32_ulp_diff(out_base[idx], out_pert[idx])};
                res.detail = "future token perturbation leaked into prefix token";
                return res;
            }
        }
    }
    // Suffix tokens 4..7 must actually change (non-triviality)
    size_t suffix_diffs = 0;
    for (int t = 4; t < m; ++t) {
        for (int c = 0; c < QW; ++c) {
            size_t idx = size_t(t) * QW + c;
            if (std::bit_cast<uint32_t>(out_base[idx]) != std::bit_cast<uint32_t>(out_pert[idx]))
                ++suffix_diffs;
        }
    }
    if (suffix_diffs == 0) {
        std::vector<float> raw_chk(m * GQKV);
        d_raw.download(raw_chk.data(), raw_chk.size(), s);
        std::ostringstream ds;
        ds << "perturbed suffix zero diff: out0=" << hex_f32(out_base[0])
           << " out4=" << hex_f32(out_base[4 * QW]) << "/" << hex_f32(out_pert[4 * QW])
           << " out7=" << hex_f32(out_base[7 * QW]) << "/" << hex_f32(out_pert[7 * QW])
           << " raw4_0=" << hex_f32(h_raw[4 * GQKV]) << "->" << hex_f32(raw_chk[4 * GQKV])
           << " raw4_256=" << hex_f32(h_raw[4 * GQKV + 256]) << "->" << hex_f32(raw_chk[4 * GQKV + 256]);
        res.first_divergence = {true, "causal_suffix_unchanged", 4 * QW, hex_f32(out_base[4 * QW]), hex_f32(out_pert[4 * QW]), 0};
        res.detail = ds.str();
        return res;
    }
    res.passed = true;
    res.detail = "prefix tokens 0..3 0-bit causal; suffix tokens 4..7 diff_elements=" + std::to_string(suffix_diffs);
    return res;
}

TestResult test_graph_capture_and_replay(uint64_t seed, const pdx::backend::OpDispatchTable &ops,
                                         pdx::backend::Stream s) {
    TestResult res{"graph_capture_and_replay", false, "", {}};
    SplitMix64 rng(seed ^ 0x7777ULL);
    constexpr int H = pdx::runtime::shape::hidden;
    constexpr int blocks = H / 128;
    constexpr int rows = 128, m = 1, rate = 12;

    std::vector<float> h_res(H), h_diag(H), h_ws_init(rows, 0.0f);
    std::vector<uint16_t> h_gain(H);
    std::vector<uint32_t> h_w(blocks * (rows / 32) * rate * 32);
    std::vector<uint16_t> h_wsc(blocks * (rows / 32) * 32);
    for (auto &x : h_res) x = rng.next_unit_signed() * 2.0f;
    for (auto &x : h_diag) x = 1.0f + rng.next_unit_signed() * 0.25f;
    for (auto &x : h_gain) x = f32_to_bf16_ref(rng.next_unit_signed() * 0.1f);
    for (auto &x : h_w) x = rng.next_u32();
    for (auto &x : h_wsc) x = f32_to_fp16_bits(rng.next_unit_signed() * 0.2f);

    DevBuf<float> d_res(H), d_diag(H), d_dx(blocks), d_out_eager(rows, true), d_out_graph(rows, true);
    DevBuf<uint16_t> d_gain(H), d_wsc(h_wsc.size());
    DevBuf<int32_t> d_q8(blocks * 32);
    DevBuf<uint32_t> d_w(h_w.size());

    d_res.upload(h_res.data(), H);
    d_diag.upload(h_diag.data(), H);
    d_gain.upload(h_gain.data(), H);
    d_w.upload(h_w.data(), h_w.size());
    d_wsc.upload(h_wsc.data(), h_wsc.size());

    pdx::Projection proj{};
    proj.section[0] = {d_w.ptr, d_wsc.ptr, rows, rate};
    proj.sections = 1;
    proj.rows = rows;
    proj.blocks = blocks;
    proj.split = 1;
    proj.x = d_q8.ptr;
    proj.dx = d_dx.ptr;
    proj.output = d_out_eager.ptr;
    pdx::Geometry grid{};
    PDX_CHECK(ops.configure_projection(proj, m, grid));

    // Eager reference
    ops.residual_norm(d_res.ptr, nullptr, d_gain.ptr, d_diag.ptr, d_q8.ptr, d_dx.ptr, nullptr, m, H, H, s);
    PDX_CHECK(ops.launch_prepared(proj, m, grid, s));
    std::vector<float> eager_out(rows);
    d_out_eager.download(eager_out.data(), rows, s);

    // Graph capture + 5 replays
    proj.output = d_out_graph.ptr;
    PDX_CHECK(pdx::backend::graph_begin_capture(s));
    ops.residual_norm(d_res.ptr, nullptr, d_gain.ptr, d_diag.ptr, d_q8.ptr, d_dx.ptr, nullptr, m, H, H, s);
    PDX_CHECK(ops.launch_prepared(proj, m, grid, s));
    pdx::backend::Graph g{};
    PDX_CHECK(pdx::backend::graph_end_capture(s, &g));
    int kernel_nodes = pdx::backend::graph_kernel_node_count(g);
    pdx::backend::GraphExec exec{};
    PDX_CHECK(pdx::backend::graph_instantiate(&exec, g));
    PDX_CHECK(pdx::backend::graph_destroy(g));

    auto before = pdx::server::traffic();
    for (int rep = 0; rep < 5; ++rep) {
        d_out_graph.zero(s);
        PDX_CHECK(pdx::backend::graph_launch(exec, s));
        PDX_CHECK(pdx::backend::stream_sync(s));
    }
    auto after = pdx::server::traffic();
    PDX_CHECK(pdx::backend::graph_exec_destroy(exec));

    if (after.allocations != before.allocations || after.frees != before.frees) {
        res.first_divergence = {true, "graph_post_capture_alloc", 0, "0",
                                std::to_string(after.allocations - before.allocations), 0};
        res.detail = "graph replay triggered GPU allocation/free";
        return res;
    }

    std::vector<float> graph_out(rows);
    d_out_graph.download(graph_out.data(), rows, s);
    for (int i = 0; i < rows; ++i) {
        if (std::bit_cast<uint32_t>(graph_out[i]) != std::bit_cast<uint32_t>(eager_out[i])) {
            res.first_divergence = {true, "graph_vs_eager", size_t(i),
                                    hex_f32(eager_out[i]), hex_f32(graph_out[i]),
                                    f32_ulp_diff(eager_out[i], graph_out[i])};
            res.detail = "graph replay diverged from eager";
            return res;
        }
    }
    res.passed = true;
    res.detail = "captured " + std::to_string(kernel_nodes) + " kernels, 5 replays, 0 post-capture allocs, 0-bit parity";
    return res;
}

std::string build_json_receipt(const pdx::DeviceInventory &inv, uint64_t seed, int inject_idx,
                               const std::vector<TestResult> &results) {
    bool all_ok = true;
    for (const auto &r : results)
        all_ok = all_ok && r.passed;
    std::string out = "{";
    out += "\"schema_version\":1";
    out += ",\"support_level\":\"L2\"";
    out += ",\"status\":";
    pdx::quote(out, all_ok ? "PASS" : "FAIL");
    out += ",\"backend\":";
    pdx::quote(out, pdx::compiled_backend_str());
    out += ",\"arch\":";
    pdx::quote(out, pdx::compiled_arch_str());
    out += ",\"device_name\":";
    pdx::quote(out, inv.device_name);
    out += ",\"seed\":" + std::to_string(seed);
    out += ",\"inject_1mad_bitflip\":" + std::to_string(inject_idx);
    out += ",\"passed_count\":" + std::to_string(std::count_if(results.begin(), results.end(), [](const auto &r) { return r.passed; }));
    out += ",\"total_count\":" + std::to_string(results.size());
    out += ",\"tests\":[";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        if (i) out += ",";
        out += "{\"name\":";
        pdx::quote(out, r.name);
        out += ",\"status\":";
        pdx::quote(out, r.passed ? "PASS" : "FAIL");
        out += ",\"detail\":";
        pdx::quote(out, r.detail);
        out += ",\"first_divergence\":";
        if (r.first_divergence.has_value) {
            out += "{\"test\":";
            pdx::quote(out, r.first_divergence.test);
            out += ",\"index\":" + std::to_string(r.first_divergence.index);
            out += ",\"expected_hex\":";
            pdx::quote(out, r.first_divergence.expected_hex);
            out += ",\"actual_hex\":";
            pdx::quote(out, r.first_divergence.actual_hex);
            out += ",\"ulp_diff\":" + std::to_string(r.first_divergence.ulp_diff);
            out += "}";
        } else {
            out += "null";
        }
        out += "}";
    }
    out += "]}";
    return out;
}

inline double median_vec(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    return (n % 2) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

std::string run_microbench(const pdx::DeviceInventory &inv, uint64_t seed, pdx::backend::Stream s) {
    using Clock = std::chrono::steady_clock;
    SplitMix64 rng(seed ^ 0xBEEF2026ULL);

    // 1. Bounded HBM / VRAM streaming bandwidth (192 MiB src -> 192 MiB dst = 384 MiB, exceeds 128 MiB Infinity Cache)
    constexpr size_t bw_bytes = 192ULL << 20;
    constexpr size_t bw_u4 = bw_bytes / sizeof(uint4);
    double bw_med_ms = 0.0, bw_gb_s = 0.0;
    {
        std::vector<uint4> h_src(bw_u4);
        for (size_t i = 0; i < bw_u4; ++i) {
            uint32_t v = static_cast<uint32_t>(i * 2654435761u ^ uint32_t(seed));
            h_src[i] = uint4{v, v + 1u, v + 2u, v + 3u};
        }
        DevBuf<uint4> d_src(bw_u4), d_dst(bw_u4, true);
        d_src.upload(h_src.data(), bw_u4);
        int blocks = std::min(4096, std::max(128, inv.multiprocessors * 32));
        for (int w = 0; w < 3; ++w)
            k_bench_copy_u4<<<dim3(blocks), dim3(256), 0, s>>>(d_src.ptr, d_dst.ptr, bw_u4);
        PDX_CHECK(pdx::backend::stream_sync(s));
        std::vector<double> times_ms;
        for (int r = 0; r < 15; ++r) {
            auto t0 = Clock::now();
            k_bench_copy_u4<<<dim3(blocks), dim3(256), 0, s>>>(d_src.ptr, d_dst.ptr, bw_u4);
            PDX_CHECK(pdx::backend::stream_sync(s));
            times_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        bw_med_ms = median_vec(times_ms);
        bw_gb_s = (double(bw_bytes * 2ULL) / 1e9) / (bw_med_ms / 1e3);
    }

    // 2. Bounded L2 / Infinity Cache footprint sweep (256 KiB .. 256 MiB)
    struct L2Point {
        size_t bytes;
        double median_ms;
        double gb_s;
    };
    std::vector<L2Point> l2_points;
    {
        constexpr size_t max_bytes = 256ULL << 20;
        constexpr size_t max_u4 = max_bytes / sizeof(uint4);
        constexpr size_t total_read_bytes = 256ULL << 20;
        DevBuf<uint4> d_buf(max_u4);
        {
            std::vector<uint4> h_buf(max_u4);
            for (size_t i = 0; i < max_u4; ++i) {
                uint32_t v = static_cast<uint32_t>((i ^ seed) * 1103515245u);
                h_buf[i] = uint4{v, v ^ 0x55555555u, v + 7u, v ^ 0xAAAAAAAAu};
            }
            d_buf.upload(h_buf.data(), max_u4);
        }
        DevBuf<uint32_t> d_sink(256, true);
        int blocks = std::min(1024, std::max(64, inv.multiprocessors * 8));
        const size_t footprints[] = {256ULL << 10, 2ULL << 20, 16ULL << 20, 64ULL << 20, 128ULL << 20, 256ULL << 20};
        for (size_t fbytes : footprints) {
            size_t n_u4 = fbytes / sizeof(uint4);
            size_t mask_u4 = n_u4 - 1;
            int passes = std::max(2, int(total_read_bytes / fbytes));
            double read_bytes_pt = double(fbytes) * passes;
            for (int w = 0; w < 2; ++w)
                k_bench_l2_read_u4<<<dim3(blocks), dim3(256), 0, s>>>(d_buf.ptr, d_sink.ptr, mask_u4, passes);
            PDX_CHECK(pdx::backend::stream_sync(s));
            std::vector<double> times_ms;
            for (int r = 0; r < 5; ++r) {
                auto t0 = Clock::now();
                k_bench_l2_read_u4<<<dim3(blocks), dim3(256), 0, s>>>(d_buf.ptr, d_sink.ptr, mask_u4, passes);
                PDX_CHECK(pdx::backend::stream_sync(s));
                times_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            double med_ms = median_vec(times_ms);
            double gb_s = (read_bytes_pt / 1e9) / (med_ms / 1e3);
            l2_points.push_back({fbytes, med_ms, gb_s});
        }
    }

    // 3. Bounded occupancy + dp4a throughput
    double dp4a_med_ms = 0.0, dp4a_gops = 0.0;
    {
        constexpr int occ_blocks = 1024;
        constexpr int occ_threads = 256;
        constexpr int iters = 256;
        DevBuf<int32_t> d_out((occ_blocks * occ_threads) / 64, true);
        int32_t sa = int32_t(rng.next_u32()), sb = int32_t(rng.next_u32());
        for (int w = 0; w < 2; ++w)
            k_bench_dp4a_occ<<<dim3(occ_blocks), dim3(occ_threads), 0, s>>>(sa, sb, d_out.ptr, iters);
        PDX_CHECK(pdx::backend::stream_sync(s));
        std::vector<double> times_ms;
        for (int r = 0; r < 10; ++r) {
            auto t0 = Clock::now();
            k_bench_dp4a_occ<<<dim3(occ_blocks), dim3(occ_threads), 0, s>>>(sa, sb, d_out.ptr, iters);
            PDX_CHECK(pdx::backend::stream_sync(s));
            times_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        dp4a_med_ms = median_vec(times_ms);
        // Each dp4a_s8 performs 4 int8 MACs (= 8 int8 ops: mul+add); 16 dp4a per iter -> 64*2 = 128 ops/iter/thread
        double total_ops = double(occ_blocks) * occ_threads * double(iters) * 16.0 * 8.0;
        dp4a_gops = (total_ops / 1e9) / (dp4a_med_ms / 1e3);
    }

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(4);
    ss << "{\"schema_version\":1,\"stage\":\"microbench\",\"status\":\"PASS\"";
    ss << ",\"backend\":";
    std::string bq; pdx::quote(bq, pdx::compiled_backend_str()); ss << bq;
    ss << ",\"arch\":";
    std::string aq; pdx::quote(aq, pdx::compiled_arch_str()); ss << aq;
    ss << ",\"device_name\":";
    std::string dq; pdx::quote(dq, inv.device_name); ss << dq;
    ss << ",\"hbm_bandwidth\":{\"working_set_bytes\":" << (bw_bytes * 2ULL)
       << ",\"bytes_per_pass\":" << (bw_bytes * 2ULL)
       << ",\"median_ms\":" << bw_med_ms
       << ",\"gb_s\":" << bw_gb_s << "}";
    ss << ",\"l2_cache_sweep\":[";
    for (size_t i = 0; i < l2_points.size(); ++i) {
        if (i) ss << ",";
        ss << "{\"bytes\":" << l2_points[i].bytes
           << ",\"median_ms\":" << l2_points[i].median_ms
           << ",\"gb_s\":" << l2_points[i].gb_s << "}";
    }
    ss << "]";
    ss << ",\"occupancy_and_dp4a\":{\"block_threads\":256,\"blocks\":1024,\"sm_count\":"
       << inv.multiprocessors << ",\"wave_size\":" << inv.warp_size
       << ",\"median_ms\":" << dp4a_med_ms << ",\"gops_int8\":" << dp4a_gops << "}";
    ss << "}";
    return ss.str();
}

// Regularized upper incomplete gamma Q(a, x) = p-value for Pearson chi-square(chi2, dof).
inline double gammaincc_q(double a, double x) {
    if (x <= 0.0)
        return 1.0;
    if (a <= 0.0)
        return 0.0;
    double gln = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14)
                break;
        }
        double p = sum * std::exp(-x + a * std::log(x) - gln);
        double q = 1.0 - p;
        return q < 0.0 ? 0.0 : (q > 1.0 ? 1.0 : q);
    }
    double b = x + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
        double an = -double(i) * (double(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-30)
            d = 1e-30;
        c = b + an / c;
        if (std::fabs(c) < 1e-30)
            c = 1e-30;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14)
            break;
    }
    double q = std::exp(-x + a * std::log(x) - gln) * h;
    return q < 0.0 ? 0.0 : (q > 1.0 ? 1.0 : q);
}

inline std::vector<double> reference_target_probs(const std::vector<float> &raw_logits, const std::vector<int> &map,
                                                  const std::vector<int> &hist, const std::vector<int> &inputs,
                                                  int input_count, const pdx::sampling::Params &p) {
    constexpr int V = pdx::sampling::vocabulary;
    std::vector<double> adj(V);
    for (int j = 0; j < V; ++j) {
        double v = double(raw_logits[j]);
        int id = map[j];
        int cnt = hist[id];
        for (int i = 0; i < input_count; ++i)
            cnt += (inputs[i] == id);
        if (cnt > 0 && p.penalties()) {
            v = (v < 0.0 ? v * double(p.repetition) : v / double(p.repetition)) - double(p.presence) -
                double(cnt) * double(p.frequency);
        }
        adj[id] = v;
    }

    struct Pair {
        double v;
        int id;
    };
    std::vector<Pair> items(V);
    for (int id = 0; id < V; ++id)
        items[id] = {adj[id], id};

    int n_keep = (p.top_k > 0 && p.top_k < V) ? p.top_k : V;
    if (p.top_k > 0 || p.top_p < 1.0f) {
        std::sort(items.begin(), items.end(), [](const Pair &a, const Pair &b) {
            return a.v > b.v || (a.v == b.v && a.id < b.id);
        });
    }
    double max_v = items[0].v;
    if (p.top_k == 0 && p.top_p >= 1.0f) {
        for (int i = 1; i < V; ++i)
            max_v = std::max(max_v, items[i].v);
    }

    double inv_t = 1.0 / double(p.temperature);
    std::vector<double> w(n_keep);
    double total = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        w[i] = std::exp((items[i].v - max_v) * inv_t);
        total += w[i];
    }

    int end = n_keep;
    double retained = total;
    if (p.top_p < 1.0f) {
        double cut = double(p.top_p) * total;
        double run = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            run += w[i];
            if (run >= cut) {
                end = i + 1;
                retained = run;
                break;
            }
        }
    }

    std::vector<double> probs(V, 0.0);
    for (int i = 0; i < end; ++i)
        probs[items[i].id] = w[i] / retained;
    return probs;
}

std::string run_stochastic_mc(const pdx::DeviceInventory &inv, uint64_t seed, pdx::backend::Stream s) {
    constexpr int V = pdx::sampling::vocabulary;
    constexpr int HV = pdx::sampling::hot_vocabulary;
    constexpr int N = 65536;

    size_t ws_bytes = pdx::sampling::sort_bytes(s);
    if (ws_bytes > (14ULL << 20))
        throw std::runtime_error("sampling sort_bytes exceeds 14 MiB scratchpad limit");

    // Non-identity physical->canonical map permuting hot IDs into [0..HV-1]
    std::vector<int> h_map(V);
    for (int i = 0; i < V; ++i)
        h_map[i] = i;
    // Rotate first 64 hot entries and first 64 cold entries so physical!=canonical
    for (int i = 0; i < 64; ++i)
        std::swap(h_map[i], h_map[128 + ((i * 17) & 63)]);
    for (int i = 0; i < 64; ++i)
        std::swap(h_map[HV + i], h_map[HV + 128 + ((i * 13) & 63)]);

    DevBuf<int> d_map(V), d_hist(V, true), d_inputs(16, true);
    DevBuf<float> d_logits_q(HV), d_q(HV), d_logits_p(V), d_p(V);
    DevBuf<pdx::sampling::Params> d_params(1);
    DevBuf<char> d_ws(ws_bytes, true);
    DevBuf<int> d_draws(N), d_acc(N);
    d_map.upload(h_map.data(), V);

    struct McCase {
        std::string name;
        pdx::sampling::Params params;
        std::string regime_name;
        bool use_penalties;
        bool cold_tail;
    };

    std::vector<McCase> cases = {
        {"mc_high_entropy_temp1", {0.f, 0.f, 1.f, 1.0f, 1.0f, 0, seed ^ 0x1001ULL}, "PureSoftmax", false, false},
        {"mc_nucleus_topp90_topk20", {0.f, 0.f, 1.f, 0.6f, 0.90f, 20, seed ^ 0x2002ULL}, "FastTopK", false, false},
        {"mc_presence_penalty_06", {0.6f, 0.2f, 1.1f, 0.7f, 0.95f, 20, seed ^ 0x3003ULL}, "FastTopK", true, false},
        {"mc_adversarial_cold_tail", {0.f, 0.f, 1.f, 0.7f, 0.95f, 0, seed ^ 0x4004ULL}, "FullSort", false, true},
    };

    struct McOutcome {
        std::string name;
        std::string regime;
        bool passed;
        double tvd;
        double chi2;
        int dof;
        double p_value;
        double acc_rate;
        double cold_mass_ref;
        double cold_mass_emp;
    };
    std::vector<McOutcome> outcomes;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto &mc = cases[ci];
        SplitMix64 rng(seed ^ (0xA000ULL + ci * 0x1111ULL));

        std::vector<float> h_logits_p(V, -50.0f);
        if (!mc.cold_tail) {
            for (int j = 0; j < 40; ++j)
                h_logits_p[j] = 4.0f - 0.12f * float(j) + 0.2f * rng.next_unit_signed();
            for (int j = HV; j < HV + 8; ++j)
                h_logits_p[j] = 1.5f - 0.1f * float(j - HV);
        } else {
            // Adversarial: ~50% probability mass in physical cold band [HV..HV+15]
            for (int j = 0; j < 16; ++j)
                h_logits_p[j] = 3.0f - 0.05f * float(j);
            for (int j = HV; j < HV + 16; ++j)
                h_logits_p[j] = 3.0f - 0.05f * float(j - HV);
        }

        // Draft logits agree roughly on hot band with slight mismatch to exercise rejection & residual
        std::vector<float> h_logits_q(HV);
        for (int j = 0; j < HV; ++j) {
            float base_v = h_logits_p[j];
            if (base_v > -40.0f)
                h_logits_q[j] = base_v + 0.35f * rng.next_unit_signed();
            else
                h_logits_q[j] = base_v;
        }

        std::vector<int> h_hist(V, 0);
        std::vector<int> h_inputs(16, 0);
        int input_cnt = 0;
        if (mc.use_penalties) {
            for (int j = 0; j < 20; j += 2)
                h_hist[h_map[j]] = 1 + (j & 2);
            h_inputs[0] = h_map[1];
            h_inputs[1] = h_map[3];
            h_inputs[2] = h_map[5];
            input_cnt = 3;
        }

        d_hist.upload(h_hist.data(), V);
        d_inputs.upload(h_inputs.data(), 16);
        d_logits_q.upload(h_logits_q.data(), HV);
        d_logits_p.upload(h_logits_p.data(), V);
        d_params.upload(&mc.params, 1);

        auto reg = pdx::sampling::select_regime(mc.params);
        if (mc.use_penalties) {
            pdx::sampling::adjust(d_logits_q.ptr, HV, 1, d_map.ptr, d_hist.ptr, d_inputs.ptr, input_cnt - 1,
                                  d_params.ptr, s);
            pdx::sampling::adjust(d_logits_p.ptr, V, 1, d_map.ptr, d_hist.ptr, d_inputs.ptr, input_cnt - 1,
                                  d_params.ptr, s);
        }
        pdx::sampling::finalize_probs(d_logits_q.ptr, d_q.ptr, HV, 1, d_map.ptr, d_params.ptr, d_ws.ptr, ws_bytes, reg, s);
        pdx::sampling::finalize_probs(d_logits_p.ptr, d_p.ptr, V, 1, d_map.ptr, d_params.ptr, d_ws.ptr, ws_bytes, reg, s);
        pdx::sampling::run_mc_rejection_draws(d_q.ptr, HV, d_p.ptr, V, d_map.ptr, mc.params.seed, N, d_draws.ptr,
                                              d_acc.ptr, s);

        std::vector<int> draws(N), acc(N);
        d_draws.download(draws.data(), N, s);
        d_acc.download(acc.data(), N, s);

        std::vector<double> p_ref = reference_target_probs(h_logits_p, h_map, h_hist, h_inputs, input_cnt, mc.params);
        std::vector<int> obs(V, 0);
        int acc_sum = 0;
        for (int i = 0; i < N; ++i) {
            int id = draws[i];
            if (id < 0 || id >= V)
                throw std::runtime_error("out-of-range sampled token ID");
            obs[id] += 1;
            acc_sum += acc[i];
        }

        double tvd = 0.0;
        double cold_ref = 0.0, cold_emp = 0.0;
        for (int j = HV; j < V; ++j) {
            int cid = h_map[j];
            cold_ref += p_ref[cid];
            cold_emp += double(obs[cid]) / double(N);
        }

        double chi2 = 0.0;
        int bins = 0;
        double tail_exp = 0.0, tail_obs = 0.0;
        for (int id = 0; id < V; ++id) {
            double emp_p = double(obs[id]) / double(N);
            tvd += 0.5 * std::fabs(emp_p - p_ref[id]);
            double e = p_ref[id] * double(N);
            if (e >= 25.0) {
                double diff = double(obs[id]) - e;
                chi2 += (diff * diff) / e;
                ++bins;
            } else if (p_ref[id] > 0.0 || obs[id] > 0) {
                tail_exp += e;
                tail_obs += double(obs[id]);
            }
        }
        if (tail_exp >= 5.0) {
            double diff = tail_obs - tail_exp;
            chi2 += (diff * diff) / tail_exp;
            ++bins;
        }
        int dof = std::max(1, bins - 1);
        double pval = gammaincc_q(0.5 * double(dof), 0.5 * chi2);
        bool ok = (tvd <= 0.012) && (pval > 0.01) && (!mc.cold_tail || (cold_ref >= 0.40 && cold_emp >= 0.40));
        outcomes.push_back({mc.name, mc.regime_name, ok, tvd, chi2, dof, pval, double(acc_sum) / double(N), cold_ref,
                            cold_emp});
    }

    bool all_ok = std::all_of(outcomes.begin(), outcomes.end(), [](const McOutcome &o) { return o.passed; });
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6);
    ss << "{\"schema_version\":1,\"stage\":\"stochastic_mc\",\"status\":\"" << (all_ok ? "PASS" : "FAIL") << "\"";
    ss << ",\"backend\":";
    std::string bq; pdx::quote(bq, pdx::compiled_backend_str()); ss << bq;
    ss << ",\"arch\":";
    std::string aq; pdx::quote(aq, pdx::compiled_arch_str()); ss << aq;
    ss << ",\"sort_bytes\":" << ws_bytes;
    ss << ",\"draws_per_fixture\":" << N;
    ss << ",\"fixtures\":[";
    for (size_t i = 0; i < outcomes.size(); ++i) {
        const auto &o = outcomes[i];
        if (i) ss << ",";
        ss << "{\"name\":\"" << o.name << "\",\"regime\":\"" << o.regime << "\",\"status\":\""
           << (o.passed ? "PASS" : "FAIL") << "\",\"tvd\":" << o.tvd << ",\"chi2\":" << o.chi2 << ",\"dof\":"
           << o.dof << ",\"p_value\":" << o.p_value << ",\"acc_rate\":" << o.acc_rate
           << ",\"cold_mass_ref\":" << o.cold_mass_ref << ",\"cold_mass_emp\":" << o.cold_mass_emp << "}";
    }
    ss << "]}";
    return ss.str();
}

static std::string run_verify_stochastic_202k(const pdx::DeviceInventory &inv, uint64_t seed,
                                              pdx::backend::Stream stream) {
    constexpr int kVocab = 202048;
    constexpr int kHot = 32768;
    constexpr int kMaxK = 15;
    constexpr size_t kGuard = 256;
    constexpr uint8_t kCanary = 0xA5u;

    size_t ws_bytes = pdx::sampling::sort_bytes(stream, kVocab);
    DevBuf<uint8_t> d_ws(ws_bytes, true);
    DevBuf<int> d_omap(kVocab);
    DevBuf<int> d_pos(1);
    DevBuf<int> d_out_count(1);
    DevBuf<pdx::Cursor> d_cur(1, true);
    DevBuf<pdx::sampling::Params> d_params(1);

    // Guard-canary wrapped buffers for out_ids and draft_probs (15 * 32768 floats)
    const size_t draft_bytes = size_t(kMaxK) * size_t(kHot) * sizeof(float);
    DevBuf<uint8_t> d_draft_guarded(kGuard + draft_bytes + kGuard, false);
    PDX_CHECK(pdx::backend::memset_device(d_draft_guarded.ptr, kCanary, kGuard + draft_bytes + kGuard));
    float *d_draft_hot = reinterpret_cast<float *>(d_draft_guarded.ptr + kGuard);

    DevBuf<float> d_draft_full(size_t(kMaxK) * size_t(kVocab), true);
    DevBuf<float> d_target(size_t(kMaxK + 1) * size_t(kVocab), true);
    DevBuf<int> d_draft_ids(kMaxK + 1, true);
    DevBuf<int> d_draft_phys(kMaxK, true);
    const size_t out_ids_bytes = size_t(kMaxK + 1) * sizeof(int);
    DevBuf<uint8_t> d_out_ids_guarded(kGuard + out_ids_bytes + kGuard, false);
    PDX_CHECK(pdx::backend::memset_device(d_out_ids_guarded.ptr, kCanary, kGuard + out_ids_bytes + kGuard));
    int *d_out_ids = reinterpret_cast<int *>(d_out_ids_guarded.ptr + kGuard);

    // Non-identity omap permutation swapping hot/cold indices deterministically.
    std::vector<int> h_omap(kVocab);
    for (int i = 0; i < kVocab; ++i)
        h_omap[i] = kVocab - 1 - i;
    d_omap.upload(h_omap.data(), size_t(kVocab));

    pdx::sampling::Params h_params{};
    h_params.temperature = 1.0f;
    h_params.top_p = 1.0f;
    h_params.top_k = 0;
    h_params.seed = seed;
    d_params.upload(&h_params, 1);

    int h_pos = 17;
    d_pos.upload(&h_pos, 1);

    int canary_corrupted = 0;
    int checks_passed = 0;
    int checks_total = 0;
    auto check_cond = [&](bool ok) {
        ++checks_total;
        if (ok)
            ++checks_passed;
    };

    auto cpu_pick_residual = [&](const std::vector<float> &p_row, const std::vector<float> &q_row, int draft_rows,
                                 bool is_bonus, uint64_t pos_val, int a) -> int {
        double tot_res = 0.0, tot_p = 0.0;
        for (int j = 0; j < kVocab; ++j) {
            double p = double(p_row[j]);
            tot_p += p;
            if (!is_bonus) {
                double q = (j < draft_rows) ? double(q_row[j]) : 0.0;
                double r = p - q;
                if (r > 0.0)
                    tot_res += r;
            }
        }
        bool use_p = is_bonus || (tot_res <= 1e-12);
        double total = use_p ? tot_p : tot_res;
        double u = pdx::sampling::philox_uniform(seed, pos_val + uint64_t(a), is_bonus ? 4u : 3u, uint32_t(a));
        double ticket = u * total;
        double cum = 0.0;
        int fallback = 0;
        for (int j = 0; j < kVocab; ++j) {
            double w = 0.0;
            if (use_p) {
                w = double(p_row[j]);
            } else {
                double q = (j < draft_rows) ? double(q_row[j]) : 0.0;
                double r = double(p_row[j]) - q;
                w = (r > 0.0) ? r : 0.0;
            }
            if (w > 0.0)
                fallback = j;
            cum += w;
            if (w > 0.0 && cum >= ticket)
                return j;
        }
        return fallback;
    };

    // 1. Hot-draft (32768) vs 202048 target: test slot-by-slot acceptance for k=1..15 and bonus token when all accept.
    {
        std::vector<float> h_target(size_t(kMaxK + 1) * size_t(kVocab), 0.0f);
        std::vector<float> h_draft(size_t(kMaxK) * size_t(kHot), 0.0f);
        std::vector<int> h_dids(kMaxK + 1, 0);
        std::vector<int> h_dphys(kMaxK, 0);
        h_dids[0] = 42;
        for (int a = 0; a < kMaxK; ++a) {
            int jp = (a * 1973 + 11) % kHot;
            h_dphys[a] = jp;
            h_dids[a + 1] = h_omap[jp];
            h_draft[size_t(a) * size_t(kHot) + jp] = 1.0f;
            h_target[size_t(a) * size_t(kVocab) + jp] = 1.0f;
        }
        int bonus_phys = 180001; // cold index > 32768
        h_target[size_t(kMaxK) * size_t(kVocab) + bonus_phys] = 1.0f;

        PDX_CHECK(pdx::backend::memcpy_h2d_async(d_draft_hot, h_draft.data(), draft_bytes, stream));
        PDX_CHECK(pdx::backend::stream_sync(stream));
        d_target.upload(h_target.data(), h_target.size());
        d_draft_ids.upload(h_dids.data(), h_dids.size());
        d_draft_phys.upload(h_dphys.data(), h_dphys.size());

        for (int k = 1; k <= kMaxK; ++k) {
            std::vector<float> bonus_row(kVocab, 0.0f);
            bonus_row[bonus_phys] = 1.0f;
            PDX_CHECK(pdx::backend::memcpy_h2d_async(d_target.ptr + size_t(k) * size_t(kVocab), bonus_row.data(), size_t(kVocab) * sizeof(float), stream));
            PDX_CHECK(pdx::backend::stream_sync(stream));
            pdx::sampling::verify_stochastic_n(
                d_draft_ids.ptr, d_draft_phys.ptr, d_draft_hot, kHot, d_target.ptr, kVocab, k,
                d_omap.ptr, d_params.ptr, d_pos.ptr, d_out_count.ptr, d_out_ids, d_cur.ptr,
                d_ws.ptr, ws_bytes, stream);
            int got_cnt = 0;
            std::vector<int> got_ids(k + 1, -1);
            d_out_count.download(&got_cnt, 1, stream);
            PDX_CHECK(pdx::backend::memcpy_d2h_async(got_ids.data(), d_out_ids, size_t(k + 1) * sizeof(int), stream));
            PDX_CHECK(pdx::backend::stream_sync(stream));
            bool ok = (got_cnt == k + 1) && (got_ids[k] == h_omap[bonus_phys]);
            for (int a = 0; a < k; ++a)
                ok = ok && (got_ids[a] == h_dids[a + 1]);
            check_cond(ok);
            // Restore slot k for next iteration
            if (k < kMaxK) {
                int jp = h_dphys[k];
                std::vector<float> restore(kVocab, 0.0f);
                restore[jp] = 1.0f;
                PDX_CHECK(pdx::backend::memcpy_h2d_async(d_target.ptr + size_t(k) * size_t(kVocab), restore.data(), size_t(kVocab) * sizeof(float), stream));
                PDX_CHECK(pdx::backend::stream_sync(stream));
            }
        }
    }

    // 2. Cold winner on rejection residual (phys >= 32768, q=0, p>0) matching CPU FP64 reference.
    {
        constexpr int kTest = 4;
        std::vector<float> h_target(size_t(kTest + 1) * size_t(kVocab), 0.0f);
        std::vector<float> h_draft(size_t(kTest) * size_t(kHot), 0.0f);
        std::vector<int> h_dids(kTest + 1, 0);
        std::vector<int> h_dphys(kTest, 0);
        h_dids[0] = 7;
        for (int a = 0; a < kTest; ++a) {
            int jp = 100 + a;
            h_dphys[a] = jp;
            h_dids[a + 1] = h_omap[jp];
            h_draft[size_t(a) * size_t(kHot) + jp] = 1.0f;
        }
        int cold_a = 150000, cold_b = 200123;
        std::vector<float> p0(kVocab, 0.0f);
        p0[cold_a] = 0.6f;
        p0[cold_b] = 0.4f;
        std::copy(p0.begin(), p0.end(), h_target.begin());
        std::vector<float> q0(h_draft.begin(), h_draft.begin() + kHot);
        int exp_phys = cpu_pick_residual(p0, q0, kHot, false, uint64_t(h_pos), 0);

        PDX_CHECK(pdx::backend::memcpy_h2d_async(d_draft_hot, h_draft.data(), size_t(kTest) * size_t(kHot) * sizeof(float), stream));
        PDX_CHECK(pdx::backend::stream_sync(stream));
        d_target.upload(h_target.data(), h_target.size());
        d_draft_ids.upload(h_dids.data(), h_dids.size());
        d_draft_phys.upload(h_dphys.data(), h_dphys.size());

        pdx::sampling::verify_stochastic_n(
            d_draft_ids.ptr, d_draft_phys.ptr, d_draft_hot, kHot, d_target.ptr, kVocab, kTest,
            d_omap.ptr, d_params.ptr, d_pos.ptr, d_out_count.ptr, d_out_ids, d_cur.ptr,
            d_ws.ptr, ws_bytes, stream);
        int got_cnt = 0;
        int got_id0 = -1;
        d_out_count.download(&got_cnt, 1, stream);
        PDX_CHECK(pdx::backend::memcpy_d2h_async(&got_id0, d_out_ids, sizeof(int), stream));
        PDX_CHECK(pdx::backend::stream_sync(stream));
        check_cond(got_cnt == 1 && got_id0 == h_omap[exp_phys]);
    }

    // 3. Full-vocab (202048) draft vs target rejection residual check (slot 0 accepts, slot 1 rejects).
    {
        constexpr int kTest = 4;
        std::vector<float> h_target(size_t(kTest + 1) * size_t(kVocab), 0.0f);
        std::vector<float> h_draft(size_t(kTest) * size_t(kVocab), 0.0f);
        std::vector<int> h_dids(kTest + 1, 0);
        std::vector<int> h_dphys(kTest, 0);
        h_dids[0] = 9;
        int p0_idx = 190010;
        h_dphys[0] = p0_idx;
        h_dids[1] = h_omap[p0_idx];
        h_draft[p0_idx] = 1.0f;
        h_target[p0_idx] = 1.0f;
        int p1_d = 12345, p1_a = 160000, p1_b = 199999;
        h_dphys[1] = p1_d;
        h_dids[2] = h_omap[p1_d];
        h_draft[size_t(kVocab) + p1_d] = 1.0f;
        h_target[size_t(kVocab) + p1_a] = 0.25f;
        h_target[size_t(kVocab) + p1_b] = 0.75f;
        std::vector<float> p1_row(h_target.begin() + kVocab, h_target.begin() + 2 * kVocab);
        std::vector<float> q1_row(h_draft.begin() + kVocab, h_draft.begin() + 2 * kVocab);
        int exp_phys = cpu_pick_residual(p1_row, q1_row, kVocab, false, uint64_t(h_pos), 1);

        d_draft_full.upload(h_draft.data(), h_draft.size());
        d_target.upload(h_target.data(), h_target.size());
        d_draft_ids.upload(h_dids.data(), h_dids.size());
        d_draft_phys.upload(h_dphys.data(), h_dphys.size());

        pdx::sampling::verify_stochastic_n(
            d_draft_ids.ptr, d_draft_phys.ptr, d_draft_full.ptr, kVocab, d_target.ptr, kVocab, kTest,
            d_omap.ptr, d_params.ptr, d_pos.ptr, d_out_count.ptr, d_out_ids, d_cur.ptr,
            d_ws.ptr, ws_bytes, stream);
        int got_cnt = 0;
        int got_ids[2]{-1, -1};
        d_out_count.download(&got_cnt, 1, stream);
        PDX_CHECK(pdx::backend::memcpy_d2h_async(got_ids, d_out_ids, 2 * sizeof(int), stream));
        PDX_CHECK(pdx::backend::stream_sync(stream));
        check_cond(got_cnt == 2 && got_ids[0] == h_dids[1] && got_ids[1] == h_omap[exp_phys]);
    }

    // Verify zero corrupted canary bytes around draft_probs and out_ids.
    auto count_bad_canary = [&](const DevBuf<uint8_t> &buf, size_t payload_bytes) {
        std::vector<uint8_t> head(kGuard), tail(kGuard);
        PDX_CHECK(pdx::backend::memcpy_d2h_async(head.data(), buf.ptr, kGuard, stream));
        PDX_CHECK(pdx::backend::memcpy_d2h_async(tail.data(), buf.ptr + kGuard + payload_bytes, kGuard, stream));
        PDX_CHECK(pdx::backend::stream_sync(stream));
        int bad = 0;
        for (uint8_t b : head) if (b != kCanary) ++bad;
        for (uint8_t b : tail) if (b != kCanary) ++bad;
        return bad;
    };
    canary_corrupted += count_bad_canary(d_draft_guarded, draft_bytes);
    canary_corrupted += count_bad_canary(d_out_ids_guarded, out_ids_bytes);

    bool ok = (checks_passed == checks_total) && (canary_corrupted == 0);
    std::ostringstream ss;
    ss << "{\"schema_version\":1,\"suite\":\"verify_stochastic_202k\",\"status\":\""
       << (ok ? "PASS" : "FAIL") << "\",\"backend\":\"" << inv.backend
       << "\",\"arch\":";
    std::string aq; pdx::quote(aq, pdx::compiled_arch_str()); ss << aq;
    ss << ",\"vocab_size\":" << kVocab
       << ",\"hot_vocab_size\":" << kHot
       << ",\"checks_passed\":" << checks_passed
       << ",\"checks_total\":" << checks_total
       << ",\"canary_corrupted_bytes\":" << canary_corrupted << "}";
    return ss.str();
}

} // namespace pdx::primitives

int main(int argc, char **argv) {
    using namespace pdx::primitives;
    uint64_t seed = 0x50445834ULL;
    int inject_idx = -1;
    bool microbench = false;
    bool stochastic_mc = false;
    bool verify_stochastic_202k = false;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--seed" && i + 1 < argc)
            seed = std::stoull(argv[++i]);
        else if (a == "--inject-1mad-bitflip" && i + 1 < argc)
            inject_idx = std::stoi(argv[++i]);
        else if (a == "--microbench")
            microbench = true;
        else if (a == "--stochastic-mc")
            stochastic_mc = true;
        else if (a == "--verify-stochastic-202k")
            verify_stochastic_202k = true;
        else if (a == "--json-out" && i + 1 < argc)
            json_out = argv[++i];
        else {
            std::cerr << "usage: paradox-primitives [--seed U64] [--microbench|--stochastic-mc|--verify-stochastic-202k] [--json-out PATH] [--inject-1mad-bitflip IDX]\n";
            return 2;
        }
    }

    pdx::DeviceInventory inv = pdx::backend::query_device_inventory(0);
    pdx::ArchProfile prof = pdx::default_compiled_profile();
    std::string status, reason;
    pdx::validate_profile_and_device(prof, inv, status, reason);
    if (status != "ok") {
        std::cerr << pdx::format_l0_inventory_json(inv, &prof, status, reason) << "\n";
        return 2;
    }

    if (microbench || stochastic_mc || verify_stochastic_202k) {
        pdx::backend::Stream stream{};
        PDX_CHECK(pdx::backend::stream_create_nonblocking(&stream));
        std::string receipt = verify_stochastic_202k
                                  ? run_verify_stochastic_202k(inv, seed, stream)
                                  : (stochastic_mc ? run_stochastic_mc(inv, seed, stream) : run_microbench(inv, seed, stream));
        PDX_CHECK(pdx::backend::stream_destroy(stream));
        if (!json_out.empty()) {
            std::ofstream out(json_out, std::ios::binary | std::ios::trunc);
            out << receipt << "\n";
        }
        std::cout << receipt << "\n";
        return receipt.find("\"status\":\"PASS\"") != std::string::npos ? 0 : 1;
    }

    pdx::backend::OpDispatchTable ops = pdx::backend::resolve_dispatch(prof);
    pdx::backend::Stream stream{};
    PDX_CHECK(pdx::backend::stream_create_nonblocking(&stream));

    std::vector<TestResult> results;
    results.push_back(test_1mad_exhaustive(seed, inject_idx, stream));
    results.push_back(test_q6_unpack_and_dot(seed, stream));
    results.push_back(test_folded_q8_and_linear_proj(seed, ops, stream));
    results.push_back(test_v2_kv_quant_rings(seed, stream));
    results.push_back(test_bf16_fp16_rsqrt_sweep(seed, stream));
    results.push_back(test_gdn_state_update_and_rollback(seed, ops, stream));
    results.push_back(test_causal_split_kv_perturbation(seed, ops, stream));
    results.push_back(test_graph_capture_and_replay(seed, ops, stream));

    PDX_CHECK(pdx::backend::stream_destroy(stream));

    std::string receipt = build_json_receipt(inv, seed, inject_idx, results);
    if (!json_out.empty()) {
        std::ofstream out(json_out, std::ios::binary | std::ios::trunc);
        out << receipt << "\n";
    }
    std::cout << receipt << "\n";

    bool all_ok = std::all_of(results.begin(), results.end(), [](const auto &r) { return r.passed; });
    return all_ok ? 0 : 1;
}
