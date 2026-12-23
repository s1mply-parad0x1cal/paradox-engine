#pragma once
#include "../backends/backend.h"
#include "pdx_v2_kernels.cuh"

namespace pdx::gemma_attn {

// Each pointer is a separate, aligned slice of HYBRID_STATE or SCRATCHPAD.
// The assistant reads the last trunk layer of each kind, never a pending row.
struct Cache {
    uint8_t *swa, *global, *swa_pending, *global_pending, *stage;
    float *partial;
    int context;
};

constexpr int kWindow = 1024, kPending = 9, kHeads = 16;
constexpr int kSwaBytes = 4352, kGlobalBytes = 544;
constexpr int kMaxSplits = 128;
constexpr int kPartialFloats = kPending * kHeads * kMaxSplits * (512 + 2);
static_assert(kPartialFloats * sizeof(float) == 37896192);

template<int D> struct alignas(16) Row {
    int8_t q[D];
    uint16_t scale[D / 32];
};
static_assert(16 * sizeof(Row<256>) == kSwaBytes && sizeof(Row<512>) == kGlobalBytes);

struct Layer {
    uint8_t *ring, *pending;
    int capacity, bytes;
};

PDX_HD inline int source(int layer) { return layer < 48 ? layer : (layer == 51 ? 47 : 46); }
PDX_HD inline bool global_layer(int layer) { return source(layer) % 6 == 5; }

PDX_HD inline Layer layout(Cache c, int layer, bool tentative) {
    int l = source(layer);
    bool global = global_layer(l);
    int index = global ? l / 6 : l - l / 6;
    int capacity = global ? c.context : kWindow;
    int stride = global ? kGlobalBytes : kSwaBytes;
    uint8_t *ring = global ? c.global : c.swa;
    uint8_t *pending = global ? c.global_pending : c.swa_pending;
    return {ring + size_t(index) * capacity * stride,
            tentative ? pending + size_t(index) * kPending * stride : c.stage, capacity, stride};
}

// FP32 reciprocal of rounded theta^(2i/D), matching the oracle's two
// operations. Proportional RoPE uses the full D as denominator and rotates
// only the first 64 NeoX pairs, separated by 256 dimensions.
static __device__ __constant__ float kSwaFreq[128] = {
    1.000000000e+00f, 9.305720329e-01f, 8.659643531e-01f, 8.058422208e-01f, 7.498942018e-01f, 6.978305578e-01f,
    6.493816376e-01f, 6.042963862e-01f, 5.623413324e-01f, 5.232991576e-01f, 4.869675338e-01f, 4.531583488e-01f,
    4.216965139e-01f, 3.924189806e-01f, 3.651741445e-01f, 3.398208320e-01f, 3.162277639e-01f, 2.942727208e-01f,
    2.738419771e-01f, 2.548296750e-01f, 2.371373624e-01f, 2.206733972e-01f, 2.053525001e-01f, 1.910952926e-01f,
    1.778279394e-01f, 1.654817015e-01f, 1.539926529e-01f, 1.433012635e-01f, 1.333521456e-01f, 1.240937710e-01f,
    1.154782027e-01f, 1.074607819e-01f, 1.000000015e-01f, 9.305720031e-02f, 8.659642935e-02f, 8.058421314e-02f,
    7.498941571e-02f, 6.978305429e-02f, 6.493816525e-02f, 6.042964384e-02f, 5.623412877e-02f, 5.232991278e-02f,
    4.869675264e-02f, 4.531583562e-02f, 4.216964915e-02f, 3.924189880e-02f, 3.651741147e-02f, 3.398208320e-02f,
    3.162277862e-02f, 2.942727320e-02f, 2.738419548e-02f, 2.548296750e-02f, 2.371373586e-02f, 2.206734009e-02f,
    2.053525113e-02f, 1.910953037e-02f, 1.778279431e-02f, 1.654817164e-02f, 1.539926510e-02f, 1.433012541e-02f,
    1.333521493e-02f, 1.240937691e-02f, 1.154781971e-02f, 1.074607857e-02f, 9.999999776e-03f, 9.305720218e-03f,
    8.659643121e-03f, 8.058422245e-03f, 7.498942316e-03f, 6.978305988e-03f, 6.493816618e-03f, 6.042964291e-03f,
    5.623413250e-03f, 5.232991185e-03f, 4.869675264e-03f, 4.531583749e-03f, 4.216964822e-03f, 3.924189601e-03f,
    3.651741426e-03f, 3.398208413e-03f, 3.162277862e-03f, 2.942727180e-03f, 2.738419687e-03f, 2.548296703e-03f,
    2.371373819e-03f, 2.206734149e-03f, 2.053525066e-03f, 1.910952851e-03f, 1.778279431e-03f, 1.654817141e-03f,
    1.539926510e-03f, 1.433012658e-03f, 1.333521446e-03f, 1.240937854e-03f, 1.154782018e-03f, 1.074607833e-03f,
    1.000000047e-03f, 9.305721032e-04f, 8.659643354e-04f, 8.058422245e-04f, 7.498941850e-04f, 6.978305755e-04f,
    6.493816618e-04f, 6.042963942e-04f, 5.623413017e-04f, 5.232990952e-04f, 4.869675031e-04f, 4.531583400e-04f,
    4.216964880e-04f, 3.924189950e-04f, 3.651741135e-04f, 3.398208064e-04f, 3.162277862e-04f, 2.942727297e-04f,
    2.738419571e-04f, 2.548296761e-04f, 2.371373848e-04f, 2.206734207e-04f, 2.053524950e-04f, 1.910952997e-04f,
    1.778279402e-04f, 1.654817170e-04f, 1.539926452e-04f, 1.433012658e-04f, 1.333521504e-04f, 1.240937709e-04f,
    1.154781930e-04f, 1.074607790e-04f,
};
static __device__ __constant__ float kGlobalFreq[64] = {
    1.000000000e+00f, 9.474635124e-01f, 8.976871371e-01f, 8.505258560e-01f, 8.058422208e-01f, 7.635061145e-01f,
    7.233941555e-01f, 6.853895783e-01f, 6.493816376e-01f, 6.152654290e-01f, 5.829415321e-01f, 5.523158312e-01f,
    5.232991576e-01f, 4.958068132e-01f, 4.697588682e-01f, 4.450793862e-01f, 4.216965139e-01f, 3.995420635e-01f,
    3.785515428e-01f, 3.586637676e-01f, 3.398208320e-01f, 3.219678402e-01f, 3.050527871e-01f, 2.890264094e-01f,
    2.738419771e-01f, 2.594552636e-01f, 2.458243966e-01f, 2.329096496e-01f, 2.206733972e-01f, 2.090799958e-01f,
    1.980956793e-01f, 1.876884252e-01f, 1.778279394e-01f, 1.684854925e-01f, 1.596338600e-01f, 1.512472630e-01f,
    1.433012635e-01f, 1.357727200e-01f, 1.286396980e-01f, 1.218814254e-01f, 1.154782027e-01f, 1.094113812e-01f,
    1.036632955e-01f, 9.821718186e-02f, 9.305720031e-02f, 8.816830814e-02f, 8.353625983e-02f, 7.914755493e-02f,
    7.498941571e-02f, 7.104974240e-02f, 6.731703877e-02f, 6.378044188e-02f, 6.042964384e-02f, 5.725487694e-02f,
    5.424690619e-02f, 5.139696971e-02f, 4.869675264e-02f, 4.613839835e-02f, 4.371444881e-02f, 4.141784459e-02f,
    3.924189880e-02f, 3.718026727e-02f, 3.522694483e-02f, 3.337624669e-02f,
};

template<int D>
PDX_DEVICE void rotate(float (&x)[D / 32], int pos) {
    constexpr int pairs = D == 512 ? 64 : 128;
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < pairs / 32; ++i) {
        int pair = lane + 32 * i;
        float angle = float(pos) * (D == 512 ? kGlobalFreq[pair] : kSwaFreq[pair]);
        float s, c;
        v2::v2_sincos(angle, s, c);
        float a = x[i], b = x[i + D / 64];
        x[i] = a * c - b * s;
        x[i + D / 64] = b * c + a * s;
    }
}

PDX_DEVICE uint16_t fp16(float x) {
#if defined(__CUDACC__)
    return __half_as_ushort(__float2half_rn(x));
#elif defined(__HIP_DEVICE_COMPILE__)
    union { _Float16 f; uint16_t u; } v{static_cast<_Float16>(x)};
    return v.u;
#else
    (void)x;
    return 0;
#endif
}

// One warp per head. K=V means the global slot stores the RMS-normalized
// value only. Applying K gain or p-RoPE before quantization changes both K,V.
template<int D>
__global__ void prepare_k(float *q, const float *k, const float *v, const uint16_t *qgain,
                          const uint16_t *kgain, Row<D> *pending, int pos, int start, int stride) {
    constexpr int kv_heads = D == 512 ? 1 : 8;
    constexpr int cache_heads = D == 512 ? 1 : 16;
    int row = blockIdx.y, lane = threadIdx.x & 31;
    int index = blockIdx.x * 4 + threadIdx.x / 32;
    bool query = q && index < kHeads;
    int head = query ? index : index - (q ? kHeads : 0);
    if (!query && (!k || head >= cache_heads)) return;
    bool value = !query && (D == 512 || head >= kv_heads);
    int pitch = stride ? stride : (query ? kHeads : kv_heads) * D;
    const float *input = query ? q : (head < kv_heads ? k : v);
    const uint16_t *gain = query ? qgain : kgain;
    int offset = row * pitch + (query ? head : head % kv_heads) * D + lane;
    float x[D / 32], sum = 0;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        x[i] = input[offset + 32 * i];
        sum += x[i] * x[i];
    }
    float inv = rsqrtf(v2::v2_warp_sum(sum) / D + 1.e-6f);
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        x[i] *= inv;
        if (!value) x[i] *= v2::v2_from_bf(gain[lane + 32 * i]);
    }
    if (!value) rotate<D>(x, pos + start + row);
    if (query) {
#pragma unroll
        for (int i = 0; i < D / 32; ++i) q[offset + 32 * i] = x[i];
        return;
    }
    Row<D> *dst = pending + (start + row) * cache_heads + head;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        float peak = v2::v2_warp_max(fabsf(x[i]));
        uint16_t scale = fp16(peak / 127.f);
        float multiplier = scale ? 127.f / peak : 0.f;
        dst->q[lane + 32 * i] = int8_t(__float2int_rn(fminf(127.f, fmaxf(-127.f, x[i] * multiplier))));
        if (!lane) dst->scale[i] = scale;
    }
}

// The caller supplies Q,K,V pointers to the first row of this tile. start
// indexes the entire staged span, not the local QKV buffer. For an image,
// prepare all K,V tiles first, then process Q in tiles with null K,V.
inline void prepare(Cache c, int layer, int pos, int rows, int start, float *q, const float *k,
                    const float *v, const uint16_t *qgain, const uint16_t *kgain, bool tentative,
                    backend::Stream stream, int stride = 0) {
    auto a = layout(c, layer, tentative);
    if (layer >= 48) k = nullptr;
    int n = (q ? kHeads : 0) + (k ? (global_layer(layer) ? 1 : 16) : 0);
    if (!n || !rows) return;
    dim3 grid((n + 3) / 4, rows);
    if (global_layer(layer))
        prepare_k<512><<<grid, 128, 0, stream>>>(q, k, v, qgain, kgain,
            reinterpret_cast<Row<512> *>(a.pending), pos, start, stride);
    else
        prepare_k<256><<<grid, 128, 0, stream>>>(q, k, v, qgain, kgain,
            reinterpret_cast<Row<256> *>(a.pending), pos, start, stride);
}

struct Span {
    int pos, start, total;
    bool draft, image;
    PDX_DEVICE void range(int t, bool global, int &lo, int &hi) const {
        // Trunk includes self. A draft attends the committed prefix excluding
        // its root. A single contiguous image extends either causal mask in
        // both directions (including 1120 > W).
        int end = draft ? pos : pos + start + t + 1;
        lo = global ? 0 : max(0, end - kWindow);
        hi = end;
        if (image) {
            lo = min(lo, pos);
            hi = pos + total;
        }
        int count = hi - lo;
        hi = lo + count * (int(blockIdx.z) + 1) / int(gridDim.z);
        lo += count * int(blockIdx.z) / int(gridDim.z);
    }
};

template<int D>
PDX_DEVICE const Row<D> *read_row(Layer a, int pos, int t) {
    const uint8_t *p = t < pos ? a.ring + size_t(t % a.capacity) * a.bytes
                              : a.pending + size_t(t - pos) * a.bytes;
    return reinterpret_cast<const Row<D> *>(p);
}

template<int D>
PDX_DEVICE float unpack(const Row<D> *p, int i) {
    return float(p->q[i]) * v2::v2_fp16_to_f32(p->scale[i / 32]);
}

template<int D>
struct Acc {
    float peak = -FLT_MAX, mass = 0.f;
    float output[D / 32] = {};
    PDX_DEVICE float add_score(float dot) {
        float score = v2::v2_warp_sum(dot); // Gemma4 uses scale 1.
        float next = fmaxf(peak, score);
        float decay = expf(peak - next);
        float w = expf(score - next);
        peak = next;
        mass = mass * decay + w;
#pragma unroll
        for (int i = 0; i < D / 32; ++i) output[i] *= decay;
        return w;
    }
    PDX_DEVICE void store(float *buf, int row, int head) const {
        int lane = threadIdx.x & 31;
        buf += ((row * kHeads + head) * gridDim.z + blockIdx.z) * (D + 2);
#pragma unroll
        for (int i = 0; i < D / 32; ++i) buf[lane + i * 32] = output[i];
        if (!lane) {
            buf[D] = peak;
            buf[D+1] = mass;
        }
    }
};

__global__ void swa_k(Layer a, Span span, const float *q, int stride, float *partial) {
    int row = blockIdx.y, head = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    float query[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = q[row * stride + head * 256 + lane + i * 32];
    int lo, hi;
    span.range(row, false, lo, hi);
    Acc<256> acc;
    for (int t = lo; t < hi; ++t) {
        auto *key = read_row<256>(a, span.pos, t) + head / 2;
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot += query[i] * unpack(key, lane + 32 * i);
        float w = acc.add_score(dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc.output[i] += w * unpack(key + 8, lane + 32 * i);
    }
    acc.store(partial, row, head);
}

// Eight waves cooperate on eight Q heads and eight keys per tile. Each
// global Q8 slot is decoded and rotated once for all eight heads. Within a
// wave each vector load from LDS visits 32 distinct banks.
__global__ void global_k(Layer a, Span span, const float *q, int stride,
                         const uint16_t *kgain, float *partial) {
    __shared__ float keys[8][512], values[8][512];
    int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    int row = blockIdx.y, head = blockIdx.x * 8 + wave;
    int lo, hi;
    span.range(row, true, lo, hi);
    float query[16], gain[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        query[i] = q[row * stride + head * 512 + lane + i * 32];
        gain[i] = v2::v2_from_bf(kgain[lane + i * 32]);
    }
    Acc<512> acc;
    for (int base = lo; base < hi; base += 8) {
        __syncthreads();
        int t = base + wave;
        if (t < hi) {
            auto *p = read_row<512>(a, span.pos, t);
            float key[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float x = unpack(p, lane + i * 32);
                values[wave][lane + i * 32] = x;
                key[i] = x * gain[i];
            }
            rotate<512>(key, t);
#pragma unroll
            for (int i = 0; i < 16; ++i) keys[wave][lane + i * 32] = key[i];
        }
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < min(8, hi - base); ++j) {
            float dot = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) dot += query[i] * keys[j][lane + i * 32];
            float w = acc.add_score(dot);
#pragma unroll
            for (int i = 0; i < 16; ++i) acc.output[i] += w * values[j][lane + i * 32];
        }
    }
    acc.store(partial, row, head);
}

// A group always folds 16 consecutive logical splits in ascending order.
// Decode computes all splits independently for occupancy, while prefill
// computes the group in registers. Identical grouping makes the result
// independent of the number of queries in a submitted prefix.
constexpr int kGroup = 16;

template<int N>
PDX_DEVICE void fold(float &peak, float &mass, float (&sum)[N],
                     float next_peak, float next_mass, const float (&next)[N]) {
    float m = fmaxf(peak, next_peak);
    float a = expf(peak - m), b = expf(next_peak - m);
    peak = m;
    mass = a * mass + b * next_mass;
#pragma unroll
    for (int i = 0; i < N; ++i) sum[i] = a * sum[i] + b * next[i];
}

// Each CTA owns a distinct group. Its first slot can be overwritten after
// the last read; the final reduce strides over all other slots.
__global__ void fold_k(float *partial) {
    int lane = threadIdx.x;
    float *p = partial + blockIdx.x * kGroup * 514;
    float sum[2] = {}, peak = -FLT_MAX, mass = 0.f;
#pragma unroll 1
    for (int j = 0; j < kGroup; ++j) {
        float *s = p + j * 514;
        float next[2] = {s[lane], s[lane + 256]};
        fold(peak, mass, sum, s[512], s[513], next);
    }
    __syncthreads();
    p[lane] = sum[0];
    p[lane + 256] = sum[1];
    if (!lane) {
        p[512] = peak;
        p[513] = mass;
    }
}

// Each 256-thread CTA has eight waves, two heads per wave. Each CTA
// caches eight shared Q8_0 keys plus values as 2 x 8 x 512 FP32 in 32 KiB
// of LDS. Prefill uses 2 rows x 8 heads, decode 1 row x 16 heads. Each
// float4 fragment contributes to both heads before the next LDS read.
// Round split
// boundaries in units of eight keys, so grouping adjacent queries does
// not change the block softmax order (including causal and image tails).
template<bool Tile>
__global__ __launch_bounds__(256) void global_tile_k(Layer a, Span span, const float *q, int stride,
                                                     const uint16_t *kgain, float *partial, int rows) {
    constexpr int nr = Tile ? 2 : 1, nh = 16 / nr, group = Tile ? kGroup : 1;
    __shared__ float4 keys[8][4][32], values[8][4][32];
    int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    int row = blockIdx.y * nr, head = blockIdx.x * nh + (wave * 2) % nh;
    int r = min(row + (wave * 2) / nh, rows - 1);
    int end = span.pos + (span.image ? span.total : span.start + row + 1);
    int last = end + int(Tile && !span.image && row + 1 < rows);
    int limit = end + (span.image ? 0 : r - row);
    int splits = gridDim.z * group;
    float query[2][16], gain[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        gain[i] = v2::v2_from_bf(kgain[lane + i * 32]);
        query[0][i] = q[r * stride + head * 512 + lane + i * 32];
        query[1][i] = q[r * stride + (head+1) * 512 + lane + i * 32];
    }
    Acc<512> combined[2];
#pragma unroll 1
    for (int s = blockIdx.z * group; s < (int(blockIdx.z) + 1) * group; ++s) {
        int first = ((end + 7) / 8) * s / splits;
        int stop = ((last + 7) / 8) * (s+1) / splits;
        int lo = ((limit + 7) / 8) * s / splits;
        int hi = ((limit + 7) / 8) * (s+1) / splits;
        Acc<512> acc[2];
        for (int tile = first; tile < stop; ++tile) {
            __syncthreads();
            int t = tile * 8 + wave;
            auto *p = read_row<512>(a, span.pos, min(t, last-1));
            float key[16], val[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float x = unpack(p, lane + i * 32);
                val[i] = x;
                key[i] = x * gain[i];
            }
            rotate<512>(key, t);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j = i * 4;
                keys[wave][i][lane] = make_float4(key[j],key[j+1],key[j+2],key[j+3]);
                values[wave][i][lane] = make_float4(val[j],val[j+1],val[j+2],val[j+3]);
            }
            __syncthreads();
            if (tile < lo || tile >= hi) continue;
            float dot[2][8] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float4 v = keys[j][i][lane];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        dot[h][j] = fmaf(query[h][4*i], v.x, dot[h][j]);
                        dot[h][j] = fmaf(query[h][4*i+1], v.y, dot[h][j]);
                        dot[h][j] = fmaf(query[h][4*i+2], v.z, dot[h][j]);
                        dot[h][j] = fmaf(query[h][4*i+3], v.w, dot[h][j]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float peak = acc[h].peak;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float score = v2::v2_warp_sum(dot[h][j]);
                    dot[h][j] = tile * 8 + j < limit ? score : -FLT_MAX;
                    peak = fmaxf(peak, dot[h][j]);
                }
                float decay = expf(acc[h].peak - peak);
                acc[h].peak = peak;
                acc[h].mass *= decay;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot[h][j] = expf(dot[h][j] - peak);
                    acc[h].mass += dot[h][j];
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[h].output[i] *= decay;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float4 v = values[j][i][lane];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float *p = acc[h].output + 4*i;
                        p[0] = fmaf(dot[h][j], v.x, p[0]);
                        p[1] = fmaf(dot[h][j], v.y, p[1]);
                        p[2] = fmaf(dot[h][j], v.z, p[2]);
                        p[3] = fmaf(dot[h][j], v.w, p[3]);
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (Tile)
                fold(combined[h].peak, combined[h].mass, combined[h].output, acc[h].peak, acc[h].mass, acc[h].output);
            else
                combined[h] = acc[h];
        }
    }
    if (row + (wave * 2) / nh < rows) {
        combined[0].store(partial, r, head);
        combined[1].store(partial, r, head+1);
    }
}

template<int D, int Step = 1>
__global__ void reduce_k(const float *partial, int splits, float *out) {
    __shared__ float weights[kMaxSplits];
    int id = blockIdx.x, i = threadIdx.x;
    partial += id * splits * Step * (D + 2);
    float m = i < splits ? partial[i * Step * (D + 2) + D] : -FLT_MAX;
    float l = i < splits ? partial[i * Step * (D + 2) + D + 1] : 0.f;
    float peak = v2::v2_block_max<256>(m);
    float weight = l > 0 ? expf(m - peak) : 0.f;
    if (i < splits) weights[i] = weight;
    float mass = v2::v2_block_sum<256>(weight * l);
    float acc[D / 256] = {};
    for (int s = 0; s < splits; ++s) {
#pragma unroll
        for (int j = 0; j < D / 256; ++j)
            acc[j] += weights[s] * partial[s * Step * (D + 2) + i + j * 256];
    }
#pragma unroll
    for (int j = 0; j < D / 256; ++j)
        out[id * D + i + j * 256] = mass > 0.f ? acc[j] / mass : 0.f;
}

enum class AttentionRole { Prefill, DecodeVerify };

// 0 = legacy, 1 = cutoff diagnostic, 2 = forced diagnostic, 3 = role dispatch.
#ifndef PDX_GEMMA_R2
#define PDX_GEMMA_R2 3
#define PDX_R2_SCALE 1
#define PDX_R2_V32 1
#endif
#if PDX_GEMMA_R2
#include "gemma_attention_r2.cuh"
#endif

// A short prefill tail must use the same reductions as a full prefill.
// All decode and verification widths share a schedule. Bound each launch by
// the frozen [9,16,128,514] partial scratch even at 512 rows of prefill.
inline void attend(Cache c, int layer, int pos, int rows, int start, int total, const float *q,
                   const uint16_t *kgain, float *out, bool tentative, bool image,
                   backend::Stream stream, int stride = 0, bool paced = false,
                   AttentionRole role = AttentionRole::Prefill) {
    auto a = layout(c, layer, tentative);
    bool global = global_layer(layer);
    int width = global ? 8192 : 4096;
    if (!stride) stride = width;
#if PDX_GEMMA_R2 == 3
    if (global && role == AttentionRole::Prefill && !tentative && layer < 48)
        return attend_r2(c, layer, pos, rows, start, total, q, kgain, out, tentative, image, stream, stride, paced);
#else
    (void)role;
#endif
    while (rows > 0) {
        int p = pos + start;
#if PDX_GEMMA_R2 == 1 || PDX_GEMMA_R2 == 2
        if (global && (PDX_GEMMA_R2 == 2 || (layer < 48 && rows >= 16)))
            return attend_r2(c, layer, pos, rows, start, total, q, kgain, out, tentative, image, stream, stride, paced);
#endif
#if PDX_GEMMA_R2 == 3 || (PDX_GEMMA_R2 == 1 && !defined(PDX_R3_DEPTH_CONTROL))
        int splits = global ? kMaxSplits : 16;
#else
        int splits = global ? (p < 4096 ? 16 : p < 32768 ? 64 : kMaxSplits) : 16;
#endif
        bool grouped = global && layer < 48 && p >= 4096;
        bool tile = grouped && rows >= 16;
        int physical = tile ? splits / kGroup : splits;
        int count = std::min(rows, kPartialFloats / (physical * kHeads * (width / kHeads + 2)));
        if (global && p < 32768) count = std::min(count, (p < 4096 ? 4096 : 32768) - p);
        // Bound the number of in-flight attention pairs on shared displays.
        // Non-coexist launches use the entire frozen 9*128 partial budget:
        // 288 rows at 4 physical groups, 144 at 8, no arena aliasing.
        if (tile && paced) {
            int depth = pos + total;
            int cap = depth <= 33792 ? 128 : depth <= 66560 ? 64 : depth <= 132096 ? 32 : 16;
            count = std::min(count, cap);
        }
        Span span{pos, start, total, layer >= 48, image};
        if (tile) {
            global_tile_k<true><<<dim3(2, (count+1)/2, physical), 256, 0, stream>>>(a, span, q, stride, kgain, c.partial, count);
            reduce_k<512><<<count * kHeads, 256, 0, stream>>>(c.partial, physical, out);
            if (paced) PDX_CHECK(backend::stream_sync(stream));
        } else if (global) {
            if (grouped) {
                global_tile_k<false><<<dim3(1, count, splits), 256, 0, stream>>>(a, span, q, stride, kgain, c.partial, count);
                fold_k<<<count * kHeads * (splits / kGroup), 256, 0, stream>>>(c.partial);
                reduce_k<512, kGroup><<<count * kHeads, 256, 0, stream>>>(c.partial, splits / kGroup, out);
            } else {
                global_k<<<dim3(2, count, splits), 256, 0, stream>>>(a, span, q, stride, kgain, c.partial);
                reduce_k<512><<<count * kHeads, 256, 0, stream>>>(c.partial, splits, out);
            }
        } else {
            swa_k<<<dim3(4, count, splits), 128, 0, stream>>>(a, span, q, stride, c.partial);
            reduce_k<256><<<count * kHeads, 256, 0, stream>>>(c.partial, splits, out);
        }
        q += count * stride;
        out += count * width;
        rows -= count;
        start += count;
    }
}

PDX_DEVICE void copy_slot(Layer a, int pos, int row, int count) {
    // A 1120-patch bidirectional image can span the SWA ring more than
    // once. Copy only the newest W slots to avoid racing the first 96.
    if (row >= count || row < count - a.capacity) return;
    auto *dst = reinterpret_cast<uint4 *>(a.ring + size_t((pos + row) % a.capacity) * a.bytes);
    auto *src = reinterpret_cast<const uint4 *>(a.pending + size_t(row) * a.bytes);
    for (int i = threadIdx.x; i < a.bytes / 16; i += blockDim.x) dst[i] = src[i];
}

__global__ void commit_k(Layer a, int pos, int total) {
    copy_slot(a, pos, blockIdx.x, total);
}

inline void commit(Cache c, int layer, int pos, int total, backend::Stream stream) {
    if (total && layer < 48)
        commit_k<<<total, 128, 0, stream>>>(layout(c, layer, false), pos, total);
}

__global__ void accept_k(Cache c, int pos, int count, const int *device_count) {
    copy_slot(layout(c, blockIdx.y, true), pos, blockIdx.x, device_count ? *device_count : count);
}

inline void accept(Cache c, int pos, int count, const int *device_count, backend::Stream stream) {
    if (device_count || count)
        accept_k<<<dim3(device_count ? kPending : count, 48), 128, 0, stream>>>(c, pos, count, device_count);
}

} // namespace pdx::gemma_attn
