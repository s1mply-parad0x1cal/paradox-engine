#pragma once
#include "../runtime/ops.cuh"
namespace pdx::runtime {
// Same 34 bytes per group of 32 as Q8_0. Separate the aligned packed quads
// from the FP16 scale plane inside each ring row for aligned DP4A loads.
struct KvRow {int code[4][64];U16 scale[4][8];};
static_assert(sizeof(KvRow)==1088);
struct Kv {
    KvRow *k,*v,*tk,*tv;
    int kv_heads = 4;
    PDX_HD size_t row_bytes() const { return size_t(kv_heads) * 272; }
    PDX_HD const uint8_t *row_ptr(const KvRow *ring, const KvRow *tail, int pos, int absolute, int context) const {
        const uint8_t *base = reinterpret_cast<const uint8_t *>(absolute < pos ? ring : tail);
        const size_t idx = size_t(absolute < pos ? (absolute & (context - 1)) : (absolute - pos));
        return base + idx * row_bytes();
    }
    PDX_HD uint8_t *raw_ptr(KvRow *base, size_t idx) const {
        return reinterpret_cast<uint8_t *>(base) + idx * row_bytes();
    }
    PDX_HD const int *code_ptr(const uint8_t *row, int h) const {
        return reinterpret_cast<const int *>(row) + h * 64;
    }
    PDX_HD int *code_ptr(uint8_t *row, int h) const {
        return reinterpret_cast<int *>(row) + h * 64;
    }
    PDX_HD const U16 *scale_ptr(const uint8_t *row, int h) const {
        return reinterpret_cast<const U16 *>(row + size_t(kv_heads) * 256) + h * 8;
    }
    PDX_HD U16 *scale_ptr(uint8_t *row, int h) const {
        return reinterpret_cast<U16 *>(row + size_t(kv_heads) * 256) + h * 8;
    }
};
struct Query {int code[64];float scale[8];};
__global__ void prepare_heads(const float *raw,const U16 *qn,const U16 *kn,
                              const Cursor *cur,int offset,Kv kv,Query *query,AttnShape s,
                              const int32_t *mrope_thw = nullptr) {
    __shared__ float val[256];
    int t=blockIdx.y,h=blockIdx.x,d=threadIdx.x;
    const int nq=s.query_heads,nkv=s.kv_heads,qw=s.query_width(),kvw=s.kv_width(),gq=s.gated_qkv();
    const float *row=raw+t*gq;
    float x=bf(row[h<nq?h*512+d:(h<nq+nkv?2*qw+(h-nq)*256+d:2*qw+kvw+(h-nq-nkv)*256+d)]);
    if(h<nq+nkv) {
        const U16 *gain=h<nq?qn:kn;
        x=bf(x*pdx::portable_rsqrt(block_sum<256>(x*x)/256+1e-6f)*(1.f+from_bf(gain[d])));
        val[d]=x;__syncthreads();
        if(d<64) {
            const int pair=d&31;
            int p_tok=cur->pos+offset+t+reinterpret_cast<const int32_t *>(cur)[8];
            if(mrope_thw) {
                const int comp=(pair%3==1)?1:((pair%3==2&&pair<30)?2:0);
                p_tok=mrope_thw[comp*gridDim.y+t];
            }
            double ang=double(p_tok)*pdx::kRopeFreq1e7[pair];
            float sn, cs;
            pdx::portable_sincos(ang, sn, cs);
            x=bf(bf(x*bf(cs))+bf((d<32?-1.f:1.f)*val[d^32]*bf(sn)));
        }
    }
    __syncthreads();  // RoPE partners in adjacent warps share val.
    float a=fabsf(x);
    for(int st=16;st;st/=2) a=fmaxf(a,__shfl_xor_sync(~0u,a,st));
    float scale=a/127.f;
    int code=scale?__float2int_rn(x*(127.f/a)):0;
    val[d]=float(code);__syncthreads();
    if(d%4==0) {
        int packed=pack_i8x4(int(val[d]),int(val[d+1]),int(val[d+2]),int(val[d+3]));
        if(h<nq) query[t*nq+h].code[d/4]=packed;
        else {
            const bool is_k = (h < nq + nkv);
            const int kh = is_k ? (h - nq) : (h - nq - nkv);
            uint8_t *row_dst = kv.raw_ptr(is_k ? kv.tk : kv.tv, size_t(t + offset));
            kv.code_ptr(row_dst, kh)[d/4] = packed;
        }
    }
    if(d%32==0) {
        if(h<nq) query[t*nq+h].scale[d/32]=scale;
        else {
            const bool is_k = (h < nq + nkv);
            const int kh = is_k ? (h - nq) : (h - nq - nkv);
            uint8_t *row_dst = kv.raw_ptr(is_k ? kv.tk : kv.tv, size_t(t + offset));
            kv.scale_ptr(row_dst, kh)[d/32] = __half_as_ushort(__float2half_rn(scale));
        }
    }
}
// Preserve the graph cursor bound used by the frozen host/verifier.
constexpr int KEY_SEG = 128;
constexpr int SPLIT_KV_KEYS = 512;
struct Partial {
    float mx, sum, val[256];
};

PDX_DEVICE float max_warp(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
    return x;
}
PDX_DEVICE const KvRow *key_row(const KvRow *ring, const KvRow *tail, int pos, int absolute, int context) {
    return absolute < pos ? ring + (absolute & (context - 1)) : tail + (absolute - pos);
}
PDX_DEVICE int4 read_int4(const int *p) {
    return __ldg(reinterpret_cast<const int4 *>(p));
}
PDX_DEVICE int4 shared_int4(const int *p) {
    int4 v;
    unsigned addr = __cvta_generic_to_shared(p);
    asm("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}
PDX_DEVICE int dot8(int4 w0, int4 w1, int4 x0, int4 x1) {
    int d = __dp4a(w0.x, x0.x, 0);
    d = __dp4a(w0.y, x0.y, d);
    d = __dp4a(w0.z, x0.z, d);
    d = __dp4a(w0.w, x0.w, d);
    d = __dp4a(w1.x, x1.x, d);
    d = __dp4a(w1.y, x1.y, d);
    d = __dp4a(w1.z, x1.z, d);
    return __dp4a(w1.w, x1.w, d);
}
template <int QueryGroup, int M>
__global__ void split_decode(Kv kv, const Query *queries, const Cursor *cursor, int offset, bool mtp,
                             Partial *parts, AttnShape s) {
    constexpr int NQ = QueryGroup * M;
    constexpr int threads = 32 * QueryGroup;
    __shared__ __align__(16) int qs[NQ][64];
    static_assert(sizeof(qs) <= 14 * 1024);
    __shared__ float prob[NQ][32], vs[32][8];
    __shared__ int values[32][64];
    __shared__ float qscale_qg6[QueryGroup == 6 ? NQ : 1][8];
    static_assert(sizeof(qs) + sizeof(prob) + sizeof(vs) + sizeof(values) + sizeof(qscale_qg6) <= 32768);
    int h = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int ctx = s.context, nq = s.query_heads;
    int pos = cursor->pos, first = max(int(mtp && pos + offset > 0), pos + offset - (ctx - 1)),
        end = pos + offset + M;
    float query_scale[QueryGroup == 4 ? M : 1];
    if constexpr (QueryGroup == 4) {
        auto *staged = reinterpret_cast<int *>(qs);
        for (int j = tid; j < NQ * 8; j += threads) {
            int q = j / 8;
            staged[j] = __float_as_int(__ldg(&queries[(q / 4) * nq + 4 * h + q % 4].scale[j % 8]));
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < M; ++m)
            query_scale[m] = __int_as_float(staged[m * 32 + lane]);
        __syncthreads();
    } else {
        for (int j = tid; j < NQ * 8; j += threads) {
            int q = j / 8;
            qscale_qg6[q][j % 8] = __ldg(&queries[(q / QueryGroup) * nq + QueryGroup * h + q % QueryGroup].scale[j % 8]);
        }
    }
    for (int j = tid; j < NQ * 16; j += threads) {
        int q = j / 16;
        reinterpret_cast<int4 *>(qs[q])[j % 16] =
            read_int4(&queries[(q / QueryGroup) * nq + QueryGroup * h + q % QueryGroup].code[(j % 16) * 4]);
    }
    float acc[M][8] = {}, high[M], sum[M] = {};
#pragma unroll
    for (int m = 0; m < M; m++)
        high[m] = -CUDART_INF_F;
    __syncthreads();
    // Assign absolute 512-key segments by residue. Across a ring wrap the
    // oldest and newest fragments sharing a residue are visited in time order.
    int epoch = first / SPLIT_KV_KEYS;
    int segment = epoch + (blockIdx.y + gridDim.y - epoch % gridDim.y) % gridDim.y;
    for (int seg = segment; seg <= (end - 1) / SPLIT_KV_KEYS; seg += gridDim.y) {
        int tiles = SPLIT_KV_KEYS / 32;
        int last = min((end - 1) / 32, (seg + 1) * tiles - 1);
        for (int index = max(seg * tiles, first / 32); index <= last; index++) {
            int at = index * 32;
            bool full = at >= max(int(mtp), end - ctx) && at + 31 <= pos + offset;
            for (int r0 = 0; r0 < 32; r0 += threads / 8) {
                int row = r0 + tid / 8, g = tid % 8, absolute = at + row;
                if (row >= 32) break;
                int4 k0{}, k1{};
                float scale = 0;
                if (absolute < end) {
                    const uint8_t *kr = kv.row_ptr(kv.k, kv.tk, pos, absolute, ctx);
                    k0 = read_int4(kv.code_ptr(kr, h) + g * 8);
                    k1 = read_int4(kv.code_ptr(kr, h) + g * 8 + 4);
                    scale = __half2float(__ushort_as_half(kv.scale_ptr(kr, h)[g])) * 0.0625f;
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
#pragma unroll 1
                    for (int head = 0; head < QueryGroup; ++head) {
                        int q = QueryGroup * m + head;
                        float dq = (QueryGroup == 4)
                                       ? __shfl_sync(~0u, query_scale[m], 8 * head + g)
                                       : qscale_qg6[q][g];
                        float score =
                            dot8(k0, k1, shared_int4(&qs[q][g * 8]), shared_int4(&qs[q][g * 8 + 4])) *
                            (scale * dq);
#pragma unroll
                        for (int j = 4; j; j /= 2)
                            score += __shfl_xor_sync(~0u, score, j);
                        if (!g) {
                            int tpos = pos + offset + q / QueryGroup;
                            prob[q][row] = (full || (absolute >= max(int(mtp && tpos > 0), tpos - (ctx - 1)) &&
                                                     absolute <= tpos))
                                               ? score
                                               : -CUDART_INF_F;
                        }
                    }
                }
            }
#pragma unroll
            for (int j = tid; j < 32 * 16; j += threads) {
                int r = j / 16, vec = j % 16, absolute = at + r;
                int4 v{};
                float ds = 0;
                if (absolute < end) {
                    const uint8_t *vr = kv.row_ptr(kv.v, kv.tv, pos, absolute, ctx);
                    v = read_int4(kv.code_ptr(vr, h) + 4 * vec);
                    if (vec < 8)
                        ds = __half2float(__ushort_as_half(kv.scale_ptr(vr, h)[vec]));
                }
                reinterpret_cast<int4 *>(values[r])[vec] = v;
                if (vec < 8)
                    vs[r][vec] = ds;
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < M; m++) {
                float score = prob[m * QueryGroup + warp][lane], mx = fmaxf(high[m], max_warp(score));
                float old = high[m] == mx ? 1.f : pdx::portable_exp(high[m] - mx);
                float p = score == -CUDART_INF_F ? 0 : pdx::portable_exp(score - mx);
                sum[m] = fmaf(old, sum[m], warp_sum(p));
                high[m] = mx;
                prob[m * QueryGroup + warp][lane] = p;
                for (int v = 0; v < 8; v++)
                    acc[m][v] *= old;
            }
            __syncwarp();
#pragma unroll 4
            for (int r = 0; r < 32; r++) {
                int2 pair = reinterpret_cast<const int2 *>(values[r])[lane];
                float ds = vs[r][lane / 4];
#pragma unroll
                for (int m = 0; m < M; m++) {
                    float p = prob[m * QueryGroup + warp][r] * ds;
#pragma unroll
                    for (int v = 0; v < 8; v++) {
                        int packed = v < 4 ? pair.x : pair.y;
                        acc[m][v] = fmaf(p, float(int8_t(unsigned(packed) >> (8 * (v % 4)))), acc[m][v]);
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
        auto &p = parts[((m * nq + h * QueryGroup + warp) * gridDim.y) + blockIdx.y];
        if (!lane) {
            p.mx = high[m];
            p.sum = sum[m];
        }
        for (int b = 0; b < 8; b++)
            p.val[lane * 8 + b] = acc[m][b];
    }
}
// 16 consecutive tokens and their four sibling heads share this entire sweep.
struct alignas(16) GqaTile {
    int q[64][64]; // packed feature quad, query
    union {
        int k[64][32];
        float score[64][32];
        int v[8][256];
    };
    int p[8][64]; // packed key quad, query
    float scale[8][32];
    float old[64], weight[64], dv[8];
};
static_assert(sizeof(GqaTile) <= 28 * 1024);
PDX_DEVICE int transpose_bytes(int a, int b, int c, int d, int n) {
    unsigned lo = __byte_perm(a, b, 0x4440 + n * 0x11);
    unsigned hi = __byte_perm(c, d, 0x4440 + n * 0x11);
    return __byte_perm(lo, hi, 0x5410);
}
PDX_DEVICE int rescale_bytes(int w, float scale) {
    return pack_i8x4(__float2int_rn(float(int8_t(w)) * scale), __float2int_rn(float(int8_t(w >> 8)) * scale),
                     __float2int_rn(float(int8_t(w >> 16)) * scale),
                     __float2int_rn(float(int8_t(w >> 24)) * scale));
}
// A prefill reuses each 32-key tile for up to 32 prompt groups. Transpose
// it once into existing transient attention workspace. The committed ring
// and its per-key Q8 scales are read-only until commit_kv.
struct alignas(16) PackedKV {
    int k[64][32], v[8][256];
    float dk[8][32], dv[8];
};
inline int prefill_tiles(int pos, int m, int context) {
    return int((int64_t(pos) + m + 31) / 32 - max(0, pos - (context - 1)) / 32);
}
__global__ void pack_prefill(Kv kv, const Cursor *cursor, int m, PackedKV *tiles, int context) {
    __shared__ int codes[64][32];
    __shared__ float ratios[8][32];
    int tid = threadIdx.x, h = blockIdx.x, row = tid % 32, g = tid / 32, pos = cursor->pos;
    int base = (max(0, pos - (context - 1)) / 32 + blockIdx.y) * 32, end = pos + m;
    auto &tile = tiles[blockIdx.y * 4 + h];
    const uint8_t *vr = kv.row_ptr(kv.v, kv.tv, pos, base + row, context);
    const uint8_t *kr = kv.row_ptr(kv.k, kv.tk, pos, base + row, context);
    float vs = base + row < end ? __half2float(__ushort_as_half(kv.scale_ptr(vr, h)[g])) : 0;
    float peak = max_warp(vs);
    ratios[g][row] = peak ? (vs / peak) : 0;
    if (!row)
        tile.dv[g] = peak;
    tile.dk[g][row] = base + row < end ? __half2float(__ushort_as_half(kv.scale_ptr(kr, h)[g])) : 0;
    __syncthreads();
#pragma unroll
    for (int j = tid; j < 512; j += 256) {
        int r = j / 16, vec = j % 16, a = base + r;
        const uint8_t *src = kv.row_ptr(kv.v, kv.tv, pos, a, context);
        int4 v = a < end ? read_int4(kv.code_ptr(src, h) + vec * 4) : int4{};
        float scale = ratios[vec / 2][r];
        int w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
            codes[vec * 4 + i][r] = rescale_bytes(w[i], scale);
    }
    __syncthreads();
#pragma unroll
    for (int j = tid; j < 512; j += 256) {
        int quad = j / 64, d = j % 64;
        int4 v = shared_int4(&codes[d][quad * 4]);
        reinterpret_cast<int4 *>(tile.v[quad])[d] =
            make_int4(transpose_bytes(v.x, v.y, v.z, v.w, 0), transpose_bytes(v.x, v.y, v.z, v.w, 1),
                      transpose_bytes(v.x, v.y, v.z, v.w, 2), transpose_bytes(v.x, v.y, v.z, v.w, 3));
    }
    __syncthreads();
#pragma unroll
    for (int j = tid; j < 512; j += 256) {
        int r = j / 16, vec = j % 16, a = base + r;
        const uint8_t *src = kv.row_ptr(kv.k, kv.tk, pos, a, context);
        int4 v = a < end ? read_int4(kv.code_ptr(src, h) + vec * 4) : int4{};
        int col = r ^ (vec % 4 * 4);
        codes[vec * 4][col] = v.x;
        codes[vec * 4 + 1][col] = v.y;
        codes[vec * 4 + 2][col] = v.z;
        codes[vec * 4 + 3][col] = v.w;
    }
    __syncthreads();
    for (int j = tid; j < 512; j += 256)
        reinterpret_cast<int4 *>(&tile.k)[j] = shared_int4(reinterpret_cast<int *>(&codes) + 4 * j);
}
// A pair of warps covers eight queries. The warps divide the eight native
// feature scales for QK, exchange four rows of partial scores, then each
// computes four softmax rows. For PV they split the 256 output coordinates.
static_assert(sizeof(Partial) * 64 * 16 * 9 <= 10 * 1024 * 1024);
static_assert(sizeof(PackedKV) * 4 * 1041 <= 92 * 1024 * 1024);
template <int QueryGroup>
__global__ __launch_bounds__(512, 1) void tiled_prefill(const PackedKV *tiles, Kv kv, const Query *query,
                                                        const Cursor *cursor, int m, bool mtp,
                                                        const float *raw, float *out, AttnShape s) {
    __shared__ GqaTile tile;
    constexpr int pq = (QueryGroup == 6 ? 8 : 16);
    const int nq = s.query_heads, ctx = s.context, gq = s.gated_qkv(), qw = s.query_width();
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, h = blockIdx.x, t0 = blockIdx.y * pq;
    int pos = cursor->pos, nt = min(pq, m - t0);
    const Query *q = query + t0 * nq + h * QueryGroup;
#pragma unroll
    for (int j = tid; j < 64 * 16; j += 512) {
        int r = j / 16, v = j % 16;
        int4 x = r / QueryGroup < nt ? read_int4(&q[(r / QueryGroup) * nq + r % QueryGroup].code[v * 4]) : int4{};
        int col = r ^ ((v % 4) * 8);
        tile.q[v * 4][col] = x.x;
        tile.q[v * 4 + 1][col] = x.y;
        tile.q[v * 4 + 2][col] = x.z;
        tile.q[v * 4 + 3][col] = x.w;
    }
    int query0 = (warp / 2) * 8, parity = warp % 2, g = parity * 4 + lane / 8, kr = (lane % 8) * 4;
    float acc[8][4] = {}, high = -CUDART_INF_F, den = 0;
    int sr = query0 + lane / 4;
    float dq = sr / QueryGroup < nt ? __ldg(&q[(sr / QueryGroup) * nq + sr % QueryGroup].scale[parity * 4 + lane % 4]) * 0.0625f : 0;
    int first = max(int(mtp && pos + t0 > 0), pos + t0 - (ctx - 1));
    int end = pos + t0 + nt;
    for (int index = first / 32; index <= (end - 1) / 32; index++) {
        int at = index * 32;
        bool full = at >= max(int(mtp), end - ctx) && at + 31 <= pos + t0;
        const auto &block = tiles[(at / 32 - max(0, pos - (ctx - 1)) / 32) * 4 + h];
        reinterpret_cast<int4 *>(&tile.k)[tid] = __ldg(reinterpret_cast<const int4 *>(&block.k) + tid);
        if (warp < 8)
            tile.scale[warp][lane] = __ldg(&block.dk[warp][lane]);
        if (tid < 8)
            tile.dv[tid] = __ldg(&block.dv[tid]);
        __syncthreads();
        int dot[8][4] = {};
#pragma unroll 4
        for (int d = 0; d < 8; d++) {
            int bit = g * 8 + d, sw = (bit / 4) % 4;
            int4 kk = shared_int4(&tile.k[bit][kr ^ (sw * 4)]);
            int4 lo = shared_int4(&tile.q[bit][query0 ^ (sw * 8)]),
                 hi = shared_int4(&tile.q[bit][(query0 + 4) ^ (sw * 8)]);
            int k[4] = {kk.x, kk.y, kk.z, kk.w}, x[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 4; j++)
                    dot[i][j] = __dp4a(x[i], k[j], dot[i][j]);
        }
        float4 ds = *reinterpret_cast<const float4 *>(&tile.scale[g][kr]);
        float dk[4] = {ds.x, ds.y, ds.z, ds.w}, score[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float halfsum[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float scaled = dot[i][j] * (__shfl_sync(~0u, dq, i * 4 + lane / 8) * dk[j]);
                halfsum[j] = scaled + __shfl_xor_sync(~0u, scaled, 8);
            }
            float lo = lane & 8 ? halfsum[1] : halfsum[0], hi = lane & 8 ? halfsum[3] : halfsum[2];
            lo += __shfl_xor_sync(~0u, lo, 16);
            hi += __shfl_xor_sync(~0u, hi, 16);
            score[i] = lane & 16 ? hi : lo;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int other = i + (1 - parity) * 4;
            tile.score[query0 + other][kr + lane / 8] = (parity ? score[i] : score[4 + i]);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = query0 + 4 * parity + i, qpos = pos + t0 + r / QueryGroup, kpos = at + lane;
            float subtotal = (parity ? score[4 + i] : score[i]) + tile.score[r][kr + lane / 8];
            subtotal = __shfl_sync(~0u, subtotal, (lane % 4) * 8 + lane / 4);
            float x = (full || (kpos >= max(int(mtp && qpos > 0), qpos - (ctx - 1)) && kpos <= qpos))
                          ? subtotal
                          : -CUDART_INF_F;
            float peak = max_warp(x), prev = __shfl_sync(~0u, high, i), oldsum = __shfl_sync(~0u, den, i);
            float next = fmaxf(prev, peak), old = prev == next ? 1 : pdx::portable_exp(prev - next);
            float weight = peak == -CUDART_INF_F ? 0 : pdx::portable_exp(peak - next);
            float prob = x == -CUDART_INF_F ? 0 : pdx::portable_exp(x - peak);
            float total = fmaf(old, oldsum, warp_sum(prob) * weight);
            if (lane == i) {
                den = total;
                high = next;
            }
            int u = __float2int_rn(127.f * prob), pair = u | (__shfl_down_sync(~0u, u, 1) << 8);
            unsigned word = unsigned(pair) | (unsigned(__shfl_down_sync(~0u, pair, 2)) << 16);
            if (lane % 4 == 0)
                tile.p[lane / 4][r] = word;
            if (!lane) {
                tile.weight[r] = weight * (1.f / 127.f);
                tile.old[r] = old;
            }
        }
        __syncthreads();
        reinterpret_cast<int4 *>(&tile.v)[tid] = __ldg(reinterpret_cast<const int4 *>(&block.v) + tid);
        __syncthreads();
        int col = lane * 4 + parity * 128;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float old = tile.old[query0 + i];
            if (old != 1.f) {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] *= old;
            }
        }
        if (full) {
            int pv[8][4] = {};
#pragma unroll 4
            for (int k = 0; k < 8; k++) {
                int4 vv = shared_int4(&tile.v[k][col]);
                int4 p0 = shared_int4(&tile.p[k][query0]), p1 = shared_int4(&tile.p[k][query0 + 4]);
                int vc[4] = {vv.x, vv.y, vv.z, vv.w},
                    pc[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int i = 0; i < 8; i++)
                    for (int j = 0; j < 4; j++)
                        pv[i][j] = __dp4a(pc[i], vc[j], pv[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float scale = tile.weight[query0 + i] * tile.dv[col / 32];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = fmaf(float(pv[i][j]), scale, acc[i][j]);
            }
        } else {
            // Only visible values contribute, even to quantization scales.
            // The tile-wide V scale can include a future or expired key here.
            for (int k = 0; k < 32 && at + k < end; k++) {
                const uint8_t *v = kv.row_ptr(kv.v, kv.tv, pos, at + k, ctx);
                int word = __ldg(kv.code_ptr(v, h) + col / 4);
                float ds = __half2float(__ushort_as_half(__ldg(kv.scale_ptr(v, h) + col / 32)));
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    unsigned packed = tile.p[k / 4][query0 + i];
                    float coeff = tile.weight[query0 + i] * float((packed >> (8 * (k % 4))) & 255) * ds;
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        acc[i][j] = fmaf(coeff, float(int8_t(unsigned(word) >> (8 * j))), acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    if (lane < 4)
        tile.weight[query0 + 4 * parity + lane] = den;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = query0 + i, t = t0 + r / QueryGroup, head = h * QueryGroup + r % QueryGroup;
        if (QueryGroup == 4 ? t < m : t < t0 + nt)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int d = lane * 4 + parity * 128 + j;
                float gate = bf(sigmoid(bf(raw[t * gq + head * 512 + 256 + d])));
                out[t * qw + head * 256 + d] = bf(bf(acc[i][j] / tile.weight[r]) * gate);
            }
    }
}

__global__ void gqa_output(const Partial *parts, int segments, const float *raw, float *out, AttnShape s) {
    int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int nq = s.query_heads, qw = s.query_width(), gq = s.gated_qkv();
    const Partial *p = parts + (t * nq + h) * segments;
    __shared__ float weights[64], den;
    float high = d < segments ? p[d].mx : -CUDART_INF_F;
    __shared__ float mx[2], subtotal[2];
    if (d < 64) {
        high = max_warp(high);
        if (!(d % 32))
            mx[d / 32] = high;
    }
    __syncthreads();
    if (d < 64) {
        float w = d < segments ? pdx::portable_exp(p[d].mx - fmaxf(mx[0], mx[1])) : 0;
        weights[d] = w;
        float s = warp_sum(d < segments ? w * p[d].sum : 0);
        if (!(d % 32))
            subtotal[d / 32] = s;
    }
    __syncthreads();
    if (!d)
        den = subtotal[0] + subtotal[1];
    __syncthreads();
    float y = 0;
    for (int j = 0; j < segments; j++)
        y = fmaf(weights[j], p[j].val[d], y);
    out[t * qw + h * 256 + d] = bf(bf(y / den) * bf(sigmoid(bf(raw[t * gq + h * 512 + 256 + d]))));
}
inline int attention_splits(int upper) {
    return min(64, 1 + (upper - 1) / SPLIT_KV_KEYS);
}
template<int QueryGroup>
inline void launch_attention_qg(Kv kv, const Query *q, const Cursor *cur, int offset, int maxpos, int m,
                                bool mtp, Partial *parts, const float *raw, float *out, AttnShape s,
                                cudaStream_t stream) {
    if (m >= 64) {
        auto packed = reinterpret_cast<PackedKV *>(parts);
        pack_prefill<<<dim3(s.kv_heads, prefill_tiles(maxpos, m, s.context)), 256, 0, stream>>>(kv, cur, m, packed, s.context);
        constexpr int pq = (QueryGroup == 6 ? 8 : 16);
        tiled_prefill<QueryGroup><<<dim3(s.kv_heads, (m + pq - 1) / pq), 512, 0, stream>>>(packed, kv, q, cur, m, mtp, raw, out, s);
        return;
    }
    int segments = attention_splits(maxpos + offset + m);
#define DECODE(n)                                                                                            \
    case n:                                                                                                  \
        split_decode<QueryGroup, n><<<dim3(s.kv_heads, segments), 32 * QueryGroup, 0, stream>>>(kv, q, cur, offset, mtp, parts, s); \
        break
    switch (m) {
        DECODE(1);
        DECODE(2);
        DECODE(3);
        DECODE(4);
        DECODE(5);
        DECODE(6);
        DECODE(7);
        DECODE(8);
        DECODE(9);
    }
#undef DECODE
    gqa_output<<<dim3(s.query_heads, m), 256, 0, stream>>>(parts, segments, raw, out, s);
}
inline void launch_attention(Kv kv, const Query *q, const Cursor *cur, int offset, int maxpos, int m,
                             bool mtp, Partial *parts, const float *raw, float *out, AttnShape s,
                             cudaStream_t stream) {
    if (s.query_group() == 6)
        launch_attention_qg<6>(kv, q, cur, offset, maxpos, m, mtp, parts, raw, out, s, stream);
    else
        launch_attention_qg<4>(kv, q, cur, offset, maxpos, m, mtp, parts, raw, out, s, stream);
}
__global__ void commit_kv(Kv kv,const Cursor *cur,int fixed,int src_offset,int context) {
    int t=blockIdx.x,i=threadIdx.x,n=fixed?fixed:cur->count;
    if(t>=n)return;
    int dest=(cur->pos+t+src_offset)%context;
    const int words = int(kv.row_bytes() / 4);
    int *dk = reinterpret_cast<int *>(kv.raw_ptr(kv.k, size_t(dest)));
    int *dv = reinterpret_cast<int *>(kv.raw_ptr(kv.v, size_t(dest)));
    const int *sk = reinterpret_cast<const int *>(kv.raw_ptr(kv.tk, size_t(t + src_offset)));
    const int *sv = reinterpret_cast<const int *>(kv.raw_ptr(kv.tv, size_t(t + src_offset)));
    for(int j=i;j<words;j+=128) {
        dk[j]=sk[j];
        dv[j]=sv[j];
    }
}
}
