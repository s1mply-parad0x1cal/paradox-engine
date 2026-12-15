#pragma once
#include "../common/pdx_math.h"
#include "encoder_math.cuh"

// EmbeddingGemma 2. The Qwen epilogue accepts half scales and fuses an add.
// This image uses BF16 scales with three separately rounded FP32 operations.
namespace pdx::encoder {
#ifdef PDX_AMD
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32);
#endif
using BF = uint16_t;
struct Request {
    int tokens, batch, width;
};
struct Matrix {
    const uint32_t *bits;
    const BF *scale;
    const float *diag;
    int rows, blocks;
};
struct Activation {
    int *q;
    float *dx;
};
struct Packed {
    Request *req;
    int *ids, *splits, *position, *sequence;
};
PDX_DEVICE float widen(BF u) { return __uint_as_float(uint32_t(u) << 16); }
PDX_DEVICE float diagonal(const float *d, int k, int i) {
    auto signs = reinterpret_cast<const uint8_t *>(d + k);
    return (signs[i >> 3] & (1 << (i & 7))) ? -d[i] : d[i];
}
PDX_DEVICE float sum32(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1)
        x += warp_xor_shfl(x, m);
    return x;
}
PDX_DEVICE int wave() { return (blockIdx.x * blockDim.x + threadIdx.x) >> 5; }

__global__ void lookup(Packed p, Matrix table, float *original, float *hidden) {
    const int t = wave() / 4, kb = wave() % 4, lane = threadIdx.x % 32;
    if (t >= p.req->tokens)
        return;
    if (kb == 0 && lane == 0) {
        int b = 0;
        while (p.splits[b + 1] <= t)
            ++b;
        p.sequence[t] = b;
        p.position[t] = t - p.splits[b];
    }
    const int row = kb * table.rows + p.ids[t];
    const auto *src = table.bits + (row / 32) * 24 * 32 + row % 32;
    const int end = (lane + 1) * 24, word = (end - 1) / 32, rem = end % 32;
    uint32_t hi = src[word * 32];
    // A quad ending at bit 24 needs no predecessor. In lane zero a
    // predecessor would read outside this super-tile.
    if (rem == 24)
        hi >>= 8;
    else if (rem)
        hi = (hi >> (32 - rem)) | (src[(word - 1) * 32] << rem);
    const float scale = widen(table.scale[row]);
    float h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        h[j] = float(int32_t(hi << (8 + 6 * j)) >> 26) * scale;
#pragma unroll
    for (int m = 1; m <= 2; m *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (!(j & m)) {
                float a = h[j], b = h[j + m];
                h[j] = a + b;
                h[j + m] = a - b;
            }
    }
#pragma unroll
    for (int m = 1; m <= 16; m *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float peer = warp_xor_shfl(h[j], m);
            h[j] = (lane & m) ? peer - h[j] : peer + h[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = kb * 128 + lane * 4 + j;
        original[t * 512 + col] = hidden[t * 512 + col] = h[j] * diagonal(table.diag, 512, col) * 22.627416998f;
    }
}

__global__ void rotate(const Request *r, const float *x, const float *d, int blocks, Activation a, int first) {
    int i = wave(), lane = threadIdx.x % 32;
    if (i >= (r->tokens - first) * blocks)
        return;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = lane * 4 + j;
        v[j] = x[128 * i + c] * diagonal(d, blocks * 128, 128 * (i % blocks) + c);
    }
    int q;
    float dx;
    fwht128_q8_warp(v, q, dx);
    a.q[32 * i + lane] = q;
    if (!lane)
        a.dx[i] = dx;
}

// R=16 has two quads per word. The first uses the low half of the
// preceding word, wrapping to word 15 at the seam.
PDX_DEVICE int decode(uint32_t u) {
    return pack_i8x4(decode_1mad_i8((u >> 12) & 65535), decode_1mad_i8((u >> 8) & 65535),
                     decode_1mad_i8((u >> 4) & 65535), decode_1mad_i8(u & 65535));
}
// Short graph. One independent 128-wide integer partial per workgroup
// for each 32 x 32 tile. The epilogue adds in increasing block order.
template <bool Audit>
__global__ void query_project(const Request *r, Matrix w, Activation a, float *partials, int n, int offset,
                              int *audit) {
    __shared__ int weight[32][32], input[32][32];
    int id = threadIdx.x, lane = id % 32, wv = id / 32;
    int kb = blockIdx.z, col = 32 * blockIdx.x, t = 32 * blockIdx.y;
    int m = r->tokens;
    if (t >= m)
        return;
    int row = kb * w.rows + offset + col;
    auto *p = w.bits + row * 16 + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int j = wv + g * 4;
        auto u = p[32 * j], prev = p[32 * ((j + 15) & 15)];
        weight[2 * j][lane] = decode((u >> 16) | (prev << 16));
        weight[2 * j + 1][lane] = decode(u);
        int ti = id / 8 + 16 * (g >> 1);
        int q = (id % 8) * 4 + (g % 2) * 2;
        int2 v = {};
        if (t + ti < m)
            v = *reinterpret_cast<const int2 *>(a.q + ((t + ti) * w.blocks + kb) * 32 + q);
        int x = ti ^ ((q / 4) * 4);
        input[q][x] = v.x;
        input[q + 1][x] = v.y;
    }
    __syncthreads();
    int tn = (id % 8) * 4, tm = (id / 8) * 2;
    int dot[2][4] = {};
#pragma unroll 8
    for (int q = 0; q < 32; ++q) {
        auto v = *reinterpret_cast<const int4 *>(&weight[q][tn]);
        int ws[] = {v.x, v.y, v.z, v.w};
        auto u = *reinterpret_cast<const int2 *>(&input[q][tm ^ ((q / 4) * 4)]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot[0][j] = dp4a_s8(ws[j], u.x, dot[0][j]);
            dot[1][j] = dp4a_s8(ws[j], u.y, dot[1][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int tok = t + tm + i;
        if (tok < m) {
            float dx = a.dx[tok * w.blocks + kb], acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = (float(dot[i][j]) * widen(w.scale[row + tn + j])) * dx;
                if constexpr (Audit)
                    if (!col)
                        audit[(kb * m + tok) * 32 + tn + j] = dot[i][j];
            }
            *reinterpret_cast<float4 *>(partials + (kb * m + tok) * n + col + tn) = {acc[0], acc[1], acc[2],
                                                                                     acc[3]};
        }
    }
}
template <int Blocks> __global__ void query_reduce(const Request *r, const float *partials, float *out, int n) {
    int i = blockIdx.x * 128 + threadIdx.x;
    int size = r->tokens * n;
    if (i >= size)
        return;
    float v = 0;
#pragma unroll
    for (int k = 0; k < Blocks; ++k)
        v += partials[k * size + i];
    out[i] = v;
}

struct alignas(16) Tile {
    int w[32][64], x[32][64];
    float sw[64], dx[64];
};
template <bool Audit>
__global__ void __launch_bounds__(128)
    project(const Request *r, Matrix w, Activation a, float *out, int n, int offset, int *audit, int first) {
    __shared__ Tile tile;
    int id = threadIdx.x, lane = id % 32, strip = id % 64;
    int t0 = blockIdx.y * 64, col = blockIdx.x * 64;
    int tm = id / 16 * 8, tn = id % 16 * 4;
    int m = r->tokens - first;
    if (t0 >= m)
        return;
    float acc[8][4] = {};
    for (int kb = 0; kb < w.blocks; ++kb) {
        int row = kb * w.rows + offset + col + strip;
        const uint32_t *p = w.bits + (row / 32) * 512 + lane;
#pragma unroll 1
        for (int l = id / 64; l < 16; l += 2) {
            uint32_t u = p[32 * l], prev = p[32 * ((l + 15) & 15)];
            tile.w[2 * l][strip] = decode((u >> 16) | (prev << 16));
            tile.w[2 * l + 1][strip] = decode(u);
        }
        if (id < 64) {
            tile.sw[id] = widen(w.scale[row]);
            tile.dx[id] = t0 + id < m ? a.dx[(t0 + id) * w.blocks + kb] : 0;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int t = id / 8 + 16 * g, q = (id % 8) * 4;
            int4 v = {};
            if (t0 + t < m)
                v = *reinterpret_cast<const int4 *>(a.q + ((t0 + t) * w.blocks + kb) * 32 + q);
            int c = t ^ ((q / 4 % 4) * 8);
            tile.x[q][c] = v.x;
            tile.x[q + 1][c] = v.y;
            tile.x[q + 2][c] = v.z;
            tile.x[q + 3][c] = v.w;
        }
        __syncthreads();
        int dot[8][4] = {};
#pragma unroll 1
        for (int q = 0; q < 32; ++q) {
            int4 b = *reinterpret_cast<const int4 *>(&tile.w[q][tn]);
            int c = tm ^ ((q / 4 % 4) * 8);
            int4 x = *reinterpret_cast<const int4 *>(&tile.x[q][c]);
            int4 y = *reinterpret_cast<const int4 *>(&tile.x[q][c + 4]);
            int weights[] = {b.x, b.y, b.z, b.w}, act[] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot[i][j] = dp4a_s8(weights[j], act[i], dot[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] += (float(dot[i][j]) * tile.sw[tn + j]) * tile.dx[tm + i];
                if constexpr (Audit) {
                    if (col + tn < 32 && t0 + tm + i < m)
                        audit[((kb * m + t0 + tm + i) * 32) + tn + j] = dot[i][j];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (t0 + tm + i < m)
            *reinterpret_cast<float4 *>(out + (t0 + tm + i) * n + col + tn) = {acc[i][0], acc[i][1], acc[i][2],
                                                                               acc[i][3]};
}

// A complete row is reduced by the same 32 lanes in every packing.
template <int D, bool Rope = false>
__global__ void rms(const Request *r, const float *x, float *y, const BF *weight, int heads = 1,
                    const int *pos = nullptr, const float *freq = nullptr, bool add = false,
                    const BF *scalar = nullptr, float factor = 1.f) {
    const int row = wave(), lane = threadIdx.x % 32;
    if (row >= r->tokens * heads)
        return;
    // Canonical 32-lane, four-component reduction for every shape,
    // including a single short document. Reduce adjacent lanes first.
    float u[D / 32], parts[4] = {};
#pragma unroll
    for (int j = 0; j < D / 128; ++j) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = x[row * D + j * 128 + 4 * lane + c] * factor;
            u[4 * j + c] = v;
            parts[c] += v * v;
        }
    }
    float ss = parts[0] + parts[1] + parts[2] + parts[3];
#pragma unroll
    for (int m = 1; m < 32; m *= 2)
        ss += warp_xor_shfl(ss, m);
    // Round reciprocal sqrt once, as in the reference pow(-0.5).
    float variance = ss * (1.f / D) + 1.e-6f;
    float scale = float(1.0 / sqrt(double(variance)));
#pragma unroll
    for (int j = 0; j < D / 32; ++j)
        u[j] = (u[j] * scale) * (weight ? widen(weight[j / 4 * 128 + lane * 4 + j % 4]) : 1.f);
    if constexpr (Rope) {
#pragma unroll
        for (int k = 0; k < D / 64; ++k) {
            float s, c;
            int col = k / 4 * 128 + lane * 4 + k % 4;
            rot_sincos(float(pos[row / heads]) * freq[col], s, c);
            int z = row * D + col;
            y[z] = u[k] * c - u[k + D / 64] * s;
            y[z + D / 2] = u[k + D / 64] * c + u[k] * s;
        }
    } else {
        float f = scalar ? widen(*scalar) : 1.f;
#pragma unroll
        for (int j = 0; j < D / 32; ++j) {
            int z = row * D + j / 4 * 128 + lane * 4 + j % 4;
            y[z] = (add ? y[z] + u[j] : u[j]) * f;
        }
    }
}

// Logits are local to a sweep (<=32 MiB). The two products use the
// same 32-by-64 tile. Every dot follows a fixed document-local order.
struct Sweep {
    Packed p;
    float *q, *scores;
    const float *k, *v;
    int first, count, stride;
    const unsigned *math;
};
template <int D> PDX_DEVICE int left(int start, int t) {
    if constexpr (D == 256)
        return max(start, t - 512);
    return start;
}
template <int D> PDX_DEVICE int right(int end, int t) {
    if constexpr (D == 256)
        return min(end, t + 513);
    return end;
}

// Match the short contiguous rocBLAS FP32 tile traversal on the reference
// device. Stagger the first K panel by tile, never by batch slot. Preserve
// the unrolled-eight tail in its original position after the wrap.
template <bool PV> PDX_DEVICE void short_product(Sweep s, int t, int limit, int base, int len, int col, int h) {
    int id = threadIdx.x;
    int cols = PV ? 256 : len, panel = len > 96 ? 32 : 16;
    int stride = (cols + panel - 1) / panel;
    int k = PV ? len : 256, full = k & ~7;
    int kv = h / 2 * 256;
    int j = col + id % 64;
    if (j >= cols)
        return;
    for (int i = t + id / 64; i < limit; i += 2) {
        int tile = (h * ((len + 15) / 16) + (i - base) / 16) * stride + j / panel;
        int shift = 32 * (tile & (PV ? 1 : 7));
        float *q = s.q + (i * 4 + h) * 256;
        float *p = s.scores + ((i - s.first) * 4 + h) * s.stride;
        float acc = 0;
        for (int z = 0; z < k; ++z) {
            int u = z + shift;
            if (u >= full)
                u -= full;
            if (z >= full)
                u = z;
            if constexpr (PV)
                acc = fmaf(p[u], s.v[(base + u) * 512 + kv + j], acc);
            else
                acc = fmaf(q[u], s.k[(base + j) * 512 + kv + u], acc);
        }
        if constexpr (PV)
            q[j] = acc;
        else
            p[j] = acc;
    }
}

template <int D, bool PV> __global__ void __launch_bounds__(128) product(Sweep s) {
    __shared__ float a[32][33], b[32][65];
    int id = threadIdx.x, h = blockIdx.z, col = blockIdx.x * 64;
    int y = id / 16 * 4, x = id % 16 * 4;
    int first = s.first + blockIdx.y * 32;
    int stop = min(min(first + 32, s.first + s.count), s.p.req->tokens);
    // A tile that straddles two documents restarts both products at
    // the split. K and V are never read across a document boundary.
    for (int t = first; t < stop;) {
        int seq = s.p.sequence[t], end = s.p.splits[seq + 1];
        int limit = min(stop, end), base = left<D>(s.p.splits[seq], first);
        int len = right<D>(end, first + 31) - base;
        if constexpr (D == 256) {
            if (len >= (PV ? 64 : 34) && len <= (PV ? 96 : 160)) {
                short_product<PV>(s, t, limit, base, len, col, h);
                t = limit;
                continue;
            }
        }
        int kv = (h / (D / 128)) * D;
        float *prob = s.scores + ((t - s.first) * 4 + h) * s.stride;
        float *q = s.q + (t * 4 + h) * D;
        if (PV || col < len) {
            float acc[4][4] = {};
            int width = PV ? len : D;
            for (int k = 0; k < width; k += 32) {
                int dr = id / 32, dc = id % 32;
#pragma unroll
                for (int m = 0; m < 32; m += 4) {
                    int r = dr + m;
                    float f = 0;
                    if (t + r < limit && k + dc < width) {
                        if constexpr (PV)
                            f = prob[r * 4 * s.stride + k + dc];
                        else
                            f = q[r * 4 * D + k + dc];
                    }
                    a[r][dc] = f;
                }
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if constexpr (PV) {
                        int r = id / 64 + 2 * m, c = id % 64;
                        b[r][c] = k + r < len ? s.v[(base + k + r) * 512 + kv + col + c] : 0.f;
                    } else {
                        int c = dr + 4 * m;
                        b[dc][c] = col + c < len ? s.k[(base + col + c) * 512 + kv + k + dc] : 0.f;
                    }
                }
                __syncthreads();
#pragma unroll 8
                for (int r = 0; r < 32; ++r) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(a[y + i][r], b[r][x + j], acc[i][j]);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (t + y + i < limit) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (PV)
                            q[(y + i) * 4 * D + col + x + j] = acc[i][j];
                        else if (col + x + j < len)
                            prob[(y + i) * 4 * s.stride + col + x + j] = acc[i][j];
                    }
                }
        }
        t = limit;
    }
}

// In a short graph each CTA owns a 16x16 submatrix within one
// document. Stage 32 channels per turn, preserving the canonical
// staggered FMA order even when a document starts mid-tile.
template <int D, bool PV> __global__ void query_attention(Sweep s) {
    __shared__ float a[16][33], b[16][33];
    int id = threadIdx.x, h = blockIdx.z, col = 16 * blockIdx.x;
    int token = 16 * blockIdx.y;
    int stop = min(token + 16, s.p.req->tokens);
    int y = id / 8, x = id % 8;
    int kv = (h / (D / 128)) * D;
    while (token < stop) {
        int seq = s.p.sequence[token], base = s.p.splits[seq], len = s.p.splits[seq + 1] - base;
        int row = (token - base) / 16;
        int limit = min(stop, base + min(len, (row + 1) * 16));
        int cols = PV ? D : len;
        if (col >= cols) {
            token = limit;
            continue;
        }
        int k = PV ? len : D;
        int shift = 0;
        if constexpr (D == 256) {
            if (len >= (PV ? 64 : 34) && len <= (PV ? 96 : 160)) {
                int panel = len > 96 ? 32 : 16;
                int tile = (h * ((len + 15) / 16) + row) * ((cols + panel - 1) / panel) + col / panel;
                shift = 32 * (tile & (PV ? 1 : 7));
            }
        }
        float acc[2][2] = {};
        float *q = s.q + (4 * token + h) * D;
        float *p = s.scores + (4 * token + h) * s.stride;
        for (int l = 0; l < k; l += 32) {
            int z = l + id % 32, u = z;
            if (z < (k & ~7)) {
                u += shift;
                if (u >= (k & ~7))
                    u -= (k & ~7);
            }
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                int i = j + id / 32;
                a[i][id % 32] =
                    token + i < limit && u < k ? (PV ? p[i * 4 * s.stride + u] : q[i * 4 * D + u]) : 0.f;
                if constexpr (!PV)
                    b[i][id % 32] = col + i < len ? s.k[(base + col + i) * 512 + kv + u] : 0.f;
            }
            if constexpr (PV) {
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    int r = j + id / 16;
                    int v = l + r;
                    if (v < (k & ~7)) {
                        v += shift;
                        if (v >= (k & ~7))
                            v -= (k & ~7);
                    }
                    b[id % 16][r] = v < k ? s.v[(base + v) * 512 + kv + col + id % 16] : 0.f;
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 32; ++r) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[i][j] = fmaf(a[y + i * 8][r], b[x + j * 8][r], acc[i][j]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int yy = y + 8 * i;
            if (token + yy < limit) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int xx = col + x + 8 * j;
                    if constexpr (PV)
                        q[4 * yy * D + xx] = acc[i][j];
                    else if (xx < len)
                        p[4 * yy * s.stride + xx] = acc[i][j];
                }
            }
        }
        token = limit;
    }
}

template <int D> __global__ void softmax(Sweep s) {
    int t = s.first + wave() / 4, lane = threadIdx.x % 32;
    if (t >= s.p.req->tokens || t >= s.first + s.count)
        return;
    int seq = s.p.sequence[t], start = s.p.splits[seq], end = s.p.splits[seq + 1];
    int first = t & ~31, base = left<D>(start, first);
    int lo = left<D>(start, t) - base, hi = right<D>(end, t) - base;
    int len = right<D>(end, first + 31) - base;
    float *p = s.scores + wave() * s.stride;
    float peak = -INFINITY;
    for (int i = lo + lane; i < hi; i += 32)
        peak = fmaxf(peak, p[i]);
#pragma unroll
    for (int m = 16; m; m >>= 1)
        peak = fmaxf(peak, warp_xor_shfl(peak, m));
    float total = 0.f;
    for (int i = lo + lane; i < hi; i += 32) {
        float val = encoder_exp(p[i] - peak, s.math);
        p[i] = val;
        total += val;
    }
    total = sum32(total);
    for (int i = lo + lane; i < hi; i += 32)
        p[i] /= total;
    for (int i = lane; i < lo; i += 32)
        p[i] = 0;
    for (int i = hi + lane; i < len; i += 32)
        p[i] = 0;
}

__global__ void modulate(const Request *r, float *gate, const float *up, int width, float *trace,
                         const unsigned *table) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= r->tokens * width)
        return;
    float g = gelu(gate[j], table);
    if (trace)
        trace[j] = g;
    gate[j] = g * up[j];
}

// Project each token before masked mean. BF16 storage is widened on read.
__global__ void output_projection(const Request *r, const float *x, const BF *w, float *out) {
    __shared__ float X[16][32], W[16][33];
    int i = threadIdx.x / 16, j = threadIdx.x % 16;
    int t = blockIdx.y * 16 + i, c = blockIdx.x * 16 + j;
    if (blockIdx.y * 16 >= r->tokens)
        return;
    float s = 0.f;
    for (int b = 0; b < 512; b += 32) {
#pragma unroll
        for (int l = 0; l < 32; l += 16) {
            X[i][j + l] = t < r->tokens ? x[t * 512 + b + j + l] : 0.f;
            W[i][j + l] = widen(w[(blockIdx.x * 16 + i) * 512 + b + j + l]);
        }
        __syncthreads();
#pragma unroll
        for (int l = 0; l < 32; ++l)
            s = fmaf(X[i][l], W[j][l], s);
        __syncthreads();
    }
    if (t < r->tokens)
        out[t * 768 + c] = s;
}
__global__ void pool(Packed p, const float *x, float *pooled) {
    int b = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.req->batch || j >= p.req->width)
        return;
    int lo = p.splits[b], end = p.splits[b + 1];
    float v = 0;
    for (int t = lo; t < end; ++t)
        v += x[t * 768 + j];
    pooled[b * 768 + j] = v / float(end - lo);
}
__global__ void normalize(const Request *r, const float *x, float *out) {
    int b = wave(), lane = threadIdx.x % 32;
    if (b >= r->batch)
        return;
    int d = r->width;
    float ss = 0;
    for (int i = lane; i < d; i += 32) {
        float v = x[b * 768 + i];
        ss += v * v;
    }
    float scale = portable_rsqrt(sum32(ss));
    for (int i = lane; i < d; i += 32)
        out[b * d + i] = x[b * 768 + i] * scale;
}
} // namespace pdx::encoder
