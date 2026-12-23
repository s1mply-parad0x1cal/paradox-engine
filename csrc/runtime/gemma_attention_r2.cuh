#pragma once
#ifndef PDX_R2_Q32
#define PDX_R2_Q32 0
#endif
#ifndef PDX_R2_V32
#define PDX_R2_V32 0
#endif
#ifndef PDX_R2_SCALE
#define PDX_R2_SCALE 0
#endif
#if PDX_R2_SCALE && PDX_R2_Q32
#error PDX_R2_SCALE requires packed QK
#endif

// Arithmetic-order controls. Zero selects the unchanged R2 experiment.
#ifndef PDX_R3_LDS_GAIN
#define PDX_R3_LDS_GAIN 0
#endif
#ifndef PDX_R3_SCALAR
#define PDX_R3_SCALAR 0
#endif
#ifndef PDX_R3_BUTTERFLY
#define PDX_R3_BUTTERFLY 0
#endif
#ifndef PDX_R3_LEGACY_SPLITS
#define PDX_R3_LEGACY_SPLITS 0
#endif
#if PDX_R3_SCALAR && !PDX_R2_V32
#error PDX_R3_SCALAR requires FP32 PV
#endif

// Included by gemma_attention.cuh in pdx::gemma_attn. Pack two operands,
// retaining FP32 scores, online softmax, numerators and split reductions.
PDX_DEVICE unsigned r2_pair(float x, float y) {
    return unsigned(fp16(x)) | (unsigned(fp16(y)) << 16);
}
PDX_DEVICE float r2_dot(unsigned x, unsigned y, float z) {
#if defined(__HIP_DEVICE_COMPILE__)
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(Pair, x), __builtin_bit_cast(Pair, y), z, false);
#else
    float x0 = v2::v2_fp16_to_f32(uint16_t(x)), x1 = v2::v2_fp16_to_f32(uint16_t(x >> 16));
    float y0 = v2::v2_fp16_to_f32(uint16_t(y)), y1 = v2::v2_fp16_to_f32(uint16_t(y >> 16));
    return z + (x0*y0 + x1*y1);
#endif
}

// Each butterfly step halves the number of scores still owned by each
// lane. The four-head form exchanges 16+8+4+2+1 partials per wave, rather
// than 32 x 5. After the final step, lane h*8+j owns score (h,j).
template<int D>
PDX_DEVICE float r2_shuffle(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int,x), 31 | (D << 10)));
#else
    return v2::v2_shfl_xor(x, D);
#endif
}

template<int D>
PDX_DEVICE float r2_scatter(float *x, int lane) {
#pragma unroll
    for (int i = 0; i < D; ++i) {
        float left = x[i], right = x[i+D];
        float keep = (lane & D) ? right : left;
        float send = (lane & D) ? left : right;
        x[i] = keep + r2_shuffle<D>(send);
    }
    if constexpr (D == 1) return x[0];
    else return r2_scatter<D/2>(x, lane);
}

// Each CTA loads eight Q8_0 slots. Two waves per adjacent key pair own
// complementary 128-dimension slices of each NeoX half. Pack keys along D
// for QK and values along time for PV. FP32 controls keep the same
// projection, split boundaries, score scatter and reduction tree.
template<bool Tile>
__global__ __launch_bounds__(256) void global_r2_k(Layer a, Span span, const float *q, int stride,
                                                  const uint16_t *kgain, float *partial, int rows) {
    constexpr int heads = Tile ? 4 : 2;
#if PDX_R2_Q32 && PDX_R2_V32
    // Reuse the key tile for the scores after the final QK read so
    // even the full FP32 control fits within 32 KiB of shared memory.
    union KeyScores {
        float4 keys[8][4][32];
        float scores[8][32];
    };
    __shared__ KeyScores scratch;
    auto &keys = scratch.keys;
    auto &scores = scratch.scores;
#else
    __shared__ float scores[8][32];
#if PDX_R2_Q32
    __shared__ float4 keys[8][4][32];
#else
    __shared__ uint4 keys[8][2][32];
#endif
#endif
#if PDX_R2_V32
    __shared__ float4 values[8][4][32];
#else
    __shared__ uint4 values[4][4][32];
#endif
    int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    int row = blockIdx.y * (Tile ? 2 : 1), head = (wave * heads) % kHeads;
    int r = row + (wave * heads / kHeads);
    int end = span.draft ? span.pos : span.pos + (span.image ? span.total : span.start + row + 1);
    int last = end + int(Tile && !span.image && row + 1 < rows);
    int limit = end + (span.image || r >= rows ? 0 : r - row);

#if PDX_R2_Q32
    float query[heads][16];
#else
    unsigned query[heads][8];
#endif
#if PDX_R2_SCALE
    float q_scale[heads];
#pragma unroll
    for (int h = 0; h < heads; ++h) {
        auto x = q + min(r, rows-1)*stride + (head+h)*512;
        float peak = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int k = lane + i*32;
            float gain = PDX_R3_LDS_GAIN || i%8 < 2 ? 1.f : v2::v2_from_bf(kgain[k]);
            peak = fmaxf(peak, fabsf(x[k]*gain));
        }
        peak = v2::v2_warp_max(peak);
        q_scale[h] = peak > 0.f ? fmaxf(FLT_MIN, peak/16.f) : 1.f;
    }
#endif
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k = lane + i*64;
        // The first 64 NeoX pairs need K gain before rotation. Fold the
        // remaining 384 coefficients into Q once for the whole KV scan.
        float g0 = PDX_R3_LDS_GAIN || i%4 == 0 ? 1.f : v2::v2_from_bf(kgain[k]);
        float g1 = PDX_R3_LDS_GAIN || i%4 == 0 ? 1.f : v2::v2_from_bf(kgain[k+32]);
#pragma unroll
        for (int h = 0; h < heads; ++h) {
            auto x = q + min(r, rows-1)*stride + (head+h)*512 + k;
#if PDX_R2_Q32
            query[h][2*i] = x[0]*g0;
            query[h][2*i+1] = x[32]*g1;
#elif PDX_R2_SCALE
            query[h][i] = r2_pair(x[0]*g0 / q_scale[h], x[32]*g1 / q_scale[h]);
#else
            query[h][i] = r2_pair(x[0]*g0, x[32]*g1);
#endif
        }
    }
    int half = wave & 1;
#if PDX_R3_LDS_GAIN
    // Apply all gains at reconstruction, before p-RoPE, as in global_k.
    float gain[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        gain[i] = v2::v2_from_bf(kgain[lane + half*128 + i%4*32 + i/4*256]);
#else
    float gain[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        gain[i] = v2::v2_from_bf(kgain[lane + (i%2)*32 + (i/2)*256]);

#endif
    Acc<512> acc[heads];
    int split = blockIdx.z, splits = gridDim.z;
#if PDX_R3_LEGACY_SPLITS
    // global_k splits by *token*, even inside an eight-key tile. Share
    // the union of both rows' ranges but mask each row independently.
    int first = (end*split/splits)/8;
    int stop = (last*(split+1)/splits + 7)/8;
    int lo = limit*split/splits;
    int hi = limit*(split+1)/splits;
#else
    int first = ((end+7)/8) * split / splits;
    int stop = ((last+7)/8) * (split+1) / splits;
    int lo = ((limit+7)/8) * split / splits;
    int hi = ((limit+7)/8) * (split+1) / splits;
#endif
    // A short prefix can leave entire splits empty. Always initialize
    // their partials. If only one row is empty all waves must still
    // participate in the block barriers below.
    if (first >= stop) {
        if (r < rows) {
#pragma unroll
            for (int h = 0; h < heads; ++h) acc[h].store(partial, r, head+h);
        }
        return;
    }
    for (int tile = first; tile < stop; ++tile) {
        __syncthreads();
        float val[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int t = tile*8 + 2*(wave/2) + j;
            auto p = read_row<512>(a, span.pos, min(t, last-1));
            float key[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + half*128 + i%4*32 + i/4*256;
                val[j][i] = key[i] = unpack(p, d);
#if PDX_R3_LDS_GAIN
                key[i] *= gain[i];
#endif
            }
            if (!half) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float sn, cs;
                    v2::v2_sincos(float(t) * kGlobalFreq[lane + i*32], sn, cs);
#if PDX_R3_LDS_GAIN
                    float x = key[i], y = key[i+4];
#else
                    float x = key[i]*gain[i], y = key[i+4]*gain[i+2];
#endif
                    key[i] = x*cs - y*sn;
                    key[i+4] = y*cs + x*sn;
                }
            }
#if PDX_R2_Q32
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int k = i*4;
                keys[2*(wave/2)+j][half+2*i][lane] =
                    make_float4(key[k],key[k+1],key[k+2],key[k+3]);
            }
#else
            keys[2*(wave/2)+j][half][lane] =
                make_uint4(r2_pair(key[0],key[1]), r2_pair(key[2],key[3]),
                           r2_pair(key[4],key[5]), r2_pair(key[6],key[7]));
#endif
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int k = 4*i;
#if PDX_R2_V32
#pragma unroll
            for (int j = 0; j < 2; ++j)
                values[2*(wave/2)+j][half+2*i][lane] =
                    make_float4(val[j][k],val[j][k+1],val[j][k+2],val[j][k+3]);
#else
            values[wave/2][half+2*i][lane] =
                make_uint4(r2_pair(val[0][k],val[1][k]), r2_pair(val[0][k+1],val[1][k+1]),
                           r2_pair(val[0][k+2],val[1][k+2]), r2_pair(val[0][k+3],val[1][k+3]));
#endif
        }
        __syncthreads();
        float score[heads][8] = {};
#if PDX_R2_Q32
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 v = keys[j][i][lane];
#pragma unroll
                for (int h = 0; h < heads; ++h) {
#if PDX_R3_SCALAR
                    float z = score[h][j];
                    z += query[h][4*i] * v.x;
                    z += query[h][4*i+1] * v.y;
                    z += query[h][4*i+2] * v.z;
                    score[h][j] = z + query[h][4*i+3] * v.w;
#else
                    float z = fmaf(v.x, query[h][4*i], score[h][j]);
                    z = fmaf(v.y, query[h][4*i+1], z);
                    z = fmaf(v.z, query[h][4*i+2], z);
                    score[h][j] = fmaf(v.w, query[h][4*i+3], z);
#endif
                }
            }
        }
#else
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 v = keys[j][i][lane];
#pragma unroll
                for (int h = 0; h < heads; ++h) {
                    float z = r2_dot(v.x, query[h][2*i], score[h][j]);
                    z = r2_dot(v.y, query[h][2*i+1], z);
                    z = r2_dot(v.z, query[h][2*i+4], z);
                    score[h][j] = r2_dot(v.w, query[h][2*i+5], z);
                }
            }
        }
#endif
#if PDX_R3_BUTTERFLY
        float reduced = 0.f;
#pragma unroll
        for (int h = 0; h < heads; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = v2::v2_warp_sum(score[h][j]);
                if (lane == h*8+j) reduced = x;
            }
        }
#else
        float folded[heads*8];
#pragma unroll
        for (int h = 0; h < heads; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = score[h][j];
                if constexpr (!Tile) x += r2_shuffle<16>(x);
                folded[h*8+j] = x;
            }
        }
        float reduced = r2_scatter<heads*4>(folded, lane);
#endif
#if PDX_R2_Q32 && PDX_R2_V32
        __syncthreads();
#endif
        if (lane < heads*8) scores[wave][lane] = reduced;
        __syncthreads();
#if PDX_R3_LEGACY_SPLITS
        if (hi <= lo || tile*8 >= hi || (tile+1)*8 <= lo) continue;
#else
        if (tile < lo || tile >= hi) continue;
#endif
#if PDX_R3_SCALAR
        // Reproduce Acc::add_score and its following PV update in
        // ascending token order, with separate rounded FP32 mul/add.
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
#if PDX_R3_LEGACY_SPLITS
            if (tile*8+j < lo || tile*8+j >= hi) continue;
#else
            if (tile*8+j >= limit) break;
#endif
            float weight[heads];
#pragma unroll
            for (int h = 0; h < heads; ++h) {
                float x = scores[wave][h*8+j];
#if PDX_R2_SCALE
                x *= q_scale[h];
#endif
                float peak = fmaxf(acc[h].peak, x);
                float decay = expf(acc[h].peak - peak);
                weight[h] = expf(x - peak);
                acc[h].peak = peak;
                acc[h].mass = acc[h].mass * decay + weight[h];
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[h].output[i] *= decay;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = values[j][i][lane];
#pragma unroll
                for (int h = 0; h < heads; ++h) {
                    auto p = acc[h].output + 4*i;
                    p[0] += weight[h] * v.x;
                    p[1] += weight[h] * v.y;
                    p[2] += weight[h] * v.z;
                    p[3] += weight[h] * v.w;
                }
            }
        }
#else
#if PDX_R2_V32
        float weights[heads][8];
#else
        unsigned weights[heads][4];
#endif
#pragma unroll
        for (int h = 0; h < heads; ++h) {
            float peak = acc[h].peak;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = scores[wave][h*8+j];
#if PDX_R2_SCALE
                x *= q_scale[h];
#endif
#if PDX_R3_LEGACY_SPLITS
                score[h][j] = tile*8+j >= lo && tile*8+j < hi ? x : -FLT_MAX;
#else
                score[h][j] = tile*8 + j < limit ? x : -FLT_MAX;
#endif
                peak = fmaxf(peak, score[h][j]);
            }
            float decay = expf(acc[h].peak - peak);
            acc[h].peak = peak;
            acc[h].mass *= decay;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[h].output[i] *= decay;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = expf(score[h][2*j] - peak), b = expf(score[h][2*j+1] - peak);
                acc[h].mass += a+b;
#if PDX_R2_V32
                weights[h][2*j] = a;
                weights[h][2*j+1] = b;
#else
                weights[h][j] = r2_pair(a,b);
#endif
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if PDX_R2_V32
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 v = values[j][i][lane];
#pragma unroll
                for (int h = 0; h < heads; ++h) {
                    auto p = acc[h].output + i*4;
                    p[0] = fmaf(v.x, weights[h][j], p[0]);
                    p[1] = fmaf(v.y, weights[h][j], p[1]);
                    p[2] = fmaf(v.z, weights[h][j], p[2]);
                    p[3] = fmaf(v.w, weights[h][j], p[3]);
                }
            }
#else
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 v = values[j][i][lane];
#pragma unroll
                for (int h = 0; h < heads; ++h) {
                    auto p = acc[h].output + i*4;
                    p[0] = r2_dot(v.x, weights[h][j], p[0]);
                    p[1] = r2_dot(v.y, weights[h][j], p[1]);
                    p[2] = r2_dot(v.z, weights[h][j], p[2]);
                    p[3] = r2_dot(v.w, weights[h][j], p[3]);
                }
            }
#endif
        }
#endif
    }
    if (r < rows) {
#pragma unroll
        for (int h = 0; h < heads; ++h) acc[h].store(partial, r, head+h);
    }
}

inline void attend_r2(Cache c, int layer, int pos, int rows, int start, int total, const float *q,
                      const uint16_t *kgain, float *out, bool tentative, bool image,
                      backend::Stream stream, int stride = 0, bool paced = false) {
    auto a = layout(c, layer, tentative);
    if (!stride) stride = 8192;
    while (rows > 0) {
        bool tile = rows >= 16 && layer < 48;
#if PDX_R3_LEGACY_SPLITS
        int p = pos + start;
        int splits = p < 4096 ? 16 : p < 32768 ? 64 : kMaxSplits;
#else
        constexpr int splits = 4;
#endif
        int count = std::min(rows, kPartialFloats / (splits*kHeads*514));
#if PDX_R3_LEGACY_SPLITS
        if (p < 32768) count = std::min(count, (p < 4096 ? 4096 : 32768) - p);
#endif
        if (tile) {
            int depth = pos + total;
            int cap = depth <= 66560 ? 128 : depth <= 132096 ? 64 : 32;
            count = std::min(count, cap);
        }
        Span span{pos, start, total, layer >= 48, image};
        if (tile) {
            global_r2_k<true><<<dim3(1,(count+1)/2,splits),256,0,stream>>>(a,span,q,stride,kgain,c.partial,count);
        } else {
            global_r2_k<false><<<dim3(1,count,splits),256,0,stream>>>(a,span,q,stride,kgain,c.partial,count);
        }
        reduce_k<512><<<count*kHeads,256,0,stream>>>(c.partial,splits,out);
        if (tile && paced) PDX_CHECK(backend::stream_sync(stream));
        q += count * stride;
        out += count * 8192;
        rows -= count;
        start += count;
    }
}
