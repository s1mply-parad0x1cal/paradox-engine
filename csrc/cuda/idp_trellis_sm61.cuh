#pragma once
#include "fwht_q8_sm61.cuh"
#include "../common/pdx_descriptors.h"

namespace pdx::sm61 {
using pdx::K_TILE;
using pdx::MAX_SECTIONS;
using pdx::Section;
using pdx::Projection;
using pdx::Geometry;
using pdx::Resources;

// Configure before allocating workspace. All pointers refer to device memory.
// x holds M*K packed bytes and dx holds M*(K/128) floats. A group shares
// one input, K dimension and signed FP32 diagonal. split=0 selects the guard.
cudaError_t configure(const Projection &p, int m, Geometry &grid);
cudaError_t launch_prepared(Projection p,int m,const Geometry &grid,cudaStream_t stream);
cudaError_t launch_projection(const Projection &p, int m, const float *input,
                              const float *diagonal, cudaStream_t stream=nullptr);

template<int R>
PDX_DEVICE int decode_field(uint32_t bits) {
    if constexpr (R == 24) return int(bits << 26) >> 26;
    else return decode_1mad_i8(bits & 0xffffu);
}

template<int R, int TOKENS>
PDX_DEVICE void rolling_dot(const uint32_t *stream, const int *x, int (&dot)[TOKENS]) {
    constexpr int group = R==24 || TOKENS==16 ? 1 : 2;
    uint32_t history = R == 24 ? 0u : __ldg(stream + (R-1)*32);
    uint32_t current = __ldg(stream);
    int word = 0, pos = 0;
    #pragma unroll 1
    for (int q = 0; q < 32; q += group) {
        uint32_t next = 0;
        if (pos + group*R >= 32 && q+group < 32) next = __ldg(stream + (++word)*32);
        uint32_t aligned = __funnelshift_l(next, current, pos);
        #pragma unroll
        for (int j=0; j<group; ++j) {
            history = (history << R) | ((aligned >> (32-(j+1)*R)) & ((1u<<R)-1));
            int packed;
            if constexpr (R == 24) {
                packed = pack_i8x4(decode_field<R>(history >> 18), decode_field<R>(history >> 12),
                                   decode_field<R>(history >> 6), decode_field<R>(history));
            } else {
                using S = QuadSchedule<R>;
                packed = pack_i8x4(decode_field<R>(history >> (R-S::b0)),
                                   decode_field<R>(history >> (S::b2+S::b3)),
                                   decode_field<R>(history >> S::b3), decode_field<R>(history));
            }
            #pragma unroll
            for (int t=0; t<TOKENS; ++t)
                dot[t] = dp4a_s8(packed, x[t*K_TILE*32 + q+j], dot[t]);
        }
        pos += group*R;
        if (pos >= 32) { pos -= 32; current = next; }
    }
}

// A cycle ends on a word boundary. All shifts and load sites inside it
// are compile-time constants. Only the preceding, current and crossing word
// can contribute to the active quad.
template<int BIT, int BASE>
PDX_DEVICE uint32_t suffix(uint32_t prev, uint32_t curr, uint32_t next) {
    constexpr int word = (BIT-1)/32;
    constexpr int n = (BIT-1)%32+1;
    if constexpr (n == 32) return word == BASE ? curr : next;
    else if constexpr (word == BASE) return __funnelshift_l(curr, prev, n);
    else return __funnelshift_l(next, curr, n);
}

template<int R, int Q, int PERIOD, int T>
PDX_DEVICE void decode_cycle(const uint32_t *stream, const int *x, int (&dot)[T],
                             uint32_t &prev, uint32_t &curr, bool last) {
    constexpr int start=Q*R, base=start/32, end=(Q+1)*R;
    uint32_t next=0;
    if constexpr (end/32 != base) {
        if constexpr (Q+1 < PERIOD) next=__ldg(stream+(base+1)*32);
        else if (!last) next=__ldg(stream+(base+1)*32);
    }
    int packed;
    if constexpr (R == 24) {
        packed=pack_i8x4(decode_field<R>(suffix<start+6,base>(prev,curr,next)),
                         decode_field<R>(suffix<start+12,base>(prev,curr,next)),
                         decode_field<R>(suffix<start+18,base>(prev,curr,next)),
                         decode_field<R>(suffix<end,base>(prev,curr,next)));
    } else {
        using S=QuadSchedule<R>;
        packed=pack_i8x4(decode_field<R>(suffix<start+S::b0,base>(prev,curr,next)),
                         decode_field<R>(suffix<start+S::b0+S::b1,base>(prev,curr,next)),
                         decode_field<R>(suffix<end-S::b3,base>(prev,curr,next)),
                         decode_field<R>(suffix<end,base>(prev,curr,next)));
    }
    #pragma unroll
    for (int t=0;t<T;++t) dot[t]=dp4a_s8(packed,x[t*K_TILE*32+Q],dot[t]);
    if constexpr (end/32 != base) { prev=curr; curr=next; }
    if constexpr (Q+1 < PERIOD) decode_cycle<R,Q+1,PERIOD>(stream,x,dot,prev,curr,last);
}

template<int R, int T>
PDX_DEVICE void dot_block(const uint32_t *stream,const int *x,int (&dot)[T]) {
    if constexpr (T>=8) return rolling_dot<R>(stream,x,dot);
    constexpr int period=32/(R & -R);
    constexpr int step=T<=2 ? period : (period<4 ? period : 4);
    uint32_t prev=R==24 ? 0u : __ldg(stream+(R-1)*32);
    uint32_t curr=__ldg(stream);
    #pragma unroll 1
    for (int q=0;q<32;q+=step) {
        const int cycle=q/period*period;
        const uint32_t *w=stream+cycle*R;
        const int *activations=x+cycle;
        bool last=q+step==32;
        // Short straight-line regions bound the live decode window even at M=9.
        #define PHASE(i) case i: if constexpr (period>i && i%step==0) \
            decode_cycle<R,i,i+step>(w,activations,dot,prev,curr,last); break
        switch (q-cycle) {
            PHASE(0); PHASE(4); PHASE(8); PHASE(12);
            PHASE(16); PHASE(20); PHASE(24); PHASE(28);
        }
        #undef PHASE
    }
}

// For BM32 each pair of warps covers the same 32 output rows and two groups
// of sixteen tokens. The two groups share a single staged 32-token tile.
template<int M, int R>
__global__ void __launch_bounds__(256, 4) project(Projection p) {
    constexpr int BM = M == 512 ? 32 : M;
    constexpr int T = M == 512 ? 16 : M;
    constexpr int copies = BM / T;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int rows_per_cta = blockDim.x / copies;
    int tile = blockIdx.x, first_row = 0, section = 0;
    while (section+1 < p.sections) {
        int rows = p.section[section].rows;
        int count = (rows + rows_per_cta-1)/rows_per_cta;
        if (tile < count) break;
        tile -= count; first_row += rows; ++section;
    }
    const Section s = p.section[section];
    const int row = tile*rows_per_cta + (warp/copies)*32 + lane;
    const int physical = first_row + row;
    const int group_token = blockIdx.y * BM;
    const int token = group_token + (warp % copies)*T;
    const int begin = p.blocks*blockIdx.z/p.split;
    const int end = p.blocks*(blockIdx.z+1)/p.split;
    extern __shared__ int stage[];
    float *scales = reinterpret_cast<float *>(stage + BM*K_TILE*32);
    constexpr bool shared_acc = M>=4;
    float *saved = scales + (M==512 ? 0 : BM*K_TILE);
    float acc[T] = {};
    if constexpr (shared_acc) {
        #pragma unroll
        for (int t=0;t<T;++t) saved[t*256+threadIdx.x]=0;
    }
    for (int base=begin; base<end; base+=K_TILE) {
        int span = min(K_TILE, end-base);
        for (int i=threadIdx.x; i<BM*K_TILE*32; i+=blockDim.x) {
            int t = (i/32)/K_TILE, kb = (i/32)%K_TILE, q = i%32;
            if (kb >= span) continue;
            stage[(t*K_TILE + kb)*32+q] = p.x[((group_token+t)*p.blocks+base+kb)*32+q];
        }
        if constexpr (M!=512) for (int i=threadIdx.x; i<BM*K_TILE; i+=blockDim.x) {
            int t=i/K_TILE, kb=i%K_TILE;
            if (kb >= span) continue;
            scales[t*K_TILE+kb] = p.dx[(group_token+t)*p.blocks+base+kb];
        }
        __syncthreads();
        if (row < s.rows) {
            for (int b=0; b<span; ++b) {
                int kb = base+b;
                int tile_index = kb*(s.rows/32) + row/32;
                const uint32_t *stream = s.words + tile_index*s.rate*32 + lane;
                const int *x = stage + ((warp%copies)*T*K_TILE+b)*32;
                int dot[T] = {};
                if constexpr (R != 0) dot_block<R>(stream, x, dot);
                else switch (s.rate) {
                    case 8: dot_block<8>(stream, x, dot); break;
                    case 9: dot_block<9>(stream, x, dot); break;
                    case 10: dot_block<10>(stream, x, dot); break;
                    case 11: dot_block<11>(stream, x, dot); break;
                    case 12: dot_block<12>(stream, x, dot); break;
                    case 13: dot_block<13>(stream, x, dot); break;
                    case 14: dot_block<14>(stream, x, dot); break;
                    case 15: dot_block<15>(stream, x, dot); break;
                    case 16: dot_block<16>(stream, x, dot); break;
                    case 24: dot_block<24>(stream, x, dot); break;
                }
                float dw = __half2float(__ushort_as_half(__ldg(s.scales+tile_index*32+lane)));
                #pragma unroll
                for (int t=0; t<T; ++t) {

                    if (p.audit && row/32 == s.rows/64)
                        p.audit[((kb*p.sections+section)*M+token+t)*32+lane] = dot[t];
                    float term = __fmul_rn(float(dot[t]),dw);
                    if (M==512 || p.split == 1) {
                        float dx = M==512 ? __ldg(p.dx+(token+t)*p.blocks+kb)
                                          : scales[((warp%copies)*T+t)*K_TILE+b];
                        if constexpr (shared_acc) {
                            float &sum=saved[t*256+threadIdx.x];
                            sum=__fmaf_rn(term,dx,sum);
                        } else acc[t]=__fmaf_rn(term,dx,acc[t]);
                    } else p.workspace[((kb*(p.rows/32)+physical/32)*M+token+t)*32+lane] = term;
                }
            }
        }
        __syncthreads();
    }
    if (p.split == 1 && row < s.rows) {
        int out = p.row_ids ? p.row_ids[physical] : physical;
        #pragma unroll
        for (int t=0; t<T; ++t) p.output[(token+t)*p.rows+out] = shared_acc ? saved[t*256+threadIdx.x] : acc[t];
    }
}

// Split CTAs publish FP32 block products. Replay FMAs in canonical K order,
// preserving P1 rounding even for nearly cancelling outputs.
#ifndef PDX_PROJECTION_ONLY
static __global__ void reduce_blocks(Projection p, int m) {
    int row = blockIdx.x*blockDim.x+threadIdx.x, token = blockIdx.y;
    if (row >= p.rows) return;
    float sum = 0;
    for (int kb=0; kb<p.blocks; ++kb)
        sum = __fmaf_rn(p.workspace[((kb*(p.rows/32)+row/32)*m+token)*32+row%32],
                        p.dx[token*p.blocks+kb],sum);
    p.output[token*p.rows+(p.row_ids ? p.row_ids[row] : row)] = sum;
}
#endif
}
