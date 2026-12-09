#pragma once
#include "idp_trellis_sm61.cuh"

namespace pdx::sm61 {
template<int BM> struct alignas(16) PrefillTile {
    int w[32][64];
    int x[32][BM];
    uint16_t sw[64];
    float dx[BM];
};

// Only the final 16 bits enter the reconstruction. Pascal can use two
// halfword multiply-adds for this unsigned 16 by 32-bit product.
PDX_DEVICE uint32_t prefill_lcg(uint32_t state) {
    const uint16_t s=static_cast<uint16_t>(state);
    uint32_t upper, x;
    asm("mad.wide.u16 %0,%1,%2,%3;" : "=r"(upper) :
        "h"(s),"h"(uint16_t(kLcgMul>>16)),"r"(kLcgAdd>>16));
    uint32_t base;
    asm volatile("prmt.b32 %0,%1,%2,0x1054;" : "=r"(base) : "r"(upper),"r"(kLcgAdd));
    asm("mad.wide.u16 %0,%1,%2,%3;" : "=r"(x) :
        "h"(s),"h"(uint16_t(kLcgMul)),"r"(base));
    return x;
}
PDX_DEVICE int prefill_code(uint32_t state) {
    return dp4a_s8(static_cast<int>(prefill_lcg(state)),0x01010101,2)>>2;
}

template<int R,int END>
PDX_DEVICE uint32_t prefill_window(const uint32_t *words) {
    constexpr int current=(END-1)/32;
    constexpr int rem=END%32;
    const uint32_t hi=__ldg(words+current*32);
    if constexpr (rem==0) return hi;
    else {
        constexpr int previous=(current+R-1)%R;
        return __funnelshift_l(hi,__ldg(words+previous*32),rem);
    }
}

template<int R,int Q>
PDX_DEVICE int prefill_quad(const uint32_t *words) {
    constexpr int start=R*Q;
    if constexpr (R==24) {
        return pack_i8x4(int(prefill_window<R,start+6>(words)<<26)>>26,
                         int(prefill_window<R,start+12>(words)<<26)>>26,
                         int(prefill_window<R,start+18>(words)<<26)>>26,
                         int(prefill_window<R,start+24>(words)<<26)>>26);
    } else {
        using S=QuadSchedule<R>;
        return pack_i8x4(prefill_code(prefill_window<R,start+S::b0>(words)),
                         prefill_code(prefill_window<R,start+S::b0+S::b1>(words)),
                         prefill_code(prefill_window<R,start+R-S::b3>(words)),
                         prefill_code(prefill_window<R,start+R>(words)));
    }
}

template<int R,int Q,int END,int BM>
PDX_DEVICE void prefill_strip(const uint32_t *words,PrefillTile<BM> &tile,int row) {
    tile.w[Q][row]=prefill_quad<R,Q>(words);
    if constexpr (Q+1<END) prefill_strip<R,Q+1,END>(words,tile,row);
}

template<int R,int BM>
PDX_DEVICE void stage_weights(const uint32_t *words,PrefillTile<BM> &tile,int row) {
    constexpr int count=1024/BM; // 8 or 16 consecutive quads per thread.
    int strip=threadIdx.x/64;
    if (strip==0) prefill_strip<R,0,count>(words,tile,row);
    else if (strip==1) prefill_strip<R,count,count*2>(words,tile,row);
    if constexpr (BM==128) {
        if (strip==2) prefill_strip<R,16,24>(words,tile,row);
        if (strip==3) prefill_strip<R,24,32>(words,tile,row);
    }
}

// One vector transaction per operand fragment. The PTX vector load prevents
// scalarization when the four independent accumulators are scheduled apart.
PDX_DEVICE int4 shared4(const int *p) {
    int4 v;
    unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" :
        "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(address));
    return v;
}

template<int BM>
PDX_DEVICE void outer_product(const PrefillTile<BM> &tile,int tn,int tm,int (&dot)[8][4]) {
    #pragma unroll 4
    for (int q=0;q<32;++q) {
        int4 w=shared4(&tile.w[q][tn]);
        int tx=tm^((q/4%4)*8);
        int4 a=shared4(&tile.x[q][tx]), b=shared4(&tile.x[q][tx+4]);
        const int wf[]={w.x,w.y,w.z,w.w}, xf[]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        #pragma unroll
        for (int i=0;i<8;++i) {
            #pragma unroll
            for (int j=0;j<4;++j) dot[i][j]=__dp4a(wf[j],xf[i],dot[i][j]);
        }
    }
}

template<int BM,int R>
__global__ void __launch_bounds__(BM*2, BM==128 ? 2 : 4) prefill(Projection p,int m) {
    __shared__ PrefillTile<BM> tile;
    int tile_id=blockIdx.x, first_row=0, section=0;
    while (section+1<p.sections) {
        int rows=p.section[section].rows, tiles=(rows+63)/64;
        if (tile_id<tiles) break;
        tile_id-=tiles; first_row+=rows; ++section;
    }
    Section s=p.section[section];
    const int token0=(blockIdx.y+blockIdx.z*gridDim.y)*BM;
    if (token0>=m) return;
    const int row0=tile_id*64, id=threadIdx.x;
    const int rn=id%64, tn=id%16*4, tm=id/16*8;
    float acc[8][4]={};
    for (int kb=0;kb<p.blocks;++kb) {
        // A partial N tile duplicates the last valid warp for decoding; only
        // real outputs are stored. This keeps all lanes at both CTA barriers.
        int band=(row0+rn)/32;
        int nw=kb*(s.rows/32)+min(band,s.rows/32-1);
        const uint32_t *words=s.words+nw*(32*s.rate)+(id%32);
        if constexpr (R) stage_weights<R>(words,tile,rn);
        else switch (s.rate) {
            #define RATE(r) case r: stage_weights<r>(words,tile,rn); break
            RATE(8); RATE(9); RATE(10); RATE(11); RATE(12); RATE(13);
            RATE(14); RATE(15); RATE(16); RATE(24);
            #undef RATE
        }
        if (id<64) tile.sw[id]=__ldg(s.scales+nw*32+(id%32));
        if (id<BM) tile.dx[id]=token0+id<m ? __ldg(p.dx+(token0+id)*p.blocks+kb) : 0;
        // Each group of four lanes loads sixteen adjacent activation words.
        // XOR groups of eight tokens so the four stores use all 32 banks.
        #pragma unroll
        for (int group=0;group<2;++group) {
            int t=id/4+group*(BM/2);
            #pragma unroll
            for (int half=0;half<2;++half) {
                int q=(id%4)*4+half*16;
                int4 x={};
                if (token0+t<m) x=__ldg(reinterpret_cast<const int4*>(p.x+((token0+t)*p.blocks+kb)*32+q));
                int col=t^((q/4%4)*8);
                tile.x[q][col]=x.x; tile.x[q+1][col]=x.y;
                tile.x[q+2][col]=x.z; tile.x[q+3][col]=x.w;
            }
        }
        __syncthreads();
        int dot[8][4]={};
        outer_product(tile,tn,tm,dot);
        #pragma unroll
        for (int i=0;i<8;++i) {
            #pragma unroll
            for (int j=0;j<4;++j) {
                acc[i][j]=accumulate_block_epilogue(dot[i][j],tile.sw[tn+j],tile.dx[tm+i],acc[i][j]);
                if (p.audit && (row0+tn)/32==s.rows/64 && token0+tm+i<m)
                    p.audit[((kb*p.sections+section)*m+token0+tm+i)*32+(tn+j)%32]=dot[i][j];
            }
        }
        __syncthreads();
    }
    if (row0+tn>=s.rows) return;
    #pragma unroll
    for (int j=0;j<4;++j) {
        int row=first_row+row0+tn+j;
        if (p.row_ids) row=p.row_ids[row];
        #pragma unroll
        for (int i=0;i<8;++i)
            if (token0+tm+i<m) p.output[(token0+tm+i)*p.rows+row]=acc[i][j];
    }
}
}
