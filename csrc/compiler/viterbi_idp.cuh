// De Bruijn predecessor minima. Only the reduced frontier crosses lanes.
#pragma once
#include "../include/idp_trellis_common.h"
#include <cstddef>

#if defined(__HIPCC__)
using PdxStream = hipStream_t;
#define PDX_LAST_ERROR hipGetLastError
#else
#include <cuda_runtime.h>
using PdxStream = cudaStream_t;
#define PDX_LAST_ERROR cudaGetLastError
#endif

namespace pdx::compiler {
constexpr int states = 1 << 16;
#ifndef PDX_ENCODER_THREADS
#if defined(__HIPCC__)
#define PDX_ENCODER_THREADS 1024
#else
#define PDX_ENCODER_THREADS 512
#endif
#endif
constexpr int threads = PDX_ENCODER_THREADS;
#ifndef PDX_GROUP_LANES
#define PDX_GROUP_LANES 4
#endif
constexpr int run = PDX_GROUP_LANES;
constexpr int stride = run * threads;
static_assert(run==2 || run==4 || run==8);
static_assert(stride<=4096);
constexpr int lds_floats = 8192;
constexpr int row_regs = states / threads;
constexpr int frontier_regs = row_regs / 4;
constexpr size_t ring_bytes = 96u << 20;

template<int Rate>
struct Layout {
    using S = QuadSchedule<Rate>;
    static constexpr int size(int width) { return states >> (width + 1); }
    static constexpr int size0=size(S::b0), size1=size(S::b1), size2=size(S::b2), size3=size(S::b3);
    static constexpr int quad = size0 + size1 + size2 + size3;
    __device__ static int offset(int t) {
        const int part = t & 3;
        return (t >> 2) * quad + (part >= 1 ? size0 : 0) +
               (part >= 2 ? size1 : 0) + (part >= 3 ? size2 : 0);
    }
};

// For every group u, reduce the predecessor states (h << (16-Next)) | u.
// The current emission is consumed here, before materializing a 65,536-cost vector.
template<int Cur, int Next, bool Save, bool Weighted>
__device__ __forceinline__ void advance(float (&front)[frontier_regs],
        const float (&recon)[row_regs], float *lds, uint8_t *trace, float target,
        float importance) {
    constexpr int incoming = states >> Cur, outgoing = states >> Next;
    constexpr int chunks = incoming > lds_floats ? 2 : 1;
    constexpr int span = incoming / chunks;
    constexpr int groups = outgoing / stride;
    float best[run * groups];
    unsigned top[run * groups];
    #pragma unroll
    for (int i=0; i<run*groups; ++i) { best[i]=INFINITY; top[i]=0; }
    #pragma unroll
    for (int half=0; half<chunks; ++half) {
        __syncthreads();
        #pragma unroll
        for (int i=0; i<span/stride; ++i) {
            int index=i*stride+run*threadIdx.x;
            #pragma unroll
            for (int side=0;side<run;++side) lds[index+side]=front[half*(span/threads)+run*i+side];
        }
        __syncthreads();
        #pragma unroll
        for (int h=half*(1<<Next)/chunks; h<(half+1)*(1<<Next)/chunks; ++h) {
            #pragma unroll
            for (int g=0; g<groups; ++g) {
                int base=h*outgoing+g*stride+run*threadIdx.x;
                #pragma unroll
                for (int side=0; side<run; ++side) {
                    float pred=lds[((base+side)>>Cur)-half*span];
                    float error=target-recon[(h*groups+g)*run+side];
                    float emission=error*error;
                    if constexpr (Weighted) emission*=importance;
                    float score=pred+emission;
                    int i=run*g+side;
                    if (score<best[i]) { best[i]=score; if constexpr(Save) top[i]=h; }
                }
            }
        }
    }
    #pragma unroll
    for (int g=0; g<groups; ++g) {
        unsigned packed=0;
        #pragma unroll
        for(int side=0;side<run;++side) {
            front[run*g+side]=best[run*g+side];
            if constexpr(Save) packed |= top[run*g+side]<<(side*4);
        }
        if constexpr(Save) {
            const int i=g*threads+threadIdx.x;
            if constexpr(run==2) trace[i]=uint8_t(packed);
            if constexpr(run==4) reinterpret_cast<uint16_t*>(trace)[i]=uint16_t(packed);
            if constexpr(run==8) reinterpret_cast<uint32_t*>(trace)[i]=packed;
        }
    }
}

template<int Rate, bool Warm, bool Fast, bool Weighted>
__global__ __launch_bounds__(threads,1) void path(const float *weights,const float *scales,
        const float *importance,uint8_t *ring,int *seeds,int16_t *paths) {
    using L=Layout<Rate>;
    using S=typename L::S;
    const int row=blockIdx.x, lane=threadIdx.x;
    const float *w=weights+size_t(row)*128;
    // Warm traceback reads only the first 12 or 16 positions after wrapping.
    constexpr int trace_quads=Warm ? (Fast ? 3 : 4) : 32;
    uint8_t *trace=ring+size_t(row)*(trace_quads*L::quad);
    const int seed=Warm ? 0 : seeds[row];
    __shared__ float lds[lds_floats];
    float front[frontier_regs];
    float recon[row_regs];
    #pragma unroll
    for (int i=0;i<row_regs;++i) {
        int state=(i/run)*stride+run*lane+(i%run);
        recon[i]=scales[row]*float(decode_1mad_i8(state));
    }
    #pragma unroll
    for (int i=0;i<(row_regs>>S::b0);++i) {
        int u=(i/run)*stride+run*lane+(i%run);
        front[i]=Warm || u==(seed&((states>>S::b0)-1)) ? 0.0f : INFINITY;
    }
    if constexpr (!Warm) {
        // Only the group containing the clamped seed is reachable at step zero.
        const int base=seed&((states>>S::b0)-1);
        if (lane==0) trace[base>>1]=uint8_t((seed>>(16-S::b0))<<((base&1)*4));
    }
    constexpr int first=Warm && Fast ? 116 : 0;
    constexpr int finish=Warm ? (Fast ? 140 : 144) : 128;
    for (int t=first; t<finish; t+=4) {
        int at=t&127;
        bool save=!Warm || t>=128;
        uint8_t *bp=save ? trace+L::offset(at) : nullptr;
        float d0=Weighted ? importance[at] : 1.0f;
        float d1=Weighted ? importance[at+1] : 1.0f;
        float d2=Weighted ? importance[at+2] : 1.0f;
        float d3=Weighted ? importance[at+3] : 1.0f;
        if (save) {
            advance<S::b0,S::b1,true,Weighted>(front,recon,lds,bp+L::size0,w[at],d0);
            advance<S::b1,S::b2,true,Weighted>(front,recon,lds,bp+L::size0+L::size1,w[at+1],d1);
            advance<S::b2,S::b3,true,Weighted>(front,recon,lds,bp+L::quad-L::size3,w[at+2],d2);
        } else {
            advance<S::b0,S::b1,false,Weighted>(front,recon,lds,nullptr,w[at],d0);
            advance<S::b1,S::b2,false,Weighted>(front,recon,lds,nullptr,w[at+1],d1);
            advance<S::b2,S::b3,false,Weighted>(front,recon,lds,nullptr,w[at+2],d2);
        }
        if (t+4<finish) {
            if (!Warm || t+4>=128)
                advance<S::b3,S::b0,true,Weighted>(front,recon,lds,trace+L::offset((at+4)&127),w[at+3],d3);
            else
                advance<S::b3,S::b0,false,Weighted>(front,recon,lds,nullptr,w[at+3],d3);
        }
    }
    int state=seed;
    if constexpr (Warm) {
        constexpr int width=S::b3;
        constexpr int n=states>>width;
        // Argmin over each group's siblings can reuse the final reduced cost locally.
        float best=INFINITY;
        int winner=0;
        #pragma unroll
        for (int i=0;i<n/threads;++i) {
            int u=(i/run)*stride+run*lane+(i%run);
            #pragma unroll
            for(int sym=0;sym<(1<<width);++sym) {
                int s=(u<<width)|sym;
                float err=w[(finish-1)&127]-scales[row]*float(decode_1mad_i8(s));
                float cost=front[i]+(err*err)*(Weighted ? importance[(finish-1)&127] : 1.0f);
                if(cost<best) { best=cost; winner=s; }
            }
        }
        __syncthreads();
        lds[lane]=best; lds[lane+threads]=float(winner);
        __syncthreads();
        if(lane==0) {
            best=lds[0]; state=int(lds[threads]);
            for(int i=1;i<threads;++i) {
                int s=int(lds[threads+i]);
                if(lds[i]<best || (lds[i]==best && s<state)) { best=lds[i]; state=s; }
            }
        }
    }
    __syncthreads();
    if (lane==0) {
        constexpr int widths[4]={S::b0,S::b1,S::b2,S::b3};
        for(int t=(finish-1)&127;t>=0;--t) {
            int width=widths[t&3], base=state>>width;
            if constexpr(!Warm) paths[row*128+t]=int16_t(state);
            int hi=(trace[L::offset(t)+(base>>1)]>>((base&1)*4))&15;
            state=base|(hi<<(16-width));
        }
        if constexpr(Warm) seeds[row]=state;
        else if(state!=seed) seeds[row]=-1;
    }
}

template<int Rate, bool Fast, bool Weighted=false, bool SeedReady=false>
int launch(int rows,const float *w,const float *scales,const float *importance,
           uint8_t *ring,int *seeds,int16_t *paths,PdxStream stream) {
    constexpr int capacity=int(ring_bytes/(32*Layout<Rate>::quad));
#if defined(__HIPCC__)
    constexpr int warm_capacity=int(ring_bytes/((Fast ? 3 : 4)*Layout<Rate>::quad));
    if constexpr (!SeedReady) for(int i=0;i<rows;i+=warm_capacity) {
        int count=rows-i<warm_capacity ? rows-i : warm_capacity;
        path<Rate,true,Fast,Weighted><<<count,threads,0,stream>>>(w+size_t(i)*128,scales+i,importance,ring,seeds+i,paths+size_t(i)*128);
        if(int error=PDX_LAST_ERROR()) return error;
    }
    // The stream has finished each warm traceback before reusing its ring.
    // Whole 80-CU waves avoid stranding CUs on each capped clamped launch.
    constexpr int compute_units=80;
    constexpr int batch=(capacity/compute_units)*compute_units;
    static_assert(batch>0);
    for(int i=0;i<rows;i+=batch) {
        int count=rows-i<batch ? rows-i : batch;
        path<Rate,false,Fast,Weighted><<<count,threads,0,stream>>>(w+size_t(i)*128,scales+i,importance,ring,seeds+i,paths+size_t(i)*128);
        if(int error=PDX_LAST_ERROR()) return error;
    }
#else
    for(int i=0;i<rows;i+=capacity) {
        const int count=rows-i<capacity ? rows-i : capacity;
        if constexpr (!SeedReady) {
            path<Rate,true,Fast,Weighted><<<count,threads,0,stream>>>(w+size_t(i)*128,scales+i,importance,ring,seeds+i,paths+size_t(i)*128);
            if (int err=PDX_LAST_ERROR()) return err;
        }
        path<Rate,false,Fast,Weighted><<<count,threads,0,stream>>>(w+size_t(i)*128,scales+i,importance,ring,seeds+i,paths+size_t(i)*128);
        if (int err=PDX_LAST_ERROR()) return err;
    }
#endif
    return 0;
}

template<int Rate=8>
int dispatch(int mode,int rate,int rows,const float *w,const float *scales,const float *importance,
             uint8_t *ring,int *seeds,int16_t *paths,PdxStream stream) {
    if(rate==Rate) {
        if(mode==0 && importance) return launch<Rate,false,true>(rows,w,scales,importance,ring,seeds,paths,stream);
        if(mode==0) return launch<Rate,false>(rows,w,scales,importance,ring,seeds,paths,stream);
        if(mode==1 && importance) return launch<Rate,true,true>(rows,w,scales,importance,ring,seeds,paths,stream);
        if(mode==1) return launch<Rate,true>(rows,w,scales,importance,ring,seeds,paths,stream);
        // The second scale-refined search can use the first pass's circular seed.
        if(mode==2 && importance) return launch<Rate,true,true,true>(rows,w,scales,importance,ring,seeds,paths,stream);
        if(mode==2) return launch<Rate,true,false,true>(rows,w,scales,importance,ring,seeds,paths,stream);
        return -1;
    }
    if constexpr(Rate<16) return dispatch<Rate+1>(mode,rate,rows,w,scales,importance,ring,seeds,paths,stream);
    return -1;
}
}
extern "C" int pdx_viterbi_paths(int mode,int rate,int rows,const float *w,const float *scales,
        const float *importance,uint8_t *ring,int *seeds,int16_t *paths,PdxStream stream) {
    if(rows<1 || !w || !scales || !ring || !seeds || !paths) return -1;
    return pdx::compiler::dispatch(mode,rate,rows,w,scales,importance,ring,seeds,paths,stream);
}
