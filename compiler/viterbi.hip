// Exact predecessor reduction for all 65,536 states of one trellis per workgroup.
// Keep the full frontier in VGPRs. Siblings reuse their minimum through LDS.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include <limits>
#include "../csrc/include/idp_trellis_common.h"

namespace {
constexpr int threads = 512;
constexpr int states = 65536;
constexpr int per_thread = states / threads;

template<int Bits>
__device__ __forceinline__ void advance(float (&cost)[per_thread], const uint32_t (&codes)[per_thread/4],
        float *shared, uint8_t *trace, float target, float scale) {
    constexpr int groups = per_thread >> Bits;
    const int lane = threadIdx.x;
    // All readers must finish the previous step before a writer reuses LDS.
    __syncthreads();
    #pragma unroll
    for (int group=0; group<groups; ++group) {
        float best=cost[group];
        unsigned selected=0;
        #pragma unroll
        for (int hi=1; hi<(1<<Bits); ++hi) {
            float candidate=cost[group+hi*groups];
            if (candidate<best) { best=candidate; selected=hi; }
        }
        shared[group*threads+lane]=best;
        if (trace) trace[group*threads+lane]=selected;
    }
    __syncthreads();
    #pragma unroll
    for (int i=0; i<per_thread; ++i) {
        const int q=static_cast<int8_t>(codes[i/4] >> (8*(i%4)));
        const float error=target-scale*float(q);
        cost[i]=shared[(i*threads+lane)>>Bits]+error*error;
    }
}

template<int Rate, bool Warm>
__global__ __launch_bounds__(threads,1)
void path(const float *input, const float *scales, uint8_t *backs, int *seeds,
          int16_t *state_path) {
    using S=pdx::QuadSchedule<Rate>;
    constexpr int pitch=states >> S::b3; // b3 is always a minimum width
    const int lane=threadIdx.x;
    const int row=blockIdx.x;
    __shared__ float shared[pitch];
    uint8_t *trace=backs+size_t(row)*128*pitch;
    const float *target=input+row*128;
    const float scale=scales[row];
    const int seed=Warm ? 0 : seeds[row];
    float cost[per_thread];
    uint32_t codes[per_thread/4];
    #pragma unroll
    for (int i=0; i<per_thread/4; ++i) {
        uint32_t packed=0;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int s=(4*i+j)*threads+lane;
            packed |= uint32_t(uint8_t(pdx::decode_1mad_i8(s)))<<(8*j);
            cost[4*i+j]=(Warm || s==seed) ? 0.0f : INFINITY;
        }
        codes[i]=packed;
    }
    for (int t=0;t<(Warm ? 144 : 128);t+=4) {
        const int offset=Warm ? t-128 : t;
        uint8_t *bp=offset>=0 ? trace+offset*pitch : nullptr;
        advance<S::b0>(cost,codes,shared,bp,target[t&127],scale);
        advance<S::b1>(cost,codes,shared,bp ? bp+pitch : nullptr,target[(t+1)&127],scale);
        advance<S::b2>(cost,codes,shared,bp ? bp+2*pitch : nullptr,target[(t+2)&127],scale);
        advance<S::b3>(cost,codes,shared,bp ? bp+3*pitch : nullptr,target[(t+3)&127],scale);
    }
    int last=seed;
    if constexpr (Warm) {
        int index=lane;
        float best=cost[0];
        #pragma unroll
        for (int i=1;i<per_thread;++i)
            if (cost[i]<best) { best=cost[i]; index=i*threads+lane; }
        __syncthreads();
        shared[lane]=best;
        shared[threads+lane]=float(index);
        __syncthreads();
        if (lane==0) {
            last=int(shared[threads]);
            best=shared[0];
            for (int l=1;l<threads;++l) {
                int s=int(shared[threads+l]);
                if (shared[l]<best || (shared[l]==best && s<last)) { last=s; best=shared[l]; }
            }
        }
    }
    __syncthreads();
    if (!lane) {
        constexpr int widths[4]={S::b0,S::b1,S::b2,S::b3};
        for (int t=(Warm ? 15 : 127);t>=0;--t) {
            const int width=widths[t%4];
            if constexpr (!Warm) state_path[row*128+t]=static_cast<int16_t>(last);
            const int base=last>>width;
            last=base|(int(trace[t*pitch+base])<<(16-width));
        }
        if constexpr (Warm) seeds[row]=last;
        else if (last!=seed) seeds[row]=-1;
    }
}

template<int Rate=8>
hipError_t dispatch(int rate, int rows, const float *w, const float *scales,
                    uint8_t *backs, int *seeds, int16_t *state_path, hipStream_t stream) {
    if (rate==Rate) {
        path<Rate,true><<<rows,threads,0,stream>>>(w,scales,backs,seeds,state_path);
        auto error=hipGetLastError();
        if (error!=hipSuccess) return error;
        path<Rate,false><<<rows,threads,0,stream>>>(w,scales,backs,seeds,state_path);
        return hipGetLastError();
    }
    if constexpr (Rate<16) return dispatch<Rate+1>(rate,rows,w,scales,backs,seeds,state_path,stream);
    return hipErrorInvalidValue;
}
}
extern "C" int pdx_viterbi(int rate,int rows,const float *w,const float *scales,uint8_t *backs,
                           int *seeds,int16_t *state_path,hipStream_t stream) {
    return dispatch(rate,rows,w,scales,backs,seeds,state_path,stream);
}
