#pragma once
#include "../common/pdx_math.h"
#include "../common/pdx_descriptors.h"
namespace pdx::runtime {
using pdx::Section;
using pdx::Cursor;
using pdx::Verdict;
using U16 = uint16_t;
PDX_DEVICE U16 bits_bf(float x) {
    unsigned b=__float_as_uint(x);
    return (b+0x7fff+((b>>16)&1))>>16;
}
PDX_DEVICE float from_bf(U16 x) {return __uint_as_float(unsigned(x)<<16);}
PDX_DEVICE float bf(float x) {return from_bf(bits_bf(x));}
PDX_DEVICE float sigmoid(float x) {return 1.f/(1.f+pdx::portable_exp_exact(-x));}
PDX_DEVICE float silu(float x) {return x*sigmoid(x);}
PDX_DEVICE float warp_sum(float x) {
    for(int d=16;d;d/=2) x+=__shfl_xor_sync(~0u,x,d);
    return x;
}
template<int Threads> PDX_DEVICE float block_sum(float x) {
    __shared__ float partial[Threads/32];
    x=warp_sum(x);
    if((threadIdx.x&31)==0) partial[threadIdx.x/32]=x;
    __syncthreads();
    x=threadIdx.x<Threads/32?partial[threadIdx.x]:0;
    x=warp_sum(x);
    if(threadIdx.x==0) partial[0]=x;
    __syncthreads();
    x=partial[0];
    __syncthreads();
    return x;
}
PDX_DEVICE void emit_q8(float (&v)[4],int *x,float *dx,int block) {
    int packed;float scale;
    fwht128_q8_warp(v,packed,scale);
    x[block*32+(threadIdx.x&31)]=packed;
    if(!(threadIdx.x&31)) dx[block]=scale;
}
// Each CTA consumes one residual row. Preserve the rounded skip connection
// and hand normalized values directly to the four-lane FWHT fragments.
__global__ void residual_norm(float *res,const float *add,const U16 *gain,
                              const float *diag,int *x,float *dx,float *norm,int stride,int hidden) {
    __shared__ float row[kMaxHidden];
    int t=blockIdx.x;
    float sq=0;
    for(int j=threadIdx.x;j<hidden;j+=blockDim.x) {
        float v=res[t*hidden+j];
        if(add) {v=bf(v+bf(add[t*hidden+j]));res[t*hidden+j]=v;}
        row[j]=v;sq=fmaf(v,v,sq);
    }
    float inv=pdx::portable_rsqrt(block_sum<256>(sq)/float(hidden)+1.e-6f);
    for(int quad=threadIdx.x;quad<hidden/4;quad+=256) {
        float v[4];
        #pragma unroll
        for(int i=0;i<4;i++) {
            int j=4*quad+i;
            float y=bf(row[j]*inv*(1.f+from_bf(gain[j])));
            if(norm) norm[t*stride+j]=y;
            v[i]=diag?y*diag[j]:0;
        }
        if(diag) emit_q8(v,x,dx,t*(hidden/128)+quad/32);
    }
}
__global__ void swiglu_q8(const float *gu,const float *diag,int *x,float *dx,int m,int intermediate) {
    int quad=blockIdx.x*blockDim.x+threadIdx.x;
    int qpt=intermediate/4;
    int t=quad/qpt,j=(quad%qpt)*4;
    if(t>=m) return;
    float v[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
        const float *g=gu+t*(2*intermediate)+j+i;
        v[i]=bf(bf(silu(bf(*g)))*bf(g[intermediate]))*diag[j+i];
    }
    emit_q8(v,x,dx,quad/32);
}
PDX_DEVICE int embed_code(const uint32_t *p,int rate,int end) {
    int word=(end-1)/32,shift=end-word*32;
    uint32_t z=p[word*32];
    if(shift!=32) z=__funnelshift_l(z,p[(word?word-1:rate-1)*32],shift);
    return rate==24 ? int(z<<26)>>26 : decode_1mad_i8(z&65535);
}
PDX_DEVICE int embed_bit_width(int rate, int i) {
    if (rate == 24) return 6;
    if (i == 0) return (rate >= 13) ? 4 : ((rate >= 9) ? 3 : 2);
    if (i == 1) return (rate >= 15) ? 4 : ((rate >= 11) ? 3 : 2);
    if (i == 2) return (rate >= 14) ? 4 : ((rate >= 10) ? 3 : 2);
    return (rate == 16) ? 4 : ((rate >= 12) ? 3 : 2);
}
__global__ void embedding(const int *ids,const int *map,Section hot,Section tail,
                          const float *diag,float *out,int m,int hidden) {
    int qpt=hidden/4,blocks=hidden/128;
    int quad=blockIdx.x*blockDim.x+threadIdx.x,lane=quad%32,kb=(quad/32)%blocks,t=quad/qpt;
    if(t>=m) return;
    int r=map[ids[t]];
    Section s=r<hot.rows?hot:tail;
    if(r>=hot.rows) r-=hot.rows;
    int tile=kb*(s.rows/32)+r/32;
    const uint32_t *p=s.words+tile*s.rate*32+r%32;
    float scale=__half2float(__ushort_as_half(s.scales[tile*32+r%32]));
    int end=lane*s.rate;float v[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
        end+=embed_bit_width(s.rate,i);
        v[i]=embed_code(p,s.rate,end)*scale;
    }
    float a=v[0]+v[1],b=v[0]-v[1],c=v[2]+v[3],d=v[2]-v[3];
    v[0]=a+c;v[1]=b+d;v[2]=a-c;v[3]=b-d;
    for(int mask=1;mask<=16;mask*=2) {
        #pragma unroll
        for(int i=0;i<4;i++) {
            float other=__shfl_xor_sync(~0u,v[i],mask);
            v[i]=(lane&mask)?other-v[i]:v[i]+other;
        }
    }
    for(int i=0;i<4;i++) out[quad*4+i]=bf(v[i]*diag[(quad%qpt)*4+i]);
}
}
