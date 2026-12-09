#pragma once
#include "../runtime/ops.cuh"
namespace pdx::runtime {
struct Best {float value;int token;};
PDX_DEVICE Best better(Best a,Best b) {
    return a.value>b.value || (a.value==b.value && a.token<b.token)?a:b;
}
PDX_DEVICE Best argmax_warp(Best v) {
    for(int d=16;d;d/=2) {
        Best other{__shfl_xor_sync(~0u,v.value,d),__shfl_xor_sync(~0u,v.token,d)};
        v=better(v,other);
    }
    return v;
}
__global__ void argmax_tiles(const float *logits,int rows,const int *physical_to_id,Best *tiles) {
    __shared__ Best winners[8];int tid=threadIdx.x,t=blockIdx.y;
    Best best{-CUDART_INF_F,INT_MAX};
    for(int j=blockIdx.x*1024+tid;j<min(rows,int(blockIdx.x+1)*1024);j+=256) {
        best=better(best,{logits[t*rows+j],physical_to_id?physical_to_id[j]:j});
    }
    best=argmax_warp(best);
    if(tid%32==0) winners[tid/32]=best;
    __syncthreads();
    if(tid<32) {
        best=argmax_warp(tid<8?winners[tid]:Best{-CUDART_INF_F,INT_MAX});
        if(!tid) tiles[t*gridDim.x+blockIdx.x]=best;
    }
}
__global__ void argmax_final(const Best *tiles,int n,int *ids) {
    __shared__ Best warp[8];int t=blockIdx.x,tid=threadIdx.x;
    Best b=tid<n?tiles[t*n+tid]:Best{-CUDART_INF_F,INT_MAX};
    b=argmax_warp(b);if(tid%32==0)warp[tid/32]=b;
    __syncthreads();
    if(tid<32) {
        b=argmax_warp(tid<8?warp[tid]:Best{-CUDART_INF_F,INT_MAX});if(!tid) ids[t]=b.token;
    }
}
__global__ void verify(const int *draft,const int *target,int k,Verdict *receipt,Cursor *cur) {
    int a=0;
    while(a<k && draft[a+1]==target[a]) {receipt->ids[a]=target[a];a++;}
    receipt->ids[a]=target[a];receipt->count=a+1;cur->count=a+1;
}
__global__ void advance(Cursor *cur,int fixed) {cur->pos+=fixed?fixed:cur->count;}
__global__ void finish_step(Cursor *cur,const Verdict *vote,const float *h,float *last,int *root,int hidden) {
    for(int j=threadIdx.x;j<hidden;j+=256) last[j]=h[(vote->count-1)*hidden+j];
    if(!threadIdx.x) {root[0]=vote->ids[vote->count-1];cur->pos+=vote->count;}
}
__global__ void shift_hidden(const float *last,const float *h,float *dst,int m,int hidden) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<m*hidden) dst[i]=i<hidden?last[i]:h[i-hidden];
}
}
