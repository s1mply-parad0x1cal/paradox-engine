#pragma once
#include "../runtime/ops.cuh"
namespace pdx::runtime {
struct Gdn {
    U16 *states, *conv, *extra_s, *extra_c;
    const U16 *conv_w, *a, *b, *bias;
    const float *alog, *gain;
    int layer, hidden, key_heads, value_heads, linear_layers;
    __host__ __device__ int key_width() const { return key_heads * 128; }
    __host__ __device__ int value_width() const { return value_heads * 128; }
    __host__ __device__ int conv_width() const { return 2 * key_width() + value_width(); }
    __host__ __device__ int qkvz() const { return conv_width() + value_width(); }
    __host__ __device__ int value_group() const { return value_heads / key_heads; }
    __host__ __device__ int state_size() const { return value_heads * 128 * 128; }
    __host__ __device__ int conv_size() const { return 3 * conv_width(); }
    __device__ U16 *state(int slot) const {
        if (!extra_s) return states + size_t(layer) * state_size();
        return slot == 9 ? extra_s + size_t(layer) * state_size()
                         : states + (size_t(slot) * linear_layers + layer) * state_size();
    }
    __device__ U16 *hist(int slot) const {
        if (!extra_s) return slot ? extra_c : conv + size_t(layer) * conv_size();
        return slot == 9 ? extra_c + size_t(layer) * conv_size()
                         : conv + (size_t(slot) * linear_layers + layer) * conv_size();
    }
};
__global__ void gdn_gates(Gdn g,const float *norm,float2 *ab) {
    const int h=blockIdx.x,t=blockIdx.y;
    float a=0,b=0;
    for(int i=threadIdx.x;i<g.hidden;i+=128) {
        float x=norm[t*g.hidden+i];
        a=fmaf(x,from_bf(g.a[h*g.hidden+i]),a);
        b=fmaf(x,from_bf(g.b[h*g.hidden+i]),b);
    }
    a=block_sum<128>(a);b=block_sum<128>(b);
    if(threadIdx.x==0) {
        float u=bf(a)+from_bf(g.bias[h]);
        ab[t*g.value_heads+h]=make_float2(-pdx::portable_exp_exact(g.alog[h])*(fmaxf(0,u)+float(log1p(double(pdx::portable_exp_exact(-fabsf(u)))))),bf(sigmoid(bf(b))));
    }
}
PDX_DEVICE float conv_act(const U16 *w,const float (&hist)[3],float now) {
    float s=0;
    #pragma unroll
    for(int i=0;i<3;i++) s=fmaf(from_bf(w[i]),hist[i],s);
    return bf(silu(bf(fmaf(from_bf(w[3]),now,s))));
}
PDX_DEVICE int channel(const Gdn &g,int h,int part,int d) {
    return part==2?2*g.key_width()+h*128+d:part*g.key_width()+(h/g.value_group())*128+d;
}
// One CTA per value head. Two threads cover the two K halves of each V column.
__global__ __launch_bounds__(256,1) void gdn_verify(Gdn g,const float *qkvz,const float2 *ab,
                                                      float *out,int m) {
    int tid=threadIdx.x,h=blockIdx.x,d=tid%128,half=tid/128;
    const int cw = g.conv_width(), qkvz_w = g.qkvz(), vw = g.value_width(), vg = g.value_group(), vh = g.value_heads;
    __shared__ float q[128],k[128],v[128],partial[256];
    float s[64],hist[3][3];
    #pragma unroll
    for(int j=0;j<64;j++) s[j]=from_bf(g.state(0)[h*16384+(half*64+j)*128+d]);
    #pragma unroll
    for(int p=0;p<3;p++) {
        int c=channel(g,h,p,d);
        for(int j=0;j<3;j++) hist[p][j]=from_bf(g.hist(0)[j*cw+c]);
    }
    for(int t=0;t<m;t++) {
        if(!half) {
            for(int p=0;p<3;p++) {
                int c=channel(g,h,p,d);float now=bf(qkvz[t*qkvz_w+c]);
                float y=conv_act(g.conv_w+c*4,hist[p],now);
                if(p==0) q[d]=y; else if(p==1) k[d]=y; else v[d]=y;
                hist[p][0]=hist[p][1];hist[p][1]=hist[p][2];hist[p][2]=now;
                if(p==2 || h%vg==0) for(int j=0;j<3;j++) g.hist(t+1)[j*cw+c]=bits_bf(hist[p][j]);
            }
        }
        __syncthreads();
        float iq=pdx::portable_rsqrt(block_sum<256>(half?0:q[d]*q[d])+1e-6f);
        float ik=pdx::portable_rsqrt(block_sum<256>(half?0:k[d]*k[d])+1e-6f);
        if(!half) {q[d]=q[d]*iq*kInvSqrt128;k[d]*=ik;}
        __syncthreads();
        float2 gates=ab[t*vh+h];float decay=pdx::portable_exp_exact(gates.x),kv=0;
        #pragma unroll
        for(int j=0;j<64;j++) {
            s[j]*=decay;kv=fmaf(s[j],k[half*64+j],kv);
        }
        partial[tid]=kv;__syncthreads();
        float delta=(v[d]-(partial[d]+partial[d+128]))*gates.y,y=0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<64;j++) {
            s[j]=fmaf(k[half*64+j],delta,s[j]);
            y=fmaf(s[j],q[half*64+j],y);
            U16 stored=bits_bf(s[j]);
            g.state(t+1)[h*16384+(half*64+j)*128+d]=stored;
            s[j]=from_bf(stored);
        }
        partial[tid]=y;__syncthreads();
        y=bf(partial[d]+partial[d+128]);
        float inv=pdx::portable_rsqrt(block_sum<256>(half?0:y*y)/128+1e-6f);
        if(!half) out[t*vw+h*128+d]=bf(bf(y*inv)*g.gain[d]*silu(bf(qkvz[t*qkvz_w+cw+h*128+d])));
        __syncthreads();
    }
}
__global__ void select_gdn_state(U16 *s,U16 *extra,int stride,int linear_layers,const Cursor *cursor) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<linear_layers*stride) {
        int slot=cursor->count;
        s[i]=(slot==9?extra:s+size_t(slot)*linear_layers*stride)[i];
    }
}
// Chunk-local transformed Q, K and V. Save the three raw projection taps separately
// until every CTA has consumed the old history.
__global__ void chunk_conv(Gdn g,const float *qkvz,float *q,float *k,float *v,int m) {
    int t=blockIdx.y,h=blockIdx.x,d=threadIdx.x,idx=(t*g.value_heads+h)*128+d;
    const int cw = g.conv_width(), qkvz_w = g.qkvz(), vg = g.value_group();
    float val[3];
    for(int p=0;p<3;p++) {
        int c=channel(g,h,p,d);float prev[3];
        for(int j=0;j<3;j++) {
            int src=t+j-3;
            prev[j]=src<0?from_bf(g.hist(0)[(src+3)*cw+c]):bf(qkvz[src*qkvz_w+c]);
        }
        val[p]=conv_act(g.conv_w+c*4,prev,bf(qkvz[t*qkvz_w+c]));
        if(t>=m-3 && (p==2 || h%vg==0)) g.hist(1)[(t-m+3)*cw+c]=bits_bf(qkvz[t*qkvz_w+c]);
    }
    q[idx]=(val[0]*pdx::portable_rsqrt(block_sum<128>(val[0]*val[0])+1e-6f))*kInvSqrt128;
    k[idx]=val[1]*pdx::portable_rsqrt(block_sum<128>(val[1]*val[1])+1e-6f);
    v[idx]=val[2];
}
constexpr int C=64;
struct WY {float *q,*k,*v,*inverse,*causal,*prefix,*state,*rhs,*delta,*incoming;};
__global__ void wy_prefix(WY w,const float2 *ab,int m,int vh) {
    int h=threadIdx.x,t0=blockIdx.x*C,chunk=blockIdx.x*vh+h;
    if(h>=vh) return;
    float decay=0;
    for(int t=0;t<C;t++) {
        if(t+t0<m)decay+=ab[(t+t0)*vh+h].x;
        w.prefix[chunk*C+t]=decay;
    }
}
__global__ void wy_products(WY w,const float2 *ab,int m,int vh) {
    int tile=blockIdx.z,row=(tile/4)*16,col=(tile%4)*16;
    if(col>row)return;
    int h=blockIdx.x,t0=blockIdx.y*C,chunk=blockIdx.y*vh+h,tid=threadIdx.x;
    __shared__ float q[128][17],ki[128][17],kj[128][17];
    for(int ix=tid;ix<16*128;ix+=128) {
        int d=ix%128,t=ix/128,i=t0+row+t,j=t0+col+t;
        q[d][t]=i<m?w.q[(i*vh+h)*128+d]:0;
        ki[d][t]=i<m?w.k[(i*vh+h)*128+d]:0;
        kj[d][t]=j<m?w.k[(j*vh+h)*128+d]:0;
    }
    __syncthreads();
    int i=tid/8,j=2*(tid%8);
    float k0=0,k1=0,q0=0,q1=0;
    #pragma unroll 4
    for(int d=0;d<128;d++) {
        float left=ki[d][i],query=q[d][i],a=kj[d][j],b=kj[d][j+1];
        k0=fmaf(left,a,k0);k1=fmaf(left,b,k1);q0=fmaf(query,a,q0);q1=fmaf(query,b,q1);
    }
    i+=row;j+=col;
    for(int z=0;z<2;z++) {
        int at=(chunk*C+i)*C+j+z;bool valid=j+z<=i && t0+i<m;
        float decay=valid?pdx::portable_exp_exact(w.prefix[chunk*C+i]-w.prefix[chunk*C+j+z]):0.f;
        float beta=valid?ab[(t0+i)*vh+h].y:0.f;
        w.inverse[at]=(z?k1:k0)*(decay*beta);w.causal[at]=(z?q1:q0)*decay;
    }
}
// Invert unit lower-triangular (I+L) in each independent 64-position chunk.
__global__ void wy_factors(WY w,int vh) {
    int h=blockIdx.x,chunk=blockIdx.y*vh+h,tid=threadIdx.x;
    __shared__ float lower[C][C+1],inverse[C][C+1];
    for(int pair=tid;pair<C*C;pair+=128) {
        int i=pair/C,j=pair%C;
        lower[i][j]=j<i?w.inverse[chunk*C*C+pair]:0;
        inverse[i][j]=i==j?1.f:0.f;
    }
    __syncthreads();
    for(int i=1;i<C;i++) {
        if(tid<i) {
            float z=0;for(int j=tid;j<i;j++) z=fmaf(-lower[i][j],inverse[j][tid],z);
            inverse[i][tid]=z;
        }
        __syncthreads();
    }
    for(int i=tid;i<C*C;i+=128) w.inverse[chunk*C*C+i]=inverse[i/C][i%C];
}
// Only the FP32 state crosses chunk boundaries. Parallelize the dense products
// over every token, channel and head inside a chunk.
__global__ void wy_rhs(Gdn g,WY w,const float2 *ab,int start,int len,bool from_fp32=false) {
    const int vh=g.value_heads;
    int h=blockIdx.x,token0=blockIdx.y*16,v0=blockIdx.z*32,tid=threadIdx.x,chunk=start/C*vh+h;
    int row=tid/8,d=(tid%8)*4;
    __shared__ float ss[16][32],qs[16][17],ks[16][17];
    float qdot[4]={},kdot[4]={};
    for(int kb=0;kb<128;kb+=16) {
        for(int j=tid;j<16*32;j+=128) {
            int ix=(h*128+kb+j/32)*128+v0+j%32;
            ss[j/32][j%32]=(start||from_fp32)?w.state[ix]:from_bf(g.state(0)[ix]);
        }
        for(int j=tid;j<16*16;j+=128) {
            int t=token0+j/16,at=((start+t)*vh+h)*128+kb+j%16;
            qs[j/16][j%16]=t<len?w.q[at]:0;ks[j/16][j%16]=t<len?w.k[at]:0;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<16;j++) {
            float q=qs[row][j],k=ks[row][j];
            for(int z=0;z<4;z++){float v=ss[j][d+z];qdot[z]=fmaf(q,v,qdot[z]);kdot[z]=fmaf(k,v,kdot[z]);}
        }
        __syncthreads();
    }
    int i=token0+row;
    if(i>=len)return;
    int at=((start+i)*vh+h)*128+v0+d,dst=(h*C+i)*128+v0+d;
    float decay=pdx::portable_exp_exact(w.prefix[chunk*C+i]),beta=ab[(start+i)*vh+h].y;
    for(int z=0;z<4;z++) {
        w.rhs[dst+z]=beta*(w.v[at+z]-decay*kdot[z]);
        w.incoming[dst+z]=decay*qdot[z];
    }
}
__global__ void wy_solve(WY w,int start,int vh) {
    int h=blockIdx.x,i=blockIdx.y,d=threadIdx.x,chunk=start/C*vh+h;
    float sum=0;for(int j=0;j<=i;j++) sum=fmaf(w.inverse[(chunk*C+i)*C+j],w.rhs[(h*C+j)*128+d],sum);
    w.delta[(h*C+i)*128+d]=sum;
}
__global__ void wy_output(Gdn g,WY w,const float *qkvz,float *out,int start) {
    const int vh=g.value_heads,vw=g.value_width(),qkvz_w=g.qkvz(),cw=g.conv_width();
    int h=blockIdx.x,i=blockIdx.y,d=threadIdx.x,t=start+i,chunk=start/C*vh+h;
    float y=w.incoming[(h*C+i)*128+d];
    for(int j=0;j<=i;j++) y=fmaf(w.causal[(chunk*C+i)*C+j],w.delta[(h*C+j)*128+d],y);
    y=bf(y);float inv=pdx::portable_rsqrt(block_sum<128>(y*y)/128+1e-6f);
    out[t*vw+h*128+d]=bf(bf(y*inv)*g.gain[d]*silu(bf(qkvz[t*qkvz_w+cw+h*128+d])));
}
__global__ void wy_state(Gdn g,WY w,int start,int len,bool last,bool from_fp32=false,bool keep_fp32=false) {
    const int vh=g.value_heads;
    int h=blockIdx.x,k0=blockIdx.y*16,v0=blockIdx.z*32,tid=threadIdx.x;
    int k=tid/8,v=4*(tid%8),chunk=start/C*vh+h,idx=(h*128+k0+k)*128+v0+v;
    float loglast=w.prefix[chunk*C+len-1],decay=pdx::portable_exp_exact(loglast),state[4];
    for(int z=0;z<4;z++)state[z]=decay*((start||from_fp32)?w.state[idx+z]:from_bf(g.state(0)[idx+z]));
    __shared__ float keys[16][17],delta[16][32];
    for(int t0=0;t0<len;t0+=16) {
        for(int j=tid;j<16*16;j+=128) {
            int t=t0+j/16;
            keys[j%16][j/16]=t<len?pdx::portable_exp_exact(loglast-w.prefix[chunk*C+t])*w.k[((start+t)*vh+h)*128+k0+j%16]:0;
        }
        for(int j=tid;j<16*32;j+=128) {
            int t=t0+j/32;
            delta[j/32][j%32]=t<len?w.delta[(h*C+t)*128+v0+j%32]:0;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<16;j++)for(int z=0;z<4;z++)state[z]=fmaf(keys[k][j],delta[j][v+z],state[z]);
        __syncthreads();
    }
    for(int z=0;z<4;z++) {
        if(last) { g.state(0)[idx+z]=bits_bf(state[z]); if(keep_fp32) w.state[idx+z]=state[z]; } else w.state[idx+z]=state[z];
    }
}
struct Replay { float *qkv; float2 *ab; };
struct ReplayLayer { Gdn gdn; Replay input; };
__global__ void save_replay(Replay dst,const float *qkvz,const float2 *ab,int m,int cw,int qkvz_w,int vh) {
    int t=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cw) dst.qkv[t*cw+i]=qkvz[t*qkvz_w+i];
    if(i<vh) dst.ab[t*vh+i]=ab[t*vh+i];
}
template<int Columns,bool Commit>
__global__ __launch_bounds__(Columns*4, 1) void replay_gdn(Gdn g,const float *raw,const float2 *ab,
        float *out,int m,const ReplayLayer *layers,const Cursor *cur) {
    static_assert(Columns==64 || Columns==128);
    constexpr int threads=Columns*4;
    if constexpr (Commit) {
        auto layer=layers[blockIdx.y];
        g=layer.gdn;raw=layer.input.qkv;ab=layer.input.ab;m=cur->count;
    }
    const int cw=g.conv_width(),qkvz_w=g.qkvz(),vw=g.value_width(),vh=g.value_heads,vg=g.value_group();
    const int tid=threadIdx.x,h=blockIdx.x/(128/Columns),col0=(blockIdx.x%(128/Columns))*Columns;
    const int col=tid%Columns+col0,strip=tid/Columns;
    const int stride=Commit?cw:qkvz_w;
    __shared__ float q[128],k[128],v[128],history[3][3][128],partial[2][Columns];
    float state[32];
    #pragma unroll
    for(int j=0;j<32;++j) state[j]=from_bf(g.state(0)[h*16384+(strip*32+j)*128+col]);
    if(tid<128) {
        for(int p=0;p<3;++p)
            for(int j=0;j<3;++j) history[p][j][tid]=from_bf(g.hist(0)[j*cw+channel(g,h,p,tid)]);
    }
    #pragma unroll 1
    for(int t=0;t<m;++t) {
        if(tid<128) {
            #pragma unroll
            for(int p=0;p<3;++p) {
                int c=channel(g,h,p,tid);
                float now=bf(raw[t*stride+c]);
                float prev[3]={history[p][0][tid],history[p][1][tid],history[p][2][tid]};
                float y=conv_act(g.conv_w+c*4,prev,now);
                if(p==0) q[tid]=y; else if(p==1) k[tid]=y; else v[tid]=y;
                history[p][0][tid]=prev[1];history[p][1][tid]=prev[2];history[p][2][tid]=now;
            }
        }
        __syncthreads();
        float iq=pdx::portable_rsqrt(block_sum<threads>(tid<128?q[tid]*q[tid]:0.f)+1e-6f);
        float ik=pdx::portable_rsqrt(block_sum<threads>(tid<128?k[tid]*k[tid]:0.f)+1e-6f);
        if(tid<128) { q[tid]=(q[tid]*iq)*kInvSqrt128;k[tid]*=ik; }
        __syncthreads();
        float2 gates=ab[t*vh+h];
        float decay=pdx::portable_exp_exact(gates.x);
        float kw=k[strip*32+(tid%32)],qw=q[strip*32+(tid%32)];
        for(int step=0;step<2;++step) {
            if(strip%2==step) {
                float kv=step?partial[strip/2][col-col0]:0.f;
                #pragma unroll
                for(int j=0;j<32;++j) {
                    state[j]*=decay;kv=fmaf(state[j],__shfl_sync(~0u,kw,j),kv);
                }
                partial[strip/2][col-col0]=kv;
            }
            __syncthreads();
        }
        float delta=(v[col]-(partial[0][col-col0]+partial[1][col-col0]))*gates.y;
        __syncthreads();
        for(int step=0;step<2;++step) {
            if(strip%2==step) {
                float y=step?partial[strip/2][col-col0]:0.f;
                #pragma unroll
                for(int j=0;j<32;++j) {
                    float updated=fmaf(__shfl_sync(~0u,kw,j),delta,state[j]);
                    if constexpr (!Commit) y=fmaf(updated,__shfl_sync(~0u,qw,j),y);
                    state[j]=bf(updated);
                }
                if constexpr (!Commit) partial[strip/2][col-col0]=y;
            }
            __syncthreads();
        }
        if constexpr (!Commit) {
            float y=bf(partial[0][col-col0]+partial[1][col-col0]);
            if constexpr (Columns==128) {
                float inv=pdx::portable_rsqrt(block_sum<threads>(strip==0?y*y:0.f)/128+1e-6f);
                if(strip==0)
                    out[t*vw+h*128+col]=bf(bf(y*inv)*g.gain[col]*silu(bf(raw[t*stride+cw+h*128+col])));
            } else if(strip==0) out[t*vw+h*128+col]=y;
        }
        __syncthreads();
    }
    if constexpr (Commit) {
        #pragma unroll
        for(int j=0;j<32;++j) g.state(0)[h*16384+(strip*32+j)*128+col]=bits_bf(state[j]);
        if(tid<128 && col0==0)
            for(int p=0;p<3;++p) if(p==2 || h%vg==0)
                for(int j=0;j<3;++j) g.extra_c[(g.layer*3+j)*cw+channel(g,h,p,tid)]=bits_bf(history[p][j][tid]);
    }
}
__global__ void normalize_gdn_columns(Gdn g,const float *raw,float *out) {
    int h=blockIdx.x,t=blockIdx.y,d=threadIdx.x;
    const int vw=g.value_width(),qkvz_w=g.qkvz(),cw=g.conv_width();
    float *elem=out+t*vw+h*128+d;
    float y=*elem,inv=pdx::portable_rsqrt(block_sum<128>(y*y)/128+1e-6f);
    *elem=bf(bf(y*inv)*g.gain[d]*silu(bf(raw[t*qkvz_w+cw+h*128+d])));
}
}
