#include "idp_trellis_sm61.cuh"
#include <algorithm>
#include <climits>
using namespace pdx::sm61;

#define DECL(n) extern "C" int batch_##n(Projection,int,int,int,Resources*,cudaStream_t)
DECL(1); DECL(2); DECL(3); DECL(4); DECL(5); DECL(6); DECL(7); DECL(8); DECL(9);
extern "C" int run_prefill(Projection,int,int,int,int,Resources*,cudaStream_t);
using Batch = decltype(&batch_1);
static Batch select_batch(int m) {
    static const Batch batch[] = {nullptr,batch_1,batch_2,batch_3,batch_4,batch_5,batch_6,batch_7,batch_8,batch_9};
    return m>=1 && m<=9 ? batch[m] : nullptr;
}
extern "C" int resources(int m,int r,int threads, Resources *out) {
    if (m>=10 && out) return run_prefill({},m,r,threads,0,out,nullptr);
    Batch selected=select_batch(m);
    return selected && out ? selected({},r,threads,0,out,nullptr) : int(cudaErrorInvalidValue);
}
extern "C" int auxiliary(int reduce, Resources *out) {
    const void *kernel = reduce ? (const void*)reduce_blocks : (const void*)fwht_q8;
    cudaFuncAttributes a{}; int ctas=0;
    auto e=cudaFuncGetAttributes(&a,kernel);
    if (e!=cudaSuccess) return e;
    e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas,kernel,128,0);
    *out = {128,int(a.sharedSizeBytes),a.numRegs,int(a.localSizeBytes),ctas};
    return e;
}
namespace pdx::sm61 {
cudaError_t configure(const Projection &p, int m, Geometry &grid) {
    if (m<=0 || (!select_batch(m) && m<10) || p.sections<1 || p.sections>MAX_SECTIONS ||
        p.blocks<=0 || p.rows<=0 || int64_t(p.blocks)*128*m>INT_MAX ||
        int64_t(p.rows)*m>INT_MAX) return cudaErrorInvalidValue;
    int threads=p.rows<=1024 || m<=64 ? 128 : 256;
    int rows_per_cta=m>=10 ? 64 : threads, tiles=0, rate=p.section[0].rate;
    int64_t total=0;
    for (int i=0;i<p.sections;++i) {
        const auto &s=p.section[i];
        if ((s.rate<8 || s.rate>16) && s.rate!=24) return cudaErrorInvalidValue;
        if (s.rows<=0 || s.rows%32 || int64_t(s.rows)*p.blocks*s.rate>INT_MAX)
            return cudaErrorInvalidValue;
        total+=s.rows;
        tiles+=(s.rows-1)/rows_per_cta+1;
        if (s.rate!=rate) rate=0;
    }
    if (total!=p.rows) return cudaErrorInvalidValue;
    int split=p.split;
    if (!split) split=m>=10 ? 1 : std::min({4,p.blocks,(30+tiles-1)/tiles});
    if (split<1 || split>std::min(4,p.blocks) || (m>=10 && split!=1))
        return cudaErrorInvalidValue;
    size_t terms=split>1 ? size_t(m)*p.rows*p.blocks : 0;
    if (terms>INT_MAX) return cudaErrorInvalidValue;
    grid={threads,tiles,split,rate,terms*sizeof(float)};
    return cudaSuccess;
}

cudaError_t launch_projection(const Projection &plan,int m,const float *input,
                              const float *diagonal,cudaStream_t stream) {
    Geometry grid;
    auto err=configure(plan,m,grid);
    if (err!=cudaSuccess) return err;
    Projection p=plan;
    if (!input || !diagonal || !p.x || !p.dx || !p.output ||
        (grid.workspace_bytes && !p.workspace)) return cudaErrorInvalidValue;
    for (int i=0;i<p.sections;++i)
        if (!p.section[i].words || !p.section[i].scales) return cudaErrorInvalidValue;
    p.split=grid.split;
    fwht_q8<<<(p.blocks*m+3)/4,128,0,stream>>>(input,diagonal,p.x,p.dx,p.blocks,m);
    err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    return launch_prepared(p,m,grid,stream);
}

cudaError_t launch_prepared(Projection p,int m,const Geometry &grid,cudaStream_t stream) {
    p.split=grid.split;
    cudaError_t err;
    if (m>=10) return static_cast<cudaError_t>(run_prefill(p,m,grid.rate,grid.threads,grid.tiles,nullptr,stream));
    err=static_cast<cudaError_t>(select_batch(m)(p,grid.rate,grid.threads,grid.tiles,nullptr,stream));
    if (err!=cudaSuccess || p.split==1) return err;
    reduce_blocks<<<dim3((p.rows+127)/128,m),128,0,stream>>>(p,m);
    return cudaGetLastError();
}
}
