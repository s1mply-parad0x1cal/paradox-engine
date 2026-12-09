#include "idp_trellis_sm61.cuh"

using namespace pdx::sm61;

template<int M, int R>
int run(Projection p, int threads, int tiles, Resources *ledger, cudaStream_t stream) {
    constexpr int bm = M==512 ? 32 : M;
    int bytes = bm*K_TILE*(M==512 ? 128 : 132);
    if constexpr (M>=4) bytes += 256*(M==512 ? 16 : M)*sizeof(float);
    if (ledger) {
        cudaFuncAttributes a{};
        cudaError_t e = cudaFuncGetAttributes(&a, project<M,R>);
        if (e != cudaSuccess) return e;
        int ctas=0;
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, project<M,R>, threads, bytes);
        *ledger = {threads, int(bytes+a.sharedSizeBytes), a.numRegs, int(a.localSizeBytes), ctas};
        return e;
    }
    project<M,R><<<dim3(tiles,M/bm,p.split),threads,bytes,stream>>>(p);
    return cudaGetLastError();
}

#define NAME2(m) batch_##m
#define NAME(m) NAME2(m)
extern "C" int NAME(BATCH)(Projection p, int rate, int threads, int tiles, Resources *ledger, cudaStream_t stream) {
    #define CASE(r) case r: return run<BATCH,r>(p, threads, tiles, ledger, stream)
    switch (rate) {
        CASE(0); CASE(8); CASE(9); CASE(10); CASE(11); CASE(12); CASE(13);
        CASE(14); CASE(15); CASE(16); CASE(24);
        default: return cudaErrorInvalidValue;
    }
}
