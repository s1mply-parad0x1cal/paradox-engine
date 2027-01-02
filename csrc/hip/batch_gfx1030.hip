#include "idp_trellis_verify_gfx1030.hiph"
#include <algorithm>

using namespace pdx::gfx1030;

template<int M, int R>
int run(Projection p, int threads, int tiles, Resources *ledger, hipStream_t stream) {
#if BATCH >= 2 && BATCH <= 9
    if (ledger) {
        hipFuncAttributes attr{};
        auto kernel = verify_project<M,R,verify_lds>;
        auto err = hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel));
        if (err != hipSuccess) return err;
        int ctas = 0;
        err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&ctas,kernel,threads,0);
        *ledger = {threads,int(attr.sharedSizeBytes),attr.numRegs,int(attr.localSizeBytes),ctas};
        return err;
    }
    int groups = std::min(tiles,std::max(1,256/p.split));
    verify_project<M,R,verify_lds><<<dim3(groups,1,p.split),threads,0,stream>>>(p,tiles);
#else
    constexpr int bm = M==512 ? 32 : M;
    int bytes = bm*K_TILE*(M==512 ? 128 : 132);
    if constexpr (M>=4) bytes += 64*(M==512 ? 16 : M)*sizeof(float);
    auto pick = [&](int pol) {
        if constexpr (M == 1) {
            switch (pol) {
                case 1: return project<M,R,1>;
                case 2: return project<M,R,2>;
                case 3: return project<M,R,3>;
                default: return project<M,R,0>;
            }
        } else {
            return project<M,R,0>;
        }
    };
    auto kernel = pick(p.cache_policy);
    if (ledger) {
        hipFuncAttributes a{};
        hipError_t e = hipFuncGetAttributes(&a, reinterpret_cast<const void *>(kernel));
        if (e != hipSuccess) return e;
        int ctas=0;
        e = hipOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, threads, bytes);
        *ledger = {threads, int(bytes+a.sharedSizeBytes), a.numRegs, int(a.localSizeBytes), ctas};
        return e;
    }
    kernel<<<dim3(tiles,M/bm,p.split),threads,bytes,stream>>>(p);
#endif
    return hipGetLastError();
}

#define NAME2(m) batch_##m
#define NAME(m) NAME2(m)
extern "C" int NAME(BATCH)(Projection p, int rate, int threads, int tiles, Resources *ledger, hipStream_t stream) {
    #define CASE(r) case r: return run<BATCH,r>(p, threads, tiles, ledger, stream)
    switch (rate) {
        CASE(0); CASE(8); CASE(9); CASE(10); CASE(11); CASE(12); CASE(13);
        CASE(14); CASE(15); CASE(16); CASE(24);
        default: return hipErrorInvalidValue;
    }
}
