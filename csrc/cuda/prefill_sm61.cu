#include "idp_trellis_prefill_sm61.cuh"
using namespace pdx::sm61;

template<int BM,int R>
static int dispatch(Projection p,int m,int tiles,Resources *out,cudaStream_t stream) {
    if (out) {
        cudaFuncAttributes a{};
        auto e=cudaFuncGetAttributes(&a,prefill<BM,R>);
        if (e!=cudaSuccess) return e;
        int ctas=0;
        e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas,prefill<BM,R>,BM*2,0);
        *out={BM*2,int(a.sharedSizeBytes),a.numRegs,int(a.localSizeBytes),ctas};
        return e;
    }
    const int token_tiles=(m+BM-1)/BM;
    const int planes=(token_tiles+65534)/65535;
    prefill<BM,R><<<dim3(tiles,(token_tiles+planes-1)/planes,planes),BM*2,0,stream>>>(p,m);
    return cudaGetLastError();
}

extern "C" int run_prefill(Projection p,int m,int rate,int threads,int tiles,Resources *out,cudaStream_t stream) {
    if (threads!=128 && threads!=256) return cudaErrorInvalidValue;
    #define RATE(r) case r: return threads==128 ? dispatch<64,r>(p,m,tiles,out,stream) : dispatch<128,r>(p,m,tiles,out,stream)
    switch (rate) {
        RATE(0); RATE(8); RATE(9); RATE(10); RATE(11); RATE(12); RATE(13);
        RATE(14); RATE(15); RATE(16); RATE(24);
        default: return cudaErrorInvalidValue;
    }
}
