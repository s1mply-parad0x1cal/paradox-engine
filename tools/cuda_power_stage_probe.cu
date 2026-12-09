#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <string>

#define CHECK_CU(call)                                                                                                 \
    do {                                                                                                               \
        CUresult _r = (call);                                                                                          \
        if (_r != CUDA_SUCCESS) {                                                                                      \
            const char *msg = nullptr;                                                                                 \
            cuGetErrorString(_r, &msg);                                                                                \
            std::fprintf(stderr, "CU error %d (%s) at %s:%d\n", int(_r), msg ? msg : "?", __FILE__, __LINE__);        \
            std::exit(2);                                                                                              \
        }                                                                                                              \
    } while (0)

#define CHECK_RT(call)                                                                                                 \
    do {                                                                                                               \
        cudaError_t _e = (call);                                                                                       \
        if (_e != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "CUDA RT error %d (%s) at %s:%d\n", int(_e), cudaGetErrorString(_e), __FILE__,        \
                         __LINE__);                                                                                    \
            std::exit(3);                                                                                              \
        }                                                                                                              \
    } while (0)

__global__ void probe_kernel(float *buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = buf[i];
        buf[i] = x * 1.0001f + 0.001f;
    }
}

static void barrier(int stage, const char *label) {
    std::fprintf(stdout, "STAGE_READY %d %s\n", stage, label);
    std::fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line)) {
        std::exit(0);
    }
}

int main(int argc, char **argv) {
    int dev_idx = (argc >= 2) ? std::atoi(argv[1]) : 0;
    size_t alloc_bytes = (argc >= 3) ? std::strtoull(argv[2], nullptr, 10) : 5169451008ULL;

    // Stage 2: Driver init & enumeration only (no retained CUDA context)
    CHECK_CU(cuInit(0));
    int count = 0;
    CHECK_CU(cuDeviceGetCount(&count));
    if (dev_idx < 0 || dev_idx >= count) {
        std::fprintf(stderr, "Invalid device index %d (count=%d)\n", dev_idx, count);
        return 1;
    }
    CUdevice cu_dev = 0;
    CHECK_CU(cuDeviceGet(&cu_dev, dev_idx));
    char name[128] = {};
    CHECK_CU(cuDeviceGetName(name, sizeof(name), cu_dev));
    barrier(2, "init_enum_only");

    // Stage 3: Retained primary CUDA context, 0 B allocated
    CHECK_RT(cudaSetDevice(dev_idx));
    CHECK_RT(cudaFree(0));
    barrier(3, "retained_ctx_0B");

    // Stage 4: ~5.17 GB device allocation, unpopulated
    void *d_arena = nullptr;
    CHECK_RT(cudaMalloc(&d_arena, alloc_bytes));
    barrier(4, "arena_allocated_unpopulated");

    // Stage 5: ~5.17 GB populated (touch/zero via cudaMemsetAsync + sync)
    CHECK_RT(cudaMemset(d_arena, 0, alloc_bytes));
    barrier(5, "arena_populated");

    // Stage 6: Streams + CUDA Graph instantiated (not launched)
    cudaStream_t stream = nullptr;
    CHECK_RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CHECK_RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    probe_kernel<<<16, 256, 0, stream>>>(reinterpret_cast<float *>(d_arena), 4096);
    CHECK_RT(cudaStreamEndCapture(stream, &graph));
    CHECK_RT(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    barrier(6, "graph_and_stream_instantiated");

    // Stage 7: Kernel / graph execution + sync + inactivity
    for (int i = 0; i < 64; ++i) {
        CHECK_RT(cudaGraphLaunch(graph_exec, stream));
    }
    CHECK_RT(cudaStreamSynchronize(stream));
    barrier(7, "kernel_exec_sync_idle");

    // Stage 8: Graph, stream, and allocations freed, context retained
    CHECK_RT(cudaGraphExecDestroy(graph_exec));
    CHECK_RT(cudaGraphDestroy(graph));
    CHECK_RT(cudaStreamDestroy(stream));
    CHECK_RT(cudaFree(d_arena));
    d_arena = nullptr;
    barrier(8, "resources_freed_ctx_retained");

    // Stage 9: Released CUDA context via cudaDeviceReset()
    CHECK_RT(cudaDeviceReset());
    barrier(9, "released_cuda_ctx");

    return 0;
}
