#pragma once
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common/pdx_descriptors.h"
#include "../../common/pdx_image.h"
#include "../../common/profile.h"
#include "../../common/vram_guard.h"
#ifndef PDX_BACKEND_NO_OPS
#include "../../cuda/idp_trellis_sm61.cuh"
#include "../../cuda/gdn_sm61.cuh"
#include "../../cuda/fattn_gqa_sm61.cuh"
#include "../../cuda/mtp_verify_sm61.cuh"
#endif

namespace pdx::backend {

using Error = cudaError_t;
using Stream = cudaStream_t;
using Event = cudaEvent_t;
using Graph = cudaGraph_t;
using GraphExec = cudaGraphExec_t;
using GraphNode = cudaGraphNode_t;

inline constexpr cudaMemcpyKind kMemcpyH2D = cudaMemcpyHostToDevice;
inline constexpr cudaMemcpyKind kMemcpyD2H = cudaMemcpyDeviceToHost;
inline constexpr cudaMemcpyKind kMemcpyD2D = cudaMemcpyDeviceToDevice;

inline void check(Error e, const char *expr, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(expr) + " at line " + std::to_string(line) + ": " + cudaGetErrorString(e));
}
#define PDX_CHECK(expr) ::pdx::backend::check((expr), #expr, __LINE__)

inline Error malloc_device(void **p, size_t n) { return cudaMalloc(p, n); }
inline Error free_device(void *p) { return cudaFree(p); }
inline Error host_malloc(void **p, size_t n) { return cudaHostAlloc(p, n, cudaHostAllocDefault); }
inline Error host_free(void *p) { return cudaFreeHost(p); }
inline Error memcpy_h2d(void *dst, const void *src, size_t n) { return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice); }
inline Error memcpy_h2d_async(void *dst, const void *src, size_t n, Stream s) {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
}
inline Error memcpy_d2h_async(void *dst, const void *src, size_t n, Stream s) {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s);
}
inline Error memcpy_d2d_async(void *dst, const void *src, size_t n, Stream s) {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s);
}
inline Error memset_device(void *dst, int val, size_t n) { return cudaMemset(dst, val, n); }
inline Error memset_async(void *dst, int val, size_t n, Stream s) { return cudaMemsetAsync(dst, val, n, s); }
inline Error stream_create_nonblocking(Stream *s) { return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking); }
inline Error stream_destroy(Stream s) { return cudaStreamDestroy(s); }
inline Error stream_sync(Stream s) { return cudaStreamSynchronize(s); }
inline Error event_create_disable_timing(Event *e) { return cudaEventCreateWithFlags(e, cudaEventDisableTiming); }
inline Error event_destroy(Event e) { return cudaEventDestroy(e); }
inline Error event_record(Event e, Stream s) { return cudaEventRecord(e, s); }
inline Error event_sync(Event e) { return cudaEventSynchronize(e); }
inline Error stream_wait_event(Stream s, Event e) { return cudaStreamWaitEvent(s, e, 0); }
inline Error device_sync() { return cudaDeviceSynchronize(); }
inline Error graph_begin_capture(Stream s) { return cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal); }
inline Error graph_end_capture(Stream s, Graph *g) { return cudaStreamEndCapture(s, g); }
inline int graph_kernel_node_count(Graph g) {
    size_t nodes = 0;
    PDX_CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
    std::vector<GraphNode> list(nodes);
    PDX_CHECK(cudaGraphGetNodes(g, list.data(), &nodes));
    int kernels = 0;
    for (auto node : list) {
        cudaGraphNodeType type{};
        PDX_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel)
            ++kernels;
    }
    return kernels;
}
inline Error graph_instantiate(GraphExec *exec, Graph g) { return cudaGraphInstantiate(exec, g, 0); }
inline Error graph_launch(GraphExec exec, Stream s) { return cudaGraphLaunch(exec, s); }
inline Error graph_destroy(Graph g) { return cudaGraphDestroy(g); }
inline Error graph_exec_destroy(GraphExec exec) { return cudaGraphExecDestroy(exec); }

inline void profiler_init_roi() {}
inline void profiler_start() { PDX_CHECK(cudaProfilerStart()); }
inline void profiler_stop() { PDX_CHECK(cudaProfilerStop()); }

#ifndef PDX_BACKEND_NO_OPS
inline size_t prefill_workspace_bytes(int maxpos, int m, pdx::AttnShape s) {
    return size_t(pdx::runtime::prefill_tiles(maxpos, m, s.context)) * 4 * sizeof(pdx::runtime::PackedKV);
}
#endif

inline int resolve_device_selector(std::string_view sel) {
    if (sel.empty() || sel == "auto" || sel == "same")
        return -1;
    if (sel.starts_with("cuda:"))
        sel.remove_prefix(5);
    else if (sel.starts_with("hip:"))
        throw std::runtime_error("HIP device selector requested on CUDA binary: " + std::string(sel));

    bool all_digits = !sel.empty();
    for (unsigned char c : sel) {
        if (c < '0' || c > '9') {
            all_digits = false;
            break;
        }
    }
    if (all_digits)
        return std::stoi(std::string(sel));

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
        throw std::runtime_error("no CUDA devices available for selector: " + std::string(sel));
    auto lower_str = [](std::string_view sv) {
        std::string out(sv);
        for (char &ch : out)
            if (ch >= 'A' && ch <= 'Z')
                ch = char(ch - 'A' + 'a');
        return out;
    };
    std::string want = lower_str(sel);
    for (int i = 0; i < count; ++i) {
        char bdf[32]{};
        if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), i) == cudaSuccess) {
            if (lower_str(bdf) == want)
                return i;
        }
    }
    throw std::runtime_error("CUDA device not found for selector: " + std::string(sel));
}

inline DeviceInventory query_device_inventory(int device_idx = 0) {
    DeviceInventory inv;
    inv.backend = "cuda";
    inv.compiled_arch = std::string(pdx::compiled_arch_str());
    inv.is_wsl2_dxg = pdx::is_wsl2_dxg();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        inv.device_present = false;
        inv.device_count = 0;
        return inv;
    }
    inv.device_count = count;
    if (device_idx < 0) {
        const std::string want = inv.compiled_arch;
        device_idx = 0;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp cand{};
            if (cudaGetDeviceProperties(&cand, i) == cudaSuccess) {
                std::string ca = "sm_" + std::to_string(cand.major) + std::to_string(cand.minor);
                if (ca == want) {
                    device_idx = i;
                    break;
                }
            }
        }
    }
    if (device_idx < 0 || device_idx >= count) {
        inv.device_present = false;
        inv.device_index = device_idx;
        return inv;
    }
    (void)cudaSetDevice(device_idx);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_idx) != cudaSuccess) {
        inv.device_present = false;
        inv.device_index = device_idx;
        return inv;
    }
    inv.device_present = true;
    inv.device_index = device_idx;
    inv.detected_arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    inv.device_name = prop.name;
    inv.warp_size = prop.warpSize;
    inv.multiprocessors = prop.multiProcessorCount;
    char bdf[32]{};
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), device_idx) == cudaSuccess)
        inv.pci_bdf = bdf;
    size_t api_free = 0, api_total = 0;
    if (cudaMemGetInfo(&api_free, &api_total) != cudaSuccess) {
        api_free = 0;
        api_total = prop.totalGlobalMem;
    }
    auto tel = pdx::query_vram_telemetry("cuda", inv.pci_bdf, api_free, api_total, device_idx);
    inv.total_vram_bytes = tel.total_bytes;
    inv.free_vram_bytes = tel.free_bytes;
    inv.telemetry_source = tel.source;
    return inv;
}

class StaticArena {
  public:
    uint8_t *base = nullptr;
    const size_t size;

    StaticArena(const StaticArena &) = delete;
    StaticArena &operator=(const StaticArena &) = delete;

    explicit StaticArena(size_t bytes) : size(bytes) { PDX_CHECK(malloc_device(reinterpret_cast<void **>(&base), size)); }

    void load(const pdx::MappedPdxImage &image, bool zero_tail) {
        if (size < image.meta.arena_bytes)
            throw std::runtime_error("PDX arena size mismatch");
        if (zero_tail) {
            constexpr size_t chunk = 4 * 1024 * 1024;
            for (size_t offset = 0; offset < image.size; offset += chunk) {
                PDX_CHECK(memcpy_h2d(base + offset, image.data + offset, std::min(chunk, image.size - offset)));
            }
            PDX_CHECK(memset_device(base + image.size, 0, image.meta.arena_bytes - image.size));
            PDX_CHECK(device_sync());
        } else {
            PDX_CHECK(memcpy_h2d(base, image.data, image.size));
        }
    }

    ~StaticArena() {
        if (base != nullptr)
            (void)free_device(base);
    }
};

#ifndef PDX_BACKEND_NO_OPS
namespace kernels {

__global__ void fixed_count_k(pdx::Cursor *cur, int n) { cur->count = n; }

__global__ void count_different_k(const uint32_t *a, const uint32_t *b, int n, unsigned *counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool different = i < n && a[i] != b[i];
    unsigned changed = __ballot_sync(~0u, different);
    if (!(threadIdx.x % 32) && changed)
        atomicAdd(counts, __popc(changed));
}

inline Error configure_sm61(const pdx::Projection &p, int m, pdx::Geometry &grid) {
    return pdx::sm61::configure(p, m, grid);
}
inline Error launch_prepared_sm61(pdx::Projection p, int m, const pdx::Geometry &grid, Stream s) {
    return pdx::sm61::launch_prepared(p, m, grid, s);
}
inline Error launch_projection_sm61(const pdx::Projection &p, int m, const float *input, const float *diag, Stream s) {
    return pdx::sm61::launch_projection(p, m, input, diag, s);
}

inline void expand_diagonal_host(const uint8_t *host_image, const uint8_t *, size_t offset, int n, float *dst, Stream) {
    const uint8_t *ptr = host_image + offset;
    const auto *inv = reinterpret_cast<const float *>(ptr);
    const uint8_t *sign = ptr + size_t(n) * 4;
    std::vector<float> signed_diag(n);
    for (int j = 0; j < n; ++j)
        signed_diag[j] = (sign[j / 8] & (1u << (j % 8))) ? -inv[j] : inv[j];
    PDX_CHECK(memcpy_h2d(dst, signed_diag.data(), size_t(n) * 4));
}

inline void residual_norm_launch(float *res, const float *add, const uint16_t *gain, const float *diag,
                                 int *x, float *dx, float *norm, int m, int stride, int hidden, Stream s) {
    pdx::runtime::residual_norm<<<m, 256, 0, s>>>(res, add, gain, diag, x, dx, norm, stride, hidden);
}
inline void swiglu_q8_launch(const float *gu, const float *diag, int *x, float *dx, int m, int intermediate, Stream s) {
    int qpt = intermediate / 4;
    pdx::runtime::swiglu_q8<<<(m * qpt + 255) / 256, 256, 0, s>>>(gu, diag, x, dx, m, intermediate);
}
inline void embedding_launch(const int *ids, const int *map, pdx::Section hot, pdx::Section tail,
                             const float *diag, float *out, int m, int hidden, Stream s) {
    pdx::runtime::embedding<<<m * (hidden / 1024), 256, 0, s>>>(ids, map, hot, tail, diag, out, m, hidden);
}
inline void prepare_heads_launch(const float *raw, const uint16_t *qn, const uint16_t *kn, const pdx::Cursor *cur,
                                 int offset, pdx::runtime::Kv kv, pdx::runtime::Query *q, int m, pdx::AttnShape attn, Stream s,
                                 const int32_t *mrope_thw = nullptr) {
    pdx::runtime::prepare_heads<<<dim3(attn.query_heads + 2 * attn.kv_heads, m), 256, 0, s>>>(
        raw, qn, kn, cur, offset, kv, q, attn, mrope_thw);
}
inline void launch_attention_fn(pdx::runtime::Kv kv, const pdx::runtime::Query *q, const pdx::Cursor *cur,
                                int offset, int maxpos, int m, bool mtp, pdx::runtime::Partial *parts,
                                const float *raw, float *out, pdx::AttnShape attn, Stream s) {
    pdx::runtime::launch_attention(kv, q, cur, offset, maxpos, m, mtp, parts, raw, out, attn, s);
}
inline void launch_attention_sliced_fn(pdx::runtime::Kv kv, const pdx::runtime::Query *q, const pdx::Cursor *cur,
                                       int offset, int maxpos, int m, bool mtp, pdx::runtime::Partial *parts,
                                       const float *raw, float *out, pdx::AttnShape attn, Stream s, int,
                                       void (*)(void *), void *) {
    pdx::runtime::launch_attention(kv, q, cur, offset, maxpos, m, mtp, parts, raw, out, attn, s);
}
inline void commit_kv_launch(pdx::runtime::Kv kv, const pdx::Cursor *cur, int fixed, int src_offset, int grid_m, int context, Stream s) {
    pdx::runtime::commit_kv<<<grid_m, 128, 0, s>>>(kv, cur, fixed, src_offset, context);
}
inline void gdn_gates_launch(pdx::runtime::Gdn g, const float *norm, float2 *ab, int m, Stream s) {
    pdx::runtime::gdn_gates<<<dim3(g.value_heads, m), 128, 0, s>>>(g, norm, ab);
}
inline void gdn_verify_9b_256(pdx::runtime::Gdn g, const float *qkvz, const float2 *ab, float *out, int m, Stream s) {
    pdx::runtime::gdn_verify<<<g.value_heads, 256, 0, s>>>(g, qkvz, ab, out, m);
}
inline void gdn_prefill_sm61(pdx::runtime::Gdn g, pdx::runtime::WY w, const float *raw, const float2 *ab,
                             float *out, int m, bool from_fp32, bool keep_fp32, Stream s) {
    const int vh = g.value_heads;
    const int prefix_threads = ((vh + 31) / 32) * 32;
    const int cw = g.conv_width();
    const int cs = g.conv_size();
    pdx::runtime::chunk_conv<<<dim3(vh, m), 128, 0, s>>>(g, raw, w.q, w.k, w.v, m);
    pdx::runtime::wy_prefix<<<(m + 63) / 64, prefix_threads, 0, s>>>(w, ab, m, vh);
    pdx::runtime::wy_products<<<dim3(vh, (m + 63) / 64, 16), 128, 0, s>>>(w, ab, m, vh);
    pdx::runtime::wy_factors<<<dim3(vh, (m + 63) / 64), 128, 0, s>>>(w, vh);
    for (int i = 0; i < m; i += 64) {
        int n = std::min(64, m - i);
        pdx::runtime::wy_rhs<<<dim3(vh, (n + 15) / 16, 4), 128, 0, s>>>(g, w, ab, i, n, from_fp32);
        pdx::runtime::wy_solve<<<dim3(vh, n), 128, 0, s>>>(w, i, vh);
        pdx::runtime::wy_output<<<dim3(vh, n), 128, 0, s>>>(g, w, raw, out, i);
        pdx::runtime::wy_state<<<dim3(vh, 8, 4), 128, 0, s>>>(g, w, i, n, i + n == m, from_fp32, keep_fp32);
    }
    if (!g.extra_s) {
        PDX_CHECK(memcpy_d2d_async(g.conv + size_t(g.layer) * cs, g.extra_c, size_t(cs) * 2, s));
    } else {
        PDX_CHECK(memcpy_d2d_async(g.conv + size_t(g.layer) * cs,
                                   g.conv + size_t(g.linear_layers + g.layer) * cs,
                                   size_t(cs) * 2, s));
    }
}
inline void select_gdn_state_launch(uint16_t *dst, uint16_t *extra, int stride, int linear_layers, const pdx::Cursor *cur, int count, Stream s) {
    pdx::runtime::select_gdn_state<<<(count * stride + 255) / 256, 256, 0, s>>>(dst, extra, stride, linear_layers, cur);
}
inline void save_replay_launch(pdx::runtime::Replay dst, const float *qkvz, const float2 *ab, int m, int cw, int qkvz_w, int vh, Stream s) {
    pdx::runtime::save_replay<<<dim3((cw + 255) / 256, m), 256, 0, s>>>(dst, qkvz, ab, m, cw, qkvz_w, vh);
}
inline void replay_gdn_decode_launch(pdx::runtime::Gdn g, const float *raw, const float2 *ab, float *out, int m,
                                     bool half_columns, Stream s) {
    if (half_columns) {
        pdx::runtime::replay_gdn<64, false><<<2 * g.value_heads, 256, 0, s>>>(g, raw, ab, out, m, nullptr, nullptr);
        pdx::runtime::normalize_gdn_columns<<<dim3(g.value_heads, m), 128, 0, s>>>(g, raw, out);
    } else {
        pdx::runtime::replay_gdn<128, false><<<g.value_heads, 512, 0, s>>>(g, raw, ab, out, m, nullptr, nullptr);
    }
}
inline void replay_gdn_commit_launch(const pdx::runtime::ReplayLayer *layers, const pdx::Cursor *cur, int m, int vh, int linear_layers, Stream s) {
    pdx::runtime::replay_gdn<128, true><<<dim3(vh, linear_layers), 512, 0, s>>>(
        {}, nullptr, nullptr, nullptr, m, layers, cur);
}
inline void argmax_tiles_launch(const float *logits, int rows, const int *omap, pdx::runtime::Best *tiles,
                                int n_tiles, int m, Stream s) {
    pdx::runtime::argmax_tiles<<<dim3(n_tiles, m), 256, 0, s>>>(logits, rows, omap, tiles);
}
inline void argmax_final_launch(const pdx::runtime::Best *tiles, int n_tiles, int *result, int m, Stream s) {
    pdx::runtime::argmax_final<<<m, 256, 0, s>>>(tiles, n_tiles, result);
}
inline void verify_launch(const int *draft, const int *target, int k, pdx::Verdict *receipt, pdx::Cursor *cur, Stream s) {
    pdx::runtime::verify<<<1, 1, 0, s>>>(draft, target, k, receipt, cur);
}
inline void shift_hidden_launch(const float *last, const float *h, float *dst, int m, int hidden, Stream s) {
    pdx::runtime::shift_hidden<<<m * (hidden / 256), 256, 0, s>>>(last, h, dst, m, hidden);
}
inline void finish_step_launch(pdx::Cursor *cur, const pdx::Verdict *vote, const float *h, float *last, int *root, int hidden, Stream s) {
    pdx::runtime::finish_step<<<1, 256, 0, s>>>(cur, vote, h, last, root, hidden);
}
inline void advance_launch(pdx::Cursor *cur, int fixed, Stream s) {
    pdx::runtime::advance<<<1, 1, 0, s>>>(cur, fixed);
}
inline void fixed_count_launch(pdx::Cursor *cur, int n, Stream s) {
    fixed_count_k<<<1, 1, 0, s>>>(cur, n);
}
inline void count_different_launch(const uint32_t *a, const uint32_t *b, int n, unsigned *counts, Stream s) {
    count_different_k<<<(n + 255) / 256, 256, 0, s>>>(a, b, n, counts);
}

} // namespace kernels

struct OpDispatchTable {
    Error (*configure_projection)(const pdx::Projection &, int, pdx::Geometry &) = nullptr;
    Error (*launch_prepared)(pdx::Projection, int, const pdx::Geometry &, Stream) = nullptr;
    Error (*launch_projection)(const pdx::Projection &, int, const float *, const float *, Stream) = nullptr;
    void (*expand_diagonal)(const uint8_t *, const uint8_t *, size_t, int, float *, Stream) = nullptr;
    void (*residual_norm)(float *, const float *, const uint16_t *, const float *, int *, float *, float *, int, int, int, Stream) = nullptr;
    void (*swiglu_q8)(const float *, const float *, int *, float *, int, int, Stream) = nullptr;
    void (*embedding)(const int *, const int *, pdx::Section, pdx::Section, const float *, float *, int, int, Stream) = nullptr;
    void (*prepare_heads)(const float *, const uint16_t *, const uint16_t *, const pdx::Cursor *, int, pdx::runtime::Kv, pdx::runtime::Query *, int, pdx::AttnShape, Stream, const int32_t *) = nullptr;
    void (*launch_attention)(pdx::runtime::Kv, const pdx::runtime::Query *, const pdx::Cursor *, int, int, int, bool, pdx::runtime::Partial *, const float *, float *, pdx::AttnShape, Stream) = nullptr;
    void (*launch_attention_sliced)(pdx::runtime::Kv, const pdx::runtime::Query *, const pdx::Cursor *, int, int, int, bool, pdx::runtime::Partial *, const float *, float *, pdx::AttnShape, Stream, int, void (*)(void *), void *) = nullptr;
    void (*commit_kv)(pdx::runtime::Kv, const pdx::Cursor *, int, int, int, int, Stream) = nullptr;
    void (*gdn_gates)(pdx::runtime::Gdn, const float *, float2 *, int, Stream) = nullptr;
    void (*gdn_verify_9b)(pdx::runtime::Gdn, const float *, const float2 *, float *, int, Stream) = nullptr;
    void (*gdn_prefill)(pdx::runtime::Gdn, pdx::runtime::WY, const float *, const float2 *, float *, int, bool, bool, Stream) = nullptr;
    void (*select_gdn_state)(uint16_t *, uint16_t *, int, int, const pdx::Cursor *, int, Stream) = nullptr;
    void (*save_replay)(pdx::runtime::Replay, const float *, const float2 *, int, int, int, int, Stream) = nullptr;
    void (*replay_gdn_decode)(pdx::runtime::Gdn, const float *, const float2 *, float *, int, bool, Stream) = nullptr;
    void (*replay_gdn_commit)(const pdx::runtime::ReplayLayer *, const pdx::Cursor *, int, int, int, Stream) = nullptr;
    void (*argmax_tiles)(const float *, int, const int *, pdx::runtime::Best *, int, int, Stream) = nullptr;
    void (*argmax_final)(const pdx::runtime::Best *, int, int *, int, Stream) = nullptr;
    void (*verify)(const int *, const int *, int, pdx::Verdict *, pdx::Cursor *, Stream) = nullptr;
    void (*shift_hidden)(const float *, const float *, float *, int, int, Stream) = nullptr;
    void (*finish_step)(pdx::Cursor *, const pdx::Verdict *, const float *, float *, int *, int, Stream) = nullptr;
    void (*advance)(pdx::Cursor *, int, Stream) = nullptr;
    void (*fixed_count)(pdx::Cursor *, int, Stream) = nullptr;
    void (*count_different)(const uint32_t *, const uint32_t *, int, unsigned *, Stream) = nullptr;
};

inline OpDispatchTable resolve_dispatch(const pdx::ArchProfile &profile) {
    if (profile.backend != "cuda" || profile.gdn_verify_threads != 256)
        throw std::runtime_error("unsupported CUDA profile dispatch parameters");
    OpDispatchTable tbl;
    tbl.configure_projection = kernels::configure_sm61;
    tbl.launch_prepared = kernels::launch_prepared_sm61;
    tbl.launch_projection = kernels::launch_projection_sm61;
    tbl.expand_diagonal = kernels::expand_diagonal_host;
    tbl.residual_norm = kernels::residual_norm_launch;
    tbl.swiglu_q8 = kernels::swiglu_q8_launch;
    tbl.embedding = kernels::embedding_launch;
    tbl.prepare_heads = kernels::prepare_heads_launch;
    tbl.launch_attention = kernels::launch_attention_fn;
    tbl.launch_attention_sliced = kernels::launch_attention_sliced_fn;
    tbl.commit_kv = kernels::commit_kv_launch;
    tbl.gdn_gates = kernels::gdn_gates_launch;
    tbl.gdn_verify_9b = kernels::gdn_verify_9b_256;
    tbl.gdn_prefill = kernels::gdn_prefill_sm61;
    tbl.select_gdn_state = kernels::select_gdn_state_launch;
    tbl.save_replay = kernels::save_replay_launch;
    tbl.replay_gdn_decode = kernels::replay_gdn_decode_launch;
    tbl.replay_gdn_commit = kernels::replay_gdn_commit_launch;
    tbl.argmax_tiles = kernels::argmax_tiles_launch;
    tbl.argmax_final = kernels::argmax_final_launch;
    tbl.verify = kernels::verify_launch;
    tbl.shift_hidden = kernels::shift_hidden_launch;
    tbl.finish_step = kernels::finish_step_launch;
    tbl.advance = kernels::advance_launch;
    tbl.fixed_count = kernels::fixed_count_launch;
    tbl.count_different = kernels::count_different_launch;
    return tbl;
}

inline void initialize_dispatch_queue_if_needed(Stream) {}
#endif // PDX_BACKEND_NO_OPS

} // namespace pdx::backend
