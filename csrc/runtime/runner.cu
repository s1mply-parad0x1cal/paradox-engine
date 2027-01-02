#include "../backends/backend.h"
#include "../server/telemetry.h"
#include "pdx_v2_kernels.cuh"
#include "muse_kernels.cuh"
#include "pdxe_host.h"
#include "vision.h"
#include "gemma_kernels.cuh"
#include "../common/adaptive_spec.h"
#include "../common/gemma_depth.h"
#include "gemma_attention.cuh"
#include "gemma_mm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef PDX_SERVER
#include "../server/sampling.h"
#include "../server/server.h"
#endif

#include "runner_common.h"
#include "canonical_prefill.h"
#ifndef PDX_NO_QUALIFY
#include "qwen9b_qualify.h"
#include "gemma_qualify.h"
#include "muse_audit.h"
#endif

namespace pdx::runtime {

struct Group {
    Projection p{};
    const float *diag = nullptr;
};

struct Layer {
    Group in, out, gu, down;
    const U16 *norm = nullptr, *post = nullptr, *qn = nullptr, *kn = nullptr;
    Gdn gdn{};
    int attention = -1;
};

struct V2ExpertBankDesc {
    const uint8_t *base = nullptr;
    size_t stride = 0, scale_offset = 0;
    int n = 0, blocks = 0, rate = 0;
    const float *diag = nullptr;
};

struct V2Layer {
    bool is_qsa = false;
    bool has_ple = false;
    int qsa_idx = -1;
    int gdn_idx = -1;

    // HyperConnections
    const U16 *attn_hc_norm = nullptr, *attn_hc_inj = nullptr;
    const int8_t *attn_hc_dn_w = nullptr, *attn_hc_up_w = nullptr;
    const U16 *attn_hc_dn_s = nullptr, *attn_hc_up_s = nullptr;
    const U16 *mlp_hc_norm = nullptr, *mlp_hc_inj = nullptr;
    const int8_t *mlp_hc_dn_w = nullptr, *mlp_hc_up_w = nullptr;
    const U16 *mlp_hc_dn_s = nullptr, *mlp_hc_up_s = nullptr;

    // Attention / GDN / QSA
    Group in, out;
    const U16 *qn = nullptr, *kn = nullptr;
    const U16 *idx_qk = nullptr, *idx_qn = nullptr, *idx_kn = nullptr;

    // PLE (Layer 1)
    Group ple_key, ple_val;
    const U16 *ple_norm_k = nullptr, *ple_norm_q = nullptr, *ple_norm_conv = nullptr, *ple_conv_w = nullptr;

    // MoE + Shared
    const U16 *moe_gate = nullptr, *sh_gate = nullptr;
    Group sh_gu, sh_dn;
    V2ExpertBankDesc exp_gu{}, exp_dn{};
};

__global__ void vis_scatter_bf16_to_f32_k(float *dst, const uint16_t *src_bf16, int start_idx, int count, int H) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(count) * size_t(H);
    if (idx < tot) {
        uint32_t u = uint32_t(src_bf16[idx]) << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        dst[size_t(start_idx) * size_t(H) + idx] = f;
    }
}

__global__ void vis_scatter_bf16_to_bf16_k(U16 *dst_bf16, const uint16_t *src_bf16, int start_idx, int count, int H) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(count) * size_t(H);
    if (idx < tot)
        dst_bf16[size_t(start_idx) * size_t(H) + idx] = src_bf16[idx];
}

// The normal convolution stores the last three inputs of the launch.
// A growing prompt needs those taps at the last full WY block instead.
__global__ void qwen_checkpoint_conv(U16 *dst, const float *raw, int width, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * width)
        dst[i] = bits_bf(raw[(i / width) * stride + i % width]);
}

struct Runtime {
    ArchProfile profile{};
    DeviceInventory inventory{};
    pdx::backend::OpDispatchTable ops{};
    std::unique_ptr<pdx::backend::StaticArena> storage;
    uint8_t *base = nullptr;
    pdx::backend::Stream stream{};
    pdx::ModelShape S{};
    int H = 4096, L = 32, G = 24, RING = 32768;
    bool is_qwen9b = false;
    int qwen_context = 0;
    size_t qwen_attention_bytes = 92ull << 20;
    int context_limit() const { return is_qwen9b ? qwen_context : RING; }
    int key_width = 2048, value_width = 4096, conv_width = 8192, qkvz = 12288;
    int query_width = 4096, kv_width = 1024, gated_qkv = 10240;
    size_t state_size = 32 * 128 * 128, conv_size = 3 * 8192;
    bool use_replay = false;
    pdx::vision::VisionEngine vision_engine{};
    bool has_vision = false;
    const int32_t *active_mrope_thw = nullptr;
    struct ChunkVisSlice {
        int offset = 0;
        int count = 0;
        const uint16_t *dev_ptr = nullptr;
    };
    std::vector<ChunkVisSlice> chunk_vis_slices;
    string model_id;
    uint64_t image_bytes = 0;
    uint64_t arena_bytes = 0;
    string image_sha;
    pdx::AttnShape attn() const { return {S.query_heads, S.kv_heads, S.context, S.head_dim, S.rotary_dim}; }
    std::vector<Slice> hybrid_state;
    std::vector<Slice> scratchpad;
    std::vector<TensorDesc> tensors;
    std::vector<bool> attention_layer;
    std::map<string, const TensorDesc *> by_name;
    std::map<string, const float *> diagonals;
    std::map<string, std::vector<const TensorDesc *>> matrices;
    std::vector<Layer> layers;
    std::map<int, pdx::backend::GraphExec> graphs;
    std::map<pdx::backend::GraphExec, int> graph_kernels;
    struct SegmentedGraph {
        std::vector<pdx::backend::GraphExec> segs;
        int total_kernels = 0;
    };
    std::map<int, SegmentedGraph> seg_graphs;
    static constexpr int default_coexist_chunk =
#ifdef PARADOX_BACKEND_HIP
        256;
#else
        128;
#endif
    struct CoexistConfig {
        bool enabled = false;
        int prefill_chunk = 512;
        int yield_budget_ms = 0;
        int yield_us = 0;
        bool poll_interrupt = false;
        double max_slice_ms = 0.0;
        double max_prefill_slice_ms = 0.0;
        double max_decode_slice_ms = 0.0;
        Clock::time_point last_sync = Clock::now();
        void reset_metrics() {
            max_slice_ms = 0.0;
            max_prefill_slice_ms = 0.0;
            max_decode_slice_ms = 0.0;
            last_sync = Clock::now();
        }
    } coexist{};
    int fp32_state_pos = -1;
    bool coexist_carry_in = false;
    bool coexist_carry_out = false;
    Group embed, head, fusion;
    const int *emap = nullptr, *omap = nullptr;
    const U16 *final_norm = nullptr, *mtp_norm = nullptr, *en = nullptr, *hn = nullptr;
    size_t h2d = 0, d2h = 0;

    // .pdx v2 pipeline & metadata
    bool is_moe_qsa = false;
    bool is_muse_dflash = false;
    bool is_gemma = false;
    float spec_p_min = 0.0f;
    std::string chat_template_family;
    std::string tokenizer_normalizer;
    std::string engram_mode;
    PdxeHostEngine pdxe;
    int32_t host_last_tok = -1, host_prev1 = -1, host_prev2 = -1;
    std::vector<V2Layer> v2_layers;
    const U16 *v2_final_hc_norm = nullptr, *v2_mtp_hc_norm = nullptr;
    const int8_t *v2_final_hc_dn_w = nullptr, *v2_final_hc_up_w = nullptr;
    const U16 *v2_final_hc_dn_s = nullptr, *v2_final_hc_up_s = nullptr;
    const int8_t *v2_mtp_hc_dn_w = nullptr, *v2_mtp_hc_up_w = nullptr;
    const U16 *v2_mtp_hc_dn_s = nullptr, *v2_mtp_hc_up_s = nullptr;
    Group v2_mtp_fc_emb{}, v2_mtp_fc_hid{};

    std::vector<v2::V2GdnLayerState> v2_gdn_host;
    std::vector<v2::V2QsaLayerState> v2_qsa_host;
    v2::V2GdnLayerState *v2_gdn_dev = nullptr;
    v2::V2QsaLayerState *v2_qsa_dev = nullptr;
    int v2_weight_cache_policy = 0;
    bool v2_kpool_bf16 = true;
    int v2_kv_bits = 8;
    int v2_mtp_ring = 0;
    int spec_max_k = 8;
    struct QsaTopkRec {
        int qsa_idx = 0;
        int qpos = 0;
        int nv_blocks = 0;
        int sel_count = 0;
        float pivot_512 = 0.0f;
        float next_513 = 0.0f;
        int near_tie_1e3 = 0;
        int near_tie_1e2 = 0;
        std::vector<int> sel_blocks;
        std::vector<float> sel_scores;
    };
    std::string v2_qsa_topk_path;
    std::vector<QsaTopkRec> v2_qsa_topk_recs;
    bool v2_capturing_graph = false;

    void record_qsa_topk_sample(int qsa_idx, int qpos, int first_blk, int nv, int sel_count,
                                const std::vector<int> &keys, const std::vector<float> &scores) {
        QsaTopkRec rec;
        rec.qsa_idx = qsa_idx;
        rec.qpos = qpos;
        rec.nv_blocks = nv;
        rec.sel_count = sel_count;
        rec.sel_blocks.reserve(512);
        rec.sel_scores.reserve(512);
        for (int s = 0; s < 512 && s * 4 < sel_count; ++s) {
            int b = keys[s * 4] >> 2;
            rec.sel_blocks.push_back(b);
            int boff = b - first_blk;
            rec.sel_scores.push_back((boff >= 0 && boff < nv) ? scores[boff] : 0.0f);
        }
        std::vector<float> sorted = scores;
        std::nth_element(sorted.begin(), sorted.begin() + 511, sorted.end(), std::greater<float>());
        rec.pivot_512 = sorted[511];
        std::nth_element(sorted.begin() + 512, sorted.begin() + 512, sorted.end(), std::greater<float>());
        rec.next_513 = sorted[512];
        for (float sc : scores) {
            float d = std::fabs(sc - rec.pivot_512);
            if (d <= 1e-3f) ++rec.near_tie_1e3;
            if (d <= 1e-2f) ++rec.near_tie_1e2;
        }
        v2_qsa_topk_recs.push_back(std::move(rec));
    }

    void flush_qsa_topk() const {
        if (v2_qsa_topk_path.empty())
            return;
        std::ofstream out(v2_qsa_topk_path, std::ios::trunc);
        require(bool(out), "cannot open --dump-qsa-topk output");
        out << "{\"model_id\":\"" << model_id << "\",\"kpool\":\"" << (v2_kpool_bf16 ? "bf16" : "fp32")
            << "\",\"context\":" << RING << ",\"records\":[";
        for (size_t i = 0; i < v2_qsa_topk_recs.size(); ++i) {
            const auto &rc = v2_qsa_topk_recs[i];
            if (i) out << ",";
            out << "{\"qsa_idx\":" << rc.qsa_idx << ",\"qpos\":" << rc.qpos
                << ",\"nv_blocks\":" << rc.nv_blocks << ",\"sel_count\":" << rc.sel_count
                << ",\"pivot_512\":" << rc.pivot_512 << ",\"next_513\":" << rc.next_513
                << ",\"near_tie_1e3\":" << rc.near_tie_1e3 << ",\"near_tie_1e2\":" << rc.near_tie_1e2
                << ",\"sel_blocks\":[";
            for (size_t j = 0; j < rc.sel_blocks.size(); ++j)
                out << (j ? "," : "") << rc.sel_blocks[j];
            out << "],\"sel_scores\":[";
            for (size_t j = 0; j < rc.sel_scores.size(); ++j)
                out << (j ? "," : "") << rc.sel_scores[j];
            out << "]}";
        }
        out << "]}\n";
    }
    float *v2_ple_conv_hist = nullptr;
    U16 *v2_last_hc = nullptr, *v2_draft_hc = nullptr;
    Cursor *v2_cursor = nullptr;
    int *v2_ids = nullptr, *v2_top = nullptr, *v2_bench_ids_ptr = nullptr;
    Verdict *v2_vote = nullptr;
    unsigned *v2_rb_stats = nullptr;

    U16 *v2_res_hc = nullptr;
    U16 *v2_mtp_prev_hc = nullptr;
    U16 *v2_ple_dev_buf = nullptr;
    float *v2_ple_norm_v = nullptr;
    float *v2_target_h = nullptr;
    float *v2_draft_h = nullptr;
    float *v2_mlp_carry_out = nullptr;
    float *v2_mlp_carry_inj = nullptr;
    int *v2_hist_ptr = nullptr;
    void *v2_params_ptr = nullptr;
    float *v2_draft_probs_ptr = nullptr;
    int *v2_draft_phys_ptr = nullptr;
    void *v2_best_tiles_ptr = nullptr;
    struct ArenaEntry {
        std::string name;
        std::string slab;
        std::string lifetime;
        size_t offset = 0;
        size_t bytes = 0;
        size_t align = 0;
    };
    std::vector<ArenaEntry> arena_map;

    void record_arena_entry(const char *name, const char *slab, const char *lifetime,
                            size_t offset, size_t bytes, size_t align = 256) {
        if (bytes == 0)
            return;
        require(offset + bytes <= arena_bytes, "arena_map entry exceeds total arena_bytes");
        arena_map.push_back({name, slab, lifetime, offset, bytes, align});
    }

    void validate_speculative_mode(int k, bool hot) const {
        const int max_k = is_muse_dflash ? 15 : 8;
        require(k >= 0 && k <= max_k, "speculative K out of range for model");
#ifdef PDX_SERVER
        if (config.temperature > 0.0f && k > 0) {
            const int draft_rows = is_gemma ? gemma::vocab : hot ? head.p.section[0].rows : head.p.rows;
            const size_t needed_bytes = size_t(k) * size_t(draft_rows) * sizeof(float);
            const size_t cap_slots = is_muse_dflash ? 15ull : 8ull;
            const size_t cap_bytes = cap_slots * size_t(is_gemma ? gemma::vocab : sampling::hot_vocabulary) * sizeof(float);
            if (needed_bytes > cap_bytes) {
                throw std::runtime_error(
                    "unprovisioned speculative mode: stochastic K=" + std::to_string(k) +
                    " draft_rows=" + std::to_string(draft_rows) +
                    " requires " + std::to_string(needed_bytes) +
                    " B > " + std::to_string(cap_bytes) +
                    " B provisioned in d_draft_probs; use hot drafting or K=0");
            }
            if (is_muse_dflash) {
                const size_t t_need = size_t(k + 1) * size_t(S.vocab_size) * sizeof(float) + sort_size + 4096ull;
                const size_t avail = (muse_stage_end > muse_stage_off) ? (muse_stage_end - muse_stage_off) : 0;
                if (t_need > avail) {
                    throw std::runtime_error(
                        "unprovisioned speculative mode: Muse stochastic verify K=" + std::to_string(k) +
                        " requires " + std::to_string(t_need) +
                        " B > " + std::to_string(avail) + " B transient workspace");
                }
            }
        }
#else
        (void)hot;
#endif
    }

    std::string dump_arena_map_json() const {
        std::string js;
        js.reserve(4096);
        js += "{\"schema_version\":1,\"model_id\":\"" + model_id + "\",\"arena_bytes\":" + std::to_string(arena_bytes) +
              ",\"image_bytes\":" + std::to_string(image_bytes) + ",\"context\":" + std::to_string(context_limit()) +
              ",\"is_muse_dflash\":" + (is_muse_dflash ? "true" : "false") +
              ",\"is_moe_qsa\":" + (is_moe_qsa ? "true" : "false");
        if (is_muse_dflash) {
            js += ",\"muse_ring_bytes\":{\"global_13L_64k_kv\":" + std::to_string(muse_global_kv_bytes) +
                  ",\"swa_39L_2048_kv\":" + std::to_string(muse_swa_kv_bytes) +
                  ",\"dflash_5L_2048_kv\":" + std::to_string(muse_df_kv_bytes) + "}";
        }
        js += ",\"draft_probs_capacity_bytes\":" +
              std::to_string((is_muse_dflash ? 15ull : 8ull) * (is_gemma ? gemma::vocab : 32768ull) * sizeof(float)) +
              ",\"best_tiles_capacity_records\":4096,\"best_tiles_capacity_bytes\":" +
              std::to_string(4096ull * sizeof(Best)) + ",\"entries\":[";
        for (size_t i = 0; i < arena_map.size(); ++i) {
            const auto &e = arena_map[i];
            if (i) js += ",";
            js += "{\"name\":\"" + e.name + "\",\"slab\":\"" + e.slab + "\",\"lifetime\":\"" + e.lifetime +
                  "\",\"offset\":" + std::to_string(e.offset) + ",\"bytes\":" + std::to_string(e.bytes) +
                  ",\"align\":" + std::to_string(e.align) + "}";
        }
        js += "]}";
        return js;
    }

    size_t v2_shared_off = 0;
    size_t v2_ckpt_off = 0;
    size_t v2_ckpt_bytes = 0;
    size_t v2_stage_off = 0;
    size_t v2_gdn_journal_end = 0;
    float *v2_logit_buf_ptr = nullptr;
    char *v2_sort_ws_ptr = nullptr;
    std::map<uint64_t, std::array<pdx::backend::GraphExec, 3>> v2_step_graphs;
    std::map<uint64_t, std::vector<pdx::backend::GraphExec>> v2_step_seg_graphs;

#ifdef PDX_SERVER
    sampling::Params config{};
    size_t sort_size = 0;
    int *hist() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_hist_ptr : (use_replay ? scratch<int>(1, 0, sampling::vocabulary * 4) : scratch<int>(5, 96 << 20, sampling::vocabulary * 4)); }
    sampling::Params *params() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? reinterpret_cast<sampling::Params *>(v2_params_ptr) : (use_replay ? scratch<sampling::Params>(6, 39 << 20) : scratch<sampling::Params>(5, 97 << 20)); }
    int *count_staging(size_t bytes) const { return is_gemma ? scratch<int>(Queries, 0, bytes) : is_muse_dflash ? muse_count_staging_ptr : (is_moe_qsa ? scratch<int>(0, v2_shared_off, bytes) : (use_replay ? scratch<int>(6, 36 << 20, bytes) : scratch<int>(5, 113 << 20, bytes))); }
    char *sort_workspace() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_sort_ws_ptr : (use_replay ? scratch<char>(7, 128 << 20, sort_size) : scratch<char>(5, 98 << 20, sort_size)); }
    float *draft_probs() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_draft_probs_ptr : (use_replay ? scratch<float>(7, 144 << 20, 8ull * sampling::hot_vocabulary * sizeof(float)) : scratch<float>(5, 40 << 20, 8ull * sampling::hot_vocabulary * sizeof(float))); }
    int *draft_phys() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_draft_phys_ptr : (use_replay ? scratch<int>(7, (144 << 20) + (1 << 20), 64) : scratch<int>(5, (40 << 20) + (1 << 20), 64)); }
    void configure_sampler(sampling::Params value) {
        config = value;
        CU(pdx::backend::memcpy_h2d_async(params(), &config, sizeof(config), stream));
        CU(pdx::backend::stream_sync(stream));
    }
#endif

    template <class T>
    T *scratch(int i, size_t byte = 0, size_t bytes = sizeof(T)) const {
        require(byte + bytes <= scratchpad.at(i).bytes, "scratch extent");
        return reinterpret_cast<T *>(base + scratchpad[i].offset + byte);
    }
    template <class T>
    T *hybrid(int i) const {
        return reinterpret_cast<T *>(base + hybrid_state.at(i).offset);
    }
    template <class T>
    const T *tensor(const string &n) const {
        return reinterpret_cast<const T *>(base + by_name.at(n)->offset);
    }

    pdx::backend::GraphExec fixed_greedy = nullptr;
    static constexpr int score_rows = 8;
    std::vector<float> score_buffer;
    static void qualify_barrier(const char *event, const char *expected) {
        if (!std::getenv("PDX_QUALIFY_ADMISSION"))
            return;
        std::cerr << event << std::endl;
        string reply;
        require(bool(std::getline(std::cin, reply)) && reply == expected, "qualification monitor stopped");
    }
    void initialize_dispatch(bool scoring) {
        int warm_ids[512] = {};
        for (int m = 1; m <= 9; ++m) {
            pref(warm_ids, m, 0, true);
            logits(target_h(), m, false, false, top());
            reset();
        }
        pref(warm_ids, 512, 0, true);
        step(1, true, 512);
        fixed_greedy = graph(0, false, RING + KEY_SEG);
        CU(pdx::backend::graph_launch(fixed_greedy, stream));
        Verdict v{};
        CU(pdx::backend::memcpy_d2h_async(&v, vote(), sizeof(v), stream));
        if (scoring) {
            score_buffer.resize(size_t(score_rows) * 248320);
            logits(target_h(), score_rows, false, true, nullptr);
            CU(pdx::backend::memcpy_d2h_async(score_buffer.data(), logit_buffer(),
                                              score_buffer.size() * sizeof(float), stream));
        }
#ifdef PDX_SERVER
        sampling::Params warm;
        warm.presence = 0.6f;
        for (int k : {6, 0}) {
            warm.temperature = k == 0 ? 1.f : 0.f;
            configure_sampler(warm);
            reset();
            step(k, k != 0, 512);
        }
        for (int k : {0, 6}) {
            struct { float temp; int tk; float tp; } modes[] = {{0.6f, 20, 0.95f}, {0.6f, 0, 0.90f}, {1.0f, 0, 1.0f}};
            for (auto m : modes) {
                warm.temperature = m.temp;
                warm.top_k = m.tk;
                warm.top_p = m.tp;
                configure_sampler(warm);
                reset();
                step(k, k != 0, 512);
            }
        }
        configure_sampler({});
#endif
        reset();
        auto traffic = pdx::server::traffic();
        size_t exp_allocs = 1 + (vision_engine.has_local_arena() ? 1 : 0) + (pdxe.vram_active ? 1 : 0);
        size_t exp_bytes = arena_bytes + (vision_engine.has_local_arena() ? vision_engine.arena_bytes() : 0);
        require(traffic.allocations == exp_allocs &&
                    (pdxe.vram_active ? (traffic.allocated_bytes >= exp_bytes) : (traffic.allocated_bytes == exp_bytes)) &&
                    traffic.frees == 0,
                "static arena allocation mismatch");
        std::cerr << "PDX_MEASURE_CALLS " << traffic.allocations << " " << traffic.allocated_bytes << std::endl;
        qualify_barrier("PDX_READY_FOR_MEASUREMENT", "measure");
    }
    void finish_dispatch() {
        CU(pdx::backend::stream_sync(stream));
        auto traffic = pdx::server::traffic();
        size_t exp_allocs = 1 + (vision_engine.has_local_arena() ? 1 : 0) + (pdxe.vram_active ? 1 : 0);
        require(traffic.allocations == exp_allocs && traffic.frees == 0, "post-init device allocation or free");
        std::cerr << "PDX_FINAL_CALLS " << traffic.allocations << " " << traffic.frees << std::endl;
        qualify_barrier("PDX_MEASUREMENT_COMPLETE", "release");
    }

    Runtime(const char *fname, const char *profile_path = nullptr, size_t vram_reserve_mib = 0,
            std::string_view expected_sha = {}, const char *inventory_out = nullptr,
            int requested_device = -1, const char *cli_pdxe = nullptr,
            bool verify_pdxe_sha = false, long long simulate_avail_mib = -1,
            pdx::PdxeResidency pdxe_mode_req = pdx::PdxeResidency::Host, int requested_context = 0,
            int req_cache_policy = -2, int req_kpool_bf16 = -1, const char *req_qsa_topk = nullptr,
            int req_kv_bits = 0, int req_mtp_ring = -1) {
        MappedPdxImage image(fname, expected_sha);
        if (const char *ev = std::getenv("PDX_WEIGHT_CACHE_POLICY"); req_cache_policy == -2 && ev && *ev) {
            req_cache_policy = pdx::parse_weight_cache_policy(ev);
            require(req_cache_policy >= -1, "invalid PDX_WEIGHT_CACHE_POLICY");
        }
        if (req_cache_policy == -2)
            req_cache_policy = -1;
        if (const char *ev = std::getenv("PDX_QSA_KPOOL"); req_kpool_bf16 < 0 && ev && *ev) {
            req_kpool_bf16 = pdx::parse_qsa_kpool_bf16(ev);
            require(req_kpool_bf16 >= 0, "invalid PDX_QSA_KPOOL (expected bf16|fp32)");
        }
        v2_kpool_bf16 = (req_kpool_bf16 < 0) ? true : (req_kpool_bf16 != 0);
        if (const char *ev = std::getenv("PDX_KV_QUANT"); !req_kv_bits && ev && *ev) {
            req_kv_bits = pdx::parse_kv_quant_bits(ev);
            require(req_kv_bits != 0, "invalid PDX_KV_QUANT (expected fp16|q8|q4)");
        }
        v2_kv_bits = req_kv_bits ? req_kv_bits : 8;
        if (const char *ev = std::getenv("PDX_MTP_RING"); req_mtp_ring < 0 && ev && *ev) {
            req_mtp_ring = pdx::parse_mtp_ring_tokens(ev);
            require(req_mtp_ring >= 0, "invalid PDX_MTP_RING (expected full|8k|16k|32k|64k)");
        }
        if (req_mtp_ring < 0)
            req_mtp_ring = 0;
        if (const char *ev = std::getenv("PDX_DUMP_QSA_TOPK"); !req_qsa_topk && ev && *ev)
            req_qsa_topk = ev;
        if (req_qsa_topk)
            v2_qsa_topk_path = req_qsa_topk;
        if (requested_context && image.meta.chat_template_family == "gemma4_unified")
            image.meta.size_gemma_context(requested_context);
        if (image.meta.is_moe_qsa)
            image.meta.size_v2_context(requested_context, v2_kpool_bf16, v2_kv_bits, req_mtp_ring);
        is_qwen9b = image.meta.is_qwen9b();
        if (is_qwen9b)
            require(requested_context >= 0 && requested_context <= PdxImageMetadata::qwen9b_max_context,
                    "invalid Qwen3.5-9B context size (1..131072)");
        is_muse_dflash = image.meta.is_muse_dflash;
        is_moe_qsa = image.meta.is_moe_qsa;
        chat_template_family = image.meta.chat_template_family;
        is_gemma = chat_template_family == "gemma4_unified";
        require(!is_gemma || !cli_pdxe, "Gemma does not use an Engram sidecar");
        tokenizer_normalizer = image.meta.tokenizer_normalizer;
        engram_mode = image.meta.engram_mode;
        image_bytes = image.meta.file_bytes;
        arena_bytes = image.meta.arena_bytes;
        image_sha = image.meta.sha256;
        S = image.meta.shape;
        H = S.hidden;
        L = S.decoder_layers;
        G = S.linear_layers;
        RING = S.context;
        v2_mtp_ring = pdx::effective_mtp_ring(RING, req_mtp_ring);
        key_width = S.key_width();
        value_width = S.value_width();
        conv_width = S.conv_width();
        qkvz = S.qkvz();
        query_width = S.query_width();
        kv_width = S.kv_width();
        gated_qkv = S.gated_qkv();
        state_size = S.gdn_state_size();
        conv_size = S.gdn_conv_size();
        use_replay = image.meta.use_replay;
        model_id = image.meta.model_id;
        tensors = std::move(image.meta.tensors);
        attention_layer = std::move(image.meta.attention_layers);

        PdxeProbeInfo pdxe_probe = inspect_pdxe_sidecar(fname, cli_pdxe, image.meta.engram);
        pdx::PdxeResidency eff_pdxe_mode = pdxe_mode_req;
        if (pdxe_probe.present && pdxe_mode_req == pdx::PdxeResidency::Auto) {
            DeviceInventory pre_inv = pdx::backend::query_device_inventory(requested_device);
            size_t eff_res_bytes = pdx::effective_vram_reserve_mib(vram_reserve_mib, pre_inv.is_wsl2_dxg) * (1ull << 20);
            size_t vram_needed = arena_bytes + pdxe_probe.vram_slab_bytes + eff_res_bytes;
            size_t host_avail = pdx::query_host_mem_available_bytes(simulate_avail_mib);
            size_t full_host_ram = pdx::required_host_ram_for_sidecar(pdxe_probe.file_size, pdx::PdxeResidency::Host);
            if (pre_inv.free_vram_bytes >= vram_needed)
                eff_pdxe_mode = pdx::PdxeResidency::Vram;
            else if (host_avail >= full_host_ram)
                eff_pdxe_mode = pdx::PdxeResidency::Host;
            else
                eff_pdxe_mode = pdx::PdxeResidency::DemandPaged;
        }

        size_t pdxe_vram_off = 0;
        if (pdxe_probe.present && eff_pdxe_mode == pdx::PdxeResidency::Vram) {
            pdxe_vram_off = arena_bytes;
            arena_bytes += pdxe_probe.vram_slab_bytes;
        }

        const size_t min_host_ram =
            pdxe_probe.present ? pdx::required_host_ram_for_sidecar(pdxe_probe.file_size, eff_pdxe_mode) : 0;
        profile = validate_preflight(profile_path, inventory_out, inventory, false,
                                     requested_device, min_host_ram, simulate_avail_mib);
        v2_weight_cache_policy = pdx::resolve_weight_cache_policy(
            req_cache_policy, pdx::compiled_arch_str(), inventory.detected_arch);
        if (is_qwen9b) {
            static_assert(sizeof(PackedKV) == PdxImageMetadata::packed_kv_bytes);
            static_assert(sizeof(Partial) == PdxImageMetadata::partial_bytes);
            qwen_context = requested_context ? requested_context : profile.qwen9b_default(inventory.total_vram_bytes);
            image.meta.size_qwen9b_context(qwen_context);
            S.context = RING = image.meta.shape.context;
            arena_bytes = image.meta.arena_bytes;
            qwen_attention_bytes = image.meta.scratchpad.at(6).bytes - PdxImageMetadata::tentative_kv_bytes;
        }
        hybrid_state = std::move(image.meta.hybrid_state);
        scratchpad = std::move(image.meta.scratchpad);
        if (is_qwen9b) {
            const char *state_names[] = {"kv_ring", "gdn_state", "conv_history", "cursor"};
            const char *work_names[] = {"residual", "layer", "gate_up", "q8", "hidden", "gdn_and_checkpoint",
                                        "attention", "projection", "logits", "dispatch"};
            for (size_t i = 0; i < hybrid_state.size(); ++i)
                record_arena_entry(state_names[i], "HYBRID_STATE", "persistent",
                                   hybrid_state[i].offset, hybrid_state[i].bytes, 4096);
            for (size_t i = 0; i < scratchpad.size(); ++i) {
                const auto &s = scratchpad[i];
                if (i == 6) {
                    record_arena_entry(work_names[i], "SCRATCHPAD", "attention", s.offset, qwen_attention_bytes, 4096);
                    record_arena_entry("tentative_kv", "SCRATCHPAD", "attention", s.offset + qwen_attention_bytes,
                                       PdxImageMetadata::tentative_kv_bytes, 4096);
                } else
                    record_arena_entry(work_names[i], "SCRATCHPAD", "runtime", s.offset, s.bytes, 4096);
            }
        }
        if (inventory.device_count > 1) {
            std::cerr << "{\"selected_gpu\":" << inventory.device_index
                      << ",\"device_count\":" << inventory.device_count
                      << ",\"pci_bdf\":\"" << inventory.pci_bdf
                      << "\",\"total_vram_bytes\":" << inventory.total_vram_bytes
                      << ",\"free_vram_bytes\":" << inventory.free_vram_bytes << "}\n";
        }

        VramTelemetry vram_tel;
        vram_tel.total_bytes = inventory.total_vram_bytes;
        vram_tel.free_bytes = inventory.free_vram_bytes;
        vram_tel.source = inventory.telemetry_source;
        const size_t eff_reserve = pdx::effective_vram_reserve_mib(vram_reserve_mib, inventory.is_wsl2_dxg);
        if (pdxe_probe.present && eff_pdxe_mode == pdx::PdxeResidency::Vram && vram_tel.free_bytes < arena_bytes) {
            throw PreflightFailure("insufficient free VRAM for --pdxe-vram arena: free=" +
                                   std::to_string(vram_tel.free_bytes >> 20) + " MiB, required=" +
                                   std::to_string(arena_bytes >> 20) + " MiB");
        }
        enforce_vram_reserve(arena_bytes, eff_reserve, vram_tel);

        ops = pdx::backend::resolve_dispatch(profile);
        CU(pdx::backend::stream_create_nonblocking(&stream));

        if ((use_replay || is_moe_qsa) && std::getenv("PDX_QUALIFY_ADMISSION")) {
            pdx::backend::initialize_dispatch_queue_if_needed(stream);
            CU(pdx::backend::stream_sync(stream));
            std::cerr << "PDX_READY_FOR_ARENA" << std::endl;
            string decision;
            require(bool(std::getline(std::cin, decision)) && decision == "allocate", "desktop headroom deferral");
        }
        if (!is_moe_qsa && !use_replay && !is_muse_dflash && !is_gemma)
            require(3 * size_t(G) * state_size * 2 <= hybrid_state.at(1).bytes, "gdn fp32 shadow extent");
        storage = std::make_unique<pdx::backend::StaticArena>(arena_bytes);
        base = storage->base;
        storage->load(image, use_replay || is_moe_qsa || is_muse_dflash || is_gemma);

        if (is_gemma) {
            init_gemma(image);
            reset();
            std::cerr << "{\"arena_malloc_calls\":1,\"arena_bytes\":" << arena_bytes
                      << ",\"image_bytes\":" << image_bytes << "}\n";
            return;
        }

        if (is_muse_dflash) {
            init_muse(image);
            reset();
            std::cerr << "{\"arena_malloc_calls\":1,\"arena_bytes\":" << arena_bytes
                      << ",\"image_bytes\":" << image_bytes << "}\n";
            return;
        }
        if (is_moe_qsa) {
            init_v2(image, fname, cli_pdxe, verify_pdxe_sha, eff_pdxe_mode, pdxe_probe, pdxe_vram_off);
            reset();
            std::cerr << "{\"arena_malloc_calls\":1,\"arena_bytes\":" << arena_bytes
                      << ",\"image_bytes\":" << image_bytes
                      << ",\"pdxe_residency\":\"" << pdx::pdxe_residency_name(eff_pdxe_mode) << "\"}\n";
            return;
        }
        size_t used = use_replay ? 0 : (4 << 20);

        for (const auto &e : tensors) {
            by_name[e.name] = &e;
            if (e.rate)
                matrices[e.matrix].push_back(&e);
            if (e.kind != "transform")
                continue;
            float *dst = use_replay ? scratch<float>(3, used, size_t(e.n) * 4)
                                    : scratch<float>(9, used, size_t(e.n) * 4);
            ops.expand_diagonal(image.data, base, e.offset, e.n, dst, stream);
            diagonals[e.name.substr(11)] = dst;
            used += size_t(e.n) * 4;
        }
        if (use_replay)
            require(used == scratchpad.at(3).bytes, "expanded diagonal size mismatch");
        std::vector<ReplayLayer> replay;
        int attention_index = 0;
        half_columns = std::getenv("PDX_GDN_HALF_COLUMNS") != nullptr;
        string main = "model.language_model.";
        for (int i = 0; i <= L; i++) {
            Layer l;
            string p = i == L ? "mtp.layers.0." : main + "layers." + std::to_string(i) + ".";
            l.norm = tensor<U16>(p + "input_layernorm.weight");
            l.post = tensor<U16>(p + "post_attention_layernorm.weight");
            l.gu = group({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
            l.down = group({p + "mlp.down_proj.weight"});
            bool full = attention_layer.at(i);
            if (full) {
                string a = p + "self_attn.";
                l.attention = use_replay ? attention_index++ : (i / 4);
                l.in = group({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
                l.out = group({a + "o_proj.weight"});
                l.qn = tensor<U16>(a + "q_norm.weight");
                l.kn = tensor<U16>(a + "k_norm.weight");
            } else {
                string a = p + "linear_attn.";
                l.in = group({a + "in_proj_qkv.weight", a + "in_proj_z.weight"});
                l.out = group({a + "out_proj.weight"});
                l.gdn = {hybrid<U16>(1),
                         hybrid<U16>(2),
                         use_replay ? nullptr : scratch<U16>(5, 144 << 20),
                         use_replay ? scratch<U16>(7, next_history_offset, size_t(G) * conv_size * 2)
                                    : scratch<U16>(5, 168 << 20),
                         tensor<U16>(a + "conv1d.weight"),
                         tensor<U16>(a + "in_proj_a.weight"),
                         tensor<U16>(a + "in_proj_b.weight"),
                         tensor<U16>(a + "dt_bias"),
                         tensor<float>(a + "A_log"),
                         tensor<float>(a + "norm.weight"),
                         use_replay ? int(replay.size()) : (i - i / 4),
                         H, S.key_heads, S.value_heads, G};
                if (use_replay)
                    replay.push_back({l.gdn, journal(l.gdn.layer)});
            }
            layers.push_back(l);
        }
        if (use_replay) {
            require(int(replay.size()) == G && attention_index == L - G + 1, "layer schedule mismatch");
            CU(pdx::backend::memcpy_h2d(replay_layers(), replay.data(), G * sizeof(ReplayLayer)));
        }
        embed = group({main + "embed_tokens.weight"});
        head = (S.tie_word_embeddings || matrices.find("lm_head.weight") == matrices.end())
                   ? embed
                   : group({"lm_head.weight"});
        fusion = group({"mtp.fc.weight"});
        emap = tensor<int>("@map/" + main + "embed_tokens.weight");
        omap = tensor<int>("@map/lm_head.weight");
        final_norm = tensor<U16>(main + "norm.weight");
        mtp_norm = tensor<U16>("mtp.norm.weight");
        en = tensor<U16>("mtp.pre_fc_norm_embedding.weight");
        hn = tensor<U16>("mtp.pre_fc_norm_hidden.weight");
#ifdef PDX_SERVER
        sort_size = sampling::sort_bytes(stream);
        require(sort_size <= size_t(14 << 20), "sampling workspace exceeds scratch gap");
#endif
        reset();
        std::cerr << "{\"arena_malloc_calls\":1,\"arena_bytes\":" << arena_bytes
                  << ",\"image_bytes\":" << image_bytes << "}\n";
    }

    ~Runtime() {
        for (auto &kv : graphs)
            (void)pdx::backend::graph_exec_destroy(kv.second);
        for (auto &kv : seg_graphs)
            for (auto ex : kv.second.segs)
                (void)pdx::backend::graph_exec_destroy(ex);
        for (auto &kv : v2_step_graphs)
            for (auto ex : kv.second)
                if (ex)
                    (void)pdx::backend::graph_exec_destroy(ex);
        for (auto &kv : v2_step_seg_graphs)
            for (auto ex : kv.second)
                if (ex)
                    (void)pdx::backend::graph_exec_destroy(ex);
        pdxe.cleanup();
        mm.reset();
        vision_engine.reset();
        if (stream)
            (void)pdx::backend::stream_destroy(stream);
        storage.reset();
    }

    void sync_slice(bool is_prefill, bool do_yield = true) {
        auto wait = muse_trace ? Clock::now() : Clock::time_point{};
        CU(pdx::backend::stream_sync(stream));
        auto now = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - coexist.last_sync).count();
        if (is_prefill)
            coexist.max_prefill_slice_ms = std::max(coexist.max_prefill_slice_ms, ms);
        else
            coexist.max_decode_slice_ms = std::max(coexist.max_decode_slice_ms, ms);
        coexist.max_slice_ms = std::max(coexist.max_slice_ms, ms);
        if (coexist.enabled && do_yield) {
            if (coexist.yield_us > 0)
                std::this_thread::sleep_for(std::chrono::microseconds(coexist.yield_us));
            else
                std::this_thread::yield();
        }
        if (coexist.poll_interrupt) {
#ifdef PDX_SERVER
            require(!pdx::server::interrupted(), "request interrupted");
#endif
        }
        coexist.last_sync = Clock::now();
        if (muse_trace) {
            muse_trace->sync_ms += MuseTrace::elapsed(wait, now);
            muse_trace->yield_ms += MuseTrace::elapsed(now, coexist.last_sync);
            muse_mark("pacing");
        }
    }

    void reset() {
        if (is_gemma) return gemma_reset();
        if (is_muse_dflash) {
            muse_reset();
            return;
        }
        if (is_moe_qsa) {
            v2_reset();
            return;
        }
        fp32_state_pos = -1;
        coexist_carry_in = false;
        coexist_carry_out = false;
#ifdef PDX_SERVER
        CU(pdx::backend::memset_async(hist(), 0, 4 * sampling::vocabulary, stream));
#endif
        CU(pdx::backend::memset_async(hybrid<U16>(1), 0, G * state_size * 2, stream));
        CU(pdx::backend::memset_async(hybrid<U16>(2), 0, G * conv_size * 2, stream));
        CU(pdx::backend::memset_async(cursor(), 0, 4096, stream));
        CU(pdx::backend::memset_async(last(), 0, H * 4, stream));
        CU(pdx::backend::stream_sync(stream));
    }

    void warmup_coexist() {
        if (!coexist.enabled)
            return;
        bool saved_poll = coexist.poll_interrupt;
        coexist.poll_interrupt = false;
        std::vector<int> dummy(std::min(RING, std::max(64, coexist.prefill_chunk)), 0);
        pref(dummy.data(), int(dummy.size()), 0, true);
        reset();
        h2d = d2h = 0;
        coexist.poll_interrupt = saved_poll;
        coexist.reset_metrics();
    }

    static constexpr size_t MiB = 1ull << 20;
    static constexpr size_t rollback_offset = 128 * MiB, next_history_offset = 228 * MiB;
    size_t hidden_plane() const { return 512ull * H * sizeof(float); }
    float *res() const { return use_replay ? scratch<float>(4, 0, hidden_plane()) : scratch<float>(0); }
    float *add() const { return use_replay ? scratch<float>(4, hidden_plane(), hidden_plane()) : scratch<float>(0, 8 << 20); }
    float *normalized() const { return use_replay ? scratch<float>(4, 2 * hidden_plane(), hidden_plane()) : scratch<float>(4, 8 << 20); }
    int *q8() const { return use_replay ? scratch<int>(5, 0, 512ull * S.intermediate) : scratch<int>(3); }
    float *dx() const { return use_replay ? scratch<float>(5, 512ull * S.intermediate, 512ull * S.intermediate / 128 * 4) : scratch<float>(3, 6 << 20); }
    float *target_h() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_target_h : (use_replay ? scratch<float>(6, 0, hidden_plane()) : scratch<float>(4, 16 << 20)); }
    float *shifted_h() const { return use_replay ? scratch<float>(6, hidden_plane(), hidden_plane()) : scratch<float>(4, 25 << 20); }
    float *last() const { return is_gemma ? hybrid<float>(4) : (is_moe_qsa || is_muse_dflash) ? v2_target_h : (use_replay ? (hybrid<float>(4) + 1024) : scratch<float>(9)); }
    float *draft_h() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_draft_h : (use_replay ? (hybrid<float>(4) + 1024 + H) : scratch<float>(9, 1 << 20)); }
    Cursor *cursor() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_cursor : (use_replay ? hybrid<Cursor>(4) : hybrid<Cursor>(3)); }
    int *ids() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_ids : (use_replay ? (hybrid<int>(4) + 128) : (hybrid<int>(3) + 128)); }
    int *top() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_top : (use_replay ? (hybrid<int>(4) + 768) : (hybrid<int>(3) + 768)); }
    Verdict *vote() const { return (is_moe_qsa || is_gemma) ? v2_vote : (use_replay ? reinterpret_cast<Verdict *>(hybrid<int>(4) + 1000) : (hybrid<Verdict>(3) + 100)); }
    float *logit_buffer() const { return (is_moe_qsa || is_gemma) ? v2_logit_buf_ptr : (use_replay ? scratch<float>(6, 2 * hidden_plane(), 9ull * 248320 * 4) : scratch<float>(8)); }
    Best *best_tiles() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? reinterpret_cast<Best *>(v2_best_tiles_ptr) : (use_replay ? scratch<Best>(6, 30 * MiB) : scratch<Best>(9, 3 << 20)); }
    float *layer_raw() const { return use_replay ? scratch<float>(7, 0, 512ull * qkvz * 4) : scratch<float>(1); }
    float *att_out() const { return use_replay ? scratch<float>(7, 32 * MiB, 512ull * value_width * 4) : scratch<float>(1, 24 << 20); }
    float *gate_up() const { return use_replay ? scratch<float>(7, 0, 512ull * S.intermediate * 8) : scratch<float>(2); }
    float *joined_input() const { return use_replay ? scratch<float>(7, 0, 2 * hidden_plane()) : scratch<float>(2); }
    int *bench_ids() const { return (is_moe_qsa || is_muse_dflash || is_gemma) ? v2_bench_ids_ptr : (use_replay ? (hybrid<int>(4) + 32768) : scratch<int>(9, 600 << 10)); }
    ReplayLayer *replay_layers() const { return reinterpret_cast<ReplayLayer *>(hybrid<uint8_t>(4) + 192 * 1024); }
    Replay journal(int layer) const {
        size_t n = 9ull * conv_width, gates = 9ull * S.value_heads * 2;
        size_t off = layer * (n + gates) * 4;
        return {scratch<float>(2, off, n * 4), scratch<float2>(2, off + n * 4, gates * 4)};
    }
    size_t kv_row_bytes() const { return size_t(S.kv_heads) * 272; }
    Kv cache(int layer, bool large) const {
        const size_t rb = kv_row_bytes();
        if (use_replay) {
            uint8_t *k_raw = hybrid<uint8_t>(0) + size_t(layer) * size_t(RING) * 2 * rb;
            uint8_t *tk_raw = large ? scratch<uint8_t>(7, 232 * MiB, 1024 * rb)
                                    : (hybrid<uint8_t>(3) + size_t(layer) * 18 * rb);
            return {reinterpret_cast<KvRow *>(k_raw),
                    reinterpret_cast<KvRow *>(k_raw + size_t(RING) * rb),
                    reinterpret_cast<KvRow *>(tk_raw),
                    reinterpret_cast<KvRow *>(tk_raw + size_t(large ? 512 : 9) * rb),
                    S.kv_heads};
        }
        uint8_t *k_raw = hybrid<uint8_t>(0) + size_t(layer) * size_t(RING) * 2 * rb;
        uint8_t *tk_raw = large ? scratch<uint8_t>(6, qwen_attention_bytes, 1024 * rb)
                                : (scratch<uint8_t>(9, 2 << 20) + size_t(layer) * 18 * rb);
        return {reinterpret_cast<KvRow *>(k_raw),
                reinterpret_cast<KvRow *>(k_raw + size_t(RING) * rb),
                reinterpret_cast<KvRow *>(tk_raw),
                reinterpret_cast<KvRow *>(tk_raw + size_t(large ? 512 : 9) * rb),
                S.kv_heads};
    }
    bool half_columns = false;
    void recurrent(const Layer &l, const float *raw, const float *norm_in, float *out, int m, QwenTile tile) {
        if (use_replay) {
            auto ab = scratch<float2>(7, 44 * MiB, 512 * S.value_heads * sizeof(float2));
            ops.gdn_gates(l.gdn, norm_in, ab, m, stream);
            if (m <= 9) {
                ops.save_replay(journal(l.gdn.layer), raw, ab, m, conv_width, qkvz, S.value_heads, stream);
                ops.replay_gdn_decode(l.gdn, raw, ab, out, m, half_columns, stream);
                return;
            }
            size_t off = 48 * MiB;
            auto plane = [&](size_t floats) {
                auto p = scratch<float>(7, off, floats * 4);
                off += floats * 4;
                return p;
            };
            const size_t vectors = size_t(m) * value_width;
            const size_t chunks = size_t((m + 63) / 64) * S.value_heads;
            const size_t tile = S.value_heads * 64 * 128;
            float *state_buf = (coexist_carry_in || coexist_carry_out)
                                   ? (scratch<float>(7, 200 * MiB, size_t(G) * state_size * 4) +
                                      size_t(l.gdn.layer) * state_size)
                                   : plane(state_size);
            WY w{plane(vectors), plane(vectors), plane(vectors), plane(chunks * 64 * 64), plane(chunks * 64 * 64),
                 plane(chunks * 64), state_buf, plane(tile), plane(tile), plane(tile)};
            ops.gdn_prefill(l.gdn, w, raw, ab, out, m, coexist_carry_in, coexist_carry_out, stream);
            return;
        }
        auto ab = scratch<float2>(1, 38 << 20);
        ops.gdn_gates(l.gdn, norm_in, ab, m, stream);
        if (m <= 9) {
            ops.gdn_verify_9b(l.gdn, raw, ab, out, m, stream);
            return;
        }
        float *state_buf = (coexist_carry_in || coexist_carry_out)
                               ? (reinterpret_cast<float *>(hybrid<U16>(1) + size_t(G) * state_size) +
                                  size_t(l.gdn.layer) * state_size)
                               : scratch<float>(5, 33 << 20);
        if (tile.resume || tile.capture) {
            // wy_state writes FP32 after each non-final block. A partial
            // last block only overwrites BF16, leaving the desired FP32
            // plane intact. Keep FP32 on the last block iff it is full.
            state_buf = scratch<float>(5, QwenTile::state_mib(l.gdn.layer) * MiB, state_size * sizeof(float));
            if (tile.capture) {
                auto taps = scratch<U16>(5, QwenTile::conv_mib * MiB, G * conv_size * 2);
                qwen_checkpoint_conv<<<(conv_size + 255) / 256, 256, 0, stream>>>(
                    taps + l.gdn.layer * conv_size, raw + (QwenTile::floor(m) - 3) * qkvz, conv_width, qkvz);
            }
        }
        WY w{scratch<float>(5),
             scratch<float>(5, 8 << 20),
             scratch<float>(5, 16 << 20),
             scratch<float>(5, 24 << 20),
             scratch<float>(5, 28 << 20),
             scratch<float>(5, 32 << 20),
             state_buf,
             scratch<float>(5, 35 << 20),
             scratch<float>(5, 36 << 20),
             scratch<float>(5, 37 << 20)};
        ops.gdn_prefill(l.gdn, w, raw, ab, out, m, tile.resume || coexist_carry_in,
                        tile.capture ? m % QwenTile::rows == 0 : coexist_carry_out, stream);
    }
    void commit(int m, bool include_mtp) {
        if (use_replay) {
            ops.replay_gdn_commit(replay_layers(), cursor(), m, S.value_heads, G, stream);
            PDX_CHECK(pdx::backend::memcpy_d2d_async(hybrid<U16>(2), layers[0].gdn.extra_c, size_t(G) * conv_size * 2, stream));
        } else {
            ops.select_gdn_state(hybrid<U16>(1), layers[0].gdn.extra_s, int(state_size), G, cursor(), G, stream);
            ops.select_gdn_state(hybrid<U16>(2), layers[0].gdn.extra_c, int(conv_size), G, cursor(), G, stream);
        }
        for (int i = 0; i < L - G + int(include_mtp); i++)
            ops.commit_kv(cache(i, false), cursor(), 0, 0, m, RING, stream);
    }

    void upload(int *dest, const int *host, int count) {
        if (dest == ids() && count >= 1)
            host_last_tok = host[0];
        CU(pdx::backend::memcpy_h2d_async(dest, host, count * 4, stream));
        h2d += count * 4;
    }

    Group group(std::initializer_list<string> names) {
        Group g{};
        string diag;
        for (const auto &n : names) {
            auto list = matrices.at(n);
            std::sort(list.begin(), list.end(), [](auto a, auto b) { return a->start < b->start; });
            for (const auto *e : list) {
                require(g.p.sections < MAX_SECTIONS, "too many projection sections");
                if (diag.empty())
                    diag = e->group;
                require(diag == e->group, "sibling transform mismatch");
                g.p.section[g.p.sections++] = {reinterpret_cast<const uint32_t *>(base + e->offset),
                                               reinterpret_cast<const U16 *>(base + e->scales), e->n, e->rate};
                g.p.rows += e->n;
                g.p.blocks = e->k / 128;
            }
        }
        g.diag = diagonals.at(diag);
        return g;
    }

    void project(Group g, int m, float *out, const float *raw = nullptr) {
        if (is_muse_dflash) {
            muse_project(g, m, out, raw, muse_stage_off);
            return;
        }
        if (is_moe_qsa) {
            v2_project(g, m, out, raw, v2_stage_off, v2_ckpt_off);
            return;
        }
        auto &p = g.p;
        p.cache_policy = (m == 1) ? v2_weight_cache_policy : 0;
        p.x = q8();
        p.dx = dx();
        p.output = out;
        Geometry config{};
        if (use_replay) {
            int m1_goal = profile.projection.split_k_m1_goal;
            int batch_goal = profile.projection.split_k_batch_goal;
            int goal = m >= 64 ? 1 : m == 1 ? m1_goal : batch_goal;
            int rows_per_group = m == 1 ? profile.projection.m1_threads : 128;
            int groups = 0;
            for (int i = 0; i < p.sections; ++i)
                groups += (p.section[i].rows + rows_per_group - 1) / rows_per_group;
            p.split = 1;
            while (p.split < profile.projection.split_k_max && groups * p.split < goal &&
                   p.blocks % (2 * p.split) == 0)
                p.split *= 2;
            CU(ops.configure_projection(p, m, config));
            if (m <= 9)
                require(72 * MiB + config.workspace_bytes <= rollback_offset, "projection overlaps rollback reference");
            p.workspace = scratch<float>(7, 72 * MiB, config.workspace_bytes);
        } else {
            p.workspace = scratch<float>(7);
            CU(ops.configure_projection(p, m, config));
            require(config.workspace_bytes <= scratchpad.at(7).bytes, "split-K extent");
        }
        if (raw)
            CU(ops.launch_projection(p, m, raw, g.diag, stream));
        else
            CU(ops.launch_prepared(p, m, config, stream));
    }

    void norm(float *r, const float *skip, const U16 *gain, int m, const float *diag, float *save = nullptr, int stride = -1) {
        if (stride < 0)
            stride = H;
        ops.residual_norm(r, skip, gain, diag, q8(), dx(), save, m, stride, H, stream);
    }

    void embeddings(const int *tokens, int m, float *out) {
        ops.embedding(tokens, emap, embed.p.section[0], embed.p.section[1], embed.diag, out, m, H, stream);
    }

    void attention(const Layer &l, float *raw, float *out, int m, int offset, int maxpos, bool large, bool keys_only = false) {
        Kv kv = cache(l.attention, large);
        auto q = use_replay ? scratch<Query>(7, 44 * MiB, size_t(m) * S.query_heads * sizeof(Query)) : scratch<Query>(4);
        ops.prepare_heads(raw, l.qn, l.kn, cursor(), offset, kv, q, m, attn(), stream, active_mrope_thw);
        if (!keys_only) {
            size_t bytes = large ? pdx::backend::prefill_workspace_bytes(maxpos, m, attn())
                                 : size_t(m) * S.query_heads * attention_splits(maxpos + offset + m) * sizeof(Partial);
            if (use_replay)
                require(48 * MiB + bytes <= 232 * MiB, "attention workspace overlaps tentative KV");
            else
                require(bytes <= qwen_attention_bytes, "attention workspace overlaps tentative KV");
            auto parts = use_replay ? scratch<Partial>(7, 48 * MiB, bytes) : scratch<Partial>(6, 0, bytes);
            bool mtp_flag = (l.attention == L - G);
            if (use_replay && large && coexist.enabled && m >= 192 && maxpos >= 8192)
                ops.launch_attention_sliced(kv, q, cursor(), offset, maxpos, m, mtp_flag, parts, raw, out, attn(), stream, 128,
                                            [](void *ctx) { static_cast<Runtime *>(ctx)->sync_slice(true, true); }, this);
            else
                ops.launch_attention(kv, q, cursor(), offset, maxpos, m, mtp_flag, parts, raw, out, attn(), stream);
        }
        if (large)
            ops.commit_kv(kv, cursor(), m, offset, m, RING, stream);
    }

    void layer(const Layer &l, int m, int offset, int maxpos, bool large, bool keys_only = false,
               const float *previous_ffn = nullptr, QwenTile tile = {}) {
        auto raw = layer_raw(), att = att_out(), norm_input = normalized();
        norm(res(), previous_ffn, l.norm, m, l.in.diag, l.attention < 0 ? norm_input : nullptr);
        project(l.in, m, raw);
        if (l.attention >= 0)
            attention(l, raw, att, m, offset, maxpos, large, keys_only);
        else
            recurrent(l, raw, norm_input, att, m, tile);
        if (keys_only)
            return;
        project(l.out, m, add(), att);
        norm(res(), add(), l.post, m, l.gu.diag);
        auto gu = gate_up();
        project(l.gu, m, gu);
        ops.swiglu_q8(gu, l.down.diag, q8(), dx(), m, S.intermediate, stream);
        project(l.down, m, add());
    }

    void target(int m, int maxpos, bool prefill, int layer_from = 0, int layer_to = -1, bool allow_sync = true,
                QwenTile tile = {}) {
        if (layer_to < 0)
            layer_to = L;
        if (layer_from == 0) {
            embeddings(ids(), m, res());
            for (const auto &vs : chunk_vis_slices) {
                size_t tot = size_t(vs.count) * size_t(H);
                vis_scatter_bf16_to_f32_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                    res(), vs.dev_ptr, vs.offset, vs.count, H);
            }
        }
        for (int l = layer_from; l < layer_to; l++) {
            layer(layers[l], m, 0, maxpos, prefill, false, l ? add() : nullptr, tile);
            if (allow_sync && (l + 1 < layer_to)) {
                if (prefill && (coexist.enabled || coexist.poll_interrupt)) {
                    bool sync_now = false;
                    if (coexist.enabled) {
                        if (L > 32 && m >= 256)
                            sync_now = true;
                        else
                            sync_now = (layers[l].attention >= 0) ||
                                       (l + 1 < layer_to && layers[l + 1].attention >= 0);
                    } else {
                        int stride = (L > 32) ? 2 : 4;
                        sync_now = ((l + 1) % stride == 0);
                    }
                    if (sync_now)
                        sync_slice(true, coexist.enabled);
                } else if (!prefill && coexist.enabled && ((l + 1) % 8 == 0)) {
                    sync_slice(false, true);
                }
            }
        }
        if (layer_to == L)
            norm(res(), add(), final_norm, m, nullptr, target_h());
    }

    void logits(float *hidden, int m, bool hot, bool canonical, int *result, int tentative_offset = 0) {
        if (is_gemma) {
            require(!result, "Gemma scoring expects dense logits");
            return gemma_head(hidden, m);
        }
        if (is_muse_dflash) {
            muse_logits(hidden, m, hot, canonical, result, tentative_offset);
            return;
        }
        auto g = head;
        if (hot) {
            g.p.sections = 1;
            g.p.rows = g.p.section[0].rows;
        }
        if (canonical)
            g.p.row_ids = omap;
        float *out = logit_buffer();
        project(g, m, out, hidden);
#ifdef PDX_SERVER
        if (result && config.penalties())
            sampling::adjust(out, g.p.rows, m, omap, hist(), ids(), tentative_offset, params(), stream);
        if (result && config.temperature > 0) {
            require(m == 1 && !hot, "stochastic sampling requires K=0");
            sampling::finalize_probs(out, out, g.p.rows, 1, omap, params(), sort_workspace(), sort_size,
                                     sampling::select_regime(config), stream);
            sampling::sample_from_probs(out, g.p.rows, omap, params(), &cursor()->pos, 0u, 0u, result, nullptr,
                                        sort_workspace(), sort_size, stream);
            return;
        }
#endif
        if (result) {
            int n = (g.p.rows + 1023) / 1024;
            auto tiles = best_tiles();
            ops.argmax_tiles(out, g.p.rows, canonical ? nullptr : omap, tiles, n, m, stream);
            ops.argmax_final(tiles, n, result, m, stream);
        }
    }

    void mtp(int *tokens, float *hidden, int m, int offset, int maxpos, bool large, bool only) {
        auto joined = joined_input();
        embeddings(tokens, m, res());
        norm(res(), nullptr, en, m, nullptr, joined, 2 * H);
        norm(hidden, nullptr, hn, m, nullptr, joined + H, 2 * H);
        project(fusion, m, res(), joined);
        layer(layers[L], m, offset, maxpos, large, only);
        if (!only)
            norm(res(), add(), mtp_norm, m, nullptr, draft_h());
    }

    void step_draft_range(int j0, int j1, bool hot, int maxpos) {
        if (j1 > j0)
            validate_speculative_mode(j1, hot);
        for (int j = j0; j < j1; j++) {
            mtp(ids() + j, j ? draft_h() : last(), 1, j, maxpos, false, false);
#ifdef PDX_SERVER
            if (config.temperature > 0) {
                auto reg = sampling::select_regime(config);
                int draft_rows = hot ? head.p.section[0].rows : head.p.rows;
                logits(draft_h(), 1, hot, false, nullptr, j);
                if (config.penalties())
                    sampling::adjust(logit_buffer(), draft_rows, 1, omap, hist(), ids(), j, params(), stream);
                sampling::finalize_probs(logit_buffer(), draft_probs() + size_t(j) * draft_rows, draft_rows, 1, omap,
                                         params(), sort_workspace(), sort_size, reg, stream);
                sampling::sample_from_probs(draft_probs() + size_t(j) * draft_rows, draft_rows, omap, params(),
                                            &cursor()->pos, 1u, uint32_t(j), ids() + j + 1, draft_phys() + j,
                                            sort_workspace(), sort_size, stream);
                continue;
            }
#endif
            logits(draft_h(), 1, hot, false, ids() + j + 1, j);
        }
    }

    void step_tail(int k, bool hot, int maxpos) {
        int m = k + 1;
#ifdef PDX_SERVER
        if (config.temperature > 0 && k > 0) {
            auto reg = sampling::select_regime(config);
            int draft_rows = hot ? head.p.section[0].rows : head.p.rows;
            logits(target_h(), m, false, false, nullptr);
            if (config.penalties())
                sampling::adjust(logit_buffer(), sampling::vocabulary, m, omap, hist(), ids(), 0, params(), stream);
            sampling::finalize_probs(logit_buffer(), logit_buffer(), sampling::vocabulary, m, omap, params(),
                                     sort_workspace(), sort_size, reg, stream);
            sampling::verify_stochastic(ids(), draft_phys(), draft_probs(), draft_rows, logit_buffer(), k, omap,
                                        params(), &cursor()->pos, vote(), cursor(), sort_workspace(), sort_size,
                                        stream);
            auto prev = shifted_h();
            ops.shift_hidden(last(), target_h(), prev, m, H, stream);
            mtp(ids(), prev, m, 0, maxpos, false, true);
            if (config.penalties())
                sampling::count(hist(), ids(), m, &cursor()->count, stream);
            commit(m, true);
            ops.finish_step(cursor(), vote(), target_h(), last(), ids(), H, stream);
            return;
        }
#endif
        logits(target_h(), m, false, false, top());
        ops.verify(ids(), top(), k, vote(), cursor(), stream);
        if (k) {
            auto prev = shifted_h();
            ops.shift_hidden(last(), target_h(), prev, m, H, stream);
            mtp(ids(), prev, m, 0, maxpos, false, true);
        }
#ifdef PDX_SERVER
        if (config.penalties())
            sampling::count(hist(), ids(), m, &cursor()->count, stream);
#endif
        commit(m, k != 0);
        ops.finish_step(cursor(), vote(), target_h(), last(), ids(), H, stream);
    }

#include "runner_v2.inc"
#include "muse_trace.inc"
#include "runner_muse.inc"
#include "runner_gemma.inc"

    void step(int k, bool hot, int maxpos, bool allow_sync = false) {
        check_stop();
        if (is_muse_dflash) {
            MuseVerdict mv{};
            muse_run_step(k, hot, mv);
            return;
        }
        if (is_moe_qsa) {
            Verdict v{};
            v2_run_step_eager_or_graphed(k, hot, false, v);
            return;
        }
        int m = k + 1;
        if (k > 0) {
            step_draft_range(0, k, hot, maxpos);
            if (allow_sync && coexist.enabled)
                sync_slice(false, true);
        }
        target(m, maxpos, false, 0, L, allow_sync);
        if (allow_sync && coexist.enabled)
            sync_slice(false, true);
        step_tail(k, hot, maxpos);
    }

    int graph_key(int k, bool hot, int maxpos) const {
        int key = (maxpos * 32 + k * 2 + hot);
#ifdef PDX_SERVER
        int reg_tag = (config.temperature > 0) ? (1 + int(sampling::select_regime(config))) : 0;
        key = key * 8 + int(config.penalties()) + 2 * reg_tag;
#endif
        return key;
    }

    pdx::backend::GraphExec graph(int k, bool hot, int maxpos) {
        int key = graph_key(k, hot, maxpos);
        auto it = graphs.find(key);
        if (it != graphs.end())
            return it->second;
        CU(pdx::backend::graph_begin_capture(stream));
        step(k, hot, maxpos, false);
        pdx::backend::Graph g{};
        CU(pdx::backend::graph_end_capture(stream, &g));
        int kernels = pdx::backend::graph_kernel_node_count(g);
        pdx::backend::GraphExec exec{};
        CU(pdx::backend::graph_instantiate(&exec, g));
        graph_kernels[exec] = kernels;
        CU(pdx::backend::graph_destroy(g));
        graphs.emplace(key, exec);
        return exec;
    }

    template <class Fn>
    void capture_into(SegmentedGraph &sg, Fn &&fn) {
        CU(pdx::backend::graph_begin_capture(stream));
        fn();
        pdx::backend::Graph g{};
        CU(pdx::backend::graph_end_capture(stream, &g));
        sg.total_kernels += pdx::backend::graph_kernel_node_count(g);
        pdx::backend::GraphExec exec{};
        CU(pdx::backend::graph_instantiate(&exec, g));
        CU(pdx::backend::graph_destroy(g));
        sg.segs.push_back(exec);
    }

    const SegmentedGraph &segmented_graph(int k, bool hot, int maxpos) {
        int key = graph_key(k, hot, maxpos);
        auto it = seg_graphs.find(key);
        if (it != seg_graphs.end())
            return it->second;
        SegmentedGraph sg;
        int m = k + 1;
        if (k > 3) {
            capture_into(sg, [&]() { step_draft_range(0, 3, hot, maxpos); });
            capture_into(sg, [&]() { step_draft_range(3, k, hot, maxpos); });
        } else if (k > 0) {
            capture_into(sg, [&]() { step_draft_range(0, k, hot, maxpos); });
        }
        int seg_step = (L >= 32) ? 8 : L;
        for (int lf = 0; lf < L; lf += seg_step) {
            int lt = std::min(L, lf + seg_step);
            capture_into(sg, [&]() { target(m, maxpos, false, lf, lt, false); });
        }
        capture_into(sg, [&]() { step_tail(k, hot, maxpos); });
        auto [ins, _] = seg_graphs.emplace(key, std::move(sg));
        return ins->second;
    }

    void run_segmented(const SegmentedGraph &sg) {
        for (size_t i = 0; i < sg.segs.size(); ++i) {
            CU(pdx::backend::graph_launch(sg.segs[i], stream));
            sync_slice(false, true);
        }
    }

    void pref(const int *tokens, int m, int pos, bool use_mtp, QwenTile tile = {}) {
        check_stop();
        if (is_gemma) return gemma_pref(tokens, m, pos);
        if (is_muse_dflash) {
            muse_pref(tokens, m, pos, use_mtp);
            return;
        }
        if (is_moe_qsa) {
            v2_pref(tokens, m, pos, use_mtp);
            return;
        }
        upload(ids(), tokens, m);
#ifdef PDX_SERVER
        if (config.penalties())
            sampling::count(hist(), ids(), m, nullptr, stream);
#endif
        const bool replay_fp32_ok = use_replay && (H <= 2048) && (size_t(G) * state_size * 4 <= 28 * MiB);
        coexist_carry_in = (replay_fp32_ok && (m >= 64) && (fp32_state_pos == pos)) ||
                           (!use_replay && coexist.enabled && (m >= 64) && (fp32_state_pos == pos) && (pos % 512 != 0));
        coexist_carry_out = (replay_fp32_ok && (m >= 64)) ||
                            (!use_replay && coexist.enabled && (m >= 64) && ((pos + m) % 512 != 0));
        if (tile.resume || tile.capture) {
            require(is_qwen9b && !use_replay && G == 24 && state_size * 4 == 2 * MiB &&
                    G * conv_size * 2 <= 2 * MiB && m >= QwenTile::rows && pos % QwenTile::rows == 0 &&
                    pos + m <= QwenTile::end(pos), "invalid Qwen continuation");
        }
        target(m, pos, m >= 64, 0, -1, true, tile);
        if (!use_replay || replay_fp32_ok) {
            fp32_state_pos = coexist_carry_out && !tile.capture ? (pos + m) : -1;
            coexist_carry_in = false;
            coexist_carry_out = false;
        }
        if (use_mtp) {
            auto prev = shifted_h();
            ops.shift_hidden(last(), target_h(), prev, m, H, stream);
            mtp(ids(), prev, m, 0, pos, m >= 64, true);
        }
        if (m <= 9) {
            set_count(m);
            commit(m, use_mtp);
        }
        CU(pdx::backend::memcpy_d2d_async(last(), target_h() + (m - 1) * H, H * 4, stream));
        ops.advance(cursor(), m, stream);
    }

    void set_count(int m) { ops.fixed_count(cursor(), m, stream); }

    struct VisualSpan {
        int start_pos = 0;
        int n_tokens = 0;
        int grid_h = 0;
        int grid_w = 0;
        std::vector<uint16_t> bf16;
    };

    std::vector<int32_t> host_mrope_stage;
    std::vector<uint16_t> host_vis_stage;

    void init_vision(const char *pdxv_path, const char *vision_device, bool allow_dev_mismatch, const char *self_exe) {
        if (is_gemma) {
            require(!vision_device || string(vision_device) == "same", "Gemma requires same-device embedders");
            mm.init(pdxv_path, image_sha, stream);
            has_vision = true;
            return;
        }
        vision_engine.init(pdxv_path, vision_device ? vision_device : "same", image_sha, allow_dev_mismatch, stream,
                           self_exe ? self_exe : "", inventory.pci_bdf);
        host_mrope_stage.assign(3 * 512, 0);
        host_vis_stage.assign(size_t(512) * size_t(std::max(1, H)), 0);
        has_vision = true;
    }

    void set_rope_delta(int32_t delta) {
        CU(pdx::backend::memcpy_h2d_async(reinterpret_cast<int32_t *>(cursor()) + 8, &delta, sizeof(int32_t), stream));
        h2d += sizeof(int32_t);
    }

    void prefill_multimodal(const std::vector<int> &tokens, const std::vector<VisualSpan> &spans, bool use_mtp,
                            std::vector<float> *out_logits = nullptr, int collect_last_n = 0) {
        reset();
        const int N = int(tokens.size());
        if (N == 0)
            return;
        const bool use_mrope = !is_muse_dflash && !spans.empty();
        std::vector<int32_t> t_coords, h_coords, w_coords;
        int32_t cur_pos = 0;
        if (use_mrope) {
            t_coords.resize(N);
            h_coords.resize(N);
            w_coords.resize(N);
            int i = 0;
            while (i < N) {
                const VisualSpan *hit = nullptr;
                for (const auto &sp : spans) {
                    if (sp.start_pos == i) {
                        hit = &sp;
                        break;
                    }
                }
                if (hit) {
                    const int ny = std::max(1, hit->grid_h);
                    const int nx = std::max(1, hit->grid_w);
                    for (int k = 0; k < hit->n_tokens && (i + k) < N; ++k) {
                        t_coords[i + k] = cur_pos;
                        h_coords[i + k] = cur_pos + (k / nx);
                        w_coords[i + k] = cur_pos + (k % nx);
                    }
                    cur_pos += std::max(nx, ny);
                    i += hit->n_tokens;
                } else {
                    t_coords[i] = cur_pos;
                    h_coords[i] = cur_pos;
                    w_coords[i] = cur_pos;
                    cur_pos += 1;
                    i += 1;
                }
            }
        }

        int limit = is_muse_dflash ? 64 : (coexist.enabled ? coexist.prefill_chunk : 512);
        const int eval_start = (out_logits && collect_last_n > 0) ? std::max(0, N - collect_last_n) : N;
        if (out_logits && collect_last_n > 0)
            out_logits->clear();

        uint8_t *stage_base = nullptr;
        size_t stage_cap = 0;
        if (vision_engine.has_local_arena()) {
            stage_base = vision_engine.scratch_ptr();
            stage_cap = vision_engine.scratch_bytes();
        } else if (is_muse_dflash) {
            stage_base = base + muse_tail_base_off + muse_ckpt_off;
            stage_cap = muse_ckpt_bytes;
            limit = std::min(limit, std::max(1, int(stage_cap / (size_t(H) * sizeof(uint16_t)))));
        } else {
            stage_base = reinterpret_cast<uint8_t *>(logit_buffer());
            stage_cap = 9ull * 248320 * sizeof(float);
        }
        const size_t mrope_bytes =
            use_mrope ? ((size_t(3) * size_t(limit) * sizeof(int32_t) + 255ull) & ~255ull) : 0ull;
        int32_t *mrope_stage = reinterpret_cast<int32_t *>(stage_base);
        uint16_t *vis_stage = reinterpret_cast<uint16_t *>(stage_base + mrope_bytes);

        for (int p = 0; p < N;) {
            int sub = std::min(limit, N - p);
            if (!is_muse_dflash) {
                if (sub >= 64 && sub != 64 && sub != 128 && sub != 256 && sub != 512) {
                    if (sub > 256)
                        sub = 256;
                    else if (sub > 128)
                        sub = 128;
                    else if (sub > 64)
                        sub = 64;
                } else if (sub < 64 && sub > 9) {
                    sub = 9;
                }
            }
            if (use_mrope) {
                require(mrope_bytes <= stage_cap, "vision mrope stage capacity exceeded");
                const size_t need_mrope = size_t(3) * size_t(sub);
                if (need_mrope > host_mrope_stage.size())
                    host_mrope_stage.assign(need_mrope, 0);
                std::copy(t_coords.begin() + p, t_coords.begin() + p + sub, host_mrope_stage.begin());
                std::copy(h_coords.begin() + p, h_coords.begin() + p + sub, host_mrope_stage.begin() + sub);
                std::copy(w_coords.begin() + p, w_coords.begin() + p + sub, host_mrope_stage.begin() + 2 * sub);
                CU(pdx::backend::memcpy_h2d_async(mrope_stage, host_mrope_stage.data(), need_mrope * sizeof(int32_t), stream));
                h2d += need_mrope * sizeof(int32_t);
                active_mrope_thw = mrope_stage;
            } else {
                active_mrope_thw = nullptr;
            }

            chunk_vis_slices.clear();
            size_t need_vis_elems = 0;
            struct OvSpan {
                const VisualSpan *sp;
                int lo;
                int hi;
            };
            std::vector<OvSpan> ovs;
            ovs.reserve(16);
            for (const auto &sp : spans) {
                int lo = std::max(p, sp.start_pos);
                int hi = std::min(p + sub, sp.start_pos + sp.n_tokens);
                if (lo < hi) {
                    ovs.push_back({&sp, lo, hi});
                    need_vis_elems += size_t(hi - lo) * size_t(H);
                }
            }
            if (need_vis_elems > 0) {
                require(mrope_bytes + need_vis_elems * sizeof(uint16_t) <= stage_cap,
                        "vision token stage capacity exceeded");
                if (need_vis_elems > host_vis_stage.size())
                    host_vis_stage.assign(need_vis_elems, 0);
                size_t dev_off = 0;
                for (const auto &ov : ovs) {
                    int cnt = ov.hi - ov.lo;
                    size_t src_off = size_t(ov.lo - ov.sp->start_pos) * size_t(H);
                    size_t elems = size_t(cnt) * size_t(H);
                    std::memcpy(host_vis_stage.data() + dev_off, ov.sp->bf16.data() + src_off,
                                elems * sizeof(uint16_t));
                    chunk_vis_slices.push_back({ov.lo - p, cnt, vis_stage + dev_off});
                    dev_off += elems;
                }
                vision_engine.trace.begin(pdx::vision::VisionTrace::Upload, stream);
                CU(pdx::backend::memcpy_h2d_async(vis_stage, host_vis_stage.data(),
                                                  need_vis_elems * sizeof(uint16_t), stream));
                vision_engine.trace.end(stream);
                vision_engine.trace.h2d_bytes += need_vis_elems * sizeof(uint16_t);
                h2d += need_vis_elems * sizeof(uint16_t);
            }

            pref(tokens.data() + p, sub, p, use_mtp);

            if (out_logits && collect_last_n > 0) {
                int ov_lo = std::max(p, eval_start);
                int ov_hi = p + sub;
                if (ov_lo < ov_hi) {
                    const int batch = is_muse_dflash ? 16 : (use_replay ? score_rows : 9);
                    const int mv = S.vocab_size;
                    for (int t = ov_lo - p; t < ov_hi - p;) {
                        int n = std::min(batch, (ov_hi - p) - t);
                        size_t old_sz = out_logits->size();
                        out_logits->resize(old_sz + size_t(n) * size_t(mv));
                        size_t bytes = size_t(n) * size_t(mv) * sizeof(float);
                        if (is_muse_dflash) {
                            size_t off = muse_stage_off;
                            float *l_dev = muse_ws<float>(off, size_t(n) * size_t(mv));
                            muse_logits_into(target_h() + size_t(t) * size_t(H), n, false, true, l_dev, nullptr, 0, off);
                            CU(pdx::backend::memcpy_d2h_async(out_logits->data() + old_sz, l_dev, bytes, stream));
                        } else {
                            logits(target_h() + size_t(t) * size_t(H), n, false, true, nullptr);
                            CU(pdx::backend::memcpy_d2h_async(out_logits->data() + old_sz, logit_buffer(), bytes, stream));
                        }
                        CU(pdx::backend::stream_sync(stream));
                        d2h += bytes;
                        t += n;
                    }
                }
            }
            p += sub;
        }
        active_mrope_thw = nullptr;
        chunk_vis_slices.clear();
        if (use_mrope)
            set_rope_delta(cur_pos - N);
        CU(pdx::backend::stream_sync(stream));
    }

    void prefill_multimodal_range(const int *tokens, int start_pos, int end_pos, int root_pos,
                                  std::span<const VisualSpan> spans, bool use_mtp,
                                  server::PrefillProgressFn progress_cb = nullptr, void *progress_ctx = nullptr,
                                  bool poll_interrupt = false) {
        if (start_pos >= end_pos)
            return;
        const bool use_mrope = !is_muse_dflash && !spans.empty();
        std::vector<int32_t> t_coords, h_coords, w_coords;
        int32_t cur_pos = 0;
        if (use_mrope) {
            t_coords.resize(end_pos);
            h_coords.resize(end_pos);
            w_coords.resize(end_pos);
            int i = 0;
            while (i < end_pos) {
                const VisualSpan *hit = nullptr;
                for (const auto &sp : spans) {
                    if (sp.start_pos == i) {
                        hit = &sp;
                        break;
                    }
                }
                if (hit) {
                    const int ny = std::max(1, hit->grid_h);
                    const int nx = std::max(1, hit->grid_w);
                    for (int k = 0; k < hit->n_tokens && (i + k) < end_pos; ++k) {
                        t_coords[i + k] = cur_pos;
                        h_coords[i + k] = cur_pos + (k / nx);
                        w_coords[i + k] = cur_pos + (k % nx);
                    }
                    cur_pos += std::max(nx, ny);
                    i += hit->n_tokens;
                } else {
                    t_coords[i] = cur_pos;
                    h_coords[i] = cur_pos;
                    w_coords[i] = cur_pos;
                    cur_pos += 1;
                    i += 1;
                }
            }
        }

        int limit = is_muse_dflash ? 64 : (coexist.enabled ? coexist.prefill_chunk : 512);
        uint8_t *stage_base = nullptr;
        size_t stage_cap = 0;
        if (vision_engine.has_local_arena()) {
            stage_base = vision_engine.scratch_ptr();
            stage_cap = vision_engine.scratch_bytes();
        } else if (is_muse_dflash) {
            stage_base = base + muse_tail_base_off + muse_ckpt_off;
            stage_cap = muse_ckpt_bytes;
            limit = std::min(limit, std::max(1, int(stage_cap / (size_t(H) * sizeof(uint16_t)))));
        } else {
            stage_base = reinterpret_cast<uint8_t *>(logit_buffer());
            stage_cap = 9ull * 248320 * sizeof(float);
        }
        const size_t mrope_bytes =
            use_mrope ? ((size_t(3) * size_t(limit) * sizeof(int32_t) + 255ull) & ~255ull) : 0ull;
        int32_t *mrope_stage = reinterpret_cast<int32_t *>(stage_base);
        uint16_t *vis_stage = reinterpret_cast<uint16_t *>(stage_base + mrope_bytes);
        struct MropeCleanup {
            Runtime &rt;
            ~MropeCleanup() {
                rt.active_mrope_thw = nullptr;
                rt.chunk_vis_slices.clear();
            }
        } cleanup_guard{*this};

        for (int p = start_pos; p < end_pos;) {
            if (poll_interrupt)
                require(!server::interrupted(), "request interrupted");
            int sub = std::min(limit, end_pos - p);
            if (!is_muse_dflash) {
                if (!coexist.enabled && sub > 64 && sub != 64 && sub != 128 && sub != 256 && sub != 512)
                    sub = std::min(64, sub);
                if (sub >= 64 && sub != 64 && sub != 128 && sub != 256 && sub != 512) {
                    if (sub > 256)
                        sub = 256;
                    else if (sub > 128)
                        sub = 128;
                    else if (sub > 64)
                        sub = 64;
                }
            }
            if (sub < 64 && sub > 9) {
                sub = 9;
            }
            if (use_mrope) {
                require(mrope_bytes <= stage_cap, "vision mrope stage capacity exceeded");
                const size_t need_mrope = size_t(3) * size_t(sub);
                if (need_mrope > host_mrope_stage.size())
                    host_mrope_stage.assign(need_mrope, 0);
                std::copy(t_coords.begin() + p, t_coords.begin() + p + sub, host_mrope_stage.begin());
                std::copy(h_coords.begin() + p, h_coords.begin() + p + sub, host_mrope_stage.begin() + sub);
                std::copy(w_coords.begin() + p, w_coords.begin() + p + sub, host_mrope_stage.begin() + 2 * sub);
                CU(pdx::backend::memcpy_h2d_async(mrope_stage, host_mrope_stage.data(), need_mrope * sizeof(int32_t), stream));
                h2d += need_mrope * sizeof(int32_t);
                active_mrope_thw = mrope_stage;
            } else {
                active_mrope_thw = nullptr;
            }

            chunk_vis_slices.clear();
            size_t need_vis_elems = 0;
            struct OvSpan {
                const VisualSpan *sp;
                int lo;
                int hi;
            };
            std::vector<OvSpan> ovs;
            ovs.reserve(16);
            for (const auto &sp : spans) {
                if (sp.bf16.empty())
                    continue;
                int lo = std::max(p, sp.start_pos);
                int hi = std::min(p + sub, sp.start_pos + sp.n_tokens);
                if (lo < hi) {
                    ovs.push_back({&sp, lo, hi});
                    need_vis_elems += size_t(hi - lo) * size_t(H);
                }
            }
            if (need_vis_elems > 0) {
                require(mrope_bytes + need_vis_elems * sizeof(uint16_t) <= stage_cap,
                        "vision token stage capacity exceeded");
                if (need_vis_elems > host_vis_stage.size())
                    host_vis_stage.assign(need_vis_elems, 0);
                size_t dev_off = 0;
                for (const auto &ov : ovs) {
                    int cnt = ov.hi - ov.lo;
                    size_t src_off = size_t(ov.lo - ov.sp->start_pos) * size_t(H);
                    size_t elems = size_t(cnt) * size_t(H);
                    std::memcpy(host_vis_stage.data() + dev_off, ov.sp->bf16.data() + src_off,
                                elems * sizeof(uint16_t));
                    chunk_vis_slices.push_back({ov.lo - p, cnt, vis_stage + dev_off});
                    dev_off += elems;
                }
                vision_engine.trace.begin(pdx::vision::VisionTrace::Upload, stream);
                CU(pdx::backend::memcpy_h2d_async(vis_stage, host_vis_stage.data(),
                                                  need_vis_elems * sizeof(uint16_t), stream));
                vision_engine.trace.end(stream);
                vision_engine.trace.h2d_bytes += need_vis_elems * sizeof(uint16_t);
                h2d += need_vis_elems * sizeof(uint16_t);
            }

            pref(tokens + p, sub, p, use_mtp);
            p += sub;
            if (progress_cb)
                progress_cb(progress_ctx, p, sub, root_pos);
            sync_slice(true, coexist.enabled);
        }
        active_mrope_thw = nullptr;
        chunk_vis_slices.clear();
        if (use_mrope && end_pos == root_pos)
            set_rope_delta(cur_pos - root_pos);
    }
};

constexpr int vocab = 248320;

std::vector<Row> panel(const string &path, int expected_vocab = vocab) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    char magic[8];
    int sizes[3];
    in.read(magic, 8);
    in.read(reinterpret_cast<char *>(sizes), 12);
    require(!memcmp(magic, "PDXPAN01", 8) && sizes[0] == 64 && sizes[1] == 256 && sizes[2] == expected_vocab, "panel header");
    std::vector<Row> rows(64);
    for (auto &r : rows) {
        int n;
        in.read(reinterpret_cast<char *>(&n), 4);
        require(n > 256 && n <= 8192, "panel row length");
        r.ids.resize(n);
        r.targets.resize(256);
        in.read(reinterpret_cast<char *>(r.ids.data()), 4 * n);
        in.read(reinterpret_cast<char *>(r.targets.data()), 1024);
        for (int id : r.ids)
            require(id >= 0 && id < expected_vocab, "invalid token");
        for (int p : r.targets)
            require(p >= 1 && p < n, "invalid target");
        require(std::is_sorted(r.targets.begin(), r.targets.end()), "unordered targets");
    }
    return rows;
}

int chunk(int n, int limit) { return n >= 64 ? std::min(limit, n) : std::min(9, n); }

void fill(Runtime &r, const Tokens &tokens, int end, bool mtp) {
    int limit = r.coexist.enabled ? r.coexist.prefill_chunk : 512;
    r.coexist.last_sync = Clock::now();
    int p = 0;
    auto submit = [&](int m) {
        bool chunk_mtp = mtp && (!r.is_muse_dflash || (p + m > end - muse::kSwaWindow));
        r.pref(tokens.data() + p, m, p, chunk_mtp);
        if (r.coexist.enabled || r.coexist.poll_interrupt)
            r.sync_slice(true, r.coexist.enabled);
        else if (r.is_muse_dflash && (((p + m) & 2047) == 0))
            CU(pdx::backend::stream_sync(r.stream));
        p += m;
    };
    if (r.is_qwen9b) {
        CanonicalPrefill input(limit);
        input.append(end, submit);
        input.flush(submit);
    } else {
        while (p < end)
            submit(chunk(end - p, limit));
    }
    CU(pdx::backend::stream_sync(r.stream));
}

void score(Runtime &r, const std::vector<Row> &rows, const char *out, int from, int until) {
    const int mv = r.S.vocab_size;
    std::ofstream f(out, std::ios::binary | (from ? std::ios::app : std::ios::trunc));
    f.exceptions(std::ios::failbit | std::ios::badbit);
    require(!from || std::filesystem::file_size(out) == size_t(from) * 256 * mv * 4, "invalid score resume");
    const int batch = r.is_muse_dflash ? 16 : (r.use_replay ? Runtime::score_rows : 9);
    std::vector<float> fallback_buf;
    if (!r.use_replay || r.is_muse_dflash)
        fallback_buf.resize(size_t(batch) * mv);
    auto &buf = (r.use_replay && !r.is_muse_dflash) ? r.score_buffer : fallback_buf;
    for (int i = from; i < until; i++) {
        const auto &row = rows.at(i);
        r.reset();
        int next = 0;
        for (int p = 0; p < row.targets.back();) {
            int limit = r.is_muse_dflash ? 64 : (r.coexist.enabled ? r.coexist.prefill_chunk : 512);
            int m = chunk(row.targets.back() - p, limit);
            r.pref(row.ids.data() + p, m, p, false);
            while (next < 256 && row.targets[next] - 1 < p + m) {
                check_stop();
                int t = row.targets[next] - 1 - p, n = 1;
                while (n < batch && next + n < 256 && row.targets[next + n] == row.targets[next] + n && t + n < m)
                    n++;
                size_t bytes = size_t(n) * mv * 4;
                if (r.is_muse_dflash) {
                    size_t off = r.muse_stage_off;
                    float *l_dev = r.muse_ws<float>(off, size_t(n) * mv);
                    r.muse_logits_into(r.target_h() + size_t(t) * r.H, n, false, true, l_dev, nullptr, 0, off);
                    CU(pdx::backend::memcpy_d2h_async(buf.data(), l_dev, bytes, r.stream));
                } else {
                    r.logits(r.target_h() + t * r.H, n, false, true, nullptr);
                    CU(pdx::backend::memcpy_d2h_async(buf.data(), r.logit_buffer(), bytes, r.stream));
                }
                CU(pdx::backend::stream_sync(r.stream));
                f.write(reinterpret_cast<char *>(buf.data()), bytes);
                next += n;
            }
            p += m;
        }
        require(next == 256, "missing panel positions");
        f.flush();
        if (r.is_gemma)
            panel_cooldown(std::getenv("PDX_PANEL_HOTSPOT"));
        std::cerr << "sealed row " << i + 1 << "\n";
    }
}

Tokens generate(Runtime &r, const Tokens &prompt, int length, int k, bool hot, bool graphs, bool prepared, Clock::time_point *first_token) {
    const bool adaptive = r.is_gemma && k == -1;
    const bool v2_adaptive = r.is_moe_qsa && k == -2;
    const int eff_max_k = std::min(r.spec_max_k, r.is_muse_dflash ? 15 : 8);
    r.validate_speculative_mode(adaptive ? 4 : (v2_adaptive ? eff_max_k : k), hot);
    const int max_k = r.is_muse_dflash ? 15 : 8;
    require(!prompt.empty() && length > 0 && (adaptive || v2_adaptive || k >= 0) && k <= max_k, "invalid generation shape");
    int pos = prompt.size() - 1;
    if (r.is_qwen9b)
        require(length <= r.context_limit() - pos, "Qwen3.5-9B context exhausted");
    r.coexist.reset_metrics();
    if (!prepared) {
        r.reset();
        fill(r, prompt, pos, v2_adaptive ? (eff_max_k > 0) : (k > 0));
        r.fp32_state_pos = -1;
        r.upload(r.ids(), prompt.data() + pos, 1);
        CU(pdx::backend::stream_sync(r.stream));
    }
    if (v2_adaptive && graphs)
        r.v2_precapture_adaptive_graphs(eff_max_k, hot);
    require(int64_t(pos) + length + 16 <= INT_MAX, "absolute position overflow");
    int bound = std::min(r.RING + KEY_SEG, pos + length + 9);
    const Runtime::SegmentedGraph *seg = nullptr;
    pdx::backend::GraphExec exec = nullptr;
    int kernel_nodes = 0;
    pdx::server::Traffic traffic_before{};
    size_t expected_v2_h2d = 0, expected_v2_d2h = 0;
    if (r.is_gemma) {
        graphs = false;
        hot = false; // Gemma drafts against its full canonical vocabulary.
        require(length <= r.RING - pos, "Gemma context exhausted");
    }
    if (r.is_moe_qsa || r.is_muse_dflash || r.is_gemma) {
        traffic_before = pdx::server::traffic();
    } else if (r.use_replay) {
        graphs = graphs && !r.coexist.enabled && k == 0 && attention_splits(bound) == attention_splits(r.RING + KEY_SEG);
#ifdef PDX_SERVER
        graphs = graphs && !r.config.penalties() && r.config.temperature == 0;
#endif
        exec = graphs ? r.fixed_greedy : nullptr;
        if (exec)
            kernel_nodes = r.graph_kernels.at(exec);
        traffic_before = pdx::server::traffic();
    } else {
        if (graphs && r.coexist.enabled) {
            seg = &r.segmented_graph(k, hot, bound);
            kernel_nodes = seg->total_kernels;
        } else if (graphs) {
            exec = r.graph(k, hot, bound);
            kernel_nodes = r.graph_kernels.at(exec);
        }
    }
    AdaptiveSpecController v2_ctrl;
    if (v2_adaptive)
        v2_ctrl.reset(eff_max_k);
    r.h2d = r.d2h = 0;
    Tokens tokens;
    int steps = 0, total = 0;
    bool profile_roi = std::getenv("P3_PROFILE") != nullptr;
    if (profile_roi)
        pdx::backend::profiler_start();
    auto wall_start = std::chrono::system_clock::now();
    auto begin = Clock::now();
    r.coexist.last_sync = begin;
    while (int(tokens.size()) < length) {
        check_stop();
        if (r.is_muse_dflash) {
            MuseVerdict mv{};
            bool cur_hot = (k != 0) && hot;
            r.muse_run_step(k, cur_hot, mv);
            if (r.coexist.enabled) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.coexist.last_sync).count();
                r.coexist.max_decode_slice_ms = std::max(r.coexist.max_decode_slice_ms, ms);
                r.coexist.max_slice_ms = std::max(r.coexist.max_slice_ms, ms);
            }
            r.coexist.last_sync = Clock::now();
            if (first_token && steps == 0) *first_token = Clock::now();
            for (int j = 0; j < mv.count && int(tokens.size()) < length; j++)
                tokens.push_back(mv.ids[j]);
            total += mv.count;
            steps++;
            continue;
        }
        Verdict v{};
        if (r.is_gemma) {
            r.gemma_run_step(adaptive ? gemma::cursor_depth(r.gemma_pos) : k, v);
            expected_v2_d2h += sizeof(v);
        } else if (r.is_moe_qsa) {
            int req_k = v2_adaptive ? v2_ctrl.current_k() : k;
            int cur_k = (steps == 0 && pos == 0 && req_k > 0) ? 0 : req_k;
            bool cur_hot = (cur_k != 0) && hot;
            bool keep_mtp_live = (v2_adaptive && eff_max_k > 0) || (req_k > 0);
            double step_sec = 0.0;
            r.v2_run_step_eager_or_graphed(cur_k, cur_hot, graphs, v, v2_adaptive ? &step_sec : nullptr, keep_mtp_live);
            if (v2_adaptive && cur_k == req_k)
                v2_ctrl.observe_and_select(cur_k, v.count, step_sec);
            if (r.coexist.enabled) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.coexist.last_sync).count();
                r.coexist.max_decode_slice_ms = std::max(r.coexist.max_decode_slice_ms, ms);
                r.coexist.max_slice_ms = std::max(r.coexist.max_slice_ms, ms);
            }
            r.coexist.last_sync = Clock::now();
            if (r.pdxe.active) {
                expected_v2_h2d += size_t(cur_k + 1) * 4096ull;
                expected_v2_d2h += size_t(cur_k) * 4ull;
            }
            expected_v2_d2h += sizeof(v);
            require(v.count >= 1 && v.count <= cur_k + 1, "invalid verifier receipt");
        } else {
            if (seg)
                r.run_segmented(*seg);
            else if (exec)
                CU(pdx::backend::graph_launch(exec, r.stream));
            else
                r.step(k, hot, bound, r.coexist.enabled);
            CU(pdx::backend::memcpy_d2h_async(&v, r.vote(), sizeof(v), r.stream));
            CU(pdx::backend::stream_sync(r.stream));
            if (r.coexist.enabled && !seg) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.coexist.last_sync).count();
                r.coexist.max_decode_slice_ms = std::max(r.coexist.max_decode_slice_ms, ms);
                r.coexist.max_slice_ms = std::max(r.coexist.max_slice_ms, ms);
            }
            r.coexist.last_sync = Clock::now();
            r.d2h += sizeof(v);
            require(v.count >= 1 && v.count <= k + 1, "invalid verifier receipt");
        }
        if (first_token && steps == 0) *first_token = Clock::now();
        for (int j = 0; j < v.count && int(tokens.size()) < length; j++)
            tokens.push_back(v.ids[j]);
        total += v.count;
        steps++;
    }
    double sec = std::chrono::duration<double>(Clock::now() - begin).count();
    if (r.is_muse_dflash) {
        auto traffic_after = pdx::server::traffic();
        require(traffic_after.h2d - traffic_before.h2d == 0, "unexpected Muse timed H2D copy");
    } else if ((r.is_moe_qsa || r.is_gemma) && r.v2_qsa_topk_path.empty()) {
        auto traffic_after = pdx::server::traffic();
        require(traffic_after.h2d - traffic_before.h2d == expected_v2_h2d &&
                    traffic_after.d2h - traffic_before.d2h == expected_v2_d2h,
                "timed PDX2 copy count mismatch");
    } else if (r.use_replay) {
        auto traffic_after = pdx::server::traffic();
        require(traffic_after.h2d - traffic_before.h2d == 0 &&
                    traffic_after.d2h - traffic_before.d2h == sizeof(Verdict) * steps,
                "timed HIP copy count mismatch");
    }
    if (profile_roi)
        pdx::backend::profiler_stop();
    auto unix_us = std::chrono::duration_cast<std::chrono::microseconds>(wall_start.time_since_epoch()).count();
    std::cout << "{\"pos\":" << pos << ",\"unix_us\":" << unix_us
              << ",\"kernel_nodes_per_step\":" << kernel_nodes
              << ",\"k\":" << (v2_adaptive ? v2_ctrl.settled_k() : k) << ",\"hot\":" << int(hot) << ",\"graph\":" << int(graphs)
              << ",\"steps\":" << steps << ",\"seconds\":" << sec
              << ",\"drafts_accepted\":" << total - steps << ",\"timed_h2d\":" << r.h2d
              << ",\"timed_d2h\":" << r.d2h;
    if (v2_adaptive) {
        std::cout << ",\"spec_mode\":\"adaptive\",\"spec_max_k\":" << eff_max_k
                  << ",\"mode_switches\":" << v2_ctrl.switches << ",\"depth_hist\":[";
        for (int di = 0; di <= 8; ++di)
            std::cout << (di ? "," : "") << v2_ctrl.depth_hist[di];
        std::cout << "]";
    }
    if (r.coexist.enabled)
        std::cout << ",\"max_slice_ms\":" << r.coexist.max_slice_ms
                  << ",\"max_prefill_slice_ms\":" << r.coexist.max_prefill_slice_ms
                  << ",\"max_decode_slice_ms\":" << r.coexist.max_decode_slice_ms;
    std::cout << ",\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); i++)
        std::cout << (i ? "," : "") << tokens[i];
    std::cout << "]}\n" << std::flush;
    return tokens;
}

Prefix::Prefix(Runtime &runtime, int pos, bool full_backup)
    : r(runtime), position(pos), full_bench_backup(full_backup) {
    if (r.is_muse_dflash && full_bench_backup) {
        constexpr size_t kMuseExtSlots = 2048 - 16;
        size_t ext_bytes = size_t(r.L) * kMuseExtSlots * 2 * sizeof(muse::MuseKvRow2) +
                           size_t(muse::kDflashLayers) * kMuseExtSlots * 2 * sizeof(muse::MuseKvRow8);
#ifdef PDX_SERVER
        ext_bytes += size_t(r.S.vocab_size) * sizeof(int);
#endif
        muse_ext_host.assign(ext_bytes, 0);
    }
    copy(true);
}

bool Prefix::can_restore(int current) const {
    if (r.is_gemma)
        return current >= position && current <= r.RING &&
               (current - position <= Runtime::gemma_backup_rows || current <= gemma_attn::kWindow);
    if (r.is_moe_qsa)
        return current >= position &&
               (current - position <= 144 || (current <= r.RING && current <= r.v2_mtp_ring));
    // The checkpoint holds the first 16 overwritten rows only. Older
    // slots survive in place until their own ring wraps.
    return current - position <= 16 ||
           (current <= r.RING && (!r.is_muse_dflash || current <= muse::kSwaWindow));
}

void Prefix::copy_muse(bool save) {
    size_t at = r.muse_ckpt_off;
    auto transfer = [&](void *live, size_t n) {
        void *saved_ptr = r.base + r.muse_tail_base_off + at;
        require(at + n <= r.muse_ckpt_off + r.muse_ckpt_bytes, "Muse checkpoint overflow");
        CU(pdx::backend::memcpy_d2d_async(save ? saved_ptr : live, save ? live : saved_ptr, n, r.stream));
        at += n;
    };
    if (save) {
        saved_df_synced = r.muse_df_ctx_synced;
        saved_last_tok = r.host_last_tok;
    } else {
        r.muse_df_ctx_synced = saved_df_synced;
        r.host_last_tok = saved_last_tok;
    }
    transfer(r.v2_cursor, 64);
    transfer(r.v2_ids, 64);
    for (int l = 0; l < r.L; ++l) {
        const auto &st = r.muse_attn_host[l];
        for (int j = 0; j < 16; ++j) {
            int slot = (position + j) % st.ring_cap;
            transfer(st.kv_ring_k + slot, sizeof(muse::MuseKvRow2));
            transfer(st.kv_ring_v + slot, sizeof(muse::MuseKvRow2));
        }
    }
    for (int il = 0; il < muse::kDflashLayers; ++il) {
        const auto &df = r.muse_df_host[il];
        for (int j = 0; j < 16; ++j) {
            int slot = (position + j) % muse::kSwaWindow;
            transfer(df.kv_ring_k + slot, sizeof(muse::MuseKvRow8));
            transfer(df.kv_ring_v + slot, sizeof(muse::MuseKvRow8));
        }
    }
    if (full_bench_backup) {
        size_t h_off = 0;
        auto transfer_host = [&](void *live, size_t n) {
            require(h_off + n <= muse_ext_host.size(), "Muse host checkpoint overflow");
            if (save)
                CU(pdx::backend::memcpy_d2h_async(muse_ext_host.data() + h_off, live, n, r.stream));
            else
                CU(pdx::backend::memcpy_h2d_async(live, muse_ext_host.data() + h_off, n, r.stream));
            h_off += n;
        };
        for (int l = 0; l < r.L; ++l) {
            const auto &st = r.muse_attn_host[l];
            for (int j = 16; j < 2048; ++j) {
                int slot = (position + j) % st.ring_cap;
                transfer_host(st.kv_ring_k + slot, sizeof(muse::MuseKvRow2));
                transfer_host(st.kv_ring_v + slot, sizeof(muse::MuseKvRow2));
            }
        }
        for (int il = 0; il < muse::kDflashLayers; ++il) {
            const auto &df = r.muse_df_host[il];
            for (int j = 16; j < 2048; ++j) {
                int slot = (position + j) % muse::kSwaWindow;
                transfer_host(df.kv_ring_k + slot, sizeof(muse::MuseKvRow8));
                transfer_host(df.kv_ring_v + slot, sizeof(muse::MuseKvRow8));
            }
        }
#ifdef PDX_SERVER
        transfer_host(r.v2_hist_ptr, size_t(r.S.vocab_size) * sizeof(int));
#endif
    }
    CU(pdx::backend::stream_sync(r.stream));
}

void Prefix::copy_v2(bool save) {
    size_t at = r.v2_ckpt_off;
    auto transfer = [&](void *live, size_t n) {
        void *saved_ptr = r.scratch<uint8_t>(0, at, n);
        require(at + n <= r.v2_ckpt_off + r.v2_ckpt_bytes, "PDX2 checkpoint overflow");
        CU(pdx::backend::memcpy_d2d_async(save ? saved_ptr : live, save ? live : saved_ptr, n, r.stream));
        at += n;
    };
    for (int g = 0; g < r.G; ++g) {
        transfer(r.v2_gdn_host[g].state, r.state_size * 4);
        transfer(r.v2_gdn_host[g].conv_hist, r.conv_size * 4);
    }
    transfer(r.v2_ple_conv_hist, 9ull * 4 * r.H * 4);
    transfer(r.v2_last_hc, 4ull * r.H * 2);
    transfer(r.v2_draft_hc, 4ull * r.H * 2);
    transfer(r.v2_cursor, 64);
    transfer(r.v2_ids, 64);

    const int n_qsa_tot = (r.L - r.G) + 1;
    const size_t kp_eb = r.v2_kpool_bf16 ? 2 : 4;
    const size_t kv_rb = pdx::qsa_kv_row_bytes(r.v2_kv_bits);
    for (int l = 0; l < n_qsa_tot; ++l) {
        const auto &qs = r.v2_qsa_host[l];
        const int l_ring = qs.ring_cap;
        const int l_pool_cap = (l_ring + 3) / 4;
        transfer(qs.k_raw_ring, 16 * 128 * 4);
        int p_l = position - (l == n_qsa_tot - 1 ? 1 : 0);
        if (p_l < 0)
            p_l = 0;
        uint8_t *rk = static_cast<uint8_t *>(qs.kv_ring_k);
        uint8_t *rv = static_cast<uint8_t *>(qs.kv_ring_v);
        for (int j = 0; j < 16; ++j) {
            int slot = j % l_ring;
            transfer(rk + size_t(slot) * kv_rb, kv_rb);
            transfer(rv + size_t(slot) * kv_rb, kv_rb);
        }
        for (int j = 0; j < 144; ++j) {
            int slot = (p_l + j) % l_ring;
            transfer(rk + size_t(slot) * kv_rb, kv_rb);
            transfer(rv + size_t(slot) * kv_rb, kv_rb);
        }
        uint8_t *kp_base = static_cast<uint8_t *>(qs.k_pool);
        for (int db = 0; db < 8; ++db)
            transfer(kp_base + size_t(db % l_pool_cap) * 128 * kp_eb, 128 * kp_eb);
        int b0 = p_l >> 2;
        for (int db = 0; db < 40; ++db)
            transfer(kp_base + size_t((b0 + db) % l_pool_cap) * 128 * kp_eb, 128 * kp_eb);
    }
    CU(pdx::backend::stream_sync(r.stream));
}

void Prefix::copy(bool save) {
    if (save) {
        saved_prev1 = r.host_prev1;
        saved_prev2 = r.host_prev2;
        saved_last_tok = r.host_last_tok;
    } else {
        r.host_prev1 = saved_prev1;
        r.host_prev2 = saved_prev2;
        r.host_last_tok = saved_last_tok;
    }
    if (r.is_gemma) {
        require(save || can_restore(r.gemma_pos), "expired Gemma SWA checkpoint");
        r.gemma_checkpoint(position, save);
        return;
    }
    if (r.is_muse_dflash) {
        copy_muse(save);
        return;
    }
    if (r.is_moe_qsa) {
        copy_v2(save);
        return;
    }
    if (!save)
        r.fp32_state_pos = -1;
    if (r.use_replay) {
        size_t at = 0;
        auto transfer = [&](void *ptr, void *saved, size_t n) {
            CU(pdx::backend::memcpy_d2d_async(save ? saved : ptr, save ? ptr : saved, n, r.stream));
        };
        for (int i : {1, 2}) {
            const size_t n = r.hybrid_state.at(i).bytes;
            transfer(r.hybrid<uint8_t>(i), r.scratch<uint8_t>(0, at, n), n);
            at += n;
        }
        require(at == r.scratchpad.at(0).bytes, "checkpoint extent");
        at = 32 * Runtime::MiB;
        auto keep = [&](void *ptr, size_t n) {
            transfer(ptr, r.scratch<uint8_t>(6, at, n), n);
            at += n;
        };
        keep(r.cursor(), 4096);
        keep(r.last(), r.H * 4);
        const size_t rb = r.kv_row_bytes();
        for (int l = 0; l < r.L - r.G + 1; l++) {
            Kv kv = r.cache(l, false);
            for (int j = 0; j < 9; ++j) {
                keep(kv.raw_ptr(kv.k, size_t(j)), rb);
                keep(kv.raw_ptr(kv.v, size_t(j)), rb);
                keep(kv.raw_ptr(kv.k, size_t((position + j) % r.RING)), rb);
                keep(kv.raw_ptr(kv.v, size_t((position + j) % r.RING)), rb);
            }
        }
    } else {
        auto move = [&](void *p, size_t offset, size_t bytes) {
            auto tmp = r.scratch<uint8_t>(5, offset, bytes);
            CU(pdx::backend::memcpy_d2d_async(save ? tmp : p, save ? p : tmp, bytes, r.stream));
        };
        move(r.hybrid<U16>(1), 64 << 20, size_t(r.G) * r.state_size * 2);
        move(r.hybrid<U16>(2), 88 << 20, size_t(r.G) * r.conv_size * 2);
        move(r.last(), 90 << 20, 16384);
        move(r.cursor(), (90 << 20) + 16384, 4096);
        // The warm checkpoint can rewind up to 16 writes across a wrap.
        // Keep the ring head and the overwritten rows disjoint in scratch.
        constexpr int saved_rows = 16;
        static_assert(9 * 2 * saved_rows * sizeof(KvRow) <= (1 << 20));
        for (int l = 0; l < 9; l++) {
            Kv kv = r.cache(l, false);
            const size_t base = l * 2 * saved_rows;
            move(kv.k, (91 << 20) + base * sizeof(KvRow), saved_rows * sizeof(KvRow));
            move(kv.v, (91 << 20) + (base + saved_rows) * sizeof(KvRow), saved_rows * sizeof(KvRow));
            for (int j = 0; j < saved_rows; j++) {
                int at = (position + j) % r.RING;
                move(kv.k + at, (92 << 20) + (base + 2 * j) * sizeof(KvRow), sizeof(KvRow));
                move(kv.v + at, (92 << 20) + (base + 2 * j + 1) * sizeof(KvRow), sizeof(KvRow));
            }
        }
    }
    if (!save)
        r.fp32_state_pos = -1;
    CU(pdx::backend::stream_sync(r.stream));
}

void suite(Runtime &r, const Tokens &prompt, int wanted) {
    int pos = prompt.size() - 1;
    r.reset();
    fill(r, prompt, pos, true);
    r.upload(r.ids(), prompt.data() + pos, 1);
    Prefix snapshot(r, pos);
    for (int k : {0, 1, 2, 4, 6, 8})
        for (int hot = 0; hot <= int(k != 0); hot++) {
            snapshot.copy(false);
            generate(r, prompt, wanted, k, hot, true, true);
        }
}

void check_rollback_v2(Runtime &r, const Tokens &tokens, int pos) {
    require(pos >= 0 && pos < int(tokens.size()) && pos <= r.RING + KEY_SEG, "invalid PDX2 rollback prefix");
    r.reset();
    fill(r, tokens, pos, false);
    r.upload(r.ids(), tokens.data() + pos, 1);
    CU(pdx::backend::stream_sync(r.stream));
    Prefix snapshot(r, pos);

    int roots[10] = {tokens[pos]};
    for (int j = 0; j < 9; ++j) {
        Verdict v{};
        r.v2_run_step_eager_or_graphed(0, false, true, v);
        require(v.count == 1, "PDX2 greedy count");
        roots[j + 1] = v.ids[0];
    }

    const size_t ref_bytes = r.v2_ckpt_bytes;
    std::vector<uint8_t> expected_host(ref_bytes);
    const int n_qsa_tot = (r.L - r.G) + 1;
    const int pool_cap = r.RING / 4;

    auto pack_state_to_host = [&](std::vector<uint8_t> &dst) -> size_t {
        size_t at = 0;
        auto pull = [&](const void *src, size_t n) {
            CU(pdx::backend::memcpy_d2h_async(dst.data() + at, src, n, r.stream));
            at += n;
        };
        for (int g = 0; g < r.G; ++g) {
            pull(r.v2_gdn_host[g].state, r.state_size * 4);
            pull(r.v2_gdn_host[g].conv_hist, r.conv_size * 4);
        }
        pull(r.v2_ple_conv_hist, 9ull * 4 * r.H * 4);
        pull(r.v2_last_hc, 4ull * r.H * 2);
        const size_t kv_rb = pdx::qsa_kv_row_bytes(r.v2_kv_bits);
        for (int l = 0; l < n_qsa_tot - 1; ++l) {
            const auto &qs = r.v2_qsa_host[l];
            pull(qs.k_raw_ring, 16 * 128 * 4);
            const uint8_t *rk = static_cast<const uint8_t *>(qs.kv_ring_k);
            const uint8_t *rv = static_cast<const uint8_t *>(qs.kv_ring_v);
            for (int j = 0; j < 9; ++j) {
                int slot = (pos + j) % r.RING;
                pull(rk + size_t(slot) * kv_rb, kv_rb);
                pull(rv + size_t(slot) * kv_rb, kv_rb);
            }
            int b0 = pos >> 2;
            const size_t kp_eb = r.v2_kpool_bf16 ? 2 : 4;
            const uint8_t *kp_base = static_cast<const uint8_t *>(qs.k_pool);
            for (int db = 0; db < 4; ++db)
                pull(kp_base + size_t((b0 + db) % pool_cap) * 128 * kp_eb, 128 * kp_eb);
        }
        CU(pdx::backend::stream_sync(r.stream));
        return at;
    };

    std::vector<uint8_t> actual_host(ref_bytes);
    for (int count = 1; count <= 9; ++count) {
        snapshot.copy(false);
        for (int j = 0; j < count; ++j) {
            Verdict v{};
            r.v2_run_step_eager_or_graphed(0, false, true, v);
        }
        size_t state_end = size_t(r.G) * r.state_size * 4;
        size_t conv_end = state_end + size_t(r.G) * r.conv_size * 4;
        size_t ple_end = conv_end + 9ull * 4 * r.H * 4;
        size_t hc_end = ple_end + 4ull * r.H * 2;
        size_t tot_bytes = pack_state_to_host(expected_host);

        snapshot.copy(false);
        int proposed[9];
        std::copy(roots, roots + 9, proposed);
        for (int j = count; j < 9; ++j)
            proposed[j] = (roots[j] + 71 + j) % vocab;
        r.upload(r.ids(), proposed, 9);
        r.v2_overlap_pdxe(proposed, 9);
        r.v2_target(9, -1, false, 0, r.L, false, true);
        r.logits(r.v2_target_h, 9, false, false, r.v2_top);
        r.ops.verify(r.v2_ids, r.v2_top, 8, r.v2_vote, r.v2_cursor, r.stream);
        r.v2_commit(9, false);
        v2::v2_finish_step_hc_k<<<1, 256, 0, r.stream>>>(r.v2_cursor, r.v2_vote, r.v2_res_hc, r.v2_last_hc, r.v2_ids, 4 * r.H);

        pack_state_to_host(actual_host);
        Verdict vote{};
        CU(pdx::backend::memcpy_d2h_async(&vote, r.v2_vote, sizeof(vote), r.stream));
        CU(pdx::backend::stream_sync(r.stream));

        auto count_u32_diff = [&](size_t b0, size_t b1) -> unsigned {
            unsigned d = 0;
            for (size_t off = b0; off < b1; off += 4) {
                uint32_t va = 0, vb = 0;
                std::memcpy(&va, expected_host.data() + off, 4);
                std::memcpy(&vb, actual_host.data() + off, 4);
                if (va != vb)
                    ++d;
            }
            return d;
        };
        unsigned s_diff = count_u32_diff(0, state_end);
        unsigned c_diff = count_u32_diff(state_end, conv_end);
        unsigned p_diff = count_u32_diff(conv_end, ple_end);
        unsigned h_diff = count_u32_diff(ple_end, hc_end);
        unsigned r_diff = count_u32_diff(hc_end, tot_bytes);

        std::cout << "{\"pos\":" << pos << ",\"accepted_drafts\":" << count - 1 << ",\"vote_count\":" << vote.count
                  << ",\"state_diff_u32\":" << s_diff << ",\"conv_diff_u32\":" << c_diff
                  << ",\"ple_diff_u32\":" << p_diff << ",\"hidden_diff_u32\":" << h_diff
                  << ",\"ring_diff_u32\":" << r_diff << "}\n"
                  << std::flush;
        require(vote.count == count && std::equal(roots + 1, roots + count + 1, vote.ids), "PDX2 verifier index mismatch");
        require(!s_diff && !c_diff && !p_diff && !h_diff && !r_diff, "PDX2 rollback state mismatch");
    }
}

void check_rollback_muse(Runtime &r, const Tokens &tokens, int pos, int max_k = 8) {
    require(pos >= 0 && pos < int(tokens.size()) && pos <= r.RING + KEY_SEG, "invalid Muse rollback prefix");
    require(max_k >= 1 && max_k <= 15, "invalid Muse rollback max_k");
    const int m = max_k + 1;
    r.reset();
    fill(r, tokens, pos, true);
    r.upload(r.ids(), tokens.data() + pos, 1);
    r.host_last_tok = tokens[pos];
    r.muse_df_ctx_synced = false;
    CU(pdx::backend::stream_sync(r.stream));
    Prefix snapshot(r, pos);

    int roots[17]{};
    roots[0] = tokens[pos];
    for (int j = 0; j < m; ++j) {
        MuseVerdict v{};
        r.muse_run_step(0, false, v, true);
        require(v.count == 1, "Muse greedy count");
        roots[j + 1] = v.ids[0];
    }

    const size_t snap_bytes = size_t(r.L) * 16 * 2 * sizeof(muse::MuseKvRow2) +
                              size_t(muse::kDflashLayers) * 16 * 2 * sizeof(muse::MuseKvRow8);
    std::vector<uint8_t> expected_host(snap_bytes), actual_host(snap_bytes);
    auto pack_rings = [&](std::vector<uint8_t> &dst) {
        size_t at = 0;
        for (int l = 0; l < r.L; ++l) {
            const auto &st = r.muse_attn_host[l];
            for (int j = 0; j < 16; ++j) {
                int slot = (pos + j) % st.ring_cap;
                CU(pdx::backend::memcpy_d2h_async(dst.data() + at, st.kv_ring_k + slot, sizeof(muse::MuseKvRow2), r.stream));
                at += sizeof(muse::MuseKvRow2);
                CU(pdx::backend::memcpy_d2h_async(dst.data() + at, st.kv_ring_v + slot, sizeof(muse::MuseKvRow2), r.stream));
                at += sizeof(muse::MuseKvRow2);
            }
        }
        for (int il = 0; il < muse::kDflashLayers; ++il) {
            const auto &df = r.muse_df_host[il];
            for (int j = 0; j < 16; ++j) {
                int slot = (pos + j) % muse::kSwaWindow;
                CU(pdx::backend::memcpy_d2h_async(dst.data() + at, df.kv_ring_k + slot, sizeof(muse::MuseKvRow8), r.stream));
                at += sizeof(muse::MuseKvRow8);
                CU(pdx::backend::memcpy_d2h_async(dst.data() + at, df.kv_ring_v + slot, sizeof(muse::MuseKvRow8), r.stream));
                at += sizeof(muse::MuseKvRow8);
            }
        }
        CU(pdx::backend::stream_sync(r.stream));
    };

    for (int count = 1; count <= m; ++count) {
        snapshot.copy(false);
        for (int j = 0; j < count; ++j) {
            MuseVerdict v{};
            r.muse_run_step(0, false, v, true);
        }
        pack_rings(expected_host);

        snapshot.copy(false);
        int proposed[16]{};
        std::copy(roots, roots + m, proposed);
        for (int j = count; j < m; ++j)
            proposed[j] = (roots[j] + 71 + j) % r.S.vocab_size;
        r.upload(r.ids(), proposed, m);
        r.muse_trunk_forward(r.v2_ids, m, -1, true, true, false);
        size_t l_off = r.muse_stage_off;
        float *tl = r.muse_ws<float>(l_off, size_t(m) * r.S.vocab_size);
        r.muse_logits_into(r.v2_target_h, m, false, false, tl, r.v2_top, 0, l_off);
        muse::muse_verify_greedy_k<<<1, 1, 0, r.stream>>>(r.v2_ids, r.v2_top, max_k, r.muse_vote_ptr, r.v2_cursor);
        muse::muse_commit_trunk_kv_k<<<dim3(m, r.L), 128, 0, r.stream>>>(
            r.muse_attn_dev, r.muse_tent_k, r.muse_tent_v, r.v2_cursor, -1, -1, 16);
        MuseVerdict vote{};
        CU(pdx::backend::memcpy_d2h_async(&vote, r.muse_vote_ptr, sizeof(MuseVerdict), r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        if (vote.count > 0)
            r.muse_df_commit_taps(r.muse_taps_bf16, vote.count, -1);
        muse::muse_finish_step_k<<<1, 256, 0, r.stream>>>(r.v2_cursor, r.muse_vote_ptr, r.v2_ids);
        pack_rings(actual_host);

        unsigned r_diff = 0;
        for (size_t off = 0; off < snap_bytes; off += 4) {
            uint32_t va = 0, vb = 0;
            std::memcpy(&va, expected_host.data() + off, 4);
            std::memcpy(&vb, actual_host.data() + off, 4);
            if (va != vb)
                ++r_diff;
        }
        std::cout << "{\"pos\":" << pos << ",\"accepted_drafts\":" << count - 1
                  << ",\"vote_count\":" << vote.count << ",\"ring_diff_u32\":" << r_diff << "}\n"
                  << std::flush;
        require(vote.count == count && std::equal(roots + 1, roots + count + 1, vote.ids), "Muse verifier index mismatch");
        require(r_diff == 0, "Muse rollback state mismatch");
    }

    if (max_k == 15) {
        // 1. M=9 -> 10 split-K transition parity
        const int mv = r.S.vocab_size;
        std::vector<float> log9(9ull * mv), log10(10ull * mv);
        int top9[9]{}, top10[10]{};
        snapshot.copy(false);
        r.upload(r.ids(), roots, 9);
        r.muse_trunk_forward(r.v2_ids, 9, -1, true, false, false);
        {
            size_t l_off = r.muse_stage_off;
            float *tl = r.muse_ws<float>(l_off, 9ull * mv);
            r.muse_logits_into(r.v2_target_h, 9, false, false, tl, r.v2_top, 0, l_off);
            CU(pdx::backend::memcpy_d2h_async(log9.data(), tl, log9.size() * sizeof(float), r.stream));
            CU(pdx::backend::memcpy_d2h_async(top9, r.v2_top, sizeof(top9), r.stream));
            CU(pdx::backend::stream_sync(r.stream));
        }
        snapshot.copy(false);
        r.upload(r.ids(), roots, 10);
        r.muse_trunk_forward(r.v2_ids, 10, -1, true, false, false);
        {
            size_t l_off = r.muse_stage_off;
            float *tl = r.muse_ws<float>(l_off, 10ull * mv);
            r.muse_logits_into(r.v2_target_h, 10, false, false, tl, r.v2_top, 0, l_off);
            CU(pdx::backend::memcpy_d2h_async(log10.data(), tl, log10.size() * sizeof(float), r.stream));
            CU(pdx::backend::memcpy_d2h_async(top10, r.v2_top, sizeof(top10), r.stream));
            CU(pdx::backend::stream_sync(r.stream));
        }
        double max_abs_diff = 0.0;
        int top1_mismatches = 0;
        for (int s = 0; s < 9; ++s) {
            if (top9[s] != top10[s])
                ++top1_mismatches;
            for (int v = 0; v < mv; ++v) {
                double d = std::fabs(double(log9[size_t(s) * mv + v]) - double(log10[size_t(s) * mv + v]));
                if (d > max_abs_diff)
                    max_abs_diff = d;
            }
        }
        std::cout << "{\"pos\":" << pos << ",\"check\":\"split_k_transition\""
                  << ",\"m_from\":9,\"m_to\":10,\"top1_mismatches\":" << top1_mismatches
                  << ",\"max_abs_logit_diff\":" << max_abs_diff
                  << ",\"pass\":" << (top1_mismatches == 0 ? "true" : "false") << "}\n" << std::flush;
        require(top1_mismatches == 0, "Muse M=9->10 split-K transition top1 mismatch");

        // 2. Confidence truncation parity (spec_p_min in {0.0, 0.5, 0.99}) over 16 tokens fitting in snapshot
        const float orig_pmin = r.spec_p_min;
        Tokens ref16(roots + 1, roots + 17);
        bool trunc_ok = true;
        int trunc_divs[3]{0, 0, 0};
        const float pmins[3]{0.0f, 0.5f, 0.99f};
        for (int pi = 0; pi < 3; ++pi) {
            snapshot.copy(false);
            r.spec_p_min = pmins[pi];
            r.host_last_tok = tokens[pos];
            r.muse_df_ctx_synced = true;
            Tokens got;
            while (int(got.size()) < 16) {
                MuseVerdict v{};
                r.muse_run_step(15, true, v, false);
                for (int j = 0; j < v.count && int(got.size()) < 16; ++j)
                    got.push_back(v.ids[j]);
            }
            for (int j = 0; j < 16; ++j) {
                if (got[j] != ref16[j])
                    ++trunc_divs[pi];
            }
            if (trunc_divs[pi] != 0)
                trunc_ok = false;
        }
        r.spec_p_min = orig_pmin;
        std::cout << "{\"pos\":" << pos << ",\"check\":\"confidence_truncation\""
                  << ",\"divs_pmin_0_0\":" << trunc_divs[0]
                  << ",\"divs_pmin_0_5\":" << trunc_divs[1]
                  << ",\"divs_pmin_0_99\":" << trunc_divs[2]
                  << ",\"pass\":" << (trunc_ok ? "true" : "false") << "}\n" << std::flush;
        require(trunc_ok, "Muse confidence truncation parity mismatch");
    }
}

void check_rollback(Runtime &r, const Tokens &tokens, int pos, int max_k, bool prepared) {
    if (r.is_muse_dflash) {
        check_rollback_muse(r, tokens, pos, max_k);
        return;
    }
    if (r.is_moe_qsa) {
        check_rollback_v2(r, tokens, pos);
        return;
    }
    require(pos >= 0 && pos < int(tokens.size()) && pos <= r.RING + KEY_SEG, "invalid rollback prefix");
    if (!prepared)
        fill(r, tokens, pos, false);
    if (r.use_replay)
        std::cerr << "rollback populated " << pos << std::endl;
    r.upload(r.ids(), tokens.data() + pos, 1);
    Prefix snapshot(r, pos);
    int roots[10] = {tokens[pos]};
    int bound = std::min(r.RING + KEY_SEG, pos + 9);
    pdx::backend::GraphExec one = r.use_replay ? nullptr : r.graph(0, false, bound);
    auto greedy = [&]() {
        if (r.use_replay) {
            if (attention_splits(bound) == attention_splits(r.RING + KEY_SEG))
                CU(pdx::backend::graph_launch(r.fixed_greedy, r.stream));
            else
                r.step(0, false, bound);
        } else {
            CU(pdx::backend::graph_launch(one, r.stream));
        }
    };
    for (int j = 0; j < 9; j++) {
        greedy();
        Verdict v{};
        CU(pdx::backend::memcpy_d2h_async(&v, r.vote(), sizeof(v), r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        require(v.count == 1, "greedy count");
        roots[j + 1] = v.ids[0];
    }
    auto device_copy = [&](void *to, const void *from, size_t bytes) {
        CU(pdx::backend::memcpy_d2d_async(to, from, bytes, r.stream));
    };
    const size_t rb = r.kv_row_bytes();
    size_t reference_bytes = size_t(r.G) * (r.state_size + r.conv_size) * 2 + r.H * 4 + (r.L - r.G) * 18 * rb;
    unsigned *stats = nullptr;
    uint8_t *expected_replay = nullptr;
    if (r.use_replay) {
        stats = r.hybrid<unsigned>(4) + 28000;
        require(Runtime::rollback_offset + reference_bytes <= Runtime::next_history_offset, "rollback overflow");
        expected_replay = r.scratch<uint8_t>(7, Runtime::rollback_offset, reference_bytes);
    } else {
        stats = r.scratch<unsigned>(9, 950 << 10);
    }
    for (int count = 1; count <= 9; count++) {
        snapshot.copy(false);
        for (int j = 0; j < count; j++)
            greedy();
        uint8_t *expected = r.use_replay ? expected_replay : r.scratch<uint8_t>(5, 112 << 20);
        size_t sbytes = size_t(r.G) * r.state_size * 2, cbytes = size_t(r.G) * r.conv_size * 2;
        device_copy(expected, r.hybrid<U16>(1), sbytes);
        device_copy(expected + sbytes, r.hybrid<U16>(2), cbytes);
        device_copy(expected + sbytes + cbytes, r.last(), r.H * 4);
        uint8_t *ring = expected + sbytes + cbytes + r.H * 4;
        for (int l = 0; l < r.L - r.G; l++)
            for (int j = 0; j < 9; j++) {
                auto kv = r.cache(l, false);
                int at = (pos + j) % r.RING;
                device_copy(ring + (l * 18 + 2 * j) * rb, kv.raw_ptr(kv.k, size_t(at)), rb);
                device_copy(ring + (l * 18 + 2 * j + 1) * rb, kv.raw_ptr(kv.v, size_t(at)), rb);
            }
        snapshot.copy(false);
        int proposed[9];
        std::copy(roots, roots + 9, proposed);
        for (int j = count; j < 9; j++)
            proposed[j] = (roots[j] + 71 + j) % vocab;
        r.upload(r.ids(), proposed, 9);
        r.target(9, std::min(r.RING + KEY_SEG, pos + 9), false);
        r.logits(r.target_h(), 9, false, false, r.top());
        r.ops.verify(r.ids(), r.top(), 8, r.vote(), r.cursor(), r.stream);
        r.commit(9, false);
        r.ops.finish_step(r.cursor(), r.vote(), r.target_h(), r.last(), r.ids(), r.H, r.stream);
        CU(pdx::backend::memset_async(stats, 0, 16, r.stream));
        auto compare = [&](const void *a, const void *b, int bytes, int which) {
            r.ops.count_different(static_cast<const uint32_t *>(a), static_cast<const uint32_t *>(b),
                                  bytes / 4, stats + which, r.stream);
        };
        compare(expected, r.hybrid<U16>(1), sbytes, 0);
        compare(expected + sbytes, r.hybrid<U16>(2), cbytes, 1);
        compare(expected + sbytes + cbytes, r.last(), r.H * 4, 2);
        for (int l = 0; l < r.L - r.G; l++)
            for (int j = 0; j < 9; j++) {
                auto kv = r.cache(l, false);
                int at = (pos + j) % r.RING;
                compare(ring + (l * 18 + 2 * j) * rb, kv.raw_ptr(kv.k, size_t(at)), rb, 3);
                compare(ring + (l * 18 + 2 * j + 1) * rb, kv.raw_ptr(kv.v, size_t(at)), rb, 3);
            }
        unsigned changed[4];
        Verdict vote{};
        Cursor committed{};
        CU(pdx::backend::memcpy_d2h_async(&committed, r.cursor(), sizeof(committed), r.stream));
        CU(pdx::backend::memcpy_d2h_async(changed, stats, 16, r.stream));
        CU(pdx::backend::memcpy_d2h_async(&vote, r.vote(), sizeof(vote), r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        std::cout << "{\"pos\":" << pos << ",\"accepted_drafts\":" << count - 1 << ",\"vote_count\":" << vote.count
                  << ",\"cursor_pos\":" << committed.pos
                  << ",\"state_diff_u32\":" << changed[0] << ",\"conv_diff_u32\":" << changed[1]
                  << ",\"hidden_diff_u32\":" << changed[2] << ",\"ring_diff_u32\":" << changed[3] << "}\n"
                  << std::flush;
        require(vote.count == count && std::equal(roots + 1, roots + count + 1, vote.ids), "verifier index mismatch");
        require(committed.pos == pos + count, "rollback cursor mismatch");
        require(!changed[0] && !changed[1] && !changed[2] && !changed[3], "rollback state mismatch");
    }
}

void bench(Runtime &r, const std::vector<Row> &rows, int depth) {
    Tokens corpus;
    for (auto &row : rows) {
        corpus.insert(corpus.end(), row.ids.begin(), row.ids.end());
        corpus.push_back(r.S.vocab_size > 240000 ? 248044 : 200008);
        corpus.push_back(198);
    }
    if (depth <= r.RING && depth > int(corpus.size())) {
        auto sources = corpus;
        while (corpus.size() < size_t(depth))
            corpus.insert(corpus.end(), sources.begin(), sources.end());
    }
    require(depth >= 4096 && depth <= r.RING && depth <= int(corpus.size()), "invalid benchmark depth");
    r.reset();
    int pos = 0;
    auto extend = [&](int end, bool mtp) {
        for (; pos < end;) {
            int m = chunk(end - pos);
            bool chunk_mtp = mtp && (!r.is_muse_dflash || (pos + m > end - muse::kSwaWindow));
            r.pref(corpus.data() + pos, m, pos, chunk_mtp);
            if (r.is_muse_dflash && (((pos + m) & 2047) == 0))
                CU(pdx::backend::stream_sync(r.stream));
            pos += m;
        }
        CU(pdx::backend::stream_sync(r.stream));
    };
    for (int window : {2048, 512, 128}) {
        extend(depth - window, true);
        r.upload(r.ids(), corpus.data() + pos, 1);
        r.host_last_tok = corpus[pos];
        if (r.is_muse_dflash)
            r.muse_df_ctx_synced = false;
        Prefix snapshot(r, pos, true);
        if (window != 128) {
            for (int rep = 0; rep < 3; rep++) {
                r.coexist.reset_metrics();
                auto start = Clock::now();
                int end = depth;
                int step_m = r.coexist.enabled ? r.coexist.prefill_chunk : 512;
                for (int p = pos; p < end;) {
                    int pm = std::min(step_m, end - p);
                    r.pref(corpus.data() + p, pm, p, false);
                    if (r.coexist.enabled)
                        r.sync_slice(true, true);
                    p += pm;
                    if (p >= end || !r.coexist.enabled) {
                        if (r.is_muse_dflash) {
                            size_t lo = r.muse_stage_off;
                            float *tl = r.muse_ws<float>(lo, r.S.vocab_size);
                            r.muse_logits_into(r.v2_target_h + size_t((pm - 1) % 64) * r.H, 1, false, false, tl, r.v2_top, 0, lo);
                        } else {
                            r.logits(r.is_moe_qsa ? r.target_h() + (pm - 1) * r.H : r.last(), 1, false, false, r.top());
                        }
                    }
                }
                CU(pdx::backend::stream_sync(r.stream));
                double seconds = std::chrono::duration<double>(Clock::now() - start).count();
                std::cout << "{\"depth\":" << depth << ",\"pp\":" << window << ",\"rep\":" << rep
                          << ",\"seconds\":" << seconds;
                if (r.coexist.enabled)
                    std::cout << ",\"max_slice_ms\":" << r.coexist.max_slice_ms;
                std::cout << "}\n" << std::flush;
                // Restore after every repeat (including rep == 2) so v2_cursor stays at pos = depth - window.
                if (r.is_muse_dflash) {
                    snapshot.copy(false);
                } else {
                    r.reset();
                    pos = 0;
                    extend(depth - window, true);
                    r.upload(r.ids(), corpus.data() + pos, 1);
                    r.host_last_tok = corpus[pos];
                }
            }
            continue;
        }
        Tokens prompt(corpus.begin(), corpus.begin() + pos + 1), proposal;
        if (r.is_muse_dflash) {
            for (int k : {0, 3, 4, 7, 15})
                for (int hot = int(k != 0); hot <= int(k != 0); hot++) {
                    for (int rep = 0; rep < 3; rep++) {
                        snapshot.copy(false);
                        auto result = generate(r, prompt, 128, k, hot, true, true);
                        if (k == 0)
                            proposal = result;
                    }
                }
            return;
        }
        for (int k : {0, 1, 2, 4, 6, 8})
            for (int hot = 0; hot <= int(k != 0); hot++) {
                for (int rep = 0; rep < 3; rep++) {
                    if (rep > 0 || k > 0 || hot > 0) {
                        r.reset();
                        pos = 0;
                        extend(depth - window, true);
                        r.upload(r.ids(), corpus.data() + pos, 1);
                        r.host_last_tok = corpus[pos];
                    }
                    auto result = generate(r, prompt, 128, k, hot, true, true);
                    if (k == 0)
                        proposal = result;
                }
            }
        for (int b : {2, 4, 8})
            for (int rep = 0; rep < 3; rep++) {
                snapshot.copy(false);
                Tokens inputs{corpus[pos]};
                inputs.insert(inputs.end(), proposal.begin(), proposal.end() - 1);
                int *staged = r.bench_ids();
                r.upload(staged, inputs.data(), 128);
                CU(pdx::backend::stream_sync(r.stream));
                auto start = Clock::now();
                for (int t = 0; t < 128; t += b) {
                    if (r.is_moe_qsa) {
                        CU(pdx::backend::memcpy_d2d_async(r.ids(), staged + t, b * 4, r.stream));
                        r.v2_overlap_pdxe(inputs.data() + t, b);
                        r.v2_target(b, depth, false, 0, r.L, false, true);
                        r.logits(r.target_h(), b, false, false, r.top());
                        r.set_count(b);
                        r.v2_commit(b, false);
                        r.ops.advance(r.cursor(), b, r.stream);
                        for (int bi = 0; bi < b; ++bi) {
                            r.host_prev2 = r.host_prev1;
                            r.host_prev1 = r.host_last_tok;
                            r.host_last_tok = inputs[t + bi];
                        }
                        CU(pdx::backend::stream_sync(r.stream));
                    } else {
                        CU(pdx::backend::memcpy_d2d_async(r.ids(), staged + t, b * 4, r.stream));
                        r.target(b, depth, false);
                        r.logits(r.target_h(), b, false, false, r.top());
                        r.set_count(b);
                        r.commit(b, false);
                        r.ops.advance(r.cursor(), b, r.stream);
                        CU(pdx::backend::stream_sync(r.stream));
                    }
                }
                double seconds = std::chrono::duration<double>(Clock::now() - start).count();
                std::cout << "{\"depth\":" << depth << ",\"b\":" << b << ",\"rep\":" << rep
                          << ",\"seconds\":" << seconds << "}\n"
                          << std::flush;
            }
    }
}

void stochastic_bench(Runtime &r, const std::vector<Row> &rows, int depth) {
    Tokens corpus;
    for (auto &row : rows) {
        corpus.insert(corpus.end(), row.ids.begin(), row.ids.end());
        corpus.push_back(r.S.vocab_size > 240000 ? 248044 : 200008);
        corpus.push_back(198);
    }
    if (depth <= r.RING && depth > int(corpus.size())) {
        auto sources = corpus;
        while (corpus.size() < size_t(depth))
            corpus.insert(corpus.end(), sources.begin(), sources.end());
    }
    require(depth >= 4096 && depth <= r.RING && depth <= int(corpus.size()), "invalid stochastic benchmark depth");
    r.reset();
    int pos = 0;
    int end = depth - 128;
    for (; pos < end;) {
        int m = chunk(end - pos);
        bool chunk_mtp = !r.is_muse_dflash || (pos + m > end - muse::kSwaWindow);
        r.pref(corpus.data() + pos, m, pos, chunk_mtp);
        if (r.is_muse_dflash && (((pos + m) & 2047) == 0))
            CU(pdx::backend::stream_sync(r.stream));
        pos += m;
    }
    CU(pdx::backend::stream_sync(r.stream));
    r.upload(r.ids(), corpus.data() + pos, 1);
    r.host_last_tok = corpus[pos];
    if (r.is_muse_dflash)
        r.muse_df_ctx_synced = false;
    Prefix snapshot(r, pos, true);
    Tokens prompt(corpus.begin(), corpus.begin() + pos + 1);
    std::vector<int> k_list = r.is_muse_dflash ? std::vector<int>{0, 3, 4, 7, 15} : std::vector<int>{0, 6};
    for (int k : k_list) {
        int hot = (k != 0);
        for (int rep = 0; rep < 3; ++rep) {
            if (!r.is_muse_dflash && (rep > 0 || k > 0)) {
                r.reset();
                pos = 0;
                for (; pos < end;) {
                    int m = chunk(end - pos);
                    r.pref(corpus.data() + pos, m, pos, true);
                    pos += m;
                }
                CU(pdx::backend::stream_sync(r.stream));
                r.upload(r.ids(), corpus.data() + pos, 1);
                r.host_last_tok = corpus[pos];
            } else {
                snapshot.copy(false);
            }
            generate(r, prompt, 128, k, hot, true, true);
        }
    }
}

void perplexity(Runtime &r, const Tokens &tokens, int ctx_len, int stride) {
    require(ctx_len >= 64 && ctx_len <= r.RING && (ctx_len % 64 == 0), "perplexity ctx_len must be a multiple of 64 within model context");
    require(stride > 0 && stride <= ctx_len, "invalid perplexity stride");
    require(int(tokens.size()) >= ctx_len, "token corpus shorter than ctx_len");

    const int mv = r.S.vocab_size;
    const int batch = r.is_muse_dflash ? 16 : (r.use_replay ? Runtime::score_rows : 9);
    std::vector<float> fallback_buf;
    if (!r.use_replay || r.is_muse_dflash)
        fallback_buf.resize(size_t(batch) * mv);
    auto &buf = (r.use_replay && !r.is_muse_dflash) ? r.score_buffer : fallback_buf;

    const int first_target = (stride == ctx_len) ? (ctx_len / 2) : (ctx_len - stride);
    const int limit = r.is_muse_dflash ? 64 : (r.coexist.enabled ? r.coexist.prefill_chunk : 512);

    struct SliceOut {
        double max_l;
        double sum_exp;
        int argmax;
    };
    constexpr int kSlices = 4;
    const int num_workers = std::clamp<int>(std::thread::hardware_concurrency(), 1, 24);
    const int helper_count = std::max(0, num_workers - 1);
    std::vector<SliceOut> slice_out(size_t(batch) * kSlices);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    uint64_t epoch = 0;
    int cur_tasks = 0;
    std::atomic<int> next_task{0};
    int finished_workers = 0;
    bool stop_pool = false;
    const float *cur_logits = nullptr;

    auto eval_slice = [&](int task_id) {
        const int b = task_id / kSlices;
        const int s = task_id % kSlices;
        const int v0 = (mv * s) / kSlices;
        const int v1 = (mv * (s + 1)) / kSlices;
        const float *row_l = cur_logits + size_t(b) * mv;
        float max_f = row_l[v0];
        int arg = v0;
        for (int v = v0 + 1; v < v1; ++v) {
            if (row_l[v] > max_f) {
                max_f = row_l[v];
                arg = v;
            }
        }
        const double max_d = static_cast<double>(max_f);
        double sum = 0.0;
        for (int v = v0; v < v1; ++v)
            sum += std::exp(static_cast<double>(row_l[v]) - max_d);
        slice_out[task_id] = {max_d, sum, arg};
    };

    std::vector<std::thread> workers;
    workers.reserve(helper_count);
    struct PoolJoiner {
        std::mutex &mtx;
        std::condition_variable &cv;
        bool &stop;
        std::vector<std::thread> &workers;
        ~PoolJoiner() {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv.notify_all();
            for (auto &th : workers)
                if (th.joinable())
                    th.join();
        }
    } joiner{mtx, cv_work, stop_pool, workers};

    for (int w = 0; w < helper_count; ++w) {
        workers.emplace_back([&, my_epoch = uint64_t(0)]() mutable {
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&] { return stop_pool || epoch != my_epoch; });
                    if (stop_pool)
                        return;
                    my_epoch = epoch;
                }
                while (true) {
                    int t = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (t >= cur_tasks)
                        break;
                    eval_slice(t);
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (++finished_workers == helper_count)
                        cv_done.notify_one();
                }
            }
        });
    }

    double nll_sum = 0.0;
    uint64_t scored = 0;
    uint64_t top1_hits = 0;
    double llama_nll_sum = 0.0;
    uint64_t llama_scored = 0;
    int num_chunks = 0;
    const auto t0 = Clock::now();

    for (int w0 = 0; w0 + ctx_len <= int(tokens.size()); w0 += stride) {
        r.reset();
        for (int p = 0; p < ctx_len;) {
            int m = chunk(ctx_len - p, limit);
            r.pref(tokens.data() + w0 + p, m, p, false);
            int win_lo = std::max(p, first_target - 1);
            int win_hi = std::min(p + m, ctx_len - 1);
            for (int q = win_lo; q < win_hi;) {
                int n = std::min(batch, win_hi - q);
                size_t bytes = size_t(n) * mv * 4;
                if (r.is_muse_dflash) {
                    size_t off = r.muse_stage_off;
                    float *l_dev = r.muse_ws<float>(off, size_t(n) * mv);
                    r.muse_logits_into(r.target_h() + size_t(q - p) * r.H, n, false, true, l_dev, nullptr, 0, off);
                    CU(pdx::backend::memcpy_d2h_async(buf.data(), l_dev, bytes, r.stream));
                } else {
                    r.logits(r.target_h() + size_t(q - p) * r.H, n, false, true, nullptr);
                    CU(pdx::backend::memcpy_d2h_async(buf.data(), r.logit_buffer(), bytes, r.stream));
                }
                CU(pdx::backend::stream_sync(r.stream));

                cur_logits = buf.data();
                cur_tasks = n * kSlices;
                next_task.store(0, std::memory_order_relaxed);
                if (helper_count > 0) {
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        finished_workers = 0;
                        ++epoch;
                    }
                    cv_work.notify_all();
                }
                while (true) {
                    int t = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (t >= cur_tasks)
                        break;
                    eval_slice(t);
                }
                if (helper_count > 0) {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&] { return finished_workers == helper_count; });
                }

                for (int b = 0; b < n; ++b) {
                    const int pred_pos = q + b;
                    const int target_id = tokens[w0 + pred_pos + 1];
                    const float *row_l = buf.data() + size_t(b) * mv;
                    double max_l = slice_out[b * kSlices].max_l;
                    int argmax_id = slice_out[b * kSlices].argmax;
                    for (int s = 1; s < kSlices; ++s) {
                        const auto &so = slice_out[b * kSlices + s];
                        if (so.max_l > max_l) {
                            max_l = so.max_l;
                            argmax_id = so.argmax;
                        }
                    }
                    double sum_exp = 0.0;
                    for (int s = 0; s < kSlices; ++s) {
                        const auto &so = slice_out[b * kSlices + s];
                        sum_exp += so.sum_exp * std::exp(so.max_l - max_l);
                    }
                    const double nll = (max_l + std::log(sum_exp)) - static_cast<double>(row_l[target_id]);
                    nll_sum += nll;
                    ++scored;
                    if (argmax_id == target_id)
                        ++top1_hits;
                    if (pred_pos >= first_target) {
                        llama_nll_sum += nll;
                        ++llama_scored;
                    }
                }
                q += n;
            }
            p += m;
        }
        ++num_chunks;
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
    const double mean_nll = scored ? (nll_sum / static_cast<double>(scored)) : 0.0;
    const double ppl = scored ? std::exp(mean_nll) : 0.0;
    const double llama_mean_nll = llama_scored ? (llama_nll_sum / static_cast<double>(llama_scored)) : 0.0;
    const double llama_ppl = llama_scored ? std::exp(llama_mean_nll) : 0.0;
    const double top1_acc = scored ? (static_cast<double>(top1_hits) / static_cast<double>(scored)) : 0.0;
    std::cout << "{\"model_id\":\"" << r.model_id << "\",\"ctx_len\":" << ctx_len
              << ",\"stride\":" << stride << ",\"num_chunks\":" << num_chunks
              << ",\"scored_tokens\":" << scored << ",\"mean_nll_nats\":" << mean_nll
              << ",\"ppl\":" << ppl
              << ",\"llama_cpp_scored_tokens\":" << llama_scored
              << ",\"llama_cpp_mean_nll_nats\":" << llama_mean_nll
              << ",\"llama_cpp_ppl\":" << llama_ppl
              << ",\"top1_acc\":" << top1_acc
              << ",\"elapsed_s\":" << elapsed << "}\n"
              << std::flush;
}

Tokens read_i32_tokens(const string &path, int vocab_size) {
    size_t n = std::filesystem::file_size(path);
    require(n && n % 4 == 0, "invalid token file");
    Tokens tokens(n / 4);
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char *>(tokens.data()), n)), "read tokens");
    for (int t : tokens)
        require(t >= 0 && t < vocab_size, "invalid token id");
    return tokens;
}

#ifndef PDX_NO_QUALIFY
// Backend operations for the offline host drivers. No second runtime, stream
// or device allocation is created for qualification.
namespace qual {

void reset(Runtime &r) { r.reset(); }
void sync(Runtime &r) { CU(pdx::backend::stream_sync(r.stream)); }
void read(Runtime &r, void *dst, const void *src, size_t bytes) {
    CU(pdx::backend::memcpy_d2h_async(dst, src, bytes, r.stream));
}
void write(Runtime &r, void *dst, const void *src, size_t bytes) {
    CU(pdx::backend::memcpy_h2d_async(dst, src, bytes, r.stream));
}

Qwen::Qwen(Runtime &runtime)
    : r(runtime), ring(r.RING), hidden(r.H), vocab(r.S.vocab_size), prefill_chunk(r.coexist.prefill_chunk),
      state_bytes(size_t(r.G) * r.state_size * sizeof(U16)), conv_bytes(size_t(r.G) * r.conv_size * sizeof(U16)),
      kv_row_bytes(r.kv_row_bytes()), coexist(r.coexist.enabled), poll_interrupt(r.coexist.poll_interrupt) {
    require(r.is_qwen9b && !r.use_replay && r.L == 32 && r.G == 24 && vocab == 248320 &&
            !r.config.penalties() && r.config.temperature == 0, "expected greedy Qwen3.5-9B and a valid qualification depth");
}

void Qwen::prefill(const int *ids, int count, int pos, bool draft) const { r.pref(ids, count, pos, draft); }

void Qwen::read_root(int &id) const {
    r.logits(r.last(), 1, false, false, r.ids());
    read(r, &id, r.ids(), sizeof(id));
}

void Qwen::read_logits(float *dst, int count, int first) const {
    r.logits(first < 0 ? r.last() : r.target_h() + first * hidden, count, false, true, nullptr);
    read(r, dst, r.logit_buffer(), size_t(count) * vocab * sizeof(float));
}

void Qwen::warm_graph(int k, bool hot, int bound, bool launch) const {
    auto exec = r.graph(k, hot, bound);
    if (launch)
        CU(pdx::backend::graph_launch(exec, r.stream));
}

void Qwen::step(int k, bool hot) const { r.step(k, hot, ring + 1); }
const float *Qwen::hidden_rows() const { return r.target_h(); }
const void *Qwen::state() const { return r.hybrid<U16>(1); }
const void *Qwen::convolution() const { return r.hybrid<U16>(2); }
const void *Qwen::kv(int layer, int start, bool value) const {
    Kv bank = r.cache(layer, false);
    return bank.raw_ptr(value ? bank.v : bank.k, start);
}

// Replace attention only for this one oracle prefill, including on interruption.
void Qwen::oracle_prefill(const int *ids, int pos) const {
    const auto original = r.ops.launch_attention;
    r.ops.launch_attention = [](Kv kv, const Query *q, const Cursor *cur, int offset, int pos, int m, bool mtp,
                                Partial *parts, const float *raw, float *dst, AttnShape s, pdx::backend::Stream stream) {
        require(!mtp && !offset && m == 64 &&
                size_t(s.query_heads) * attention_splits(pos + m) * sizeof(Partial) <=
                    pdx::backend::prefill_workspace_bytes(pos, m, s), "invalid Qwen oracle geometry");
        for (int i = 0; i < m; ++i)
            pdx::backend::kernels::launch_attention_fn(kv, q + i * s.query_heads, cur, i, pos, 1, false, parts,
                raw + i * s.gated_qkv(), dst + i * s.query_width(), s, stream);
    };
    try {
        prefill(ids, 64, pos, false);
    } catch (...) {
        r.ops.launch_attention = original;
        throw;
    }
    r.ops.launch_attention = original;
}

} // namespace qual

namespace qual {

Gemma::Gemma(Runtime &runtime)
    : r(runtime), ring(r.RING), hidden(r.H), layers(r.L), vocab(gemma::vocab), position(r.gemma_pos),
      coexist(r.coexist.enabled), config(r.config), swa(r.gemma_cache.swa),
      swa_bytes(size_t(40) * gemma_attn::kWindow * gemma_attn::kSwaBytes) {}

Gemma::Layer Gemma::layout(int layer) const {
    auto a = gemma_attn::layout(r.gemma_cache, layer, false);
    return {a.ring, a.capacity, a.bytes};
}
void Gemma::configure(sampling::Params params) const { r.configure_sampler(params); }
void Gemma::validate(int k) const { r.validate_speculative_mode(k, false); }
void Gemma::check_canaries() const { r.gemma_canaries(false); }
void Gemma::prefill(const int *ids, int count, int start) const { r.gemma_pref(ids, count, start); }
void Gemma::head() const { r.gemma_head(r.last(), 1); }
void Gemma::read_root(int &id) const {
    r.muse_argmax_from_logits(r.logit_buffer(), vocab, 1, true, r.ids(), 0);
    read(r, &id, r.ids(), sizeof(id));
}
void Gemma::upload(const int *ids, int count) const { r.upload(r.ids(), ids, count); }
Verdict Gemma::single_step() const {
    Verdict v{};
    r.gemma_run_step(0, v);
    return v;
}
Verdict Gemma::verify_nine(const int *forced) const {
    r.gemma_target(9, true);
    r.upload(r.top(), forced, 9);
    r.ops.verify(r.ids(), r.top(), 8, r.vote(), r.cursor(), r.stream);
    Verdict v{};
    r.gemma_finish(9, v);
    return v;
}
void Gemma::poison(void *dst, size_t bytes) const { CU(pdx::backend::memset_async(dst, 0x55, bytes, r.stream)); }
void Gemma::restore_swa(const void *src) const { CU(pdx::backend::memcpy_h2d(swa, src, swa_bytes)); }
const void *Gemma::last() const { return r.last(); }
const void *Gemma::hist() const { return r.hist(); }
const void *Gemma::cursor() const { return r.cursor(); }

} // namespace qual

namespace muse_audit {
template<class Row>
static Rings rings() {
    static_assert(offsetof(Row, q) == 0 && offsetof(Row, s) == sizeof(Row::q));
    static_assert(sizeof(Row) == sizeof(Row::q) + sizeof(Row::s));
    return {sizeof(Row), sizeof(Row::q), {}};
}

Device::Device(Runtime &runtime)
    : r(runtime), enabled(r.is_muse_dflash), vocab(r.S.vocab_size), layers(r.L), hidden(r.H),
      capacity(r.RING), window(muse::kSwaWindow), audit_rows(Runtime::MuseAudit::rows),
      last(r.host_last_tok), synced(r.muse_df_ctx_synced), paced(r.coexist.enabled),
      cursor(enabled ? r.cursor() : nullptr), output_map(r.omap), taps(r.muse_taps_bf16),
      trunk(rings<muse::MuseKvRow2>()), dflash(rings<muse::MuseKvRow8>()) {
    for (const auto &l : r.muse_attn_host)
        trunk.layers.push_back({reinterpret_cast<uint8_t *>(l.kv_ring_k), reinterpret_cast<uint8_t *>(l.kv_ring_v), l.ring_cap});
    for (const auto &l : r.muse_df_host)
        dflash.layers.push_back({reinterpret_cast<uint8_t *>(l.kv_ring_k), reinterpret_cast<uint8_t *>(l.kv_ring_v), window});
}

int Device::prefill(const int *tokens, int n, int pos, bool mtp) const { return r.muse_pref(tokens, n, pos, mtp); }
void Device::step(int k, bool hot, MuseVerdict &result) const { r.muse_run_step(k, hot, result); }
void Device::root_token(int id) const {
    r.host_last_tok = id;
    r.upload(r.ids(), &r.host_last_tok, 1);
    r.muse_df_ctx_synced = false;
}
const float *Device::prefill_logits(int last_row) const {
    size_t off = r.muse_stage_off;
    float *buf = r.muse_ws<float>(off, vocab);
    r.muse_logits_into(r.v2_target_h + last_row * hidden, 1, false, true, buf, nullptr, 0, off);
    return buf;
}
void Device::sync_slice(bool prefill, bool yield) const { r.sync_slice(prefill, yield); }

struct Audit::State {
    Runtime &r;
    Runtime::MuseAudit audit{};
    Runtime::MuseAudit *previous = r.muse_audit;
    explicit State(Runtime &runtime) : r(runtime) {}
};
Audit::Audit(Runtime &r, bool legacy, bool serial) : state(std::make_unique<State>(r)) {
    state->audit.legacy_splits = legacy;
    state->audit.serial_k = serial;
    enable(true);
}
Audit::~Audit() { state->r.muse_audit = state->previous; }
void Audit::enable(bool enabled) { state->r.muse_audit = enabled ? &state->audit : nullptr; }
void Audit::capture(float *raw, float *context, uint16_t *residual) {
    state->audit.raw = raw;
    state->audit.ctx = context;
    state->audit.res = residual;
}
void Audit::position(int pos, float *scores) {
    state->audit.pos = pos;
    state->audit.scores = scores;
}

struct Trace::State {
    Runtime &r;
    Runtime::MuseTrace trace;
    Runtime::MuseTrace *previous = r.muse_trace;
    bool paced = r.coexist.enabled;
    State(Runtime &runtime, int pos) : r(runtime), trace(pos) {}
};
Trace::Trace(Runtime &r, int position) : state(std::make_unique<State>(r, position)) {}
Trace::~Trace() {
    state->r.muse_trace = state->previous;
    state->r.coexist.enabled = state->paced;
}
void Trace::attach(bool enabled, int position) {
    state->trace.pos = position;
    state->r.muse_trace = enabled ? &state->trace : nullptr;
}
void Trace::begin() { state->trace.begin(state->r.stream); }
Trace::Timing Trace::finish(const char *name) {
    auto &timer = state->trace;
    Runtime &r = state->r;
    timer.mark(r.stream, name);
    if (r.coexist.enabled)
        r.sync_slice(false, true);
    else
        qual::sync(r);
    const double wall = timer.elapsed(timer.start);
    return {timer.unix_us, wall, timer.interval(1)};
}

std::array<ProjectionProbe, 4> projections(Runtime &r) {
    const auto &layer = r.muse_layers[0];
    auto probe = [](const char *name, const Group &g) {
        return ProjectionProbe{name, &g, g.p.blocks * 128, g.p.rows};
    };
    return {probe("gate_up", layer.mlp_gu), probe("down", layer.mlp_dn),
            probe("qkv", layer.attn_in), probe("out", layer.attn_out)};
}
ProjectionBuffers projection_buffers(Runtime &r, const ProjectionProbe &probe, int m) {
    size_t off = r.muse_stage_off;
    float *x = r.muse_ws<float>(off, size_t(m) * probe.inputs);
    float *out = r.muse_ws<float>(off, size_t(m) * probe.outputs);
    return {x, out, off};
}
void project(Runtime &r, const ProjectionProbe &probe, int m, ProjectionBuffers buffers) {
    r.muse_project(*probe.group, m, buffers.output, buffers.input, buffers.offset);
}
} // namespace muse_audit
#endif

static void run_vision_eval(Runtime &r, int pargc, char **pargv) {
    require(r.has_vision, "vision-eval requires --vision PATH.pdxv");
    require(pargc >= 4, "vision-eval requires subcommand (vit-dump|mm-score|mm-generate)");
    string sub = pargv[3];
    if (sub == "vit-dump") {
        require(pargc == 6, "vision-eval vit-dump IMAGE_SPEC OUT_BF16.bin");
        auto img = load_image_or_raw(pargv[4]);
        int n_out = 0, gh = 0, gw = 0;
        auto bf16 = r.vision_engine.encode_rgb_bf16(img, n_out, &gh, &gw);
        std::ofstream out(pargv[5], std::ios::binary | std::ios::trunc);
        require(bool(out), "cannot open vit-dump output");
        int32_t hdr[4]{n_out, gh, gw, r.H};
        out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char *>(bf16.data()), bf16.size() * sizeof(uint16_t));
        require(bool(out), "failed writing vit-dump output");
        std::cout << "{\"n_out\":" << n_out << ",\"grid_h\":" << gh << ",\"grid_w\":" << gw
                  << ",\"d_model\":" << r.H << "}\n";
    } else if (sub == "mm-score") {
        require(pargc == 9 || pargc == 10, "vision-eval mm-score TOKENS.i32 IMAGE_SPEC SPAN_START SPAN_COUNT OUT_LOGITS.f32 [LAST_N]");
        Tokens tokens = read_i32_tokens(pargv[4], r.S.vocab_size);
        string img_spec(pargv[5]);
        int span_start = std::stoi(pargv[6]);
        int span_count = std::stoi(pargv[7]);
        int last_n = (pargc == 10) ? std::stoi(pargv[9]) : int(tokens.size());
        int n_out = 0, gh = 0, gw = 0;
        std::vector<uint16_t> bf16;
        if (img_spec.rfind("bf16:", 0) == 0) {
            size_t p1 = img_spec.find(':', 5);
            size_t p2 = (p1 != string::npos) ? img_spec.find(':', p1 + 1) : string::npos;
            size_t p3 = (p2 != string::npos) ? img_spec.find(':', p2 + 1) : string::npos;
            require(p1 != string::npos && p2 != string::npos && p3 != string::npos, "invalid bf16:N:GH:GW:PATH spec");
            n_out = std::stoi(img_spec.substr(5, p1 - 5));
            gh = std::stoi(img_spec.substr(p1 + 1, p2 - p1 - 1));
            gw = std::stoi(img_spec.substr(p2 + 1, p3 - p2 - 1));
            string path = img_spec.substr(p3 + 1);
            bf16.resize(size_t(n_out) * size_t(r.H));
            std::ifstream bin(path, std::ios::binary);
            require(bool(bin.read(reinterpret_cast<char *>(bf16.data()), bf16.size() * sizeof(uint16_t))), "read bf16 spec");
        } else {
            auto img = load_image_or_raw(img_spec);
            bf16 = r.vision_engine.encode_rgb_bf16(img, n_out, &gh, &gw);
        }
        require(span_count == 0 || span_count == n_out, "vision token span_count mismatch");
        require(span_start >= 0 && span_start + n_out <= int(tokens.size()), "vision span out of range");
        std::vector<float> logits_out;
        r.h2d = r.d2h = 0;
        r.prefill_multimodal(tokens, {{span_start, n_out, gh, gw, std::move(bf16)}}, false, &logits_out, last_n);
        std::ofstream out(pargv[8], std::ios::binary | std::ios::trunc);
        require(bool(out), "cannot open mm-score output");
        out.write(reinterpret_cast<const char *>(logits_out.data()), logits_out.size() * sizeof(float));
        require(bool(out), "failed writing mm-score output");
        auto inv_now = pdx::backend::query_device_inventory(r.inventory.device_index);
        std::cout << "{\"n_out\":" << n_out << ",\"grid_h\":" << gh << ",\"grid_w\":" << gw
                  << ",\"eval_rows\":" << (logits_out.size() / size_t(r.S.vocab_size))
                  << ",\"h2d_bytes\":" << r.h2d << ",\"d2h_bytes\":" << r.d2h
                  << ",\"free_vram_bytes\":" << inv_now.free_vram_bytes << "}\n";
    } else if (sub == "mm-generate") {
        require(pargc == 10, "vision-eval mm-generate TOKENS.i32 IMAGE_SPEC SPAN_START LENGTH K full|hot");
        Tokens tokens = read_i32_tokens(pargv[4], r.S.vocab_size);
        auto start = Clock::now();
        auto img = load_image_or_raw(pargv[5]);
        auto loaded = Clock::now();
        int span_start = std::stoi(pargv[6]);
        int length = std::stoi(pargv[7]);
        int k = std::stoi(pargv[8]);
        string dm(pargv[9]);
        require(dm == "hot" || dm == "full", "unknown draft mode");
        int n_out = 0, gh = 0, gw = 0;
        auto bf16 = r.vision_engine.encode_rgb_bf16(img, n_out, &gh, &gw);
        auto encoded = Clock::now();
        int pos = int(tokens.size()) - 1;
        require(pos >= span_start + n_out, "prompt too short for visual span");
        Tokens pref_toks(tokens.begin(), tokens.begin() + pos);
        r.prefill_multimodal(pref_toks, {{span_start, n_out, gh, gw, std::move(bf16)}}, k > 0);
        r.fp32_state_pos = -1;
        r.upload((r.is_moe_qsa || r.is_muse_dflash) ? r.v2_ids : r.ids(), tokens.data() + pos, 1);
        r.host_last_tok = tokens[pos];
        r.host_prev1 = tokens[pos];
        if (r.is_muse_dflash)
            r.muse_df_ctx_synced = false;
        CU(pdx::backend::stream_sync(r.stream));
        auto decoded = Clock::now(), first = decoded;
        r.vision_engine.trace.upload_end();
        generate(r, tokens, length, k, dm == "hot", false, true, &first);
        if (r.vision_engine.trace.enabled) {
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            auto end = Clock::now();
            std::fprintf(stderr, R"(PDX_MM {"image_decode_ms":%.6f,"vit_wall_ms":%.6f,"trunk_wall_ms":%.6f,"ttft_ms":%.6f,"decode_ms":%.6f,"request_wall_ms":%.6f})" "\n",
                         ms(start, loaded), ms(loaded, encoded), ms(encoded, decoded), ms(start, first), ms(decoded, end), ms(start, end));
        }
    } else {
        require(false, "unknown vision-eval subcommand");
    }
}

} // namespace pdx::runtime

namespace pdx::encoder {
int run(int argc, char **argv);
#ifdef PDX_SERVER
int serve(const pdx::server::Options &opts);
#endif
} // namespace pdx::encoder

#ifdef PDX_SERVER
#include "../server/session.inc"
#endif

int main(int argc, char **argv) try {
    using namespace pdx::runtime;
    struct sigaction action{};
    action.sa_handler = [](int) { quitting = 1; };
    sigemptyset(&action.sa_mask);
    require(sigaction(SIGTERM, &action, nullptr) == 0 && sigaction(SIGINT, &action, nullptr) == 0,
            "cannot install stop handlers");
    if (argc >= 2 && string(argv[1]) == "--vision-worker") {
        const char *w_pdxv = nullptr;
        const char *w_dev = "auto";
        for (int i = 2; i < argc; ++i) {
            string a(argv[i]);
            if (a == "--vision" && i + 1 < argc)
                w_pdxv = argv[++i];
            else if (a == "--device" && i + 1 < argc)
                w_dev = argv[++i];
        }
        require(w_pdxv != nullptr, "--vision-worker requires --vision PATH.pdxv");
        int dev_idx = pdx::backend::resolve_device_selector(w_dev);
        auto w_inv = pdx::backend::query_device_inventory(dev_idx);
        pdx::backend::Stream ws{};
        CU(pdx::backend::stream_create_nonblocking(&ws));
        pdx::vision::VisionEngine ve{};
        int rc = ve.run_worker_loop(w_pdxv, ws, w_inv.pci_bdf);
        (void)pdx::backend::stream_destroy(ws);
        return rc;
    }
    if (argc >= 2 && string(argv[1]) == "--embed")
        return pdx::encoder::run(argc, argv);
#ifdef PDX_SERVER
    if (argc >= 2 && string(argv[1]) == "--serve")
        return serve_main(argc, argv);
    if (argc >= 4 && string(argv[1]) == "--render-chat") {
        std::string resolved_family;
        if (argc == 4) {
            return pdx::server::render_chat_cli(argv[2], argv[3], nullptr);
        } else if (argc == 5) {
            resolved_family = pdx::MappedPdxImage::read_chat_template_family(argv[3]);
            return pdx::server::render_chat_cli(argv[2], argv[4], resolved_family.c_str());
        } else if (argc == 6 && string(argv[3]) == "--model") {
            resolved_family = pdx::MappedPdxImage::read_chat_template_family(argv[4]);
            return pdx::server::render_chat_cli(argv[2], argv[5], resolved_family.c_str());
        }
        require(false, "usage: paradox-run --render-chat auto|qwen35|qwen4|muse_atem|gemma4_unified [--model IMAGE.pdx] TOKENIZER.json");
    }
#endif
    pdx::backend::profiler_init_roi();

    const char *profile_path = nullptr;
    const char *expect_sha = "";
    const char *inventory_out = nullptr;
    const char *dump_arena_map_path = nullptr;
    const char *cli_pdxe = nullptr;
    const char *cli_vision = nullptr;
    const char *cli_vision_device = "same";
    bool allow_pdxv_dev_mismatch = false;
    pdx::PdxeResidency cli_pdxe_mode = pdx::PdxeResidency::Host;
    size_t vram_reserve_mib = 0;
    int requested_device = -1;
    long long simulate_avail_mib = -1;
    bool inventory_only = false;
    bool verify_pdxe_sha = false;
#ifdef PDX_SERVER
    pdx::sampling::Params cli_sampling{};
    bool has_cli_sampling = false;
#endif
    int cli_context = 0;
    const char *cli_depth = nullptr;
    bool cli_coexist = false;
    int cli_prefill_chunk = 0;
    int cli_yield_budget_ms = 0;
    int cli_yield_us = 0;
    float cli_spec_p_min = 0.0f;
    int cli_cache_policy = -2;
    int cli_kpool_bf16 = -1;
    int cli_kv_bits = 0;
    int cli_mtp_ring = -1;
    int cli_spec_mode = -1;
    int cli_spec_k = -1;
    int cli_spec_max_k = 8;
    const char *cli_dump_qsa_topk = nullptr;
    std::vector<char *> pos_args;
    pos_args.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        string a(argv[i]);
        if (a == "--profile") {
            require(i + 1 < argc, "--profile requires path");
            profile_path = argv[++i];
        } else if (a == "--vram-reserve-mib") {
            require(i + 1 < argc, "--vram-reserve-mib requires integer");
            long long val = std::stoll(argv[++i]);
            require(val >= 0, "invalid --vram-reserve-mib");
            vram_reserve_mib = size_t(val);
        } else if (a == "--expect-sha256") {
            require(i + 1 < argc, "--expect-sha256 requires hex digest");
            expect_sha = argv[++i];
        } else if (a == "--inventory") {
            inventory_only = true;
        } else if (a == "--inventory-out") {
            require(i + 1 < argc, "--inventory-out requires path");
            inventory_out = argv[++i];
        } else if (a == "--spec-depth") {
            require(!cli_depth && i + 1 < argc, "--spec-depth requires one value");
            cli_depth = argv[++i];
        } else if (a == "--ctx-size") {
            require(i + 1 < argc, "--ctx-size requires a positive integer");
            string value(argv[++i]);
            size_t used = 0;
            cli_context = std::stoi(value, &used);
            require(used == value.size() && cli_context > 0, "invalid context size");
        } else if (a == "--dump-arena-map") {
            require(i + 1 < argc, "--dump-arena-map requires path or -");
            dump_arena_map_path = argv[++i];
        } else if (a == "--device") {
            require(i + 1 < argc, "--device requires auto|ordinal|backend:ordinal|PCI_BDF");
            requested_device = pdx::backend::resolve_device_selector(argv[++i]);
        } else if (a == "--vision") {
            require(i + 1 < argc, "--vision requires path");
            cli_vision = argv[++i];
        } else if (a == "--vision-device") {
            require(i + 1 < argc, "--vision-device requires device selector");
            cli_vision_device = argv[++i];
        } else if (a == "--allow-pdxv-dev-mismatch") {
            allow_pdxv_dev_mismatch = true;
        } else if (a == "--pdxe") {
            require(i + 1 < argc, "--pdxe requires path");
            cli_pdxe = argv[++i];
        } else if (a == "--pdxe-vram") {
            cli_pdxe_mode = pdx::PdxeResidency::Vram;
        } else if (a == "--pdxe-demand-paged") {
            cli_pdxe_mode = pdx::PdxeResidency::DemandPaged;
        } else if (a == "--pdxe-mode") {
            require(i + 1 < argc, "--pdxe-mode requires host|demand-paged|vram|auto");
            cli_pdxe_mode = pdx::parse_pdxe_residency(argv[++i]);
        } else if (a == "--verify-pdxe-sha") {
            verify_pdxe_sha = true;
        } else if (a == "--simulate-mem-available-mib") {
            require(i + 1 < argc, "--simulate-mem-available-mib requires integer");
            simulate_avail_mib = std::stoll(argv[++i]);
            require(simulate_avail_mib >= 0, "invalid --simulate-mem-available-mib");
        } else if (a == "--coexist") {
            cli_coexist = true;
        } else if (a == "--prefill-chunk") {
            require(i + 1 < argc, "--prefill-chunk requires integer");
            cli_prefill_chunk = std::stoi(argv[++i]);
        } else if (a == "--yield-budget-ms") {
            require(i + 1 < argc, "--yield-budget-ms requires integer");
            cli_yield_budget_ms = std::stoi(argv[++i]);
        } else if (a == "--coexist-yield-us") {
            require(i + 1 < argc, "--coexist-yield-us requires integer");
            cli_yield_us = std::stoi(argv[++i]);
        } else if (a == "--spec-p-min") {
            require(i + 1 < argc, "--spec-p-min requires float");
            cli_spec_p_min = std::stof(argv[++i]);
            require(cli_spec_p_min >= 0.f && cli_spec_p_min <= 1.f, "invalid --spec-p-min");
        } else if (a == "--weight-cache-policy") {
            require(i + 1 < argc, "--weight-cache-policy requires auto|temporal|slc|glc-slc|mall-noalloc");
            cli_cache_policy = pdx::parse_weight_cache_policy(argv[++i]);
            require(cli_cache_policy >= -1, "invalid --weight-cache-policy");
        } else if (a == "--qsa-kpool") {
            require(i + 1 < argc, "--qsa-kpool requires bf16|fp32");
            cli_kpool_bf16 = pdx::parse_qsa_kpool_bf16(argv[++i]);
            require(cli_kpool_bf16 >= 0, "invalid --qsa-kpool (expected bf16|fp32)");
        } else if (a == "--kv-quant") {
            require(i + 1 < argc, "--kv-quant requires fp16|q8|q4");
            cli_kv_bits = pdx::parse_kv_quant_bits(argv[++i]);
            require(cli_kv_bits != 0, "invalid --kv-quant (expected fp16|q8|q4)");
        } else if (a == "--mtp-ring") {
            require(i + 1 < argc, "--mtp-ring requires full|8k|16k|32k|64k");
            cli_mtp_ring = pdx::parse_mtp_ring_tokens(argv[++i]);
            require(cli_mtp_ring >= 0, "invalid --mtp-ring (expected full|8k|16k|32k|64k)");
        } else if (a == "--spec-mode") {
            require(i + 1 < argc, "--spec-mode requires off|fixed|adaptive");
            cli_spec_mode = pdx::parse_spec_mode(argv[++i]);
            require(cli_spec_mode >= 0, "invalid --spec-mode (expected off|fixed|adaptive)");
        } else if (a == "--spec-k") {
            require(i + 1 < argc, "--spec-k requires integer 0..15");
            cli_spec_k = std::stoi(argv[++i]);
            require(cli_spec_k >= 0 && cli_spec_k <= 15, "invalid --spec-k (expected 0..15)");
        } else if (a == "--spec-max-k") {
            require(i + 1 < argc, "--spec-max-k requires integer 0..15");
            cli_spec_max_k = std::stoi(argv[++i]);
            require(cli_spec_max_k >= 0 && cli_spec_max_k <= 15, "invalid --spec-max-k (expected 0..15)");
        } else if (a == "--dump-qsa-topk") {
            require(i + 1 < argc, "--dump-qsa-topk requires output path");
            cli_dump_qsa_topk = argv[++i];
#ifdef PDX_SERVER
        } else if (a == "--temperature") {
            require(i + 1 < argc, "--temperature requires float");
            cli_sampling.temperature = std::stof(argv[++i]);
            has_cli_sampling = true;
        } else if (a == "--top-p") {
            require(i + 1 < argc, "--top-p requires float");
            cli_sampling.top_p = std::stof(argv[++i]);
            has_cli_sampling = true;
        } else if (a == "--top-k") {
            require(i + 1 < argc, "--top-k requires int");
            cli_sampling.top_k = std::stoi(argv[++i]);
            has_cli_sampling = true;
        } else if (a == "--presence-penalty") {
            require(i + 1 < argc, "--presence-penalty requires float");
            cli_sampling.presence = std::stof(argv[++i]);
            has_cli_sampling = true;
        } else if (a == "--frequency-penalty") {
            require(i + 1 < argc, "--frequency-penalty requires float");
            cli_sampling.frequency = std::stof(argv[++i]);
            has_cli_sampling = true;
        } else if (a == "--repetition-penalty") {
            require(i + 1 < argc, "--repetition-penalty requires float");
            cli_sampling.repetition = std::stof(argv[++i]);
            has_cli_sampling = true;
        } else if (a == "--seed") {
            require(i + 1 < argc, "--seed requires uint64");
            cli_sampling.seed = std::stoull(argv[++i]);
            has_cli_sampling = true;
#endif
        } else {
            pos_args.push_back(argv[i]);
        }
    }

    if (cli_coexist && cli_prefill_chunk == 0)
        cli_prefill_chunk = Runtime::default_coexist_chunk;
    if (cli_coexist && cli_yield_budget_ms == 0)
        cli_yield_budget_ms = 16;
    if (cli_prefill_chunk != 0)
        require(cli_prefill_chunk >= 64 && cli_prefill_chunk <= 512 && (cli_prefill_chunk % 64 == 0),
                "invalid --prefill-chunk");
    require(cli_yield_budget_ms >= 0 && cli_yield_us >= 0, "invalid coexist budget");

#ifdef PDX_SERVER
    require(std::abs(cli_sampling.presence) <= 2.f && std::abs(cli_sampling.frequency) <= 2.f &&
                cli_sampling.repetition > 0.f && cli_sampling.temperature >= 0.f && cli_sampling.top_k >= 0 &&
                cli_sampling.top_k <= pdx::gemma::vocab && cli_sampling.top_p > 0.f &&
                cli_sampling.top_p <= 1.f,
            "invalid CLI sampling parameter");
#endif

    if (inventory_only) {
        pdx::DeviceInventory inv;
        validate_preflight(profile_path, inventory_out, inv, true, requested_device, 0, simulate_avail_mib);
        return 0;
    }

    int pargc = int(pos_args.size());
    char **pargv = pos_args.data();
    require(pargc >= 3,
            "usage: paradox-run [--profile P.json] [--vram-reserve-mib N] [--device auto|N] [--pdxe FILE] IMAGE init | score PANEL LOGITS [FROM UNTIL] | generate TOKENS.i32 LENGTH K full|hot [eager]");
    string mode = pargv[2];
    {
        Runtime r(pargv[1], profile_path, vram_reserve_mib, expect_sha, inventory_out,
                  requested_device, cli_pdxe, verify_pdxe_sha, simulate_avail_mib, cli_pdxe_mode, cli_context,
                  cli_cache_policy, cli_kpool_bf16, cli_dump_qsa_topk, cli_kv_bits, cli_mtp_ring);
        require(!r.is_gemma || mode == "init" || mode == "generate" || mode == "score" ||
                mode == "panel-generate" || mode == "gemma-mm-eval" || mode == "gemma-mm-logits" ||
                mode == "gemma-check" || mode == "gemma-depth" || mode == "gemma-calibrate" ||
                mode == "gemma-replay", "unsupported Gemma command");
        require(!cli_depth || (r.is_gemma && (mode == "generate" || mode == "panel-generate")),
                "--spec-depth requires Gemma generation");
        require(!(cli_spec_mode == 2 && cli_spec_k >= 0), "conflicting --spec-mode adaptive and --spec-k");
        require(!(cli_spec_mode == 0 && cli_spec_k > 0), "conflicting --spec-mode off and --spec-k > 0");
        require(cli_spec_mode != 2 || pdx::supports_adaptive_spec_mode(r.is_moe_qsa, r.is_gemma),
                "--spec-mode adaptive requires Qwen4 QSA or Gemma");
        r.spec_max_k = cli_spec_max_k;
        auto parse_k = [&](const char *raw) {
            if (!raw) {
                if (cli_depth) return pdx::gemma::parse_depth(cli_depth);
                if (cli_spec_mode == 0) return 0;
                if (cli_spec_mode == 2) {
                    require(r.is_moe_qsa || r.is_gemma, "--spec-mode adaptive requires Qwen4 QSA or Gemma");
                    return r.is_gemma ? -1 : -2;
                }
                if (cli_spec_k >= 0) return cli_spec_k;
                if (cli_spec_mode == 1) return r.is_muse_dflash || r.is_gemma ? 4 : ((!r.is_moe_qsa && r.H <= 2048) ? 4 : 6);
                return pdx::gemma::parse_depth("auto");
            }
            require(!cli_depth, "choose either --spec-depth or positional K");
            require(cli_spec_k < 0, "choose either --spec-k or positional K");
            if (r.is_gemma && string(raw) == "auto") return -1;
            if (r.is_moe_qsa && (string(raw) == "adaptive" || string(raw) == "auto")) {
                require(cli_spec_mode < 0 || cli_spec_mode == 2, "positional adaptive conflicts with --spec-mode");
                return -2;
            }
            size_t end = 0;
            int k = std::stoi(raw, &end);
            require(end == std::strlen(raw) && k >= 0, "invalid draft depth");
            require(cli_spec_mode != 0 || k == 0, "--spec-mode off requires K=0");
            require(cli_spec_mode != 2, "--spec-mode adaptive conflicts with fixed positional K");
            return k;
        };
        r.spec_p_min = cli_spec_p_min;
        r.coexist.enabled = cli_coexist;
        r.coexist.prefill_chunk = cli_prefill_chunk ? cli_prefill_chunk : 512;
        r.coexist.yield_budget_ms = cli_yield_budget_ms;
        r.coexist.yield_us = cli_yield_us;
#ifdef PDX_SERVER
        r.coexist.poll_interrupt = cli_coexist;
#endif
        if (r.use_replay)
            r.initialize_dispatch(mode == "score" || mode == "perplexity");
        if (dump_arena_map_path != nullptr) {
            std::string js = r.dump_arena_map_json();
            if (std::string(dump_arena_map_path) == "-") {
                std::cout << js << "\n" << std::flush;
            } else {
                std::ofstream am(dump_arena_map_path, std::ios::trunc);
                require(bool(am), "cannot open --dump-arena-map output");
                am << js << "\n";
                require(bool(am), "failed writing --dump-arena-map output");
            }
        }
        if (cli_vision != nullptr)
            r.init_vision(cli_vision, cli_vision_device, allow_pdxv_dev_mismatch, argv[0]);
        try {
        if (cli_coexist && mode != "init")
            r.warmup_coexist();
#ifdef PDX_SERVER
        if (has_cli_sampling) {
            require(cli_sampling.top_k <= r.S.vocab_size, "top-k exceeds vocabulary");
            r.configure_sampler(cli_sampling);
        }
        if (mode == "penalty-suite")
            penalty_suite(r, pargc, pargv);
        else
#endif
        if (mode == "init") {
#ifndef PDX_NO_QUALIFY
        } else if (mode == "qwen9b-depth") {
            require(r.is_qwen9b && pargc == 4, "qwen9b-depth PANEL");
            qwen9b_depth(r, panel(pargv[3], r.S.vocab_size));
        } else if (mode == "qwen9b-replay") {
            require(r.is_qwen9b && pargc == 5, "qwen9b-replay PANEL K");
            qwen9b_replay(r, panel(pargv[3], r.S.vocab_size), std::stoi(pargv[4]));
        } else if (mode == "qwen9b-oracle") {
            require(r.is_qwen9b && pargc == 6, "qwen9b-oracle PANEL DEPTH OUT.f32");
            qwen9b_oracle(r, panel(pargv[3], r.S.vocab_size), std::stoi(pargv[4]), pargv[5]);
        } else if (mode == "gemma-replay") {
            require(r.is_gemma && pargc == 5, "gemma-replay requires PANEL K");
            gemma_replay(r, panel(pargv[3], r.S.vocab_size), parse_k(pargv[4]));
        } else if (mode == "gemma-calibrate") {
            require(r.is_gemma && (pargc == 4 || (pargc == 5 && string(pargv[4]) == "auto")) &&
                    r.config.temperature == 0 && !r.config.penalties(), "gemma-calibrate requires a greedy prompt pack");
            gemma_calibrate(r, pargv[3], pargc == 5);
        } else if (mode == "gemma-check" || mode == "gemma-depth") {
            require(r.is_gemma && pargc == 4, "Gemma diagnostic requires PANEL");
            auto rows = panel(pargv[3], r.S.vocab_size);
            if (mode == "gemma-check")
                gemma_check(r, rows);
            else
                gemma_depth(r, rows);
#endif
        } else if (mode == "gemma-mm-logits") {
#ifndef PDX_NO_QUALIFY
            require(r.is_gemma && r.mm.active() && pargc == 5, "gemma-mm-logits MANIFEST OUTDIR requires --vision");
            pdx::gemma_mm::logits(r.mm, pargv[3], pargv[4],
                [&](const Tokens &tokens, int first, int n, const float *soft, bool vision, float *dst) {
                    r.reset();
                    fill(r, tokens, first, false);
                    r.gemma_pref(tokens.data() + first, n, first, soft, vision);
                    gemma_append(r, tokens, int(tokens.size()));
                    r.gemma_head(r.last(), 1);
                    CU(pdx::backend::memcpy_d2h_async(dst, r.logit_buffer(), size_t(pdx::gemma::vocab) * 4, r.stream));
                    CU(pdx::backend::stream_sync(r.stream));
                });
#else
            require(false, "gemma-mm-logits disabled (PARADOX_QUALIFY=0)");
#endif
        } else if (mode == "gemma-mm-eval") {
            require(r.is_gemma && r.mm.active() && pargc == 5, "gemma-mm-eval MANIFEST OUTDIR requires --vision");
            pdx::gemma_mm::evaluate(r.mm, pargv[3], pargv[4]);
        } else if (mode == "vision-eval") {
            run_vision_eval(r, pargc, pargv);
        } else if (mode == "score") {
            require(pargc == 5 || pargc == 7, "score PANEL LOGITS [FROM UNTIL]");
            int from = pargc == 7 ? std::stoi(pargv[5]) : 0, end = pargc == 7 ? std::stoi(pargv[6]) : 64;
            require(from >= 0 && from < end && end <= 64, "invalid panel range");
            score(r, panel(pargv[3], r.S.vocab_size), pargv[4], from, end);
#ifndef PDX_NO_QUALIFY
        } else if (mode == "muse-trace") {
            muse_trace_run(r, pargc, pargv);
        } else if (mode == "muse-projections") {
            muse_trace_projections(r);
        } else if (mode == "muse-cache-parity") {
            muse_cache_parity(r, pargc, pargv);
        } else if (mode == "muse-cache-isolate") {
            muse_cache_isolate(r, pargc, pargv);
#endif
        } else if (mode == "prefill-parity") {
            require(pargc == 4 || pargc == 5, "prefill-parity TOKENS.i32 [OUT_LOGITS.f32]");
            require(r.is_muse_dflash, "prefill-parity requires Muse DFlash model");
            Tokens tokens = read_i32_tokens(pargv[3], r.S.vocab_size);
            require(!tokens.empty() && tokens.size() <= size_t(r.RING), "invalid prefill-parity token count");
            const int mv = r.S.vocab_size;
            std::vector<float> ref_logits(mv), chk_logits(mv);
            r.reset();
            for (size_t p = 0; p < tokens.size(); ++p)
                r.muse_pref(tokens.data() + p, 1, int(p), false);
            {
                size_t l_off = r.muse_stage_off;
                float *tl = r.muse_ws<float>(l_off, size_t(mv));
                r.muse_logits_into(r.v2_target_h, 1, false, true, tl, nullptr, 0, l_off);
                CU(pdx::backend::memcpy_d2h_async(ref_logits.data(), tl, ref_logits.size() * sizeof(float), r.stream));
                CU(pdx::backend::stream_sync(r.stream));
            }
            r.reset();
            int last_row = r.muse_pref(tokens.data(), int(tokens.size()), 0, false);
            require(last_row == int((tokens.size() - 1) % 64), "chunked prefill final row mismatch");
            {
                size_t l_off = r.muse_stage_off;
                float *tl = r.muse_ws<float>(l_off, size_t(mv));
                r.muse_logits_into(r.v2_target_h + size_t(last_row) * r.H, 1, false, true, tl, nullptr, 0, l_off);
                CU(pdx::backend::memcpy_d2h_async(chk_logits.data(), tl, chk_logits.size() * sizeof(float), r.stream));
                CU(pdx::backend::stream_sync(r.stream));
            }
            int top1_ref = 0, top1_chk = 0;
            double max_abs = 0.0, sum_abs = 0.0, dot = 0.0, nr = 0.0, nc = 0.0;
            for (int v = 0; v < mv; ++v) {
                if (ref_logits[v] > ref_logits[top1_ref]) top1_ref = v;
                if (chk_logits[v] > chk_logits[top1_chk]) top1_chk = v;
                double a = double(ref_logits[v]), b = double(chk_logits[v]);
                double d = std::fabs(a - b);
                if (d > max_abs) max_abs = d;
                sum_abs += d;
                dot += a * b;
                nr += a * a;
                nc += b * b;
            }
            double cosine = dot / std::max(1e-12, std::sqrt(nr) * std::sqrt(nc));
            if (pargc == 5) {
                std::ofstream out(pargv[4], std::ios::binary | std::ios::trunc);
                require(bool(out), "cannot open prefill-parity logits output");
                out.write(reinterpret_cast<const char *>(chk_logits.data()), chk_logits.size() * sizeof(float));
                require(bool(out), "failed writing prefill-parity logits output");
            }
            std::cout << "{\"length\":" << tokens.size()
                      << ",\"last_row\":" << last_row
                      << ",\"coexist\":" << (cli_coexist ? "true" : "false")
                      << ",\"top1_ref\":" << top1_ref
                      << ",\"top1_chunked\":" << top1_chk
                      << ",\"top1_match\":" << (top1_ref == top1_chk ? "true" : "false")
                      << ",\"max_abs_diff\":" << max_abs
                      << ",\"mean_abs_diff\":" << (sum_abs / double(mv))
                      << ",\"cosine\":" << cosine << "}\n" << std::flush;
        } else if (mode == "rollback") {
            require(pargc == 5 || pargc == 6, "rollback PANEL POSITION [MAX_K]");
            Tokens tokens;
            for (auto &row : panel(pargv[3], r.S.vocab_size)) {
                tokens.insert(tokens.end(), row.ids.begin(), row.ids.end());
                tokens.push_back(r.S.vocab_size > 240000 ? 248044 : 200008);
                tokens.push_back(198);
            }
            int pos = std::stoi(pargv[4]);
            int max_k = (pargc == 6) ? std::stoi(pargv[5]) : 8;
            if (pos <= r.RING + KEY_SEG && pos >= int(tokens.size())) {
                auto sources = tokens;
                while (tokens.size() <= size_t(pos))
                    tokens.insert(tokens.end(), sources.begin(), sources.end());
            }
            check_rollback(r, tokens, pos, max_k);
        } else if (mode == "profile-prefill") {
            require(pargc == 5, "profile-prefill PANEL DEPTH");
            Tokens tokens;
            for (auto &row : panel(pargv[3], r.S.vocab_size)) {
                tokens.insert(tokens.end(), row.ids.begin(), row.ids.end());
                tokens.push_back(r.S.vocab_size > 240000 ? 248044 : 200008);
                tokens.push_back(198);
            }
            int depth = std::stoi(pargv[4]), pos = depth - 512;
            require(pos >= 0 && depth <= r.RING && depth <= int(tokens.size()), "invalid depth");
            fill(r, tokens, pos, false);
            pdx::backend::profiler_start();
            auto begin = Clock::now();
            r.pref(tokens.data() + pos, 512, pos, false);
            r.logits(r.is_moe_qsa || r.is_muse_dflash ? r.target_h() + (r.is_muse_dflash ? 63 : 511) * r.H : r.last(), 1, false, false, r.top());
            CU(pdx::backend::stream_sync(r.stream));
            std::cout << std::chrono::duration<double>(Clock::now() - begin).count() << " seconds\n";
            pdx::backend::profiler_stop();
        } else if (mode == "bench") {
            require(pargc == 5, "bench PANEL DEPTH");
            bench(r, panel(pargv[3], r.S.vocab_size), std::stoi(pargv[4]));
        } else if (mode == "stochastic-bench") {
            require(pargc == 5, "stochastic-bench PANEL DEPTH");
            stochastic_bench(r, panel(pargv[3], r.S.vocab_size), std::stoi(pargv[4]));
        } else if (mode == "panel-generate") {
            const bool can_omit = r.is_gemma || cli_spec_mode >= 0 || cli_spec_k >= 0;
            require(pargc == 8 || (can_omit && pargc == 7), "panel-generate PANEL COUNT LENGTH [K] full|hot");
            auto rows = panel(pargv[3], r.S.vocab_size);
            int cnt = std::stoi(pargv[4]);
            int len = std::stoi(pargv[5]);
            int k = parse_k(pargc == 8 ? pargv[6] : nullptr);
            string dm(pargv[pargc-1]);
            require(cnt >= 1 && cnt <= int(rows.size()) && (dm == "hot" || dm == "full"), "invalid panel-generate");
            const char *junction = cli_coexist ? std::getenv("PDX_PANEL_HOTSPOT") : nullptr;
            for (int row = 0; row < cnt; ++row) {
                panel_cooldown(junction);
                generate(r, rows[row].ids, len, k, dm == "hot", true, false);
            }
        } else if (mode == "perplexity") {
            require(pargc >= 4 && pargc <= 6, "perplexity TOKENS.i32 [CTX_LEN] [STRIDE]");
            size_t n = std::filesystem::file_size(pargv[3]);
            require(n && n % 4 == 0, "invalid token file");
            Tokens tokens(n / 4);
            std::ifstream in(pargv[3], std::ios::binary);
            require(bool(in.read(reinterpret_cast<char *>(tokens.data()), n)), "read corpus tokens");
            for (int t : tokens)
                require(t >= 0 && t < r.S.vocab_size, "invalid corpus token");
            int ctx_len = (pargc >= 5) ? std::stoi(pargv[4]) : 512;
            int stride = (pargc == 6) ? std::stoi(pargv[5]) : ctx_len;
            perplexity(r, tokens, ctx_len, stride);
        } else if (mode == "generate" || mode == "suite") {
            const bool omit_k = (r.is_gemma || cli_spec_mode >= 0 || cli_spec_k >= 0) && pargc >= 6 &&
                                (string(pargv[5]) == "full" || string(pargv[5]) == "hot");
            const int draft_mode = omit_k ? 5 : 6;
            require((mode == "suite" && pargc == 5) ||
                    (mode == "generate" && (pargc == draft_mode+1 || pargc == draft_mode+2)),
                    "generate TOKENS.i32 LENGTH [K] full|hot [eager]");
            size_t n = std::filesystem::file_size(pargv[3]);
            require(n && n % 4 == 0 && n / 4 <= size_t(r.context_limit()), "invalid token file");
            Tokens tokens(n / 4);
            std::ifstream in(pargv[3], std::ios::binary);
            require(bool(in.read(reinterpret_cast<char *>(tokens.data()), n)), "read prompt");
            for (int t : tokens)
                require(t >= 0 && t < r.S.vocab_size, "invalid prompt token");
            if (mode == "suite")
                suite(r, tokens, std::stoi(pargv[4]));
            else {
                const string dm(pargv[draft_mode]);
                require(dm == "hot" || dm == "full", "unknown draft mode");
                generate(r, tokens, std::stoi(pargv[4]), parse_k(omit_k ? nullptr : pargv[5]),
                         dm == "hot", pargc == draft_mode+1);
            }
        } else
            throw std::runtime_error("unknown command");
        check_stop();
        r.flush_qsa_topk();
        if (r.is_gemma) {
            r.gemma_canaries(false);
            std::cerr << "Gemma fences intact\n";
        }
        if (r.use_replay)
            r.finish_dispatch();
    } catch (const std::exception &e) {
        if (r.use_replay && !quitting) {
            std::cerr << "PDX_WORKER_FAILURE " << e.what() << std::endl;
            Runtime::qualify_barrier("PDX_MEASUREMENT_FAILED", "release");
        }
        throw;
    }
    }
    return 0;
} catch (const pdx::runtime::PreflightFailure &e) {
    std::cerr << e.what() << "\n";
    return 2;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
