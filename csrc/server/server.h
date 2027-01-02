#pragma once
#include <csignal>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include "sampling.h"
namespace pdx::server {
extern volatile sig_atomic_t quitting;
bool interrupted();
void request_explicit_abort();
void clear_explicit_abort();
struct EngineInfo {
    bool encoder = false;
    bool vision_enabled = false;
    bool vision_local_arena = false;
    bool vision_offload = false;
    std::string backend;
    std::string arch;
    std::string device_bdf;
    std::string device_pseudonym;
    std::string model_id;
    std::string engram_mode;
    std::string vision_operator = "NONE";
    std::string vision_device_bdf;
    std::string vision_role = "none";
    int vision_worker_pid = 0;
    std::string spec_mode = "NONE";
    std::string chat_family = "NONE";
    uint64_t arena_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t engram_bytes = 0;
    uint64_t vision_arena_bytes = 0;
    int max_ctx = 0;
    int default_spec_k = 6;
    int device_ordinal = 0;
};
struct MultimodalImageInput {
    int span_start = 0;
    int n_tokens = 0;
    int grid_h = 0;
    int grid_w = 0;
    int raw_width = 0;
    int raw_height = 0;
    uint8_t image_sha256[32]{};
    const uint8_t *rgb_data = nullptr;
    size_t rgb_bytes = 0;
    int visual_token_budget = 0;
    const uint8_t *wav_data = nullptr;
    size_t wav_bytes = 0;
};
struct MultimodalBeginStats {
    int cached_tokens = 0;
    int visual_tokens = 0;
    int images_encoded = 0;
    int images_cached = 0;
    double vit_ms = 0.0;
    double audio_embed_ms = 0.0;
    double trunk_wall_ms = 0.0;
};
using PrefillProgressFn = void (*)(void *ctx, int pos, int chunk, int total);
struct Engine {
    virtual int begin(std::span<const int> prompt, int checkpoint, sampling::Params config, int k) = 0;
    virtual int begin_copy(std::span<const int>, int, int, bool) {
        throw std::runtime_error("copy retrieval requires Qwen3.5-9B");
    }
    virtual MultimodalBeginStats begin_multimodal(std::span<const int> prompt, int checkpoint,
                                                  std::span<const MultimodalImageInput> images,
                                                  sampling::Params config, int k) {
        MultimodalBeginStats s{};
        if (!images.empty())
            throw std::runtime_error("vision sidecar not loaded (--vision PATH.pdxv required)");
        s.cached_tokens = begin(prompt, checkpoint, config, k);
        return s;
    }
    virtual int next(int *ids) = 0;
    virtual int next_with_drafts(int *committed_ids, int * /*draft_ids*/, int *draft_count_out,
                                 size_t *step_h2d_out, bool /*capture_drafts*/) {
        if (draft_count_out)
            *draft_count_out = 0;
        if (step_h2d_out)
            *step_h2d_out = 0;
        return next(committed_ids);
    }
    virtual void set_prefill_progress(PrefillProgressFn /*fn*/, void * /*ctx*/) {}
    virtual int current_pos() const { return 0; }
    virtual int cached_prefix() const { return 0; }
    virtual bool has_vision() const { return false; }
    virtual int vision_image_token_id() const { return -1; }
    virtual void compute_image_grid(int /*height*/, int /*width*/, int &n_tok, int &gh, int &gw) const {
        n_tok = gh = gw = 0;
    }
    virtual EngineInfo info() const { return {}; }
    virtual std::string_view model_id() const = 0;
    virtual int max_context() const = 0;
    virtual std::string_view chat_template_family() const { return "qwen35"; }
    virtual int default_speculative_k() const { return 6; }
    virtual bool adaptive_active() const { return false; }
    virtual int adaptive_switches() const { return 0; }
    virtual int last_adaptive_k() const { return default_speculative_k(); }
    virtual const int *adaptive_depth_hist() const { return nullptr; }
    virtual ~Engine() = default;
};
struct Options {
    const char *image = nullptr, *tokenizer = nullptr, *profile = nullptr, *pdxe = nullptr;
    const char *pdxe_mode = "host";
    const char *render_chat_override = nullptr;
    const char *vision = nullptr;
    const char *vision_device = "same";
    const char *device_selector = nullptr;
    const char *self_exe = nullptr;
    bool allow_pdxv_dev_mismatch = false;
    int port = 0, context = 32768, device = -1;
    bool context_explicit = false;
    bool gemma_depth_option = false;
    int spec_mode = -1;
    int spec_max_k = 8;
    int default_spec_k = -1;
    float spec_p_min = 0.0f;
    int weight_cache_policy = -2;
    int qsa_kpool_bf16 = -1;
    int kv_quant_bits = 0;
    int mtp_ring_tokens = -1;
    size_t vram_reserve_mib = 0;
    bool coexist = false;
    int prefill_chunk = 0;
    int yield_budget_ms = 0;
    int coexist_yield_us = 0;
    int max_queue_depth = 8;
};
Options options(int argc, char **argv);
int listen_local(int port);
struct EmbeddingRequest {
    int fd, tokens, count, width;
    const int *ids, *splits;
    float *output;
    const MultimodalImageInput *images = nullptr;
    int image_count = 0;
    const int *item_image_offsets = nullptr;
    MultimodalBeginStats *mm_stats = nullptr;
};
using EmbedFn = bool (*)(void *, const EmbeddingRequest &);
void serve_embeddings(int fd, const Options &, const EngineInfo &, void *, EmbedFn);
void serve(int fd, Options opts, Engine *(*load)(Options &));
int render_chat_cli(const char *mode, const char *tokenizer_path, const char *image_path = nullptr);
} // namespace pdx::server
