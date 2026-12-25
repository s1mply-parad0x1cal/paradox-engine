#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define PDX_HD __host__ __device__
#else
#define PDX_HD
#endif

namespace pdx {

constexpr int K_TILE = 8;
constexpr int MAX_SECTIONS = 4;

struct Section {
    const uint32_t *words;
    const uint16_t *scales;
    int rows, rate;
};

// Section rows are concatenated in logical projection order. Optional row IDs
// scatter hot/cold vocabulary bands into canonical token order at the store.
struct Projection {
    Section section[MAX_SECTIONS];
    int sections, rows, blocks, split;
    const int *row_ids;
    int *x;
    float *dx;
    float *output, *workspace;
    int *audit; // Optional [K block, section, token, lane] mid-super-tile dots.
};

struct Geometry {
    int threads, tiles, split, rate;
    size_t workspace_bytes;
};

struct Resources {
    int threads, smem, regs, local, ctas;
};

struct Cursor {
    int pos, count, next, draft_base;
};

struct Verdict {
    int count, ids[9];
};
static_assert(sizeof(Verdict) == 40);

struct MuseVerdict {
    int count, ids[16];
};
static_assert(sizeof(MuseVerdict) == 68);

struct Slice {
    size_t offset, bytes;
};

struct TensorDesc {
    std::string name, matrix, group, kind, slab;
    int n = 0, k = 0, rate = 0, start = 0;
    int num_experts = 0, layer = -1;
    size_t offset = 0, scales = 0;
    size_t expert_stride_bytes = 0, expert_scale_offset = 0;
};

struct ModelShape {
    int hidden = 4096;
    int intermediate = 12288;
    int value_heads = 32;
    int key_heads = 16;
    int query_heads = 16;
    int kv_heads = 4;
    int context = 32768;
    int linear_layers = 24;
    int decoder_layers = 32;
    int shared_intermediate = 0;
    int moe_intermediate = 0;
    int num_experts = 0;
    int top_k = 0;
    int hc_streams = 1;
    int hc_rank = 0;
    int head_dim = 256;
    int rotary_dim = 64;
    int qsa_indexer_heads = 0;
    int qsa_indexer_dim = 0;
    int qsa_block_size = 0;
    int qsa_topk_blocks = 0;
    int vocab_size = 248320;
    bool tie_word_embeddings = false;
    int sliding_window = 0;
    double rope_theta = 0.0;
    float qk_scale_factor = 1.0f;
    float input_embd_rms_eps = 0.0f;
    float pre_norm_eps = 1e-6f;
    float post_norm_eps = 1e-6f;
    bool zero_centered_layer_norms = false;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;
    int dflash_layers = 0;
    int dflash_block_size = 0;
    int dflash_mask_token_id = 0;
    int dflash_nq = 0;
    int dflash_nkv = 0;
    int dflash_tap_count = 0;
    int dflash_taps[8]{};

    PDX_HD constexpr int key_width() const { return key_heads * 128; }
    PDX_HD constexpr int value_width() const { return value_heads * 128; }
    PDX_HD constexpr int query_width() const { return query_heads * head_dim; }
    PDX_HD constexpr int kv_width() const { return kv_heads * head_dim; }
    PDX_HD constexpr int conv_width() const { return 2 * key_width() + value_width(); }
    PDX_HD constexpr int qkvz() const { return conv_width() + value_width(); }
    PDX_HD constexpr int gated_qkv() const { return 2 * query_width() + 2 * kv_width(); }
    PDX_HD constexpr int value_group() const { return value_heads / key_heads; }
    PDX_HD constexpr int query_group() const { return query_heads / kv_heads; }
    PDX_HD constexpr int prefill_queries() const { return query_group() == 6 ? 8 : 16; }
    PDX_HD constexpr int gdn_state_size() const { return value_heads * 128 * 128; }
    PDX_HD constexpr int gdn_conv_size() const { return 3 * conv_width(); }
};

// Absolute positions remain unwrapped for RoPE and causal masking. Only
// physical KV addressing wraps, including at non-power-of-two capacities.
PDX_HD constexpr unsigned qwen_ring_row(unsigned absolute, unsigned context) {
    return absolute < context ? absolute : absolute % context;
}

struct AttnShape {
    int query_heads = 16;
    int kv_heads = 4;
    int context = 32768;
    int head_dim = 256;
    int rotary_dim = 64;

    PDX_HD constexpr int query_width() const { return query_heads * head_dim; }
    PDX_HD constexpr int kv_width() const { return kv_heads * head_dim; }
    PDX_HD constexpr int gated_qkv() const { return 2 * query_width() + 2 * kv_width(); }
    PDX_HD constexpr int query_group() const { return query_heads / kv_heads; }
    PDX_HD constexpr int prefill_queries() const { return query_group() == 6 ? 8 : 16; }
};

constexpr int kMaxHidden = 5120;
constexpr int kMaxKvHeads = 4;

namespace runtime::shape {
// Default 9B shape constants used by standalone primitive tests.
constexpr int hidden = 4096, intermediate = 12288, value_heads = 32, key_heads = 16;
constexpr int query_heads = 16, kv_heads = 4, context = 32768, linear_layers = 24, decoder_layers = 32;
constexpr int key_width = key_heads * 128, value_width = value_heads * 128;
constexpr int query_width = query_heads * 256, kv_width = kv_heads * 256;
constexpr int conv_width = 2 * key_width + value_width, qkvz = conv_width + value_width;
constexpr int gated_qkv = 2 * query_width + 2 * kv_width;
constexpr int value_group = value_heads / key_heads, query_group = query_heads / kv_heads;
constexpr int prefill_queries = 16;
} // namespace runtime::shape

} // namespace pdx
