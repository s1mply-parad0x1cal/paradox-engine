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
    int cache_policy = 0; // 0=temporal, 1=slc, 2=glc_slc, 3=mall_noalloc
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

constexpr int parse_weight_cache_policy(std::string_view s) {
    if (s == "auto" || s == "-1") return -1;
    if (s == "temporal" || s == "t0" || s == "0") return 0;
    if (s == "slc" || s == "nt-builtin" || s == "1") return 1;
    if (s == "glc-slc" || s == "glc_slc" || s == "2") return 2;
    if (s == "mall-noalloc" || s == "mall_noalloc" || s == "srd-noalloc" || s == "3") return 3;
    return -2;
}

constexpr int resolve_weight_cache_policy(int requested, std::string_view compiled_arch,
                                          std::string_view detected_arch = {}) {
    if (requested == -1)
        return (compiled_arch == "gfx1030" && (detected_arch.empty() || detected_arch == "gfx1030")) ? 3 : 0;
    return (requested >= 0 && requested <= 3) ? requested : 0;
}

constexpr const char *weight_cache_policy_name(int pol) {
    switch (pol) {
    case 1: return "slc";
    case 2: return "glc-slc";
    case 3: return "mall-noalloc";
    default: return "temporal";
    }
}

constexpr int parse_qsa_kpool_bf16(std::string_view s) {
    if (s == "bf16" || s == "bfloat16" || s == "1") return 1;
    if (s == "fp32" || s == "f32" || s == "float32" || s == "0") return 0;
    return -1;
}

PDX_HD constexpr size_t qsa_kv_row_bytes(int bits) {
    return bits == 16 ? 1024 : (bits == 4 ? 288 : 544);
}

constexpr int parse_kv_quant_bits(std::string_view s) {
    if (s == "fp16" || s == "f16" || s == "16") return 16;
    if (s == "q8" || s == "q8_0" || s == "8") return 8;
    if (s == "q4" || s == "q4_0" || s == "4") return 4;
    return 0;
}

constexpr const char *kv_quant_bits_name(int bits) {
    return bits == 16 ? "fp16" : (bits == 4 ? "q4" : "q8");
}

// Returns 0 for full target history, positive multiple of 4 (512..262144) for bounded MTP, or -1 on error.
constexpr int parse_mtp_ring_tokens(std::string_view s) {
    if (s == "full" || s == "0") return 0;
    if (s == "4k" || s == "4K" || s == "4096") return 4096;
    if (s == "8k" || s == "8K" || s == "8192") return 8192;
    if (s == "16k" || s == "16K" || s == "16384") return 16384;
    if (s == "32k" || s == "32K" || s == "32768") return 32768;
    if (s == "64k" || s == "64K" || s == "65536") return 65536;
    if (s == "128k" || s == "128K" || s == "131072") return 131072;
    if (s == "256k" || s == "256K" || s == "262144") return 262144;
    if (s.empty()) return -1;
    int mult = 1;
    if (s.back() == 'k' || s.back() == 'K') {
        mult = 1024;
        s.remove_suffix(1);
        if (s.empty()) return -1;
    }
    long long v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return -1;
        v = v * 10 + (c - '0');
        if (v * mult > 262144) return -1;
    }
    long long tok = v * mult;
    if (tok < 512 || tok > 262144 || (tok % 4) != 0) return -1;
    return static_cast<int>(tok);
}

PDX_HD constexpr int effective_mtp_ring(int target_ctx, int requested_mtp_ring) {
    return (requested_mtp_ring <= 0 || requested_mtp_ring >= target_ctx) ? target_ctx : requested_mtp_ring;
}

// Returns 0 for off, 1 for fixed, 2 for adaptive, or -2 on invalid input.
constexpr int parse_spec_mode(std::string_view s) {
    if (s == "off" || s == "none") return 0;
    if (s == "fixed") return 1;
    if (s == "adaptive" || s == "auto") return 2;
    return -2;
}

constexpr const char *spec_mode_name(int mode) {
    return mode == 0 ? "off" : (mode == 2 ? "adaptive" : "fixed");
}

constexpr int resolve_serve_spec_mode(bool is_moe_qsa, int spec_mode, int default_spec_k) {
    return (is_moe_qsa && spec_mode < 0 && default_spec_k < 0) ? 2 : spec_mode;
}

constexpr bool supports_adaptive_spec_mode(bool is_moe_qsa, bool is_gemma) {
    return is_moe_qsa || is_gemma;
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
