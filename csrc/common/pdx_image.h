#pragma once
#include "json.h"
#include "pdx_descriptors.h"
#include "sha256.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <zlib.h>

namespace pdx {

struct DiskHeader {
    char magic[8];
    uint32_t version, directory_bytes;
    uint64_t file_bytes, arena_bytes;
    Sha256::Digest directory_sha;
};
static_assert(sizeof(DiskHeader) == 64);

struct EngramSidecarDesc {
    bool present = false;
    std::string path;
    std::string residency_mode;
    std::string model_uuid;
    std::string data_sha256;
    std::string file_sha256;
    uint64_t file_bytes = 0;
    uint64_t num_rows = 0;
    int head_dim = 128;
    int row_bytes = 104;
    size_t pinned_staging_bytes = 0;
    size_t h2d_payload_bytes_per_token = 0;
    int ple_layer = -1;
    int eos_token_id = 248044;
    int ngram_size = 3;
    int heads_per = 8;
    int conv_kernel = 4;
    int conv_dilation = 3;
    std::array<uint64_t, 3> multipliers{};
};

struct State64kDesc {
    size_t hybrid_state_total_bytes = 0;
    size_t qsa_kv_ring_q8_bytes = 0;
    size_t qsa_indexer_cache_bytes = 0;
    size_t gdn_recurrent_and_conv_bytes = 0;
    size_t ple_conv_and_turn_ckpt_bytes = 0;
    size_t scratchpad_bytes = 0;
};

struct PdxImageMetadata {
    uint32_t pdx_version = 2;
    uint64_t file_bytes = 0;
    uint64_t arena_bytes = 0;
    std::string sha256;
    std::string model_id;
    std::string chat_template_family;
    std::string tokenizer_normalizer;
    std::string engram_mode;
    bool is_moe_qsa = false;
    bool is_muse_dflash = false;
    ModelShape shape{};
    bool use_replay = false;
    std::vector<Slice> hybrid_state;
    std::vector<Slice> scratchpad;
    std::vector<TensorDesc> tensors;
    std::vector<bool> attention_layers;
    State64kDesc state_64k{};
    EngramSidecarDesc engram{};

    bool is_qwen9b() const {
        return model_id == "Qwen3.5-9B-idp-v2-v0.5.1" && chat_template_family == "qwen35";
    }

    // The disk image stops before the rings. Reuse its original attention
    // workspace, growing only the packed KV and split partials beyond 92 MiB.
    // Reserve the HIP two-split upper bound on CUDA too for identical ledgers.
    static constexpr int qwen9b_max_context = 131072;
    static constexpr size_t packed_kv_bytes = 17440, partial_bytes = 1032;
    static constexpr size_t tentative_kv_bytes = 4ull << 20;
    void size_qwen9b_context(int context) {
        if (context < 1 || context > qwen9b_max_context)
            throw std::runtime_error("invalid Qwen3.5-9B context size (1..131072)");
        if (!is_qwen9b() || use_replay || is_moe_qsa || is_muse_dflash || engram.present ||
            shape.hidden != 4096 || shape.context != 32768 || shape.decoder_layers != 32 ||
            shape.linear_layers != 24 || shape.kv_heads != 4 || shape.query_heads != 16 ||
            shape.head_dim != 256 || shape.rotary_dim != 64 || hybrid_state.size() != 4 ||
            scratchpad.size() != 10 || hybrid_state[0].bytes != 641728512 ||
            scratchpad[6].bytes != (96ull << 20) || arena_bytes != 5169451008ull)
            throw std::runtime_error("unsupported Qwen3.5-9B arena layout");
        size_t end = file_bytes;
        for (const auto *slab : {&hybrid_state, &scratchpad})
            for (const auto &s : *slab) {
                if (s.offset != end || end > arena_bytes || !s.bytes || s.bytes > arena_bytes - end ||
                    (s.offset | s.bytes) % 4096)
                    throw std::runtime_error("invalid Qwen3.5-9B arena slice");
                end += s.bytes;
            }
        if (end != arena_bytes)
            throw std::runtime_error("incomplete Qwen3.5-9B arena");

        auto align = [](size_t n) { return (n + 4095) & ~size_t(4095); };
        // One whole warmup tile must fit even with a tiny logical limit.
        shape.context = context < 512 ? 512 : context;
        const size_t stride = size_t(shape.decoder_layers - shape.linear_layers + 1) * 2 * shape.kv_heads * 272;
        hybrid_state[0].bytes = align(stride * shape.context);
        // Up to context-1 committed rows, 512 tentative rows and 31 leading
        // masked keys when the oldest row straddles a 32-key tile.
        const size_t tiles = (shape.context - 1 + 512 + 31 + 31) / 32;
        const size_t workspace = align(tiles * shape.kv_heads * packed_kv_bytes +
                                       512 * shape.query_heads * 2 * partial_bytes);
        if (workspace + tentative_kv_bytes > scratchpad[6].bytes)
            scratchpad[6].bytes = workspace + tentative_kv_bytes;
        end = file_bytes;
        for (auto *slab : {&hybrid_state, &scratchpad})
            for (auto &s : *slab) {
                s.offset = end;
                end += s.bytes;
            }
        arena_bytes = end;
    }

    // Called after verifying the fixed Gemma directory. Only the in-memory
    // layout changes. The image and the original DiskHeader stay intact.
    void size_gemma_context(int context) {
        if (chat_template_family != "gemma4_unified" || shape.context != 262144 ||
            context < 1 || context > shape.context)
            throw std::runtime_error("invalid Gemma context size");
        auto &global = hybrid_state.at(1);
        constexpr size_t stride = 8 * 544; // eight global layers, shared K=V
        if (global.bytes != stride * shape.context)
            throw std::runtime_error("invalid Gemma global KV extent");
        const size_t bytes = (stride * context + 4095) & ~size_t(4095);
        const size_t delta = global.bytes - bytes;
        const size_t end = global.offset + global.bytes;
        auto shift = [&](Slice &s) {
            if (s.offset < end || s.offset > arena_bytes || s.bytes > arena_bytes - s.offset)
                throw std::runtime_error("invalid Gemma trailing slice");
            s.offset -= delta;
        };
        for (size_t i = 2; i < hybrid_state.size(); ++i)
            shift(hybrid_state[i]);
        for (auto &s : scratchpad)
            shift(s);
        global.bytes = bytes;
        arena_bytes -= delta;
        shape.context = context;
    }

    static constexpr int v2_max_context = 262144;
    void v2_hybrid_and_scratch_bytes(int ctx, bool kpool_bf16, int kv_bits, int mtp_ring_req,
                                     size_t &hs_bytes_out, size_t &sp_bytes_out) const {
        auto align16 = [](size_t n) { return (n + 15ull) & ~15ull; };
        auto align4096 = [](size_t n) { return (n + 4095ull) & ~4095ull; };
        const int L = shape.decoder_layers;
        const int G = shape.linear_layers;
        const int n_qsa_tot = (L - G) + 1;
        const size_t kv_rb = qsa_kv_row_bytes(kv_bits);
        const size_t kp_eb = kpool_bf16 ? 2 : 4;
        const int eff_mtp = effective_mtp_ring(ctx, mtp_ring_req);

        size_t hs = 0;
        for (int q = 0; q < n_qsa_tot; ++q) {
            const size_t cap = (q == n_qsa_tot - 1) ? size_t(eff_mtp) : size_t(ctx);
            hs = align16(hs) + cap * kv_rb;
            hs = align16(hs) + cap * kv_rb;
        }
        for (int q = 0; q < n_qsa_tot; ++q) {
            const int l_ring = (q == n_qsa_tot - 1) ? eff_mtp : ctx;
            const size_t pool_cap = size_t((l_ring + 3) / 4);
            hs = align16(hs) + pool_cap * 128 * kp_eb;
            hs = align16(hs) + 16ull * 128 * 4;
            hs = align16(hs) + 9ull * 128 * 4;
            hs = align16(hs) + 9ull * kv_rb;
            hs = align16(hs) + 9ull * kv_rb;
        }
        for (int g = 0; g < G; ++g) {
            hs = align16(hs) + size_t(shape.gdn_state_size()) * 4;
            hs = align16(hs) + size_t(shape.gdn_conv_size()) * 4;
        }
        hs = align16(hs) + 9ull * 4 * size_t(shape.hidden) * 4;
        hs = align16(hs) + 2ull * 4 * size_t(shape.hidden) * 2;
        hs = align16(hs) + 64 + 528 * 4 * 2 + 64 * 2 + 512 * 4;
        hs = align16(hs) + size_t(G) * 128 + size_t(n_qsa_tot) * 128 + (64ull << 10);
        hs_bytes_out = align4096(hs);

        const size_t base_sp = scratchpad.empty() ? (192ull << 20) : scratchpad[0].bytes;
        sp_bytes_out = align4096(std::max<size_t>(base_sp, 192ull << 20));
    }

    void size_v2_context(int requested_ctx, bool kpool_bf16 = true, int kv_bits = 8, int mtp_ring_req = 0) {
        if (!is_moe_qsa || hybrid_state.empty() || scratchpad.empty())
            throw std::runtime_error("unsupported PDX2 QSA arena layout for resizing");
        if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4)
            throw std::runtime_error("unsupported KV quantization bit-width (expected 16, 8, or 4)");
        if (mtp_ring_req < 0 || (mtp_ring_req > 0 && (mtp_ring_req < 512 || mtp_ring_req > v2_max_context || (mtp_ring_req % 4) != 0)))
            throw std::runtime_error("invalid MTP ring size");
        int ctx = requested_ctx > 0 ? requested_ctx : shape.context;
        if (ctx < 1 || ctx > v2_max_context)
            throw std::runtime_error("invalid PDX2 context size (1..262144)");
        if (ctx < 512)
            ctx = 512;
        ctx = (ctx + 3) & ~3;
        if (ctx > v2_max_context)
            ctx = v2_max_context;

        size_t hs_bytes = 0, sp_bytes = 0;
        v2_hybrid_and_scratch_bytes(ctx, kpool_bf16, kv_bits, mtp_ring_req, hs_bytes, sp_bytes);
        shape.context = ctx;
        hybrid_state[0].offset = file_bytes;
        hybrid_state[0].bytes = hs_bytes;
        scratchpad[0].offset = file_bytes + hs_bytes;
        scratchpad[0].bytes = sp_bytes;
        arena_bytes = scratchpad[0].offset + sp_bytes;
    }
};

class MappedPdxImage {
  public:
    const uint8_t *data = nullptr;
    size_t size = 0;
    DiskHeader header{};
    PdxImageMetadata meta{};

    MappedPdxImage(const MappedPdxImage &) = delete;
    MappedPdxImage &operator=(const MappedPdxImage &) = delete;

    explicit MappedPdxImage(const char *path, std::string_view expected_sha = {}) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error(std::string("failed to open PDX image: ") + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4096) {
            close(fd);
            throw std::runtime_error("invalid PDX image file size or type");
        }
        size = static_cast<size_t>(st.st_size);
        void *mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED)
            throw std::runtime_error("mmap failed for PDX image");
        data = static_cast<const uint8_t *>(mapping);

        try {
            parse_and_validate(expected_sha);
        } catch (...) {
            munmap(const_cast<uint8_t *>(data), size);
            data = nullptr;
            size = 0;
            throw;
        }
    }

    ~MappedPdxImage() {
        if (data != nullptr) {
            munmap(const_cast<uint8_t *>(data), size);
        }
    }

    static std::string read_chat_template_family(const char *path) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error(std::string("failed to open PDX image: ") + path);
        DiskHeader hdr{};
        ssize_t rd = pread(fd, &hdr, sizeof(hdr), 0);
        struct stat st{};
        bool st_ok = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
        if (rd != ssize_t(sizeof(hdr)) || !st_ok || hdr.file_bytes != uint64_t(st.st_size)) {
            close(fd);
            throw std::runtime_error("invalid PDX image header");
        }
        if (std::memcmp(hdr.magic, "PDXIDP1\0", 8) != 0) {
            close(fd);
            throw std::runtime_error("unsupported PDX magic");
        }
        if (hdr.version != 2) {
            close(fd);
            throw std::runtime_error("unsupported_pdx_version (expected pdx_format_version == 2)");
        }
        if (hdr.directory_bytes == 0 || 4096ull + hdr.directory_bytes > hdr.file_bytes) {
            close(fd);
            throw std::runtime_error("invalid PDX directory extents");
        }
        std::vector<uint8_t> comp(hdr.directory_bytes);
        ssize_t n = pread(fd, comp.data(), comp.size(), 4096);
        close(fd);
        if (n != ssize_t(comp.size()))
            throw std::runtime_error("failed to read PDX directory");
        if (Sha256::hash(comp.data(), comp.size()) != hdr.directory_sha)
            throw std::runtime_error("PDX directory SHA-256 mismatch");
        std::vector<char> json_buf;
        uLongf cap = 512 * 1024;
        int zrc = Z_BUF_ERROR;
        while (cap <= 16u * 1024u * 1024u) {
            json_buf.resize(cap);
            uLongf out_len = cap;
            zrc = uncompress(reinterpret_cast<Bytef *>(json_buf.data()), &out_len, comp.data(), comp.size());
            if (zrc == Z_OK) {
                json_buf.resize(out_len);
                break;
            }
            if (zrc != Z_BUF_ERROR)
                throw std::runtime_error("PDX directory zlib decompression failed");
            cap *= 2;
        }
        if (zrc != Z_OK)
            throw std::runtime_error("PDX directory exceeds decompression cap");
        Json json(262144);
        json.parse(json_buf.data(), json_buf.size());
        if (json[0].type != '{' || json.number<int>(json.field(0, "pdx_format_version"), 0) != 2)
            throw std::runtime_error("unsupported_pdx_version (expected pdx_format_version == 2)");
        int cf = json.field(0, "chat_template_family");
        if (cf >= 0 && json[cf].type == '"')
            return std::string(json.str(cf));
        int desc = json.field(0, "model_descriptor");
        int hc = (desc >= 0) ? json.number<int>(json.field(desc, "hc_count"), 1) : 1;
        return (hc > 1) ? std::string("qwen4") : std::string("qwen35");
    }

  private:
    void parse_and_validate(std::string_view expected_sha) {
        std::memcpy(&header, data, sizeof(header));
        if (std::memcmp(header.magic, "PDXIDP1\0", 8) != 0)
            throw std::runtime_error("unsupported PDX magic");
        if (header.version != 2)
            throw std::runtime_error("unsupported_pdx_version (expected pdx_format_version == 2)");
        if (header.file_bytes != size || header.arena_bytes < header.file_bytes || header.directory_bytes == 0)
            throw std::runtime_error("invalid PDX header extents");
        if (4096ull + header.directory_bytes > size)
            throw std::runtime_error("PDX directory exceeds image size");

        if (Sha256::hash(data + 4096, header.directory_bytes) != header.directory_sha)
            throw std::runtime_error("PDX directory SHA-256 mismatch");

        const bool skip_sha = (std::getenv("PDX_SKIP_FILE_SHA256") != nullptr && expected_sha.empty());
        if (!skip_sha) {
            const auto hex = Sha256::hex(Sha256::hash(data, size));
            meta.sha256.assign(hex.data(), hex.size());
            if (!expected_sha.empty() && meta.sha256 != expected_sha)
                throw std::runtime_error("PDX image SHA-256 mismatch");
        }

        meta.file_bytes = header.file_bytes;
        meta.arena_bytes = header.arena_bytes;

        // Decompress zlib-packed directory JSON.
        std::vector<char> json_buf;
        uLongf cap = 512 * 1024;
        int zrc = Z_BUF_ERROR;
        while (cap <= 16u * 1024u * 1024u) {
            json_buf.resize(cap);
            uLongf out_len = cap;
            zrc = uncompress(reinterpret_cast<Bytef *>(json_buf.data()), &out_len,
                             reinterpret_cast<const Bytef *>(data + 4096), header.directory_bytes);
            if (zrc == Z_OK) {
                json_buf.resize(out_len);
                break;
            }
            if (zrc != Z_BUF_ERROR)
                throw std::runtime_error("PDX directory zlib decompression failed");
            cap *= 2;
        }
        if (zrc != Z_OK)
            throw std::runtime_error("PDX directory exceeds decompression cap");

        Json json(262144);
        json.parse(json_buf.data(), json_buf.size());
        if (json[0].type != '{')
            throw std::runtime_error("PDX directory root is not an object");
        if (json.number<int>(json.field(0, "pdx_format_version"), 0) != 2)
            throw std::runtime_error("unsupported_pdx_version (expected pdx_format_version == 2)");

        meta.pdx_version = 2;
        int desc = json.field(0, "model_descriptor");
        if (desc < 0 || json[desc].type != '{')
            throw std::runtime_error("PDX2 image missing model_descriptor");
        auto opt_str = [&](int obj, View key) -> std::string {
            int f = json.field(obj, key);
            return (f >= 0 && json[f].type == '"') ? std::string(json.str(f)) : std::string();
        };

        meta.shape.hidden = json.number<int>(json.field(desc, "hidden_size"), 2048);
        meta.shape.shared_intermediate = json.number<int>(json.field(desc, "intermediate_size"), 512);
        meta.shape.moe_intermediate = meta.shape.shared_intermediate;
        meta.shape.intermediate = meta.shape.shared_intermediate;
        meta.shape.hc_streams = json.number<int>(json.field(desc, "hc_count"), 1);
        meta.shape.decoder_layers = json.number<int>(json.field(desc, "num_hidden_layers"), 40);
        meta.shape.context = json.number<int>(json.field(desc, "context"), 65536);
        meta.shape.vocab_size = json.number<int>(json.field(desc, "vocab_size"), 248320);
        meta.shape.tie_word_embeddings = json.boolean(json.field(desc, "tie_word_embeddings"), false);
        meta.shape.value_heads = json.number<int>(json.field(desc, "linear_num_value_heads"), 32);
        meta.shape.key_heads = json.number<int>(json.field(desc, "linear_num_key_heads"), 16);
        meta.shape.query_heads = json.number<int>(json.field(desc, "num_attention_heads"), 16);
        meta.shape.kv_heads = json.number<int>(json.field(desc, "num_key_value_heads"), 2);
        meta.shape.head_dim = json.number<int>(json.field(desc, "head_dim"), 256);
        meta.shape.rotary_dim = json.number<int>(json.field(desc, "rotary_dim"), 64);
        meta.shape.qsa_indexer_heads = 0;
        meta.shape.qsa_indexer_dim = 0;
        meta.shape.qsa_block_size = 0;
        meta.shape.qsa_topk_blocks = 0;
        meta.shape.num_experts = 0;
        meta.shape.top_k = 0;
        meta.shape.hc_rank = 0;

        int lt = json.field(desc, "layer_types");
        if (lt < 0 || json[lt].type != '[')
            throw std::runtime_error("PDX2 missing layer_types");
        int lin_count = 0;
        for (int j = lt + 1; j < json[lt].end; j = json[j].end) {
            bool is_full = (json.str(j) == "full_attention");
            meta.attention_layers.push_back(is_full);
            if (!is_full)
                ++lin_count;
        }
        meta.shape.linear_layers = lin_count;
        int mtp_layers = json.number<int>(json.field(desc, "mtp_num_hidden_layers"), 1);
        for (int m = 0; m < mtp_layers; ++m)
            meta.attention_layers.push_back(true);
        if (meta.attention_layers.size() != size_t(meta.shape.decoder_layers + mtp_layers))
            throw std::runtime_error("PDX2 layer_types count mismatch");

        bool saw_moe = false;
        bool saw_qsa = false;
        bool saw_dflash = false;
        meta.shape.sliding_window = json.number<int>(json.field(desc, "sliding_window"), 0);
        meta.shape.rope_theta = json.number<double>(json.field(desc, "rope_theta"), 0.0);
        meta.shape.qk_scale_factor = float(json.number<double>(json.field(desc, "qk_scale_factor"), 1.0));
        meta.shape.input_embd_rms_eps = float(json.number<double>(json.field(desc, "input_embd_rms_eps"), 0.0));
        meta.shape.pre_norm_eps = float(json.number<double>(json.field(desc, "pre_norm_eps"), 1e-6));
        meta.shape.post_norm_eps = float(json.number<double>(json.field(desc, "post_norm_eps"), 1e-6));
        meta.shape.zero_centered_layer_norms = json.boolean(json.field(desc, "zero_centered_layer_norms"), false);
        meta.shape.output_multiplier = float(json.number<double>(json.field(desc, "output_multiplier"), 1.0));
        meta.shape.final_logit_softcapping = float(json.number<double>(json.field(desc, "final_logit_softcapping"), 0.0));
        meta.shape.dflash_layers = json.number<int>(json.field(desc, "dflash_num_hidden_layers"), 0);
        meta.shape.dflash_block_size = json.number<int>(json.field(desc, "dflash_block_size"), 0);
        meta.shape.dflash_mask_token_id = json.number<int>(json.field(desc, "dflash_mask_token_id"), 0);
        meta.shape.dflash_nq = json.number<int>(json.field(desc, "dflash_nq"), 0);
        meta.shape.dflash_nkv = json.number<int>(json.field(desc, "dflash_nkv"), 0);
        {
            int tf = json.field(desc, "dflash_target_layer_ids");
            if (tf >= 0 && json[tf].type == '[') {
                for (int tj = tf + 1; tj < json[tf].end && meta.shape.dflash_tap_count < 8; tj = json[tj].end)
                    meta.shape.dflash_taps[meta.shape.dflash_tap_count++] = json.number<int>(tj, 0);
            }
        }
        int dl = json.field(desc, "layers");
        if (dl >= 0 && json[dl].type == '[') {
            for (int li = dl + 1; li < json[dl].end; li = json[li].end) {
                int layer_num = json.number<int>(json.field(li, "layer"), -1);
                int ops_arr = json.field(li, "ops");
                if (ops_arr < 0 || json[ops_arr].type != '[')
                    continue;
                for (int oi = ops_arr + 1; oi < json[ops_arr].end; oi = json[oi].end) {
                    std::string opc = opt_str(oi, "opcode");
                    int params = json.field(oi, "params");
                    if (params < 0)
                        continue;
                    if (opc == "STD_RESIDUAL_1S") {
                        meta.shape.hc_streams = json.number<int>(json.field(params, "hc"), meta.shape.hc_streams);
                    } else if (opc == "HYPER_RESIDUAL_4x2048_R256") {
                        meta.shape.hc_streams = json.number<int>(json.field(params, "hc"), 4);
                        meta.shape.hc_rank = json.number<int>(json.field(params, "lowrank"), 256);
                    } else if (opc == "GDN_1_1" || opc == "GDN_2_1" || opc == "GDN_3_1") {
                        meta.shape.key_heads = json.number<int>(json.field(params, "nk"), meta.shape.key_heads);
                        meta.shape.value_heads = json.number<int>(json.field(params, "nv"), meta.shape.value_heads);
                    } else if (opc == "GQA_4_1" || opc == "GQA_6_1") {
                        meta.shape.query_heads = json.number<int>(json.field(params, "nq"), meta.shape.query_heads);
                        meta.shape.kv_heads = json.number<int>(json.field(params, "nkv"), meta.shape.kv_heads);
                        meta.shape.head_dim = json.number<int>(json.field(params, "head_dim"), meta.shape.head_dim);
                        meta.shape.rotary_dim = json.number<int>(json.field(params, "rotary_dim"), meta.shape.rotary_dim);
                    } else if (opc == "FFN_DENSE_SWIGLU") {
                        meta.shape.intermediate = json.number<int>(json.field(params, "inter_dim"), meta.shape.intermediate);
                    } else if (opc == "QSA_8_1_IDX4") {
                        saw_qsa = true;
                        meta.shape.query_heads = json.number<int>(json.field(params, "nq"), meta.shape.query_heads);
                        meta.shape.kv_heads = json.number<int>(json.field(params, "nkv"), meta.shape.kv_heads);
                        meta.shape.head_dim = json.number<int>(json.field(params, "head_dim"), meta.shape.head_dim);
                        meta.shape.rotary_dim = json.number<int>(json.field(params, "rotary_dim"), meta.shape.rotary_dim);
                        meta.shape.qsa_indexer_heads = json.number<int>(json.field(params, "idx_nq"), 4);
                        meta.shape.qsa_indexer_dim = json.number<int>(json.field(params, "idx_hd"), 128);
                        meta.shape.qsa_block_size = json.number<int>(json.field(params, "compress_ratio"), 4);
                        int bud = json.number<int>(json.field(params, "budget_tok"), 2048);
                        meta.shape.qsa_topk_blocks = bud / std::max(1, meta.shape.qsa_block_size);
                    } else if (opc == "MOE_256_8_1") {
                        saw_moe = true;
                        meta.shape.num_experts = json.number<int>(json.field(params, "n_experts"), 256);
                        meta.shape.top_k = json.number<int>(json.field(params, "topk"), 8);
                        meta.shape.moe_intermediate = json.number<int>(json.field(params, "inter_dim"), meta.shape.moe_intermediate);
                        meta.shape.shared_intermediate = json.number<int>(json.field(params, "shared_inter_dim"), meta.shape.shared_intermediate);
                    } else if (opc == "MUSE_SWA_GATED_32_2" || opc == "MUSE_GLOBAL_NOPE_GATED_32_2") {
                        meta.shape.query_heads = json.number<int>(json.field(params, "nq"), meta.shape.query_heads);
                        meta.shape.kv_heads = json.number<int>(json.field(params, "nkv"), meta.shape.kv_heads);
                        meta.shape.head_dim = json.number<int>(json.field(params, "head_dim"), meta.shape.head_dim);
                        meta.shape.qk_scale_factor = float(json.number<double>(json.field(params, "qk_scale"), meta.shape.qk_scale_factor));
                    } else if (opc == "FFN_DENSE_SWIGLU_POSTNORM") {
                        meta.shape.intermediate = json.number<int>(json.field(params, "inter_dim"), meta.shape.intermediate);
                    } else if (opc == "MTP_DFLASH_16") {
                        saw_dflash = true;
                        meta.shape.dflash_layers = json.number<int>(json.field(params, "num_layers"), meta.shape.dflash_layers);
                        meta.shape.dflash_block_size = json.number<int>(json.field(params, "block_size"), meta.shape.dflash_block_size);
                        meta.shape.dflash_mask_token_id = json.number<int>(json.field(params, "mask_token_id"), meta.shape.dflash_mask_token_id);
                        meta.shape.dflash_nq = json.number<int>(json.field(params, "nq"), meta.shape.dflash_nq);
                        meta.shape.dflash_nkv = json.number<int>(json.field(params, "nkv"), meta.shape.dflash_nkv);
                    } else if (opc == "ENGRAM_8B_8T") {
                        meta.engram.ple_layer = json.number<int>(json.field(params, "layer_id"), layer_num);
                        meta.engram.eos_token_id = json.number<int>(json.field(params, "eos_token_id"), 248044);
                        meta.engram.ngram_size = json.number<int>(json.field(params, "ngram"), 3);
                        meta.engram.heads_per = json.number<int>(json.field(params, "heads_per"), 8);
                        meta.engram.conv_kernel = json.number<int>(json.field(params, "conv_kernel"), 4);
                        meta.engram.conv_dilation = json.number<int>(json.field(params, "dilation"), 3);
                        int ma = json.field(params, "multipliers");
                        if (ma >= 0 && json[ma].type == '[') {
                            int k = 0;
                            for (int mj = ma + 1; mj < json[ma].end && k < 3; mj = json[mj].end, ++k)
                                meta.engram.multipliers[k] = json.number<uint64_t>(mj, 0ULL);
                        }
                    }
                }
            }
        }
        meta.is_muse_dflash = saw_dflash;
        meta.is_moe_qsa = !meta.is_muse_dflash && (saw_moe || saw_qsa || (meta.shape.hc_streams > 1));
        int ep = json.field(0, "execution_plan");
        if (ep >= 0 && json[ep].type == '{') {
            meta.use_replay = json.boolean(json.field(ep, "use_replay"), false);
        } else {
            meta.use_replay = false;
        }

        std::string explicit_mid = opt_str(0, "model_id");
        std::string src_model = opt_str(0, "source_model");
        if (!explicit_mid.empty())
            meta.model_id = explicit_mid;
        else if (src_model.find("L3-Fixture") != std::string::npos)
            meta.model_id = src_model;
        else
            meta.model_id = "Qwen4-35B-A3B-idp-v2-v0.5";

        meta.chat_template_family = opt_str(0, "chat_template_family");
        if (meta.chat_template_family.empty())
            meta.chat_template_family = meta.is_muse_dflash ? "muse_atem" : (meta.is_moe_qsa ? "qwen4" : "qwen35");
        meta.tokenizer_normalizer = opt_str(0, "tokenizer_normalizer");
        if (meta.tokenizer_normalizer.empty())
            meta.tokenizer_normalizer = (meta.is_moe_qsa || meta.is_muse_dflash) ? "NONE" : "NFC";

        int slabs_f = json.field(0, "slabs");
        if (slabs_f < 0 || json[slabs_f].type != '[')
            throw std::runtime_error("PDX2 missing slabs table");
        for (int si = slabs_f + 1; si < json[slabs_f].end; si = json[si].end) {
            std::string sname = opt_str(si, "slab");
            size_t soff = json.number<size_t>(json.field(si, "offset"), 0);
            size_t sbytes = json.number<size_t>(json.field(si, "bytes"), 0);
            if ((soff % 4096ull) != 0 || (sbytes % 4096ull) != 0)
                throw std::runtime_error("PDX2 slab unaligned");
            if (soff + sbytes > header.arena_bytes)
                throw std::runtime_error("PDX2 slab exceeds arena_bytes");
            if (sname == "HYBRID_STATE")
                meta.hybrid_state.push_back({soff, sbytes});
            else if (sname == "SCRATCHPAD")
                meta.scratchpad.push_back({soff, sbytes});
        }
        if (meta.hybrid_state.empty() || meta.scratchpad.empty())
            throw std::runtime_error("PDX2 missing HYBRID_STATE or SCRATCHPAD slab");

        auto read_slices = [&](const char *key, std::vector<Slice> &dst) {
            int sf = json.field(0, key);
            if (sf >= 0 && json[sf].type == '[') {
                dst.clear();
                for (int i = sf + 1; i < json[sf].end; i = json[i].end) {
                    size_t soff = json.number<size_t>(json.field(i, "offset"), 0);
                    size_t sbytes = json.number<size_t>(json.field(i, "bytes"), 0);
                    if (soff + sbytes > header.arena_bytes)
                        throw std::runtime_error("PDX2 slice exceeds arena_bytes");
                    dst.push_back({soff, sbytes});
                }
            }
        };
        if (meta.chat_template_family == "gemma4_unified") {
            // This first Gemma profile uses fixed Q8 strides, scratch roles
            // and tied BF16 table offsets. Reject unknown layouts before allocation.
            auto digest = Sha256::hex(header.directory_sha);
            if (std::string_view(digest.data(), digest.size()) !=
                    "1af170cf9a81b1eba3e241cf7e8b81dbc62f2cecdbb335059dfdf9c45950e357" ||
                size != 8969617408ull || header.arena_bytes != 10566828032ull)
                throw std::runtime_error("unsupported Gemma 4 arena layout");
            auto relative = [&](const char *key, std::vector<Slice> &dst) {
                const auto slab = dst.at(0);
                dst.clear();
                int sf = json.field(0, key);
                size_t end = 0;
                for (int i = sf + 1; i < json[sf].end; i = json[i].end) {
                    size_t start = json.number<size_t>(json.field(i, "relative_offset"), 0);
                    size_t len = json.number<size_t>(json.field(i, "bytes"), 0);
                    if (start < end || start > slab.bytes || !len || len > slab.bytes - start)
                        throw std::runtime_error("invalid Gemma 4 arena slice");
                    dst.push_back({slab.offset + start, len});
                    end = start + len;
                }
            };
            relative("state_layout", meta.hybrid_state);
            relative("scratch_layout", meta.scratchpad);
        }
        read_slices("hybrid_state_slices", meta.hybrid_state);
        read_slices("scratchpad_slices", meta.scratchpad);

        int st64 = json.field(0, "state_64k");
        if (st64 >= 0 && json[st64].type == '{') {
            meta.state_64k.hybrid_state_total_bytes = json.number<size_t>(json.field(st64, "hybrid_state_total_bytes"), 0);
            meta.state_64k.qsa_kv_ring_q8_bytes = json.number<size_t>(json.field(st64, "qsa_kv_ring_q8_bytes"), 0);
            meta.state_64k.qsa_indexer_cache_bytes = json.number<size_t>(json.field(st64, "qsa_indexer_cache_bytes"), 0);
            meta.state_64k.gdn_recurrent_and_conv_bytes = json.number<size_t>(json.field(st64, "gdn_recurrent_and_conv_bytes"), 0);
            meta.state_64k.ple_conv_and_turn_ckpt_bytes = json.number<size_t>(json.field(st64, "ple_conv_and_turn_ckpt_bytes"), 0);
            meta.state_64k.scratchpad_bytes = json.number<size_t>(json.field(st64, "scratchpad_bytes"), 0);
        }

        int es = json.field(0, "engram_sidecar");
        if (es >= 0 && json[es].type == '{') {
            meta.engram.present = true;
            meta.engram.path = opt_str(es, "path");
            meta.engram.residency_mode = opt_str(es, "residency_mode");
            meta.engram.model_uuid = opt_str(es, "model_uuid");
            meta.engram.data_sha256 = opt_str(es, "data_sha256");
            meta.engram.file_sha256 = opt_str(es, "file_sha256");
            meta.engram.file_bytes = json.number<uint64_t>(json.field(es, "file_bytes"), 0);
            meta.engram.num_rows = json.number<uint64_t>(json.field(es, "num_rows"), 0);
            meta.engram.head_dim = json.number<int>(json.field(es, "head_dim"), 128);
            meta.engram.row_bytes = json.number<int>(json.field(es, "row_bytes"), 104);
            meta.engram.pinned_staging_bytes = json.number<size_t>(json.field(es, "pinned_staging_bytes"), 2097152);
            meta.engram.h2d_payload_bytes_per_token = json.number<size_t>(json.field(es, "h2d_payload_bytes_per_token"), 4096);
        }
        meta.engram_mode = opt_str(0, "engram_mode");
        if (meta.engram_mode.empty())
            meta.engram_mode = meta.engram.present ? meta.engram.residency_mode : "NONE";

        int entries = json.field(0, "entries");
        if (entries < 0 || json[entries].type != '[')
            throw std::runtime_error("PDX2 directory missing entries array");

        for (int idx = entries + 1; idx < json[entries].end; idx = json[idx].end) {
            if (json[idx].type != '{')
                throw std::runtime_error("PDX entry is not an object");
            TensorDesc td;
            td.name = opt_str(idx, "name");
            td.matrix = opt_str(idx, "matrix");
            td.group = opt_str(idx, "group");
            td.kind = opt_str(idx, "kind");
            td.slab = opt_str(idx, "slab");
            int shape_f = json.field(idx, "shape");
            if (shape_f < 0 || json[shape_f].type != '[' || shape_f + 1 >= json[shape_f].end)
                throw std::runtime_error("PDX entry missing valid shape");
            std::vector<int> dims;
            for (int di = shape_f + 1; di < json[shape_f].end; di = json[di].end)
                dims.push_back(json.number<int>(di, 0));
            if (td.kind == "expert_bank" && dims.size() == 3) {
                td.num_experts = dims[0];
                td.n = dims[1];
                td.k = dims[2];
            } else if (dims.size() == 3 && dims[1] == 1) {
                td.n = dims[0];
                td.k = dims[2];
            } else {
                td.n = dims[0];
                td.k = (dims.size() >= 2) ? dims[1] : 1;
            }
            td.rate = json.number<int>(json.field(idx, "rate"), 0);
            td.start = json.number<int>(json.field(idx, "row_start"), 0);
            td.layer = json.number<int>(json.field(idx, "layer"), -1);
            td.offset = json.number<size_t>(json.field(idx, "offset"), 0);
            td.scales = json.number<size_t>(json.field(idx, "scale_offset"), 0);
            td.expert_stride_bytes = json.number<size_t>(json.field(idx, "expert_stride_bytes"), 0);
            td.expert_scale_offset = json.number<size_t>(json.field(idx, "expert_scale_offset"), 0);
            size_t len = json.number<size_t>(json.field(idx, "length"), 0);
            if (td.offset + len > size)
                throw std::runtime_error("PDX entry extent outside image");
            meta.tensors.push_back(std::move(td));
        }
    }
};

} // namespace pdx
