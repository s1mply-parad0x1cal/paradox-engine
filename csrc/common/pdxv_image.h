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

struct PdxvDiskHeader {
    char magic[8];
    uint32_t version, directory_bytes;
    uint64_t file_bytes, vision_arena_bytes;
    Sha256::Digest directory_sha;
};
static_assert(sizeof(PdxvDiskHeader) == 64);

struct PdxvSpecialTokens {
    int start_id = -1; // boi_token_id or vision_start_token_id
    int image_id = -1; // image_token_id
    int end_id = -1;   // eoi_token_id or vision_end_token_id
    int video_id = -1;
};

struct PdxvPreprocessorDesc {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int merge_size = 2;
    int pooling_kernel_size = 1;
    int pos_emb_h = 0;
    int pos_emb_w = 0;
    int position_embedding_size = 0;
    int min_pixels = 65536;
    int max_pixels = 16777216;
    int resample = 3; // 1=bilinear, 3=bicubic
    bool pixel_neg_one_to_one = true;
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> std{0.5f, 0.5f, 0.5f};
    float rescale_factor = 1.0f / 255.0f;
};

struct PdxvTensorDesc {
    std::string name, matrix, group, kind;
    int n = 0, rows = 0, cols = 0, rate = 0, order = 0, band_id = 0;
    size_t offset = 0, length = 0, scales_offset = 0, scales_length = 0;
    uint32_t checksum = 0, scales_checksum = 0;
};

struct PdxvMetadata {
    uint32_t pdxv_format_version = 1;
    uint64_t file_bytes = 0;
    uint64_t vision_arena_bytes = 0;
    std::string sha256;
    std::string parent_model_id;
    std::string parent_pdx_sha256;
    std::string vision_operator; // "GEMMA4_BIDIR_VIT" | "QWEN_MROPE_VIT" | "PE_VIT"
    int d_model = 0;             // output dim matching trunk hidden_size
    int max_image_tokens = 0;
    int depth = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    float eps = 1e-6f;
    float rope_theta = 10000.0f;
    std::vector<int> layer_types; // PE_VIT: 0=window, 1=full
    PdxvSpecialTokens special_tokens{};
    PdxvPreprocessorDesc preprocessor{};
    Slice header_slab{}, spine_slab{}, trunk_slab{}, merger_slab{}, scratch_slab{};
    std::vector<PdxvTensorDesc> tensors;
};

class MappedPdxvImage {
  public:
    const uint8_t *data = nullptr;
    size_t size = 0;
    PdxvDiskHeader header{};
    PdxvMetadata meta{};

    MappedPdxvImage(const MappedPdxvImage &) = delete;
    MappedPdxvImage &operator=(const MappedPdxvImage &) = delete;

    explicit MappedPdxvImage(const char *path, std::string_view expected_parent_sha = {},
                             bool allow_dev_mismatch = false) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error(std::string("failed to open PDXV sidecar: ") + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 65536) {
            close(fd);
            throw std::runtime_error("invalid PDXV sidecar file size or type");
        }
        size = static_cast<size_t>(st.st_size);
        void *mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED)
            throw std::runtime_error("mmap failed for PDXV sidecar");
        data = static_cast<const uint8_t *>(mapping);
        try {
            parse_and_validate(expected_parent_sha, allow_dev_mismatch);
        } catch (...) {
            munmap(const_cast<uint8_t *>(data), size);
            data = nullptr;
            size = 0;
            throw;
        }
    }

    ~MappedPdxvImage() {
        if (data != nullptr)
            munmap(const_cast<uint8_t *>(data), size);
    }

  private:
    static std::string inflate_zlib(const uint8_t *src, size_t len) {
        z_stream zs{};
        if (inflateInit(&zs) != Z_OK)
            throw std::runtime_error("zlib inflateInit failed for PDXV directory");
        zs.next_in = const_cast<Bytef *>(src);
        zs.avail_in = static_cast<uInt>(len);
        std::string out;
        char buf[16384];
        int rc = Z_OK;
        while (rc != Z_STREAM_END) {
            zs.next_out = reinterpret_cast<Bytef *>(buf);
            zs.avail_out = sizeof(buf);
            rc = inflate(&zs, Z_NO_FLUSH);
            if (rc != Z_OK && rc != Z_STREAM_END) {
                inflateEnd(&zs);
                throw std::runtime_error("corrupt zlib stream in PDXV directory");
            }
            size_t have = sizeof(buf) - zs.avail_out;
            out.append(buf, have);
            if (out.size() > (16u << 20)) {
                inflateEnd(&zs);
                throw std::runtime_error("PDXV directory JSON exceeds 16 MiB cap");
            }
        }
        inflateEnd(&zs);
        return out;
    }

    void parse_and_validate(std::string_view expected_parent_sha, bool allow_dev_mismatch) {
        std::memcpy(&header, data, sizeof(header));
        if (std::memcmp(header.magic, "PDXVIS1\0", 8) != 0)
            throw std::runtime_error("invalid PDXV magic (expected PDXVIS1)");
        if (header.version != 1)
            throw std::runtime_error("unsupported pdxv_format_version (expected 1)");
        if (header.file_bytes != uint64_t(size) || (header.file_bytes % 4096) != 0 ||
            (header.vision_arena_bytes % 4096) != 0 || header.vision_arena_bytes < header.file_bytes)
            throw std::runtime_error("corrupt PDXV container geometry");
        if (header.directory_bytes == 0 || 4096ull + header.directory_bytes > 65536ull ||
            4096ull + header.directory_bytes > header.file_bytes)
            throw std::runtime_error("corrupt PDXV directory extent");

        const uint8_t *dir_ptr = data + 4096;
        if (Sha256::hash(dir_ptr, header.directory_bytes) != header.directory_sha)
            throw std::runtime_error("PDXV directory SHA-256 mismatch");
        auto dir_hex = Sha256::hex(header.directory_sha);
        meta.sha256.assign(dir_hex.data(), dir_hex.size());

        std::string json_txt = inflate_zlib(dir_ptr, header.directory_bytes);
        server::Json j(262144);
        j.parse(json_txt.data(), json_txt.size());
        server::demand(j[0].type == '{', "invalid PDXV manifest JSON");

        auto need_int = [&](int obj, server::View k) -> int {
            int f = j.field(obj, k);
            server::demand(f >= 0, "missing required PDXV field");
            return j.number(f, -1);
        };
        auto opt_int = [&](int obj, server::View k, int dflt) -> int {
            int f = j.field(obj, k);
            return (f >= 0 && j[f].type != 'n') ? j.number(f, dflt) : dflt;
        };
        auto opt_flt = [&](int obj, server::View k, float dflt) -> float {
            int f = j.field(obj, k);
            return (f >= 0 && j[f].type != 'n') ? j.number(f, dflt) : dflt;
        };

        meta.pdxv_format_version = uint32_t(need_int(0, "pdxv_format_version"));
        server::demand(meta.pdxv_format_version == 1, "unexpected pdxv_format_version");
        meta.file_bytes = header.file_bytes;
        meta.vision_arena_bytes = header.vision_arena_bytes;
        meta.parent_model_id = std::string(j.str(j.field(0, "parent_model_id")));
        meta.parent_pdx_sha256 = std::string(j.str(j.field(0, "parent_pdx_sha256")));
        meta.vision_operator = std::string(j.str(j.field(0, "vision_operator")));
        server::demand(meta.vision_operator == "GEMMA4_BIDIR_VIT" ||
                           meta.vision_operator == "QWEN_MROPE_VIT" ||
                           meta.vision_operator == "PE_VIT",
                       "unsupported PDXV vision_operator");
        if (!allow_dev_mismatch && !expected_parent_sha.empty()) {
            server::demand(meta.parent_pdx_sha256 == expected_parent_sha,
                           "PDXV parent_pdx_sha256 mismatch");
        }

        meta.d_model = need_int(0, "d_model");
        meta.max_image_tokens = need_int(0, "max_image_tokens");
        meta.depth = need_int(0, "depth");
        meta.hidden_size = need_int(0, "hidden_size");
        meta.intermediate_size = need_int(0, "intermediate_size");
        meta.num_heads = need_int(0, "num_heads");
        meta.num_kv_heads = opt_int(0, "num_kv_heads", meta.num_heads);
        meta.head_dim = need_int(0, "head_dim");
        meta.eps = opt_flt(0, "eps", meta.vision_operator == "PE_VIT" ? 1e-5f : 1e-6f);
        meta.rope_theta = opt_flt(0, "rope_theta", meta.vision_operator == "GEMMA4_BIDIR_VIT" ? 100.0f : 10000.0f);

        int ltf = j.field(0, "layer_types");
        if (ltf >= 0 && j[ltf].type == '[') {
            for (int e = ltf + 1; e < j[ltf].end; e = j[e].end)
                meta.layer_types.push_back(j.number(e, 0));
        }

        int stf = j.field(0, "special_tokens");
        if (stf >= 0 && j[stf].type == '{') {
            int s0 = j.field(stf, "boi_token_id");
            if (s0 < 0) s0 = j.field(stf, "vision_start_token_id");
            int s1 = j.field(stf, "vision_end_token_id");
            if (s1 < 0) s1 = j.field(stf, "eoi_token_id");
            if (s0 >= 0) meta.special_tokens.start_id = j.number(s0, -1);
            if (s1 >= 0) meta.special_tokens.end_id = j.number(s1, -1);
            meta.special_tokens.image_id = opt_int(stf, "image_token_id", -1);
            meta.special_tokens.video_id = opt_int(stf, "video_token_id", -1);
        }

        int pp = j.field(0, "preprocessor");
        if (pp >= 0 && j[pp].type == '{') {
            auto &pr = meta.preprocessor;
            pr.patch_size = opt_int(pp, "patch_size", pr.patch_size);
            pr.temporal_patch_size = opt_int(pp, "temporal_patch_size", pr.temporal_patch_size);
            pr.merge_size = opt_int(pp, "merge_size", pr.merge_size);
            pr.pooling_kernel_size = opt_int(pp, "pooling_kernel_size", pr.pooling_kernel_size);
            pr.pos_emb_h = opt_int(pp, "pos_emb_h", 0);
            pr.pos_emb_w = opt_int(pp, "pos_emb_w", 0);
            pr.position_embedding_size = opt_int(pp, "position_embedding_size", 0);
            pr.min_pixels = opt_int(pp, "min_pixels", pr.min_pixels);
            pr.max_pixels = opt_int(pp, "max_pixels", pr.max_pixels);
            pr.resample = opt_int(pp, "resample", pr.resample);
            pr.rescale_factor = opt_flt(pp, "rescale_factor", pr.rescale_factor);
            if (int f = j.field(pp, "pixel_neg_one_to_one"); f >= 0)
                pr.pixel_neg_one_to_one = (j[f].type == 't');
            for (int c = 0; c < 3; ++c) {
                int mf = j.field(pp, "mean"), sf = j.field(pp, "std");
                if (mf >= 0 && j[mf].type == '[') {
                    int k = 0;
                    for (int e = mf + 1; e < j[mf].end && k < 3; e = j[e].end, ++k)
                        pr.mean[k] = j.number(e, 0.5f);
                }
                if (sf >= 0 && j[sf].type == '[') {
                    int k = 0;
                    for (int e = sf + 1; e < j[sf].end && k < 3; e = j[e].end, ++k)
                        pr.std[k] = j.number(e, 0.5f);
                }
            }
        }

        int slabs = j.field(0, "slabs");
        server::demand(slabs >= 0 && j[slabs].type == '[', "missing PDXV slabs");
        uint64_t prev_end = 0;
        for (int s = slabs + 1; s < j[slabs].end; s = j[s].end) {
            server::View sname = j.str(j.field(s, "name"));
            uint64_t soff = j.number<uint64_t>(j.field(s, "offset"), 0);
            uint64_t sbytes = j.number<uint64_t>(j.field(s, "bytes"), 0);
            server::demand((soff % 4096) == 0 && (sbytes % 4096) == 0 && soff >= prev_end &&
                               soff + sbytes <= header.vision_arena_bytes,
                           "corrupt PDXV slab bounds");
            prev_end = soff + sbytes;
            Slice sl{size_t(soff), size_t(sbytes)};
            if (sname == "VISION_HEADER") meta.header_slab = sl;
            else if (sname == "VISION_SPINE") meta.spine_slab = sl;
            else if (sname == "VISION_TRUNK") meta.trunk_slab = sl;
            else if (sname == "VISION_MERGER") meta.merger_slab = sl;
            else if (sname == "VISION_SCRATCH") meta.scratch_slab = sl;
        }
        server::demand(meta.header_slab.bytes == 65536 && meta.scratch_slab.offset == header.file_bytes &&
                           prev_end == header.vision_arena_bytes,
                       "invalid PDXV slab layout");

        int entries = j.field(0, "entries");
        server::demand(entries >= 0 && j[entries].type == '[', "missing PDXV entries");
        for (int e = entries + 1; e < j[entries].end; e = j[e].end) {
            PdxvTensorDesc td{};
            td.name = std::string(j.str(j.field(e, "name")));
            if (int mf = j.field(e, "matrix"); mf >= 0 && j[mf].type == '"')
                td.matrix = std::string(j.str(mf));
            if (int gf = j.field(e, "group"); gf >= 0 && j[gf].type == '"')
                td.group = std::string(j.str(gf));
            td.kind = std::string(j.str(j.field(e, "kind")));
            td.offset = j.number<size_t>(j.field(e, "offset"), 0);
            td.length = j.number<size_t>(j.field(e, "length"), 0);
            td.checksum = j.number<uint32_t>(j.field(e, "checksum"), 0);
            if (int nf = j.field(e, "n"); nf >= 0)
                td.n = j.number(nf, 0);
            if (int sh = j.field(e, "shape"); sh >= 0 && j[sh].type == '[') {
                size_t tot = 1;
                for (int se = sh + 1; se < j[sh].end; se = j[se].end)
                    tot *= size_t(std::max(1, j.number(se, 1)));
                if (td.n == 0)
                    td.n = int(tot);
            }
            if (td.kind == "quant") {
                td.rows = j.number(j.field(e, "rows"), 0);
                td.cols = j.number(j.field(e, "cols"), 0);
                td.rate = j.number(j.field(e, "rate"), 0);
                td.order = j.number(j.field(e, "order"), 0);
                td.band_id = j.number(j.field(e, "band_id"), 0);
                td.scales_offset = j.number<size_t>(j.field(e, "scales_offset"), 0);
                td.scales_length = j.number<size_t>(j.field(e, "scales_length"), 0);
                td.scales_checksum = j.number<uint32_t>(j.field(e, "scales_checksum"), 0);
                server::demand(td.scales_offset >= 65536 && td.scales_offset + td.scales_length <= header.file_bytes,
                               "PDXV quant scales extent out of bounds");
            }
            server::demand(td.offset >= 65536 && td.offset + td.length <= header.file_bytes,
                           "PDXV entry extent out of bounds");
            meta.tensors.push_back(std::move(td));
        }
    }
};

} // namespace pdx
