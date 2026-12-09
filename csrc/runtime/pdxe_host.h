#pragma once
#include "../backends/backend.h"
#include "../common/pdx_image.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <openssl/sha.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace pdx::runtime {

struct alignas(8) PdxeHeader {
    char magic[8];
    uint32_t version;
    uint32_t mode;
    uint64_t num_rows;
    uint32_t head_dim;
    uint32_t group_size;
    uint32_t row_bytes;
    uint32_t reserved;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint8_t data_sha256[32];
    uint8_t model_uuid[16];
};
static_assert(sizeof(PdxeHeader) == 104, "PdxeHeader must be 104 bytes");

namespace pdxe_detail {

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
}

inline uint16_t fp32_to_bf16_rne(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline std::string to_hex(const uint8_t *buf, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        out[2 * i] = kHex[buf[i] >> 4];
        out[2 * i + 1] = kHex[buf[i] & 0x0Fu];
    }
    return out;
}

inline std::string resolve_pdxe_path(const char *pdx_path, const char *cli_pdxe, const EngramSidecarDesc &desc) {
    if (cli_pdxe && cli_pdxe[0] != '\0')
        return std::string(cli_pdxe);
    if (!desc.present || desc.path.empty())
        return {};
    std::filesystem::path p(pdx_path);
    std::filesystem::path beside = p.parent_path() / desc.path;
    if (std::filesystem::is_regular_file(beside))
        return beside.string();
    std::filesystem::path art = std::filesystem::path("artifacts") / desc.path;
    if (std::filesystem::is_regular_file(art))
        return art.string();
    return beside.string();
}

} // namespace pdxe_detail

class PdxeHostEngine {
  public:
    const uint8_t *base = nullptr;
    const uint8_t *rows = nullptr;
    size_t file_size = 0;
    PdxeHeader hdr{};
    bool active = false;

    uint8_t *pinned_base = nullptr;
    uint16_t *pinned_ple = nullptr; // [512, 2048] BF16 (2 MiB)
    int32_t *pinned_ids = nullptr;  // [64] draft/verify IDs
    size_t pinned_ple_bytes = 2 * 1024 * 1024;

    pdx::backend::Stream h2d_stream = nullptr;
    pdx::backend::Event ids_ready_ev = nullptr;
    pdx::backend::Event ple_ready_ev = nullptr;
    pdx::backend::Event ple_consumed_ev = nullptr;

    // Exact 64-bit Qwen4 Engram table hash parameters (for num_rows == 160003584)
    int eos_token_id = 248044;
    int ngram_size = 3;
    int heads_per = 8;
    std::array<uint64_t, 3> mults = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    std::array<uint64_t, 16> head_offsets = {
        0ULL,        10000019ULL, 20000098ULL, 30000201ULL, 40000322ULL, 50000461ULL,
        60000602ULL, 70000771ULL, 80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL};
    std::array<uint64_t, 16> head_vocabs = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL, 10000139ULL, 10000141ULL,
        10000169ULL, 10000189ULL, 10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL};

    PdxeHostEngine() = default;
    PdxeHostEngine(const PdxeHostEngine &) = delete;
    PdxeHostEngine &operator=(const PdxeHostEngine &) = delete;

    void init(const char *pdx_path, const char *cli_pdxe, const EngramSidecarDesc &desc, bool verify_data_sha) {
        if (!desc.present)
            return;
        std::string resolved = pdxe_detail::resolve_pdxe_path(pdx_path, cli_pdxe, desc);
        int fd = ::open(resolved.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error("failed to open .pdxe sidecar: " + resolved);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4096) {
            ::close(fd);
            throw std::runtime_error("invalid .pdxe sidecar file size or type");
        }
        file_size = static_cast<size_t>(st.st_size);
        void *m = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED)
            throw std::runtime_error("mmap failed for .pdxe sidecar (zero GTT contract)");
        base = static_cast<const uint8_t *>(m);
        ::madvise(const_cast<uint8_t *>(base), file_size, MADV_RANDOM);

        std::memcpy(&hdr, base, sizeof(hdr));
        if (std::memcmp(hdr.magic, "PDXENG2\0", 8) != 0 || hdr.version != 2 || hdr.mode != 1 ||
            hdr.head_dim != 128 || hdr.group_size != 32 || hdr.row_bytes != 104 ||
            hdr.data_offset != 4096 || hdr.data_offset + hdr.data_bytes != file_size ||
            hdr.num_rows * hdr.row_bytes != hdr.data_bytes) {
            cleanup();
            throw std::runtime_error("invalid .pdxe header metadata");
        }
        if (desc.file_bytes && file_size != desc.file_bytes) {
            cleanup();
            throw std::runtime_error(".pdxe file size does not match PDX2 engram_sidecar.file_bytes");
        }
        if (desc.num_rows && hdr.num_rows != desc.num_rows) {
            cleanup();
            throw std::runtime_error(".pdxe num_rows does not match PDX2 engram_sidecar.num_rows");
        }
        if (!desc.model_uuid.empty() && pdxe_detail::to_hex(hdr.model_uuid, 16) != desc.model_uuid) {
            cleanup();
            throw std::runtime_error(".pdxe model_uuid mismatch against PDX2 image");
        }
        if (!desc.data_sha256.empty() && pdxe_detail::to_hex(hdr.data_sha256, 32) != desc.data_sha256) {
            cleanup();
            throw std::runtime_error(".pdxe header data_sha256 mismatch against PDX2 image");
        }
        rows = base + hdr.data_offset;
        if (verify_data_sha && !desc.data_sha256.empty()) {
            uint8_t digest[SHA256_DIGEST_LENGTH];
            SHA256(rows, static_cast<size_t>(hdr.data_bytes), digest);
            if (pdxe_detail::to_hex(digest, SHA256_DIGEST_LENGTH) != desc.data_sha256) {
                cleanup();
                throw std::runtime_error(".pdxe full data SHA-256 verification failed");
            }
        }

        eos_token_id = desc.eos_token_id;
        ngram_size = desc.ngram_size;
        heads_per = desc.heads_per;
        if (hdr.num_rows != 160003584ULL) {
            // Synthetic fixture sidecar partitioning
            for (int k = 0; k < 3; ++k)
                if (desc.multipliers[k] != 0)
                    mults[k] = desc.multipliers[k];
            uint64_t per_head = hdr.num_rows / 16ULL;
            for (int h = 0; h < 16; ++h) {
                head_offsets[h] = uint64_t(h) * per_head;
                head_vocabs[h] = per_head;
            }
        }

        pinned_ple_bytes = desc.pinned_staging_bytes ? desc.pinned_staging_bytes : (2 * 1024 * 1024);
        PDX_CHECK(pdx::backend::host_malloc(reinterpret_cast<void **>(&pinned_base), pinned_ple_bytes + 4096));
        pinned_ple = reinterpret_cast<uint16_t *>(pinned_base);
        pinned_ids = reinterpret_cast<int32_t *>(pinned_base + pinned_ple_bytes);
        std::memset(pinned_base, 0, pinned_ple_bytes + 4096);

        PDX_CHECK(pdx::backend::stream_create_nonblocking(&h2d_stream));
        PDX_CHECK(pdx::backend::event_create_disable_timing(&ids_ready_ev));
        PDX_CHECK(pdx::backend::event_create_disable_timing(&ple_ready_ev));
        PDX_CHECK(pdx::backend::event_create_disable_timing(&ple_consumed_ev));
        active = true;
    }

    ~PdxeHostEngine() { cleanup(); }

    void cleanup() {
        active = false;
        if (ple_consumed_ev) {
            (void)pdx::backend::event_destroy(ple_consumed_ev);
            ple_consumed_ev = nullptr;
        }
        if (ple_ready_ev) {
            (void)pdx::backend::event_destroy(ple_ready_ev);
            ple_ready_ev = nullptr;
        }
        if (ids_ready_ev) {
            (void)pdx::backend::event_destroy(ids_ready_ev);
            ids_ready_ev = nullptr;
        }
        if (h2d_stream) {
            (void)pdx::backend::stream_destroy(h2d_stream);
            h2d_stream = nullptr;
        }
        if (pinned_base) {
            (void)pdx::backend::host_free(pinned_base);
            pinned_base = nullptr;
            pinned_ple = nullptr;
            pinned_ids = nullptr;
        }
        if (base) {
            ::munmap(const_cast<uint8_t *>(base), file_size);
            base = nullptr;
            rows = nullptr;
        }
    }

    inline void decode_row_bf16(uint64_t row_idx, uint16_t *dst) const {
        const uint8_t *src = rows + size_t(row_idx) * 104u;
        uint16_t scales_h[4];
        uint32_t words[24];
        std::memcpy(scales_h, src, 8);
        std::memcpy(words, src + 8, 96);
        for (int g = 0; g < 4; ++g) {
            const float sc = pdxe_detail::fp16_to_fp32(scales_h[g]);
            const uint32_t *w = words + g * 6;
            for (int j = 0; j < 32; ++j) {
                const int bit = 6 * j;
                const int wi = bit >> 5;
                const int sh = bit & 31;
                uint32_t u = w[wi] >> sh;
                if (sh > 26)
                    u |= (w[wi + 1] << (32 - sh));
                const int q = static_cast<int>(u & 0x3Fu) - 32;
                dst[g * 32 + j] = pdxe_detail::fp32_to_bf16_rne(static_cast<float>(q) * sc);
            }
        }
    }

    // Gather [m, 16, 128] BF16 PLE embeddings into pinned_ple using token batch and
    // up to 2 preceding history tokens (prev1 = token at t=-1, prev2 = token at t=-2; -1 if none).
    void gather_into_pinned(const int32_t *tokens, int m, int32_t prev1, int32_t prev2) const {
        if (!active || m <= 0)
            return;
        for (int i = 0; i < m; ++i) {
            int32_t ctx[3];
            ctx[0] = tokens[i];
            int32_t raw_p1 = (i - 1 >= 0) ? tokens[i - 1] : prev1;
            int32_t raw_p2 = (i - 2 >= 0) ? tokens[i - 2] : (i == 1 ? prev1 : prev2);
            bool cut1 = (raw_p1 < 0) || (raw_p1 == eos_token_id);
            ctx[1] = cut1 ? eos_token_id : raw_p1;
            bool cut2 = cut1 || (raw_p2 < 0) || (raw_p2 == eos_token_id);
            ctx[2] = cut2 ? eos_token_id : raw_p2;

            uint16_t *tok_dst = pinned_ple + size_t(i) * 2048u;
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mults[0];
                for (int j = 1; j < n; ++j)
                    mixed ^= static_cast<uint64_t>(ctx[j]) * mults[j];
                int hbase = (n - 2) * heads_per;
                for (int g = 0; g < heads_per; ++g) {
                    int hi = hbase + g;
                    uint64_t row = (mixed % head_vocabs[hi]) + head_offsets[hi];
                    decode_row_bf16(row, tok_dst + size_t(hi) * 128u);
                }
            }
        }
    }
};

} // namespace pdx::runtime
