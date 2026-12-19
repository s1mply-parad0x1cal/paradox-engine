#pragma once
#include "json.h"
#include "pdxv_image.h"
#include "sha256.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef PDX_IMAGE_IO_NO_STB_IMPL
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#endif
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_MAX_DIMENSIONS 8192
#define STBI_FAILURE_USERMSG
// NVCC diagnoses stb's STBI_NOTUSED and STBI_FAILURE_USERMSG temporaries.
#if defined(__NVCC__)
#pragma nv_diag_push
#pragma nv_diag_suppress 550
#endif
#include "third_party/stb_image.h"
#if defined(__NVCC__)
#pragma nv_diag_pop
#endif

namespace pdx::image {

static constexpr size_t kMaxEncodedImageBytes = 64u << 20; // 64 MiB
static constexpr int kMaxImageDimension = 8192;
#ifdef PDX_FUZZ_MAX_IMAGE_PIXELS
static constexpr uint64_t kMaxImagePixels = uint64_t(PDX_FUZZ_MAX_IMAGE_PIXELS);
#else
static constexpr uint64_t kMaxImagePixels = 16777216ull;   // 16M pixels (<= 64 MiB RGBA)
#endif

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // [height, width, 3]
    Sha256::Digest sha256{};
};

struct RgbImageView {
    int width = 0;
    int height = 0;
    const uint8_t *data = nullptr;
    size_t size = 0;
};

inline bool is_allowed_image_mime(std::string_view mime) {
    return mime == "image/png" || mime == "image/jpeg" || mime == "image/jpg" || mime == "image/webp";
}

inline void decode_base64_strict_into(std::string_view b64, std::vector<uint8_t> &out,
                                      size_t max_decoded_bytes = kMaxEncodedImageBytes) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    size_t max_b64 = (max_decoded_bytes / 3 + 2) * 4;
    if (b64.empty() || b64.size() > max_b64 + max_b64 / 32)
        throw std::runtime_error("base64 image payload empty or exceeds size limit");

    out.clear();
    size_t need = std::min(max_decoded_bytes, (b64.size() / 4) * 3 + 3);
    if (out.capacity() < need)
        out.reserve(need);
    uint32_t acc = 0;
    int bits = 0;
    int pad = 0;
    size_t b64_len = 0;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')
            continue;
        ++b64_len;
        int8_t v = kDec[ch];
        if (v == -1)
            throw std::runtime_error("invalid character in base64 image payload");
        if (v == -2) {
            ++pad;
            if (pad > 2)
                throw std::runtime_error("invalid base64 padding");
            continue;
        }
        if (pad > 0)
            throw std::runtime_error("non-trailing base64 padding");
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_decoded_bytes)
                throw std::runtime_error("decoded image exceeds 64 MiB limit");
            out.push_back(uint8_t((acc >> bits) & 0xFFu));
        }
    }
    if (b64_len == 0 || (b64_len & 3u) != 0)
        throw std::runtime_error("base64 length must be a non-empty multiple of 4");
    if (pad == 1 && bits != 2)
        throw std::runtime_error("malformed base64 quantum");
    if (pad == 2 && bits != 4)
        throw std::runtime_error("malformed base64 quantum");
    if (pad == 0 && bits >= 6)
        throw std::runtime_error("dangling base64 bits");
}

inline std::vector<uint8_t> decode_base64_strict(std::string_view b64, size_t max_decoded_bytes = kMaxEncodedImageBytes) {
    std::vector<uint8_t> out;
    decode_base64_strict_into(b64, out, max_decoded_bytes);
    return out;
}

inline void decode_data_image_uri_into(std::string_view uri, std::vector<uint8_t> &out) {
    if (!uri.starts_with("data:"))
        throw std::runtime_error("only data:image/<png|jpeg|webp>;base64,... URIs are permitted (remote URLs and file paths rejected)");
    auto comma = uri.find(',');
    if (comma == std::string_view::npos)
        throw std::runtime_error("malformed data URI");
    std::string_view hdr = uri.substr(5, comma - 5);
    if (!hdr.ends_with(";base64"))
        throw std::runtime_error("data URI must specify ;base64 encoding");
    std::string_view mime = hdr.substr(0, hdr.size() - 7);
    if (!is_allowed_image_mime(mime))
        throw std::runtime_error("unsupported data URI media type");
    decode_base64_strict_into(uri.substr(comma + 1), out, kMaxEncodedImageBytes);
}

inline std::vector<uint8_t> decode_data_image_uri(std::string_view uri) {
    std::vector<uint8_t> out;
    decode_data_image_uri_into(uri, out);
    return out;
}

namespace detail {

inline uint32_t le32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint16_t le16(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t le24(const uint8_t *p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16); }

// --- Lossless WebP (VP8L) Decoder ---
struct BitReaderL {
    const uint8_t *data;
    size_t size;
    size_t byte_pos = 0;
    uint64_t val = 0;
    int bit_pos = 0;

    void fill() {
        while (bit_pos <= 56 && byte_pos < size) {
            val |= uint64_t(data[byte_pos++]) << bit_pos;
            bit_pos += 8;
        }
    }
    uint32_t peek(int n) {
        if (bit_pos < n)
            fill();
        if (bit_pos < n)
            throw std::runtime_error("unexpected EOF in VP8L bitstream");
        return uint32_t(val & ((n == 32) ? 0xFFFFFFFFull : ((1ull << n) - 1ull)));
    }
    uint32_t read_bits(int n) {
        if (n == 0)
            return 0;
        if (n < 0 || n > 24)
            throw std::runtime_error("invalid VP8L bit read width");
        uint32_t v = peek(n);
        val >>= n;
        bit_pos -= n;
        return v;
    }
};

struct HuffTable {
    static constexpr int kRootBits = 8;
    struct Entry {
        uint8_t bits = 0;
        uint16_t sym = 0;
    };
    std::vector<uint16_t> counts;
    std::vector<uint16_t> syms;
    int max_len = 0;
    bool is_trivial = false;
    uint16_t trivial_sym = 0;

    void build(const std::vector<int> &code_lengths, int alphabet_size) {
        is_trivial = false;
        counts.assign(16, 0);
        int nonzero = 0;
        int last_sym = 0;
        max_len = 0;
        for (int s = 0; s < alphabet_size; ++s) {
            int l = code_lengths[s];
            if (l < 0 || l > 15)
                throw std::runtime_error("invalid VP8L Huffman code length");
            if (l > 0) {
                ++counts[l];
                ++nonzero;
                last_sym = s;
                if (l > max_len)
                    max_len = l;
            }
        }
        if (nonzero == 0)
            throw std::runtime_error("empty VP8L Huffman code");
        if (nonzero == 1 && code_lengths[last_sym] <= 1) {
            is_trivial = true;
            trivial_sym = uint16_t(last_sym);
            return;
        }
        int left = 1;
        for (int len = 1; len <= 15; ++len) {
            left = (left << 1) - int(counts[len]);
            if (left < 0)
                throw std::runtime_error("oversubscribed VP8L Huffman tree");
        }
        // Build flat bit-reversed canonical decode map (fast + simple + exact <= 15 bits)
        // Store per-length offsets for tableless O(max_len <= 15) bit-by-bit / prefix lookup
        syms.assign(alphabet_size, 0);
        uint32_t code = 0;
        for (int bits = 1; bits <= 15; ++bits) {
            code = (code + counts[bits - 1]) << 1;
        }
        sorted_syms.clear();
        std::array<int, 16> offs{};
        int total = 0;
        for (int bits = 1; bits <= 15; ++bits) {
            offs[bits] = total;
            total += counts[bits];
        }
        sorted_syms.resize(total);
        std::array<int, 16> cur_offs = offs;
        for (int s = 0; s < alphabet_size; ++s) {
            int l = code_lengths[s];
            if (l > 0)
                sorted_syms[cur_offs[l]++] = uint16_t(s);
        }
    }

    std::vector<uint16_t> sorted_syms;

    uint16_t read_symbol(BitReaderL &br) const {
        if (is_trivial)
            return trivial_sym;
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= max_len; ++len) {
            code |= int(br.read_bits(1));
            int c = int(counts[len]);
            if (code - c < first)
                return sorted_syms[size_t(index + (code - first))];
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        throw std::runtime_error("invalid VP8L Huffman code");
    }
};

inline HuffTable read_huff_table(BitReaderL &br, int alphabet_size) {
    static constexpr int kCodeLenOrder[19] = {17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    std::vector<int> lens(alphabet_size, 0);
    if (br.read_bits(1)) {
        int num_syms = int(br.read_bits(1)) + 1;
        int is_first_8 = int(br.read_bits(1));
        int s0 = int(br.read_bits(is_first_8 ? 8 : 1));
        if (s0 >= alphabet_size)
            throw std::runtime_error("VP8L simple symbol out of range");
        lens[s0] = 1;
        if (num_syms == 2) {
            int s1 = int(br.read_bits(8));
            if (s1 >= alphabet_size)
                throw std::runtime_error("VP8L second symbol out of range");
            lens[s1] = 1;
        }
    } else {
        int num_cl_codes = int(br.read_bits(4)) + 4;
        std::vector<int> cl_lens(19, 0);
        for (int i = 0; i < num_cl_codes; ++i)
            cl_lens[kCodeLenOrder[i]] = int(br.read_bits(3));
        HuffTable cl_tab;
        cl_tab.build(cl_lens, 19);

        int max_sym = alphabet_size;
        if (br.read_bits(1)) {
            int lb = 2 + 2 * int(br.read_bits(3));
            max_sym = 2 + int(br.read_bits(lb));
            if (max_sym > alphabet_size)
                throw std::runtime_error("VP8L max_symbol exceeds alphabet");
        }
        int prev_len = 8;
        for (int i = 0; i < max_sym;) {
            int sym = cl_tab.read_symbol(br);
            if (sym < 16) {
                lens[i++] = sym;
                if (sym > 0)
                    prev_len = sym;
            } else {
                int rep = 0;
                int val = 0;
                if (sym == 16) {
                    rep = int(br.read_bits(2)) + 3;
                    val = prev_len;
                } else if (sym == 17) {
                    rep = int(br.read_bits(3)) + 3;
                } else {
                    rep = int(br.read_bits(7)) + 11;
                }
                if (i + rep > max_sym)
                    throw std::runtime_error("VP8L code length repeat overflow");
                for (int r = 0; r < rep; ++r)
                    lens[i++] = val;
            }
        }
    }
    HuffTable t;
    t.build(lens, alphabet_size);
    return t;
}

inline int vp8l_lz_extra(int code, BitReaderL &br) {
    if (code < 4)
        return code + 1;
    int eb = (code - 2) >> 1;
    int off = (2 + (code & 1)) << eb;
    return off + int(br.read_bits(eb)) + 1;
}

inline uint8_t add_u8(uint8_t a, uint8_t b) { return uint8_t((int(a) + int(b)) & 0xFF); }

inline int8_t s8(uint8_t u) { return static_cast<int8_t>(u); }

inline uint32_t pred_avg2(uint32_t a, uint32_t b) {
    uint32_t res = 0;
    for (int c = 0; c < 4; ++c) {
        uint32_t va = (a >> (c * 8)) & 0xFFu;
        uint32_t vb = (b >> (c * 8)) & 0xFFu;
        res |= ((va + vb) >> 1) << (c * 8);
    }
    return res;
}

inline uint32_t pred_clamp_add_sub(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t res = 0;
    for (int ch = 0; ch < 4; ++ch) {
        int va = int((a >> (ch * 8)) & 0xFFu);
        int vb = int((b >> (ch * 8)) & 0xFFu);
        int vc = int((c >> (ch * 8)) & 0xFFu);
        int v = std::clamp(va + vb - vc, 0, 255);
        res |= uint32_t(v) << (ch * 8);
    }
    return res;
}

inline uint32_t pred_select(uint32_t L, uint32_t T, uint32_t TL) {
    int pa = 0, pb = 0;
    for (int ch = 0; ch < 4; ++ch) {
        int l = int((L >> (ch * 8)) & 0xFFu);
        int t = int((T >> (ch * 8)) & 0xFFu);
        int tl = int((TL >> (ch * 8)) & 0xFFu);
        int g = l + t - tl;
        pa += std::abs(g - l);
        pb += std::abs(g - t);
    }
    return (pa <= pb) ? L : T;
}

inline uint32_t pred_clamp_half(uint32_t a, uint32_t b, uint32_t c) {
    (void)b;
    uint32_t res = 0;
    for (int ch = 0; ch < 4; ++ch) {
        int va = int((a >> (ch * 8)) & 0xFFu);
        int vc = int((c >> (ch * 8)) & 0xFFu);
        int v = std::clamp(va + ((va - vc) >> 1), 0, 255);
        res |= uint32_t(v) << (ch * 8);
    }
    return res;
}

inline std::vector<uint32_t> vp8l_decode_image(BitReaderL &br, int width, int height, bool is_top_level, int depth = 0) {
    if (depth > 8)
        throw std::runtime_error("VP8L recursion depth exceeded");
    if (width <= 0 || height <= 0 || uint64_t(width) * uint64_t(height) > kMaxImagePixels)
        throw std::runtime_error("VP8L image dimensions exceed bounds");

    enum XformType { kPred = 0, kColor = 1, kSubGreen = 2, kPalette = 3 };
    struct Transform {
        int type = 0;
        int bits = 0;
        int xsize = 0;
        int ysize = 0;
        std::vector<uint32_t> data;
    };
    std::vector<Transform> transforms;
    int cur_w = width;

    while (is_top_level && br.read_bits(1)) {
        int ttype = int(br.read_bits(2));
        for (const auto &prev : transforms)
            if (prev.type == ttype)
                throw std::runtime_error("duplicate VP8L transform");
        Transform xf;
        xf.type = ttype;
        if (ttype == kPred || ttype == kColor) {
            xf.bits = int(br.read_bits(3)) + 2;
            int bs = 1 << xf.bits;
            xf.xsize = (cur_w + bs - 1) >> xf.bits;
            xf.ysize = (height + bs - 1) >> xf.bits;
            xf.data = vp8l_decode_image(br, xf.xsize, xf.ysize, false, depth + 1);
        } else if (ttype == kPalette) {
            int pal_sz = int(br.read_bits(8)) + 1;
            int width_bits = (pal_sz <= 2) ? 3 : (pal_sz <= 4) ? 2 : (pal_sz <= 16) ? 1 : 0;
            xf.bits = width_bits;
            xf.xsize = cur_w;
            xf.data = vp8l_decode_image(br, pal_sz, 1, false, depth + 1);
            for (int i = 1; i < pal_sz; ++i) {
                uint32_t p = xf.data[i - 1], c = xf.data[i];
                uint32_t out = 0;
                for (int ch = 0; ch < 4; ++ch)
                    out |= uint32_t(add_u8(uint8_t(p >> (ch * 8)), uint8_t(c >> (ch * 8)))) << (ch * 8);
                xf.data[i] = out;
            }
            int pack = 1 << width_bits;
            cur_w = (cur_w + pack - 1) >> width_bits;
        }
        transforms.push_back(std::move(xf));
    }

    int cc_bits = 0;
    if (br.read_bits(1)) {
        cc_bits = int(br.read_bits(4));
        if (cc_bits < 1 || cc_bits > 11)
            throw std::runtime_error("invalid VP8L color cache bits");
    }
    int cc_size = cc_bits ? (1 << cc_bits) : 0;

    int meta_bits = 0;
    int meta_w = 0, meta_h = 0;
    std::vector<uint32_t> meta_img;
    int num_groups = 1;
    if (is_top_level && br.read_bits(1)) {
        meta_bits = int(br.read_bits(3)) + 2;
        int mbs = 1 << meta_bits;
        meta_w = (cur_w + mbs - 1) >> meta_bits;
        meta_h = (height + mbs - 1) >> meta_bits;
        meta_img = vp8l_decode_image(br, meta_w, meta_h, false, depth + 1);
        for (uint32_t px : meta_img) {
            int gid = int((px >> 8) & 0xFFFFu);
            if (gid + 1 > num_groups)
                num_groups = gid + 1;
        }
        if (num_groups > 4096)
            throw std::runtime_error("VP8L excessive Huffman groups");
    }

    struct Group {
        HuffTable t[5];
    };
    std::vector<Group> groups(num_groups);
    const int g_alpha = 256 + 24 + cc_size;
    const int alphas[5] = {g_alpha, 256, 256, 256, 40};
    for (int g = 0; g < num_groups; ++g)
        for (int k = 0; k < 5; ++k)
            groups[g].t[k] = read_huff_table(br, alphas[k]);

    std::vector<uint32_t> img(size_t(cur_w) * size_t(height));
    std::vector<uint32_t> cc(size_t(cc_size), 0u);
    auto cc_insert = [&](uint32_t argb) {
        if (cc_bits > 0)
            cc[(uint32_t(0x1e35a7bdu) * argb) >> (32 - cc_bits)] = argb;
    };

    static constexpr int8_t kDistMap[120][2] = {
        {0,1},{1,0},{1,1},{-1,1},{0,2},{2,0},{1,2},{-1,2},{2,1},{-2,1},{2,2},{-2,2},{0,3},{3,0},{1,3},{-1,3},
        {3,1},{-3,1},{2,3},{-2,3},{3,2},{-3,2},{0,4},{4,0},{1,4},{-1,4},{4,1},{-4,1},{3,3},{-3,3},{2,4},{-2,4},
        {4,2},{-4,2},{0,5},{3,4},{-3,4},{4,3},{-4,3},{5,0},{1,5},{-1,5},{5,1},{-5,1},{2,5},{-2,5},{5,2},{-5,2},
        {4,4},{-4,4},{3,5},{-3,5},{5,3},{-5,3},{0,6},{6,0},{1,6},{-1,6},{6,1},{-6,1},{2,6},{-2,6},{6,2},{-6,2},
        {4,5},{-4,5},{5,4},{-5,4},{3,6},{-3,6},{6,3},{-6,3},{0,7},{7,0},{1,7},{-1,7},{5,5},{-5,5},{7,1},{-7,1},
        {4,6},{-4,6},{6,4},{-6,4},{2,7},{-2,7},{7,2},{-7,2},{3,7},{-3,7},{7,3},{-7,3},{5,6},{-5,6},{6,5},{-6,5},
        {8,0},{4,7},{-4,7},{7,4},{-7,4},{8,1},{8,2},{6,6},{-6,6},{8,3},{5,7},{-5,7},{7,5},{-7,5},{8,4},{6,7},
        {-6,7},{7,6},{-7,6},{8,5},{7,7},{-7,7},{8,6},{8,7},
    };

    const size_t total_px = size_t(cur_w) * size_t(height);
    for (size_t pos = 0; pos < total_px;) {
        int x = int(pos % size_t(cur_w));
        int y = int(pos / size_t(cur_w));
        int gid = 0;
        if (meta_bits > 0)
            gid = int((meta_img[size_t(y >> meta_bits) * size_t(meta_w) + size_t(x >> meta_bits)] >> 8) & 0xFFFFu);
        const Group &gr = groups[gid];
        uint16_t sym = gr.t[0].read_symbol(br);
        if (sym < 256) {
            uint32_t g_v = sym;
            uint32_t r_v = gr.t[1].read_symbol(br);
            uint32_t b_v = gr.t[2].read_symbol(br);
            uint32_t a_v = gr.t[3].read_symbol(br);
            uint32_t argb = (a_v << 24) | (r_v << 16) | (g_v << 8) | b_v;
            img[pos++] = argb;
            cc_insert(argb);
        } else if (sym < 256 + 24) {
            int len = vp8l_lz_extra(sym - 256, br);
            int dsym = gr.t[4].read_symbol(br);
            int dcode = vp8l_lz_extra(dsym, br);
            int dist = dcode;
            if (dcode <= 120) {
                int dx = kDistMap[dcode - 1][0], dy = kDistMap[dcode - 1][1];
                dist = std::max(1, dx + dy * cur_w);
            } else {
                dist = dcode - 120;
            }
            if (size_t(dist) > pos || pos + size_t(len) > total_px)
                throw std::runtime_error("VP8L LZ77 backreference out of range");
            for (int i = 0; i < len; ++i) {
                uint32_t argb = img[pos - size_t(dist)];
                img[pos++] = argb;
                cc_insert(argb);
            }
        } else {
            uint32_t argb = cc[sym - 256 - 24];
            img[pos++] = argb;
        }
    }

    // Apply inverse transforms in reverse order
    for (int ti = int(transforms.size()) - 1; ti >= 0; --ti) {
        const auto &xf = transforms[ti];
        if (xf.type == kSubGreen) {
            for (size_t i = 0; i < img.size(); ++i) {
                uint32_t c = img[i];
                uint8_t g = uint8_t((c >> 8) & 0xFFu);
                uint8_t r = add_u8(uint8_t((c >> 16) & 0xFFu), g);
                uint8_t b = add_u8(uint8_t(c & 0xFFu), g);
                img[i] = (c & 0xFF00FF00u) | (uint32_t(r) << 16) | b;
            }
        } else if (xf.type == kColor) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < cur_w; ++x) {
                    uint32_t m = xf.data[size_t(y >> xf.bits) * size_t(xf.xsize) + size_t(x >> xf.bits)];
                    int8_t g_to_r = s8(uint8_t(m & 0xFFu));
                    int8_t g_to_b = s8(uint8_t((m >> 8) & 0xFFu));
                    int8_t r_to_b = s8(uint8_t((m >> 16) & 0xFFu));
                    size_t idx = size_t(y) * size_t(cur_w) + size_t(x);
                    uint32_t c = img[idx];
                    int8_t r_s = s8(uint8_t((c >> 16) & 0xFFu));
                    int8_t g_s = s8(uint8_t((c >> 8) & 0xFFu));
                    uint8_t r_o = add_u8(uint8_t(r_s), uint8_t((int(g_to_r) * int(g_s)) >> 5));
                    int dr = (int(g_to_b) * int(g_s)) >> 5;
                    int db = (int(r_to_b) * int(s8(r_o))) >> 5;
                    uint8_t b_o = uint8_t((int(c & 0xFFu) + dr + db) & 0xFF);
                    img[idx] = (c & 0xFF00FF00u) | (uint32_t(r_o) << 16) | b_o;
                }
            }
        } else if (xf.type == kPred) {
            std::vector<uint32_t> out(img.size());
            out[0] = img[0] ^ 0xFF000000u; // Wait: top-left pixel predicted from 0xFF000000
            auto add_argb = [](uint32_t a, uint32_t b) {
                return (uint32_t(add_u8(uint8_t(a >> 24), uint8_t(b >> 24))) << 24) |
                       (uint32_t(add_u8(uint8_t(a >> 16), uint8_t(b >> 16))) << 16) |
                       (uint32_t(add_u8(uint8_t(a >> 8), uint8_t(b >> 8))) << 8) |
                       uint32_t(add_u8(uint8_t(a), uint8_t(b)));
            };
            out[0] = add_argb(img[0], 0xFF000000u);
            for (int x = 1; x < cur_w; ++x)
                out[x] = add_argb(img[x], out[x - 1]);
            for (int y = 1; y < height; ++y) {
                out[size_t(y) * cur_w] = add_argb(img[size_t(y) * cur_w], out[size_t(y - 1) * cur_w]);
                for (int x = 1; x < cur_w; ++x) {
                    int mode = int((xf.data[size_t(y >> xf.bits) * size_t(xf.xsize) + size_t(x >> xf.bits)] >> 8) & 0xFFu);
                    uint32_t L = out[size_t(y) * cur_w + size_t(x - 1)];
                    uint32_t T = out[size_t(y - 1) * cur_w + size_t(x)];
                    uint32_t TL = out[size_t(y - 1) * cur_w + size_t(x - 1)];
                    uint32_t TR = (x + 1 < cur_w) ? out[size_t(y - 1) * cur_w + size_t(x + 1)] : out[size_t(y) * cur_w];
                    uint32_t p = 0xFF000000u;
                    switch (mode) {
                    case 0: p = 0xFF000000u; break;
                    case 1: p = L; break;
                    case 2: p = T; break;
                    case 3: p = TR; break;
                    case 4: p = TL; break;
                    case 5: p = pred_avg2(pred_avg2(L, TR), T); break;
                    case 6: p = pred_avg2(L, TL); break;
                    case 7: p = pred_avg2(L, T); break;
                    case 8: p = pred_avg2(TL, T); break;
                    case 9: p = pred_avg2(T, TR); break;
                    case 10: p = pred_avg2(pred_avg2(L, TL), pred_avg2(T, TR)); break;
                    case 11: p = pred_select(L, T, TL); break;
                    case 12: p = pred_clamp_add_sub(L, T, TL); break;
                    case 13: {
                        uint32_t avg = pred_avg2(L, T);
                        uint32_t res = 0;
                        for (int ch = 0; ch < 4; ++ch) {
                            int va = int((avg >> (ch * 8)) & 0xFFu);
                            int vc = int((TL >> (ch * 8)) & 0xFFu);
                            res |= uint32_t(std::clamp(va + ((va - vc) >> 1), 0, 255)) << (ch * 8);
                        }
                        p = res;
                        break;
                    }
                    default: throw std::runtime_error("invalid VP8L predictor mode");
                    }
                    out[size_t(y) * cur_w + size_t(x)] = add_argb(img[size_t(y) * cur_w + size_t(x)], p);
                }
            }
            img = std::move(out);
        } else if (xf.type == kPalette) {
            int wb = xf.bits;
            int out_w = xf.xsize;
            int mask = (1 << (8 >> wb)) - 1;
            int bits_per_px = 8 >> wb;
            std::vector<uint32_t> out(size_t(out_w) * size_t(height));
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < out_w; ++x) {
                    int packed_x = x >> wb;
                    uint32_t px = img[size_t(y) * size_t(cur_w) + size_t(packed_x)];
                    int g = int((px >> 8) & 0xFFu);
                    int idx = (wb == 0) ? g : ((g >> ((x & ((1 << wb) - 1)) * bits_per_px)) & mask);
                    out[size_t(y) * size_t(out_w) + size_t(x)] = (size_t(idx) < xf.data.size()) ? xf.data[idx] : 0u;
                }
            }
            img = std::move(out);
            cur_w = out_w;
        }
    }
    return img;
}

inline RgbImage decode_vp8l_chunk(const uint8_t *buf, size_t len) {
    if (len < 5 || buf[0] != 0x2Fu)
        throw std::runtime_error("invalid VP8L signature");
    uint32_t h = le32(buf + 1);
    int w = int(h & 0x3FFFu) + 1;
    int ht = int((h >> 14) & 0x3FFFu) + 1;
    if (w > kMaxImageDimension || ht > kMaxImageDimension || uint64_t(w) * ht > kMaxImagePixels)
        throw std::runtime_error("VP8L dimensions exceed limit");
    BitReaderL br{buf + 5, len - 5};
    auto argb = vp8l_decode_image(br, w, ht, true);
    RgbImage out;
    out.width = w;
    out.height = ht;
    out.rgb.resize(size_t(w) * size_t(ht) * 3);
    for (size_t i = 0; i < argb.size(); ++i) {
        uint32_t c = argb[i];
        out.rgb[i * 3 + 0] = uint8_t((c >> 16) & 0xFFu);
        out.rgb[i * 3 + 1] = uint8_t((c >> 8) & 0xFFu);
        out.rgb[i * 3 + 2] = uint8_t(c & 0xFFu);
    }
    return out;
}

// --- RFC 6386 Intra-Frame Lossy WebP (VP8 ) Decoder ---
struct VP8Bool {
    const uint8_t *p = nullptr, *end = nullptr;
    uint32_t value = 0, range = 255;
    int bit_count = -8;
    void init(const uint8_t *data, size_t sz) {
        if (sz < 2)
            throw std::runtime_error("truncated VP8 partition");
        p = data + 2;
        end = data + sz;
        value = (uint32_t(data[0]) << 8) | uint32_t(data[1]);
        range = 255;
        bit_count = 0;
        if (value >= (range << 8))
            throw std::runtime_error("corrupt VP8 boolean coder state");
    }
    int get_bit(int prob) {
        uint32_t split = 1u + (((range - 1u) * uint32_t(prob)) >> 8);
        uint32_t bigsplit = split << 8;
        int bit = 0;
        if (value >= bigsplit) {
            range -= split;
            value -= bigsplit;
            bit = 1;
        } else {
            range = split;
        }
        while (range < 128u) {
            range <<= 1;
            value <<= 1;
            if (++bit_count == 8) {
                bit_count = 0;
                if (p < end)
                    value |= *p++;
            }
        }
        return bit;
    }
    int get_uint(int n) {
        int v = 0;
        for (int i = n - 1; i >= 0; --i)
            v = (v << 1) | get_bit(128);
        return v;
    }
    int get_signed(int n) {
        int v = get_uint(n);
        return get_bit(128) ? -v : v;
    }
};

inline void vp8_idct4x4(const int32_t *in, uint8_t *dst, int stride, bool add_only_dc) {
    if (add_only_dc) {
        int64_t dc = (int64_t(in[0]) + 4) >> 3;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                dst[r * stride + c] = uint8_t(std::clamp<int64_t>(int64_t(dst[r * stride + c]) + dc, 0, 255));
        return;
    }
    int64_t tmp[16]{};
    static constexpr int64_t C1 = 20091, C2 = 35468;
    for (int i = 0; i < 4; ++i) {
        int64_t in0 = in[i], in4 = in[4 + i], in8 = in[8 + i], in12 = in[12 + i];
        int64_t a1 = in0 + in8;
        int64_t b1 = in0 - in8;
        int64_t t1 = (in4 * C2) >> 16;
        int64_t t2 = in12 + ((in12 * C1) >> 16);
        int64_t c1 = t1 - t2;
        t1 = in4 + ((in4 * C1) >> 16);
        t2 = (in12 * C2) >> 16;
        int64_t d1 = t1 + t2;
        tmp[i] = a1 + d1;
        tmp[12 + i] = a1 - d1;
        tmp[4 + i] = b1 + c1;
        tmp[8 + i] = b1 - c1;
    }
    for (int r = 0; r < 4; ++r) {
        const int64_t *p = tmp + r * 4;
        int64_t a1 = p[0] + p[2];
        int64_t b1 = p[0] - p[2];
        int64_t t1 = (p[1] * C2) >> 16;
        int64_t t2 = p[3] + ((p[3] * C1) >> 16);
        int64_t c1 = t1 - t2;
        t1 = p[1] + ((p[1] * C1) >> 16);
        t2 = (p[3] * C2) >> 16;
        int64_t d1 = t1 + t2;
        dst[r * stride + 0] = uint8_t(std::clamp<int64_t>(int64_t(dst[r * stride + 0]) + ((a1 + d1 + 4) >> 3), 0, 255));
        dst[r * stride + 3] = uint8_t(std::clamp<int64_t>(int64_t(dst[r * stride + 3]) + ((a1 - d1 + 4) >> 3), 0, 255));
        dst[r * stride + 1] = uint8_t(std::clamp<int64_t>(int64_t(dst[r * stride + 1]) + ((b1 + c1 + 4) >> 3), 0, 255));
        dst[r * stride + 2] = uint8_t(std::clamp<int64_t>(int64_t(dst[r * stride + 2]) + ((b1 - c1 + 4) >> 3), 0, 255));
    }
}

inline void vp8_iwht4x4(const int32_t *in, int32_t *out) {
    int64_t tmp[16]{};
    for (int i = 0; i < 4; ++i) {
        int64_t a = int64_t(in[i]) + in[12 + i], b = int64_t(in[4 + i]) + in[8 + i];
        int64_t c = int64_t(in[4 + i]) - in[8 + i], d = int64_t(in[i]) - in[12 + i];
        tmp[i] = a + b;
        tmp[4 + i] = c + d;
        tmp[8 + i] = a - b;
        tmp[12 + i] = d - c;
    }
    for (int i = 0; i < 4; ++i) {
        int64_t a = tmp[i * 4 + 0] + tmp[i * 4 + 3], b = tmp[i * 4 + 1] + tmp[i * 4 + 2];
        int64_t c = tmp[i * 4 + 1] - tmp[i * 4 + 2], d = tmp[i * 4 + 0] - tmp[i * 4 + 3];
        out[i * 4 + 0] = int32_t(std::clamp<int64_t>((a + b + 3) >> 3, INT32_MIN / 2, INT32_MAX / 2));
        out[i * 4 + 1] = int32_t(std::clamp<int64_t>((c + d + 3) >> 3, INT32_MIN / 2, INT32_MAX / 2));
        out[i * 4 + 2] = int32_t(std::clamp<int64_t>((a - b + 3) >> 3, INT32_MIN / 2, INT32_MAX / 2));
        out[i * 4 + 3] = int32_t(std::clamp<int64_t>((d - c + 3) >> 3, INT32_MIN / 2, INT32_MAX / 2));
    }
}

inline RgbImage decode_vp8_chunk(const uint8_t *buf, size_t len) {
    if (len < 10)
        throw std::runtime_error("truncated VP8 frame");
    uint32_t ftag = le24(buf);
    if ((ftag & 1u) != 0)
        throw std::runtime_error("VP8 interframe not supported");
    uint32_t p0_sz = ftag >> 5;
    if (buf[3] != 0x9Du || buf[4] != 0x01u || buf[5] != 0x2Au)
        throw std::runtime_error("invalid VP8 keyframe start code");
    int w = int(le16(buf + 6) & 0x3FFFu);
    int h = int(le16(buf + 8) & 0x3FFFu);
    if (w <= 0 || h <= 0 || w > kMaxImageDimension || h > kMaxImageDimension || uint64_t(w) * h > kMaxImagePixels)
        throw std::runtime_error("VP8 dimensions out of range");
    if (10 + size_t(p0_sz) > len)
        throw std::runtime_error("VP8 partition 0 out of bounds");

    VP8Bool bh{};
    bh.init(buf + 10, p0_sz);
    (void)bh.get_uint(1); // color_space
    (void)bh.get_uint(1); // clamp

    bool seg_enabled = bh.get_bit(128);
    int seg_q[4]{}, seg_abs = 0;
    uint8_t seg_probs[3] = {255, 255, 255};
    if (seg_enabled) {
        bool upd_map = bh.get_bit(128), upd_data = bh.get_bit(128);
        if (upd_data) {
            seg_abs = bh.get_bit(128);
            for (int i = 0; i < 4; ++i)
                seg_q[i] = bh.get_bit(128) ? bh.get_signed(7) : 0;
            for (int i = 0; i < 4; ++i)
                if (bh.get_bit(128))
                    (void)bh.get_signed(6);
        }
        if (upd_map)
            for (int i = 0; i < 3; ++i)
                seg_probs[i] = bh.get_bit(128) ? uint8_t(bh.get_uint(8)) : 255;
    }
    (void)bh.get_uint(1); // filter_type
    int lf_level = bh.get_uint(6);
    int sharpness = bh.get_uint(3);
    (void)lf_level;
    (void)sharpness;
    if (bh.get_bit(128)) { // mode_ref_lf_delta_enabled
        if (bh.get_bit(128)) {
            for (int i = 0; i < 4; ++i)
                if (bh.get_bit(128))
                    (void)bh.get_signed(6);
            for (int i = 0; i < 4; ++i)
                if (bh.get_bit(128))
                    (void)bh.get_signed(6);
        }
    }
    int log2_parts = bh.get_uint(2);
    int n_parts = 1 << log2_parts;
    size_t part_hdr_off = 10 + size_t(p0_sz);
    if (part_hdr_off + size_t(n_parts - 1) * 3 > len)
        throw std::runtime_error("VP8 partition table truncated");
    std::array<VP8Bool, 8> tp{};
    size_t pcur = part_hdr_off + size_t(n_parts - 1) * 3;
    for (int i = 0; i < n_parts; ++i) {
        size_t psz = (i + 1 < n_parts) ? le24(buf + part_hdr_off + size_t(i) * 3) : (len - pcur);
        if (pcur + psz > len)
            throw std::runtime_error("VP8 token partition out of bounds");
        tp[i].init(buf + pcur, psz);
        pcur += psz;
    }

    int q_base = bh.get_uint(7);
    int dq_y1 = bh.get_bit(128) ? bh.get_signed(4) : 0;
    int dq_y2dc = bh.get_bit(128) ? bh.get_signed(4) : 0;
    int dq_y2ac = bh.get_bit(128) ? bh.get_signed(4) : 0;
    int dq_uvdc = bh.get_bit(128) ? bh.get_signed(4) : 0;
    int dq_uvac = bh.get_bit(128) ? bh.get_signed(4) : 0;
    (void)bh.get_bit(128); // refresh_entropy_probs

    static constexpr uint16_t kDcQLookup[128] = {
        4,5,6,7,8,9,10,10,11,12,13,14,15,16,17,17,18,19,20,20,21,21,22,22,23,23,24,25,25,26,27,28,29,30,31,32,33,34,35,36,
        37,37,38,39,40,41,42,43,44,45,46,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,
        75,76,76,77,78,79,80,81,82,83,84,85,86,87,88,89,91,93,95,96,98,100,101,102,104,106,108,110,112,114,116,118,122,124,126,128,
        130,132,134,136,138,140,143,145,148,151,154,157};
    static constexpr uint16_t kAcQLookup[128] = {
        4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,
        44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96,98,100,102,104,106,108,
        110,112,114,116,119,122,125,128,131,134,137,140,143,146,149,152,155,158,161,164,167,170,173,177,181,185,189,193,197,201,205,209,
        213,217,221,225,229,234,239,245,249,254,259,264,269,274,279,284};

    static constexpr uint8_t kDefaultCoeffProbs[4][8][3][11] = {
        { // Y (without Y2)
            {{128,128,128,128,128,128,128,128,128,128,128},{128,128,128,128,128,128,128,128,128,128,128},{128,128,128,128,128,128,128,128,128,128,128}},
            {{253,136,254,255,228,219,128,128,128,128,128},{189,129,242,255,227,213,255,219,128,128,128},{106,126,227,252,214,209,255,255,128,128,128}},
            {{1,98,248,255,236,226,255,255,128,128,128},{181,133,238,254,221,234,255,154,128,128,128},{78,134,202,247,198,180,255,219,128,128,128}},
            {{1,185,249,255,243,255,128,128,128,128,128},{184,150,247,255,236,224,128,128,128,128,128},{77,110,216,255,236,230,128,128,128,128,128}},
            {{1,101,251,255,241,255,128,128,128,128,128},{170,139,241,252,236,209,255,255,128,128,128},{37,116,196,243,228,255,255,255,128,128,128}},
            {{1,204,254,255,245,255,128,128,128,128,128},{207,160,250,255,238,128,128,128,128,128,128},{102,103,231,255,211,171,128,128,128,128,128}},
            {{1,152,252,255,240,255,128,128,128,128,128},{177,135,243,255,234,225,128,128,128,128,128},{80,129,211,255,194,224,128,128,128,128,128}},
            {{1,1,255,128,128,128,128,128,128,128,128},{246,1,255,128,128,128,128,128,128,128,128},{255,128,128,128,128,128,128,128,128,128,128}},
        },
        { // Y2
            {{198,35,237,223,193,187,162,160,145,155,62},{131,45,198,221,172,176,220,157,252,221,1},{68,47,146,208,149,167,221,162,255,223,128}},
            {{1,149,241,255,221,224,255,255,128,128,128},{184,141,234,253,222,220,255,199,128,128,128},{81,99,181,242,176,190,249,202,255,255,128}},
            {{1,129,232,253,214,197,242,196,255,255,128},{99,121,210,250,201,198,255,202,128,128,128},{23,91,163,242,170,187,247,210,255,255,128}},
            {{1,200,246,255,234,255,128,128,128,128,128},{109,178,241,255,231,245,255,255,128,128,128},{44,130,201,253,205,192,255,255,128,128,128}},
            {{1,132,239,251,219,209,255,165,128,128,128},{94,136,225,251,218,190,255,255,128,128,128},{22,100,174,245,186,161,255,199,128,128,128}},
            {{1,182,249,255,232,235,128,128,128,128,128},{124,143,241,255,227,234,128,128,128,128,128},{35,77,181,251,193,211,255,205,128,128,128}},
            {{1,157,247,255,236,231,255,255,128,128,128},{121,141,235,255,225,227,255,255,128,128,128},{45,99,188,251,195,217,255,224,128,128,128}},
            {{1,1,251,255,213,255,128,128,128,128,128},{203,1,248,255,255,128,128,128,128,128,128},{137,1,177,255,224,255,128,128,128,128,128}},
        },
        { // UV
            {{253,9,248,251,207,208,255,192,128,128,128},{175,13,224,243,193,185,249,198,255,255,128},{73,17,171,221,161,179,236,167,255,234,128}},
            {{1,95,247,253,212,183,255,255,128,128,128},{239,90,244,250,211,209,255,255,128,128,128},{155,77,195,248,188,195,255,255,128,128,128}},
            {{1,24,239,251,218,219,255,205,128,128,128},{201,51,219,255,196,186,128,128,128,128,128},{69,46,190,239,201,218,255,228,128,128,128}},
            {{1,191,251,255,255,128,128,128,128,128,128},{223,165,249,255,213,255,128,128,128,128,128},{141,124,248,255,255,128,128,128,128,128,128}},
            {{1,16,248,255,255,128,128,128,128,128,128},{190,36,230,255,236,255,128,128,128,128,128},{149,1,255,128,128,128,128,128,128,128,128}},
            {{1,226,255,128,128,128,128,128,128,128,128},{247,192,255,128,128,128,128,128,128,128,128},{240,128,255,128,128,128,128,128,128,128,128}},
            {{1,134,252,255,255,128,128,128,128,128,128},{213,62,250,255,255,128,128,128,128,128,128},{55,93,255,128,128,128,128,128,128,128,128}},
            {{128,128,128,128,128,128,128,128,128,128,128},{128,128,128,128,128,128,128,128,128,128,128},{128,128,128,128,128,128,128,128,128,128,128}},
        },
        { // Y (with Y2)
            {{202,24,213,235,186,191,220,160,240,175,255},{126,38,182,232,169,184,228,174,255,187,128},{61,46,138,219,151,178,240,170,255,216,128}},
            {{1,112,230,250,199,191,247,159,255,255,128},{166,109,228,252,211,215,255,174,128,128,128},{39,77,162,232,172,180,245,178,255,255,128}},
            {{1,52,220,246,198,199,249,220,255,255,128},{124,74,191,243,183,193,250,221,255,255,128},{24,71,130,219,154,170,243,182,255,255,128}},
            {{1,182,225,249,219,240,255,224,128,128,128},{149,150,226,252,216,205,255,171,128,128,128},{28,108,170,242,183,194,254,223,255,255,128}},
            {{1,81,230,252,204,203,255,192,128,128,128},{123,102,209,247,188,196,255,233,128,128,128},{20,95,153,243,164,173,255,203,128,128,128}},
            {{1,222,248,255,216,213,128,128,128,128,128},{168,175,246,252,235,205,255,255,128,128,128},{47,116,215,255,211,212,255,255,128,128,128}},
            {{1,121,236,253,212,214,255,255,128,128,128},{141,84,213,252,201,202,255,219,128,128,128},{42,80,160,240,162,185,255,205,128,128,128}},
            {{1,1,255,128,128,128,128,128,128,128,128},{244,1,255,128,128,128,128,128,128,128,128},{238,1,255,128,128,128,128,128,128,128,128}},
        }
    };
    static constexpr uint8_t kCoeffProbUpdate[4][8][3][11] = {
        {{{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{176,246,255,255,255,255,255,255,255,255,255},{223,241,252,255,255,255,255,255,255,255,255},{249,253,253,255,255,255,255,255,255,255,255}},
         {{255,244,252,255,255,255,255,255,255,255,255},{234,254,254,255,255,255,255,255,255,255,255},{253,255,255,255,255,255,255,255,255,255,255}},
         {{255,246,254,255,255,255,255,255,255,255,255},{239,253,254,255,255,255,255,255,255,255,255},{254,255,254,255,255,255,255,255,255,255,255}},
         {{255,248,254,255,255,255,255,255,255,255,255},{251,255,254,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,253,254,255,255,255,255,255,255,255,255},{251,254,254,255,255,255,255,255,255,255,255},{254,255,254,255,255,255,255,255,255,255,255}},
         {{255,254,253,255,254,255,255,255,255,255,255},{250,255,254,255,254,255,255,255,255,255,255},{254,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}}},
        {{{217,255,255,255,255,255,255,255,255,255,255},{225,252,241,253,255,255,254,255,255,255,255},{234,250,241,250,253,255,253,254,255,255,255}},
         {{255,254,255,255,255,255,255,255,255,255,255},{223,254,254,255,255,255,255,255,255,255,255},{238,253,254,254,255,255,255,255,255,255,255}},
         {{255,248,254,255,255,255,255,255,255,255,255},{249,254,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}}},
        {{{186,251,250,255,255,255,255,255,255,255,255},{234,251,244,254,255,255,255,255,255,255,255},{251,251,243,253,254,255,254,255,255,255,255}},
         {{255,253,254,255,255,255,255,255,255,255,255},{236,253,254,255,255,255,255,255,255,255,255},{251,253,253,254,254,255,255,255,255,255,255}},
         {{255,254,254,255,255,255,255,255,255,255,255},{254,254,254,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,254,255,255,255,255,255,255,255,255,255},{254,255,254,255,255,255,255,255,255,255,255},{254,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{254,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}}},
        {{{248,255,255,255,255,255,255,255,255,255,255},{250,254,252,254,255,255,255,255,255,255,255},{248,254,249,253,255,255,255,255,255,255,255}},
         {{255,253,253,255,255,255,255,255,255,255,255},{246,253,253,255,255,255,255,255,255,255,255},{252,254,251,254,254,255,255,255,255,255,255}},
         {{255,254,252,255,255,255,255,255,255,255,255},{248,254,253,255,255,255,255,255,255,255,255},{253,255,254,254,255,255,255,255,255,255,255}},
         {{255,251,254,255,255,255,255,255,255,255,255},{245,251,254,255,255,255,255,255,255,255,255},{253,253,254,255,255,255,255,255,255,255,255}},
         {{255,251,253,255,255,255,255,255,255,255,255},{252,253,254,255,255,255,255,255,255,255,255},{255,254,255,255,255,255,255,255,255,255,255}},
         {{255,252,255,255,255,255,255,255,255,255,255},{249,255,254,255,255,255,255,255,255,255,255},{255,255,254,255,255,255,255,255,255,255,255}},
         {{255,255,253,255,255,255,255,255,255,255,255},{250,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}},
         {{255,255,255,255,255,255,255,255,255,255,255},{254,255,255,255,255,255,255,255,255,255,255},{255,255,255,255,255,255,255,255,255,255,255}}}
    };
    uint8_t cprobs[4][8][3][11];
    std::memcpy(cprobs, kDefaultCoeffProbs, sizeof(cprobs));
    for (int t = 0; t < 4; ++t)
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 11; ++k)
                    if (bh.get_bit(kCoeffProbUpdate[t][b][c][k]))
                        cprobs[t][b][c][k] = uint8_t(bh.get_uint(8));
    bool mb_no_skip = bh.get_bit(128);
    int prob_skip = mb_no_skip ? bh.get_uint(8) : 0;

    const int mb_w = (w + 15) >> 4, mb_h = (h + 15) >> 4;
    const int y_st = mb_w * 16 + 32, uv_st = mb_w * 8 + 16;
    std::vector<uint8_t> y_buf(size_t(y_st) * (mb_h * 16 + 32), 127);
    std::vector<uint8_t> u_buf(size_t(uv_st) * (mb_h * 8 + 16), 128);
    std::vector<uint8_t> v_buf(size_t(uv_st) * (mb_h * 8 + 16), 128);

    std::vector<uint8_t> top_y_nz(mb_w * 4, 0), top_u_nz(mb_w * 2, 0), top_v_nz(mb_w * 2, 0), top_y2_nz(mb_w, 0);
    std::vector<uint8_t> top_bmode(mb_w * 4, 0);

    auto read_token_block = [&](VP8Bool &b, int ptype, int ctx0, int first_c, int qdc, int qac, int32_t out[16]) -> bool {
        static constexpr int kZigZag[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
        static constexpr int kBand[17] = {0,1,2,3,6,4,5,6,6,6,6,6,6,6,6,6,7};
        std::memset(out, 0, sizeof(int32_t) * 16);
        int ctx = ctx0;
        bool has_nz = false;
        int c = first_c;
        if (!b.get_bit(cprobs[ptype][kBand[c]][ctx][0]))
            return false;
        while (c < 16) {
            const uint8_t *pr = cprobs[ptype][kBand[c]][ctx];
            if (!b.get_bit(pr[1])) {
                ctx = 0;
                ++c;
                if (c < 16 && !b.get_bit(cprobs[ptype][kBand[c]][0][0]))
                    break;
                continue;
            }
            int v = 0;
            if (!b.get_bit(pr[2])) v = 1;
            else if (!b.get_bit(pr[3])) v = b.get_bit(pr[4]) ? (3 + b.get_bit(pr[5])) : 2;
            else {
                static constexpr int kBase[6] = {5, 7, 11, 19, 35, 67};
                static constexpr uint8_t kEx[6][12] = {
                    {159,0},{165,145,0},{173,148,140,0},{176,155,140,135,0},{180,157,141,134,130,0},
                    {254,254,243,230,196,177,153,140,133,130,129,0}
                };
                int cat = 0;
                if (!b.get_bit(pr[6])) cat = b.get_bit(pr[7]) ? 1 : 0;
                else if (!b.get_bit(pr[8])) cat = 2 + b.get_bit(pr[9]);
                else cat = 4 + b.get_bit(pr[10]);
                v = kBase[cat];
                int add = 0;
                for (int e = 0; kEx[cat][e]; ++e)
                    add = (add << 1) | b.get_bit(kEx[cat][e]);
                v += add;
            }
            if (b.get_bit(128)) v = -v;
            out[kZigZag[c]] = int32_t(v) * (c == 0 ? qdc : qac);
            has_nz = true;
            ctx = (std::abs(v) == 1) ? 1 : 2;
            ++c;
            if (c < 16 && !b.get_bit(cprobs[ptype][kBand[c]][ctx][0]))
                break;
        }
        return has_nz;
    };

    auto predict_plane = [&](uint8_t *dst, int st, int sz, int mode, int mx, int my) {
        if (mode == 0) { // DC_PRED
            int sum = 0, cnt = 0;
            if (my > 0) { for (int i = 0; i < sz; ++i) sum += dst[-st + i]; cnt += sz; }
            if (mx > 0) { for (int i = 0; i < sz; ++i) sum += dst[i * st - 1]; cnt += sz; }
            uint8_t dc = cnt ? uint8_t((sum + (cnt >> 1)) / cnt) : (my == 0 && mx == 0 ? 128 : 128);
            if (my == 0 && mx == 0) dc = 128;
            for (int r = 0; r < sz; ++r) std::memset(dst + r * st, dc, sz);
        } else if (mode == 1) { // V_PRED
            for (int r = 0; r < sz; ++r) std::memcpy(dst + r * st, dst - st, sz);
        } else if (mode == 2) { // H_PRED
            for (int r = 0; r < sz; ++r) std::memset(dst + r * st, dst[r * st - 1], sz);
        } else { // TM_PRED
            uint8_t tl = dst[-st - 1];
            for (int r = 0; r < sz; ++r)
                for (int c = 0; c < sz; ++c)
                    dst[r * st + c] = uint8_t(std::clamp(int(dst[r * st - 1]) + int(dst[-st + c]) - int(tl), 0, 255));
        }
    };

    static constexpr uint8_t kBModeOrder[10][12] = {
        {1,1,1,1,1,1,1,1,1,1,1,1}, // unused placeholder
    };
    (void)kBModeOrder;
    auto read_bmode = [&](int a_ctx, int l_ctx) -> int {
        static constexpr uint8_t kKF_BMode[10][10][9] = {
            {{231,120,48,89,115,113,120,152,112},{152,179,64,126,170,118,46,70,95},{175,69,143,80,85,82,72,155,103},{56,58,10,171,218,189,17,13,152},{144,71,10,38,171,213,144,34,26},{114,26,17,163,44,195,21,10,173},{121,24,80,195,26,62,44,64,85},{170,46,55,19,136,160,33,206,71},{63,20,8,114,114,208,12,9,226},{81,40,11,96,182,84,29,16,36}},
            {{134,183,89,137,98,101,106,165,148},{72,187,100,130,157,111,32,75,80},{66,102,167,99,74,62,40,234,128},{41,53,9,178,241,141,26,8,107},{104,79,12,27,217,255,87,17,7},{74,43,26,146,73,166,49,23,157},{65,38,105,160,51,52,31,115,128},{87,68,71,44,114,51,15,186,23},{47,41,14,110,182,183,21,17,194},{66,45,25,102,197,189,23,18,22}},
            {{88,88,147,150,42,46,45,196,205},{43,97,183,117,85,38,35,179,61},{39,53,200,87,26,21,43,232,171},{56,34,51,104,114,102,29,93,77},{107,54,32,26,51,1,81,43,31},{39,28,85,171,58,165,90,98,64},{34,22,116,167,23,34,43,235,145},{45,38,94,36,41,12,27,228,124},{43,27,32,123,108,168,26,33,199},{42,43,72,96,120,97,50,155,70}},
            {{72,49,17,160,213,188,43,19,171},{39,81,22,162,212,187,18,17,109},{71,41,65,127,139,144,32,68,144},{17,22,4,225,216,184,12,7,140},{34,27,3,44,174,230,36,8,34},{31,12,10,188,63,209,15,4,179},{39,13,54,185,43,93,26,45,112},{59,28,23,46,165,174,25,123,77},{20,17,4,142,140,216,10,8,209},{22,22,8,108,187,125,21,21,42}},
            {{130,87,25,65,197,232,141,47,30},{105,127,29,63,221,232,96,35,34},{99,51,69,62,135,171,79,88,44},{33,24,7,67,205,232,57,10,61},{41,22,5,21,208,243,128,12,14},{42,15,12,92,50,182,42,8,151},{65,14,49,138,57,105,64,46,85},{83,24,25,16,162,193,59,117,24},{24,14,7,69,132,204,28,9,180},{45,17,11,53,190,136,55,21,15}},
            {{88,44,37,153,78,202,43,23,181},{60,64,48,144,108,167,38,31,134},{61,32,97,112,70,127,48,100,159},{23,18,12,156,115,204,21,9,192},{51,21,15,54,141,218,52,18,93},{23,12,12,147,42,213,18,6,214},{31,13,56,174,31,111,26,43,167},{51,24,41,38,108,140,28,118,104},{18,12,10,98,90,224,10,8,236},{29,15,17,91,137,145,27,20,84}},
            {{83,40,94,151,51,107,60,96,125},{50,70,104,136,80,79,48,88,80},{54,28,142,108,42,52,47,160,126},{24,19,21,134,84,129,28,31,105},{56,24,24,44,106,154,67,44,44},{26,14,35,141,36,151,38,30,158},{17,11,94,152,20,57,33,128,139},{41,22,74,44,75,69,34,157,57},{20,13,20,97,74,167,22,25,187},{29,17,44,98,102,94,39,71,48}},
            {{133,57,62,48,118,120,50,180,70},{71,94,76,49,136,93,34,164,51},{64,34,130,45,62,49,33,210,88},{34,21,21,90,153,131,20,66,73},{72,33,20,25,152,174,47,73,27},{42,17,32,96,61,132,26,64,137},{44,15,82,110,37,65,24,154,104},{39,24,52,15,85,48,14,225,27},{28,14,20,59,105,150,17,67,166},{47,21,36,53,136,87,25,111,22}},
            {{59,28,25,127,125,204,24,19,214},{42,50,35,117,149,174,23,23,167},{43,23,77,85,78,122,28,74,187},{19,17,8,134,136,204,13,10,206},{36,19,10,36,147,218,32,13,70},{18,10,11,116,44,217,12,7,222},{22,10,43,136,33,109,22,42,170},{38,18,30,27,108,143,19,117,114},{12,8,6,72,78,225,7,6,241},{24,13,14,75,137,140,18,19,86}},
            {{79,53,42,95,156,112,48,79,80},{54,79,51,100,178,104,33,66,54},{55,34,88,75,92,70,40,127,82},{24,25,11,109,190,145,22,22,94},{54,28,15,34,173,179,51,29,34},{31,16,24,99,70,138,27,25,127},{31,15,59,110,55,70,33,80,82},{51,25,42,27,123,82,27,139,34},{24,15,15,75,124,154,19,25,146},{24,21,23,60,158,76,27,31,20}},
        };
        const uint8_t *p = kKF_BMode[a_ctx][l_ctx];
        if (!bh.get_bit(p[0])) return 0; // B_DC_PRED
        if (!bh.get_bit(p[1])) return 1; // B_TM_PRED
        if (!bh.get_bit(p[2])) return 2; // B_VE_PRED
        if (!bh.get_bit(p[3])) {
            if (!bh.get_bit(p[4])) return 3; // B_HE_PRED
            return bh.get_bit(p[5]) ? 5 : 4;  // B_RD / B_LD
        }
        if (!bh.get_bit(p[6])) return 6;     // B_VR_PRED
        if (!bh.get_bit(p[7])) return 7;     // B_VL_PRED
        return bh.get_bit(p[8]) ? 9 : 8;     // B_HU / B_HD
    };

    auto pred_4x4 = [&](uint8_t *dst, int st, int mode, int bx, int by) {
        int a[9], l[4], tl = (bx == 0 && by == 0) ? 127 : dst[-st - 1];
        for (int i = 0; i < 4; ++i) a[i] = dst[-st + i];
        for (int i = 4; i < 8; ++i) a[i] = ((bx & 3) < 3) ? dst[-st + i] : dst[-st + 3];
        a[8] = a[7];
        for (int i = 0; i < 4; ++i) l[i] = dst[i * st - 1];
        auto avg2 = [](int x, int y) { return (x + y + 1) >> 1; };
        auto avg3 = [](int x, int y, int z) { return (x + 2 * y + z + 2) >> 2; };
        if (mode == 0) { // B_DC_PRED
            int s = 4 + a[0]+a[1]+a[2]+a[3]+l[0]+l[1]+l[2]+l[3];
            uint8_t v = uint8_t(s >> 3);
            for (int r = 0; r < 4; ++r) std::memset(dst + r * st, v, 4);
        } else if (mode == 1) { // B_TM_PRED
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    dst[r * st + c] = uint8_t(std::clamp(l[r] + a[c] - tl, 0, 255));
        } else if (mode == 2) { // B_VE_PRED
            uint8_t v[4] = {uint8_t(avg3(tl,a[0],a[1])), uint8_t(avg3(a[0],a[1],a[2])), uint8_t(avg3(a[1],a[2],a[3])), uint8_t(avg3(a[2],a[3],a[4]))};
            for (int r = 0; r < 4; ++r) std::memcpy(dst + r * st, v, 4);
        } else if (mode == 3) { // B_HE_PRED
            uint8_t v[4] = {uint8_t(avg3(tl,l[0],l[1])), uint8_t(avg3(l[0],l[1],l[2])), uint8_t(avg3(l[1],l[2],l[3])), uint8_t(avg3(l[2],l[3],l[3]))};
            for (int r = 0; r < 4; ++r) std::memset(dst + r * st, v[r], 4);
        } else if (mode == 4) { // B_LD_PRED
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    dst[r * st + c] = uint8_t((r + c == 6) ? avg3(a[6],a[7],a[7]) : avg3(a[r+c], a[r+c+1], a[r+c+2]));
        } else if (mode == 5) { // B_RD_PRED
            int diag[9] = {l[3],l[2],l[1],l[0],tl,a[0],a[1],a[2],a[3]};
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    dst[r * st + c] = uint8_t(avg3(diag[4+c-r-1], diag[4+c-r], diag[4+c-r+1]));
        } else if (mode == 6) { // B_VR_PRED
            int e = avg2(tl,a[0]), f = avg2(a[0],a[1]), g = avg2(a[1],a[2]), h_v = avg2(a[2],a[3]);
            int i_v = avg3(l[0],tl,a[0]), j_v = avg3(tl,a[0],a[1]), k_v = avg3(a[0],a[1],a[2]), l_v = avg3(a[1],a[2],a[3]);
            int m_v = avg3(l[1],l[0],tl), n_v = avg3(l[2],l[1],l[0]);
            int p[4][4] = {{e,f,g,h_v},{i_v,j_v,k_v,l_v},{m_v,e,f,g},{n_v,i_v,j_v,k_v}};
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) dst[r*st+c] = uint8_t(p[r][c]);
        } else if (mode == 7) { // B_VL_PRED
            int p[4][4] = {
                {avg2(a[0],a[1]), avg2(a[1],a[2]), avg2(a[2],a[3]), avg2(a[3],a[4])},
                {avg3(a[0],a[1],a[2]), avg3(a[1],a[2],a[3]), avg3(a[2],a[3],a[4]), avg3(a[3],a[4],a[5])},
                {avg2(a[1],a[2]), avg2(a[2],a[3]), avg2(a[3],a[4]), avg2(a[4],a[5])},
                {avg3(a[1],a[2],a[3]), avg3(a[2],a[3],a[4]), avg3(a[3],a[4],a[5]), avg3(a[4],a[5],a[6])}
            };
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) dst[r*st+c] = uint8_t(p[r][c]);
        } else if (mode == 8) { // B_HD_PRED
            int p[4][4] = {
                {avg2(l[0],tl), avg3(l[0],tl,a[0]), avg3(tl,a[0],a[1]), avg3(a[0],a[1],a[2])},
                {avg2(l[1],l[0]), avg3(l[1],l[0],tl), avg2(l[0],tl), avg3(l[0],tl,a[0])},
                {avg2(l[2],l[1]), avg3(l[2],l[1],l[0]), avg2(l[1],l[0]), avg3(l[1],l[0],tl)},
                {avg2(l[3],l[2]), avg3(l[3],l[2],l[1]), avg2(l[2],l[1]), avg3(l[2],l[1],l[0])}
            };
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) dst[r*st+c] = uint8_t(p[r][c]);
        } else { // B_HU_PRED
            int e=avg2(l[0],l[1]), f=avg3(l[0],l[1],l[2]), g=avg2(l[1],l[2]), hv=avg3(l[1],l[2],l[3]), iv=avg2(l[2],l[3]), jv=avg3(l[2],l[3],l[3]);
            int p[4][4] = {{e,f,g,hv},{g,hv,iv,jv},{iv,jv,l[3],l[3]},{l[3],l[3],l[3],l[3]}};
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) dst[r*st+c] = uint8_t(p[r][c]);
        }
    };

    for (int mb_y = 0; mb_y < mb_h; ++mb_y) {
        uint8_t left_y_nz[4]{}, left_u_nz[2]{}, left_v_nz[2]{}, left_y2_nz = 0;
        uint8_t left_bmode[4]{};
        VP8Bool &tb = tp[mb_y & (n_parts - 1)];
        // Setup left border bytes (129 above/top-left at row 0 col 0, 129 left border of row 0)
        if (mb_y == 0) {
            std::memset(&y_buf[size_t(15) * y_st + 16], 127, mb_w * 16 + 8);
            std::memset(&u_buf[size_t(7) * uv_st + 8], 127, mb_w * 8 + 4);
            std::memset(&v_buf[size_t(7) * uv_st + 8], 127, mb_w * 8 + 4);
        }
        for (int r = 0; r < 16; ++r) y_buf[size_t(16 + mb_y * 16 + r) * y_st + 15] = 129;
        for (int r = 0; r < 8; ++r) {
            u_buf[size_t(8 + mb_y * 8 + r) * uv_st + 7] = 129;
            v_buf[size_t(8 + mb_y * 8 + r) * uv_st + 7] = 129;
        }
        y_buf[size_t(15 + mb_y * 16) * y_st + 15] = (mb_y == 0) ? 127 : 129;
        u_buf[size_t(7 + mb_y * 8) * uv_st + 7] = (mb_y == 0) ? 127 : 129;
        v_buf[size_t(7 + mb_y * 8) * uv_st + 7] = (mb_y == 0) ? 127 : 129;

        for (int mb_x = 0; mb_x < mb_w; ++mb_x) {
            int seg_id = 0;
            if (seg_enabled && seg_probs[0] < 255) {
                seg_id = bh.get_bit(seg_probs[0]) ? (2 + bh.get_bit(seg_probs[2])) : bh.get_bit(seg_probs[1]);
            }
            int q_eff = seg_enabled ? (seg_abs ? seg_q[seg_id] : q_base + seg_q[seg_id]) : q_base;
            q_eff = std::clamp(q_eff, 0, 127);
            int qy1dc = kDcQLookup[std::clamp(q_eff + dq_y1, 0, 127)];
            int qy1ac = kAcQLookup[std::clamp(q_eff, 0, 127)];
            int qy2dc = kDcQLookup[std::clamp(q_eff + dq_y2dc, 0, 127)] * 2;
            int qy2ac = (kAcQLookup[std::clamp(q_eff + dq_y2ac, 0, 127)] * 155) / 100;
            if (qy2ac < 8) qy2ac = 8;
            int quvdc = std::min<int>(132, kDcQLookup[std::clamp(q_eff + dq_uvdc, 0, 127)]);
            int quvac = kAcQLookup[std::clamp(q_eff + dq_uvac, 0, 127)];

            bool skip = mb_no_skip ? bh.get_bit(prob_skip) : false;
            int ymode = 4; // B_PRED default if tree picks 0
            if (!bh.get_bit(145)) {
                ymode = 4; // B_PRED
            } else if (!bh.get_bit(156)) {
                ymode = bh.get_bit(163) ? 1 : 0; // V_PRED / DC_PRED
            } else {
                ymode = bh.get_bit(128) ? 3 : 2; // TM_PRED / H_PRED
            }
            int bmodes[16]{};
            if (ymode == 4) {
                for (int by = 0; by < 4; ++by) {
                    for (int bx = 0; bx < 4; ++bx) {
                        int a = (by == 0) ? top_bmode[mb_x * 4 + bx] : bmodes[(by - 1) * 4 + bx];
                        int l = (bx == 0) ? left_bmode[by] : bmodes[by * 4 + bx - 1];
                        bmodes[by * 4 + bx] = read_bmode(a, l);
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    top_bmode[mb_x * 4 + i] = uint8_t(bmodes[12 + i]);
                    left_bmode[i] = uint8_t(bmodes[i * 4 + 3]);
                }
            } else {
                static constexpr uint8_t kYToB[4] = {0, 2, 3, 1};
                std::memset(top_bmode.data() + mb_x * 4, kYToB[ymode], 4);
                std::memset(left_bmode, kYToB[ymode], 4);
            }
            int uvmode = 0;
            if (bh.get_bit(142)) {
                uvmode = bh.get_bit(114) ? (bh.get_bit(183) ? 3 : 2) : 1;
            }

            uint8_t *ydst = y_buf.data() + size_t(16 + mb_y * 16) * y_st + size_t(16 + mb_x * 16);
            uint8_t *udst = u_buf.data() + size_t(8 + mb_y * 8) * uv_st + size_t(8 + mb_x * 8);
            uint8_t *vdst = v_buf.data() + size_t(8 + mb_y * 8) * uv_st + size_t(8 + mb_x * 8);

            if (ymode != 4)
                predict_plane(ydst, y_st, 16, ymode, mb_x, mb_y);
            predict_plane(udst, uv_st, 8, uvmode, mb_x, mb_y);
            predict_plane(vdst, uv_st, 8, uvmode, mb_x, mb_y);

            if (skip) {
                if (ymode != 4) left_y2_nz = top_y2_nz[mb_x] = 0;
                std::memset(left_y_nz, 0, 4);
                std::memset(top_y_nz.data() + mb_x * 4, 0, 4);
                std::memset(left_u_nz, 0, 2);
                std::memset(top_u_nz.data() + mb_x * 2, 0, 2);
                std::memset(left_v_nz, 0, 2);
                std::memset(top_v_nz.data() + mb_x * 2, 0, 2);
                if (ymode == 4) {
                    for (int by = 0; by < 4; ++by)
                        for (int bx = 0; bx < 4; ++bx)
                            pred_4x4(ydst + by * 4 * y_st + bx * 4, y_st, bmodes[by * 4 + bx], mb_x * 4 + bx, mb_y * 4 + by);
                }
                continue;
            }

            int32_t y2_dc[16]{};
            if (ymode != 4) {
                int32_t raw_y2[16]{};
                int nz = read_token_block(tb, 1, top_y2_nz[mb_x] + left_y2_nz, 0, qy2dc, qy2ac, raw_y2);
                top_y2_nz[mb_x] = left_y2_nz = nz ? 1 : 0;
                vp8_iwht4x4(raw_y2, y2_dc);
            }
            for (int by = 0; by < 4; ++by) {
                for (int bx = 0; bx < 4; ++bx) {
                    uint8_t *bptr = ydst + by * 4 * y_st + bx * 4;
                    if (ymode == 4)
                        pred_4x4(bptr, y_st, bmodes[by * 4 + bx], mb_x * 4 + bx, mb_y * 4 + by);
                    int32_t ac[16]{};
                    bool nz = read_token_block(tb, ymode == 4 ? 0 : 3, top_y_nz[mb_x * 4 + bx] + left_y_nz[by],
                                               ymode == 4 ? 0 : 1, qy1dc, qy1ac, ac);
                    top_y_nz[mb_x * 4 + bx] = left_y_nz[by] = nz ? 1 : 0;
                    if (ymode != 4)
                        ac[0] = y2_dc[by * 4 + bx];
                    if (nz || ac[0] != 0)
                        vp8_idct4x4(ac, bptr, y_st, !nz);
                }
            }
            for (int p = 0; p < 2; ++p) {
                uint8_t *pdst = (p == 0) ? udst : vdst;
                uint8_t *tnz = (p == 0) ? top_u_nz.data() + mb_x * 2 : top_v_nz.data() + mb_x * 2;
                uint8_t *lnz = (p == 0) ? left_u_nz : left_v_nz;
                for (int by = 0; by < 2; ++by) {
                    for (int bx = 0; bx < 2; ++bx) {
                        int32_t ac[16]{};
                        bool nz = read_token_block(tb, 2, tnz[bx] + lnz[by], 0, quvdc, quvac, ac);
                        tnz[bx] = lnz[by] = nz ? 1 : 0;
                        if (nz)
                            vp8_idct4x4(ac, pdst + by * 4 * uv_st + bx * 4, uv_st, false);
                    }
                }
            }
        }
    }

    RgbImage out;
    out.width = w;
    out.height = h;
    out.rgb.resize(size_t(w) * size_t(h) * 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t *yp = y_buf.data() + size_t(16 + y) * y_st + 16;
        const uint8_t *up = u_buf.data() + size_t(8 + (y >> 1)) * uv_st + 8;
        const uint8_t *vp = v_buf.data() + size_t(8 + (y >> 1)) * uv_st + 8;
        uint8_t *dp = out.rgb.data() + size_t(y) * size_t(w) * 3;
        for (int x = 0; x < w; ++x) {
            int yv = (int(yp[x]) - 16) * 298;
            int u = int(up[x >> 1]) - 128;
            int v = int(vp[x >> 1]) - 128;
            dp[x * 3 + 0] = uint8_t(std::clamp((yv + 409 * v + 128) >> 8, 0, 255));
            dp[x * 3 + 1] = uint8_t(std::clamp((yv - 100 * u - 208 * v + 128) >> 8, 0, 255));
            dp[x * 3 + 2] = uint8_t(std::clamp((yv + 516 * u + 128) >> 8, 0, 255));
        }
    }
    return out;
}

inline RgbImage decode_webp(const uint8_t *buf, size_t len) {
    if (len < 16 || std::memcmp(buf, "RIFF", 4) != 0 || std::memcmp(buf + 8, "WEBP", 4) != 0)
        throw std::runtime_error("invalid WebP RIFF header");
    size_t pos = 12;
    while (pos + 8 <= len) {
        const uint8_t *tag = buf + pos;
        uint32_t csize = le32(buf + pos + 4);
        size_t padded = size_t(csize) + (size_t(csize) & 1u);
        if (pos + 8 + size_t(csize) > len)
            throw std::runtime_error("truncated WebP chunk");
        const uint8_t *cdata = buf + pos + 8;
        if (std::memcmp(tag, "VP8L", 4) == 0)
            return decode_vp8l_chunk(cdata, csize);
        if (std::memcmp(tag, "VP8 ", 4) == 0)
            return decode_vp8_chunk(cdata, csize);
        pos += 8 + padded;
    }
    throw std::runtime_error("no VP8/VP8L frame found in WebP");
}

} // namespace detail

inline void decode_image_rgb_into(const uint8_t *buf, size_t len, RgbImage &out) {
    if (!buf || len < 8 || len > kMaxEncodedImageBytes)
        throw std::runtime_error("encoded image missing or exceeds 64 MiB limit");
    if (len >= 12 && std::memcmp(buf, "RIFF", 4) == 0 && std::memcmp(buf + 8, "WEBP", 4) == 0) {
        RgbImage tmp = detail::decode_webp(buf, len);
        out.width = tmp.width;
        out.height = tmp.height;
        out.rgb.resize(tmp.rgb.size());
        if (!tmp.rgb.empty())
            std::memcpy(out.rgb.data(), tmp.rgb.data(), tmp.rgb.size());
    } else {
        int w = 0, h = 0, comp = 0;
        if (!stbi_info_from_memory(buf, int(len), &w, &h, &comp))
            throw std::runtime_error("unsupported or corrupt PNG/JPEG image header");
        if (w <= 0 || h <= 0 || w > kMaxImageDimension || h > kMaxImageDimension ||
            uint64_t(w) * uint64_t(h) > kMaxImagePixels)
            throw std::runtime_error("image dimensions exceed 8192px / 16M pixel cap");
        int rw = 0, rh = 0, rc = 0;
        stbi_uc *px = stbi_load_from_memory(buf, int(len), &rw, &rh, &rc, 3);
        if (!px)
            throw std::runtime_error("PNG/JPEG decode failed");
        out.width = rw;
        out.height = rh;
        const size_t n_rgb = size_t(rw) * size_t(rh) * 3;
        out.rgb.resize(n_rgb);
        std::memcpy(out.rgb.data(), px, n_rgb);
        stbi_image_free(px);
    }
    out.sha256 = Sha256::hash(buf, len);
}

inline RgbImage decode_image_rgb(const uint8_t *buf, size_t len) {
    RgbImage out;
    decode_image_rgb_into(buf, len, out);
    return out;
}

inline std::pair<int, int> smart_resize_dims(int height, int width, int factor, int min_pixels, int max_pixels) {
    if (height <= 0 || width <= 0 || factor <= 0)
        throw std::runtime_error("invalid resize geometry");
    int h_bar = std::max(factor, ((height + factor / 2) / factor) * factor);
    int w_bar = std::max(factor, ((width + factor / 2) / factor) * factor);
    if (uint64_t(h_bar) * uint64_t(w_bar) > uint64_t(max_pixels)) {
        double beta = std::sqrt(double(height) * double(width) / double(max_pixels));
        h_bar = std::max(factor, int(std::floor(double(height) / beta / factor)) * factor);
        w_bar = std::max(factor, int(std::floor(double(width) / beta / factor)) * factor);
    } else if (uint64_t(h_bar) * uint64_t(w_bar) < uint64_t(min_pixels)) {
        double beta = std::sqrt(double(min_pixels) / (double(height) * double(width)));
        h_bar = int(std::ceil(double(height) * beta / factor)) * factor;
        w_bar = int(std::ceil(double(width) * beta / factor)) * factor;
    }
    return {h_bar, w_bar};
}

inline void compute_visual_grid(int height, int width, const PdxvMetadata &meta, int &out_n_tokens,
                                int &out_grid_h, int &out_grid_w) {
    const auto &pp = meta.preprocessor;
    int nh = 0, nw = 0;
    int factor = 1;
    if (meta.vision_operator == "GEMMA4_BIDIR_VIT") {
        factor = std::max(1, pp.patch_size * pp.pooling_kernel_size);
        int max_px = std::max(factor * factor, meta.max_image_tokens * pp.pooling_kernel_size *
                                                   pp.pooling_kernel_size * pp.patch_size * pp.patch_size);
        auto dims = smart_resize_dims(height, width, factor, factor * factor, max_px);
        nh = dims.first;
        nw = dims.second;
    } else {
        factor = std::max(1, pp.patch_size * pp.merge_size);
        int max_px = std::min(pp.max_pixels,
                              meta.max_image_tokens * pp.merge_size * pp.merge_size * pp.patch_size * pp.patch_size);
        auto dims = smart_resize_dims(height, width, factor, pp.min_pixels, max_px);
        nh = dims.first;
        nw = dims.second;
    }
    out_grid_h = std::max(1, nh / factor);
    out_grid_w = std::max(1, nw / factor);
    out_n_tokens = out_grid_h * out_grid_w;
}

// Host resize (resample=1 bilinear, resample=3 bicubic Keys a=-0.5) + normalized CHW FP32 output
inline void preprocess_image_chw_view_into(RgbImageView img, const PdxvMetadata &meta, int &out_h, int &out_w,
                                         std::vector<float> &tmp, std::vector<float> &out) {
    if (img.width <= 0 || img.height <= 0 || img.data == nullptr ||
        img.size < size_t(img.width) * size_t(img.height) * 3)
        throw std::runtime_error("invalid RGB image view for preprocessing");
    const auto &pp = meta.preprocessor;
    if (meta.vision_operator == "GEMMA4_BIDIR_VIT") {
        // Aspect-preserving size divisible by patch_size * pooling_kernel_size = 48, patches <= max_image_tokens * 9
        int factor = std::max(1, pp.patch_size * pp.pooling_kernel_size);
        int max_px = std::max(factor * factor, meta.max_image_tokens * pp.pooling_kernel_size * pp.pooling_kernel_size *
                                                   pp.patch_size * pp.patch_size);
        auto [nh, nw] = smart_resize_dims(img.height, img.width, factor, factor * factor, max_px);
        out_h = nh;
        out_w = nw;
    } else {
        int factor = std::max(1, pp.patch_size * pp.merge_size);
        int max_px = std::min(pp.max_pixels,
                              meta.max_image_tokens * pp.merge_size * pp.merge_size * pp.patch_size * pp.patch_size);
        auto [nh, nw] = smart_resize_dims(img.height, img.width, factor, pp.min_pixels, max_px);
        out_h = nh;
        out_w = nw;
    }

    const int sw = img.width, sh = img.height;
    const int dw = out_w, dh = out_h;
    const bool bicubic = (pp.resample == 3);
    auto cubic_w = [](float x) -> float {
        x = std::abs(x);
        constexpr float a = -0.5f;
        if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
        if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
        return 0.0f;
    };

    // Separable horizontal then vertical float resample
    tmp.resize(size_t(sh) * size_t(dw) * 3);
    for (int y = 0; y < sh; ++y) {
        const uint8_t *src = img.data + size_t(y) * size_t(sw) * 3;
        float *dst = tmp.data() + size_t(y) * size_t(dw) * 3;
        for (int x = 0; x < dw; ++x) {
            float sx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
            int ix = int(std::floor(sx));
            float fx = sx - float(ix);
            if (!bicubic) {
                int x0 = std::clamp(ix, 0, sw - 1), x1 = std::clamp(ix + 1, 0, sw - 1);
                for (int c = 0; c < 3; ++c)
                    dst[x * 3 + c] = float(src[x0 * 3 + c]) * (1.0f - fx) + float(src[x1 * 3 + c]) * fx;
            } else {
                for (int c = 0; c < 3; ++c) {
                    float acc = 0.0f, wsum = 0.0f;
                    for (int k = -1; k <= 2; ++k) {
                        float w = cubic_w(float(k) - fx);
                        int xi = std::clamp(ix + k, 0, sw - 1);
                        acc += float(src[xi * 3 + c]) * w;
                        wsum += w;
                    }
                    dst[x * 3 + c] = acc / wsum;
                }
            }
        }
    }

    out.resize(size_t(3) * size_t(dh) * size_t(dw));
    const size_t plane = size_t(dh) * size_t(dw);
    for (int y = 0; y < dh; ++y) {
        float sy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
        int iy = int(std::floor(sy));
        float fy = sy - float(iy);
        for (int x = 0; x < dw; ++x) {
            for (int c = 0; c < 3; ++c) {
                float px = 0.0f;
                if (!bicubic) {
                    int y0 = std::clamp(iy, 0, sh - 1), y1 = std::clamp(iy + 1, 0, sh - 1);
                    px = tmp[(size_t(y0) * dw + x) * 3 + c] * (1.0f - fy) +
                         tmp[(size_t(y1) * dw + x) * 3 + c] * fy;
                } else {
                    float acc = 0.0f, wsum = 0.0f;
                    for (int k = -1; k <= 2; ++k) {
                        float w = cubic_w(float(k) - fy);
                        int yi = std::clamp(iy + k, 0, sh - 1);
                        acc += tmp[(size_t(yi) * dw + x) * 3 + c] * w;
                        wsum += w;
                    }
                    px = std::clamp(acc / wsum, 0.0f, 255.0f);
                }
                float r = px * pp.rescale_factor;
                if (pp.pixel_neg_one_to_one)
                    r = (r - pp.mean[c]) / pp.std[c];
                out[size_t(c) * plane + size_t(y) * size_t(dw) + size_t(x)] = r;
            }
        }
    }
}

inline std::vector<float> preprocess_image_chw(const RgbImage &img, const PdxvMetadata &meta, int &out_h, int &out_w) {
    std::vector<float> tmp, out;
    preprocess_image_chw_view_into({img.width, img.height, img.rgb.data(), img.rgb.size()}, meta, out_h, out_w, tmp, out);
    return out;
}

} // namespace pdx::image
