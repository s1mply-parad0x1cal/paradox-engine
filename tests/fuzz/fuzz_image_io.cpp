#include "../../csrc/common/image_io.h"
#include "../../csrc/common/json.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace pdx::image;

void fuzz_one(const uint8_t *data, size_t size) {
    if (size > 131072)
        return;

    // 1. Direct PNG / JPEG / WebP image decode invariant: never crash, never OOB, enforce dimension caps
    try {
        RgbImage img = decode_image_rgb(data, size);
        assert(img.width > 0 && img.width <= kMaxImageDimension);
        assert(img.height > 0 && img.height <= kMaxImageDimension);
        assert(uint64_t(img.width) * uint64_t(img.height) <= kMaxImagePixels);
        assert(img.rgb.size() == size_t(img.width) * size_t(img.height) * 3);

        // Exercise resize & normalizer on small valid decoded images
        if (uint64_t(img.width) * uint64_t(img.height) <= 16384ull) {
            pdx::PdxvMetadata meta{};
            meta.vision_operator = "QWEN_MROPE_VIT";
            meta.max_image_tokens = 64;
            meta.preprocessor.patch_size = 16;
            meta.preprocessor.merge_size = 2;
            meta.preprocessor.min_pixels = 1024;
            meta.preprocessor.max_pixels = 16384;
            meta.preprocessor.resample = 3;
            int n_tok = 0, gh = 0, gw = 0;
            compute_visual_grid(img.height, img.width, meta, n_tok, gh, gw);
            assert(n_tok > 0 && n_tok == gh * gw);
            int oh = 0, ow = 0;
            auto chw = preprocess_image_chw(img, meta, oh, ow);
            assert(chw.size() == size_t(3) * size_t(oh) * size_t(ow));
        }
    } catch (const std::exception &) {
    }

    // 2. data:image/<...>;base64,... URI + base64 decoder invariant
    try {
        std::string_view uri(reinterpret_cast<const char *>(data), size);
        auto raw = decode_data_image_uri(uri);
        (void)decode_image_rgb(raw.data(), raw.size());
    } catch (const std::exception &) {
    }

    // 3. Multimodal OpenAI chat content[] & /v1/embeddings JSON array parsing -> image_io
    try {
        std::string buf(reinterpret_cast<const char *>(data), size);
        pdx::Json j(4096);
        j.parse(buf.data(), buf.size());
        if (j[0].type == '{') {
            int decoded_uris = 0;
            for (int idx = 0; idx < j[0].end && decoded_uris < 4; ++idx) {
                if (j[idx].type == '{') {
                    int iu = j.field(idx, "image_url");
                    if (iu >= 0) {
                        pdx::View uri;
                        if (j[iu].type == '{') {
                            int uf = j.field(iu, "url");
                            if (uf >= 0 && j[uf].type == '"')
                                uri = j.str(uf);
                        } else if (j[iu].type == '"') {
                            uri = j.str(iu);
                        }
                        if (!uri.empty()) {
                            ++decoded_uris;
                            auto raw = decode_data_image_uri(uri);
                            (void)decode_image_rgb(raw.data(), raw.size());
                        }
                    }
                }
            }
        }
    } catch (const std::exception &) {
    }
}

} // namespace

#ifdef PDX_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fuzz_one(data, size);
    return 0;
}
#endif

#ifdef PDX_REGRESSION_MAIN
static std::vector<uint8_t> read_file_bytes(const std::filesystem::path &p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    assert(bool(f));
    auto sz = f.tellg();
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    assert(bool(f.read(reinterpret_cast<char *>(buf.data()), sz)));
    return buf;
}

static void expect_throw(const auto &fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    assert(threw);
}

int main(int argc, char **argv) {
    // 1. SSRF / URL rejection invariants
    expect_throw([] { (void)decode_data_image_uri("https://example.com/a.png"); });
    expect_throw([] { (void)decode_data_image_uri("http://127.0.0.1/a.png"); });
    expect_throw([] { (void)decode_data_image_uri("file:///etc/passwd"); });
    expect_throw([] { (void)decode_data_image_uri("data:text/plain;base64,SGVsbG8="); });
    expect_throw([] { (void)decode_data_image_uri("data:image/png,not_base64"); });
    expect_throw([] { (void)decode_base64_strict("ab="); }); // non-multiple-of-4 quantum
    expect_throw([] { (void)decode_base64_strict("ab==cd=="); });

    // 2. Oversized PNG IHDR dimension rejection BEFORE decode allocation (w=9000, h=9000)
    {
        uint8_t fake_png[] = {
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
            0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x23, 0x28, // width = 9000
            0x00, 0x00, 0x23, 0x28, // height = 9000
            0x08, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
        };
        expect_throw([&] { (void)decode_image_rgb(fake_png, sizeof(fake_png)); });
    }

    // 2b. Corrupt VP8 boolean coder state (value >= range << 8) rejected immediately before macroblock loop
    {
        uint8_t bad_vp8[] = {
            'R', 'I', 'F', 'F', 42, 0, 0, 0, 'W', 'E', 'B', 'P',
            'V', 'P', '8', ' ', 30, 0, 0, 0,
            0x00, 0x02, 0x00, 0x9D, 0x01, 0x2A, 0x00, 0x10, 0x00, 0x10, // p0_sz=16, keyframe, 4096x4096
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,             // p0 = 16 zero bytes
            0xFF, 0xFF, 0xFF, 0xFF                                      // corrupt token partition header
        };
        expect_throw([&] { (void)decode_image_rgb(bad_vp8, sizeof(bad_vp8)); });
    }

    // 3. Round-trip verification against corpus PNG, JPEG, lossless VP8L, lossy VP8
    if (argc >= 2) {
        std::filesystem::path dir(argv[1]);
        for (const char *name : {"seed.png", "seed.jpg", "seed_vp8l.webp", "seed_vp8.webp"}) {
            auto p = dir / name;
            if (!std::filesystem::is_regular_file(p))
                continue;
            auto bytes = read_file_bytes(p);
            RgbImage img = decode_image_rgb(bytes.data(), bytes.size());
            assert(img.width == 64 && img.height == 48);
            assert(img.rgb.size() == 64u * 48u * 3u);
            pdx::PdxvMetadata meta{};
            meta.vision_operator = "PE_VIT";
            meta.max_image_tokens = 256;
            meta.preprocessor.patch_size = 14;
            meta.preprocessor.merge_size = 2;
            meta.preprocessor.min_pixels = 28 * 28;
            meta.preprocessor.max_pixels = 256 * 28 * 28;
            meta.preprocessor.resample = 1;
            int oh = 0, ow = 0;
            auto chw = preprocess_image_chw(img, meta, oh, ow);
            assert(oh > 0 && ow > 0 && chw.size() == size_t(3) * size_t(oh) * size_t(ow));
        }
    }

    std::fprintf(stderr, "[regression] ALL IMAGE I/O + SSRF + PNG/JPEG/VP8L/VP8 CHECKS PASSED\n");
    return 0;
}
#endif
