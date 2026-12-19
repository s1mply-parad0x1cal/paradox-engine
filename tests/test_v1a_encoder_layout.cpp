#include "encoder_mm_layout.h"
#include "pdxv_image.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

static void expect_throw(const char *label, auto fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "FAIL: expected exception for " << label << "\n";
        std::exit(1);
    }
}

int main() {
    using namespace pdx::encoder_mm;

    // 1. Single image
    {
        std::vector<int> ids;
        int span = -1;
        append_encoder_multimodal_item(ids, 4, {}, false, span);
        assert(ids.size() == 8); // BOS, BOI, 4x IMG, EOI, EOS
        assert(span == 2);
        assert(ids[span - 1] == kEncoderBoiId);
        assert(ids[span + 4] == kEncoderEoiId);
        validate_encoder_image_span(ids.data(), 0, int(ids.size()), span, 4);
    }

    // 2. Text + Image
    {
        std::vector<int> ids;
        std::vector<int> txt = {10, 20, 30};
        int span = -1;
        append_encoder_multimodal_item(ids, 6, txt, true, span);
        assert(ids[0] == kEncoderBosId && ids[1] == 10 && ids[2] == 20 && ids[3] == 30);
        assert(ids[4] == kEncoderBoiId && span == 5);
        assert(ids[span + 6] == kEncoderEoiId && ids.back() == kEncoderEosId);
    }

    // 3. Image + Text
    {
        std::vector<int> ids;
        std::vector<int> txt = {40, 50};
        int span = -1;
        append_encoder_multimodal_item(ids, 5, txt, false, span);
        assert(ids[0] == kEncoderBosId && ids[1] == kEncoderBoiId && span == 2);
        assert(ids[span + 5] == kEncoderEoiId && ids[span + 6] == 40 && ids[span + 7] == 50 && ids.back() == kEncoderEosId);
    }

    // 4. Ragged multi-item batch with nonzero item offsets
    {
        std::vector<int> ids = {2, 100, 101, 1}; // item 0: text-only (4 tokens)
        const int item1_begin = int(ids.size());
        std::vector<int> txt1 = {200, 201};
        int span1 = -1;
        append_encoder_multimodal_item(ids, 3, txt1, true, span1);
        const int item1_end = int(ids.size());
        assert(item1_begin == 4 && span1 == 4 + 1 + 2 + 1); // offset 8
        validate_encoder_image_span(ids.data(), item1_begin, item1_end, span1, 3);
        validate_encoder_image_span(ids.data() + item1_begin, 0, item1_end - item1_begin, span1 - item1_begin, 3);

        // Off-by-one span (pre-V1a bug: pointing at BOI instead of first 258880) MUST fail!
        expect_throw("pre-V1a span pointing at BOI", [&]() {
            validate_encoder_image_span(ids.data(), item1_begin, item1_end, span1 - 1, 3);
        });
        expect_throw("span shifted +1 onto EOI", [&]() {
            validate_encoder_image_span(ids.data(), item1_begin, item1_end, span1 + 1, 3);
        });
    }

    // 5. Max admitted visual tokens (280) and overflow rejection (281)
    {
        std::vector<int> ids;
        int span = -1;
        append_encoder_multimodal_item(ids, kEncoderMaxVisTokens, {}, false, span);
        assert(span == 2 && int(ids.size()) == 284);
        expect_throw("n_vis > 280", [&]() {
            std::vector<int> bad;
            int s = -1;
            append_encoder_multimodal_item(bad, kEncoderMaxVisTokens + 1, {}, false, s);
        });
    }

    std::cout << "ALL_V1A_ENCODER_MM_LAYOUT_TESTS_PASS\n";
    return 0;
}
