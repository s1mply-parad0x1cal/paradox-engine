#pragma once

#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pdx::encoder_mm {

inline constexpr int kEncoderBosId = 2;
inline constexpr int kEncoderEosId = 1;
inline constexpr int kEncoderBoiId = 255999;
inline constexpr int kEncoderImageTokId = 258880;
inline constexpr int kEncoderEoiId = 258882;
inline constexpr int kEncoderMaxVisTokens = 280;

inline void validate_encoder_image_span(const int *ids, int item_begin, int item_end, int span_start, int n_vis) {
    if (ids == nullptr)
        throw std::runtime_error("encoder image span validation failed: null token pointer");
    if (n_vis <= 0 || n_vis > kEncoderMaxVisTokens)
        throw std::runtime_error("encoder image span validation failed: invalid visual token count " +
                                 std::to_string(n_vis));
    if (item_begin < 0 || item_end <= item_begin)
        throw std::runtime_error("encoder image span validation failed: invalid item bounds");
    if (span_start <= item_begin || span_start + n_vis >= item_end)
        throw std::runtime_error("encoder image span validation failed: span out of item bounds");
    if (ids[span_start - 1] != kEncoderBoiId)
        throw std::runtime_error("encoder image span validation failed: token before span_start must be BOI (255999), got " +
                                 std::to_string(ids[span_start - 1]));
    for (int j = 0; j < n_vis; ++j) {
        if (ids[span_start + j] != kEncoderImageTokId)
            throw std::runtime_error("encoder image span validation failed: non-image token at offset " +
                                     std::to_string(j) + " (got " + std::to_string(ids[span_start + j]) + ")");
    }
    if (ids[span_start + n_vis] != kEncoderEoiId)
        throw std::runtime_error("encoder image span validation failed: token after image span must be EOI (258882), got " +
                                 std::to_string(ids[span_start + n_vis]));
}

inline void append_encoder_multimodal_item(std::vector<int> &ids, int n_vis, std::span<const int> stripped_text_ids,
                                           bool text_before_image, int &span_start_out) {
    if (n_vis <= 0 || n_vis > kEncoderMaxVisTokens)
        throw std::runtime_error("invalid encoder visual grid");
    const int item_begin = int(ids.size());
    ids.push_back(kEncoderBosId);
    if (text_before_image && !stripped_text_ids.empty())
        ids.insert(ids.end(), stripped_text_ids.begin(), stripped_text_ids.end());
    ids.push_back(kEncoderBoiId);
    span_start_out = int(ids.size()); // strictly AFTER BOI (255999)
    ids.insert(ids.end(), size_t(n_vis), kEncoderImageTokId);
    ids.push_back(kEncoderEoiId);
    if (!text_before_image && !stripped_text_ids.empty())
        ids.insert(ids.end(), stripped_text_ids.begin(), stripped_text_ids.end());
    ids.push_back(kEncoderEosId);
    validate_encoder_image_span(ids.data(), item_begin, int(ids.size()), span_start_out, n_vis);
}

} // namespace pdx::encoder_mm
