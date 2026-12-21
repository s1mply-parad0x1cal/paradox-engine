#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace pdx::audio {

// One 40 ms Gemma audio token per 640 samples. No files, URLs, or codec plug-ins.
inline constexpr size_t frame_size = 640;
inline constexpr size_t max_samples = 30 * 16000;
inline constexpr size_t max_wav_bytes = 2u << 20;

inline uint16_t le16(const uint8_t *p) {
    return uint16_t(p[0]) | uint16_t(p[1]) << 8;
}
inline uint32_t le32(const uint8_t *p) {
    return uint32_t(le16(p)) | uint32_t(le16(p + 2)) << 16;
}

struct WavView {
    const uint8_t *data = nullptr;
    size_t samples = 0;
    bool floating = false;

    size_t frames() const { return (samples + frame_size - 1) / frame_size; }

    // The input must remain alive and unchanged until this call completes.
    void decode(float *out, size_t capacity) const {
        const size_t padded = frames() * frame_size;
        if (!data || !out || !samples || samples > max_samples || capacity < padded)
            throw std::runtime_error("invalid WAV output capacity");
        for (size_t i = 0; i < samples; ++i)
            out[i] = floating ? std::bit_cast<float>(le32(data + 4 * i))
                              : std::bit_cast<int16_t>(le16(data + 2 * i)) * (1.0f / 32768);
        std::fill(out + samples, out + padded, 0.0f);
    }
};

inline WavView parse_wav(const uint8_t *p, size_t n) {
    if (!p || n < 12 || n > max_wav_bytes || std::memcmp(p, "RIFF", 4) ||
        le32(p + 4) != n - 8 || std::memcmp(p + 8, "WAVE", 4))
        throw std::runtime_error("invalid RIFF/WAVE header");
    WavView wav;
    unsigned stride = 0;
    uint32_t fact = 0;
    for (size_t pos = 12; pos < n;) {
        if (n - pos < 8)
            throw std::runtime_error("truncated WAV chunk header");
        const auto *tag = p + pos;
        size_t len = le32(tag + 4);
        pos += 8;
        if (len > n - pos || (len & 1) > n - pos - len)
            throw std::runtime_error("truncated WAV chunk or padding");
        const auto *body = p + pos;
        if (!std::memcmp(tag, "fmt ", 4)) {
            if (stride || (len != 16 && len != 18) || (len == 18 && le16(body + 16)))
                throw std::runtime_error("invalid WAV format chunk");
            const auto code = le16(body);
            wav.floating = code == 3;
            stride = wav.floating ? 4 : 2;
            if ((code != 1 && code != 3) || le16(body + 2) != 1 || le32(body + 4) != 16000 ||
                le32(body + 8) != 16000 * stride || le16(body + 12) != stride || le16(body + 14) != 8 * stride)
                throw std::runtime_error("expected 16 kHz mono PCM16 or float32 WAV");
        } else if (!std::memcmp(tag, "fact", 4)) {
            if (fact || len < 4 || !le32(body))
                throw std::runtime_error("invalid WAV fact chunk");
            fact = le32(body);
        } else if (!std::memcmp(tag, "data", 4)) {
            if (wav.data || !stride || !len || len % stride || len / stride > max_samples)
                throw std::runtime_error("invalid or oversized WAV data");
            wav.data = body;
            wav.samples = len / stride;
            if (wav.floating)
                for (size_t i = 0; i < len; i += 4)
                    // Reject non-finite values and magnitudes above one even with -ffast-math.
                    if ((le32(body + i) & 0x7fffffffu) > 0x3f800000u)
                        throw std::runtime_error("WAV float sample outside [-1,1]");
        }
        pos += len + (len & 1);
    }
    if (!wav.data || (fact && fact != wav.samples))
        throw std::runtime_error("missing WAV data or inconsistent sample count");
    return wav;
}

} // namespace pdx::audio
