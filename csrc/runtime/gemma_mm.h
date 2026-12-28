#pragma once
#include "../backends/backend.h"
#include "../common/gemma_mm_host.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pdx::gemma_mm {

class Engine {
    uint8_t *base_ = nullptr;
    backend::Stream stream_{};
    backend::Event start_{}, stop_{};
    std::vector<float> input_;
    ResizeScratch resize_;
    int32_t xy_[2 * tokens]{};
    int rows_ = 0;
    bool vision_ = false;
    float elapsed_ = 0;
    size_t h2d_ = 0;

    const uint16_t *bf(size_t offset) const { return reinterpret_cast<const uint16_t *>(base_ + offset); }

public:
    Engine() = default;
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;
    ~Engine() { reset(); }

    bool active() const { return base_ != nullptr; }
    size_t arena_bytes() const { return active() ? arena_size : 0; }
    float last_ms() const { return elapsed_; }
    size_t last_h2d() const { return h2d_; }
    const float *output() const {
        return rows_ ? reinterpret_cast<const float *>(base_ + file_size + 48181248) : nullptr;
    }

    void reset() noexcept;
    void init(const char *path, std::string_view parent, backend::Stream stream);
    int image(pdx::image::RgbImageView rgb, int budget = 280);
    int audio(const uint8_t *bytes, size_t n);
    void replay();
    void reference(const std::string &path);
    void dump(const std::string &prefix) const;
};

// Local qualification manifest: one "label budget path" per line (budget 0 = WAV).
template<class Visit>
void fixtures(Engine &mm, const char *manifest_path, Visit visit) {
    std::ifstream manifest(manifest_path);
    if (!manifest)
        throw std::runtime_error("cannot open Gemma MM evaluation files");
    std::string line, label, path;
    int budget, count = 0;
    while (std::getline(manifest, line)) {
        std::istringstream fields(line);
        if (!(fields >> label >> budget >> std::ws) || !std::getline(fields, path) ||
            label.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-") != std::string::npos)
            throw std::runtime_error("bad Gemma MM manifest");
        auto bytes = read_bytes(path.c_str(), budget ? image::kMaxEncodedImageBytes : audio::max_wav_bytes);
        int rows;
        if (budget) {
            auto img = image::decode_image_rgb(bytes.data(), bytes.size());
            rows = mm.image({img.width, img.height, img.rgb.data(), img.rgb.size()}, budget);
        } else {
            rows = mm.audio(bytes.data(), bytes.size());
        }
        visit(label, budget, rows);
        ++count;
    }
    if (!count || !manifest.eof())
        throw std::runtime_error("incomplete Gemma MM manifest");
}

inline int evaluate(Engine &mm, const char *manifest_path, const char *outdir) {
    std::ofstream times(std::string(outdir) + "/timings.txt");
    fixtures(mm, manifest_path, [&](const std::string &label, int, int rows) {
        times << label << ' ' << rows << ' ' << mm.last_h2d() << ' ' << std::setprecision(9) << mm.last_ms();
        for (int i = 0; i < 7; ++i) {
            mm.replay();
            times << ' ' << mm.last_ms();
        }
        times << '\n';
        mm.dump(std::string(outdir) + "/" + label);
    });
    if (!times.flush())
        throw std::runtime_error("incomplete Gemma MM evaluation");
    return 0;
}

// The callback starts fresh for every prompt, consumes an unscaled soft
// span already in text space and returns the last post-softcap vocabulary row.
template<class Callback>
int logits(Engine &mm, const char *manifest_path, const char *outdir, Callback callback) {
    fixtures(mm, manifest_path, [&](const std::string &label, int budget, int rows) {
        const auto prefix = std::string(outdir) + "/" + label;
        auto raw = read_bytes((prefix + ".ids").c_str(), 4096 * sizeof(int));
        if (raw.size() % sizeof(int))
            throw std::runtime_error("bad Gemma MM prompt length");
        std::vector<int> ids(raw.size() / sizeof(int));
        std::memcpy(ids.data(), raw.data(), raw.size());
        const int slot = budget ? 258880 : 258881;
        const int first = int(std::find(ids.begin(), ids.end(), slot) - ids.begin());
        if (first < 1 || first + rows >= int(ids.size()) ||
            ids[first - 1] != (budget ? 255999 : 256000) || ids[first + rows] != (budget ? 258882 : 258883))
            throw std::runtime_error("missing Gemma MM span delimiters");
        for (int i = 0; i < int(ids.size()); ++i) {
            const bool soft = i >= first && i < first + rows;
            if (unsigned(ids[i]) >= 262144 ||
                (soft ? ids[i] != slot : ids[i] == 258880 || ids[i] == 258881))
                throw std::runtime_error("bad Gemma MM token span");
        }
        for (bool reference : {false, true}) {
            if (reference)
                mm.reference(prefix + ".reference");
            std::vector<float> result(262144);
            callback(ids, first, rows, mm.output(), bool(budget), result.data());
            std::ofstream f(prefix + (reference ? ".ref_logits" : ".logits"), std::ios::binary);
            if (!f.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float)).flush())
                throw std::runtime_error("Gemma MM logits write failed");
        }
    });
    return 0;
}

} // namespace pdx::gemma_mm
