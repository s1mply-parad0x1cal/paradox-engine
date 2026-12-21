#include "audio_io.h"
#include <cassert>
#include <cmath>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *p, size_t n) {
    pdx::audio::WavView wav;
    try {
        wav = pdx::audio::parse_wav(p, n);
    } catch (const std::runtime_error &) {
        return 0;
    }
    assert(0 < wav.samples && wav.samples <= pdx::audio::max_samples);
    assert(wav.data >= p && wav.data + wav.samples * (wav.floating ? 4 : 2) <= p + n);
    std::vector<float> out(wav.frames() * pdx::audio::frame_size, 9);
    wav.decode(out.data(), out.size());
    for (size_t i = 0; i < out.size(); ++i)
        assert(std::fabs(out[i]) <= 1 && (i < wav.samples || out[i] == 0));
    return 0;
}

#ifdef PDX_REGRESSION_MAIN
#include <fstream>
#include <iterator>

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        std::ifstream file(argv[i], std::ios::binary);
        assert(file);
        const std::vector<uint8_t> bytes(std::istreambuf_iterator<char>{file}, {});
        bool valid = std::string(argv[i]).ends_with(".ok");
        LLVMFuzzerTestOneInput(bytes.data(), bytes.size());
        try {
            auto w = pdx::audio::parse_wav(bytes.data(), bytes.size());
            assert(valid);
            std::vector<float> out(w.frames() * pdx::audio::frame_size);
            w.decode(out.data(), out.size());
            assert(out.at(0) == -1 && out.at(1) == 0.5f);
            try {
                w.decode(out.data(), out.size() - 1);
                assert(false);
            } catch (const std::runtime_error &) {
            }
        } catch (const std::runtime_error &) {
            assert(!valid);
        }
    }
}
#endif
