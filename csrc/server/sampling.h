#pragma once
#include <cstddef>
#include <cstdint>
#ifdef __HIPCC__
using SamplingStream = hipStream_t;
#elif defined(__CUDACC__)
using SamplingStream = cudaStream_t;
#endif
namespace pdx::sampling {
constexpr int vocabulary = 248320;
constexpr int hot_vocabulary = 32768;

struct Params {
    float presence = 0, frequency = 0, repetition = 1, temperature = 0, top_p = 1;
    int top_k = 0;
    uint64_t seed = 0;
    bool penalties() const { return presence != 0 || frequency != 0 || repetition != 1; }
};

enum class Regime : int { PureSoftmax = 0, FastTopK = 1, FullSort = 2 };

inline Regime select_regime(const Params &p) {
    if (p.top_k == 0 && p.top_p >= 1.0f)
        return Regime::PureSoftmax;
    if (p.top_k >= 1 && p.top_k <= 256)
        return Regime::FastTopK;
    return Regime::FullSort;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define PDX_SAMP_HD __host__ __device__
#else
#define PDX_SAMP_HD
#endif

// Counter-based Philox-4x32-10 mapping (seed, pos, step_tag, sub_tag) -> open-interval (0, 1).
PDX_SAMP_HD inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1,
                                      uint32_t out[4]) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    uint32_t v0 = c0, v1 = c1, v2 = c2, v3 = c3;
    for (int round = 0; round < 10; ++round) {
        uint64_t p0 = uint64_t(kM0) * uint64_t(v0);
        uint64_t p1 = uint64_t(kM1) * uint64_t(v2);
        uint32_t n0 = uint32_t(p1 >> 32) ^ v1 ^ k0;
        uint32_t n1 = uint32_t(p1);
        uint32_t n2 = uint32_t(p0 >> 32) ^ v3 ^ k1;
        uint32_t n3 = uint32_t(p0);
        v0 = n0;
        v1 = n1;
        v2 = n2;
        v3 = n3;
        k0 += kW0;
        k1 += kW1;
    }
    out[0] = v0;
    out[1] = v1;
    out[2] = v2;
    out[3] = v3;
}

PDX_SAMP_HD inline double philox_uniform(uint64_t seed, uint64_t pos, uint32_t step_tag, uint32_t sub_tag) {
    uint32_t r[4]{};
    philox4x32_10(uint32_t(pos), uint32_t(pos >> 32), step_tag, sub_tag, uint32_t(seed), uint32_t(seed >> 32), r);
    uint64_t u53 = ((uint64_t(r[1]) << 32) | uint64_t(r[0])) >> 11;
    return (double(u53) + 0.5) * 0x1p-53;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
void count(int *hist, const int *ids, int n, const int *accepted, SamplingStream stream);
void adjust(float *values, int rows, int m, const int *map, const int *hist, const int *inputs, int offset,
            const Params *params, SamplingStream stream);
size_t sort_bytes(SamplingStream stream, int total_vocab = vocabulary);
void finalize_probs(const float *logits, float *probs_out, int rows, int m, const int *map, const Params *params,
                    void *workspace, size_t bytes, Regime regime, SamplingStream stream,
                    int total_vocab = vocabulary);
void sample_from_probs(const float *probs, int rows, const int *map, const Params *params, const int *position,
                       uint32_t step_tag, uint32_t sub_tag, int *out_token, int *out_phys, void *workspace,
                       size_t bytes, SamplingStream stream);
void verify_stochastic_n(const int *draft_ids, const int *draft_phys, const float *draft_probs, int draft_rows,
                         const float *target_probs, int target_rows, int k, const int *map, const Params *params,
                         const int *position, int *out_count, int *out_ids, void *cursor_ptr, void *workspace,
                         size_t bytes, SamplingStream stream);
void verify_stochastic(const int *draft_ids, const int *draft_phys, const float *draft_probs, int draft_rows,
                       const float *target_probs, int k, const int *map, const Params *params, const int *position,
                       void *verdict_ptr, void *cursor_ptr, void *workspace, size_t bytes, SamplingStream stream);
void sample(float *logits, const int *map, const Params *params, const int *position, int *output, void *workspace,
            size_t bytes, SamplingStream stream);
void run_mc_rejection_draws(const float *draft_probs, int draft_rows, const float *target_probs, int target_rows,
                            const int *map, uint64_t seed, int num_draws, int *out_tokens, int *out_accepted_flag,
                            SamplingStream stream);
#endif
} // namespace pdx::sampling
