#pragma once
#include "../backends/backend.h"
#include "../common/image_io.h"
#include "../common/pdxv_image.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <vector>

namespace pdx::vision {

#ifdef __HIP_PLATFORM_AMD__
using vis_stream_t = hipStream_t;
inline void vis_check(hipError_t err, const char *what) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
}
#else
using vis_stream_t = cudaStream_t;
inline void vis_check(cudaError_t err, const char *what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
#endif

#include "vision_trace.inc"

class VisionEngine {
  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    struct ScratchPlan {
        bool valid = false;
        bool multi_tile = false;
        bool ln1_is_q8 = false;
        int deq_rows = 0;
        int chunk_sz = 0;
        int kv_tile = 0;
        size_t after_x_off = 0;
        size_t union_off = 0;
        size_t ln1_bytes = 0;
        size_t peak_bytes = 0;
        size_t scratch_cap = 0;
    };

    VisionEngine();
    ~VisionEngine();
    VisionEngine(const VisionEngine &) = delete;
    VisionEngine &operator=(const VisionEngine &) = delete;

    void reset();

    VisionTrace &trace;
    bool is_active() const;
    bool is_cross_device() const;
    bool has_local_arena() const;
    uint8_t *scratch_ptr() const;
    size_t scratch_bytes() const;
    uint64_t arena_bytes() const;
    std::string vision_operator() const;
    const std::string &device_bdf() const;
    pid_t worker_pid() const;
    const uint8_t *header_sha256() const;
    int image_token_id() const;
    void compute_image_grid(int height, int width, int &n_tok, int &gh, int &gw) const;
    const pdx::PdxvMetadata &meta() const;

    static ScratchPlan plan_scratch_budget(const pdx::PdxvMetadata &m, int oh, int ow,
                                           int force_kv_tile = 0, bool force_ln1_q8 = false);
    static bool verify_scratch_budget(const pdx::PdxvMetadata &m, int oh, int ow);

    void init(const std::string &pdxv_path, const std::string &vision_device,
              const std::string &expected_parent_sha, bool allow_dev_mismatch,
              vis_stream_t stream, const std::string &self_exe_path = {},
              const std::string &trunk_pci_bdf = {});

    void encode_rgb_bf16_view_into(pdx::image::RgbImageView img, std::vector<uint16_t> &dst, int &n_out,
                                   int *grid_h_out = nullptr, int *grid_w_out = nullptr);

    std::vector<uint16_t> encode_rgb_bf16(const pdx::image::RgbImage &img, int &n_out,
                                          int *grid_h_out = nullptr, int *grid_w_out = nullptr);

    std::vector<float> encode_rgb(const pdx::image::RgbImage &img, int &n_out,
                                  int *grid_h_out = nullptr, int *grid_w_out = nullptr);

    int run_worker_loop(const std::string &pdxv_path, vis_stream_t stream, const std::string &worker_bdf = {});
};

} // namespace pdx::vision
