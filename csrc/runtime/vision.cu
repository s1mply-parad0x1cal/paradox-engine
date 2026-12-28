#include "vision.h"
#include "vision.cuh"

namespace pdx::vision {

struct VisionEngine::Impl : VisionEngineImpl {};

VisionEngine::VisionEngine() : impl_(std::make_unique<Impl>()), trace(impl_->trace) {}
VisionEngine::~VisionEngine() = default;

void VisionEngine::reset() { impl_->reset(); }
bool VisionEngine::is_active() const { return impl_->is_active(); }
bool VisionEngine::is_cross_device() const { return impl_->is_cross_device(); }
bool VisionEngine::has_local_arena() const { return impl_->has_local_arena(); }
uint8_t *VisionEngine::scratch_ptr() const { return impl_->scratch_ptr(); }
size_t VisionEngine::scratch_bytes() const { return impl_->scratch_bytes(); }
uint64_t VisionEngine::arena_bytes() const { return impl_->arena_bytes(); }
std::string VisionEngine::vision_operator() const { return impl_->vision_operator(); }
const std::string &VisionEngine::device_bdf() const { return impl_->device_bdf(); }
pid_t VisionEngine::worker_pid() const { return impl_->worker_pid(); }
const uint8_t *VisionEngine::header_sha256() const { return impl_->header_sha256(); }
int VisionEngine::image_token_id() const { return impl_->image_token_id(); }
void VisionEngine::compute_image_grid(int height, int width, int &n_tok, int &gh, int &gw) const {
    impl_->compute_image_grid(height, width, n_tok, gh, gw);
}
const pdx::PdxvMetadata &VisionEngine::meta() const { return impl_->meta(); }

VisionEngine::ScratchPlan VisionEngine::plan_scratch_budget(const pdx::PdxvMetadata &m, int oh, int ow,
                                                            int force_kv_tile, bool force_ln1_q8) {
    return VisionEngineImpl::plan_scratch_budget(m, oh, ow, force_kv_tile, force_ln1_q8);
}

bool VisionEngine::verify_scratch_budget(const pdx::PdxvMetadata &m, int oh, int ow) {
    return VisionEngineImpl::verify_scratch_budget(m, oh, ow);
}

void VisionEngine::init(const std::string &pdxv_path, const std::string &vision_device,
                        const std::string &expected_parent_sha, bool allow_dev_mismatch,
                        vis_stream_t stream, const std::string &self_exe_path,
                        const std::string &trunk_pci_bdf) {
    impl_->init(pdxv_path, vision_device, expected_parent_sha, allow_dev_mismatch, stream, self_exe_path, trunk_pci_bdf);
}

void VisionEngine::encode_rgb_bf16_view_into(pdx::image::RgbImageView img, std::vector<uint16_t> &dst, int &n_out,
                                             int *grid_h_out, int *grid_w_out) {
    impl_->encode_rgb_bf16_view_into(img, dst, n_out, grid_h_out, grid_w_out);
}

std::vector<uint16_t> VisionEngine::encode_rgb_bf16(const pdx::image::RgbImage &img, int &n_out,
                                                    int *grid_h_out, int *grid_w_out) {
    return impl_->encode_rgb_bf16(img, n_out, grid_h_out, grid_w_out);
}

std::vector<float> VisionEngine::encode_rgb(const pdx::image::RgbImage &img, int &n_out,
                                            int *grid_h_out, int *grid_w_out) {
    return impl_->encode_rgb(img, n_out, grid_h_out, grid_w_out);
}

int VisionEngine::run_worker_loop(const std::string &pdxv_path, vis_stream_t stream, const std::string &worker_bdf) {
    return impl_->run_worker_loop(pdxv_path, stream, worker_bdf);
}

} // namespace pdx::vision
