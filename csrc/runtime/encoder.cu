#include "../backends/backend.h"
#include "../common/pdx_image.h"
#include "../server/telemetry.h"
#ifdef PDX_SERVER
#include "../server/server.h"
#endif
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <zlib.h>
#include "runner_common.h"
#include "vision.h"
#include "encoder.cuh"

#ifdef PDX_SERVER
namespace pdx::encoder {

int serve(const server::Options &opts) {
    require(!opts.pdxe && opts.default_spec_k <= 0 && !opts.render_chat_override,
            "decoder options on an encoder");
    MappedPdxImage image(opts.image, model_sha);
    DeviceInventory inv;
    int req_dev = opts.device_selector ? backend::resolve_device_selector(opts.device_selector) : opts.device;
    runtime::validate_preflight(opts.profile, nullptr, inv, false, req_dev);
    Engine engine(image);
    vision::VisionEngine ve{};
    if (opts.vision != nullptr)
        ve.init(opts.vision, opts.vision_device ? opts.vision_device : "same", model_sha,
                opts.allow_pdxv_dev_mismatch, engine.encoder_stream(), opts.self_exe ? opts.self_exe : "",
                inv.pci_bdf);
    size_t need_vram = arena_bytes + (ve.has_local_arena() ? ve.arena_bytes() : 0) + (opts.vram_reserve_mib << 20);
    require(inv.free_vram_bytes >= need_vram, "insufficient encoder VRAM");
    server::EngineInfo info;
    info.encoder = true;
    info.backend = inv.backend;
    info.arch = inv.compiled_arch;
    info.device_bdf = inv.pci_bdf;
    info.device_ordinal = inv.device_index;
    info.model_id = image.meta.model_id;
    info.engram_mode = "NONE";
    info.arena_bytes = arena_bytes;
    info.weight_bytes = image_bytes;
    info.scratch_bytes = arena_bytes - image_bytes;
    info.vram_total_bytes = inv.total_vram_bytes;
    info.vision_enabled = ve.is_active();
    if (ve.is_active()) {
        info.vision_local_arena = ve.has_local_arena();
        info.vision_offload = ve.is_cross_device();
        info.vision_operator = ve.vision_operator();
        info.vision_device_bdf = ve.is_cross_device() ? ve.device_bdf() : inv.pci_bdf;
        info.vision_arena_bytes = ve.arena_bytes();
        info.vision_worker_pid = ve.is_cross_device() ? int(ve.worker_pid()) : 0;
        info.vision_role = ve.is_cross_device() ? "offload_worker" : "co_resident";
    }
    info.spec_mode = "NONE";
    info.chat_family = "NONE";
    info.max_ctx = std::min(opts.context, max_tokens);
    info.default_spec_k = 0;
    struct Worker { Engine &engine; vision::VisionEngine *ve; const server::Options &opts; } worker{engine, ve.is_active() ? &ve : nullptr, opts};
    server::serve_embeddings(server::listen_local(opts.port), opts, info, &worker,
        [](void *ctx, const server::EmbeddingRequest &r) {
            auto &w = *static_cast<Worker *>(ctx);
            return w.engine.serve_batch(r, w.opts, w.ve);
        });
    return 0;
}

} // namespace pdx::encoder
#endif
