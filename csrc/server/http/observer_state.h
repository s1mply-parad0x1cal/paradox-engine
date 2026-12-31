#pragma once
#include "paradox_tap.h"

namespace pdx::server {

void append_k_hist_json(std::string &out, const ParadoxEventRing::TurnReceipt &tr, bool dflash_mode);
void build_state_json(std::string &out,
                      std::array<ParadoxEventRing::TurnReceipt, ParadoxEventRing::kMaxReceipts> &copy_rec,
                      const EngineInfo &info, ParadoxEventRing &ring,
                      const GpuPowerReader &power, int listen_port, int active_ctx, int spec_k);

} // namespace pdx::server
