#include "observer_state.h"
#include "http_parse.h"

namespace pdx::server {

void append_k_hist_json(std::string &out, const ParadoxEventRing::TurnReceipt &tr, bool dflash_mode) {
    const int n = (dflash_mode || tr.spec_k > 8) ? 16 : 9;
    out += "\"k_hist\":[";
    for (int i = 0; i < n; ++i) {
        if (i)
            out.push_back(',');
        out += std::to_string(tr.k_hist[i]);
    }
    out.push_back(']');
}

void build_state_json(std::string &out,
                      std::array<ParadoxEventRing::TurnReceipt, ParadoxEventRing::kMaxReceipts> &copy_rec,
                      const EngineInfo &info, ParadoxEventRing &ring,
                      const GpuPowerReader &power, int listen_port, int active_ctx, int spec_k) {
    out.clear();

    bool busy = false;
    uint64_t active_tid = 0, active_sseq = 0, latest_seq = 0;
    int rpos = 0, cpref = 0, lpstate = -1;
    double lwatts = 0.0;
    double idle_s = 0.0;
    size_t n_rec = 0, head_rec = 0;
    ClientTag client;
    WireSurface surface;
    int cached;
    {
        std::lock_guard<std::mutex> lk(ring.mu);
        busy = ring.busy;
        client = ring.client_tag;
        surface = ring.wire_surface;
        cached = ring.cached_tokens;
        active_tid = ring.active_turn_id;
        active_sseq = ring.active_turn_start_seq;
        latest_seq = ring.next_seq - 1;
        rpos = ring.ring_pos;
        cpref = ring.cached_prefix;
        lwatts = ring.last_watts;
        lpstate = ring.last_pstate;
        idle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ring.last_active_tp).count();
        n_rec = ring.receipt_count;
        head_rec = ring.receipt_head;
        for (size_t i = 0; i < n_rec; ++i)
            copy_rec[i] = ring.receipts[(head_rec + ParadoxEventRing::kMaxReceipts - n_rec + i) %
                                 ParadoxEventRing::kMaxReceipts];
    }
    if (!busy) {
        auto ps = power.sample_passive_idle(idle_s);
        if (ps.valid) {
            lwatts = ps.watts;
            if (ps.pstate >= 0)
                lpstate = ps.pstate;
        } else if (ps.pstate >= 0) {
            lpstate = ps.pstate;
            lwatts = ps.watts;
        }
    }

    std::string pseudo = info.device_pseudonym.empty()
                      ? compute_device_pseudonym(info.backend, info.arch, info.device_bdf)
                      : info.device_pseudonym;

    out += "{\"schema_version\":1,\"pid\":";
    out += std::to_string(long(getpid()));
    out += ",\"listen_addr\":\"127.0.0.1:";
    out += std::to_string(listen_port);
    out += "\",\"backend\":";
    json_append_escaped(out, info.backend);
    out += ",\"arch\":";
    json_append_escaped(out, info.arch);
    out += ",\"device_bdf\":";
    json_append_escaped(out, info.device_bdf);
    out += ",\"device_pseudonym\":";
    json_append_escaped(out, pseudo);
    out += ",\"model_id\":";
    json_append_escaped(out, info.model_id);
    out += ",\"engram_mode\":";
    json_append_escaped(out, info.engram_mode);
    out += ",\"vision_enabled\":";
    out += info.vision_enabled ? "true" : "false";
    out += ",\"vision_local_arena\":";
    out += info.vision_local_arena ? "true" : "false";
    out += ",\"vision_offload\":";
    out += info.vision_offload ? "true" : "false";
    out += ",\"vision_operator\":";
    json_append_escaped(out, info.vision_operator);
    out += ",\"vision_device_bdf\":";
    json_append_escaped(out, info.vision_device_bdf);
    out += ",\"vision_role\":";
    json_append_escaped(out, info.vision_role);
    out += ",\"trunk_role\":\"trunk\",\"trunk_pid\":";
    out += std::to_string(long(getpid()));
    out += ",\"vision_worker_pid\":";
    out += std::to_string(info.vision_worker_pid);
    out += ",\"vision_arena_bytes\":";
    out += std::to_string(info.vision_arena_bytes);
    out += ",\"spec_mode\":";
    json_append_escaped(out, info.spec_mode);
    out += ",\"chat_family\":";
    json_append_escaped(out, info.chat_family);
    append_capabilities(out, active_ctx, true, info.vision_enabled,
                        info.vision_enabled && info.chat_family == "gemma4_unified");
    out += R"(,"client_tag":)";
    json_append_escaped(out, client_name(client));
    out += R"(,"wire_surface":)";
    json_append_escaped(out, surface_name(surface));
    out += R"(,"cached_tokens":)";
    out += std::to_string(cached);
    out += R"(,"queued_requests":)";
    out += std::to_string(ring.queued_requests.load(std::memory_order_relaxed));
    char num[512];
    int n = snprintf(
        num, sizeof(num),
        ",\"arena_bytes\":%llu,\"weight_bytes\":%llu,\"state_bytes\":%llu,\"scratch_bytes\":%llu,"
        "\"vram_total_bytes\":%llu,\"engram_bytes\":%llu,\"max_ctx\":%d,\"spec_k\":%d,"
        "\"busy\":%s,\"active_turn_id\":%llu,\"active_turn_start_seq\":%llu,\"latest_seq\":%llu,"
        "\"ring_pos\":%d,\"cached_prefix\":%d,\"power_w\":%.2f,\"pstate\":%d,\"idle_seconds\":%.2f,\"turns\":[",
        (unsigned long long)info.arena_bytes, (unsigned long long)info.weight_bytes,
        (unsigned long long)info.state_bytes, (unsigned long long)info.scratch_bytes,
        (unsigned long long)info.vram_total_bytes, (unsigned long long)info.engram_bytes,
        active_ctx, spec_k, busy ? "true" : "false", (unsigned long long)active_tid,
        (unsigned long long)active_sseq, (unsigned long long)latest_seq, rpos, cpref, lwatts, lpstate, idle_s);
    out.append(bounded_snprintf_view(num, sizeof(num), n));

    for (size_t i = 0; i < n_rec; ++i) {
        if (i)
            out.push_back(',');
        const auto &tr = copy_rec[i];
        char tb[1024];
        int tn = snprintf(
            tb, sizeof(tb),
            "{\"turn_id\":%llu,\"start_seq\":%llu,\"end_seq\":%llu,\"prompt_tokens\":%d,\"cached_tokens\":%d,"
            "\"completion_tokens\":%d,\"steps\":%d,\"spec_k\":%d,\"ring_pos\":%d,"
            "\"pp_tok_s\":%.2f,\"tg_tok_s\":%.2f,\"total_joules\":%.4f,\"j_per_tok\":%.4f,"
            "\"prefix_reuse_pct\":%.2f,\"pdxe_h2d_bytes\":%llu,\"visual_tokens\":%d,"
            "\"images_encoded\":%d,\"images_cached\":%d,\"vit_ms\":%.3f,\"j_per_image\":%.4f,\"j_per_image_available\":%s,"
            "\"reasoning_effort\":\"%s\",\"atem_to_self\":%s,\"tool_calls_count\":%d,"
            "\"last_tool_name\":\"%s\",\"aborted\":%s,\"detached\":%s,"
            "\"finish_reason\":\"%s\",",
            (unsigned long long)tr.turn_id, (unsigned long long)tr.start_seq, (unsigned long long)tr.end_seq,
            tr.prompt_tokens, tr.cached_tokens, tr.completion_tokens, tr.steps, tr.spec_k, tr.ring_pos,
            tr.pp_tok_s, tr.tg_tok_s, tr.total_joules, tr.j_per_tok, tr.prefix_reuse_pct,
            (unsigned long long)tr.pdxe_h2d_bytes, tr.visual_tokens,
            tr.images_encoded, tr.images_cached, tr.vit_ms, tr.j_per_image, tr.j_per_image_available ? "true" : "false",
            tr.reasoning_effort, tr.atem_to_self ? "true" : "false", tr.tool_calls_count,
            tr.last_tool_name, tr.aborted ? "true" : "false", tr.detached ? "true" : "false",
            tr.finish_reason);
        out.append(bounded_snprintf_view(tb, sizeof(tb), tn));
        append_k_hist_json(out, tr, info.spec_mode == "MTP_DFLASH_16");
        append_turn_media_json(out, tr);
        out += ",\"user_preview\":";
        json_append_escaped(out, tr.user_preview);
        out += ",\"content\":";
        json_append_escaped(out, tr.content_preview);
        out += ",\"reasoning\":";
        json_append_escaped(out, tr.reasoning_preview);
        out.push_back('}');
    }
    out += "]}";
}

} // namespace pdx::server
