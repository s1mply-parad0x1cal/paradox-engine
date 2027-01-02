#include "handler.h"
#include "gemma_depth.h"
#include "audio_io.h"

namespace pdx::server {

Handler::Handler(Engine &e, const Options &o, ParadoxEventRing &r, GpuPowerReader &pw,
                 GpuPowerReader &vpw, bool vis_offload)
    : engine(e), tokenizer(o.tokenizer, o.context), context(o.context),
      default_spec_k(o.spec_mode == 0 ? 0 : (o.default_spec_k >= 0 ? o.default_spec_k : e.default_speculative_k())),
      auto_depth((o.default_spec_k < 0 && e.chat_template_family() == "gemma4_unified" && o.spec_mode < 0) || o.spec_mode == 2),
      chat_family((o.render_chat_override && View(o.render_chat_override) != "auto")
                      ? std::string(o.render_chat_override)
                      : std::string(e.chat_template_family())),
      is_dflash_model(e.info().spec_mode == "MTP_DFLASH_16"),
      ring(r), power(pw), vision_power(vpw), vision_offload(vis_offload) {
    demand(tokenizer.is_gemma4() == (chat_family == "gemma4_unified") &&
           tokenizer.is_gemma4() == (e.chat_template_family() == "gemma4_unified"),
           "Gemma model, template and tokenizer mismatch");
    prefault(prompt, max_input_bytes);
    prefault(content, 4 * max_input_bytes);
    prefault(reasoning, 4 * max_input_bytes);
    prefault(pending, 65536);
    prefault(packet, 8 * max_input_bytes);
    prefault(response, 32 * max_input_bytes);
    prefault(tap_buf, 4096);
    prefault(step_text, 4096);
    prefault(draft_text, 4096);
    prefault(tool_capture, 4 * max_input_bytes);
    prefault(preview_tmp, 1024);
    prefault(tokens, context + 1024);
    prefault(raw_tokens, context + 1024);
    decoded_images.reserve(16);
    req_images.reserve(16);
    if (engine.has_vision()) {
        prefault(encoded_img_buf, 4u << 20);
        encoded_img_buf.clear();
        if (tokenizer.is_gemma4())
            for (auto &wav : decoded_wav) {
                prefault(wav, audio::max_wav_bytes);
                wav.clear();
            }
        decoded_images.resize(4);
        for (auto &slot : decoded_images) {
            prefault(slot.rgb, 4u << 20);
            slot.rgb.clear();
        }
    }
    prefault(wire, kMaxHttpWireBytes + max_input_bytes);
    prefault(history, max_input_bytes);
    prefault(retrieval_metadata, 256 << 10);
    auto *tp = reinterpret_cast<volatile unsigned char *>(&tr);
    for (size_t i = 0; i < sizeof(tr); i += 4096)
        tp[i] = 0;
}

void Handler::copy_preview(char *dst, size_t cap, std::string_view src) {
    size_t n = std::min(cap - 1, src.size());
    // Avoid truncating mid-UTF-8 multibyte sequence
    while (n > 0 && n < src.size() && (static_cast<unsigned char>(src[n]) & 0xC0) == 0x80)
        --n;
    if (n > 0)
        std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

void Handler::on_prefill_chunk(void *vctx, int pos, int chunk_len, int total) {
    auto *ctx = static_cast<PrefillTapCtx *>(vctx);
    auto now = Time::now();
    double dt = std::chrono::duration<double>(now - ctx->last_tp).count();
    ctx->last_tp = now;
    auto ps = ctx->self->power.sample_active();
    if (ps.valid && dt > 0.0)
        *(ctx->joules_acc) += ps.watts * dt;
    {
        std::lock_guard<std::mutex> lk(ctx->self->ring.mu);
        ctx->self->ring.ring_pos = pos;
        if (ps.valid)
            ctx->self->ring.last_watts = ps.watts;
        if (ps.pstate >= 0)
            ctx->self->ring.last_pstate = ps.pstate;
        ctx->self->ring.last_active_tp = now;
    }
    char buf[ParadoxEventRing::kSlotBytes];
    int n = snprintf(buf, sizeof(buf),
                     "{\"type\":\"prefill_chunk\",\"turn_id\":%llu,\"pos\":%d,\"chunk\":%d,"
                     "\"total\":%d,\"power_w\":%.2f,\"pstate\":%d}",
                     (unsigned long long)ctx->turn_id, pos, chunk_len, total,
                     ps.valid ? ps.watts : 0.0, ps.pstate);
    if (n > 0)
        ctx->self->ring.publish(bounded_snprintf_view(buf, sizeof(buf), n));
}

void Handler::turn_error(int fd, bool started, View message) {
    if (started) {
        if (events.enabled)
            events.finish("failed", response);
        return;
    }
    packet = R"({"error":{"type":"invalid_request_error","message":)";
    quote(packet, message);
    packet += R"(,"code":)";
    if (message == "previous_response_not_found")
        quote(packet, message);
    else
        packet += "null";
    packet += "}}";
    reply(fd, "400 Bad Request", packet);
}

// The same decoder and prefix checkpoint serve both wire protocols.
void Handler::execute_turn(int fd, char *body, size_t bytes, bool detached, uint64_t assigned_turn_id,
                           uint64_t pre_start_seq, bool &started, ClientTag client, WireSurface surface) {
    auto request_start = Time::now();
    set_active_client(detached ? -1 : fd);
    events.enabled = surface == WireSurface::Responses;
    reasoning_tokens = 0;
    json.parse(body, bytes);
    demand(json[0].type == '{', "expected object");
    int retrieval_index = json.field(0, "retrieval");
    if (retrieval_index >= 0) {
        demand(!detached, "retrieval requires a connected client");
        execute_retrieval(fd, retrieval_index, assigned_turn_id, started, client, surface);
        return;
    }
    if (events.enabled) {
        prepare_response(fd);
    } else if (wire::normalize_chat(json, wire)) {
        json.parse(wire.data(), wire.size());
    }
    const ChatRequest request = prepare_chat(detached);
    int k = request.k;
    turn = assigned_turn_id ? assigned_turn_id : (turn + 1);
    tr.turn_id = turn;
    tr.client_tag = client;
    tr.wire_surface = surface;
    tr.queued_requests = ring.queued_requests.load(std::memory_order_relaxed);
    tr.prompt_tokens = int(tokens.size());
    if (request.adaptive)
        k = tokenizer.is_gemma4() ? gemma::cursor_depth(tr.prompt_tokens - 1) : std::min(3, default_spec_k > 0 ? default_spec_k : 3);
    tr.spec_k = k;
    tr.detached = detached;

    auto turn_t0 = Time::now();
    double total_joules = 0.0;

    // Publish turn_start into observer ring
    tap_buf.clear();
    tap_buf += "{\"type\":\"turn_start\",\"turn_id\":";
    tap_buf += std::to_string(turn);
    tap_buf += ",\"detached\":";
    tap_buf += detached ? "true" : "false";
    tap_buf += ",\"prompt_tokens\":";
    tap_buf += std::to_string(tokens.size());
    tap_buf += ",\"spec_k\":";
    tap_buf += std::to_string(k);
    tap_buf += ",\"thinking\":";
    tap_buf += request.thinking ? "true" : "false";
    tap_buf += ",\"visual_tokens\":";
    {
        int vt = 0;
        for (const auto &im : req_images)
            if (!im.wav_data)
                vt += im.n_tokens;
        tr.visual_tokens = vt;
        tap_buf += std::to_string(vt);
        append_turn_media_json(tap_buf, tr);
    }
    tap_buf += ",\"reasoning_effort\":";
    json_append_escaped(tap_buf, tr.reasoning_effort);
    tap_buf += ",\"user_preview\":";
    const size_t preview_start = tap_buf.size();
    json_append_escaped(tap_buf, tr.user_preview);
    if (tap_buf.size() + 1 > ParadoxEventRing::kSlotBytes - 42) {
        tap_buf.resize(preview_start);
        tap_buf += "\"\"";
    }
    tap_buf += '}';
    uint64_t start_seq = ring.publish(tap_buf);
    tr.start_seq = pre_start_seq ? pre_start_seq : start_seq;
    TurnObserverGuard observer_guard(ring, tr);
    {
        std::lock_guard<std::mutex> lk(ring.mu);
        ring.busy = true;
        ring.client_tag = client;
        ring.wire_surface = surface;
        ring.cached_tokens = 0;
        ring.active_turn_id = turn;
        ring.active_turn_start_seq = tr.start_seq;
    }

    if (events.enabled && request.stream) {
        started = true;
        events.input = int(tokens.size());
        if (!send_all(fd, stream_header) || !events.begin())
            return;
    }

    PrefillTapCtx pctx{this, turn, turn_t0, &total_joules};
    engine.set_prefill_progress(&Handler::on_prefill_chunk, &pctx);
    int cached = 0;
    MultimodalBeginStats mm{};
    bool aborted_prefill = false;
    const GpuPowerReader &vit_pw = vision_offload ? vision_power : power;
    auto pw_before_mm = !req_images.empty() ? vit_pw.sample_active() : GpuPowerReader::Sample{};
    try {
        mm = engine.begin_multimodal(tokens, request.boundary, req_images, request.cfg, request.adaptive ? -1 : k);
        cached = mm.cached_tokens;
    } catch (const std::exception &e) {
        engine.set_prefill_progress(nullptr, nullptr);
        if (View(e.what()) == "request interrupted") {
            aborted_prefill = true;
        } else {
            {
                std::lock_guard<std::mutex> lk(ring.mu);
                ring.busy = false;
                ring.active_turn_id = 0;
            }
            throw;
        }
    }
    engine.set_prefill_progress(nullptr, nullptr);

    auto prefill_t1 = Time::now();
    double prefill_s = std::max(1e-6, std::chrono::duration<double>(prefill_t1 - turn_t0).count());
    int prefilled = std::max(0, int(tokens.size()) - cached);
    tr.cached_tokens = cached;
    ring.publish_cache(turn, cached);
    events.cached = cached;
    events.input = int(tokens.size());
    tr.prefix_reuse_pct = tokens.empty() ? 0.0 : (100.0 * double(cached) / double(tokens.size()));
    tr.pp_tok_s = (prefilled > 0) ? (double(prefilled) / prefill_s) : 0.0;
    if (!aborted_prefill)
        tr.visual_tokens = mm.visual_tokens;
    tr.images_encoded = mm.images_encoded;
    tr.images_cached = mm.images_cached;
    tr.vit_ms = mm.vit_ms;
    tr.audio_embed_ms = mm.audio_embed_ms;
    observer_guard.progress(0, 0, engine.current_pos(), total_joules, 0);
    if (mm.images_encoded > 0 && mm.vit_ms > 0.0) {
        auto pw_after_mm = vit_pw.sample_active();
        double avg_w = 0.0;
        if (pw_before_mm.valid && pw_after_mm.valid)
            avg_w = 0.5 * (pw_before_mm.watts + pw_after_mm.watts);
        else if (pw_after_mm.valid)
            avg_w = pw_after_mm.watts;
        else if (pw_before_mm.valid)
            avg_w = pw_before_mm.watts;
        if (avg_w > 0.0) {
            tr.j_per_image = (avg_w * (mm.vit_ms / 1000.0)) / double(mm.images_encoded);
            tr.j_per_image_available = true;
        }
    }

    if (aborted_prefill) {
        if (events.enabled) {
            if (events.finish("failed", response) && !request.stream)
                reply(fd, "200 OK", response);
            return;
        }
        if (!detached)
            throw std::runtime_error("request interrupted");
        return;
    }

    decode(fd, detached, started, request, request_start, mm, observer_guard, total_joules);
}

} // namespace pdx::server
