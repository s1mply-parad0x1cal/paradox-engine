#include "handler.h"
#include "observer_state.h"
#include "telemetry.h"
#include <poll.h>

namespace pdx::server {

void Handler::decode(int fd, bool detached, bool &started, const ChatRequest &request, Time::time_point request_start,
                     const MultimodalBeginStats &mm, TurnObserverGuard &observer_guard, double &total_joules) {
    const bool is_gemma = tokenizer.is_gemma4();
    const bool is_atem = chat_family == "muse_atem";
    const bool stream = request.stream;
    const bool has_tools = request.has_tools;
    const auto &tool_rules = request.tool_rules;
    const int maximum = request.maximum;
    const int cached = mm.cached_tokens;
    bool thinking = request.thinking;
    double ttft_ms = 0;
    auto before = traffic();
    if (stream && !events.enabled) {
        started = true;
        if (!send_all(fd, stream_header) || !event(fd, "role", "assistant"))
            return;
    }
    const bool emit_output = stream || events.enabled;
    content.clear();
    reasoning.clear();
    pending.clear();
    tool_capture.clear();
    std::vector<ParsedToolCall> parsed_tool_calls;
    bool in_tool_capture = false;
    GemmaOutput gemma(is_gemma && prompt.ends_with("<|channel>thought\n"));
    bool atem_in_header = is_atem;
    std::string atem_header;
    std::string atem_recipient;
    int generated = 0, steps = 0;
    bool stopped = false, disconnected = false, aborted = false;
    uint64_t pdxe_h2d_total = 0;

    auto drain_atem_capture = [&]() {
        if (tool_capture.empty())
            return;
        const size_t prev_n = parsed_tool_calls.size();
        if (parse_atem_tool_calls(tool_capture, atem_recipient, tool_rules, turn, parsed_tool_calls)) {
            for (size_t idx = prev_n; idx < parsed_tool_calls.size(); ++idx) {
                if (emit_output && !tool_call_event(fd, int(idx), parsed_tool_calls[idx])) {
                    disconnected = true;
                    break;
                }
            }
        } else {
            content += tool_capture;
            if (emit_output && !event(fd, "content", tool_capture))
                disconnected = true;
        }
        tool_capture.clear();
    };

    auto drain_tool_capture = [&](bool final_drain) {
        constexpr View open_tag = "<tool_call>";
        constexpr View close_tag = "</tool_call>";
        for (;;) {
            auto open_pos = tool_capture.find(open_tag);
            if (open_pos == std::string::npos)
                break;
            auto close_pos = tool_capture.find(close_tag, open_pos + open_tag.size());
            if (close_pos == std::string::npos)
                break;
            View inner(tool_capture.data() + open_pos + open_tag.size(),
                       close_pos - (open_pos + open_tag.size()));
            ParsedToolCall tc;
            if (parse_tool_call_block(inner, tool_rules, turn, int(parsed_tool_calls.size()), tc)) {
                int idx = int(parsed_tool_calls.size());
                parsed_tool_calls.push_back(std::move(tc));
                if (emit_output && !tool_call_event(fd, idx, parsed_tool_calls.back())) {
                    disconnected = true;
                    return;
                }
            }
            tool_capture.erase(0, close_pos + close_tag.size());
        }
        if (final_drain && !tool_capture.empty()) {
            if (parsed_tool_calls.empty()) {
                content += tool_capture;
                if (emit_output && !event(fd, "content", tool_capture))
                    disconnected = true;
            }
            tool_capture.clear();
        }
    };

    auto flush = [&](bool final) {
        constexpr View tc_open = "<tool_call>";
        size_t n = pending.size(), keep = 0;
        for (int i = 0; i < ns; ++i) {
            auto at = pending.find(stops[i]);
            if (at != View::npos) {
                stopped = true;
                n = std::min(n, at);
            }
            if (!final)
                for (size_t len = 1; len < stops[i].size() && len <= pending.size(); ++len)
                    if (View(pending).ends_with(stops[i].substr(0, len)))
                        keep = std::max(keep, len);
        }
        if (!final && !stopped && has_tools && !thinking && !in_tool_capture && !is_atem && !is_gemma) {
            for (size_t len = 1; len < tc_open.size() && len <= pending.size(); ++len)
                if (View(pending).ends_with(tc_open.substr(0, len)))
                    keep = std::max(keep, len);
            if (content.empty() && parsed_tool_calls.empty() && pending.size() <= 4 &&
                View(pending).find_first_not_of("\r\n") == View::npos)
                keep = std::max(keep, pending.size());
        }
        if (!stopped)
            n = std::min(n, pending.size() - keep);
        size_t pos = 0, valid = 0;
        while (pos < n) {
            unsigned c = (unsigned char)pending[pos];
            int width = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
            if (pos + width > n)
                break;
            size_t next = pos;
            try {
                codepoint(View(pending).substr(0, n), next);
            } catch (const std::exception &) {
                pending.replace(pos, 1, "\xef\xbf\xbd");
                n += 2;
                next = pos + 3;
            }
            pos = next;
            valid = next;
        }
        if ((stopped || final) && valid < n) {
            pending.replace(valid, n - valid, "\xef\xbf\xbd");
            valid += 3;
        }
        View piece(pending.data(), valid);
        if ((has_tools && !thinking && !is_atem && !is_gemma) || (is_atem && in_tool_capture)) {
            if (!in_tool_capture) {
                auto at = piece.find(tc_open);
                if (at != View::npos) {
                    View prefix = piece.substr(0, at);
                    if (!(content.empty() && prefix.find_first_not_of("\r\n") == View::npos) &&
                        !prefix.empty()) {
                        demand(content.size() + prefix.size() <= 4 * max_input_bytes, "response too large");
                        content += prefix;
                        if (emit_output && !event(fd, "content", prefix))
                            disconnected = true;
                    }
                    in_tool_capture = true;
                    tool_capture.append(piece.data() + at, piece.size() - at);
                    pending.erase(0, valid);
                    if (stopped)
                        pending.clear();
                    drain_tool_capture(final || stopped);
                    return;
                }
            } else {
                demand(tool_capture.size() + valid <= 4 * max_input_bytes, "response too large");
                tool_capture.append(piece.data(), valid);
                pending.erase(0, valid);
                if (stopped)
                    pending.clear();
                if (!is_atem)
                    drain_tool_capture(final || stopped);
                return;
            }
        }
        auto &dest = thinking ? reasoning : content;
        demand(dest.size() + valid <= 4 * max_input_bytes, "response too large");
        dest += piece;
        if (emit_output && valid && !event(fd, thinking ? "reasoning_content" : "content", piece))
            disconnected = true;
        pending.erase(0, valid);
        if (stopped)
            pending.clear();
    };

    auto decode_t0 = Time::now();
    auto step_prev_tp = decode_t0;
    double decode_joules = 0.0;
    auto last_pw_sample_tp = decode_t0;
    auto last_pw = power.sample_active();

    while (generated < maximum && !stopped && !disconnected && !quitting) {
        if (abort_requested()) {
            aborted = true;
            break;
        }
        if (!detached && fd >= 0 && (ready(fd, POLLRDHUP, 0) & (POLLERR | POLLHUP | POLLRDHUP))) {
            disconnected = true;
            break;
        }
        int ids[16]{};
        int draft_ids[16]{};
        int draft_n = 0;
        size_t step_h2d = 0;
        const bool want_drafts = (ring.active_observers.load(std::memory_order_relaxed) > 0);
        int n = engine.next_with_drafts(ids, draft_ids, &draft_n, &step_h2d, want_drafts);
        auto step_now = Time::now();
        if (!steps && n > 0) ttft_ms = std::chrono::duration<double, std::milli>(step_now - request_start).count();
        double step_dt = std::max(1e-6, std::chrono::duration<double>(step_now - step_prev_tp).count());
        step_prev_tp = step_now;
        if (std::chrono::duration<double>(step_now - last_pw_sample_tp).count() >= 0.05) {
            last_pw = power.sample_active();
            last_pw_sample_tp = step_now;
        }
        if (last_pw.valid) {
            decode_joules += last_pw.watts * step_dt;
            total_joules += last_pw.watts * step_dt;
        }
        pdxe_h2d_total += step_h2d;
        ++steps;
        int acc_drafts = std::max(0, std::min(15, n - 1));
        tr.k_hist[acc_drafts]++;

        // Collect committed step text for observer event without affecting main UTF-8 stream
        int step_committed = 0;
        step_text.clear();
        bool step_thinking = thinking;
        for (int i = 0; i < n && generated < maximum && !stopped && !disconnected; ++i) {
            int id = ids[i];
            ++generated;
            events.generated = generated;
            ++step_committed;
            if (is_gemma) {
                if (std::find(stop_ids.begin(), stop_ids.begin() + ni, id) != stop_ids.begin() + ni) {
                    flush(true);
                    stopped = true;
                    break;
                }
                ParsedToolCall tc;
                using Kind = GemmaOutput::Kind;
                auto kind = gemma.push(id, tokenizer.piece(id), turn, parsed_tool_calls.size(), tc);
                if (kind == Kind::Stop) {
                    flush(true);
                    stopped = true;
                } else if (kind == Kind::Tool) {
                    flush(true);
                    if (!has_tools)
                        stopped = true;
                    if (!stopped && !disconnected) {
                        int idx = int(parsed_tool_calls.size());
                        parsed_tool_calls.push_back(std::move(tc));
                        if (emit_output && !tool_call_event(fd, idx, parsed_tool_calls.back()))
                            disconnected = true;
                    }
                } else if (kind == Kind::Text || kind == Kind::Reasoning) {
                    const bool channel = kind == Kind::Reasoning;
                    if (thinking != channel)
                        flush(true);
                    if (stopped || disconnected)
                        break;
                    if (channel)
                        events.thought = ++reasoning_tokens;
                    step_thinking = thinking = channel;
                    pending += gemma.text;
                    step_text += gemma.text;
                    flush(false);
                }
                continue;
            }
            if (is_atem) {
                if (id == 200001 || id == 200008 ||
                    std::find(stop_ids.begin(), stop_ids.begin() + ni, id) != stop_ids.begin() + ni) {
                    flush(true);
                    if (in_tool_capture) {
                        drain_atem_capture();
                        in_tool_capture = false;
                    }
                    stopped = true;
                    break;
                }
                if (id == 200022) { // <|start|>
                    flush(true);
                    if (in_tool_capture) {
                        drain_atem_capture();
                        in_tool_capture = false;
                    }
                    atem_in_header = true;
                    atem_header.clear();
                    continue;
                }
                if (id == 200007) { // <|eom|>
                    flush(true);
                    if (in_tool_capture) {
                        drain_atem_capture();
                        in_tool_capture = false;
                    }
                    atem_in_header = true;
                    atem_header.clear();
                    continue;
                }
                if (atem_in_header) {
                    if (id == 200023) { // <|message|>
                        View hv = trim(atem_header);
                        if (hv.starts_with("assistant"))
                            hv = trim(hv.substr(9));
                        atem_recipient.clear();
                        if (hv == "thought") {
                            atem_recipient = "self";
                        } else if (hv.starts_with("to=")) {
                            atem_recipient = std::string(trim(hv.substr(3)));
                        }
                        if (atem_recipient == "self") {
                            thinking = true;
                            in_tool_capture = false;
                        } else if (atem_recipient.empty() || atem_recipient == "user") {
                            thinking = false;
                            in_tool_capture = false;
                        } else {
                            thinking = false;
                            in_tool_capture = true;
                            tool_capture.clear();
                        }
                        step_thinking = thinking;
                        atem_in_header = false;
                        atem_header.clear();
                    } else {
                        View hp = tokenizer.piece(id);
                        if (atem_header.size() + hp.size() <= 4096)
                            atem_header.append(hp.data(), hp.size());
                    }
                    continue;
                }
                View piece = tokenizer.piece(id);
                if (thinking)
                    events.thought = ++reasoning_tokens;
                pending += piece;
                if (!in_tool_capture)
                    step_text.append(piece.data(), piece.size());
                flush(false);
                continue;
            }
            if (id == 248044 || id == 248046 ||
                std::find(stop_ids.begin(), stop_ids.begin() + ni, id) != stop_ids.begin() + ni) {
                flush(true);
                stopped = true;
                break;
            }
            View piece = tokenizer.piece(id);
            if (piece == "<think>" || piece == "</think>") {
                flush(true);
                thinking = piece == "<think>";
                step_thinking = thinking;
            } else {
                if (thinking)
                    events.thought = ++reasoning_tokens;
                pending += piece;
                step_text.append(piece.data(), piece.size());
                flush(false);
            }
        }

        double inst_tps = double(std::max(1, step_committed)) / step_dt;
        double inst_jpt = last_pw.valid ? (last_pw.watts / std::max(1e-3, inst_tps)) : 0.0;

        // Build draft lookahead text (only when drafts were captured for active observers)
        draft_text.clear();
        for (int di = 0; di < draft_n && di < 15; ++di) {
            int did = draft_ids[di];
            if (did >= 0 && did < 248320 && did != 248044 && did != 248046 &&
                !(is_atem && (did == 200001 || did == 200007 || did == 200008 || did == 200022 || did == 200023))) {
                View dp = tokenizer.piece(did);
                if (dp != "<think>" && dp != "</think>")
                    draft_text.append(dp.data(), dp.size());
            }
        }

        // Emit compact decode_step event into pre-allocated ring (single lock acquisition)
        tap_buf.clear();
        tap_buf += "{\"type\":\"decode_step\",\"turn_id\":";
        tap_buf += std::to_string(turn);
        tap_buf += ",\"pos\":";
        tap_buf += std::to_string(engine.current_pos());
        tap_buf += ",\"accepted_count\":";
        tap_buf += std::to_string(acc_drafts);
        tap_buf += ",\"committed_count\":";
        tap_buf += std::to_string(step_committed);
        tap_buf += ",\"thinking\":";
        tap_buf += step_thinking ? "true" : "false";
        tap_buf += ",\"committed_ids\":[";
        for (int i = 0; i < step_committed; ++i) {
            if (i)
                tap_buf.push_back(',');
            tap_buf += std::to_string(ids[i]);
        }
        tap_buf += "],\"committed_text\":";
        json_append_escaped(tap_buf, step_text);
        tap_buf += ",\"drafted_ids\":[";
        for (int di = 0; di < draft_n; ++di) {
            if (di)
                tap_buf.push_back(',');
            tap_buf += std::to_string(draft_ids[di]);
        }
        tap_buf += "],\"drafted_text\":";
        json_append_escaped(tap_buf, draft_text);
        char numbuf[192];
        int nn = snprintf(numbuf, sizeof(numbuf),
                          ",\"inst_tok_s\":%.2f,\"inst_j_per_tok\":%.4f,\"power_w\":%.2f,"
                          "\"pstate\":%d,\"pdxe_h2d_bytes\":%zu}",
                          inst_tps, inst_jpt, last_pw.valid ? last_pw.watts : 0.0, last_pw.pstate, step_h2d);
        if (nn > 0)
            tap_buf.append(bounded_snprintf_view(numbuf, sizeof(numbuf), nn));
        {
            std::lock_guard<std::mutex> lk(ring.mu);
            ring.ring_pos = engine.current_pos();
            ring.cached_prefix = engine.cached_prefix();
            if (last_pw.valid)
                ring.last_watts = last_pw.watts;
            if (last_pw.pstate >= 0)
                ring.last_pstate = last_pw.pstate;
            ring.last_active_tp = step_now;
            ring.publish_locked(tap_buf);
        }
        ring.signal_observers();
        observer_guard.progress(generated, steps, engine.current_pos(), total_joules, pdxe_h2d_total);
    }

    if (!stopped && !disconnected && !aborted)
        flush(true);
    if (in_tool_capture && !disconnected && !aborted) {
        if (is_atem) {
            drain_atem_capture();
            in_tool_capture = false;
        } else {
            drain_tool_capture(true);
        }
    }
    const char *finish = aborted ? "aborted" : (!parsed_tool_calls.empty() ? "tool_calls" : (stopped ? "stop" : "length"));
    if (events.enabled && !disconnected && !quitting) {
        disconnected = !finish_response(fd, stream, aborted, stopped, parsed_tool_calls);
    } else if (!detached && !disconnected && !quitting && !aborted) {
        disconnected = !finish_chat(fd, request, finish, generated, cached, parsed_tool_calls);
    }

    auto decode_t1 = Time::now();
    if (!req_images.empty() && std::getenv("PDX_MM_TRACE"))
        std::fprintf(stderr, R"(PDX_MM {"image_decode_ms":%.6f,"vit_wall_ms":%.6f,"trunk_wall_ms":%.6f,"ttft_ms":%.6f,"decode_ms":%.6f,"request_wall_ms":%.6f})" "\n",
                     request.image_decode_ms, mm.vit_ms, mm.trunk_wall_ms, ttft_ms,
                     std::chrono::duration<double, std::milli>(decode_t1 - decode_t0).count(),
                     std::chrono::duration<double, std::milli>(decode_t1 - request_start).count());
    double decode_s = std::max(1e-6, std::chrono::duration<double>(decode_t1 - decode_t0).count());
    auto after = traffic();
    tr.completion_tokens = generated;
    tr.steps = steps;
    if (engine.adaptive_active())
        tr.spec_k = engine.last_adaptive_k();
    tr.ring_pos = engine.current_pos();
    tr.tg_tok_s = (generated > 0) ? (double(generated) / decode_s) : 0.0;
    tr.total_joules = total_joules;
    tr.j_per_tok = (generated > 0 && decode_joules > 0.0) ? (decode_joules / double(generated)) : 0.0;
    tr.pdxe_h2d_bytes = pdxe_h2d_total;
    tr.aborted = aborted || disconnected;
    tr.atem_to_self = !reasoning.empty();
    tr.tool_calls_count = int(parsed_tool_calls.size());
    if (!parsed_tool_calls.empty()) {
        size_t ln = std::min(parsed_tool_calls.back().name.size(), sizeof(tr.last_tool_name) - 1);
        for (size_t i = 0; i < ln; ++i) {
            char c = parsed_tool_calls.back().name[i];
            tr.last_tool_name[i] = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                           (c >= '0' && c <= '9') || c == '.' || c == '-' ? c : '_';
        }
        tr.last_tool_name[ln] = '\0';
    }
    std::strncpy(tr.finish_reason, finish, sizeof(tr.finish_reason) - 1);
    copy_preview(tr.content_preview, sizeof(tr.content_preview), content);
    copy_preview(tr.reasoning_preview, sizeof(tr.reasoning_preview), reasoning);

    tap_buf.clear();
    char rbuf[ParadoxEventRing::kSlotBytes];
    int rn = snprintf(
        rbuf, sizeof(rbuf),
        "{\"type\":\"turn_receipt\",\"turn_id\":%llu,\"prompt_tokens\":%d,\"cached_tokens\":%d,"
        "\"completion_tokens\":%d,\"steps\":%d,\"spec_k\":%d,\"ring_pos\":%d,"
        "\"pp_tok_s\":%.2f,\"tg_tok_s\":%.2f,\"total_joules\":%.4f,\"j_per_tok\":%.4f,"
        "\"prefix_reuse_pct\":%.2f,\"pdxe_h2d_bytes\":%llu,\"visual_tokens\":%d,"
        "\"images_encoded\":%d,\"images_cached\":%d,\"vit_ms\":%.3f,\"j_per_image\":%.4f,\"j_per_image_available\":%s,"
        "\"reasoning_effort\":\"%s\",\"atem_to_self\":%s,\"tool_calls_count\":%d,"
        "\"last_tool_name\":\"%s\",\"aborted\":%s,\"finish_reason\":\"%s\",",
        (unsigned long long)tr.turn_id, tr.prompt_tokens, tr.cached_tokens, tr.completion_tokens,
        tr.steps, tr.spec_k, tr.ring_pos, tr.pp_tok_s, tr.tg_tok_s, tr.total_joules, tr.j_per_tok,
        tr.prefix_reuse_pct, (unsigned long long)tr.pdxe_h2d_bytes, tr.visual_tokens,
        tr.images_encoded, tr.images_cached, tr.vit_ms, tr.j_per_image, tr.j_per_image_available ? "true" : "false",
        tr.reasoning_effort, tr.atem_to_self ? "true" : "false", tr.tool_calls_count,
        tr.last_tool_name, tr.aborted ? "true" : "false", tr.finish_reason);
    if (rn > 0) {
        tap_buf.append(bounded_snprintf_view(rbuf, sizeof(rbuf), rn));
        append_k_hist_json(tap_buf, tr, is_dflash_model);
        append_turn_media_json(tap_buf, tr);
        tap_buf.push_back('}');
    }
    observer_guard.finish(tap_buf, engine.cached_prefix());
    set_active_client(-1);
    clear_explicit_abort();

    if (const int *dh = engine.adaptive_depth_hist()) {
        fprintf(stderr,
                "{\"request\":%llu,\"prompt_tokens\":%zu,\"cached_tokens\":%d,\"prefilled_tokens\":%zu,"
                "\"completion_tokens\":%d,\"steps\":%d,\"tool_calls\":%zu,\"disconnect\":%s,\"timed_h2d\":%llu,"
                "\"timed_d2h\":%llu,\"malloc_calls\":%llu,\"spec_mode\":\"adaptive\",\"settled_k\":%d,"
                "\"adaptive_switches\":%d,\"depth_hist\":[%d,%d,%d,%d,%d,%d,%d,%d,%d]}\n",
                (unsigned long long)turn, tokens.size(), cached, tokens.size() - cached, generated, steps,
                parsed_tool_calls.size(), (disconnected || aborted) ? "true" : "false",
                (unsigned long long)(after.h2d - before.h2d), (unsigned long long)(after.d2h - before.d2h),
                (unsigned long long)after.allocations, engine.last_adaptive_k(), engine.adaptive_switches(),
                dh[0], dh[1], dh[2], dh[3], dh[4], dh[5], dh[6], dh[7], dh[8]);
    } else {
        fprintf(stderr,
                "{\"request\":%llu,\"prompt_tokens\":%zu,\"cached_tokens\":%d,\"prefilled_tokens\":%zu,"
                "\"completion_tokens\":%d,\"steps\":%d,\"tool_calls\":%zu,\"disconnect\":%s,\"timed_h2d\":%llu,"
                "\"timed_d2h\":%llu,\"malloc_calls\":%llu}\n",
                (unsigned long long)turn, tokens.size(), cached, tokens.size() - cached, generated, steps,
                parsed_tool_calls.size(), (disconnected || aborted) ? "true" : "false",
                (unsigned long long)(after.h2d - before.h2d), (unsigned long long)(after.d2h - before.d2h),
                (unsigned long long)after.allocations);
    }
}

} // namespace pdx::server
