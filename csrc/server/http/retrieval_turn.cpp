#include "handler.h"

namespace pdx::server {

// The source remains in the owning HTTP slot. Copy branches never pass
// through general chat/tool streaming or history.
View Handler::retrieval_source() const {
    retrieval::unique_keys(json, 0);
    if (events.enabled)
        return json.str(json.field(0, "input"));
    int m = json.field(0, "messages");
    demand(m >= 0 && json[m].type == '[' && m + 1 < json[m].end &&
           json[m + 1].end == json[m].end, "retrieval requires one user message");
    retrieval::unique_keys(json, m + 1);
    demand(json.str(json.field(m + 1, "role")) == "user", "expected retrieval user");
    return json.str(json.field(m + 1, "content"));
}

void Handler::copy_suffix(View id) {
    prompt = "\nCopy each complete matching record line verbatim, including every field, ID and punctuation. "
             "Return only the original lines in requested order, one per ID. The ID is ";
    prompt += id;
    prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    raw_tokens.clear();
    tokenizer.encode(prompt, raw_tokens);
}

void Handler::run_copies(int maximum, int shared, PrefillTapCtx &ctx, TurnObserverGuard &observer) {
    int base = int(tokens.size());
    int zero = tokens.back();
    bool first = true;
    engine.set_prefill_progress(&Handler::on_prefill_chunk, &ctx);
    struct ClearCallback {
        Engine &e;
        ~ClearCallback() { e.set_prefill_progress(nullptr, nullptr); }
    } clear{engine};
    for (int n = 0; n < lookup.count; ++n) {
        auto &item = lookup.items[n];
        if (item.status() != "unverified" || maximum == 0)
            continue;
        demand(!interrupted(), "request interrupted");
        copy_suffix(item.id);
        tokens.resize(base);
        if (lookup.pad_to_tokens)
            tokens.resize(lookup.pad_to_tokens - raw_tokens.size(), zero);
        tokens.insert(tokens.end(), raw_tokens.begin(), raw_tokens.end());
        // Last <|im_start|> closes the same semantic prefill segment as
        // ordinary chat. The final token remains the undecoded root.
        auto at = std::find(tokens.rbegin(), tokens.rend(), 248045);
        demand(at != tokens.rend(), "missing copy boundary");
        item.prompt_tokens = int(tokens.size());
        ctx.last_tp = Time::now();
        item.cached_tokens = engine.begin_copy(tokens, int(at.base() - tokens.begin()), shared, first);
        demand(item.cached_tokens == (first ? 0 : shared), "copy checkpoint lost");
        first = false;
        tr.prompt_tokens += item.prompt_tokens;
        tr.cached_tokens += item.cached_tokens;
        // One record only. Truncation never counts as a verified copy,
        // even if the final observed byte happens to complete the record.
        pending.clear();
        int limit = std::min({128, maximum, context - item.prompt_tokens});
        auto last = Time::now();
        for (int i = 0; i < limit; ++i) {
            demand(!interrupted(), "request interrupted");
            int ids[16];
            demand(engine.next(ids) == 1, "expected greedy copy");
            ++item.completion_tokens;
            --maximum;
            auto now = Time::now();
            auto ps = power.sample_active();
            if (ps.valid)
                *ctx.joules_acc += ps.watts * std::chrono::duration<double>(now - last).count();
            last = now;
            observer.progress(tr.completion_tokens + 1, tr.steps + 1, engine.current_pos(), *ctx.joules_acc, 0);
            bool eos = ids[0] == 248046 || ids[0] == 248044;
            View piece = eos ? View{} : tokenizer.piece(ids[0]);
            size_t nl = piece.find('\n');
            pending += piece.substr(0, nl);
            if (pending.size() > 8192)
                break;
            if (eos || nl != View::npos) {
                if (!eos && pending.ends_with('\r'))
                    pending.pop_back();
                lookup.verify(n, pending);
                break;
            }
        }
    }
}

void Handler::execute_retrieval(int fd, int index, uint64_t assigned, bool &started, ClientTag client, WireSurface surface) {
    auto field = [&](View key) { return json.field(0, key); };
    View source = retrieval_source();
    demand(field("model") < 0 || json.str(field("model")) == engine.model_id(), "unknown model");
    for (View key : {"previous_response_id", "instructions", "tools", "tool_choice", "stop", "stop_token_ids",
                     "response_format", "text"})
        demand(field(key) < 0 || json[field(key)].type == 'n', "unsupported option with retrieval");
    demand(json.number(field("temperature"), 0.f) == 0 && json.number(field("speculative_k"), 0) == 0 &&
           !json.boolean(field("enable_thinking"), false) &&
           !json.boolean(json.field(field("chat_template_kwargs"), "enable_thinking"), false),
           "retrieval requires greedy, non-thinking requests");
    int effort = field("reasoning_effort");
    if (effort < 0)
        effort = json.field(field("reasoning"), "effort");
    demand(effort < 0 || json.str(effort) == "none" || json.str(effort) == "off",
           "retrieval requires disabled reasoning");
    bool stream = json.boolean(field("stream"), false);
    bool include_usage = json.boolean(json.field(field("stream_options"), "include_usage"), false);
    int maximum = json.number(field(events.enabled ? "max_output_tokens" : "max_tokens"),
                              json.number(field("max_completion_tokens"), 4096));
    demand(maximum > 0, "expected positive retrieval token limit");
    lookup.parse(json, index, source);
    tokens.clear();
    int shared = 0;
    if (lookup.copy) {
        demand(chat_family == "qwen35" && source.size() <= max_input_bytes - 128,
               "copy retrieval requires Qwen3.5-9B and a bounded source");
        prompt = "<|im_start|>user\nRead this register. Retrieve only the IDs listed after the register.\n";
        prompt += source;
        prompt += "\nBatch 0";
        tokenizer.encode(prompt, tokens);
        demand(tokens.size() > 1 && tokens[0] == 248045 && tokenizer.piece(tokens.back()) == "0" &&
               std::none_of(tokens.begin() + 1, tokens.end(), [](int t) { return t >= 248044; }),
               "special tokens are forbidden in copy sources");
        // A digit terminates a Qwen BPE segment. No suffix merge can
        // change the immutable tokenized source or a padding digit.
        shared = int(tokens.size());
        if (shared >= 512)
            shared -= shared % 512;
        for (int n = 0; n < lookup.count; ++n) {
            copy_suffix(lookup.items[n].id);
            int full = int(tokens.size() + raw_tokens.size());
            demand(full < context && (!lookup.pad_to_tokens ||
                   (full <= lookup.pad_to_tokens && lookup.pad_to_tokens < context)),
                   "copy prompt exceeds requested length or context");
        }
    } else {
        tokenizer.encode(source, tokens);
    }
    if (events.enabled) {
        events.reset(fd, json, engine.model_id());
        events.store = false;
    }

    turn = assigned ? assigned : (turn + 1);
    tr = ParadoxEventRing::TurnReceipt{};
    tr.turn_id = turn;
    tr.client_tag = client;
    tr.wire_surface = surface;
    tr.queued_requests = ring.queued_requests.load(std::memory_order_relaxed);
    tr.prompt_tokens = lookup.copy ? 0 : int(tokens.size());
    tap_buf = R"({"type":"turn_start","turn_id":)";
    tap_buf += std::to_string(turn);
    tap_buf += R"(,"spec_k":0,"thinking":false,"retrieval":true})";
    tr.start_seq = ring.publish(tap_buf);
    TurnObserverGuard observer(ring, tr);
    {
        std::lock_guard<std::mutex> lk(ring.mu);
        ring.busy = true;
        ring.client_tag = client;
        ring.wire_surface = surface;
        ring.cached_tokens = 0;
        ring.active_turn_id = turn;
        ring.active_turn_start_seq = tr.start_seq;
    }
    double joules = 0;
    PrefillTapCtx ctx{this, turn, Time::now(), &joules};
    if (lookup.copy)
        run_copies(maximum, shared, ctx, observer);
    lookup.render(content, retrieval_metadata);
    if (!lookup.copy) {
        raw_tokens.clear();
        tokenizer.encode(content, raw_tokens);
        demand(int(raw_tokens.size()) <= maximum, "lookup answer exceeds token limit");
    }
    tr.prefix_reuse_pct = tr.prompt_tokens ? 100.0 * tr.cached_tokens / tr.prompt_tokens : 0.0;
    ring.publish_cache(turn, tr.cached_tokens);
    if (stream) {
        started = true;
        if (!send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"))
            return;
    }
    if (events.enabled) {
        events.input = tr.prompt_tokens;
        events.cached = tr.cached_tokens;
        events.generated = tr.completion_tokens;
        events.retrieval_metadata = retrieval_metadata;
        if (!events.begin() || !events.delta(false, content) || !events.finish("completed", response) ||
            (!stream && !reply(fd, "200 OK", response)))
            return;
    } else if (stream) {
        if (!event(fd, "role", "assistant") || !event(fd, "content", content) ||
            !event(fd, {}, {}, "stop", retrieval_metadata) ||
            (include_usage && !usage_event(fd, tr.prompt_tokens, tr.completion_tokens, tr.cached_tokens)) ||
            !send_all(fd, "data: [DONE]\n\n"))
            return;
    } else {
        envelope(response, false);
        response += R"("message":{"role":"assistant","content":)";
        quote(response, content);
        response += R"(,"reasoning_content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":)";
        response += std::to_string(tr.prompt_tokens);
        response += R"(,"completion_tokens":)";
        response += std::to_string(tr.completion_tokens);
        response += R"(,"total_tokens":)";
        response += std::to_string(tr.prompt_tokens + tr.completion_tokens);
        response += R"(,"prompt_tokens_details":{"cached_tokens":)";
        response += std::to_string(tr.cached_tokens);
        response += R"(},"completion_tokens_details":{"reasoning_tokens":0}},"retrieval":)";
        response += retrieval_metadata;
        response += '}';
        if (!reply(fd, "200 OK", response))
            return;
    }
    std::memcpy(tr.finish_reason, "stop", sizeof("stop"));
    observer.finish({}, engine.cached_prefix());
}

} // namespace pdx::server
