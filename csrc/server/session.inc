namespace pdx::runtime {
void penalty_suite(Runtime &r, int argc, char **argv) {
    require(argc == 5, "penalty-suite TOKENS.i32 LENGTH");
    auto bytes = std::filesystem::file_size(argv[3]);
    require(bytes && bytes % 4 == 0 && bytes <= size_t(r.RING) * 4, "invalid prompt");
    Tokens prompt(bytes / 4);
    std::ifstream f(argv[3], std::ios::binary);
    require(bool(f.read(reinterpret_cast<char *>(prompt.data()), bytes)), "read prompt");
    for (int id : prompt)
        require(id >= 0 && id < vocab, "invalid prompt ID");
    int length = std::stoi(argv[4]), pos = prompt.size() - 1;
    std::vector<float> pres_list = r.use_replay ? std::vector<float>{0.6f} : std::vector<float>{0.f, 0.6f};
    for (float presence : pres_list) {
        sampling::Params p;
        p.presence = presence;
        r.configure_sampler(p);
        r.reset();
        fill(r, prompt, pos, true);
        r.upload(r.ids(), prompt.data() + pos, 1);
        Prefix prefix(r, pos);
        auto backup = r.count_staging(vocab * 4);
        PDX_CHECK(pdx::backend::memcpy_d2d_async(backup, r.hist(), vocab * 4, r.stream));
        for (int k : {0, 6}) {
            prefix.copy(false);
            PDX_CHECK(pdx::backend::memcpy_d2d_async(r.hist(), backup, vocab * 4, r.stream));
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
            generate(r, prompt, length, k, k != 0, true, true);
        }
    }
}
class ServingEngine final : public server::Engine {
    Runtime r;
    Tokens saved;
    Prefix checkpoint;
    bool valid = false;
    server::Options serve_opts;
    int draft_count = 0;
    int cached_prefix_len = 0;
    int cur_ring_pos = 0;
    server::PrefillProgressFn prefill_cb = nullptr;
    void *prefill_cb_ctx = nullptr;
    pdx::backend::GraphExec exec{};
    const Runtime::SegmentedGraph *seg_exec = nullptr;

  public:
    std::string_view model_id() const override { return r.model_id; }
    int max_context() const override { return r.RING; }
    std::string_view chat_template_family() const override { return r.chat_template_family; }
    int default_speculative_k() const override { return (!r.is_moe_qsa && r.H <= 2048) ? 4 : 6; }
    int current_pos() const override { return cur_ring_pos; }
    int cached_prefix() const override { return cached_prefix_len; }
    void set_prefill_progress(server::PrefillProgressFn fn, void *ctx) override {
        prefill_cb = fn;
        prefill_cb_ctx = ctx;
    }
    server::EngineInfo info() const override {
        server::EngineInfo inf;
        inf.backend = r.inventory.backend;
        inf.arch = r.inventory.compiled_arch;
        inf.device_bdf = r.inventory.pci_bdf;
        inf.model_id = r.model_id;
        inf.engram_mode = r.engram_mode.empty() ? "NONE" : r.engram_mode;
        inf.arena_bytes = r.arena_bytes;
        inf.weight_bytes = r.image_bytes;
        size_t hs_b = 0, sc_b = 0;
        for (const auto &s : r.hybrid_state)
            hs_b += s.bytes;
        for (const auto &s : r.scratchpad)
            sc_b += s.bytes;
        inf.state_bytes = hs_b;
        inf.scratch_bytes = sc_b;
        inf.vram_total_bytes = r.inventory.total_vram_bytes;
        inf.engram_bytes = (r.pdxe.active || r.pdxe.vram_active) ? uint64_t(r.pdxe.file_size) : 0;
        inf.max_ctx = r.RING;
        inf.default_spec_k = default_speculative_k();
        inf.device_ordinal = r.inventory.device_index;
        return inf;
    }

    explicit ServingEngine(const server::Options &opts)
        : r(opts.image, opts.profile, opts.vram_reserve_mib, {}, nullptr, opts.device, opts.pdxe, false, -1,
            pdx::parse_pdxe_residency(opts.pdxe_mode ? opts.pdxe_mode : "host")),
          checkpoint(r, 0), serve_opts(opts) {
        server::prefault(saved, r.RING);
        r.coexist.enabled = opts.coexist;
        r.coexist.prefill_chunk = opts.prefill_chunk ? opts.prefill_chunk : (opts.coexist ? Runtime::default_coexist_chunk : 512);
        r.coexist.yield_budget_ms = opts.yield_budget_ms;
        r.coexist.yield_us = opts.coexist_yield_us;
        r.coexist.poll_interrupt = true;
        if (r.is_moe_qsa) {
            if (opts.coexist)
                r.warmup_coexist();
            int warm_prompt[64]{};
            int pos = 0;
            for (int m : {64, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
                r.pref(warm_prompt, m, pos, true);
                pos += m;
            }
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
            for (float presence : {0.f, 0.6f, 1.5f})
                for (int k : {0, 6}) {
                    struct { float temp; int tk; float tp; } modes[] = {
                        {0.f, 0, 1.f},
                        {0.6f, 20, 0.95f},
                        {0.7f, 20, 0.80f},
                        {1.0f, 20, 0.95f},
                        {1.0f, 0, 1.0f},
                    };
                    for (auto m : modes) {
                        sampling::Params p;
                        p.presence = presence;
                        p.temperature = m.temp;
                        p.top_k = m.tk;
                        p.top_p = m.tp;
                        r.configure_sampler(p);
                        r.reset();
                        r.pref(warm_prompt, 1, 0, true);
                        r.upload(r.ids(), warm_prompt, 1);
                        Verdict wv{};
                        r.v2_run_step_eager_or_graphed(k, k != 0, true, wv);
                    }
                }
            r.reset();
            r.configure_sampler({});
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
        } else if (r.use_replay) {
            r.initialize_dispatch(false);
            if (opts.coexist)
                r.warmup_coexist();
        } else {
            if (opts.coexist)
                r.warmup_coexist();
            // HIP loads batch-specific code lazily. Touch every allowed prefix tail
            // before advertising readiness, including the 64-row serving tile.
            int warm_prompt[64]{};
            int pos = 0;
            for (int m : {64, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
                r.pref(warm_prompt, m, pos, true);
                pos += m;
            }
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
            // Fix graph geometry and warm all supported serving paths before readiness.
            for (float presence : {0.f, 0.6f})
                for (int k : {0, 6}) {
                    struct { float temp; int tk; float tp; } modes[] = {
                        {0.f, 0, 1.f},
                        {0.6f, 20, 0.95f},
                        {0.6f, 0, 0.90f},
                        {1.0f, 0, 1.0f},
                    };
                    for (auto m : modes) {
                        sampling::Params p;
                        p.presence = presence;
                        p.temperature = m.temp;
                        p.top_k = m.tk;
                        p.top_p = m.tp;
                        r.configure_sampler(p);
                        r.reset();
                        if (opts.coexist) {
                            const auto &sg = r.segmented_graph(k, k != 0, r.RING + KEY_SEG);
                            r.run_segmented(sg);
                        } else {
                            auto warm = r.graph(k, k != 0, r.RING + KEY_SEG);
                            PDX_CHECK(pdx::backend::graph_launch(warm, r.stream));
                            PDX_CHECK(pdx::backend::stream_sync(r.stream));
                        }
                    }
                }
        }
    }
    int begin(std::span<const int> prompt, int boundary, sampling::Params p, int k) override {
        int root = int(prompt.size()) - 1;
        require(root >= 0 && boundary >= 0 && boundary <= root, "invalid prefix checkpoint");
        r.configure_sampler(p);
        r.coexist.reset_metrics();
        int cached = 0;
        if (valid && int(saved.size()) <= boundary &&
            std::equal(saved.begin(), saved.end(), prompt.begin())) {
            checkpoint.copy(false);
            cached = saved.size();
        } else {
            valid = false;
            r.reset();
        }
        // Count from immutable token IDs so changing penalty settings across turns
        // never reuses a frequency table from a different decode.
        PDX_CHECK(pdx::backend::memset_async(r.hist(), 0, vocab * 4, r.stream));
        if (cached && p.penalties()) {
            auto staged = r.count_staging(4 * cached);
            r.upload(staged, prompt.data(), cached);
            sampling::count(r.hist(), staged, cached, nullptr, r.stream);
        }
        int pos = cached;
        int limit = serve_opts.prefill_chunk ? serve_opts.prefill_chunk
                                             : (serve_opts.coexist ? Runtime::default_coexist_chunk : 512);
        auto extend = [&](int end) {
            while (pos < end) {
                require(!server::interrupted(), "request interrupted");
                int m = chunk(end - pos, limit);
                if (!r.use_replay && !serve_opts.prefill_chunk && !serve_opts.coexist)
                    m = std::min(64, m);
                r.pref(prompt.data() + pos, m, pos, true);
                pos += m;
                cur_ring_pos = pos;
                if (prefill_cb)
                    prefill_cb(prefill_cb_ctx, pos, m, root);
                r.sync_slice(true, r.coexist.enabled);
            }
        };
        extend(boundary);
        checkpoint.position = pos;
        checkpoint.copy(true);
        valid = true;
        saved.assign(prompt.begin(), prompt.begin() + pos);
        cached_prefix_len = int(saved.size());
        extend(root);
        cur_ring_pos = root;
        if (!r.use_replay)
            r.fp32_state_pos = -1;
        r.upload(r.ids(), prompt.data() + root, 1);
        PDX_CHECK(pdx::backend::stream_sync(r.stream));
        if (r.is_moe_qsa || r.use_replay) {
            draft_count = k;
        } else {
            if (r.coexist.enabled) {
                seg_exec = &r.segmented_graph(k, k != 0, r.RING + KEY_SEG);
                exec = nullptr;
            } else {
                exec = r.graph(k, k != 0, r.RING + KEY_SEG);
                seg_exec = nullptr;
            }
        }
        r.h2d = r.d2h = 0;
        r.coexist.last_sync = Clock::now();
        return cached;
    }
    int next(int *ids) override {
        return next_with_drafts(ids, nullptr, nullptr, nullptr, false);
    }
    int next_with_drafts(int *ids, int *draft_ids, int *draft_count_out, size_t *step_h2d_out,
                         bool capture_drafts) override {
        const size_t h2d_before = r.h2d;
        if (draft_count_out)
            *draft_count_out = 0;
        if (r.is_moe_qsa) {
            Verdict v{};
            int cur_k = (r.host_prev1 < 0 && draft_count > 0) ? 0 : draft_count;
            r.v2_run_step_eager_or_graphed(cur_k, cur_k != 0, true, v);
            if (capture_drafts && draft_ids && cur_k > 0) {
                PDX_CHECK(pdx::backend::memcpy_d2h_async(draft_ids, r.ids() + 1, size_t(cur_k) * sizeof(int), r.stream));
                PDX_CHECK(pdx::backend::stream_sync(r.stream));
                if (draft_count_out)
                    *draft_count_out = cur_k;
            }
            if (r.coexist.enabled) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.coexist.last_sync).count();
                r.coexist.max_decode_slice_ms = std::max(r.coexist.max_decode_slice_ms, ms);
                r.coexist.max_slice_ms = std::max(r.coexist.max_slice_ms, ms);
            }
            r.coexist.last_sync = Clock::now();
            require(v.count >= 1 && v.count <= 9, "invalid serve verdict");
            std::copy_n(v.ids, v.count, ids);
            cur_ring_pos += v.count;
            if (step_h2d_out)
                *step_h2d_out = (r.h2d >= h2d_before) ? (r.h2d - h2d_before) : 0;
            return v.count;
        }
        if (r.use_replay) {
            if (!r.coexist.enabled && !draft_count && !r.config.penalties() && r.config.temperature == 0)
                PDX_CHECK(pdx::backend::graph_launch(r.fixed_greedy, r.stream));
            else
                r.step(draft_count, draft_count != 0, r.RING + KEY_SEG, r.coexist.enabled);
        } else {
            if (seg_exec)
                r.run_segmented(*seg_exec);
            else
                PDX_CHECK(pdx::backend::graph_launch(exec, r.stream));
        }
        Verdict v{};
        if (capture_drafts && draft_ids && draft_count > 0) {
            const char *id_p = reinterpret_cast<const char *>(r.ids());
            const char *vt_p = reinterpret_cast<const char *>(r.vote());
            const size_t span = (vt_p > id_p) ? (size_t(vt_p - id_p) + sizeof(Verdict)) : 0;
            if (span > 0 && span <= 4096) {
                alignas(16) unsigned char coalesced[4096];
                PDX_CHECK(pdx::backend::memcpy_d2h_async(coalesced, id_p, span, r.stream));
                PDX_CHECK(pdx::backend::stream_sync(r.stream));
                std::memcpy(&v, coalesced + size_t(vt_p - id_p), sizeof(Verdict));
                std::memcpy(draft_ids, coalesced + sizeof(int), size_t(draft_count) * sizeof(int));
                if (draft_count_out)
                    *draft_count_out = draft_count;
            } else {
                PDX_CHECK(pdx::backend::memcpy_d2h_async(&v, r.vote(), sizeof(v), r.stream));
                PDX_CHECK(pdx::backend::memcpy_d2h_async(draft_ids, r.ids() + 1, size_t(draft_count) * sizeof(int), r.stream));
                PDX_CHECK(pdx::backend::stream_sync(r.stream));
                if (draft_count_out)
                    *draft_count_out = draft_count;
            }
        } else {
            PDX_CHECK(pdx::backend::memcpy_d2h_async(&v, r.vote(), sizeof(v), r.stream));
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
        }
        if (r.coexist.enabled && (r.use_replay || !seg_exec)) {
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.coexist.last_sync).count();
            r.coexist.max_decode_slice_ms = std::max(r.coexist.max_decode_slice_ms, ms);
            r.coexist.max_slice_ms = std::max(r.coexist.max_slice_ms, ms);
        }
        r.coexist.last_sync = Clock::now();
        require(v.count >= 1 && v.count <= 9, "invalid serve verdict");
        std::copy_n(v.ids, v.count, ids);
        cur_ring_pos += v.count;
        if (step_h2d_out)
            *step_h2d_out = (r.h2d >= h2d_before) ? (r.h2d - h2d_before) : 0;
        return v.count;
    }
};
int serve_main(int argc, char **argv) {
    auto opts = server::options(argc, argv);
    if (MappedPdxImage::read_chat_template_family(opts.image) == "NONE") {
        require(!opts.pdxe && opts.default_spec_k <= 0 && !opts.render_chat_override,
                "decoder options on an encoder");
        MappedPdxImage image(opts.image, encoder::model_sha);
        DeviceInventory inv;
        validate_preflight(opts.profile, nullptr, inv, false, opts.device);
        require(inv.free_vram_bytes >= encoder::arena_bytes + (opts.vram_reserve_mib << 20),
                "insufficient encoder VRAM");
        server::EngineInfo info;
        info.encoder = true;
        info.backend = inv.backend;
        info.arch = inv.compiled_arch;
        info.device_bdf = inv.pci_bdf;
        info.device_ordinal = inv.device_index;
        info.model_id = image.meta.model_id;
        info.engram_mode = "NONE";
        info.arena_bytes = encoder::arena_bytes;
        info.weight_bytes = encoder::image_bytes;
        info.scratch_bytes = encoder::arena_bytes - encoder::image_bytes;
        info.vram_total_bytes = inv.total_vram_bytes;
        info.max_ctx = std::min(opts.context, encoder::max_tokens);
        info.default_spec_k = 0;
        encoder::Engine engine(image);
        struct Worker { encoder::Engine &engine; const server::Options &opts; } worker{engine, opts};
        server::serve_embeddings(server::listen_local(opts.port), opts, info, &worker,
            [](void *ctx, const server::EmbeddingRequest &r) {
                auto &w = *static_cast<Worker *>(ctx);
                return w.engine.serve_batch(r, w.opts);
            });
        return 0;
    }
    int fd = server::listen_local(opts.port);
    server::serve(fd, opts, [](const server::Options &o) -> server::Engine * { return new ServingEngine(o); });
    return 0;
}
} // namespace pdx::runtime
