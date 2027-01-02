namespace pdx::runtime {
void penalty_suite(Runtime &r, int argc, char **argv) {
    require(argc == 5, "penalty-suite TOKENS.i32 LENGTH");
    auto bytes = std::filesystem::file_size(argv[3]);
    require(bytes && bytes % 4 == 0 && bytes <= size_t(r.RING) * 4, "invalid prompt");
    Tokens prompt(bytes / 4);
    std::ifstream f(argv[3], std::ios::binary);
    require(bool(f.read(reinterpret_cast<char *>(prompt.data()), bytes)), "read prompt");
    const int eff_vocab = (r.S.vocab_size > 0) ? r.S.vocab_size : vocab;
    for (int id : prompt)
        require(id >= 0 && id < eff_vocab, "invalid prompt ID");
    int length = std::stoi(argv[4]), pos = prompt.size() - 1;
    std::vector<float> pres_list = r.use_replay ? std::vector<float>{0.6f} : std::vector<float>{0.f, 0.6f};
    for (float presence : pres_list) {
        sampling::Params p;
        p.presence = presence;
        r.configure_sampler(p);
        r.reset();
        fill(r, prompt, pos, true);
        r.upload(r.ids(), prompt.data() + pos, 1);
        r.host_last_tok = prompt[pos];
        if (r.is_muse_dflash)
            r.muse_df_ctx_synced = false;
        Prefix prefix(r, pos, true);
        auto backup = r.count_staging(size_t(eff_vocab) * 4);
        PDX_CHECK(pdx::backend::memcpy_d2d_async(backup, r.hist(), size_t(eff_vocab) * 4, r.stream));
        for (int k : {0, 6}) {
            prefix.copy(false);
            PDX_CHECK(pdx::backend::memcpy_d2d_async(r.hist(), backup, size_t(eff_vocab) * 4, r.stream));
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
            generate(r, prompt, length, k, k != 0, true, true);
        }
    }
}
class ServingEngine final : public server::Engine {
    struct CachedVisualSpan {
        int start_pos = 0;
        int n_tokens = 0;
        int grid_h = 0;
        int grid_w = 0;
        std::array<uint8_t, 32> key{};
    };
    Runtime r;
    Tokens saved;
    std::vector<CachedVisualSpan> saved_visuals;
    std::vector<CachedVisualSpan> req_keys_buf;
    std::vector<Runtime::VisualSpan> spans_buf;
    Prefix checkpoint;
    bool valid = false;
    bool copy_scope = false;
    server::Options serve_opts;
    AdaptiveSpecController adaptive_ctrl;
    int draft_count = 0;
    int cached_prefix_len = 0;
    int cur_ring_pos = 0;
    Tokens warm_prompt;
    int warm_boundary = 0, continuation = 0;

    // Text-only, unwrapped Qwen turns keep their KV rows in place. The
    // general checkpoint remains available for edits and other modes.
    void exact_state(bool save) {
        size_t offset = QwenTile::exact_mib * Runtime::MiB;
        auto transfer = [&](void *live, size_t n) {
            require(offset + n <= 140 * Runtime::MiB, "Qwen exact checkpoint extent");
            auto slot = r.scratch<uint8_t>(5, offset, n);
            PDX_CHECK(pdx::backend::memcpy_d2d_async(save ? slot : live, save ? live : slot, n, r.stream));
            offset += n;
        };
        transfer(r.hybrid<U16>(1), r.G * r.state_size * 2);
        transfer(r.hybrid<U16>(2), r.G * r.conv_size * 2);
        transfer(r.last(), r.H * sizeof(float));
        transfer(r.cursor(), 4096);
    }

    void save_continuation(int pos, int m) {
        const int n = QwenTile::floor(m);
        auto hidden = r.scratch<float>(5, QwenTile::hidden_mib * Runtime::MiB, r.H * sizeof(float));
        auto cursor = r.scratch<Cursor>(5, QwenTile::hidden_mib * Runtime::MiB + 16384, 4096);
        PDX_CHECK(pdx::backend::memcpy_d2d_async(hidden, r.target_h() + (n - 1) * r.H, r.H * sizeof(float), r.stream));
        PDX_CHECK(pdx::backend::memcpy_d2d_async(cursor, r.cursor(), 4096, r.stream));
        if (n < m)
            r.ops.advance(cursor, n - m, r.stream);
        continuation = pos + n;
    }

    void restore_continuation() {
        // The FP32 state planes are read directly by the resumed WY block.
        auto restore = [&](void *live, size_t offset, size_t n) {
            PDX_CHECK(pdx::backend::memcpy_d2d_async(live, r.scratch<uint8_t>(5, offset, n), n, r.stream));
        };
        restore(r.hybrid<U16>(2), QwenTile::conv_mib * Runtime::MiB, r.G * r.conv_size * 2);
        restore(r.last(), QwenTile::hidden_mib * Runtime::MiB, r.H * sizeof(float));
        restore(r.cursor(), QwenTile::hidden_mib * Runtime::MiB + 16384, 4096);
    }
    server::PrefillProgressFn prefill_cb = nullptr;
    void *prefill_cb_ctx = nullptr;
    pdx::backend::GraphExec exec{};
    const Runtime::SegmentedGraph *seg_exec = nullptr;

    std::array<uint8_t, 32> visual_cache_key(const server::MultimodalImageInput &im) const {
        pdx::Sha256 h;
        h.update(im.image_sha256, 32);
        if (r.is_gemma) {
            h.update(&im.visual_token_budget, sizeof(im.visual_token_budget));
            return h.finalize();
        }
        if (const uint8_t *hdr = r.vision_engine.header_sha256())
            h.update(hdr, 32);
        return h.finalize();
    }

  public:
    std::string_view model_id() const override { return r.model_id; }
    int max_context() const override { return r.context_limit(); }
    std::string_view chat_template_family() const override { return r.chat_template_family; }
    int default_speculative_k() const override { return r.is_muse_dflash || r.is_gemma ? 4 : ((!r.is_moe_qsa && r.H <= 2048) ? 4 : 6); }
    bool adaptive_active() const override { return r.is_moe_qsa && draft_count == -1; }
    int adaptive_switches() const override { return adaptive_active() ? adaptive_ctrl.switches : 0; }
    int last_adaptive_k() const override { return adaptive_active() ? adaptive_ctrl.settled_k() : draft_count; }
    const int *adaptive_depth_hist() const override { return adaptive_active() ? adaptive_ctrl.depth_hist.data() : nullptr; }
    int current_pos() const override { return cur_ring_pos; }
    int cached_prefix() const override { return cached_prefix_len; }
    bool has_vision() const override { return r.has_vision; }
    int vision_image_token_id() const override { return r.is_gemma ? 258880 : r.vision_engine.image_token_id(); }
    void compute_image_grid(int height, int width, int &n_tok, int &gh, int &gw) const override {
        r.vision_engine.compute_image_grid(height, width, n_tok, gh, gw);
    }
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
        inf.vision_enabled = r.has_vision;
        if (r.mm.active()) {
            inf.vision_local_arena = true;
            inf.vision_operator = "GEMMA4_UNIFIED_MM";
            inf.vision_device_bdf = r.inventory.pci_bdf;
            inf.vision_arena_bytes = r.mm.arena_bytes();
            inf.vision_role = "co_resident";
        } else if (r.has_vision) {
            inf.vision_local_arena = r.vision_engine.has_local_arena();
            inf.vision_offload = r.vision_engine.is_cross_device();
            inf.vision_operator = r.vision_engine.vision_operator();
            inf.vision_device_bdf = r.vision_engine.is_cross_device() ? r.vision_engine.device_bdf() : r.inventory.pci_bdf;
            inf.vision_arena_bytes = r.vision_engine.arena_bytes();
            inf.vision_worker_pid = r.vision_engine.is_cross_device() ? int(r.vision_engine.worker_pid()) : 0;
            inf.vision_role = r.vision_engine.is_cross_device() ? "offload_worker" : "co_resident";
        }
        inf.spec_mode = r.is_muse_dflash ? "MTP_DFLASH_16" : (serve_opts.spec_mode == 2 ? "MTP_ADAPTIVE" : "MTP");
        inf.chat_family = r.chat_template_family;
        inf.max_ctx = r.context_limit();
        inf.default_spec_k = default_speculative_k();
        inf.device_ordinal = r.inventory.device_index;
        return inf;
    }

    explicit ServingEngine(server::Options &opts)
        : r(opts.image, opts.profile, opts.vram_reserve_mib, {}, nullptr,
            opts.device_selector ? backend::resolve_device_selector(opts.device_selector) : opts.device,
            opts.pdxe, false, -1,
            pdx::parse_pdxe_residency(opts.pdxe_mode ? opts.pdxe_mode : "host"),
            opts.context_explicit ? opts.context : 0, opts.weight_cache_policy, opts.qsa_kpool_bf16,
            nullptr, opts.kv_quant_bits, opts.mtp_ring_tokens),
          checkpoint(r, 0), serve_opts(opts) {
        // Publish the device-tier default before creating the tokenizer, HTTP
        // handler and beacon. Explicit limits always take precedence.
        if (r.is_qwen9b && !opts.context_explicit)
            serve_opts.context = opts.context = r.context_limit();
        serve_opts.spec_mode = opts.spec_mode =
            pdx::resolve_serve_spec_mode(r.is_moe_qsa, opts.spec_mode, opts.default_spec_k);
        require(opts.spec_mode != 2 || pdx::supports_adaptive_spec_mode(r.is_moe_qsa, r.is_gemma),
                "--spec-mode adaptive requires Qwen4 QSA or Gemma");
        server::prefault(saved, r.RING);
        saved_visuals.reserve(16);
        req_keys_buf.reserve(16);
        if (opts.vision != nullptr)
            r.init_vision(opts.vision, opts.vision_device ? opts.vision_device : "same",
                          opts.allow_pdxv_dev_mismatch, opts.self_exe);
        if (r.has_vision && !r.is_gemma) {
            spans_buf.resize(4);
            const size_t max_vis_el =
                size_t(std::max(2048, r.vision_engine.meta().max_image_tokens)) * size_t(r.H);
            for (auto &sp : spans_buf) {
                server::prefault(sp.bf16, max_vis_el);
                sp.bf16.clear();
            }
        }
        r.spec_max_k = std::min(opts.spec_max_k, r.is_muse_dflash ? 15 : 8);
        r.spec_p_min = opts.spec_p_min;
        r.coexist.enabled = opts.coexist;
        r.coexist.prefill_chunk = opts.prefill_chunk ? opts.prefill_chunk : (opts.coexist ? Runtime::default_coexist_chunk : 512);
        r.coexist.yield_budget_ms = opts.yield_budget_ms;
        r.coexist.yield_us = opts.coexist_yield_us;
        r.coexist.poll_interrupt = true;
        if (r.is_gemma) {
            require(!opts.render_chat_override || string(opts.render_chat_override) == "auto" ||
                    string(opts.render_chat_override) == "gemma4_unified", "incompatible Gemma chat template");
            // HIP maps kernels on first use. Prime the sampler regimes, tied
            // head specializations and both media paths before readiness.
            int seed[64]{2};
            r.coexist.poll_interrupt = false;
            r.pref(seed, std::min(64, r.RING), 0, false);
            if (r.mm.active()) {
                uint8_t pixel[3]{};
                r.mm.image({1, 1, pixel, 3}, 70);
                const uint8_t wave[46] = {'R','I','F','F',38,0,0,0,'W','A','V','E',
                    'f','m','t',' ',16,0,0,0,1,0,1,0,128,62,0,0,0,125,0,0,2,0,16,0,
                    'd','a','t','a',2,0,0,0,0,0};
                r.mm.audio(wave, sizeof(wave));
            }
            for (int k=0; k<=8; ++k) {
                sampling::Params p{};
                p.presence = .6f;
                if (k == 1 || k == 3 || k == 4 || k == 8) {
                    p.temperature = 1;
                    p.top_k = k == 1 ? 0 : k == 3 ? 300 : 64;
                    p.top_p = p.top_k ? .95f : 1.f;
                }
                r.configure_sampler(p);
                r.reset();
                if (r.RING > 1)
                    r.pref(seed, 1, 0, false);
                r.upload(r.ids(), seed, 1);
                Verdict v{};
                r.gemma_run_step(k, v);
            }
            r.gemma_canaries(false);
            r.configure_sampler({});
            r.reset();
            r.coexist.poll_interrupt = true;
        } else if (r.is_muse_dflash) {
            if (opts.coexist)
                r.warmup_coexist();
            int warm_prompt[64]{};
            int warm_pos = 0;
            for (int wm : {64, 17, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
                r.pref(warm_prompt, wm, warm_pos, true);
                warm_pos += wm;
            }
            r.reset();
            if (r.has_vision && r.vision_engine.has_local_arena()) {
                std::vector<uint8_t> warm_rgb(256 * 256 * 3, 128);
                int wn = 0, wgh = 0, wgw = 0;
                r.vision_engine.encode_rgb_bf16_view_into(
                    {256, 256, warm_rgb.data(), warm_rgb.size()}, spans_buf[0].bf16, wn, &wgh, &wgw);
                spans_buf[0].bf16.clear();
            }
            for (int wm : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
                size_t l_off = r.muse_stage_off;
                float *full_l = r.muse_ws<float>(l_off, size_t(wm) * size_t(r.S.vocab_size));
                r.muse_logits_into(r.v2_target_h, wm, false, false, full_l, r.v2_top, 0, l_off, true);
                l_off = r.muse_stage_off;
                int hot_rows = r.head.p.section[0].rows;
                float *hot_l = r.muse_ws<float>(l_off, size_t(wm) * size_t(hot_rows));
                r.muse_logits_into(r.v2_target_h, wm, true, false, hot_l, r.v2_top, 0, l_off, false);
            }
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
            r.spec_p_min = 0.0f;
            for (float presence : {0.f, 0.6f})
                for (int k : {0, 1, 2, 3, 4}) {
                    struct { float temp; int tk; float tp; } modes[] = {
                        {0.f, 0, 1.f},
                        {0.6f, 20, 0.95f},
                        {0.6f, 0, 0.90f},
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
                        MuseVerdict mv{};
                        r.muse_run_step(k, k != 0, mv);
                    }
                }
            r.spec_p_min = opts.spec_p_min;
            r.reset();
            r.configure_sampler({});
            PDX_CHECK(pdx::backend::stream_sync(r.stream));
        } else if (r.is_moe_qsa) {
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
            if (opts.spec_mode == 2)
                r.v2_precapture_adaptive_graphs(r.spec_max_k, true);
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
        return begin_multimodal(prompt, boundary, {}, p, k).cached_tokens;
    }
    int begin_copy(std::span<const int> prompt, int boundary, int shared, bool first) override {
        require(r.is_qwen9b, "copy retrieval requires Qwen3.5-9B");
        require(shared > 0 && shared <= boundary, "invalid copy prefix");
        if (first)
            valid = false;
        return begin_impl(prompt, boundary, {}, {}, 0, shared).cached_tokens;
    }

    server::MultimodalBeginStats begin_multimodal(std::span<const int> prompt, int boundary,
                                                  std::span<const server::MultimodalImageInput> images,
                                                  sampling::Params p, int k) override {
        return begin_impl(prompt, boundary, images, p, k, 0);
    }
    server::MultimodalBeginStats begin_impl(std::span<const int> prompt, int boundary,
                                             std::span<const server::MultimodalImageInput> images,
                                             sampling::Params p, int k, int shared) {
        server::MultimodalBeginStats stats{};
        int root = int(prompt.size()) - 1;
        require(root >= 0 && boundary >= 0 && boundary <= root, "invalid prefix checkpoint");
        if (!images.empty())
            require(r.has_vision, "vision sidecar not loaded (--vision PATH.pdxv required)");
        r.configure_sampler(p);
        require(k != -1 || r.is_gemma || r.is_moe_qsa, "adaptive speculative mode requires Qwen4 QSA or Gemma");
        r.validate_speculative_mode(k == -1 ? (r.is_gemma ? 4 : r.spec_max_k) : k, k != 0);
        r.coexist.reset_metrics();

        req_keys_buf.clear();
        for (const auto &im : images) {
            if (!im.wav_data)
                stats.visual_tokens += im.n_tokens;
            req_keys_buf.push_back({im.span_start, im.n_tokens, im.grid_h, im.grid_w, visual_cache_key(im)});
        }

        auto visuals_prefix_match = [&](int cached_len) -> bool {
            size_t si = 0, ri = 0;
            while (si < saved_visuals.size() && saved_visuals[si].start_pos + saved_visuals[si].n_tokens <= cached_len) {
                if (ri >= req_keys_buf.size())
                    return false;
                const auto &sv = saved_visuals[si];
                const auto &rv = req_keys_buf[ri];
                if (sv.start_pos != rv.start_pos || sv.n_tokens != rv.n_tokens ||
                    sv.grid_h != rv.grid_h || sv.grid_w != rv.grid_w || sv.key != rv.key)
                    return false;
                ++si;
                ++ri;
            }
            if (si < saved_visuals.size())
                return false;
            if (ri < req_keys_buf.size() && req_keys_buf[ri].start_pos < cached_len)
                return false;
            return true;
        };

        auto mark_dirty = [&]() {
            valid = false;
            warm_prompt.clear();
            continuation = 0;
            saved.clear();
            saved_visuals.clear();
            cached_prefix_len = 0;
        };

        int limit = serve_opts.prefill_chunk ? serve_opts.prefill_chunk
                                            : (serve_opts.coexist ? Runtime::default_coexist_chunk : 512);
        if (!shared && !r.use_replay && !serve_opts.prefill_chunk && !serve_opts.coexist)
            limit = 64;
        const bool canonical = r.is_qwen9b && images.empty();
        CanonicalPrefill input(limit);
        int anchor = shared ? shared : (canonical ? input.checkpoint(boundary, serve_opts.coexist) : boundary);
        const bool warm = canonical && !shared && !r.use_replay && root > 0 && root + 16 < r.RING;
        const bool subtile = warm && limit == 512 && root - boundary < QwenTile::rows;
        bool exact = false, resume = false;
        int cached = 0;
        if (valid && copy_scope == bool(shared) && checkpoint.can_restore(cur_ring_pos) &&
            int(saved.size()) <= anchor &&
            std::equal(saved.begin(), saved.end(), prompt.begin()) &&
            visuals_prefix_match(int(saved.size()))) {
            if (warm && cur_ring_pos + 16 < r.RING && !warm_prompt.empty()) {
                exact = warm_boundary == boundary && warm_prompt.size() == prompt.size() &&
                        std::equal(warm_prompt.begin(), warm_prompt.end(), prompt.begin());
                resume = !exact && subtile && QwenTile::can_resume(continuation, boundary) &&
                         std::equal(warm_prompt.begin(), warm_prompt.begin() + continuation, prompt.begin());
            }
            if (exact) {
                exact_state(false);
                cached = root;
            } else if (resume) {
                restore_continuation();
                cached = continuation;
            } else {
                checkpoint.copy(false);
                cached = int(saved.size());
            }
        } else {
            mark_dirty();
            r.reset();
        }
        // Invalidate session checkpoint BEFORE any trunk or DFlash ring mutation.
        // It is only re-marked valid after BOTH trunk and DFlash commits complete cleanly.
        if (!exact)
            mark_dirty();
        copy_scope = bool(shared);
        // Count from immutable token IDs so changing penalty settings across turns
        // never reuses a frequency table from a different decode.
        const int eff_vocab = (r.S.vocab_size > 0) ? r.S.vocab_size : vocab;
        PDX_CHECK(pdx::backend::memset_async(r.hist(), 0, size_t(eff_vocab) * 4, r.stream));
        if (cached && p.penalties()) {
            auto staged = r.count_staging(4 * cached);
            r.upload(staged, prompt.data(), cached);
            sampling::count(r.hist(), staged, cached, nullptr, r.stream);
        }

        if (!r.is_gemma && spans_buf.size() < images.size())
            spans_buf.resize(images.size());
        auto vit_t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; !r.is_gemma && i < images.size(); ++i) {
            const auto &im = images[i];
            auto &sp = spans_buf[i];
            sp.start_pos = im.span_start;
            sp.n_tokens = im.n_tokens;
            sp.grid_h = im.grid_h;
            sp.grid_w = im.grid_w;
            sp.bf16.clear();
            if (im.span_start + im.n_tokens <= cached) {
                ++stats.images_cached;
            } else {
                int enc_n = 0, enc_gh = 0, enc_gw = 0;
                r.vision_engine.encode_rgb_bf16_view_into(
                    {im.raw_width, im.raw_height, im.rgb_data, im.rgb_bytes},
                    sp.bf16, enc_n, &enc_gh, &enc_gw);
                require(enc_n == im.n_tokens && enc_gh == im.grid_h && enc_gw == im.grid_w,
                        "visual grid mismatch after ViT encode");
                ++stats.images_encoded;
            }
        }
        if (stats.images_encoded > 0) {
            stats.vit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vit_t0).count();
        }

        auto trunk_start = Clock::now();
        int pos = cached;
        try {
        if (r.is_gemma) {
            // Each projection consumes the single device-side soft-token
            // buffer before the next media item can overwrite it.
            auto extend = [&](int end, const server::MultimodalImageInput *media = nullptr) {
                while (pos < end) {
                    require(!server::interrupted(), "request interrupted");
                    const int m = media ? media->n_tokens : std::min(end-pos,r.coexist.prefill_chunk);
                    r.gemma_pref(prompt.data()+pos, m, pos, media ? r.mm.output() : nullptr,
                                 media && !media->wav_data);
                    pos += m;
                    cur_ring_pos = pos;
                    r.sync_slice(true, r.coexist.enabled);
                    if (prefill_cb)
                        prefill_cb(prefill_cb_ctx, pos, m, root);
                }
            };
            for (const auto &im : images) {
                int end = im.span_start + im.n_tokens;
                require(im.n_tokens > 0 && end <= boundary, "invalid Gemma media span");
                if (end <= cached) {
                    if (!im.wav_data)
                        ++stats.images_cached;
                    continue;
                }
                require(pos <= im.span_start, "overlapping Gemma media");
                extend(im.span_start);
                if (im.wav_data) {
                    require(r.mm.audio(im.wav_data, im.wav_bytes) == im.n_tokens, "audio frame mismatch");
                    stats.audio_embed_ms += r.mm.last_ms();
                } else {
                    require(r.mm.image({im.raw_width, im.raw_height, im.rgb_data, im.rgb_bytes},
                                       im.visual_token_budget) == im.n_tokens, "image span mismatch");
                    stats.vit_ms += r.mm.last_ms();
                    ++stats.images_encoded;
                }
                extend(end, &im);
            }
            extend(boundary);
            checkpoint.position = pos;
            checkpoint.copy(true);
            saved.assign(prompt.begin(), prompt.begin()+pos);
            saved_visuals = req_keys_buf;
            cached_prefix_len = pos;
            extend(root);
            valid = true;
            stats.trunk_wall_ms = pdx::vision::VisionTrace::since(trunk_start);
        } else if (exact) {
            // Decode still consumes the root and uses this request's sampler.
            require(pos == root, "Qwen exact checkpoint mismatch");
        } else if (images.empty()) {
            auto submit = [&](int m) {
                require(!server::interrupted(), "request interrupted");
                const bool capture = subtile && m >= QwenTile::rows && pos + m == boundary && boundary != anchor;
                r.pref(prompt.data() + pos, m, pos, true, {resume, capture});
                resume = false;
                if (capture)
                    save_continuation(pos, m);
                pos += m;
                cur_ring_pos = pos;
                if (prefill_cb)
                    prefill_cb(prefill_cb_ctx, pos, m, root);
                r.sync_slice(true, r.coexist.enabled);
            };
            auto extend = [&](int end) {
                if (canonical) {
                    input.append(end - pos, submit);
                    input.flush(submit);
                } else {
                    while (pos < end)
                        submit(chunk(end - pos, limit));
                }
            };
            // Finish an interrupted tile before any full 512-row launches.
            // When resuming beyond the anchor its original snapshot must
            // remain intact. Never overwrite it with later state.
            if (resume && pos < anchor)
                submit(QwenTile::end(pos) - pos);
            if (pos <= anchor) {
                extend(anchor);
                checkpoint.position = pos;
                if (!shared || cached != anchor)
                    checkpoint.copy(true);
            }
            if (shared)
                r.fp32_state_pos = -1;
            saved.assign(prompt.begin(), prompt.begin() + anchor);
            saved_visuals.clear();
            cached_prefix_len = int(saved.size());
            valid = true;
            extend(boundary);
            extend(root);
            if (warm) {
                exact_state(true);
                warm_prompt.assign(prompt.begin(), prompt.end());
                warm_boundary = boundary;
            }
        } else {
            std::span<const Runtime::VisualSpan> active_spans(spans_buf.data(), images.size());
            r.prefill_multimodal_range(prompt.data(), pos, boundary, root, active_spans, true, prefill_cb, prefill_cb_ctx, true);
            pos = boundary;
            cur_ring_pos = pos;
            checkpoint.position = pos;
            checkpoint.copy(true);
            saved.assign(prompt.begin(), prompt.begin() + pos);
            saved_visuals.clear();
            for (const auto &rk : req_keys_buf) {
                if (rk.start_pos + rk.n_tokens <= pos)
                    saved_visuals.push_back(rk);
            }
            cached_prefix_len = int(saved.size());
            valid = true;
            r.prefill_multimodal_range(prompt.data(), pos, root, root, active_spans, true, prefill_cb, prefill_cb_ctx, true);
        }
        } catch (...) {
            mark_dirty();
            if (r.is_muse_dflash)
                r.muse_df_ctx_synced = false;
            throw;
        }
        cur_ring_pos = root;
        if (!r.use_replay)
            r.fp32_state_pos = -1;
        r.upload(r.ids(), prompt.data() + root, 1);
        r.host_last_tok = prompt[root];
        if (r.is_muse_dflash)
            r.muse_df_ctx_synced = false;
        PDX_CHECK(pdx::backend::stream_sync(r.stream));
        if (r.is_moe_qsa || r.is_muse_dflash || r.use_replay || r.is_gemma) {
            draft_count = k;
            if (r.is_moe_qsa && k == -1)
                adaptive_ctrl.reset(r.spec_max_k);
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
        if (!r.is_gemma && !images.empty() && r.vision_engine.trace.enabled) {
            stats.trunk_wall_ms = pdx::vision::VisionTrace::since(trunk_start);
            r.vision_engine.trace.upload_end();
        }
        stats.cached_tokens = cached;
        return stats;
    }
    int next(int *ids) override {
        return next_with_drafts(ids, nullptr, nullptr, nullptr, false);
    }
    int next_with_drafts(int *ids, int *draft_ids, int *draft_count_out, size_t *step_h2d_out,
                         bool capture_drafts) override {
        const size_t h2d_before = r.h2d;
        if (draft_count_out)
            *draft_count_out = 0;
        if (r.is_gemma) {
            Verdict v{};
            try {
                r.gemma_run_step(draft_count == -1 ? gemma::cursor_depth(r.gemma_pos) : draft_count, v);
            } catch (...) {
                valid = false;
                cached_prefix_len = 0;
                throw;
            }
            cur_ring_pos = r.gemma_pos;
            std::copy_n(v.ids, v.count, ids);
            if (step_h2d_out)
                *step_h2d_out = r.h2d - h2d_before;
            return v.count;
        }
        if (r.is_muse_dflash) {
            MuseVerdict mv{};
            try {
                r.muse_run_step(draft_count, draft_count != 0, mv);
            } catch (...) {
                valid = false;
                saved.clear();
                saved_visuals.clear();
                cached_prefix_len = 0;
                r.muse_df_ctx_synced = false;
                throw;
            }
            const int actual_k = r.muse_last_draft_k;
            if (capture_drafts && draft_ids && actual_k > 0) {
                PDX_CHECK(pdx::backend::memcpy_d2h_async(draft_ids, r.ids() + 1, size_t(actual_k) * sizeof(int), r.stream));
                PDX_CHECK(pdx::backend::stream_sync(r.stream));
                if (draft_count_out)
                    *draft_count_out = actual_k;
            }
            if (r.coexist.enabled) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.coexist.last_sync).count();
                r.coexist.max_decode_slice_ms = std::max(r.coexist.max_decode_slice_ms, ms);
                r.coexist.max_slice_ms = std::max(r.coexist.max_slice_ms, ms);
            }
            r.coexist.last_sync = Clock::now();
            require(mv.count >= 1 && mv.count <= 16, "invalid muse serve verdict");
            std::copy_n(mv.ids, mv.count, ids);
            cur_ring_pos += mv.count;
            if (step_h2d_out)
                *step_h2d_out = (r.h2d >= h2d_before) ? (r.h2d - h2d_before) : 0;
            return mv.count;
        }
        if (r.is_moe_qsa) {
            Verdict v{};
            const bool is_adap = (draft_count == -1);
            const int req_k = is_adap ? adaptive_ctrl.current_k() : draft_count;
            const int cur_k = (r.host_prev1 < 0 && req_k > 0) ? 0 : req_k;
            const bool keep_mtp_live = (is_adap && r.spec_max_k > 0) || (req_k > 0);
            double step_sec = 0.0;
            r.v2_run_step_eager_or_graphed(cur_k, cur_k != 0, true, v, is_adap ? &step_sec : nullptr, keep_mtp_live);
            if (is_adap && cur_k == req_k)
                adaptive_ctrl.observe_and_select(cur_k, v.count, step_sec);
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
    const auto family = MappedPdxImage::read_chat_template_family(opts.image);
    require(!opts.gemma_depth_option || family == "gemma4_unified", "--spec-depth requires Gemma");
    require(opts.spec_mode != 2 || family == "qwen4" || family == "gemma4_unified",
            "--spec-mode adaptive requires Qwen4 QSA or Gemma");
    if (family == "gemma4_unified") {
        if (!opts.context_explicit)
            opts.context = 262144;
    }
    if (family == "NONE")
        return encoder::serve(opts);
    int fd = server::listen_local(opts.port);
    server::serve(fd, opts, [](server::Options &o) -> server::Engine * { return new ServingEngine(o); });
    return 0;
}
} // namespace pdx::runtime
