// Members of Runtime. Layout indices are the signed-off P1R Tier B
// state_layout and scratch_layout in the checked PDX2 directory.
enum GemmaScratch {
    Hidden, NormBuffer, QKV, AttentionOutput, Queries, LayerKV, GateUp, GeGLU, Fwht, Diag,
    SplitK, SplitKV, Counts, DraftProbs, Logits, Sort, Fusion, Control
};
struct GemmaLayer {
    Group qkv, out, gu, down;
    const U16 *input, *post, *ff, *end, *scalar, *qn, *kn;
};
std::vector<GemmaLayer> gemma_layers;
gemma_attn::Cache gemma_cache{};
gemma_mm::Engine mm;
Group gemma_pre{}, gemma_post{}, gemma_draft_head{};
const U16 *gemma_table = nullptr, *gemma_final = nullptr, *gemma_draft_final = nullptr;
int gemma_pos = 0;

void init_gemma(const MappedPdxImage &image) {
    require(H == gemma::hidden && S.vocab_size == gemma::vocab && L == 48 && RING > 0 && RING <= 262144 &&
            scratchpad.size() == 18 && hybrid_state.size() == 5, "Gemma shape mismatch");
    for (size_t i = 0; i < hybrid_state.size(); ++i) {
        const auto &s = hybrid_state[i];
        record_arena_entry(("state_" + std::to_string(i)).c_str(), "HYBRID_STATE", "persistent", s.offset, s.bytes);
    }
    for (size_t i = 0; i < scratchpad.size(); ++i) {
        const auto &s = scratchpad[i];
        record_arena_entry(("scratch_" + std::to_string(i)).c_str(), "SCRATCHPAD", "reserved", s.offset, s.bytes);
    }
    gemma_cache = {hybrid<uint8_t>(0), hybrid<uint8_t>(1), hybrid<uint8_t>(2), hybrid<uint8_t>(3),
                   scratch<uint8_t>(LayerKV), scratch<float>(SplitKV), RING};
    v2_cursor = reinterpret_cast<Cursor *>(hybrid<float>(4) + H);
    v2_target_h = scratch<float>(Hidden);
    v2_hist_ptr = scratch<int>(Counts);
    v2_draft_probs_ptr = scratch<float>(DraftProbs, 0, 8ull * gemma::vocab * sizeof(float));
    v2_logit_buf_ptr = scratch<float>(Logits, 0, 9ull * gemma::vocab * sizeof(float));
    v2_sort_ws_ptr = scratch<char>(Sort);
    sort_size = sampling::sort_bytes(stream, S.vocab_size);
    require(sort_size <= scratchpad[Sort].bytes - 256, "Gemma sort workspace");
    v2_draft_h = scratch<float>(Fusion);
    v2_ids = scratch<int>(Control, 0, 1120 * 4);
    v2_top = scratch<int>(Control, 8192);
    v2_vote = scratch<Verdict>(Control, 8448);
    v2_draft_phys_ptr = scratch<int>(Control, 8704);
    v2_params_ptr = scratch<sampling::Params>(Control, 8960);
    v2_best_tiles_ptr = scratch<Best>(Control, 16384, sizeof(Best) * 4096);
    v2_bench_ids_ptr = scratch<int>(Control, 65536, 512 * 4);
    // Canary fences occupy otherwise unused bytes of the adjacent slices.
    gemma_canaries(true);

    size_t offset = 0;
    for (const auto &e : tensors) {
        by_name[e.name] = &e;
        if (e.rate)
            matrices[e.matrix].push_back(&e);
        if (e.kind == "transform") {
            float *dst = scratch<float>(Diag, offset, size_t(e.n) * 4);
            ops.expand_diagonal(image.data, base, e.offset, e.n, dst, stream);
            diagonals[e.name.substr(11)] = dst;
            offset += size_t(e.n) * 4;
        }
    }
    gemma_table = tensor<U16>("model.language_model.embed_tokens.weight");
    gemma_final = tensor<U16>("model.language_model.norm.weight");
    gemma_draft_final = tensor<U16>("assistant.model.norm.weight");
    gemma_pre = group({"assistant.pre_projection.weight"});
    gemma_post = group({"assistant.post_projection.weight"});
    gemma_draft_head = group({"assistant.model.embed_tokens.weight"});
    for (int i = 0; i < L + 4; ++i) {
        const bool draft = i >= L;
        const string p = (draft ? "assistant.model.layers." : "model.language_model.layers.") +
                         std::to_string(draft ? i - L : i) + ".";
        const string q = p + "self_attn.q_proj.weight", k = p + "self_attn.k_proj.weight";
        GemmaLayer l{};
        l.qkv = draft ? group({q}) : (attention_layer.at(i) ? group({q, k}) :
                                      group({q, k, p + "self_attn.v_proj.weight"}));
        l.out = group({p + "self_attn.o_proj.weight"});
        l.gu = group({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
        l.down = group({p + "mlp.down_proj.weight"});
        l.input = tensor<U16>(p + "input_layernorm.weight");
        l.post = tensor<U16>(p + "post_attention_layernorm.weight");
        l.ff = tensor<U16>(p + "pre_feedforward_layernorm.weight");
        l.end = tensor<U16>(p + "post_feedforward_layernorm.weight");
        l.scalar = tensor<U16>(p + "layer_scalar");
        l.qn = tensor<U16>(p + "self_attn.q_norm.weight");
        l.kn = draft ? gemma_layers.at(i == 51 ? 47 : 46).kn : tensor<U16>(p + "self_attn.k_norm.weight");
        gemma_layers.push_back(l);
    }
    configure_sampler(config);
}

void gemma_canaries(bool init) {
    // No spare byte between the 8 draft rows and 9 target rows. Check the
    // far edge of the sort slice, assistant and control tails, and diagonal pad.
    for (int i : {Diag, Sort, Fusion, Control}) {
        uint8_t *p = scratch<uint8_t>(i, scratchpad.at(i).bytes - 256, 256);
        if (init)
            CU(pdx::backend::memset_async(p, 0xa5, 256, stream));
        else {
            uint8_t buf[256];
            CU(pdx::backend::memcpy_d2h_async(buf, p, sizeof(buf), stream));
            CU(pdx::backend::stream_sync(stream));
            for (auto byte : buf)
                require(byte == 0xa5, "Gemma arena fence corruption");
        }
    }
}

void gemma_reset() {
    gemma_pos = 0;
    CU(pdx::backend::memset_async(hist(), 0, 4 * gemma::vocab, stream));
    CU(pdx::backend::memset_async(last(), 0, hybrid_state[4].bytes, stream));
    CU(pdx::backend::stream_sync(stream));
}

void gemma_project(Group g, int m, const float *in, float *out) {
    auto &p = g.p;
    size_t n = size_t(m) * p.blocks;
    p.x = scratch<int>(Fwht, 0, n * 128);
    p.dx = scratch<float>(Fwht, n * 128, n * 4);
    p.split = 1;
    p.workspace = nullptr;
#if defined(PDX_AMD) && defined(PARADOX_ARCH_STR)
    // Attention and projections execute sequentially on the same stream.
    // Reuse only the partial attention buffer. SplitK holds a live checkpoint.
    if (m == 1 && p.rows < 65536 && std::string_view(PARADOX_ARCH_STR) == "gfx1030") {
        const int tiles = (p.rows + 63) / 64;
        p.split = std::min(p.blocks, (4096 + tiles - 1) / tiles);
        if (p.split > 1)
            p.workspace = scratch<float>(SplitKV, 0, size_t(p.blocks) * p.rows * sizeof(float));
    }
#endif
    p.output = out;
    CU(ops.launch_projection(p, m, in, g.diag, stream));
}

void gemma_block(int i, float *x, int total, bool tentative, bool image) {
    const GemmaLayer &l = gemma_layers[i];
    const bool draft = i >= L;
    int width = draft ? 1024 : H, ff = l.gu.p.rows / 2, stride = l.qkv.p.rows;
    int qcols = l.out.p.blocks * 128;
    float *tmp = scratch<float>(NormBuffer), *qkv_buf = scratch<float>(QKV), *out = scratch<float>(AttentionOutput);
    float *gu = scratch<float>(GateUp), *down = scratch<float>(GeGLU);
    // For a large bidirectional image, preserve all packed projection outputs
    // in the gate/up slice until the last attention tile has consumed them.
    bool wide = total > 512;
    if (wide)
        qkv_buf = scratch<float>(GateUp, 0, size_t(total) * stride * 4);
    for (int start = 0; start < total; start += 512) {
        int m = std::min(512, total - start);
        float *raw = qkv_buf + start * stride;
        gemma::norm<<<m, 256, 0, stream>>>(x + start * width, l.input, tmp, width, false);
        gemma_project(l.qkv, m, tmp, raw);
        gemma_attn::prepare(gemma_cache, i, gemma_pos, m, start, raw, draft ? nullptr : raw + qcols,
                            draft || qcols == 8192 ? nullptr : raw + 6144, l.qn, l.kn, tentative, stream, stride);
    }
    for (int start = 0; start < total; start += 512) {
        int m = std::min(512, total - start);
        float *h = x + start * width;
        gemma_attn::attend(gemma_cache, i, gemma_pos, m, start, total, qkv_buf + start * stride,
                           l.kn, out, tentative, image, stream, stride, coexist.enabled,
                           draft || tentative ? gemma_attn::AttentionRole::DecodeVerify
                                              : gemma_attn::AttentionRole::Prefill);
        gemma_project(l.out, m, out, tmp);
        gemma::norm<<<m, 256, 0, stream>>>(tmp, l.post, h, width, true);
    }
    if (!draft && !tentative)
        gemma_attn::commit(gemma_cache, i, gemma_pos, total, stream);
    for (int start = 0; start < total; start += 512) {
        int m = std::min(512, total - start);
        float *h = x + start * width;
        gemma::norm<<<m, 256, 0, stream>>>(h, l.ff, tmp, width, false);
        gemma_project(l.gu, m, tmp, gu);
        gemma::geglu<<<dim3(ff / 256, m), 256, 0, stream>>>(gu, down, ff);
        gemma_project(l.down, m, down, tmp);
        gemma::norm<<<m, 256, 0, stream>>>(tmp, l.end, h, width, true, l.scalar);
    }
    if (coexist.enabled && !draft && ((i + 1) % (tentative ? 12 : 2) == 0))
        sync_slice(!tentative);
}

void gemma_target(int m, bool tentative, const float *soft = nullptr, bool image = false) {
    require(m >= 1 && m <= (tentative ? 9 : (soft ? 1120 : 512)) && gemma_pos <= RING - m,
            "invalid Gemma target span");
    if (soft)
        CU(pdx::backend::memcpy_d2d_async(target_h(), soft, size_t(m) * H * 4, stream));
    else
        gemma::embed<<<m, 256, 0, stream>>>(ids(), gemma_table, target_h());
    for (int i = 0; i < L; ++i)
        gemma_block(i, target_h(), m, tentative, image);
    gemma::norm<<<m, 256, 0, stream>>>(target_h(), gemma_final, target_h(), H, false);
}

void gemma_pref(const int *tokens, int m, int pos, const float *soft = nullptr, bool image = false) {
    require(pos == gemma_pos && m > 0 && m <= (soft ? 1120 : 512), "Gemma prefill position");
    for (int i = 0; i < m; ++i)
        require(unsigned(tokens[i]) < unsigned(gemma::vocab), "Gemma input token");
    upload(ids(), tokens, m);
    if (config.penalties())
        sampling::count(hist(), ids(), m, nullptr, stream);
    gemma_target(m, false, soft, image);
    gemma_pos += m;
    gemma::save_prefix<<<1, 256, 0, stream>>>(target_h() + (m - 1) * H, last(), cursor(), gemma_pos);
}

void gemma_head(const float *x, int m) {
    switch (m) {
#define GEMMA_HEAD(N) case N: gemma::tied_head<N><<<gemma::vocab / 4, 128, 0, stream>>>(gemma_table, x, logit_buffer()); break
    GEMMA_HEAD(1);
    GEMMA_HEAD(2);
    GEMMA_HEAD(3);
    GEMMA_HEAD(4);
    GEMMA_HEAD(5);
    GEMMA_HEAD(6);
    GEMMA_HEAD(7);
    GEMMA_HEAD(8);
    GEMMA_HEAD(9);
#undef GEMMA_HEAD
    default: throw std::runtime_error("Gemma head row count");
    }
}

// Both heads use the full vocabulary in canonical order. The assistant reads
// only the committed prefix. Its post-projection feeds the next fused input.
void gemma_draft(int j) {
    require(j >= 0 && j < 8, "Gemma draft row outside arena");
    float *fusion = draft_h(), *a = fusion + 2 * H;
    gemma::embed<<<1, 256, 0, stream>>>(ids() + j, gemma_table, fusion);
    if (!j)
        CU(pdx::backend::memcpy_d2d_async(fusion + H, last(), H * 4, stream));
    gemma_project(gemma_pre, 1, fusion, a);
    for (int i = L; i < L + 4; ++i)
        gemma_block(i, a, 1, false, false);
    gemma::norm<<<1, 256, 0, stream>>>(a, gemma_draft_final, a, 1024, false);
    gemma_project(gemma_post, 1, a, fusion + H);
    gemma_project(gemma_draft_head, 1, a, logit_buffer());
    constexpr int V = gemma::vocab;
    if (config.penalties())
        sampling::adjust(logit_buffer(), V, 1, nullptr, hist(), ids(), j, params(), stream);
    if (config.temperature > 0) {
        float *dist = draft_probs() + j * V;
        sampling::finalize_probs(logit_buffer(), dist, V, 1, nullptr, params(), sort_workspace(), sort_size,
                                 sampling::select_regime(config), stream, V);
        sampling::sample_from_probs(dist, V, nullptr, params(), &cursor()->pos, 1u, uint32_t(j),
                                    ids() + j + 1, draft_phys() + j, sort_workspace(), sort_size, stream);
    } else
        muse_argmax_from_logits(logit_buffer(), V, 1, true, ids(), j + 1);
}

void gemma_finish(int m, Verdict &v) {
    gemma_attn::accept(gemma_cache, gemma_pos, m, &vote()->count, stream);
    if (config.penalties())
        sampling::count(hist(), ids(), m, &vote()->count, stream);
    ops.finish_step(cursor(), vote(), target_h(), last(), ids(), H, stream);
    CU(pdx::backend::memcpy_d2h_async(&v, vote(), sizeof(v), stream));
    CU(pdx::backend::stream_sync(stream));
    require(v.count > 0 && v.count <= m, "invalid Gemma verdict");
    gemma_pos += v.count;
    d2h += sizeof(v);
}

void gemma_run_step(int k, Verdict &v) {
    validate_speculative_mode(k, false);
    require(gemma_pos < RING, "Gemma context exhausted");
    k = gemma_pos ? std::min(k, RING - gemma_pos - 1) : 0;
    int m = k + 1;
    constexpr int V = gemma::vocab;
    for (int j = 0; j < k; ++j)
        gemma_draft(j);
    gemma_target(m, true);
    gemma_head(target_h(), m);
    float *t = logit_buffer();
    if (config.penalties())
        sampling::adjust(t, V, m, nullptr, hist(), ids(), 0, params(), stream);
    if (config.temperature > 0) {
        sampling::finalize_probs(t, t, V, m, nullptr, params(), sort_workspace(), sort_size,
                                 sampling::select_regime(config), stream, V);
        if (k)
            sampling::verify_stochastic_n(ids(), draft_phys(), draft_probs(), V, t, V, k, nullptr,
                                          params(), &cursor()->pos, &vote()->count, vote()->ids, cursor(),
                                          sort_workspace(), sort_size, stream);
        else {
            sampling::sample_from_probs(t, V, nullptr, params(), &cursor()->pos, 0u, 0u,
                                        top(), nullptr, sort_workspace(), sort_size, stream);
            ops.verify(ids(), top(), 0, vote(), cursor(), stream);
        }
    } else {
        muse_argmax_from_logits(t, V, m, true, top(), 0);
        ops.verify(ids(), top(), k, vote(), cursor(), stream);
    }
    gemma_finish(m, v);
}

// The dedicated SplitK slice is unused by Gemma projections, so it
// can save an overwrite window. Global slots are append-only to RING.
static constexpr int gemma_backup_rows = 88;
void gemma_checkpoint(int pos, bool save) {
    require(pos >= 0 && pos <= RING && (!save || pos == gemma_pos), "invalid Gemma checkpoint");
    size_t offset = 0;
    auto copy = [&](void *live, size_t n) {
        void *buf = scratch<uint8_t>(SplitK, offset, n);
        CU(pdx::backend::memcpy_d2d_async(save ? buf : live, save ? live : buf, n, stream));
        offset += n;
    };
    copy(last(), hybrid_state[4].bytes);
    copy(hist(), size_t(gemma::vocab) * sizeof(int));
    constexpr int W = gemma_attn::kWindow, B = gemma_attn::kSwaBytes;
    const int start = pos % W, n = std::min(gemma_backup_rows, W - start);
    for (int i = 0; i < 40; ++i) {
        auto *ring = gemma_cache.swa + size_t(i) * W * B;
        copy(ring + start * B, n * B);
        if (n < gemma_backup_rows)
            copy(ring, (gemma_backup_rows - n) * B);
    }
    if (!save)
        gemma_pos = pos;
}
