// Included inside struct pdx::runtime::Runtime in csrc/runtime/runner.cu

struct MuseTrunkLayer {
    bool is_swa = true;
    const U16 *in_norm = nullptr;
    const U16 *post_attn_norm = nullptr;
    const U16 *pre_ffn_norm = nullptr;
    const U16 *post_ffn_norm = nullptr;
    Group attn_in{}, attn_out{}, mlp_gu{}, mlp_dn{};
};

struct MuseDFlashLayer {
    const U16 *in_norm = nullptr;
    const U16 *ff_norm = nullptr;
    const U16 *qn = nullptr;
    const U16 *kn = nullptr;
    Group kv{}, qkv{}, out{}, gu{}, dn{};
};

std::vector<MuseTrunkLayer> muse_layers;
std::vector<MuseDFlashLayer> muse_df_layers;
Group muse_df_enc_fc{};
const U16 *muse_df_enc_norm = nullptr;
const U16 *muse_df_final_norm = nullptr;

std::vector<muse::MuseAttnState> muse_attn_host;
std::vector<muse::MuseDFlashState> muse_df_host;
muse::MuseAttnState *muse_attn_dev = nullptr;

muse::MuseKvRow2 *muse_tent_k = nullptr; // [52 * 16]
muse::MuseKvRow2 *muse_tent_v = nullptr; // [52 * 16]
muse::MuseKvRow2 *muse_pref_k = nullptr; // [64]
muse::MuseKvRow2 *muse_pref_v = nullptr; // [64]
U16 *muse_taps_bf16 = nullptr;          // [64 * 5 * 6656]

int *muse_eff_k_ptr = nullptr;
int *muse_count_staging_ptr = nullptr;
int muse_last_draft_k = 0;
MuseVerdict *muse_vote_ptr = nullptr;
bool muse_df_ctx_synced = false;
int muse_tap_slots[8]{};
int muse_num_taps = 0;

// Host-only, CLI replay diagnostics. These are never set by the serving path.
struct MuseAudit {
    static constexpr int rows = 104;
    bool legacy_splits = false;
    bool serial_k = false;
    int pos = 0;
    float *raw = nullptr;
    float *ctx = nullptr;
    U16 *res = nullptr;
    float *scores = nullptr;
};
MuseAudit *muse_audit = nullptr;

size_t muse_tail_cap = 0;
size_t muse_stage_off = 0;
size_t muse_ckpt_off = 0;
size_t muse_ckpt_bytes = 0;
size_t muse_stage_end = 0;
size_t muse_tail_base_off = 0;

size_t muse_global_kv_bytes = 0;
size_t muse_swa_kv_bytes = 0;
size_t muse_df_kv_bytes = 0;

void init_muse(const MappedPdxImage &image) {
    is_muse_dflash = true;
    muse_df_ctx_synced = false;
    require((L == 52 || L == 2) && H == muse::kHidden && S.vocab_size == muse::kVocab, "unexpected Muse shape");
    require(S.dflash_layers == muse::kDflashLayers && S.dflash_block_size == muse::kDflashBlockSize,
            "unexpected DFlash shape");
    muse_num_taps = S.dflash_tap_count;
    require(muse_num_taps == 5, "expected 5 DFlash residual taps");
    for (int i = 0; i < muse_num_taps; ++i)
        muse_tap_slots[i] = S.dflash_taps[i];

    require(hybrid_state.at(0).offset == image.meta.file_bytes &&
                scratchpad.at(0).offset == hybrid_state.at(0).offset + hybrid_state.at(0).bytes,
            "Muse zero-init slabs must form contiguous tail");
    muse_tail_base_off = hybrid_state.at(0).offset;
    muse_tail_cap = arena_bytes - muse_tail_base_off;

    size_t tail_at = 0;
    auto tail_alloc_named = [&](const char *name, const char *slab, size_t bytes, size_t align = 256) -> uint8_t * {
        tail_at = (tail_at + align - 1) & ~(align - 1);
        require(tail_at + bytes <= muse_tail_cap, "Muse static tail overflow");
        const size_t abs_off = muse_tail_base_off + tail_at;
        record_arena_entry(name, slab, "persistent", abs_off, bytes, align);
        uint8_t *p = base + abs_off;
        tail_at += bytes;
        return p;
    };
    const size_t diag_start_off = muse_tail_base_off + tail_at;
    for (const auto &e : tensors) {
        by_name[e.name] = &e;
        if (e.rate)
            matrices[e.matrix].push_back(&e);
        if (e.kind == "transform") {
            tail_at = (tail_at + 255ull) & ~255ull;
            require(tail_at + size_t(e.n) * 4 <= muse_tail_cap, "Muse static tail overflow");
            float *dst = reinterpret_cast<float *>(base + muse_tail_base_off + tail_at);
            tail_at += size_t(e.n) * 4;
            ops.expand_diagonal(image.data, base, e.offset, e.n, dst, stream);
            diagonals[e.name.substr(11)] = dst;
        }
    }
    if (muse_tail_base_off + tail_at > diag_start_off)
        record_arena_entry("muse_fwht_diagonals", "HYBRID_STATE", "persistent",
                           diag_start_off, (muse_tail_base_off + tail_at) - diag_start_off, 256);

    const string main = "model.language_model.";
    muse_layers.clear();
    muse_layers.reserve(L);
    for (int l = 0; l < L; ++l) {
        MuseTrunkLayer ml;
        ml.is_swa = !attention_layer.at(l);
        string p = main + "layers." + std::to_string(l) + ".";
        ml.in_norm = tensor<U16>(p + "input_layernorm.weight");
        ml.post_attn_norm = tensor<U16>(p + "post_attention_layernorm.weight");
        ml.pre_ffn_norm = tensor<U16>(p + "pre_feedforward_layernorm.weight");
        ml.post_ffn_norm = tensor<U16>(p + "post_feedforward_layernorm.weight");
        ml.attn_in = group({p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight",
                            p + "self_attn.q_proj.weight", p + "self_attn.gate_proj.weight"});
        ml.attn_out = group({p + "self_attn.o_proj.weight"});
        ml.mlp_gu = group({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
        ml.mlp_dn = group({p + "mlp.down_proj.weight"});
        muse_layers.push_back(ml);
    }

    muse_df_enc_fc = group({"dflash.encoder.fc.weight"});
    muse_df_enc_norm = tensor<U16>("dflash.encoder.output_norm_enc.weight");
    muse_df_final_norm = tensor<U16>("dflash.norm.weight");
    muse_df_layers.clear();
    muse_df_layers.reserve(muse::kDflashLayers);
    for (int il = 0; il < muse::kDflashLayers; ++il) {
        MuseDFlashLayer dl;
        string p = "dflash.layers." + std::to_string(il) + ".";
        dl.in_norm = tensor<U16>(p + "input_layernorm.weight");
        dl.ff_norm = tensor<U16>(p + "post_attention_layernorm.weight");
        dl.qn = tensor<U16>(p + "self_attn.q_norm.weight");
        dl.kn = tensor<U16>(p + "self_attn.k_norm.weight");
        dl.kv = group({p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
        dl.qkv = group({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                        p + "self_attn.v_proj.weight"});
        dl.out = group({p + "self_attn.o_proj.weight"});
        dl.gu = group({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
        dl.dn = group({p + "mlp.down_proj.weight"});
        muse_df_layers.push_back(dl);
    }

    embed = group({main + "embed_tokens.weight"});
    head = group({"lm_head.weight"});
    emap = tensor<int>("@map/" + main + "embed_tokens.weight");
    omap = tensor<int>("@map/lm_head.weight");
    final_norm = tensor<U16>(main + "norm.weight");

    // 1. Trunk KV rings (13 Global 64K + 39 SWA 2048) & DFlash KV rings (5 x 2048)
    muse_attn_host.resize(L);
    const size_t rings_start_off = muse_tail_base_off + ((tail_at + 255ull) & ~255ull);
    size_t global_kv_bytes = 0, swa_kv_bytes = 0;
    size_t global_start_off = 0, swa_start_off = 0;
    for (int l = 0; l < L; ++l) {
        int cap = muse_layers[l].is_swa ? muse::kSwaWindow : RING;
        muse_attn_host[l].is_swa = muse_layers[l].is_swa;
        muse_attn_host[l].ring_cap = cap;
        const size_t row_ring_b = size_t(cap) * sizeof(muse::MuseKvRow2);
        const size_t layer_start = muse_tail_base_off + ((tail_at + 255ull) & ~255ull);
        tail_at = (tail_at + 255ull) & ~255ull;
        require(tail_at + row_ring_b <= muse_tail_cap, "Muse static tail overflow");
        muse_attn_host[l].kv_ring_k = reinterpret_cast<muse::MuseKvRow2 *>(base + muse_tail_base_off + tail_at);
        tail_at += row_ring_b;
        tail_at = (tail_at + 255ull) & ~255ull;
        require(tail_at + row_ring_b <= muse_tail_cap, "Muse static tail overflow");
        muse_attn_host[l].kv_ring_v = reinterpret_cast<muse::MuseKvRow2 *>(base + muse_tail_base_off + tail_at);
        tail_at += row_ring_b;
        const size_t layer_bytes = (muse_tail_base_off + tail_at) - layer_start;
        if (muse_layers[l].is_swa) {
            if (!swa_start_off) swa_start_off = layer_start;
            swa_kv_bytes += 2 * row_ring_b;
        } else {
            if (!global_start_off) global_start_off = layer_start;
            global_kv_bytes += 2 * row_ring_b;
        }
        (void)layer_bytes;
    }
    record_arena_entry("trunk_kv_rings_all", "HYBRID_STATE", "persistent",
                       rings_start_off, (muse_tail_base_off + tail_at) - rings_start_off, 256);
    muse_df_host.resize(muse::kDflashLayers);
    const size_t df_start_off = muse_tail_base_off + ((tail_at + 255ull) & ~255ull);
    for (int il = 0; il < muse::kDflashLayers; ++il) {
        const size_t df_ring_b = size_t(muse::kSwaWindow) * sizeof(muse::MuseKvRow8);
        tail_at = (tail_at + 255ull) & ~255ull;
        require(tail_at + df_ring_b <= muse_tail_cap, "Muse static tail overflow");
        muse_df_host[il].kv_ring_k = reinterpret_cast<muse::MuseKvRow8 *>(base + muse_tail_base_off + tail_at);
        tail_at += df_ring_b;
        tail_at = (tail_at + 255ull) & ~255ull;
        require(tail_at + df_ring_b <= muse_tail_cap, "Muse static tail overflow");
        muse_df_host[il].kv_ring_v = reinterpret_cast<muse::MuseKvRow8 *>(base + muse_tail_base_off + tail_at);
        tail_at += df_ring_b;
    }
    record_arena_entry("dflash_5L_2048_kv_rings", "HYBRID_STATE", "persistent",
                       df_start_off, (muse_tail_base_off + tail_at) - df_start_off, 256);
    // Record logical ring byte summary metadata for --dump-arena-map
    muse_global_kv_bytes = global_kv_bytes;
    muse_swa_kv_bytes = swa_kv_bytes;
    muse_df_kv_bytes = size_t(muse::kDflashLayers) * size_t(muse::kSwaWindow) * 2ull * sizeof(muse::MuseKvRow8);

    // 2. Unified batch/tentative KV staging ([52 * 16] for verify + [64] for 1-layer prefill) & tap staging
    muse_tent_k = reinterpret_cast<muse::MuseKvRow2 *>(tail_alloc_named("muse_tent_k", "HYBRID_STATE", size_t(L) * 16 * sizeof(muse::MuseKvRow2)));
    muse_tent_v = reinterpret_cast<muse::MuseKvRow2 *>(tail_alloc_named("muse_tent_v", "HYBRID_STATE", size_t(L) * 16 * sizeof(muse::MuseKvRow2)));
    muse_pref_k = reinterpret_cast<muse::MuseKvRow2 *>(tail_alloc_named("muse_pref_k", "HYBRID_STATE", 64 * sizeof(muse::MuseKvRow2)));
    muse_pref_v = reinterpret_cast<muse::MuseKvRow2 *>(tail_alloc_named("muse_pref_v", "HYBRID_STATE", 64 * sizeof(muse::MuseKvRow2)));
    muse_taps_bf16 = reinterpret_cast<U16 *>(tail_alloc_named("muse_taps_bf16", "HYBRID_STATE", 64ull * muse_num_taps * H * sizeof(U16)));
    muse_attn_dev = reinterpret_cast<muse::MuseAttnState *>(tail_alloc_named("muse_attn_dev", "HYBRID_STATE", size_t(L) * sizeof(muse::MuseAttnState)));
    CU(pdx::backend::memcpy_h2d(muse_attn_dev, muse_attn_host.data(), size_t(L) * sizeof(muse::MuseAttnState)));

    // 3. Persistent control, history, and draft_probs
    v2_cursor = reinterpret_cast<Cursor *>(tail_alloc_named("v2_cursor", "HYBRID_STATE", 64));
    v2_ids = reinterpret_cast<int *>(tail_alloc_named("v2_ids", "HYBRID_STATE", 528 * 4));
    v2_top = reinterpret_cast<int *>(tail_alloc_named("v2_top", "HYBRID_STATE", 528 * 4));
    muse_vote_ptr = reinterpret_cast<MuseVerdict *>(tail_alloc_named("muse_vote_ptr", "HYBRID_STATE", 128));
    muse_eff_k_ptr = reinterpret_cast<int *>(tail_alloc_named("muse_eff_k_ptr", "HYBRID_STATE", 64));
    v2_rb_stats = reinterpret_cast<unsigned *>(tail_alloc_named("v2_rb_stats", "HYBRID_STATE", 64));
    v2_bench_ids_ptr = reinterpret_cast<int *>(tail_alloc_named("v2_bench_ids_ptr", "HYBRID_STATE", 512 * 4));
    v2_best_tiles_ptr = tail_alloc_named("v2_best_tiles_ptr", "HYBRID_STATE", 4096ull * sizeof(Best));
    v2_target_h = reinterpret_cast<float *>(tail_alloc_named("v2_target_h", "HYBRID_STATE", 64ull * H * 4));
    v2_draft_h = reinterpret_cast<float *>(tail_alloc_named("v2_draft_h", "HYBRID_STATE", 16ull * H * 4));
#ifdef PDX_SERVER
    sort_size = sampling::sort_bytes(stream, S.vocab_size);
    v2_hist_ptr = reinterpret_cast<int *>(tail_alloc_named("v2_hist_ptr", "HYBRID_STATE", size_t(S.vocab_size) * 4));
    muse_count_staging_ptr = reinterpret_cast<int *>(tail_alloc_named("muse_count_staging_ptr", "HYBRID_STATE", std::max<size_t>(size_t(S.vocab_size), size_t(RING)) * 4));
    v2_params_ptr = tail_alloc_named("v2_params_ptr", "HYBRID_STATE", 256);
    v2_draft_probs_ptr = reinterpret_cast<float *>(tail_alloc_named("v2_draft_probs_ptr", "HYBRID_STATE", 15ull * sampling::hot_vocabulary * 4));
    v2_draft_phys_ptr = reinterpret_cast<int *>(tail_alloc_named("v2_draft_phys_ptr", "HYBRID_STATE", 256));
#endif

    // 4. Rollback snapshot at end of tail (16 ring slots across 52 trunk layers + 5 DFlash layers + cursor)
    muse_ckpt_bytes = size_t(L) * 16 * 2 * sizeof(muse::MuseKvRow2) +
                      size_t(muse::kDflashLayers) * 16 * 2 * sizeof(muse::MuseKvRow8) + 256ull;
    muse_ckpt_bytes = (muse_ckpt_bytes + 4095ull) & ~4095ull;
    tail_at = (tail_at + 255ull) & ~255ull;
    muse_stage_off = tail_at;
    require(muse_stage_off + (20ull << 20) <= muse_tail_cap - muse_ckpt_bytes,
            "Muse tail insufficient transient headroom");
    muse_stage_end = muse_tail_cap - muse_ckpt_bytes;
    muse_ckpt_off = muse_stage_end;
    record_arena_entry("muse_transient_stage", "SCRATCHPAD", "transient",
                       muse_tail_base_off + muse_stage_off, muse_stage_end - muse_stage_off, 256);
    record_arena_entry("muse_rollback_ckpt_16slots", "SCRATCHPAD", "persistent",
                       muse_tail_base_off + muse_ckpt_off, muse_ckpt_bytes, 4096);
}

template <class T>
T *muse_ws(size_t &off, size_t count) const {
    off = (off + 255ull) & ~255ull;
    size_t bytes = count * sizeof(T);
    require(off + bytes <= muse_stage_end, "Muse transient stage workspace overflow");
    T *ptr = reinterpret_cast<T *>(base + muse_tail_base_off + off);
    off += bytes;
    return ptr;
}

void muse_reset() {
#ifdef PDX_SERVER
    CU(pdx::backend::memset_async(v2_hist_ptr, 0, size_t(S.vocab_size) * 4, stream));
#endif
    CU(pdx::backend::memset_async(v2_cursor, 0, 64, stream));
    CU(pdx::backend::memset_async(v2_ids, 0, 128, stream));
    CU(pdx::backend::memset_async(muse_vote_ptr, 0, 128, stream));
    muse_df_ctx_synced = false;
    CU(pdx::backend::stream_sync(stream));
}

void muse_project(Group g, int m, float *out, const float *raw, size_t ws_off) {
    auto &p = g.p;
    size_t q8_bytes = size_t(m) * p.blocks * 128;
    size_t dx_bytes = size_t(m) * p.blocks * 4;
    p.x = muse_ws<int>(ws_off, (q8_bytes + 3) / 4);
    p.dx = muse_ws<float>(ws_off, (dx_bytes + 3) / 4);
    p.output = out;

    int m1_goal = profile.projection.split_k_m1_goal;
    int batch_goal = profile.projection.split_k_batch_goal;
    int goal = m >= 10 ? 1 : (m == 1 ? m1_goal : batch_goal);
    int rows_per_cta = (m == 1) ? profile.projection.m1_threads : 128;
    int groups = 0;
    for (int i = 0; i < p.sections; ++i)
        groups += (p.section[i].rows + rows_per_cta - 1) / rows_per_cta;
    p.split = 1;
    while (p.split < profile.projection.split_k_max && groups * p.split < goal &&
           p.blocks % (2 * p.split) == 0)
        p.split *= 2;
    if ((muse_audit && muse_audit->serial_k) || (p.split > 1 && size_t(m) * p.rows * p.blocks * 4 > (8ull << 20)))
        p.split = 1;
    Geometry cfg{};
    CU(ops.configure_projection(p, m, cfg));
    p.workspace = cfg.workspace_bytes ? muse_ws<float>(ws_off, (cfg.workspace_bytes + 3) / 4) : nullptr;
    CU(ops.launch_projection(p, m, raw, g.diag, stream));
}

void muse_project_q8(Group g, int m, float *out, int *pre_x, float *pre_dx, size_t ws_off) {
    auto &p = g.p;
    p.x = pre_x;
    p.dx = pre_dx;
    p.output = out;

    int m1_goal = profile.projection.split_k_m1_goal;
    int batch_goal = profile.projection.split_k_batch_goal;
    int goal = m >= 10 ? 1 : (m == 1 ? m1_goal : batch_goal);
    int rows_per_cta = (m == 1) ? profile.projection.m1_threads : 128;
    int groups = 0;
    for (int i = 0; i < p.sections; ++i)
        groups += (p.section[i].rows + rows_per_cta - 1) / rows_per_cta;
    p.split = 1;
    while (p.split < profile.projection.split_k_max && groups * p.split < goal &&
           p.blocks % (2 * p.split) == 0)
        p.split *= 2;
    if ((muse_audit && muse_audit->serial_k) || (p.split > 1 && size_t(m) * p.rows * p.blocks * 4 > (8ull << 20)))
        p.split = 1;
    Geometry cfg{};
    CU(ops.configure_projection(p, m, cfg));
    p.workspace = cfg.workspace_bytes ? muse_ws<float>(ws_off, (cfg.workspace_bytes + 3) / 4) : nullptr;
    CU(ops.launch_prepared(p, m, cfg, stream));
}

void muse_embeddings(const int *tokens, int m, U16 *out_bf16, int mask_id_override = -1,
                     int first_tok_override = 0) {
    int n_quads = m * (H / 4);
    muse::muse_embedding_k<<<(n_quads + 255) / 256, 256, 0, stream>>>(
        tokens, emap, embed.p.section[0], embed.p.section[1], embed.diag, out_bf16, m, H,
        mask_id_override, first_tok_override);
}

void muse_df_commit_taps(const U16 *taps_bf16, int count, int fixed_pos) {
    if (count <= 0)
        return;
    size_t off = muse_stage_off;
    float *taps_f32 = muse_ws<float>(off, size_t(count) * 5 * H);
    // BF16 -> FP32 rounded taps for encoder.fc
    v2::v2_bf16_to_f32_k<<<(size_t(count) * 5 * H + 255) / 256, 256, 0, stream>>>(taps_bf16, taps_f32, count * 5 * H);
    U16 *enc_bf16 = muse_ws<U16>(off, size_t(count) * H);
    {
        size_t loff = off;
        float *enc_raw = muse_ws<float>(loff, size_t(count) * H);
        muse_mark("df_commit");
        muse_project(muse_df_enc_fc, count, enc_raw, taps_f32, loff);
        muse_mark("encoder_fc");
        muse::muse_f32_to_bf16_k<<<(size_t(count) * H + 255) / 256, 256, 0, stream>>>(enc_raw, enc_bf16, count * H);
    }
    float *enc_norm_f32 = muse_ws<float>(off, size_t(count) * H);
    muse::muse_rmsnorm_0shift_k<<<count, 256, 0, stream>>>(enc_bf16, muse_df_enc_norm, enc_norm_f32, muse::kPreEps, H);
    float *raw_kv = muse_ws<float>(off, size_t(count) * 2048);
    for (int il = 0; il < muse::kDflashLayers; ++il) {
        const auto &dl = muse_df_layers[il];
        muse_project(dl.kv, count, raw_kv, enc_norm_f32, off);
        muse::muse_df_commit_kv_k<<<dim3(16, count), 128, 0, stream>>>(
            raw_kv, dl.kn, muse_df_host[il].kv_ring_k, muse_df_host[il].kv_ring_v, v2_cursor, fixed_pos, count);
    }
}

void muse_trunk_forward(const int *tokens, int m, int fixed_pos, bool tentative, bool capture_taps,
                        bool allow_sync) {
    require(m >= 1 && m <= 64, "Muse trunk forward batch limit");
    size_t base_off = muse_stage_off;
    U16 *res_bf16 = muse_ws<U16>(base_off, size_t(m) * H);
    {
        size_t eoff = base_off;
        U16 *raw_emb = muse_ws<U16>(eoff, size_t(m) * H);
        muse_embeddings(tokens, m, raw_emb);
        for (const auto &vs : chunk_vis_slices) {
            size_t tot = size_t(vs.count) * size_t(H);
            vis_scatter_bf16_to_bf16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                raw_emb, vs.dev_ptr, vs.offset, vs.count, H);
        }
        muse::muse_embd_rmsnorm_k<<<m, 256, 0, stream>>>(raw_emb, res_bf16, H);
    }

    int tap_idx = 0;
    for (int l = 0; l < L; ++l) {
        const auto &ml = muse_layers[l];
        size_t off = base_off;
        float *norm_in = muse_ws<float>(off, size_t(m) * H);

        // 1. Attention block
        muse::muse_rmsnorm_1p_k<<<m, 256, 0, stream>>>(res_bf16, ml.in_norm, norm_in, muse::kPreEps, H);
        float *raw_qkv = muse_ws<float>(off, size_t(m) * 8704);
        muse_mark("trunk_other");
        muse_project(ml.attn_in, m, raw_qkv, norm_in, off);
        muse_mark("qkv");

        muse::MuseKvRow2 *bk = tentative ? (muse_tent_k + size_t(l) * 16) : muse_pref_k;
        muse::MuseKvRow2 *bv = tentative ? (muse_tent_v + size_t(l) * 16) : muse_pref_v;
        float *q_buf = muse_ws<float>(off, size_t(m) * 4096);
        muse::muse_trunk_prep_qkv_k<<<dim3(36, m), 128, 0, stream>>>(
            raw_qkv, v2_cursor, fixed_pos, ml.is_swa, q_buf, bk, bv);

        // M must not change the softmax reduction tree. Otherwise a prefix
        // boundary can flip the rounded BF16 context, even with identical KV.
        // Allocate the output first so the partials can be reclaimed before o_proj.
        const int n_splits = (muse_audit && muse_audit->legacy_splits && m > 16) ? 8 : 16;
        float *ctx_out = muse_ws<float>(off, size_t(m) * 4096);
        const size_t partials = off;
        float *part_m = muse_ws<float>(off, size_t(m) * 32 * n_splits);
        float *part_l = muse_ws<float>(off, size_t(m) * 32 * n_splits);
        float *part_o = muse_ws<float>(off, size_t(m) * 32 * n_splits * 128);
#ifdef PARADOX_BACKEND_HIP
        if (!ml.is_swa && (m == 1 || m == 5) && RING == 65536 && pdx::compiled_arch_str() == "gfx1030") {
            muse::muse_global_wave32_k<<<dim3(8, m, n_splits), 32, 0, stream>>>(
                q_buf, muse_attn_host[l], bk, bv, v2_cursor, fixed_pos, part_m, part_l, part_o);
        } else
#endif
        if (!ml.is_swa && m > 16) {
            muse::muse_attn_global_batch_split_k<<<dim3(8, (m + 7) / 8, n_splits), 128, 0, stream>>>(
                q_buf, muse_attn_host[l], bk, bv, v2_cursor, fixed_pos, m, part_m, part_l, part_o, n_splits);
        } else {
            muse::muse_attn_split_k<<<dim3(4, m, n_splits), 128, 0, stream>>>(
                q_buf, muse_attn_host[l], bk, bv, v2_cursor, fixed_pos, m, part_m, part_l, part_o, n_splits);
        }

        off = partials;
        muse::muse_attn_reduce_gate_k<<<dim3(32, m), 128, 0, stream>>>(part_m, part_l, part_o, raw_qkv, ctx_out, n_splits);

        if (muse_audit && muse_audit->raw) {
            size_t row = size_t(l) * MuseAudit::rows + muse_audit->pos;
            CU(pdx::backend::memcpy_d2h_async(muse_audit->raw + row * 8704, raw_qkv,
                                               size_t(m) * 8704 * sizeof(float), stream));
            CU(pdx::backend::memcpy_d2h_async(muse_audit->ctx + row * 4096, ctx_out,
                                               size_t(m) * 4096 * sizeof(float), stream));
        }

        if (!tentative) {
            // Immediate ring commit after attention using pref_k/v (no overwrite during causal reads!)
            muse::muse_commit_trunk_kv_k<<<dim3(m, 1), 128, 0, stream>>>(
                muse_attn_dev + l, bk, bv, v2_cursor, fixed_pos, m, 64);
        }

        float *attn_proj = muse_ws<float>(off, size_t(m) * H);
        muse_mark(ml.is_swa ? "swa" : "global");
        muse_project(ml.attn_out, m, attn_proj, ctx_out, off);
        muse_mark("out");
        muse::muse_postnorm_res_1p_k<<<m, 256, 0, stream>>>(res_bf16, attn_proj, ml.post_attn_norm, muse::kPostEps, H);

        // 2. Dense SwiGLU MLP block
        off = base_off;
        norm_in = muse_ws<float>(off, size_t(m) * H);
        muse::muse_rmsnorm_1p_k<<<m, 256, 0, stream>>>(res_bf16, ml.pre_ffn_norm, norm_in, muse::kPreEps, H);
        {
            float *gu = muse_ws<float>(off, size_t(m) * (2 * muse::kInter));
            muse_mark("trunk_other");
            muse_project(ml.mlp_gu, m, gu, norm_in, off);
            muse_mark("gate_up");
            int *dn_q8 = muse_ws<int>(off, size_t(m) * (muse::kInter / 128) * 32);
            float *dn_dx = muse_ws<float>(off, size_t(m) * (muse::kInter / 128));
            int qpt = muse::kInter / 4;
            muse::muse_swiglu_q8_k<<<(size_t(m) * qpt + 255) / 256, 256, 0, stream>>>(
                gu, ml.mlp_dn.diag, dn_q8, dn_dx, m, muse::kInter);
            float *mlp_out = muse_ws<float>(off, size_t(m) * H);
            muse_mark("trunk_other");
            muse_project_q8(ml.mlp_dn, m, mlp_out, dn_q8, dn_dx, off);
            muse_mark("down");
            muse::muse_postnorm_res_1p_k<<<m, 256, 0, stream>>>(res_bf16, mlp_out, ml.post_ffn_norm, muse::kPostEps, H);
        }

        if (muse_audit && muse_audit->res) {
            size_t row = size_t(l) * MuseAudit::rows + muse_audit->pos;
            CU(pdx::backend::memcpy_d2h_async(muse_audit->res + row * H, res_bf16,
                                               size_t(m) * H * sizeof(U16), stream));
        }
        if (capture_taps) {
            while (tap_idx < muse_num_taps && l == muse_tap_slots[tap_idx]) {
                muse::muse_capture_tap_k<<<(size_t(m) * H + 255) / 256, 256, 0, stream>>>(
                    res_bf16, muse_taps_bf16, m, H, tap_idx, muse_num_taps);
                ++tap_idx;
            }
        }
        muse_mark("trunk_other");
        if (allow_sync && coexist.enabled && ((l + 1) % 2 == 0) && (l + 1 < L))
            sync_slice(fixed_pos >= 0, true);
    }
    muse::muse_rmsnorm_0shift_k<<<m, 256, 0, stream>>>(res_bf16, final_norm, v2_target_h, muse::kPreEps, H);
}

void muse_argmax_from_logits(const float *logits, int rows, int m, bool canonical, int *argmax_out, int argmax_offset) {
    int n_tiles = (rows + 1023) / 1024;
    require(size_t(m) * size_t(n_tiles) <= 4096ull, "Muse argmax tile buffer overflow");
    muse::muse_argmax_tiles_k<<<dim3(n_tiles, m), 256, 0, stream>>>(
        logits, rows, canonical ? nullptr : omap, best_tiles());
    muse::muse_argmax_final_k<<<m, 256, 0, stream>>>(best_tiles(), n_tiles, argmax_out, argmax_offset);
}

void muse_logits_into(const float *hidden, int m, bool hot, bool canonical, float *logits_out, int *argmax_out,
                      int argmax_offset, size_t ws_off, bool apply_softcap = true) {
    auto g = head;
    if (hot) {
        g.p.sections = 1;
        g.p.rows = g.p.section[0].rows;
    }
    if (canonical)
        g.p.row_ids = omap;
    muse_project(g, m, logits_out, hidden, ws_off);
    muse_mark(hot ? "draft_head" : "head");
    if (apply_softcap) {
        muse::muse_softcap_k<<<std::min<size_t>(512, (size_t(m) * g.p.rows + 255) / 256), 256, 0, stream>>>(
            logits_out, size_t(m) * g.p.rows);
    }
    if (argmax_out) {
        muse_argmax_from_logits(logits_out, g.p.rows, m, canonical, argmax_out, argmax_offset);
    }
}

void muse_logits(float *hidden, int m, bool hot, bool canonical, int *result, int tentative_offset = 0) {
    size_t off = muse_stage_off;
    int rows = hot ? head.p.section[0].rows : head.p.rows;
    float *lbuf = muse_ws<float>(off, size_t(m) * rows);
    muse_logits_into(hidden, m, hot, canonical, lbuf,
#ifdef PDX_SERVER
                     (result && (config.temperature > 0 || config.penalties())) ? nullptr : result,
#else
                     result,
#endif
                     0, off);
#ifdef PDX_SERVER
    if (result && config.penalties())
        sampling::adjust(lbuf, rows, m, omap, v2_hist_ptr, v2_ids, tentative_offset, params(), stream);
    if (result && config.temperature > 0) {
        require(m == 1 && !hot, "stochastic sampling requires K=0");
        char *sws = muse_ws<char>(off, sort_size);
        sampling::finalize_probs(lbuf, lbuf, rows, 1, omap, params(), sws, sort_size,
                                 sampling::select_regime(config), stream, S.vocab_size);
        sampling::sample_from_probs(lbuf, rows, omap, params(), &v2_cursor->pos, 0u, 0u, result, nullptr, sws,
                                    sort_size, stream);
    } else if (result && config.penalties()) {
        muse_argmax_from_logits(lbuf, rows, m, canonical, result, 0);
    }
#else
    (void)tentative_offset;
#endif
}

void muse_dflash_draft(int k_req, int fixed_pos, bool hot) {
    const int blk = muse::kDflashBlockSize; // 16
    size_t base_off = muse_stage_off;
    U16 *res_bf16 = muse_ws<U16>(base_off, size_t(blk) * H);
    // Raw unnormalized embed_tokens([anchor_tok, 15 x 201818]) using host_last_tok
    muse_embeddings(nullptr, blk, res_bf16, muse::kDflashMaskId, host_last_tok);

    for (int il = 0; il < muse::kDflashLayers; ++il) {
        const auto &dl = muse_df_layers[il];
        size_t off = base_off;
        float *nn_h = muse_ws<float>(off, size_t(blk) * H);
        muse::muse_rmsnorm_0shift_k<<<blk, 256, 0, stream>>>(res_bf16, dl.in_norm, nn_h, muse::kPreEps, H);

        float *raw_qkv = muse_ws<float>(off, size_t(blk) * 6144);
        muse_mark("draft_other");
        muse_project(dl.qkv, blk, raw_qkv, nn_h, off);
        muse_mark("draft_tile");

        float *q_buf = muse_ws<float>(off, size_t(blk) * 4096);
        float *bk_buf = muse_ws<float>(off, size_t(blk) * 1024);
        float *bv_buf = muse_ws<float>(off, size_t(blk) * 1024);
        muse::muse_df_prep_block_qkv_k<<<dim3(48, blk), 128, 0, stream>>>(
            raw_qkv, dl.qn, dl.kn, v2_cursor, fixed_pos, q_buf, bk_buf, bv_buf);

        const int n_splits = 8;
        float *part_m = muse_ws<float>(off, size_t(blk) * 32 * n_splits);
        float *part_l = muse_ws<float>(off, size_t(blk) * 32 * n_splits);
        float *part_o = muse_ws<float>(off, size_t(blk) * 32 * n_splits * 128);
        muse::muse_df_attn_split_k<<<dim3(8, blk, n_splits), 128, 0, stream>>>(
            q_buf, muse_df_host[il].kv_ring_k, muse_df_host[il].kv_ring_v, bk_buf, bv_buf,
            v2_cursor, fixed_pos, part_m, part_l, part_o, n_splits);

        float *ctx = muse_ws<float>(off, size_t(blk) * 4096);
        muse::muse_df_attn_reduce_k<<<dim3(32, blk), 128, 0, stream>>>(part_m, part_l, part_o, ctx, n_splits);
        float *ao = muse_ws<float>(off, size_t(blk) * H);
        muse_mark("draft_attn");
        muse_project(dl.out, blk, ao, ctx, off);
        muse_mark("draft_tile");
        muse::muse_residual_add_bf16_k<<<(size_t(blk) * H + 255) / 256, 256, 0, stream>>>(res_bf16, ao, blk * H);

        off = base_off;
        float *fn = muse_ws<float>(off, size_t(blk) * H);
        muse::muse_rmsnorm_0shift_k<<<blk, 256, 0, stream>>>(res_bf16, dl.ff_norm, fn, muse::kPreEps, H);
        {
            float *gu = muse_ws<float>(off, size_t(blk) * (2 * muse::kInter));
            muse_mark("draft_other");
            muse_project(dl.gu, blk, gu, fn, off);
            muse_mark("draft_tile");
            int *dn_q8 = muse_ws<int>(off, size_t(blk) * (muse::kInter / 128) * 32);
            float *dn_dx = muse_ws<float>(off, size_t(blk) * (muse::kInter / 128));
            int qpt = muse::kInter / 4;
            muse::muse_swiglu_q8_k<<<(size_t(blk) * qpt + 255) / 256, 256, 0, stream>>>(
                gu, dl.dn.diag, dn_q8, dn_dx, blk, muse::kInter);
            float *mo = muse_ws<float>(off, size_t(blk) * H);
            muse_mark("draft_other");
            muse_project_q8(dl.dn, blk, mo, dn_q8, dn_dx, off);
            muse_mark("draft_tile");
            muse::muse_residual_add_bf16_k<<<(size_t(blk) * H + 255) / 256, 256, 0, stream>>>(res_bf16, mo, blk * H);
        }
        muse_mark("draft_other");
        if (coexist.enabled && (il + 1 < muse::kDflashLayers))
            sync_slice(false, true);
    }
    muse::muse_rmsnorm_0shift_k<<<blk, 256, 0, stream>>>(res_bf16, muse_df_final_norm, v2_draft_h, muse::kPreEps, H);

    // Logits for slots 1..k_req -> write v2_ids[1..k_req] (and draft_probs + draft_phys if stochastic!)
    size_t l_off = muse_stage_off;
    int draft_rows = hot ? head.p.section[0].rows : head.p.rows;
    float *dlogits = muse_ws<float>(l_off, size_t(k_req) * draft_rows);
    muse_mark("draft_other");
    muse_logits_into(v2_draft_h + H, k_req, hot, false, dlogits,
#ifdef PDX_SERVER
                     (config.temperature > 0 || config.penalties()) ? nullptr : v2_ids,
#else
                     v2_ids,
#endif
                     1, l_off, /*apply_softcap=*/false);
#ifdef PDX_SERVER
    if (config.temperature > 0) {
        auto reg = sampling::select_regime(config);
        char *sws = muse_ws<char>(l_off, sort_size);
        for (int s = 0; s < k_req; ++s) {
            if (config.penalties())
                sampling::adjust(dlogits + size_t(s) * draft_rows, draft_rows, 1, omap, v2_hist_ptr, v2_ids, s,
                                 params(), stream);
            sampling::finalize_probs(dlogits + size_t(s) * draft_rows, v2_draft_probs_ptr + size_t(s) * draft_rows,
                                     draft_rows, 1, omap, params(), sws, sort_size, reg, stream, S.vocab_size);
            sampling::sample_from_probs(v2_draft_probs_ptr + size_t(s) * draft_rows, draft_rows, omap, params(),
                                        &v2_cursor->pos, 1u, uint32_t(s), v2_ids + 1 + s, v2_draft_phys_ptr + s,
                                        sws, sort_size, stream);
        }
        return;
    }
    if (config.penalties()) {
        for (int s = 0; s < k_req; ++s) {
            sampling::adjust(dlogits + size_t(s) * draft_rows, draft_rows, 1, omap, v2_hist_ptr, v2_ids, s,
                             params(), stream);
            muse_argmax_from_logits(dlogits + size_t(s) * draft_rows, draft_rows, 1, false, v2_ids, 1 + s);
        }
    }
#endif
    muse::muse_df_confidence_gate_k<<<1, 256, 0, stream>>>(
        dlogits, draft_rows, omap, host_last_tok, k_req, spec_p_min, v2_ids, muse_eff_k_ptr);
}

void muse_run_step(int k, bool hot, MuseVerdict &v, bool force_df_commit = false) {
    validate_speculative_mode(k, hot);
    if (muse_trace) muse_trace->begin(stream);
    // Commit anchor token first if K > 0 and DFlash ring is behind cursor (first decode step after prefill).
    int eff_k = (k > 0 && muse_df_ctx_synced) ? k : 0;
    if (eff_k > 0) {
        muse_dflash_draft(eff_k, -1, hot);
        muse_mark("draft_select");
        if (spec_p_min > 0.0f) {
            bool read_eff_k = true;
#ifdef PDX_SERVER
            read_eff_k = (config.temperature <= 0.0f);
#endif
            if (read_eff_k) {
                CU(pdx::backend::memcpy_d2h_async(&eff_k, muse_eff_k_ptr, sizeof(int), stream));
                CU(pdx::backend::stream_sync(stream));
                d2h += sizeof(int);
            }
        }
        if (coexist.enabled)
            sync_slice(false, true);
    }
    muse_last_draft_k = eff_k;

    int m = eff_k + 1;
    muse_trunk_forward(v2_ids, m, -1, true, (k > 0 || force_df_commit), coexist.enabled);
    muse_mark("trunk_other");
    if (coexist.enabled)
        sync_slice(false, true);

    size_t l_off = muse_stage_off;
    float *tlogits = muse_ws<float>(l_off, size_t(m) * S.vocab_size);
#ifdef PDX_SERVER
    if (config.temperature > 0) {
        auto reg = sampling::select_regime(config);
        int draft_rows = hot ? head.p.section[0].rows : head.p.rows;
        muse_logits_into(v2_target_h, m, false, false, tlogits, nullptr, 0, l_off);
        if (config.penalties())
            sampling::adjust(tlogits, S.vocab_size, m, omap, v2_hist_ptr, v2_ids, 0, params(), stream);
        char *sws = muse_ws<char>(l_off, sort_size);
        sampling::finalize_probs(tlogits, tlogits, S.vocab_size, m, omap, params(), sws, sort_size, reg, stream,
                                 S.vocab_size);
        if (eff_k > 0) {
            sampling::verify_stochastic_n(v2_ids, v2_draft_phys_ptr, v2_draft_probs_ptr, draft_rows, tlogits,
                                          S.vocab_size, eff_k, omap, params(), &v2_cursor->pos, &muse_vote_ptr->count,
                                          muse_vote_ptr->ids, v2_cursor, sws, sort_size, stream);
        } else {
            sampling::sample_from_probs(tlogits, S.vocab_size, omap, params(), &v2_cursor->pos, 0u, 0u,
                                        muse_vote_ptr->ids, nullptr, sws, sort_size, stream);
            ops.fixed_count(v2_cursor, 1, stream);
            muse::muse_fixed_one_k<<<1, 1, 0, stream>>>(muse_vote_ptr);
        }
    } else
#endif
    {
#ifdef PDX_SERVER
        if (config.penalties()) {
            muse_logits_into(v2_target_h, m, false, false, tlogits, nullptr, 0, l_off);
            sampling::adjust(tlogits, S.vocab_size, m, omap, v2_hist_ptr, v2_ids, 0, params(), stream);
            muse_argmax_from_logits(tlogits, S.vocab_size, m, false, v2_top, 0);
        } else
#endif
        {
            muse_logits_into(v2_target_h, m, false, false, tlogits, v2_top, 0, l_off);
        }
        if (muse_audit && muse_audit->scores)
            CU(pdx::backend::memcpy_d2h_async(muse_audit->scores, tlogits, size_t(S.vocab_size) * sizeof(float), stream));
        muse::muse_verify_greedy_k<<<1, 1, 0, stream>>>(v2_ids, v2_top, eff_k, muse_vote_ptr, v2_cursor);
    }

#ifdef PDX_SERVER
    if (config.penalties())
        sampling::count(v2_hist_ptr, v2_ids, m, &v2_cursor->count, stream);
#endif
    muse_mark("select");
    // Commit accepted trunk KV rows & accepted DFlash taps atomically before any interruptible coexist sync.
    muse::muse_commit_trunk_kv_k<<<dim3(m, L), 128, 0, stream>>>(
        muse_attn_dev, muse_tent_k, muse_tent_v, v2_cursor, -1, -1, 16);
    muse_mark("kv_commit");
    auto wait = muse_trace ? Clock::now() : Clock::time_point{};
    CU(pdx::backend::memcpy_d2h_async(&v, muse_vote_ptr, sizeof(MuseVerdict), stream));
    muse_mark("verdict_copy");
    CU(pdx::backend::stream_sync(stream));
    if (muse_trace) {
        muse_trace->sync_ms += MuseTrace::elapsed(wait);
        muse_trace->ready = MuseTrace::elapsed(muse_trace->start);
    }
    d2h += sizeof(MuseVerdict);
    require(v.count >= 1 && v.count <= eff_k + 1, "invalid Muse verdict count");

    if (k > 0 || force_df_commit) {
        muse_df_commit_taps(muse_taps_bf16, v.count, -1);
        muse_mark("df_commit");
        muse_df_ctx_synced = true;
    } else {
        muse_df_ctx_synced = false;
    }
    muse::muse_finish_step_k<<<1, 256, 0, stream>>>(v2_cursor, muse_vote_ptr, v2_ids);
    host_last_tok = v.ids[v.count - 1];
    muse_mark("finish");
    if (coexist.enabled)
        sync_slice(false, true);
    if (muse_trace)
        muse_trace->end(k, m, v.count, coexist.enabled);
}

int muse_pref(const int *tokens, int m, int pos, bool use_mtp) {
    int p = 0;
    int last_row = -1;
    while (p < m) {
        int sub = std::min(64, m - p);
        upload(v2_ids, tokens + p, sub);
#ifdef PDX_SERVER
        if (config.penalties())
            sampling::count(v2_hist_ptr, v2_ids, sub, nullptr, stream);
#endif
        bool want_df = use_mtp && (p + sub > m - muse::kSwaWindow);
        muse_trunk_forward(v2_ids, sub, pos + p, false, want_df, coexist.enabled);
        if (want_df) {
            muse_df_commit_taps(muse_taps_bf16, sub, pos + p);
            muse_df_ctx_synced = true;
        }
        ops.advance(v2_cursor, sub, stream);
        last_row = sub - 1;
        p += sub;
    }
    if (m > 0) {
        host_last_tok = tokens[m - 1];
        upload(v2_ids, &host_last_tok, 1);
        require(last_row == (m - 1) % 64, "Muse chunked prefill final row mismatch");
    }
    return last_row;
}
