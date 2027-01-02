// Included inside struct pdx::runtime::Runtime in csrc/runtime/runner.cu

int32_t *v2_ple_tok_hist() const {
    return reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(v2_cursor) + 16);
}

void init_v2(const MappedPdxImage &image, const char *pdx_path, const char *cli_pdxe, bool verify_pdxe_sha,
             pdx::PdxeResidency eff_pdxe_mode, const PdxeProbeInfo &pdxe_probe, size_t pdxe_vram_off) {
    is_moe_qsa = true;
    size_t diag_used = 0;
    for (const auto &e : tensors) {
        by_name[e.name] = &e;
        if (e.rate)
            matrices[e.matrix].push_back(&e);
        if (e.kind == "transform") {
            float *dst = scratch<float>(0, diag_used, size_t(e.n) * 4);
            ops.expand_diagonal(image.data, base, e.offset, e.n, dst, stream);
            diagonals[e.name.substr(11)] = dst;
            diag_used += size_t(e.n) * 4;
        }
    }

    if (eff_pdxe_mode == pdx::PdxeResidency::Vram && pdxe_probe.present) {
        pdxe.init_vram(pdxe_probe, image.meta.engram, base + pdxe_vram_off, pdxe_probe.vram_slab_bytes);
        if (pdxe_probe.vram_slab_bytes > pdxe_probe.data_bytes) {
            CU(pdx::backend::memset_device(base + pdxe_vram_off + pdxe_probe.data_bytes, 0,
                                           pdxe_probe.vram_slab_bytes - pdxe_probe.data_bytes));
        }
    } else {
        pdxe.init(pdx_path, cli_pdxe, image.meta.engram, verify_pdxe_sha, eff_pdxe_mode);
    }

    const int n_qsa_tot = (L - G) + 1;
    const string main = "model.language_model.";
    int qsa_idx = 0;
    int gdn_idx = 0;
    for (int i = 0; i <= L; ++i) {
        V2Layer vl;
        string p = (i == L) ? "mtp.layers.0." : (main + "layers." + std::to_string(i) + ".");
        vl.has_ple = (i != L) && (i == image.meta.engram.ple_layer);
        vl.is_qsa = attention_layer.at(i);

        auto load_hc = [&](const string &sub, const U16 *&norm, const U16 *&inj, const int8_t *&dn_w,
                           const U16 *&dn_s, const int8_t *&up_w, const U16 *&up_s) {
            norm = tensor<U16>(sub + ".hc_norm.weight");
            inj = tensor<U16>(sub + ".block_inject_weight.weight");
            auto *dn_e = by_name.at(sub + ".input_mix_weight_down.weight");
            auto *up_e = by_name.at(sub + ".input_mix_weight_up.weight");
            dn_w = reinterpret_cast<const int8_t *>(base + dn_e->offset);
            dn_s = reinterpret_cast<const U16 *>(base + dn_e->scales);
            up_w = reinterpret_cast<const int8_t *>(base + up_e->offset);
            up_s = reinterpret_cast<const U16 *>(base + up_e->scales);
        };
        load_hc(p + "attn_hyper_connection", vl.attn_hc_norm, vl.attn_hc_inj, vl.attn_hc_dn_w, vl.attn_hc_dn_s,
                vl.attn_hc_up_w, vl.attn_hc_up_s);
        load_hc(p + "mlp_hyper_connection", vl.mlp_hc_norm, vl.mlp_hc_inj, vl.mlp_hc_dn_w, vl.mlp_hc_dn_s,
                vl.mlp_hc_up_w, vl.mlp_hc_up_s);

        if (vl.has_ple) {
            vl.ple_key = group({p + "ple.key_proj.weight"});
            vl.ple_val = group({p + "ple.value_proj.weight"});
            vl.ple_norm_k = tensor<U16>(p + "ple.norm_key.weight");
            vl.ple_norm_q = tensor<U16>(p + "ple.norm_query.weight");
            vl.ple_norm_conv = tensor<U16>(p + "ple.norm_conv.weight");
            vl.ple_conv_w = tensor<U16>(p + "ple.conv1d.weight");
        }

        if (vl.is_qsa) {
            vl.qsa_idx = qsa_idx++;
            string a = p + "self_attn.";
            vl.in = group({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
            vl.out = group({a + "o_proj.weight"});
            vl.qn = tensor<U16>(a + "q_norm.weight");
            vl.kn = tensor<U16>(a + "k_norm.weight");
            vl.idx_qk = tensor<U16>(a + "indexer.index_qk_proj.weight");
            vl.idx_qn = tensor<U16>(a + "indexer.q_layernorm.weight");
            vl.idx_kn = tensor<U16>(a + "indexer.k_layernorm.weight");
        } else {
            vl.gdn_idx = gdn_idx++;
            string a = p + "linear_attn.";
            vl.in = group({a + "in_proj_qkv.weight", a + "in_proj_z.weight"});
            vl.out = group({a + "out_proj.weight"});
        }

        vl.moe_gate = tensor<U16>(p + "mlp.gate.weight");
        vl.sh_gate = tensor<U16>(p + "mlp.shared_expert_gate.weight");
        vl.sh_gu = group({p + "mlp.shared_expert.gate_proj.weight", p + "mlp.shared_expert.up_proj.weight"});
        vl.sh_dn = group({p + "mlp.shared_expert.down_proj.weight"});

        auto load_bank = [&](const string &name) {
            const TensorDesc *e = by_name.at(name);
            return V2ExpertBankDesc{base + e->offset, e->expert_stride_bytes, e->expert_scale_offset,
                                    e->n, e->k / 128, e->rate, diagonals.at(e->group)};
        };
        vl.exp_gu = load_bank(p + "mlp.experts.gate_up_proj");
        vl.exp_dn = load_bank(p + "mlp.experts.down_proj");
        v2_layers.push_back(vl);
    }
    require(gdn_idx == G && qsa_idx == n_qsa_tot, "PDX2 layer count mismatch");

    embed = group({main + "embed_tokens.weight"});
    head = group({"lm_head.weight"});
    emap = tensor<int>("@map/" + main + "embed_tokens.weight");
    omap = tensor<int>("@map/lm_head.weight");

    v2_final_hc_norm = tensor<U16>(main + "hyper_connection_mixer.hc_norm.weight");
    {
        auto *dn = by_name.at(main + "hyper_connection_mixer.input_mix_weight_down.weight");
        auto *up = by_name.at(main + "hyper_connection_mixer.input_mix_weight_up.weight");
        v2_final_hc_dn_w = reinterpret_cast<const int8_t *>(base + dn->offset);
        v2_final_hc_dn_s = reinterpret_cast<const U16 *>(base + dn->scales);
        v2_final_hc_up_w = reinterpret_cast<const int8_t *>(base + up->offset);
        v2_final_hc_up_s = reinterpret_cast<const U16 *>(base + up->scales);
    }
    v2_mtp_hc_norm = tensor<U16>("mtp.hyper_connection_mixer.hc_norm.weight");
    {
        auto *dn = by_name.at("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        auto *up = by_name.at("mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        v2_mtp_hc_dn_w = reinterpret_cast<const int8_t *>(base + dn->offset);
        v2_mtp_hc_dn_s = reinterpret_cast<const U16 *>(base + dn->scales);
        v2_mtp_hc_up_w = reinterpret_cast<const int8_t *>(base + up->offset);
        v2_mtp_hc_up_s = reinterpret_cast<const U16 *>(base + up->scales);
    }
    en = tensor<U16>("mtp.pre_fc_norm_embedding.weight");
    hn = tensor<U16>("mtp.pre_fc_norm_hidden.weight");
    v2_mtp_fc_emb = group({"mtp.fc_embedding.weight"});
    v2_mtp_fc_hid = group({"mtp.fc_hidden.weight"});

    // Partition HYBRID_STATE
    uint8_t *hs_base = base + hybrid_state.at(0).offset;
    const size_t hs_cap = hybrid_state.at(0).bytes;
    size_t hs_at = 0;
    auto hs_alloc = [&](size_t bytes) -> uint8_t * {
        hs_at = (hs_at + 15ull) & ~15ull;
        require(hs_at + bytes <= hs_cap, "PDX2 HYBRID_STATE overflow");
        uint8_t *p = hs_base + hs_at;
        hs_at += bytes;
        return p;
    };

    const size_t kv_rb = pdx::qsa_kv_row_bytes(v2_kv_bits);
    v2_qsa_host.resize(n_qsa_tot);
    for (int l = 0; l < n_qsa_tot; ++l) {
        const int l_ring = (l == n_qsa_tot - 1) ? v2_mtp_ring : RING;
        v2_qsa_host[l].kv_ring_k = hs_alloc(size_t(l_ring) * kv_rb);
        v2_qsa_host[l].kv_ring_v = hs_alloc(size_t(l_ring) * kv_rb);
        v2_qsa_host[l].kv_row_bytes = int(kv_rb);
        v2_qsa_host[l].ring_cap = l_ring;
    }
    const size_t kpool_eb = v2_kpool_bf16 ? 2 : 4;
    for (int l = 0; l < n_qsa_tot; ++l) {
        int li = 0;
        for (int ii = 0, q = 0; ii <= L; ++ii)
            if (v2_layers[ii].is_qsa && q++ == l) {
                li = ii;
                break;
            }
        const size_t idx_pool_cap = size_t((v2_qsa_host[l].ring_cap + 3) / 4);
        v2_qsa_host[l].k_pool = hs_alloc(idx_pool_cap * 128 * kpool_eb);
        v2_qsa_host[l].k_raw_ring = reinterpret_cast<float *>(hs_alloc(16 * 128 * 4));
        v2_qsa_host[l].k_raw_tent = reinterpret_cast<float *>(hs_alloc(9 * 128 * 4));
        v2_qsa_host[l].kv_tent_k = hs_alloc(9 * kv_rb);
        v2_qsa_host[l].kv_tent_v = hs_alloc(9 * kv_rb);
        v2_qsa_host[l].idx_norm_k = v2_layers[li].idx_kn;
    }

    v2_gdn_host.resize(G);
    for (int i = 0; i < L; ++i) {
        if (v2_layers[i].is_qsa)
            continue;
        int g = v2_layers[i].gdn_idx;
        string a = main + "layers." + std::to_string(i) + ".linear_attn.";
        auto &st = v2_gdn_host[g];
        st.state = reinterpret_cast<float *>(hs_alloc(state_size * 4));
        st.conv_hist = reinterpret_cast<float *>(hs_alloc(conv_size * 4));
        st.conv_w = tensor<U16>(a + "conv1d.weight");
        st.in_a = tensor<U16>(a + "in_proj_a.weight");
        st.in_b = tensor<U16>(a + "in_proj_b.weight");
        st.dt_bias = tensor<U16>(a + "dt_bias");
        st.a_log = tensor<U16>(a + "A_log");
        st.norm_w = tensor<U16>(a + "norm.weight");
    }

    v2_ple_conv_hist = reinterpret_cast<float *>(hs_alloc(9ull * 4 * H * 4));
    v2_last_hc = reinterpret_cast<U16 *>(hs_alloc(4ull * H * 2));
    v2_draft_hc = reinterpret_cast<U16 *>(hs_alloc(4ull * H * 2));
    v2_cursor = reinterpret_cast<Cursor *>(hs_alloc(64));
    v2_ids = reinterpret_cast<int *>(hs_alloc(528 * 4));
    v2_top = reinterpret_cast<int *>(hs_alloc(528 * 4));
    v2_vote = reinterpret_cast<Verdict *>(hs_alloc(64));
    v2_rb_stats = reinterpret_cast<unsigned *>(hs_alloc(64));
    v2_bench_ids_ptr = reinterpret_cast<int *>(hs_alloc(512 * 4));
    v2_gdn_dev = reinterpret_cast<v2::V2GdnLayerState *>(hs_alloc(size_t(G) * sizeof(v2::V2GdnLayerState)));
    v2_qsa_dev = reinterpret_cast<v2::V2QsaLayerState *>(hs_alloc(size_t(n_qsa_tot) * sizeof(v2::V2QsaLayerState)));

    // Partition SCRATCHPAD
    const size_t sp_cap = scratchpad.at(0).bytes;
    size_t sp_at = (diag_used + 255ull) & ~255ull;
    auto sp_alloc = [&](size_t bytes) -> size_t {
        sp_at = (sp_at + 255ull) & ~255ull;
        require(sp_at + bytes <= sp_cap, "PDX2 SCRATCHPAD fixed alloc overflow");
        size_t off = sp_at;
        sp_at += bytes;
        return off;
    };

    v2_res_hc = scratch<U16>(0, sp_alloc(512ull * 4 * H * 2), 512ull * 4 * H * 2);
    v2_mtp_prev_hc = scratch<U16>(0, sp_alloc(512ull * 4 * H * 2), 512ull * 4 * H * 2);
    v2_ple_dev_buf = scratch<U16>(0, sp_alloc(512ull * H * 2), 512ull * H * 2);
    v2_ple_norm_v = scratch<float>(0, sp_alloc(9ull * 4 * H * 4), 9ull * 4 * H * 4);
    v2_target_h = scratch<float>(0, sp_alloc(512ull * H * 4), 512ull * H * 4);
    v2_draft_h = scratch<float>(0, sp_alloc(size_t(H) * 4), size_t(H) * 4);
    v2_mlp_carry_out = scratch<float>(0, sp_alloc(512ull * H * 4), 512ull * H * 4);
    v2_mlp_carry_inj = scratch<float>(0, sp_alloc(512ull * 4 * 4), 512ull * 4 * 4);
#ifdef PDX_SERVER
    sort_size = sampling::sort_bytes(stream);
    v2_hist_ptr = scratch<int>(0, sp_alloc(size_t(sampling::vocabulary) * 4), size_t(sampling::vocabulary) * 4);
    v2_params_ptr = scratch<void>(0, sp_alloc(256), 256);
    v2_draft_probs_ptr = scratch<float>(0, sp_alloc(8ull * sampling::hot_vocabulary * 4), 8ull * sampling::hot_vocabulary * 4);
    v2_draft_phys_ptr = scratch<int>(0, sp_alloc(256), 256);
#endif
    v2_best_tiles_ptr = scratch<void>(0, sp_alloc(4096ull * sizeof(Best)), 4096ull * sizeof(Best));
    v2_shared_off = (sp_at + 255ull) & ~255ull;

    size_t j_off = v2_shared_off;
    for (int g = 0; g < G; ++g) {
        size_t n_j = 9ull * conv_width * 4;
        size_t n_ab = 9ull * S.value_heads * sizeof(float2);
        v2_gdn_host[g].j_qkv = scratch<float>(0, j_off, n_j);
        j_off += n_j;
        v2_gdn_host[g].j_raw_qkv = scratch<float>(0, j_off, n_j);
        j_off += n_j;
        v2_gdn_host[g].j_ab = scratch<float2>(0, j_off, n_ab);
        j_off = (j_off + n_ab + 255ull) & ~255ull;
    }
    v2_gdn_journal_end = j_off;
    v2_logit_buf_ptr = scratch<float>(0, j_off, 9ull * 248320 * 4);
    j_off += 9ull * 248320 * 4;
#ifdef PDX_SERVER
    v2_sort_ws_ptr = scratch<char>(0, j_off, sort_size);
    j_off += (sort_size + 255ull) & ~255ull;
#endif
    v2_stage_off = j_off;

    v2_ckpt_bytes = size_t(G) * (state_size + conv_size) * 4 + 9ull * 4 * H * 4 + 2ull * 4ull * H * 2 + 256ull +
                    size_t(n_qsa_tot) * (16ull * 128 * 4 + 320ull * kv_rb + 48ull * 128 * kpool_eb);
    v2_ckpt_bytes = (v2_ckpt_bytes + 4095ull) & ~4095ull;
    require(v2_stage_off + (16ull << 20) <= sp_cap - v2_ckpt_bytes, "PDX2 SCRATCHPAD insufficient headroom");
    v2_ckpt_off = sp_cap - v2_ckpt_bytes;

    record_arena_entry("qsa_kv_and_kpool_and_gdn", "HYBRID_STATE", "persistent",
                       hybrid_state.at(0).offset, hs_at, 16);
    record_arena_entry("v2_scratch_and_checkpoint", "SCRATCHPAD", "runtime",
                       scratchpad.at(0).offset, sp_cap, 4096);

    CU(pdx::backend::memcpy_h2d(v2_gdn_dev, v2_gdn_host.data(), size_t(G) * sizeof(v2::V2GdnLayerState)));
    CU(pdx::backend::memcpy_h2d(v2_qsa_dev, v2_qsa_host.data(), size_t(n_qsa_tot) * sizeof(v2::V2QsaLayerState)));
}

void v2_reset() {
#ifdef PDX_SERVER
    CU(pdx::backend::memset_async(v2_hist_ptr, 0, size_t(sampling::vocabulary) * 4, stream));
#endif
    for (const auto &g : v2_gdn_host) {
        CU(pdx::backend::memset_async(g.state, 0, state_size * 4, stream));
        CU(pdx::backend::memset_async(g.conv_hist, 0, conv_size * 4, stream));
    }
    for (const auto &q : v2_qsa_host)
        CU(pdx::backend::memset_async(q.k_raw_ring, 0, 16 * 128 * 4, stream));
    CU(pdx::backend::memset_async(v2_ple_conv_hist, 0, 9ull * 4 * H * 4, stream));
    CU(pdx::backend::memset_async(v2_last_hc, 0, 4ull * H * 2, stream));
    CU(pdx::backend::memset_async(v2_draft_hc, 0, 4ull * H * 2, stream));
    CU(pdx::backend::memset_async(v2_cursor, 0, 64, stream));
    CU(pdx::backend::memset_async(v2_ple_tok_hist(), 0xFF, 2 * sizeof(int32_t), stream));
    host_last_tok = host_prev1 = host_prev2 = -1;
    CU(pdx::backend::stream_sync(stream));
}

template <class T>
T *v2_ws(size_t &off, size_t count, size_t limit) const {
    off = (off + 255ull) & ~255ull;
    size_t bytes = count * sizeof(T);
    require(off + bytes <= limit, "PDX2 transient stage workspace overflow");
    T *ptr = scratch<T>(0, off, bytes);
    off += bytes;
    return ptr;
}

void v2_hc_mix(U16 *res_hc, const U16 *w_norm, const int8_t *w_dn_w, const U16 *w_dn_s,
               const int8_t *w_up_w, const U16 *w_up_s, const U16 *w_inj,
               float *mixed_out, float *inject_out, int m, size_t ws_off, size_t ws_limit,
               const float *prev_block_out = nullptr, const float *prev_inject = nullptr) {
    float *xn = v2_ws<float>(ws_off, size_t(m) * 4 * H, ws_limit);
    float *lo = v2_ws<float>(ws_off, size_t(m) * S.hc_rank, ws_limit);
    v2::v2_hc_norm_k<<<dim3(4, m), 256, 0, stream>>>(res_hc, prev_block_out, prev_inject, w_norm, xn, H);
    const bool need_inj = (w_inj != nullptr && inject_out != nullptr);
    v2::v2_hc_down_k<<<dim3(need_inj ? 68 : 64, m), 128, 0, stream>>>(
        xn, w_dn_w, w_dn_s, lo, need_inj ? w_inj : nullptr, need_inj ? inject_out : nullptr, 4 * H, m);
    v2::v2_hc_up_collapse_k<<<dim3(H / 8, m), 256, 0, stream>>>(
        xn, lo, w_up_w, w_up_s, mixed_out, H, m);
}

void v2_project(Group g, int m, float *out, const float *raw, size_t ws_off, size_t ws_limit,
                int *pre_x = nullptr, float *pre_dx = nullptr) {
    auto &p = g.p;
    if (pre_x && pre_dx) {
        p.x = pre_x;
        p.dx = pre_dx;
    } else {
        size_t q8_bytes = size_t(m) * p.blocks * 128;
        size_t dx_bytes = size_t(m) * p.blocks * 4;
        p.x = v2_ws<int>(ws_off, (q8_bytes + 3) / 4, ws_limit);
        p.dx = v2_ws<float>(ws_off, (dx_bytes + 3) / 4, ws_limit);
    }
    p.output = out;
    p.cache_policy = (m == 1) ? v2_weight_cache_policy : 0;

    int m1_goal = profile.projection.split_k_m1_goal;
    int batch_goal = profile.projection.split_k_batch_goal;
    int goal = m >= 64 ? 1 : (m == 1 ? m1_goal : batch_goal);
    int rows_per_group = (m == 1) ? profile.projection.m1_threads : 128;
    int groups = 0;
    for (int i = 0; i < p.sections; ++i)
        groups += (p.section[i].rows + rows_per_group - 1) / rows_per_group;
    p.split = 1;
    while (p.split < profile.projection.split_k_max && groups * p.split < goal &&
           p.blocks % (2 * p.split) == 0)
        p.split *= 2;
    Geometry cfg{};
    CU(ops.configure_projection(p, m, cfg));
    p.workspace = cfg.workspace_bytes ? v2_ws<float>(ws_off, (cfg.workspace_bytes + 3) / 4, ws_limit) : nullptr;
    if (raw && !(pre_x && pre_dx))
        CU(ops.launch_projection(p, m, raw, g.diag, stream));
    else
        CU(ops.launch_prepared(p, m, cfg, stream));
}

void v2_ple(const V2Layer &vl, int m, int fixed_pos, bool commit_direct, size_t ws_off, size_t ws_limit) {
    if (pdxe.vram_active) {
        v2::V2PdxeVramParams vp{};
        vp.rows = pdxe.vram_rows;
        vp.mode = pdxe.hdr.mode;
        vp.row_bytes = pdxe.hdr.row_bytes;
        vp.eos_token_id = pdxe.eos_token_id;
        vp.heads_per = pdxe.heads_per;
        for (int k = 0; k < 3; ++k)
            vp.mults[k] = pdxe.mults[k];
        for (int h = 0; h < 16; ++h) {
            vp.head_offsets[h] = pdxe.head_offsets[h];
            vp.head_vocabs[h] = pdxe.head_vocabs[h];
        }
        v2::v2_pdxe_vram_gather_k<<<dim3(16, m), 32, 0, stream>>>(
            vp, v2_ids, v2_ple_tok_hist(), v2_ple_dev_buf, m);
    }
    float *emb_f32 = v2_ws<float>(ws_off, size_t(m) * H, ws_limit);
    v2::v2_bf16_to_f32_k<<<(size_t(m) * H + 255) / 256, 256, 0, stream>>>(v2_ple_dev_buf, emb_f32, m * H);

    float *key_raw = v2_ws<float>(ws_off, size_t(m) * 4 * H, ws_limit);
    float *val_raw = v2_ws<float>(ws_off, size_t(m) * H, ws_limit);
    float *normed = commit_direct ? v2_ws<float>(ws_off, size_t(m) * 4 * H, ws_limit) : v2_ple_norm_v;

    v2_project(vl.ple_key, m, key_raw, emb_f32, ws_off, ws_limit);
    v2_project(vl.ple_val, m, val_raw, emb_f32, ws_off, ws_limit);
    v2::v2_ple_gate_norm_k<<<dim3(4, m), 256, 0, stream>>>(
        key_raw, val_raw, v2_res_hc, vl.ple_norm_k, vl.ple_norm_q, vl.ple_norm_conv, key_raw, normed, H);
    v2::v2_ple_conv_combine_k<<<dim3((4 * H + 255) / 256, m), 256, 0, stream>>>(
        v2_res_hc, key_raw, normed, v2_ple_conv_hist, vl.ple_conv_w, v2_cursor, fixed_pos, m, 4 * H);
    if (commit_direct) {
        v2::v2_ple_commit_k<<<(size_t(m) * 4 * H + 255) / 256, 256, 0, stream>>>(
            v2_ple_conv_hist, normed, fixed_pos, nullptr, m, 4 * H, v2_ple_tok_hist(), v2_ids);
    }
}

void v2_gdn(const V2Layer &vl, const float *mixed_in, float *out, int m, size_t ws_off, size_t ws_limit) {
    const auto &st = v2_gdn_host.at(vl.gdn_idx);
    const bool commit_direct = (m > 9);
    float *raw = v2_ws<float>(ws_off, size_t(m) * qkvz, ws_limit);
    float2 *ab = commit_direct ? v2_ws<float2>(ws_off, size_t(m) * S.value_heads, ws_limit) : st.j_ab;
    {
        size_t in_off = ws_off;
        int *in_q8 = v2_ws<int>(in_off, size_t(m) * (H / 128) * 32, ws_limit);
        float *in_dx = v2_ws<float>(in_off, size_t(m) * (H / 128), ws_limit);
        int n_fwht = (H / 4 + 127) / 128;
        v2::v2_gdn_gates_k<<<dim3(S.value_heads + n_fwht, m), 128, 0, stream>>>(
            mixed_in, st.in_a, st.in_b, st.dt_bias, st.a_log, ab, vl.in.diag, in_q8, in_dx, H, m);
        v2_project(vl.in, m, raw, nullptr, in_off, ws_limit, in_q8, in_dx);
    }

    float *conv_out = commit_direct ? v2_ws<float>(ws_off, size_t(m) * conv_width, ws_limit) : st.j_qkv;
    v2::v2_gdn_conv_l2norm_k<<<dim3(conv_width / 128, m), 128, 0, stream>>>(
        raw, st.conv_hist, st.conv_w, conv_out, !commit_direct ? st.j_raw_qkv : nullptr,
        m, conv_width, qkvz, S.key_heads);
    if (commit_direct)
        v2::v2_gdn_conv_shift_k<<<(conv_width + 255) / 256, 256, 0, stream>>>(
            raw, st.conv_hist, m, conv_width, qkvz);

    float *outs = v2_ws<float>(ws_off, size_t(m) * value_width, ws_limit);
    v2::v2_gdn_scan_k<<<dim3(S.value_heads, 8), 128, 0, stream>>>(
        st.state, conv_out, ab, outs, m, conv_width, commit_direct);

    {
        int *out_q8 = v2_ws<int>(ws_off, size_t(m) * (value_width / 128) * 32, ws_limit);
        float *out_dx = v2_ws<float>(ws_off, size_t(m) * (value_width / 128), ws_limit);
        v2::v2_gdn_norm_gate_fwht_k<<<dim3((S.value_heads + 3) / 4, m), 128, 0, stream>>>(
            outs, raw, st.norm_w, vl.out.diag, out_q8, out_dx, m, S.value_heads, conv_width, qkvz);
        v2_project(vl.out, m, out, nullptr, ws_off, ws_limit, out_q8, out_dx);
    }
}

void v2_qsa(const V2Layer &vl, const float *mixed_in, float *out, int m, int fixed_pos, int mtp_offset,
            size_t ws_off, size_t ws_limit, int tent_slot = 0, bool keys_only = false) {
    const auto &qs = v2_qsa_host.at(vl.qsa_idx);
    const bool commit_direct = (m > 9);
    const int q_sub = (m > 64) ? 64 : m;
    const int n_splits = (m <= 9) ? 32 : 2;
    const int eff_ring = qs.ring_cap;
    const int pool_cap = (eff_ring + 3) / 4;

    float *raw = v2_ws<float>(ws_off, size_t(m) * 9216, ws_limit);
    float *q_out = v2_ws<float>(ws_off, size_t(m) * 4096, ws_limit);
    float *qk_buf = v2_ws<float>(ws_off, size_t(m) * 640, ws_limit);
    float *q_idx = v2_ws<float>(ws_off, size_t(m) * 512, ws_limit);
    void *k_pool_tent = v2_kpool_bf16 ? static_cast<void *>(v2_ws<U16>(ws_off, 6 * 128, ws_limit))
                                      : static_cast<void *>(v2_ws<float>(ws_off, 6 * 128, ws_limit));
    int *sel_counts = v2_ws<int>(ws_off, m, ws_limit);
    int *sel_keys = v2_ws<int>(ws_off, size_t(m) * 2064, ws_limit);

    {
        size_t in_off = ws_off;
        int *in_q8 = v2_ws<int>(in_off, size_t(m) * (H / 128) * 32, ws_limit);
        float *in_dx = v2_ws<float>(in_off, size_t(m) * (H / 128), ws_limit);
        int n_fwht = (H / 4 + 255) / 256;
        v2::v2_qsa_index_proj_k<<<dim3(640 / 8 + n_fwht, m), 256, 0, stream>>>(
            mixed_in, vl.idx_qk, qk_buf, vl.in.diag, in_q8, in_dx, m, H);
        v2_project(vl.in, m, raw, nullptr, in_off, ws_limit, in_q8, in_dx);
    }
    if (v2_kv_bits == 16) {
        v2::v2_qsa_prepare_heads_k<16><<<dim3(20, m), 256, 0, stream>>>(
            raw, vl.qn, vl.kn, v2_cursor, fixed_pos, mtp_offset, qs, q_out, m, tent_slot, commit_direct, eff_ring,
            active_mrope_thw);
    } else if (v2_kv_bits == 4) {
        v2::v2_qsa_prepare_heads_k<4><<<dim3(20, m), 256, 0, stream>>>(
            raw, vl.qn, vl.kn, v2_cursor, fixed_pos, mtp_offset, qs, q_out, m, tent_slot, commit_direct, eff_ring,
            active_mrope_thw);
    } else {
        v2::v2_qsa_prepare_heads_k<8><<<dim3(20, m), 256, 0, stream>>>(
            raw, vl.qn, vl.kn, v2_cursor, fixed_pos, mtp_offset, qs, q_out, m, tent_slot, commit_direct, eff_ring,
            active_mrope_thw);
    }

    int max_new_blks = (tent_slot + m + 3) / 4 + 1;
    if (v2_kpool_bf16) {
        v2::v2_qsa_idx_q_k<true><<<dim3(5 + max_new_blks, m), 128, 0, stream>>>(
            qk_buf, vl.idx_qn, qs, k_pool_tent, v2_cursor, fixed_pos, mtp_offset,
            q_idx, m, tent_slot, commit_direct, eff_ring);
    } else {
        v2::v2_qsa_idx_q_k<false><<<dim3(5 + max_new_blks, m), 128, 0, stream>>>(
            qk_buf, vl.idx_qn, qs, k_pool_tent, v2_cursor, fixed_pos, mtp_offset,
            q_idx, m, tent_slot, commit_direct, eff_ring);
    }
    if (commit_direct)
        v2::v2_qsa_idx_k_ring_update_k<<<std::min(m, 16), 128, 0, stream>>>(
            qk_buf, qs, v2_cursor, fixed_pos, mtp_offset, m);
    if (keys_only)
        return;

    int *out_q8 = v2_ws<int>(ws_off, size_t(m) * (value_width / 128) * 32, ws_limit);
    float *out_dx = v2_ws<float>(ws_off, size_t(m) * (value_width / 128), ws_limit);
    float *scores = v2_ws<float>(ws_off, size_t(q_sub) * pool_cap, ws_limit);
    float *part_m = v2_ws<float>(ws_off, size_t(q_sub) * 16 * n_splits, ws_limit);
    float *part_l = v2_ws<float>(ws_off, size_t(q_sub) * 16 * n_splits, ws_limit);
    float *part_o = v2_ws<float>(ws_off, size_t(q_sub) * 16 * n_splits * 256, ws_limit);

    for (int t0 = 0; t0 < m; t0 += q_sub) {
        int cur_m = std::min(q_sub, m - t0);
        int cur_fixed = (fixed_pos >= 0) ? (fixed_pos + t0) : -1;
        int cur_mtp_off = (fixed_pos >= 0) ? mtp_offset : (mtp_offset - t0);
        int cur_tent = commit_direct ? 0 : (tent_slot + t0);
        int grid_x = std::min(256, std::max(1, pool_cap / 8));
        if (v2_kpool_bf16) {
            v2::v2_qsa_score_blks_k<true><<<dim3(grid_x, cur_m), 256, 0, stream>>>(
                q_idx + size_t(t0) * 512, qs, k_pool_tent, v2_cursor, cur_fixed, cur_mtp_off,
                scores, cur_m, cur_tent, commit_direct, eff_ring);
        } else {
            v2::v2_qsa_score_blks_k<false><<<dim3(grid_x, cur_m), 256, 0, stream>>>(
                q_idx + size_t(t0) * 512, qs, k_pool_tent, v2_cursor, cur_fixed, cur_mtp_off,
                scores, cur_m, cur_tent, commit_direct, eff_ring);
        }
        v2::v2_qsa_topk_select_k<<<cur_m, 256, 0, stream>>>(
            scores, v2_cursor, cur_fixed, cur_mtp_off,
            sel_counts + t0, sel_keys + size_t(t0) * 2064, cur_m, eff_ring, 2064, commit_direct);
        if (!v2_qsa_topk_path.empty() && !v2_capturing_graph && vl.qsa_idx < (L - G) && (t0 + cur_m == m)) {
            int tl = cur_m - 1;
            int h_sc = 0;
            Cursor h_cur{};
            if (cur_fixed < 0)
                CU(pdx::backend::memcpy_d2h_async(&h_cur, v2_cursor, sizeof(Cursor), stream));
            CU(pdx::backend::memcpy_d2h_async(&h_sc, sel_counts + t0 + tl, sizeof(int), stream));
            CU(pdx::backend::stream_sync(stream));
            int base_p = (cur_fixed >= 0 ? cur_fixed : h_cur.pos) - cur_mtp_off;
            int qpos = base_p + tl;
            int live_old = commit_direct ? (base_p + cur_m - eff_ring) : (qpos - eff_ring + 1);
            int vis_st = (live_old > 0) ? live_old : 0;
            int fb = (vis_st + 3) >> 2;
            int eb = (qpos + 1) >> 2;
            int nv = eb - fb;
            if (h_sc > 0 && nv > 512) {
                std::vector<int> h_keys(static_cast<size_t>(h_sc));
                std::vector<float> h_scores(static_cast<size_t>(nv));
                CU(pdx::backend::memcpy_d2h_async(h_keys.data(), sel_keys + size_t(t0 + tl) * 2064,
                                                  size_t(h_sc) * sizeof(int), stream));
                CU(pdx::backend::memcpy_d2h_async(h_scores.data(), scores + size_t(tl) * pool_cap,
                                                  size_t(nv) * sizeof(float), stream));
                CU(pdx::backend::stream_sync(stream));
                record_qsa_topk_sample(vl.qsa_idx, qpos, fb, nv, h_sc, h_keys, h_scores);
            }
        }
        if (v2_kv_bits == 16) {
            v2::v2_qsa_attn_split_fast_k<16><<<dim3(2, cur_m, n_splits), 256, 0, stream>>>(
                q_out + size_t(t0) * 4096, qs, sel_counts + t0, sel_keys + size_t(t0) * 2064,
                v2_cursor, cur_fixed, cur_mtp_off, part_m, part_l, part_o, cur_m, cur_tent, eff_ring, 2064, n_splits, commit_direct);
        } else if (v2_kv_bits == 4) {
            v2::v2_qsa_attn_split_fast_k<4><<<dim3(2, cur_m, n_splits), 256, 0, stream>>>(
                q_out + size_t(t0) * 4096, qs, sel_counts + t0, sel_keys + size_t(t0) * 2064,
                v2_cursor, cur_fixed, cur_mtp_off, part_m, part_l, part_o, cur_m, cur_tent, eff_ring, 2064, n_splits, commit_direct);
        } else if (!commit_direct) {
            v2::v2_qsa_attn_split_fast_k<8><<<dim3(2, cur_m, n_splits), 256, 0, stream>>>(
                q_out + size_t(t0) * 4096, qs, sel_counts + t0, sel_keys + size_t(t0) * 2064,
                v2_cursor, cur_fixed, cur_mtp_off, part_m, part_l, part_o, cur_m, cur_tent, eff_ring, 2064, n_splits, false);
        } else {
            v2::v2_qsa_attn_split_k<<<dim3(2, cur_m, n_splits), 256, 0, stream>>>(
                q_out + size_t(t0) * 4096, qs, sel_counts + t0, sel_keys + size_t(t0) * 2064,
                v2_cursor, cur_fixed, cur_mtp_off, part_m, part_l, part_o, cur_m, cur_tent, commit_direct, eff_ring, 2064, n_splits);
        }
        v2::v2_qsa_attn_reduce_fwht_k<<<dim3(8, cur_m), 128, 0, stream>>>(
            part_m, part_l, part_o, raw + size_t(t0) * 9216, vl.out.diag,
            out_q8 + size_t(t0) * (value_width / 4), out_dx + size_t(t0) * (value_width / 128), cur_m, n_splits);
    }

    v2_project(vl.out, m, out, nullptr, ws_off, ws_limit, out_q8, out_dx);
}

void v2_moe(const V2Layer &vl, const float *mixed_in, float *out, int m, size_t ws_off, size_t ws_limit) {
    const int inter = S.moe_intermediate;
    const int sh_inter = S.shared_intermediate;
    const int pairs = m * S.top_k;

    float *logits_r = v2_ws<float>(ws_off, size_t(m) * S.num_experts, ws_limit);
    float *sh_gate = v2_ws<float>(ws_off, m, ws_limit);
    int *topk_ids = v2_ws<int>(ws_off, pairs, ws_limit);
    float *topk_w = v2_ws<float>(ws_off, pairs, ws_limit);

    int *x_q8 = v2_ws<int>(ws_off, size_t(m) * (H / 128) * 32, ws_limit);
    float *x_dx = v2_ws<float>(ws_off, size_t(m) * (H / 128), ws_limit);
    const int n_fwht = (H / 4 + 255) / 256;
    v2::v2_moe_router_logits_k<<<dim3(33 + n_fwht, m), 256, 0, stream>>>(
        mixed_in, vl.moe_gate, vl.sh_gate, logits_r, sh_gate, vl.exp_gu.diag, x_q8, x_dx, H, m);
    v2::v2_moe_topk_k<<<m, 256, 0, stream>>>(logits_r, topk_ids, topk_w);

    int *s_pairs = nullptr, *num_tiles = nullptr;
    v2::MoeWorkTile *tiles = nullptr;
    if (m >= 2) {
        int *b_cnt = v2_ws<int>(ws_off, 256, ws_limit);
        int *b_off = v2_ws<int>(ws_off, 257, ws_limit);
        s_pairs = v2_ws<int>(ws_off, pairs, ws_limit);
        num_tiles = v2_ws<int>(ws_off, 1, ws_limit);
        tiles = v2_ws<v2::MoeWorkTile>(ws_off, pairs + 256, ws_limit);
        v2::v2_moe_build_tiles_k<<<1, 256, 0, stream>>>(
            topk_ids, pairs, b_cnt, b_off, s_pairs, tiles, num_tiles, (m <= 9) ? 4 : 16);
    }

    float *sh_out = v2_ws<float>(ws_off, size_t(m) * H, ws_limit);
    int *sh_q8 = v2_ws<int>(ws_off, size_t(m) * (sh_inter / 128) * 32, ws_limit);
    float *sh_dx = v2_ws<float>(ws_off, size_t(m) * (sh_inter / 128), ws_limit);
    int *dn_q8 = v2_ws<int>(ws_off, size_t(pairs) * (inter / 128) * 32, ws_limit);
    float *dn_dx = v2_ws<float>(ws_off, size_t(pairs) * (inter / 128), ws_limit);

    {
        size_t gu_off = ws_off;
        float *sh_gu = v2_ws<float>(gu_off, size_t(m) * (2 * sh_inter), ws_limit);
        float *exp_gu = v2_ws<float>(gu_off, size_t(pairs) * (2 * inter), ws_limit);
        v2_project(vl.sh_gu, m, sh_gu, nullptr, gu_off, ws_limit, x_q8, x_dx);
        if (m == 1) {
            v2::launch_moe_active_gemm(vl.exp_gu.base, vl.exp_gu.stride, vl.exp_gu.scale_offset,
                                       topk_ids, x_q8, x_dx, exp_gu, pairs, vl.exp_gu.n,
                                       vl.exp_gu.blocks, vl.exp_gu.rate, false, stream, v2_weight_cache_policy);
        } else if (m <= 9) {
            v2::launch_moe_active_grouped(vl.exp_gu.base, vl.exp_gu.stride, vl.exp_gu.scale_offset,
                                          tiles, num_tiles, s_pairs, x_q8, x_dx, exp_gu, pairs, vl.exp_gu.n,
                                          vl.exp_gu.blocks, vl.exp_gu.rate, false, stream);
        } else {
            v2::launch_moe_grouped_gemm(vl.exp_gu.base, vl.exp_gu.stride, vl.exp_gu.scale_offset,
                                        tiles, num_tiles, s_pairs, x_q8, x_dx, exp_gu, pairs, vl.exp_gu.n,
                                        vl.exp_gu.blocks, vl.exp_gu.rate, false, stream);
        }
        int sh_blks = (m * (sh_inter / 4) + 127) / 128;
        int exp_blks = (pairs * (inter / 4) + 127) / 128;
        v2::v2_moe_both_swiglu_q8_k<<<sh_blks + exp_blks, 128, 0, stream>>>(
            sh_gu, vl.sh_dn.diag, sh_q8, sh_dx, m, sh_inter, sh_blks,
            exp_gu, vl.exp_dn.diag, dn_q8, dn_dx, pairs, inter);
    }

    v2_project(vl.sh_dn, m, sh_out, nullptr, ws_off, ws_limit, sh_q8, sh_dx);
    float *exp_dn = v2_ws<float>(ws_off, size_t(pairs) * H, ws_limit);
    if (m == 1) {
        v2::launch_moe_active_gemm(vl.exp_dn.base, vl.exp_dn.stride, vl.exp_dn.scale_offset,
                                   topk_ids, dn_q8, dn_dx, exp_dn, pairs, vl.exp_dn.n,
                                   vl.exp_dn.blocks, vl.exp_dn.rate, true, stream, v2_weight_cache_policy);
    } else if (m <= 9) {
        v2::launch_moe_active_grouped(vl.exp_dn.base, vl.exp_dn.stride, vl.exp_dn.scale_offset,
                                      tiles, num_tiles, s_pairs, dn_q8, dn_dx, exp_dn, pairs, vl.exp_dn.n,
                                      vl.exp_dn.blocks, vl.exp_dn.rate, true, stream);
    } else {
        v2::launch_moe_grouped_gemm(vl.exp_dn.base, vl.exp_dn.stride, vl.exp_dn.scale_offset,
                                    tiles, num_tiles, s_pairs, dn_q8, dn_dx, exp_dn, pairs, vl.exp_dn.n,
                                    vl.exp_dn.blocks, vl.exp_dn.rate, true, stream);
    }
    v2::v2_moe_reduce_combine_k<<<(size_t(m) * H + 255) / 256, 256, 0, stream>>>(
        exp_dn, topk_w, sh_out, sh_gate, out, m, H);
}

void v2_layer(const V2Layer &vl, U16 *res_hc, int m, int fixed_pos, int mtp_offset,
              bool is_prefill, bool wait_ple, bool &has_carry, bool fuse_mlp_combine) {
    const size_t ws_base = (m <= 9) ? v2_stage_off : v2_shared_off;
    const size_t ws_limit = v2_ckpt_off;

    if (vl.has_ple) {
        if (wait_ple && pdxe.active)
            CU(pdx::backend::stream_wait_event(stream, pdxe.ple_ready_ev));
        if (has_carry) {
            v2::v2_hc_combine_k<<<dim3(H / 256, m), 256, 0, stream>>>(
                res_hc, v2_mlp_carry_out, v2_mlp_carry_inj, m, H);
            has_carry = false;
        }
        v2_ple(vl, m, fixed_pos, is_prefill, ws_base, ws_limit);
    }

    size_t off = ws_base;
    float *attn_inj = v2_ws<float>(off, size_t(m) * 4, ws_limit);
    float *attn_out = v2_ws<float>(off, size_t(m) * H, ws_limit);
    {
        size_t aoff = off;
        float *attn_mixed = v2_ws<float>(aoff, size_t(m) * H, ws_limit);
        v2_hc_mix(res_hc, vl.attn_hc_norm, vl.attn_hc_dn_w, vl.attn_hc_dn_s, vl.attn_hc_up_w, vl.attn_hc_up_s,
                  vl.attn_hc_inj, attn_mixed, attn_inj, m, aoff, ws_limit,
                  has_carry ? v2_mlp_carry_out : nullptr, has_carry ? v2_mlp_carry_inj : nullptr);
        has_carry = false;
        if (vl.is_qsa)
            v2_qsa(vl, attn_mixed, attn_out, m, fixed_pos, mtp_offset, aoff, ws_limit);
        else
            v2_gdn(vl, attn_mixed, attn_out, m, aoff, ws_limit);
    }

    float *mlp_mixed = v2_ws<float>(off, size_t(m) * H, ws_limit);
    float *mlp_inj = fuse_mlp_combine ? v2_mlp_carry_inj : v2_ws<float>(off, size_t(m) * 4, ws_limit);
    float *mlp_out = fuse_mlp_combine ? v2_mlp_carry_out : v2_ws<float>(off, size_t(m) * H, ws_limit);
    v2_hc_mix(res_hc, vl.mlp_hc_norm, vl.mlp_hc_dn_w, vl.mlp_hc_dn_s, vl.mlp_hc_up_w, vl.mlp_hc_up_s,
              vl.mlp_hc_inj, mlp_mixed, mlp_inj, m, off, ws_limit, attn_out, attn_inj);
    v2_moe(vl, mlp_mixed, mlp_out, m, off, ws_limit);
    if (fuse_mlp_combine) {
        has_carry = true;
    } else {
        v2::v2_hc_combine_k<<<dim3(H / 256, m), 256, 0, stream>>>(res_hc, mlp_out, mlp_inj, m, H);
    }
}

void v2_embed_into_res(const int *tokens, int m) {
    size_t off = (m <= 9) ? v2_stage_off : v2_shared_off;
    float *emb = v2_ws<float>(off, size_t(m) * H, v2_ckpt_off);
    embeddings(tokens, m, emb);
    for (const auto &vs : chunk_vis_slices) {
        size_t tot = size_t(vs.count) * size_t(H);
        vis_scatter_bf16_to_f32_k<<<(tot + 255) / 256, 256, 0, stream>>>(
            emb, vs.dev_ptr, vs.offset, vs.count, H);
    }
    v2::v2_broadcast_streams_k<<<(size_t(m) * H + 255) / 256, 256, 0, stream>>>(emb, v2_res_hc, m, H);
}

void v2_final_mixer(int m, const float *prev_block_out = nullptr, const float *prev_inject = nullptr) {
    size_t off = (m <= 9) ? v2_stage_off : v2_shared_off;
    v2_hc_mix(v2_res_hc, v2_final_hc_norm, v2_final_hc_dn_w, v2_final_hc_dn_s,
              v2_final_hc_up_w, v2_final_hc_up_s, nullptr, v2_target_h, nullptr,
              m, off, v2_ckpt_off, prev_block_out, prev_inject);
}

void v2_target(int m, int fixed_pos, bool is_prefill, int layer_from = 0, int layer_to = -1,
               bool allow_sync = true, bool wait_ple = true) {
    if (layer_to < 0)
        layer_to = L;
    if (layer_from == 0)
        v2_embed_into_res(v2_ids, m);
    bool has_carry = false;
    for (int l = layer_from; l < layer_to; ++l) {
        const bool sync_after = allow_sync && (l + 1 < layer_to) &&
            ((is_prefill && (coexist.enabled || coexist.poll_interrupt) &&
              (coexist.enabled ? ((m >= 256) || v2_layers[l].is_qsa || v2_layers[l + 1].is_qsa)
                               : ((l + 1) % 2 == 0))) ||
             (!is_prefill && coexist.enabled && ((l + 1) % 8 == 0)));
        v2_layer(v2_layers[l], v2_res_hc, m, is_prefill ? fixed_pos : -1, 0,
                 is_prefill, wait_ple, has_carry, !sync_after);
        if (sync_after)
            sync_slice(is_prefill, coexist.enabled);
    }
    if (layer_to == L) {
        v2_final_mixer(m, has_carry ? v2_mlp_carry_out : nullptr, has_carry ? v2_mlp_carry_inj : nullptr);
    } else if (has_carry) {
        v2::v2_hc_combine_k<<<dim3(H / 256, m), 256, 0, stream>>>(v2_res_hc, v2_mlp_carry_out, v2_mlp_carry_inj, m, H);
    }
}

void v2_mtp_chunk(const int *tokens, const U16 *prev_hc, int m, int fixed_pos, int mtp_offset,
                  bool is_prefill, bool only, int tent_slot = 0) {
    size_t off = (m <= 9) ? v2_stage_off : v2_shared_off;
    const size_t limit = v2_ckpt_off;
    // Allocate mtp_hc FIRST so temporary pre-sum buffers reuse space after mtp_hc inside QSA/MoE!
    U16 *mtp_hc = v2_ws<U16>(off, size_t(m) * 4 * H, limit);
    {
        size_t foff = off;
        float *emb = v2_ws<float>(foff, size_t(m) * H, limit);
        float *n_emb = v2_ws<float>(foff, size_t(m) * H, limit);
        float *n_hid = v2_ws<float>(foff, size_t(m) * 4 * H, limit);
        float *fc_e = v2_ws<float>(foff, size_t(m) * H, limit);
        float *fc_h = v2_ws<float>(foff, size_t(m) * 4 * H, limit);

        embeddings(tokens, m, emb);
        v2::v2_mtp_prenorm_k<<<dim3(5, m), 256, 0, stream>>>(emb, prev_hc, en, hn, n_emb, n_hid, H);
        v2_project(v2_mtp_fc_emb, m, fc_e, n_emb, foff, limit);
        if (m * 4 >= 64 || m * 4 <= 9) {
            v2_project(v2_mtp_fc_hid, m * 4, fc_h, n_hid, foff, limit);
        } else {
            for (int s0 = 0; s0 < m * 4;) {
                int sm = std::min(9, m * 4 - s0);
                v2_project(v2_mtp_fc_hid, sm, fc_h + size_t(s0) * H, n_hid + size_t(s0) * H, foff, limit);
                s0 += sm;
            }
        }
        v2::v2_mtp_sum_hc_k<<<(size_t(m) * 4 * H + 255) / 256, 256, 0, stream>>>(fc_e, fc_h, mtp_hc, m, H);
    }

    const auto &vl = v2_layers[L];
    float *ai = v2_ws<float>(off, size_t(m) * 4, limit);
    float *ao = v2_ws<float>(off, size_t(m) * H, limit);
    {
        size_t loff = off;
        float *am = v2_ws<float>(loff, size_t(m) * H, limit);
        v2_hc_mix(mtp_hc, vl.attn_hc_norm, vl.attn_hc_dn_w, vl.attn_hc_dn_s, vl.attn_hc_up_w, vl.attn_hc_up_s,
                  only ? nullptr : vl.attn_hc_inj, am, only ? nullptr : ai, m, loff, limit);
        v2_qsa(vl, am, ao, m, fixed_pos, mtp_offset, loff, limit, tent_slot, only);
    }
    if (!only) {
        size_t loff = off;
        float *mm = v2_ws<float>(loff, size_t(m) * H, limit);
        float *mi = v2_ws<float>(loff, size_t(m) * 4, limit);
        float *mo = v2_ws<float>(loff, size_t(m) * H, limit);
        v2_hc_mix(mtp_hc, vl.mlp_hc_norm, vl.mlp_hc_dn_w, vl.mlp_hc_dn_s, vl.mlp_hc_up_w, vl.mlp_hc_up_s,
                  vl.mlp_hc_inj, mm, mi, m, loff, limit, ao, ai);
        v2_moe(vl, mm, mo, m, loff, limit);
        v2::v2_hc_combine_k<<<dim3(H / 256, m), 256, 0, stream>>>(mtp_hc, mo, mi, m, H);
        CU(pdx::backend::memcpy_d2d_async(v2_draft_hc, mtp_hc, 4ull * H * 2, stream));
        v2_hc_mix(mtp_hc, v2_mtp_hc_norm, v2_mtp_hc_dn_w, v2_mtp_hc_dn_s,
                  v2_mtp_hc_up_w, v2_mtp_hc_up_s, nullptr, v2_draft_h, nullptr, 1, off, limit);
    }
}

void v2_mtp(const int *tokens, const U16 *prev_hc, int m, int fixed_pos, int mtp_offset,
            bool is_prefill, bool only, int tent_slot = 0) {
    if (m == 0)
        return;
    // Handle exact edge case where base_pos == 0 chunk 0 has m == 64 -> m_mtp == 63 (< 64)!
    if (m > 9 && m < 64) {
        for (int t0 = 0; t0 < m;) {
            int sub = std::min(9, m - t0);
            int sub_pos = (fixed_pos >= 0) ? (fixed_pos + t0) : -1;
            int sub_off = (fixed_pos >= 0) ? mtp_offset : (mtp_offset - t0);
            v2_mtp_chunk(tokens + t0, prev_hc + size_t(t0) * 4 * H, sub, sub_pos, sub_off, true, only, tent_slot + t0);
            t0 += sub;
        }
        return;
    }
    v2_mtp_chunk(tokens, prev_hc, m, fixed_pos, mtp_offset, is_prefill, only, tent_slot);
}

void v2_commit(int m, bool include_mtp) {
    v2::v2_gdn_commit_all_k<<<dim3(S.value_heads, 8, G), 128, 0, stream>>>(v2_gdn_dev, v2_cursor, conv_width);
    v2::v2_gdn_commit_conv_all_k<<<dim3((conv_width + 255) / 256, G), 256, 0, stream>>>(v2_gdn_dev, v2_cursor, conv_width);
    const int n_qsa_tot = (L - G) + 1;
    const int n_commit = include_mtp ? n_qsa_tot : (n_qsa_tot - 1);
    const int mtp_idx = include_mtp ? (n_qsa_tot - 1) : -1;
    if (v2_kpool_bf16)
        v2::v2_qsa_commit_kv_k<true><<<n_commit, 256, 0, stream>>>(v2_qsa_dev, n_commit, v2_cursor, RING, mtp_idx);
    else
        v2::v2_qsa_commit_kv_k<false><<<n_commit, 256, 0, stream>>>(v2_qsa_dev, n_commit, v2_cursor, RING, mtp_idx);
    if (v2_layers[image_ple_layer_idx()].has_ple) {
        v2::v2_ple_commit_k<<<(size_t(9) * 4 * H + 255) / 256, 256, 0, stream>>>(
            v2_ple_conv_hist, v2_ple_norm_v, 0, v2_cursor, 0, 4 * H, v2_ple_tok_hist(), v2_ids);
    }
    (void)m;
}

int image_ple_layer_idx() const {
    for (int i = 0; i < L; ++i)
        if (v2_layers[i].has_ple)
            return i;
    return 0;
}

void v2_step_draft_range(int j0, int j1, bool hot) {
    if (j1 > j0)
        validate_speculative_mode(j1, hot);
    for (int j = j0; j < j1; ++j) {
        v2_mtp(v2_ids + j, j ? v2_draft_hc : v2_last_hc, 1, -1, 1 - j, false, false, j);
#ifdef PDX_SERVER
        if (config.temperature > 0) {
            auto reg = sampling::select_regime(config);
            int draft_rows = hot ? head.p.section[0].rows : head.p.rows;
            logits(v2_draft_h, 1, hot, false, nullptr, j);
            if (config.penalties())
                sampling::adjust(v2_logit_buf_ptr, draft_rows, 1, omap, v2_hist_ptr, v2_ids, j, params(), stream);
            sampling::finalize_probs(v2_logit_buf_ptr, v2_draft_probs_ptr + size_t(j) * draft_rows, draft_rows, 1,
                                     omap, params(), v2_sort_ws_ptr, sort_size, reg, stream);
            sampling::sample_from_probs(v2_draft_probs_ptr + size_t(j) * draft_rows, draft_rows, omap, params(),
                                        &v2_cursor->pos, 1u, uint32_t(j), v2_ids + j + 1, v2_draft_phys_ptr + j,
                                        v2_sort_ws_ptr, sort_size, stream);
            continue;
        }
#endif
        logits(v2_draft_h, 1, hot, false, v2_ids + j + 1, j);
    }
}

void v2_step_tail(int k, bool hot, bool keep_mtp_live = false) {
    int m = k + 1;
    const bool commit_mtp = (k != 0) || keep_mtp_live;
#ifdef PDX_SERVER
    if (config.temperature > 0 && k > 0) {
        auto reg = sampling::select_regime(config);
        int draft_rows = hot ? head.p.section[0].rows : head.p.rows;
        logits(v2_target_h, m, false, false, nullptr);
        if (config.penalties())
            sampling::adjust(v2_logit_buf_ptr, sampling::vocabulary, m, omap, v2_hist_ptr, v2_ids, 0, params(), stream);
        sampling::finalize_probs(v2_logit_buf_ptr, v2_logit_buf_ptr, sampling::vocabulary, m, omap, params(),
                                 v2_sort_ws_ptr, sort_size, reg, stream);
        sampling::verify_stochastic(v2_ids, v2_draft_phys_ptr, v2_draft_probs_ptr, draft_rows, v2_logit_buf_ptr, k,
                                    omap, params(), &v2_cursor->pos, v2_vote, v2_cursor, v2_sort_ws_ptr, sort_size,
                                    stream);
        v2::v2_shift_hc_k<<<(size_t(m) * 4 * H + 255) / 256, 256, 0, stream>>>(v2_last_hc, v2_res_hc, v2_mtp_prev_hc, m, 4 * H);
        v2_mtp(v2_ids, v2_mtp_prev_hc, m, -1, 1, false, true);
        if (config.penalties())
            sampling::count(v2_hist_ptr, v2_ids, m, &v2_cursor->count, stream);
        v2_commit(m, true);
        v2::v2_finish_step_hc_k<<<1, 256, 0, stream>>>(v2_cursor, v2_vote, v2_res_hc, v2_last_hc, v2_ids, 4 * H);
        return;
    }
#endif
    logits(v2_target_h, m, false, false, v2_top);
    ops.verify(v2_ids, v2_top, k, v2_vote, v2_cursor, stream);
    if (commit_mtp) {
        v2::v2_shift_hc_k<<<(size_t(m) * 4 * H + 255) / 256, 256, 0, stream>>>(v2_last_hc, v2_res_hc, v2_mtp_prev_hc, m, 4 * H);
        v2_mtp(v2_ids, v2_mtp_prev_hc, m, -1, 1, false, true);
    }
#ifdef PDX_SERVER
    if (config.penalties())
        sampling::count(v2_hist_ptr, v2_ids, m, &v2_cursor->count, stream);
#endif
    v2_commit(m, commit_mtp);
    v2::v2_finish_step_hc_k<<<1, 256, 0, stream>>>(v2_cursor, v2_vote, v2_res_hc, v2_last_hc, v2_ids, 4 * H);
}

void v2_overlap_pdxe(const int32_t *step_toks, int m) {
    if (!pdxe.active)
        return;
    CU(pdx::backend::event_sync(pdxe.ple_ready_ev));
    pdxe.gather_into_pinned(step_toks, m, host_prev1, host_prev2);
    size_t pay = size_t(m) * 4096ull;
    CU(pdx::backend::stream_wait_event(pdxe.h2d_stream, pdxe.ple_consumed_ev));
    CU(pdx::backend::memcpy_h2d_async(v2_ple_dev_buf, pdxe.pinned_ple, pay, pdxe.h2d_stream));
    h2d += pay;
    CU(pdx::backend::event_record(pdxe.ple_ready_ev, pdxe.h2d_stream));
}

void v2_advance_host_history(const int32_t *accepted, int count) {
    for (int i = 0; i < count; ++i) {
        host_prev2 = host_prev1;
        host_prev1 = host_last_tok;
        host_last_tok = accepted[i];
    }
}

void v2_clear_step_graphs() {
    CU(pdx::backend::stream_sync(stream));
    for (auto &kv : v2_step_graphs)
        for (auto ex : kv.second)
            if (ex)
                (void)pdx::backend::graph_exec_destroy(ex);
    v2_step_graphs.clear();
    for (auto &kv : v2_step_seg_graphs)
        for (auto ex : kv.second)
            if (ex)
                (void)pdx::backend::graph_exec_destroy(ex);
    v2_step_seg_graphs.clear();
}

uint64_t v2_step_graph_key(int k, bool hot, bool keep_mtp_live) const {
    const bool eff_mtp = (k != 0) || keep_mtp_live;
    return uint64_t(uint32_t(graph_key(k, hot, RING))) |
           (uint64_t(v2_weight_cache_policy & 0x7) << 32) |
           (uint64_t(v2_kpool_bf16 ? 1 : 0) << 35) |
           (uint64_t(v2_kv_bits & 0x1F) << 36) |
           (uint64_t(eff_mtp ? 1 : 0) << 41);
}

void v2_ensure_step_graph(int k, bool hot, bool keep_mtp_live = false) {
    int m = k + 1;
    uint64_t key = v2_step_graph_key(k, hot, keep_mtp_live);
    struct CaptureFlagGuard {
        bool &flag;
        explicit CaptureFlagGuard(bool &f) : flag(f) { flag = true; }
        ~CaptureFlagGuard() { flag = false; }
    };
    if (!coexist.enabled) {
        if (v2_step_graphs.find(key) != v2_step_graphs.end())
            return;
        std::array<pdx::backend::GraphExec, 3> triad{};
        auto cap = [&](int idx, auto &&fn) {
            CaptureFlagGuard cg(v2_capturing_graph);
            CU(pdx::backend::graph_begin_capture(stream));
            fn();
            pdx::backend::Graph g{};
            CU(pdx::backend::graph_end_capture(stream, &g));
            CU(pdx::backend::graph_instantiate(&triad[idx], g));
            CU(pdx::backend::graph_destroy(g));
        };
        if (k > 0)
            cap(0, [&]() { v2_step_draft_range(0, k, hot); });
        cap(1, [&]() { v2_target(m, -1, false, 0, 1, false, false); });
        cap(2, [&]() {
            v2_target(m, -1, false, 1, L, false, false);
            v2_step_tail(k, hot, keep_mtp_live);
        });
        v2_step_graphs.emplace(key, triad);
        return;
    }
    if (v2_step_seg_graphs.find(key) != v2_step_seg_graphs.end())
        return;
    std::vector<pdx::backend::GraphExec> segs;
    auto cap_seg = [&](auto &&fn) {
        CaptureFlagGuard cg(v2_capturing_graph);
        CU(pdx::backend::graph_begin_capture(stream));
        fn();
        pdx::backend::Graph g{};
        CU(pdx::backend::graph_end_capture(stream, &g));
        pdx::backend::GraphExec ex{};
        CU(pdx::backend::graph_instantiate(&ex, g));
        CU(pdx::backend::graph_destroy(g));
        segs.push_back(ex);
    };
    if (k > 0)
        cap_seg([&]() { v2_step_draft_range(0, k, hot); });
    cap_seg([&]() { v2_target(m, -1, false, 0, 1, false, false); });
    for (int lf = 1; lf < L; lf += 8) {
        int lt = std::min(L, lf + 8);
        cap_seg([&]() { v2_target(m, -1, false, lf, lt, false, false); });
    }
    cap_seg([&]() { v2_step_tail(k, hot, keep_mtp_live); });
    v2_step_seg_graphs.emplace(key, std::move(segs));
}

void v2_precapture_adaptive_graphs(int max_k, bool hot) {
    if (!v2_qsa_topk_path.empty())
        return;
    AdaptiveSpecController ctrl;
    ctrl.reset(max_k);
    for (int i = 0; i < ctrl.num_cands; ++i) {
        int ck = ctrl.cands[i];
        v2_ensure_step_graph(ck, ck != 0 && hot, max_k > 0);
    }
}

void v2_run_step_eager_or_graphed(int k, bool hot, bool use_graphs, Verdict &v, double *exec_sec_out = nullptr,
                                  bool keep_mtp_live = false) {
    if (!v2_qsa_topk_path.empty())
        use_graphs = false;
    int m = k + 1;
    if (!use_graphs) {
        auto t_exec0 = Clock::now();
        if (k > 0) {
            v2_step_draft_range(0, k, hot);
            if (pdxe.active) {
                CU(pdx::backend::memcpy_d2h_async(pdxe.pinned_ids, v2_ids + 1, size_t(k) * 4, stream));
                d2h += size_t(k) * 4;
                CU(pdx::backend::event_record(pdxe.ids_ready_ev, stream));
            }
            if (coexist.enabled)
                sync_slice(false, true);
        }
        v2_target(m, -1, false, 0, 1, coexist.enabled, false);
        if (pdxe.active) {
            int32_t step_toks[9] = {host_last_tok};
            if (k > 0) {
                CU(pdx::backend::event_sync(pdxe.ids_ready_ev));
                std::copy_n(pdxe.pinned_ids, k, step_toks + 1);
            }
            v2_overlap_pdxe(step_toks, m);
        }
        v2_target(m, -1, false, 1, L, coexist.enabled, pdxe.active);
        if (coexist.enabled)
            sync_slice(false, true);
        v2_step_tail(k, hot, keep_mtp_live);
        if (pdxe.active)
            CU(pdx::backend::event_record(pdxe.ple_consumed_ev, stream));
        CU(pdx::backend::memcpy_d2h_async(&v, v2_vote, sizeof(v), stream));
        CU(pdx::backend::stream_sync(stream));
        if (exec_sec_out)
            *exec_sec_out = std::chrono::duration<double>(Clock::now() - t_exec0).count();
        d2h += sizeof(v);
        v2_advance_host_history(v.ids, v.count);
        return;
    }

    v2_ensure_step_graph(k, hot, keep_mtp_live);
    uint64_t key = v2_step_graph_key(k, hot, keep_mtp_live);
    auto t_exec0 = Clock::now();
    if (!coexist.enabled) {
        auto &triad = v2_step_graphs.at(key);
        if (k > 0) {
            CU(pdx::backend::graph_launch(triad[0], stream));
            if (pdxe.active) {
                CU(pdx::backend::memcpy_d2h_async(pdxe.pinned_ids, v2_ids + 1, size_t(k) * 4, stream));
                CU(pdx::backend::event_record(pdxe.ids_ready_ev, stream));
                d2h += size_t(k) * 4;
            }
        }
        CU(pdx::backend::graph_launch(triad[1], stream));
        if (pdxe.active) {
            int32_t step_toks[9] = {host_last_tok};
            if (k > 0) {
                CU(pdx::backend::event_sync(pdxe.ids_ready_ev));
                std::copy_n(pdxe.pinned_ids, k, step_toks + 1);
            }
            v2_overlap_pdxe(step_toks, m);
            CU(pdx::backend::stream_wait_event(stream, pdxe.ple_ready_ev));
        }
        CU(pdx::backend::graph_launch(triad[2], stream));
        if (pdxe.active)
            CU(pdx::backend::event_record(pdxe.ple_consumed_ev, stream));
        CU(pdx::backend::memcpy_d2h_async(&v, v2_vote, sizeof(v), stream));
        CU(pdx::backend::stream_sync(stream));
        if (exec_sec_out)
            *exec_sec_out = std::chrono::duration<double>(Clock::now() - t_exec0).count();
        d2h += sizeof(v);
        v2_advance_host_history(v.ids, v.count);
        return;
    }

    const auto &segs = v2_step_seg_graphs.at(key);
    size_t idx = 0;
    if (k > 0) {
        CU(pdx::backend::graph_launch(segs[idx++], stream));
        if (pdxe.active) {
            CU(pdx::backend::memcpy_d2h_async(pdxe.pinned_ids, v2_ids + 1, size_t(k) * 4, stream));
            CU(pdx::backend::event_record(pdxe.ids_ready_ev, stream));
            d2h += size_t(k) * 4;
        }
        sync_slice(false, true);
    }
    CU(pdx::backend::graph_launch(segs[idx++], stream)); // L0
    if (pdxe.active) {
        int32_t step_toks[9] = {host_last_tok};
        if (k > 0) {
            CU(pdx::backend::event_sync(pdxe.ids_ready_ev));
            std::copy_n(pdxe.pinned_ids, k, step_toks + 1);
        }
        v2_overlap_pdxe(step_toks, m);
        CU(pdx::backend::stream_wait_event(stream, pdxe.ple_ready_ev));
    }
    for (; idx < segs.size(); ++idx) {
        CU(pdx::backend::graph_launch(segs[idx], stream));
        if (idx + 1 < segs.size())
            sync_slice(false, true);
    }
    if (pdxe.active)
        CU(pdx::backend::event_record(pdxe.ple_consumed_ev, stream));
    CU(pdx::backend::memcpy_d2h_async(&v, v2_vote, sizeof(v), stream));
    CU(pdx::backend::stream_sync(stream));
    if (exec_sec_out)
        *exec_sec_out = std::chrono::duration<double>(Clock::now() - t_exec0).count();
    d2h += sizeof(v);
    v2_advance_host_history(v.ids, v.count);
}

void v2_pref(const int *tokens, int m, int pos, bool use_mtp) {
    upload(v2_ids, tokens, m);
#ifdef PDX_SERVER
    if (config.penalties())
        sampling::count(v2_hist_ptr, v2_ids, m, nullptr, stream);
#endif
    v2_target(m, pos, m >= 64, 0, 1, coexist.enabled, false);
    if (pdxe.active && v2_layers[image_ple_layer_idx()].has_ple) {
        v2_overlap_pdxe(tokens, m);
        CU(pdx::backend::stream_wait_event(stream, pdxe.ple_ready_ev));
    }
    v2_target(m, pos, m >= 64, 1, L, coexist.enabled, false);
    if (pdxe.active && v2_layers[image_ple_layer_idx()].has_ple)
        CU(pdx::backend::event_record(pdxe.ple_consumed_ev, stream));

    if (use_mtp) {
        if (pos == 0) {
            if (m > 1)
                v2_mtp(v2_ids + 1, v2_res_hc, m - 1, 0, 0, m >= 64, true);
        } else {
            v2::v2_shift_hc_k<<<(size_t(m) * 4 * H + 255) / 256, 256, 0, stream>>>(
                v2_last_hc, v2_res_hc, v2_mtp_prev_hc, m, 4 * H);
            v2_mtp(v2_ids, v2_mtp_prev_hc, m, m >= 64 ? pos : -1, 1, m >= 64, true);
        }
    }
    if (m <= 9) {
        set_count(m);
        v2_commit(m, use_mtp && (pos > 0 || m > 1));
    }
    CU(pdx::backend::memcpy_d2d_async(v2_last_hc, v2_res_hc + size_t(m - 1) * 4 * H, 4ull * H * 2, stream));
    ops.advance(v2_cursor, m, stream);
    for (int i = 0; i < m; ++i) {
        host_prev2 = host_prev1;
        host_prev1 = tokens[i];
    }
}
