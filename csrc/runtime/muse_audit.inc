// Host diagnostics for bounded, teacher-forced Muse replay. No extra device storage.
// Included inside pdx::runtime after Prefix and read_i32_tokens.
namespace muse_audit {
constexpr int rows = Runtime::MuseAudit::rows;
constexpr int root = 91, boundary = 75;
constexpr int teacher[] = {328, 76976, 200023, 6304, 26, 372, 1045, 12357, 328, 11981, 650, 26, 200008};

static void ids(const Tokens &seq) {
    std::cout << "[";
    for (size_t i = 0; i < seq.size(); ++i)
        std::cout << (i ? "," : "") << seq[i];
    std::cout << "]";
}

struct Snapshot {
    std::vector<muse::MuseKvRow2> trunk;
    std::vector<muse::MuseKvRow8> df;
    std::vector<U16> taps;
    Cursor cursor{};
    bool synced = false;
    int last = -1;

    void read(Runtime &r, int count, int tap_rows) {
        trunk.resize(size_t(r.L) * 2 * count);
        int df_count = std::min(root, count); // K=0 leaves DFlash at the prefill cursor.
        df.resize(muse::kDflashLayers * 2 * df_count);
        taps.resize(size_t(tap_rows) * 5 * r.H);
        auto read_kv = [&](const auto &layers, auto &dest, int n) {
            auto *dst = dest.data();
            for (const auto &l : layers) {
                for (int i = 0; i < 2; ++i) {
                    const auto *p = i ? l.kv_ring_v : l.kv_ring_k;
                    CU(pdx::backend::memcpy_d2h_async(dst, p, size_t(n) * sizeof(*p), r.stream));
                    dst += n;
                }
            }
        };
        read_kv(r.muse_attn_host, trunk, count);
        read_kv(r.muse_df_host, df, df_count);
        if (tap_rows) CU(pdx::backend::memcpy_d2h_async(taps.data(), r.muse_taps_bf16, taps.size() * sizeof(U16), r.stream));
        CU(pdx::backend::memcpy_d2h_async(&cursor, r.cursor(), sizeof(cursor), r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        require(cursor.pos == count, "Muse replay cursor drift");
        synced = r.muse_df_ctx_synced;
        last = r.host_last_tok;
    }

    void compare(const Snapshot &ref) const {
        require(cursor.pos == ref.cursor.pos, "Muse snapshot position");
        std::cout << "{\"pos\":" << cursor.pos << ",\"cursor_equal\":"
                  << (memcmp(&cursor, &ref.cursor, sizeof(cursor)) == 0 && synced == ref.synced)
                  << ",\"host_last_token\":" << last << ",\"host_last_equal\":" << (last == ref.last)
                  << ",\"dflash_synced\":" << synced;
        auto count_diff = [&](const auto &a, const auto &b, const char *name, int n) {
            size_t q = 0, scale = 0;
            int first = -1;
            for (size_t i = 0; i < a.size(); ++i) {
                q += memcmp(a[i].q, b[i].q, sizeof(a[i].q)) != 0;
                scale += memcmp(a[i].s, b[i].s, sizeof(a[i].s)) != 0;
                if (first < 0 && (q || scale))
                    first = int(i);
            }
            std::cout << ",\"" << name << "\":{\"rows\":" << a.size() << ",\"q_diff\":" << q
                      << ",\"fp16_scale_diff\":" << scale << ",\"first_layer\":"
                      << (first < 0 ? -1 : first / (2 * n)) << ",\"first_pos\":" << first % n << "}";
        };
        count_diff(trunk, ref.trunk, "trunk", cursor.pos);
        count_diff(df, ref.df, "dflash", std::min(root, cursor.pos));
        std::cout << ",\"tap_bytes\":" << 2 * taps.size() << ",\"tap_equal\":" << (taps == ref.taps) << "}";
    }
};

struct Layers {
    std::vector<float> raw, ctx;
    std::vector<U16> res;
    void arm(Runtime::MuseAudit &a, Runtime &r) {
        raw.resize(r.L * rows * 8704);
        ctx.resize(r.L * rows * 4096);
        res.resize(r.L * rows * r.H);
        a.raw = raw.data();
        a.ctx = ctx.data();
        a.res = res.data();
    }
    void compare(const Layers &ref, int begin, int end) const {
        auto first = [&](const auto &a, const auto &b, int width) {
            for (size_t l = 0; l < a.size() / (width * rows); ++l)
                for (int pos = begin; pos < end; ++pos) {
                    size_t start = (l * rows + pos) * width;
                    if (memcmp(a.data() + start, b.data() + start, width * sizeof(a[0]))) {
                        std::cout << "[" << l << "," << pos << "]";
                        return;
                    }
                }
            std::cout << "null";
        };
        std::cout << "{\"qkv\":";
        first(raw, ref.raw, 8704);
        std::cout << ",\"context\":";
        first(ctx, ref.ctx, 4096);
        std::cout << ",\"hidden\":";
        first(res, ref.res, muse::kHidden);
        std::cout << "}";
    }
};

static void root_token(Runtime &r, int id) {
    r.host_last_tok = id;
    r.upload(r.ids(), &r.host_last_tok, 1);
    r.muse_df_ctx_synced = false;
}

static size_t diffs(const std::vector<float> &a, const std::vector<float> &b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        n += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return n;
}
} // namespace muse_audit

static void muse_cache_isolate(Runtime &r, int argc, char **argv) {
    using namespace muse_audit;
    require(r.is_muse_dflash && (argc == 5 || (argc == 6 && string(argv[5]) == "partitions")),
            "muse-cache-isolate PROMPT.i32 PRIME.i32 [partitions]");
    auto prompt = read_i32_tokens(argv[3], r.S.vocab_size), prime = read_i32_tokens(argv[4], r.S.vocab_size);
    require(prompt.size() == root + 1 && prime.size() == boundary + 1 &&
            std::equal(prime.begin(), prime.end() - 1, prompt.begin()), "Muse cache fixture");
    const int vocab_n = r.S.vocab_size;
    Tokens map_ids(vocab_n), rank(vocab_n);
    CU(pdx::backend::memcpy_d2h_async(map_ids.data(), r.omap, size_t(vocab_n) * 4, r.stream));
    CU(pdx::backend::stream_sync(r.stream));
    std::vector<float> physical(vocab_n), logits(vocab_n), pref_ref;
    std::vector<std::vector<float>> ref_steps(13);
    Layers oracle, standard, other;
    Snapshot initial, pref_oracle, pref_standard, ref_kv[13];
    std::cout.precision(17);

    auto run = [&](bool legacy, string arm, int writes, int batch, bool serial_k = false) {
        check_stop();
        r.reset();
        Runtime::MuseAudit audit;
        audit.legacy_splits = legacy;
        audit.serial_k = serial_k;
        r.muse_audit = &audit;
        bool partition = arm[0] == 'm';
        Layers &state = arm == "single" ? oracle : (arm == "fresh" ? standard : other);
        if (!partition)
            state.arm(audit, r);
        std::cout << "{\"policy\":\"" << (legacy ? "legacy" : "fixed") << "\",\"arm\":\"" << arm
                  << "\",\"projection_split_forced_one\":" << serial_k;
        std::vector<U16> all_taps(size_t(root) * 5 * r.H);
        int pos = 0, last = -1;
        auto pref = [&](int m) {
            check_stop();
            audit.pos = pos;
            last = r.muse_pref(prompt.data() + pos, m, pos, true);
            if (!partition)
                CU(pdx::backend::memcpy_d2h_async(all_taps.data() + size_t(pos) * 5 * r.H, r.muse_taps_bf16,
                                                   size_t(m) * 5 * r.H * sizeof(U16), r.stream));
            pos += m;
        };
        if (writes >= 0) {
            pref(64);
            pref(11);
            if (writes == 0) {
                initial.read(r, boundary, 11);
            } else {
                Prefix ckpt(r, boundary);
                r.muse_audit = nullptr;
                root_token(r, prime.back());
                Tokens prior;
                for (int i = 0; i < writes; ++i) {
                    MuseVerdict vote{};
                    r.muse_run_step(0, false, vote);
                    prior.push_back(vote.ids[0]);
                }
                ckpt.copy(false);
                r.muse_audit = &audit;
                Snapshot restored;
                restored.read(r, boundary, 11);
                std::cout << ",\"prior_ids\":";
                ids(prior);
                std::cout << ",\"restored\":";
                restored.compare(initial);
            }
            pref(9);
            pref(7);
        } else {
            while (pos < root)
                pref(std::min(batch, root - pos));
        }
        size_t off = r.muse_stage_off;
        float *buf = r.muse_ws<float>(off, vocab_n);
        r.muse_logits_into(r.v2_target_h + last * r.H, 1, false, true, buf, nullptr, 0, off);
        CU(pdx::backend::memcpy_d2h_async(logits.data(), buf, size_t(vocab_n) * 4, r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        if (arm == "single")
            pref_ref = logits;
        std::cout << ",\"prefill_logit_diff\":" << diffs(logits, pref_ref);
        if (!partition) {
            Snapshot pref_state;
            pref_state.read(r, root, last + 1);
            pref_state.taps = std::move(all_taps);
            if (arm == "single")
                pref_oracle = pref_state;
            if (arm == "fresh")
                pref_standard = pref_state;
            std::cout << ",\"prefill_vs_single\":";
            pref_state.compare(pref_oracle);
            std::cout << ",\"layers_vs_single\":";
            state.compare(oracle, 0, root);
            if (writes >= 0) {
                std::cout << ",\"prefill_vs_fresh\":";
                pref_state.compare(pref_standard);
                std::cout << ",\"layers_vs_fresh\":";
                state.compare(standard, 0, root);
            }
            root_token(r, prompt.back());
            std::cout << ",\"steps\":[";
            for (int step = 0; step < 13; ++step) {
                check_stop();
                audit.pos = root + step;
                audit.scores = physical.data();
                MuseVerdict v{};
                r.muse_run_step(0, false, v);
                for (int i = 0; i < vocab_n; ++i) {
                    logits[map_ids[i]] = physical[i];
                    rank[i] = i;
                }
                if (arm == "single")
                    ref_steps[step] = logits;
                std::partial_sort(rank.begin(), rank.begin() + 5, rank.end(), [&](int i, int j) {
                    return logits[i] > logits[j] || (logits[i] == logits[j] && i < j);
                });
                require(v.ids[0] == rank[0], "Muse replay argmax mismatch");
                std::cout << (step ? "," : "") << "{\"id\":" << v.ids[0] << ",\"top5\":[";
                for (int i = 0; i < 5; ++i)
                    std::cout << (i ? "," : "") << "[" << rank[i] << "," << logits[rank[i]] << "]";
                std::cout << "],\"logit_372\":" << logits[372] << ",\"logit_200008\":" << logits[200008]
                          << ",\"margin\":" << double(logits[372]) - logits[200008]
                          << ",\"logits_different_vs_single\":" << diffs(logits, ref_steps[step]) << ",\"layers_vs_single\":";
                state.compare(oracle, audit.pos, audit.pos + 1);
                Snapshot decoded;
                decoded.read(r, audit.pos + 1, 0);
                require(!decoded.synced && decoded.last == v.ids[0], "Muse replay decode cursor");
                if (arm == "single")
                    ref_kv[step] = decoded;
                std::cout << ",\"kv_vs_single\":";
                decoded.compare(ref_kv[step]);
                std::cout << "}";
                root_token(r, teacher[step]);
            }
            std::cout << "]";
        }
        std::cout << "}\n" << std::flush;
        r.muse_audit = nullptr;
    };
    for (bool legacy : {true, false}) {
        run(legacy, "single", -1, 1);
        run(legacy, "fresh", -1, 64);
        run(legacy, "split", 0, 0);
        for (int n : {1, 16, 17})
            run(legacy, "w" + std::to_string(n), n, 0);
        if (legacy)
            run(true, "split_serial", 0, 0, true);
    }
    if (argc == 6) {
        for (int n = 2; n <= 16; ++n)
            run(false, "m" + std::to_string(n), -1, n);
        run(false, "m64", -1, 64);
    }
}

// CLI-only host backup of precisely the circular slots a trial can write,
// including the part wrapping through slot zero. Verify all bytes after each
// restore, outside the timed region. Never use the session checkpoint slab.
struct MuseSeed {
    Runtime &r;
    std::vector<std::pair<void *, std::vector<uint8_t>>> seed;
    void save(void *ptr, size_t n) {
        seed.emplace_back(ptr, std::vector<uint8_t>(n));
        CU(pdx::backend::memcpy_d2h_async(seed.back().second.data(), ptr, n, r.stream));
    }
    MuseSeed(Runtime &runtime, int shared, int n) : r(runtime) {
        if (n == 0) return;
        auto rows_at_wrap = [&](auto *ptr, int capacity) {
            int start = shared % capacity, hi = std::min(n, capacity - start);
            save(ptr + start, hi * sizeof(*ptr));
            if (hi < n)
                save(ptr, (n - hi) * sizeof(*ptr));
        };
        save(r.cursor(), sizeof(Cursor));
        for (const auto &l : r.muse_attn_host) {
            rows_at_wrap(l.kv_ring_k, l.ring_cap);
            rows_at_wrap(l.kv_ring_v, l.ring_cap);
        }
        for (const auto &l : r.muse_df_host) {
            rows_at_wrap(l.kv_ring_k, muse::kSwaWindow);
            rows_at_wrap(l.kv_ring_v, muse::kSwaWindow);
        }
        CU(pdx::backend::stream_sync(r.stream));
    }
    void restore() const {
        check_stop();
        r.reset();
        std::vector<uint8_t> check;
        for (const auto &part : seed) {
            check.resize(part.second.size());
            CU(pdx::backend::memcpy_h2d_async(part.first, part.second.data(), check.size(), r.stream));
            CU(pdx::backend::memcpy_d2h_async(check.data(), part.first, check.size(), r.stream));
            CU(pdx::backend::stream_sync(r.stream));
            require(check == part.second, "Muse benchmark state restore");
        }
    }
};

// Exercise the actual checkpoint, overwrite guard and decoder. At large
// depths, share only an immutable prefix ending 63 tokens BEFORE the cache
// boundary. The reference does not restore the session checkpoint. The
// 63-token lead-in also shifts the final batch partition on every cache hit.
static void muse_cache_parity(Runtime &r, int argc, char **argv, bool nested = false) {
    using namespace muse_audit;
    require(r.is_muse_dflash && argc == 7, "muse-cache-parity PROMPT.i32 PRIME.i32 0|4|both DEPTH");
    Tokens prompt = read_i32_tokens(argv[3], r.S.vocab_size), prime = read_i32_tokens(argv[4], r.S.vocab_size);
    require(prompt.size() == root + 1 && prime.size() == boundary + 1 &&
            std::equal(prime.begin(), prime.end() - 1, prompt.begin()), "Muse cache fixture");
    int depth = std::stoi(argv[6]);
    require(depth == boundary || depth == muse::kSwaWindow - 1 || depth == r.RING - 1, "Muse cache depth");
    string mode = argv[5];
    require(mode == "0" || mode == "4" || mode == "both", "Muse cache K");
    bool deep = depth != boundary;
    int shared = deep ? depth - 63 : 0;
    Tokens seq(depth + 65), overwrite(2048);
    for (int i = 0; i < depth; ++i)
        seq[i] = prime[i % boundary];
    for (int i = depth; i < depth + 65; ++i)
        seq[i] = prompt[boundary + (i - depth) % 16];
    for (int i = 0; i < 2048; ++i)
        overwrite[i] = prime[(boundary + i) % prime.size()];

    if (!nested) {
        r.reset();
        fill(r, seq, shared, true);
    }
    MuseSeed seed(r, shared, deep ? 160 : 0);
    auto decode = [&](int k) {
        root_token(r, prompt.back());
        Tokens out;
        while (out.size() < 13) {
            check_stop();
            MuseVerdict v{};
            r.muse_run_step(k, k != 0, v);
            for (int i = 0; i < v.count && out.size() < 13; ++i) {
                out.push_back(v.ids[i]);
                if (out.back() == 200008 || out.back() == 200001)
                    return out;
            }
        }
        return out;
    };
    auto emit = [&](const Tokens &out) {
        std::cout << "{\"committed_ids\":";
        ids(out);
        std::cout << ",\"finish_reason\":\"" << (out.back() == 200008 || out.back() == 200001 ? "stop" : "length") << "\"}";
    };
    std::map<int, std::unique_ptr<MuseSeed>> misses;
    for (int k : {0, 4}) {
        if (mode != "both" && mode != std::to_string(k))
            continue;
        for (int suffix : {1, 7, 9, 16, 65}) {
            seed.restore();
            r.muse_pref(seq.data() + shared, depth + suffix - shared, shared, true);
            Tokens fresh = decode(k);
            for (int w : {1, 9, 16, 17, 64, 128, 2047, 2048}) {
                if (deep && w != 16 && w != 17)
                    continue;
                seed.restore();
                r.muse_pref(seq.data() + shared, depth - shared, shared, true);
                Prefix checkpoint(r, depth);
                bool hit = checkpoint.can_restore(depth + w);
                if (!hit && w >= 2047 && misses.count(w)) {
                    misses.at(w)->restore();
                } else {
                    r.muse_pref(overwrite.data(), w, depth, true);
                    if (!hit && w >= 2047)
                        misses[w] = std::make_unique<MuseSeed>(r, 0, 2048);
                }
                Cursor cur{};
                CU(pdx::backend::memcpy_d2h_async(&cur, r.cursor(), sizeof(cur), r.stream));
                CU(pdx::backend::stream_sync(r.stream));
                require(cur.pos == depth + w && hit == checkpoint.can_restore(cur.pos), "prior write cursor");
                if (hit) {
                    checkpoint.copy(false);
                    for (int m, i = 0; i < suffix; i += m) {
                        m = chunk(suffix - i);
                        r.muse_pref(seq.data() + depth + i, m, depth + i, true);
                    }
                } else {
                    seed.restore();
                    r.muse_pref(seq.data() + shared, depth + suffix - shared, shared, true);
                }
                Tokens cached = decode(k);
                std::cout << "{\"prior_writes\":" << w << ",\"k\":" << k << ",\"suffix\":" << suffix
                          << ",\"checkpoint_position\":" << depth << ",\"shared_fixture_tokens\":" << shared
                          << ",\"cached_tokens\":" << (hit ? depth : 0) << ",\"fresh\":";
                emit(fresh);
                std::cout << ",\"cached\":";
                emit(cached);
                std::cout << "}\n" << std::flush;
                require(fresh == cached, "Muse cache parity divergence");
            }
        }
    }
    if (nested)
        seed.restore();
}

static void muse_trace_projections(Runtime &r) {
    require(r.is_muse_dflash, "muse-projections requires Muse");
    Runtime::MuseTrace timer(0);
    const auto &ml = r.muse_layers[0];
    for (int m : {1, 4, 5, 8, 10, 16}) {
        auto measure = [&](const char *name, Group g) {
            const int k = g.p.blocks * 128;
            size_t off = r.muse_stage_off;
            std::vector<float> host(size_t(m) * k);
            for (size_t i = 0; i < host.size(); ++i)
                host[i] = float(int(i % 127) - 63) / 64;
            auto *x = r.muse_ws<float>(off, host.size());
            auto *out = r.muse_ws<float>(off, size_t(m) * g.p.rows);
            CU(pdx::backend::memcpy_h2d_async(x, host.data(), host.size() * sizeof(float), r.stream));
            r.muse_project(g, m, out, x, off);
            CU(pdx::backend::stream_sync(r.stream));
            for (int rep = 0; rep < 7; ++rep) {
                check_stop();
                timer.begin(r.stream);
                r.muse_project(g, m, out, x, off);
                timer.mark(r.stream, name);
                if (r.coexist.enabled)
                    r.sync_slice(false, true);
                else
                    CU(pdx::backend::stream_sync(r.stream));
                double wall = timer.elapsed(timer.start);
                std::cout << "{\"trace\":\"projection\",\"unix_us\":" << timer.unix_us
                          << ",\"m\":" << m << ",\"name\":\"" << name << "\",\"n\":" << g.p.rows
                          << ",\"k\":" << k << ",\"rep\":" << rep << ",\"coexist\":" << int(r.coexist.enabled)
                          << ",\"gpu_ms\":" << timer.interval(1) << ",\"host_ms\":" << wall << "}\n";
            }
        };
        measure("gate_up", ml.mlp_gu);
        measure("down", ml.mlp_dn);
        measure("qkv", ml.attn_in);
        measure("out", ml.attn_out);
    }
}

static void muse_trace_run(Runtime &r, int argc, char **argv) {
    require(r.is_muse_dflash && argc >= 5, "muse-trace TOKENS.i32 N [K ... | nested PROMPT.i32 PRIME.i32]");
    Tokens source = read_i32_tokens(argv[3], r.S.vocab_size);
    int n = std::stoi(argv[4]);
    bool nested = argc > 5 && string(argv[5]) == "nested";
    require(source.size() <= size_t(r.RING) && n > 0 && n <= 512, "invalid Muse trace dimensions");
    Tokens depths, ks;
    if (nested) {
        require(r.coexist.enabled && argc == 8 && source.size() == 65536, "nested requires --coexist and 65536 tokens");
        Tokens prime = read_i32_tokens(argv[7], r.S.vocab_size);
        require(prime.size() == 76, "invalid prime for nested Muse trace");
        for (size_t i = 0; i < source.size(); ++i)
            require(source[i] == prime[i % 75], "nested trace requires cyclic 75-token prime");
        depths = {512, 4096, 32768, 65536};
    } else {
        depths = {int(source.size()) - 1};
        for (int i = 5; i < argc; ++i)
            ks.push_back(std::stoi(argv[i]));
    }
    if (ks.empty()) ks = {0, 4};
    const bool original = r.coexist.enabled;
    r.reset();
    int pos = 0;
    for (int depth : depths) {
        while (pos < depth) {
            check_stop();
            if (nested && pos == 65472) {
                char both[] = "both", boundary[] = "65535";
                char *args[] = {nullptr, nullptr, nullptr, argv[6], argv[7], both, boundary};
                muse_cache_parity(r, 7, args, true);
            }
            int m = std::min(64, depth - pos);
            r.muse_pref(source.data() + pos, m, pos, pos + m > depth - muse::kSwaWindow);
            pos += m;
            if (original || pos % 1024 == 0 || pos == depth)
                r.sync_slice(true, original);
            if (pos % 2048 == 0)
                std::cout << "{\"trace\":\"prefill\",\"pos\":" << pos << "}\n" << std::flush;
        }
        MuseSeed state(r, depth, n + 16);
        Tokens prompt(source.begin(), source.begin() + depth);
        prompt.push_back(source[depth % source.size()]);
        Runtime::MuseTrace trace(depth);
        for (bool paced : {false, true}) {
            if (!nested && original != paced)
                continue;
            r.coexist.enabled = paced;
            for (int k : ks) {
                Tokens control;
                for (int trial : {-1, 0, 1}) {
                    state.restore();
                    muse_audit::root_token(r, prompt.back());
                    CU(pdx::backend::stream_sync(r.stream));
                    trace.pos = depth;
                    if (trial == 1) r.muse_trace = &trace;
                    std::cout << "{\"trace\":\"begin\",\"pos\":" << pos << ",\"k\":" << k
                              << ",\"coexist\":" << int(paced) << ",\"instrumented\":" << (trial == 1)
                              << ",\"warmup\":" << (trial < 0) << "}\n" << std::flush;
                    auto out = generate(r, prompt, trial < 0 ? 2 : n, k, k != 0, true, true);
                    r.muse_trace = nullptr;
                    if (trial == 0) control = out;
                    if (trial == 1) require(control == out, "traced and untraced output mismatch");
                }
            }
        }
        r.coexist.enabled = original;
        state.restore();
    }
}
