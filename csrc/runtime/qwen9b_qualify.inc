// Offline Qwen3.5-9B qualification. One populated background per process.
// Use the shipping dispatch table and the existing arena/checkpoint only.
static void qwen9b_check(const Runtime &r, int depth) {
    require(r.is_qwen9b && !r.use_replay && r.L == 32 && r.G == 24 && r.S.vocab_size == 248320 &&
            depth >= 4096 && depth <= r.RING && !r.config.penalties() && r.config.temperature == 0,
            "expected greedy Qwen3.5-9B and a valid qualification depth");
}

static void qwen9b_fill(Runtime &r, const Tokens &tokens, int end, bool draft) {
    r.reset();
    r.coexist.enabled = true;
    fill(r, tokens, end, draft);
    std::cerr << "prefix " << end << " / " << end << std::endl;
}

// Deliver the first output of a 512-token prompt extension, then decode
// another 64 tokens from it. This matches llama-server's predicted_n=65.
static void qwen9b_prompt(Runtime &r, Tokens &prompt, int k) {
    const int pos = r.RING - 72;
    const auto wall = std::chrono::system_clock::now();
    const auto begin = Clock::now();
    r.pref(prompt.data() + pos - 512, 512, pos - 512, k != 0);
    r.logits(r.last(), 1, false, false, r.ids());
    CU(pdx::backend::memcpy_d2h_async(&prompt.back(), r.ids(), sizeof(int), r.stream));
    CU(pdx::backend::stream_sync(r.stream));
    double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::cout << R"({"pp":512,"root":)" << prompt.back() << R"(,"k":)" << k
              << R"(,"seconds":)" << std::setprecision(12) << seconds << R"(,"unix_us":)"
              << std::chrono::duration_cast<std::chrono::microseconds>(wall.time_since_epoch()).count()
              << "}" << std::endl;
}

static void qwen9b_warm(Runtime &r, int k) {
    // Match the exact bound used by generate() at ring - 72 with 64 outputs.
    auto exec = r.graph(k, k != 0, r.RING + 1);
    CU(pdx::backend::graph_launch(exec, r.stream));
    r.reset();
}

void qwen9b_replay(Runtime &r, const std::vector<Row> &rows, int k) {
    qwen9b_check(r, r.RING);
    require(!r.coexist.enabled && (k == 0 || k == 6), "expected production Qwen replay at K=0 or K=6");
    auto prompt = gemma_inputs(rows, r.RING - 71);
    qwen9b_warm(r, k);
    qwen9b_fill(r, prompt, r.RING - 584, k != 0);
    r.coexist.enabled = false;
    gemma_cool_start(std::getenv("PDX_PANEL_HOTSPOT"), 45000);
    qwen9b_prompt(r, prompt, k);
    generate(r, prompt, 64, k, k != 0, true, true);
}

// Compare all 512 final hidden rows, committed GDN + convolution state,
// and the 512 new K/V rows of all eight trunk layers. Partition sizes
// describe incoming fragments, not arbitrary GPU dispatches.
static void qwen9b_partitions(Runtime &r, const Tokens &tokens) {
    int start = r.RING - 1024;
    Prefix saved(r, start);
    struct Capture {
        std::vector<uint8_t> bytes;
        std::vector<float> logits;
    };
    auto run = [&](std::initializer_list<int> blocks) {
        saved.copy(false);
        Capture c;
        size_t span = r.kv_row_bytes() * 512;
        c.bytes.resize(512 * r.H * 4 + size_t(r.G) * (r.state_size + r.conv_size) * 2 + 16 * span);
        size_t at = 0;
        auto copy = [&](const void *p, size_t n) {
            require(at + n <= c.bytes.size(), "Qwen partition capture extent");
            CU(pdx::backend::memcpy_d2h_async(c.bytes.data() + at, p, n, r.stream));
            at += n;
        };
        int pos = start;
        CanonicalPrefill input(512);
        auto submit = [&](int m) {
            r.pref(tokens.data() + pos, m, pos, false);
            copy(r.target_h(), size_t(m) * r.H * 4);
            pos += m;
        };
        for (int m : blocks)
            input.append(m, submit);
        input.flush(submit);
        require(pos == start + 512, "Qwen partition length");
        copy(r.hybrid<U16>(1), size_t(r.G) * r.state_size * 2);
        copy(r.hybrid<U16>(2), size_t(r.G) * r.conv_size * 2);
        for (int i = 0; i < r.L - r.G; ++i) {
            Kv bank = r.cache(i, false);
            copy(bank.raw_ptr(bank.k, start), span);
            copy(bank.raw_ptr(bank.v, start), span);
        }
        require(at == c.bytes.size(), "Qwen partition missing state");
        c.logits.resize(r.S.vocab_size);
        r.logits(r.last(), 1, false, true, nullptr);
        CU(pdx::backend::memcpy_d2h_async(c.logits.data(), r.logit_buffer(), c.logits.size() * 4, r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        return c;
    };
    auto compare = [&](const Capture &a, const Capture &b, const char *label) {
        auto hi = [](const auto &v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
        auto i = hi(a.logits), j = hi(b.logits);
        double pa = 0, pb = 0, term = 0;
        for (size_t t = 0; t < a.logits.size(); ++t) {
            double x = double(a.logits[t]) - a.logits[i], y = double(b.logits[t]) - b.logits[j];
            pa += std::exp(x);
            pb += std::exp(y);
            term += std::exp(x) * (x - y);
        }
        double kl = term / pa + std::log(pb / pa);
        require(std::isfinite(kl), "nonfinite Qwen partition logits");
        std::cout << R"({"partition":")" << label << R"(","pos":)" << start
                  << R"(,"bytes":)" << a.bytes.size() << R"(,"state_equal":)" << (a.bytes == b.bytes)
                  << R"(,"logits_equal":)" << !std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * 4)
                  << R"(,"top1_match":)" << (i == j) << R"(,"kl":)" << std::setprecision(12) << kl << "}" << std::endl;
    };
    auto single = run({512});
    compare(single, run({256, 256}), "halves");
    auto mixed = run({75, 9, 7, 421});
    compare(single, mixed, "mixed");
    compare(mixed, run({75, 9, 7, 421}), "mixed_repeat");
    saved.copy(false);
}

void qwen9b_depth(Runtime &r, const std::vector<Row> &rows) {
    qwen9b_check(r, r.RING);
    require(r.coexist.enabled && r.coexist.prefill_chunk == 512, "expected --coexist --prefill-chunk 512");
    auto tokens = gemma_inputs(rows, r.RING);
    for (int pos : {511, 4095}) {
        r.reset();
        check_rollback(r, tokens, pos);
    }
    for (int k : {0, 6})
        qwen9b_warm(r, k);
    // Exercise the other nine dispatches eagerly, exactly as in the
    // sweep below, before measuring steady-state driver residency.
    for (int k : {6, 1, 2, 4, 8})
        for (bool hot : {true, false}) {
            if (k == 6 && hot) continue;
            r.step(k, hot, r.RING + 1);
            r.reset();
        }
    r.graph(0, false, r.RING + 5); // final rollback at ring - 4
    qwen9b_fill(r, tokens, r.RING - 1024, true);
    qwen9b_partitions(r, tokens);
    int pos = r.RING - 72;
    r.pref(tokens.data() + pos - 952, 440, pos - 952, true);
    CU(pdx::backend::stream_sync(r.stream));
    Prefix prefix(r, pos - 512);
    Tokens prompt(tokens.begin(), tokens.begin() + pos + 1);
    r.coexist.enabled = r.coexist.poll_interrupt = false;
    qwen9b_prompt(r, prompt, 0);
    auto greedy = generate(r, prompt, 64, 0, false, true, true);
    int root = prompt.back();
    prefix.copy(false);
    qwen9b_prompt(r, prompt, 6);
    require(prompt.back() == root, "Qwen MTP prefill changed root");
    Prefix decode(r, pos);
    for (int k : {6, 1, 2, 4, 8})
        for (bool hot : {true, false}) {
            decode.copy(false);
            require(generate(r, prompt, 64, k, hot, k == 6 && hot, true) == greedy, "Qwen depth parity");
        }
    decode.copy(false);
    r.coexist.enabled = true;
    r.pref(tokens.data() + pos, 68, pos, false);
    check_rollback(r, tokens, r.RING - 4, 8, true);
    std::cout << R"({"done_ns":)" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                      Clock::now().time_since_epoch()).count() << "}" << std::endl;
}

// Keep the same 64-row trunk and dequantized Q8 keys and values. Replace
// only attention with row-by-row decode (FP32 probabilities and weighted
// accumulation instead of prefill's packed P8/V8). All 64 causal tail
// slots are already populated by prepare_heads before this callback.
void qwen9b_oracle(Runtime &r, const std::vector<Row> &rows, int depth, const char *path) {
    qwen9b_check(r, depth);
    auto tokens = gemma_inputs(rows, depth);
    qwen9b_fill(r, tokens, depth - 64, false);
    Prefix prefix(r, depth - 64);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    auto original = r.ops.launch_attention;
    std::vector<float> logits(size_t(8) * r.S.vocab_size);
    for (int pass = 0; pass < 2; ++pass) {
        prefix.copy(false);
        if (pass) {
            r.ops.launch_attention = [](Kv kv, const Query *q, const Cursor *cur, int offset, int pos, int m, bool mtp,
                                        Partial *parts, const float *raw, float *dst, AttnShape s, pdx::backend::Stream stream) {
                require(!mtp && !offset && m == 64 &&
                        size_t(s.query_heads) * attention_splits(pos + m) * sizeof(Partial) <=
                            pdx::backend::prefill_workspace_bytes(pos, m, s), "invalid Qwen oracle geometry");
                for (int i = 0; i < m; ++i)
                    pdx::backend::kernels::launch_attention_fn(kv, q + i * s.query_heads, cur, i, pos, 1, false, parts,
                        raw + i * s.gated_qkv(), dst + i * s.query_width(), s, stream);
            };
        }
        r.pref(tokens.data() + depth - 64, 64, depth - 64, false);
        r.ops.launch_attention = original;
        for (int i = 0; i < 64; i += 8) {
            r.logits(r.target_h() + i * r.H, 8, false, true, nullptr);
            CU(pdx::backend::memcpy_d2h_async(logits.data(), r.logit_buffer(), logits.size() * 4, r.stream));
            CU(pdx::backend::stream_sync(r.stream));
            out.write(reinterpret_cast<char *>(logits.data()), logits.size() * 4);
        }
    }
    out.close();
}
