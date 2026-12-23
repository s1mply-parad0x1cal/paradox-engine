// Offline qualification only. Each prefill consumes actual token IDs from
// the frozen panel and synchronizes before host timestamps or state checks.
void gemma_append(Runtime &r, const Tokens &tokens, int end, int limit = 512) {
    require(r.gemma_pos <= end && end <= int(tokens.size()) && end <= r.RING, "invalid Gemma prefix");
    while (r.gemma_pos < end) {
        check_stop();
        int start = r.gemma_pos, m = std::min(limit, end - start);
        r.gemma_pref(tokens.data() + start, m, start);
        CU(pdx::backend::stream_sync(r.stream));
        if (end > 2048)
            std::cerr << "prefix " << r.gemma_pos << " / " << end << "\n";
    }
}

Tokens gemma_inputs(const std::vector<Row> &rows, int count) {
    Tokens tokens;
    while (int(tokens.size()) < count)
        for (const auto &row : rows)
            tokens.insert(tokens.end(), row.ids.begin(), row.ids.end());
    tokens.resize(count);
    return tokens;
}

// Compare persistent state, including every SWA slot that could be
// overwritten by a 9-row verify, the live global slots and final hidden.
std::vector<uint8_t> gemma_snapshot(Runtime &r, int pos) {
    std::vector<uint8_t> buf;
    auto append = [&](const void *src, size_t n) {
        size_t at = buf.size();
        buf.resize(at + n);
        CU(pdx::backend::memcpy_d2h_async(buf.data() + at, src, n, r.stream));
        CU(pdx::backend::stream_sync(r.stream));
    };
    append(r.last(), r.H * 4);
    append(r.hist(), gemma::vocab * 4);
    append(r.cursor(), sizeof(int));
    for (int i = 0; i < r.L; ++i) {
        auto a = gemma_attn::layout(r.gemma_cache, i, false);
        int start = pos % a.capacity;
        int n = std::min(a.capacity - start, 9);
        append(a.ring + size_t(start) * a.bytes, n * a.bytes);
        if (n < 9)
            append(a.ring, (9 - n) * a.bytes);
    }
    return buf;
}

void gemma_check(Runtime &r, const std::vector<Row> &rows) {
    // The last rollback trial poisons nine global slots starting at 2046.
    require(r.RING >= 2055, "gemma-check requires at least 2055 positions");
    Tokens tokens = gemma_inputs(rows, 4096);
    auto original = r.config;
    sampling::Params p{};
    p.presence = .6f;
    p.repetition = 1.07f;
    p.frequency = .04f;
    r.configure_sampler(p);
    for (int pos : {31, 1020, 2046}) {
        r.reset();
        gemma_append(r, tokens, pos);
        Prefix ckpt(r, pos);
        for (int n = 1; n <= 9; ++n) {
            // Poison future global slots identically for both paths. These
            // slots have no live history and need no checkpoint at runtime.
            auto restore = [&] {
                ckpt.copy(false);
                for (int l = 5; l < r.L; l += 6) {
                    auto a = gemma_attn::layout(r.gemma_cache, l, false);
                    CU(pdx::backend::memset_async(a.ring + size_t(pos) * a.bytes, 0x55, 9 * a.bytes, r.stream));
                }
            };
            restore();
            // Reference the same committed inputs via independent one-token
            // decode steps. Prefill intentionally has different arithmetic.
            for (int i = 0; i < n; ++i) {
                r.upload(r.ids(), tokens.data() + pos + i, 1);
                Verdict single{};
                r.gemma_run_step(0, single);
                require(single.count == 1, "single-token Gemma rollback reference");
            }
            auto cold = gemma_snapshot(r, pos);
            restore();
            r.upload(r.ids(), tokens.data() + pos, 9);
            r.gemma_target(9, true);
            Tokens forced(tokens.begin() + pos + 1, tokens.begin() + pos + 10);
            forced[n - 1] = (forced[n - 1] + 1) % gemma::vocab;
            r.upload(r.top(), forced.data(), 9);
            r.ops.verify(r.ids(), r.top(), 8, r.vote(), r.cursor(), r.stream);
            Verdict v{};
            r.gemma_finish(9, v);
            require(v.count == n && std::equal(v.ids, v.ids + n, forced.begin()), "forced Gemma verdict");
            require(gemma_snapshot(r, pos) == cold, "forced Gemma rollback mismatch");
            std::cout << "{\"rollback\":" << n << ",\"pos\":" << pos << "}\n" << std::flush;
        }
    }
    for (int w : {1, 16, 17, 129, 1024}) {
        int pos = 1020, end = pos + w;
        r.reset();
        gemma_append(r, tokens, pos);
        Prefix ckpt(r, pos);
        gemma_append(r, tokens, end, std::min(129, w));
        auto first = gemma_snapshot(r, end - 9);
        bool hit = ckpt.can_restore(r.gemma_pos);
        if (hit)
            ckpt.copy(false);
        else
            r.reset();
        gemma_append(r, tokens, end);
        require(gemma_snapshot(r, end - 9) == first, "Gemma chunk partition mismatch");
        std::cout << "{\"termination\":" << w << ",\"cache_hit\":" << int(hit) << "}\n" << std::flush;
    }
    // Exercise all three probability paths and all nine target slots.
    tokens.resize(66);
    for (int top_k : {0, 64, 300}) {
        p.seed = 123456;
        p.temperature = 1.f;
        p.top_p = top_k ? .95f : 1.f;
        p.top_k = top_k;
        r.configure_sampler(p);
        auto first = generate(r, tokens, 32, 8, false, false);
        auto second = generate(r, tokens, 32, 8, false, false);
        require(first == second, "seeded Gemma verification mismatch");
        r.gemma_canaries(false);
    }
    r.configure_sampler(original);
}

void gemma_depth(Runtime &r, const std::vector<Row> &rows) {
    Tokens tokens = gemma_inputs(rows, r.RING);
    r.reset();
    // Preserve a continuous fully populated prefix across all supported depths.
    // Both tg64 trials consume the same root. Allow 8 slots for the bonus.
    for (int depth : {4096, 32768, 131072, 262144}) {
        if (depth > r.RING) break;
        int pos = depth - 72;
        gemma_append(r, tokens, pos - 512);
        panel_cooldown(std::getenv("PDX_PANEL_HOTSPOT"));
        auto wall = std::chrono::system_clock::now();
        auto begin = Clock::now();
        gemma_append(r, tokens, pos);
        r.gemma_head(r.last(), 1);
        CU(pdx::backend::stream_sync(r.stream));
        double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        std::cout << "{\"depth\":" << depth << ",\"pp\":512,\"seconds\":" << std::setprecision(12) << seconds
                  << ",\"unix_us\":" << std::chrono::duration_cast<std::chrono::microseconds>(
                         wall.time_since_epoch()).count() << "}\n" << std::flush;
        Prefix ckpt(r, pos);
        Tokens prompt(tokens.begin(), tokens.begin() + pos + 1), reference;
        for (int k : {0, 4}) {
            panel_cooldown(std::getenv("PDX_PANEL_HOTSPOT"));
            ckpt.copy(false);
            r.upload(r.ids(), tokens.data() + pos, 1);
            CU(pdx::backend::stream_sync(r.stream));
            auto result = generate(r, prompt, 64, k, false, false, true);
            if (!k)
                reference = result;
            else
                require(reference == result, "Gemma long prefix generation mismatch");
        }
        ckpt.copy(false);
    }
}

void gemma_cool_start(const char *sensor, int limit) {
    require(sensor, "Gemma replay needs junction sensor");
    auto deadline = Clock::now() + std::chrono::seconds(180);
    for (;;) {
        check_stop();
        int temp = 0;
        require(bool(std::ifstream(sensor) >> temp) && temp > 0 && temp < 100000 &&
                Clock::now() < deadline, "Gemma replay cooldown");
        if (temp <= limit) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// Match llama.cpp prompt_n=512 and predicted_n=65. The prefill delivers
// the first token, then decode consumes it as the root for 64 more.
void gemma_replay(Runtime &r, const std::vector<Row> &rows, int k) {
    require(r.RING >= 4096 && !r.coexist.enabled && r.config.temperature == 0 &&
            !r.config.penalties(), "Gemma replay needs production greedy settings");
    r.validate_speculative_mode(k == -1 ? 4 : k, false);
    const int pos = r.RING - 72;
    Tokens prompt = gemma_inputs(rows, pos + 1);
    r.reset();
    r.coexist.enabled = true;
    gemma_append(r, prompt, pos - 512);
    r.coexist.enabled = false;
    gemma_cool_start(std::getenv("PDX_PANEL_HOTSPOT"), 45000);
    const auto wall = std::chrono::system_clock::now();
    const auto begin = Clock::now();
    r.gemma_pref(prompt.data() + pos - 512, 512, pos - 512);
    r.gemma_head(r.last(), 1);
    r.muse_argmax_from_logits(r.logit_buffer(), gemma::vocab, 1, true, r.ids(), 0);
    CU(pdx::backend::memcpy_d2h_async(&prompt.back(), r.ids(), sizeof(int), r.stream));
    CU(pdx::backend::stream_sync(r.stream));
    double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    generate(r, prompt, 64, k, false, false, true);
    std::cout << R"({"pp":512,"root":)" << prompt.back() << R"(,"seconds":)" << std::setprecision(12)
              << seconds << R"(,"unix_us":)" << std::chrono::duration_cast<std::chrono::microseconds>(
                     wall.time_since_epoch()).count() << "}\n" << std::flush;
}

// Offline paired K sweep. Each record is a length-prefixed i32 sequence.
// Reuse a populated background across depths. Only SWA overwrites prior
// slots. The global suffix is replaced by the next causal append.
void gemma_calibrate(Runtime &r, const string &path, bool validate) {
    const char *sensor = std::getenv("PDX_PANEL_HOTSPOT");
    require(sensor, "calibration needs junction sensor");
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto read = [&](int limit) {
        int n;
        in.read(reinterpret_cast<char *>(&n), 4);
        require(n > 1 && n <= limit, "invalid calibration record length");
        Tokens t(n);
        in.read(reinterpret_cast<char *>(t.data()), 4 * n);
        for (int id : t)
            require(unsigned(id) < unsigned(gemma::vocab), "invalid calibration token");
        return t;
    };
    Tokens background = read(262144);
    require(int(background.size()) >= r.RING, "short calibration prefix");
    std::vector<uint8_t> swa(size_t(40) * gemma_attn::kWindow * gemma_attn::kSwaBytes);
    r.reset();
    // Bound queue depth during untimed background fills so that the
    // thermal guard can stop submission. Decode uses the requested mode.
    const bool saved_coexist = r.coexist.enabled;
    r.coexist.enabled = true;
    int trial = 0;
    for (int depth : {4096, 32768, 65536, 131072, 262144}) {
        if (depth > r.RING) break;
        int pos = depth - 72, start = pos - 1024;
        gemma_append(r, background, start);
        CU(pdx::backend::memcpy_d2h_async(swa.data(), r.gemma_cache.swa, swa.size(), r.stream));
        CU(pdx::backend::stream_sync(r.stream));
        for (int group = 0; group < 3; ++group, ++trial) {
            Tokens suffix = read(1025);
            Tokens prompt(background.begin(), background.begin() + pos + 1);
            std::copy(suffix.begin(), suffix.end(), prompt.end() - suffix.size());
            gemma_append(r, prompt, pos);
            Prefix ckpt(r, pos);
            r.coexist.enabled = saved_coexist;
            Tokens reference;
            constexpr int choices[] = {0, 1, 2, 4};
            for (int j = 0; j < (validate ? 5 : 4); ++j) {
                ckpt.copy(false);
                r.upload(r.ids(), prompt.data() + pos, 1);
                CU(pdx::backend::stream_sync(r.stream));
                gemma_cool_start(sensor, 50000);
                const auto stamp = Clock::now();
                auto output = generate(r, prompt, 64, j==4 ? -1 : choices[(trial+j)%4], false, false, true);
                std::cout << R"({"sweep_ns":)" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                    stamp.time_since_epoch()).count() << "}\n" << std::flush;
                if (!j)
                    reference = output;
                else
                    require(output == reference, "K sweep token divergence");
            }
            r.coexist.enabled = true;
            CU(pdx::backend::memcpy_h2d(r.gemma_cache.swa, swa.data(), swa.size()));
            r.gemma_pos = start;
        }
    }
    r.coexist.enabled = saved_coexist;
}
