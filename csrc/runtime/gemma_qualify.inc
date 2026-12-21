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
            gemma_append(r, tokens, pos + n, 1);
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
    // Preserve a continuous fully populated prefix across all four depths.
    // Both tg64 trials consume the same root. Allow 8 slots for the bonus.
    for (int depth : {4096, 32768, 131072, 262144}) {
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
