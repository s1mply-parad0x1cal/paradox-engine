#include "gemma_qualify.h"
#include <algorithm>
#include <cstdlib>
#include <iomanip>

namespace pdx::runtime {

// Offline qualification only. Each prefill consumes actual token IDs from
// the frozen panel and synchronizes before host timestamps or state checks.
void gemma_append(Runtime &r, const Tokens &tokens, int end, int limit) {
    qual::Gemma g(r);
    require(g.position <= end && end <= int(tokens.size()) && end <= g.ring, "invalid Gemma prefix");
    while (g.position < end) {
        check_stop();
        int start = g.position, m = std::min(limit, end - start);
        g.prefill(tokens.data() + start, m, start);
        qual::sync(r);
        if (end > 2048)
            std::cerr << "prefix " << g.position << " / " << end << "\n";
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
static std::vector<uint8_t> gemma_snapshot(Runtime &r, int pos) {
    qual::Gemma g(r);
    std::vector<uint8_t> buf;
    auto append = [&](const void *src, size_t n) {
        size_t at = buf.size();
        buf.resize(at + n);
        qual::read(r, buf.data() + at, src, n);
        qual::sync(r);
    };
    append(g.last(), g.hidden * 4);
    append(g.hist(), g.vocab * 4);
    append(g.cursor(), sizeof(int));
    for (int i = 0; i < g.layers; ++i) {
        auto a = g.layout(i);
        int start = pos % a.capacity;
        int n = std::min(a.capacity - start, 9);
        append(a.ring + size_t(start) * a.bytes, n * a.bytes);
        if (n < 9)
            append(a.ring, (9 - n) * a.bytes);
    }
    return buf;
}

void gemma_check(Runtime &r, const std::vector<Row> &rows) {
    qual::Gemma g(r);
    // The last rollback trial poisons nine global slots starting at 2046.
    require(g.ring >= 2055, "gemma-check requires at least 2055 positions");
    Tokens tokens = gemma_inputs(rows, 4096);
    auto original = g.config;
    sampling::Params p{};
    p.presence = .6f;
    p.repetition = 1.07f;
    p.frequency = .04f;
    g.configure(p);
    for (int pos : {31, 1020, 2046}) {
        qual::reset(r);
        gemma_append(r, tokens, pos);
        Prefix ckpt(r, pos);
        for (int n = 1; n <= 9; ++n) {
            // Poison future global slots identically for both paths. These
            // slots have no live history and need no checkpoint at runtime.
            auto restore = [&] {
                ckpt.copy(false);
                for (int l = 5; l < g.layers; l += 6) {
                    auto a = g.layout(l);
                    g.poison(a.ring + size_t(pos) * a.bytes, 9 * a.bytes);
                }
            };
            restore();
            // Reference the same committed inputs via independent one-token
            // decode steps. Prefill intentionally has different arithmetic.
            for (int i = 0; i < n; ++i) {
                g.upload(tokens.data() + pos + i, 1);
                Verdict single = g.single_step();
                require(single.count == 1, "single-token Gemma rollback reference");
            }
            auto cold = gemma_snapshot(r, pos);
            restore();
            g.upload(tokens.data() + pos, 9);
            Tokens forced(tokens.begin() + pos + 1, tokens.begin() + pos + 10);
            forced[n - 1] = (forced[n - 1] + 1) % g.vocab;
            Verdict v = g.verify_nine(forced.data());
            require(v.count == n && std::equal(v.ids, v.ids + n, forced.begin()), "forced Gemma verdict");
            require(gemma_snapshot(r, pos) == cold, "forced Gemma rollback mismatch");
            std::cout << "{\"rollback\":" << n << ",\"pos\":" << pos << "}\n" << std::flush;
        }
    }
    for (int w : {1, 16, 17, 129, 1024}) {
        int pos = 1020, end = pos + w;
        qual::reset(r);
        gemma_append(r, tokens, pos);
        Prefix ckpt(r, pos);
        gemma_append(r, tokens, end, std::min(129, w));
        auto first = gemma_snapshot(r, end - 9);
        bool hit = ckpt.can_restore(g.position);
        if (hit)
            ckpt.copy(false);
        else
            qual::reset(r);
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
        g.configure(p);
        auto first = generate(r, tokens, 32, 8, false, false);
        auto second = generate(r, tokens, 32, 8, false, false);
        require(first == second, "seeded Gemma verification mismatch");
        g.check_canaries();
    }
    g.configure(original);
}

void gemma_depth(Runtime &r, const std::vector<Row> &rows) {
    qual::Gemma g(r);
    Tokens tokens = gemma_inputs(rows, g.ring);
    qual::reset(r);
    // Preserve a continuous fully populated prefix across all supported depths.
    // Both tg64 trials consume the same root. Allow 8 slots for the bonus.
    for (int depth : {4096, 32768, 131072, 262144}) {
        if (depth > g.ring) break;
        int pos = depth - 72;
        gemma_append(r, tokens, pos - 512);
        panel_cooldown(std::getenv("PDX_PANEL_HOTSPOT"));
        auto wall = std::chrono::system_clock::now();
        auto begin = Clock::now();
        gemma_append(r, tokens, pos);
        g.head();
        qual::sync(r);
        double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        std::cout << "{\"depth\":" << depth << ",\"pp\":512,\"seconds\":" << std::setprecision(12) << seconds
                  << ",\"unix_us\":" << std::chrono::duration_cast<std::chrono::microseconds>(
                         wall.time_since_epoch()).count() << "}\n" << std::flush;
        Prefix ckpt(r, pos);
        Tokens prompt(tokens.begin(), tokens.begin() + pos + 1), reference;
        for (int k : {0, 4}) {
            panel_cooldown(std::getenv("PDX_PANEL_HOTSPOT"));
            ckpt.copy(false);
            g.upload(tokens.data() + pos, 1);
            qual::sync(r);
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
    qual::Gemma g(r);
    require(g.ring >= 4096 && !g.coexist && g.config.temperature == 0 &&
            !g.config.penalties(), "Gemma replay needs production greedy settings");
    g.validate(k == -1 ? 4 : k);
    const int pos = g.ring - 72;
    Tokens prompt = gemma_inputs(rows, pos + 1);
    qual::reset(r);
    g.coexist = true;
    gemma_append(r, prompt, pos - 512);
    g.coexist = false;
    gemma_cool_start(std::getenv("PDX_PANEL_HOTSPOT"), 45000);
    const auto wall = std::chrono::system_clock::now();
    const auto begin = Clock::now();
    g.prefill(prompt.data() + pos - 512, 512, pos - 512);
    g.head();
    g.read_root(prompt.back());
    qual::sync(r);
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
    qual::Gemma g(r);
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
            require(unsigned(id) < unsigned(g.vocab), "invalid calibration token");
        return t;
    };
    Tokens background = read(262144);
    require(int(background.size()) >= g.ring, "short calibration prefix");
    std::vector<uint8_t> swa(g.swa_bytes);
    qual::reset(r);
    // Bound queue depth during untimed background fills so that the
    // thermal guard can stop submission. Decode uses the requested mode.
    const bool saved_coexist = g.coexist;
    g.coexist = true;
    int trial = 0;
    for (int depth : {4096, 32768, 65536, 131072, 262144}) {
        if (depth > g.ring) break;
        int pos = depth - 72, start = pos - 1024;
        gemma_append(r, background, start);
        qual::read(r, swa.data(), g.swa, swa.size());
        qual::sync(r);
        for (int group = 0; group < 3; ++group, ++trial) {
            Tokens suffix = read(1025);
            Tokens prompt(background.begin(), background.begin() + pos + 1);
            std::copy(suffix.begin(), suffix.end(), prompt.end() - suffix.size());
            gemma_append(r, prompt, pos);
            Prefix ckpt(r, pos);
            g.coexist = saved_coexist;
            Tokens reference;
            constexpr int choices[] = {0, 1, 2, 4};
            for (int j = 0; j < (validate ? 5 : 4); ++j) {
                ckpt.copy(false);
                g.upload(prompt.data() + pos, 1);
                qual::sync(r);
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
            g.coexist = true;
            g.restore_swa(swa.data());
            g.position = start;
        }
    }
    g.coexist = saved_coexist;
}

} // namespace pdx::runtime
