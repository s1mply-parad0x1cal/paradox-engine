// Host diagnostics for bounded, teacher-forced Muse replay.
#include "qualification.h"
#include "muse_audit.h"
#include <algorithm>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>

namespace pdx::runtime {
namespace muse_audit {
constexpr int root = 91, boundary = 75;
constexpr int teacher[] = {328, 76976, 200023, 6304, 26, 372, 1045, 12357, 328, 11981, 650, 26, 200008};

static void ids(const Tokens &seq) {
    std::cout << "[";
    for (size_t i = 0; i < seq.size(); ++i)
        std::cout << (i ? "," : "") << seq[i];
    std::cout << "]";
}

// A later allocation, cancellation, or dispatch can fail with host buffers
// still referenced by earlier transfers. Drain before those buffers unwind.
struct DrainOnError {
    Runtime &r;
    int exceptions = std::uncaught_exceptions();
    ~DrainOnError() {
        if (std::uncaught_exceptions() > exceptions) {
            try { qual::sync(r); } catch (...) { /* Preserve the original failure. */ }
        }
    }
};

struct Snapshot {
    std::vector<uint8_t> trunk, df;
    std::vector<uint16_t> taps;
    Cursor cursor{};
    bool synced = false;
    int last = -1;

    void read(const Device &d, int count, int tap_rows) {
        const int df_count = std::min(root, count); // K=0 leaves DFlash at the prefill cursor.
        taps.resize(size_t(tap_rows) * 5 * d.hidden);
        auto read_kv = [&](const Rings &rings, std::vector<uint8_t> &dest, int n) {
            const size_t bytes = size_t(n) * rings.row_bytes;
            dest.resize(rings.layers.size() * 2 * bytes);
            auto *dst = dest.data();
            for (const auto &l : rings.layers) {
                for (const auto *p : {l.key, l.value}) {
                    qual::read(d.r, dst, p, bytes);
                    dst += bytes;
                }
            }
        };
        DrainOnError drain{d.r};
        read_kv(d.trunk, trunk, count);
        read_kv(d.dflash, df, df_count);
        if (tap_rows)
            qual::read(d.r, taps.data(), d.taps, taps.size() * sizeof(uint16_t));
        qual::read(d.r, &cursor, d.cursor, sizeof(cursor));
        qual::sync(d.r);
        require(cursor.pos == count, "Muse replay cursor drift");
        synced = d.synced;
        last = d.last;
    }

    void compare(const Snapshot &ref, const Device &d) const {
        require(cursor.pos == ref.cursor.pos, "Muse snapshot position");
        std::cout << "{\"pos\":" << cursor.pos << ",\"cursor_equal\":"
                  << (memcmp(&cursor, &ref.cursor, sizeof(cursor)) == 0 && synced == ref.synced)
                  << ",\"host_last_token\":" << last << ",\"host_last_equal\":" << (last == ref.last)
                  << ",\"dflash_synced\":" << synced;
        auto count_diff = [&](const auto &a, const auto &b, const char *name, int n, const Rings &rings) {
            size_t q = 0, scale = 0;
            int first = -1;
            const size_t row_count = a.size() / rings.row_bytes;
            for (size_t i = 0; i < row_count; ++i) {
                const size_t off = i * rings.row_bytes, split = off + rings.quant_bytes;
                q += memcmp(a.data() + off, b.data() + off, rings.quant_bytes) != 0;
                scale += memcmp(a.data() + split, b.data() + split, rings.row_bytes - rings.quant_bytes) != 0;
                if (first < 0 && (q || scale))
                    first = int(i);
            }
            std::cout << ",\"" << name << "\":{\"rows\":" << row_count << ",\"q_diff\":" << q
                      << ",\"fp16_scale_diff\":" << scale << ",\"first_layer\":"
                      << (first < 0 ? -1 : first / (2 * n)) << ",\"first_pos\":" << first % n << "}";
        };
        count_diff(trunk, ref.trunk, "trunk", cursor.pos, d.trunk);
        count_diff(df, ref.df, "dflash", std::min(root, cursor.pos), d.dflash);
        std::cout << ",\"tap_bytes\":" << 2 * taps.size() << ",\"tap_equal\":" << (taps == ref.taps) << "}";
    }
};

struct Layers {
    std::vector<float> raw, ctx;
    std::vector<uint16_t> res;
    int rows = 0, hidden = 0;
    void arm(Audit &audit, const Device &d) {
        rows = d.audit_rows;
        hidden = d.hidden;
        raw.resize(d.layers * rows * 8704);
        ctx.resize(d.layers * rows * 4096);
        res.resize(d.layers * rows * hidden);
        audit.capture(raw.data(), ctx.data(), res.data());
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
        first(res, ref.res, hidden);
        std::cout << "}";
    }
};

static size_t diffs(const std::vector<float> &a, const std::vector<float> &b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        n += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return n;
}
} // namespace muse_audit

void muse_cache_isolate(Runtime &r, int argc, char **argv) {
    using namespace muse_audit;
    const muse_audit::Device d(r);
    require(d.enabled && (argc == 5 || (argc == 6 && string(argv[5]) == "partitions")),
            "muse-cache-isolate PROMPT.i32 PRIME.i32 [partitions]");
    auto prompt = read_i32_tokens(argv[3], d.vocab), prime = read_i32_tokens(argv[4], d.vocab);
    require(prompt.size() == root + 1 && prime.size() == boundary + 1 &&
            std::equal(prime.begin(), prime.end() - 1, prompt.begin()), "Muse cache fixture");
    const int vocab_n = d.vocab;
    Tokens map_ids(vocab_n), rank(vocab_n);
    qual::read(r, map_ids.data(), d.output_map, size_t(vocab_n) * 4);
    qual::sync(r);
    std::vector<float> physical(vocab_n), logits(vocab_n), pref_ref;
    std::vector<std::vector<float>> ref_steps(13);
    Layers oracle, standard, other;
    Snapshot initial, pref_oracle, pref_standard, ref_kv[13];
    std::cout.precision(17);

    auto run = [&](bool legacy, string arm, int writes, int batch, bool serial_k = false) {
        check_stop();
        qual::reset(r);
        Audit audit(r, legacy, serial_k);
        bool partition = arm[0] == 'm';
        Layers &state = arm == "single" ? oracle : (arm == "fresh" ? standard : other);
        if (!partition)
            state.arm(audit, d);
        std::cout << "{\"policy\":\"" << (legacy ? "legacy" : "fixed") << "\",\"arm\":\"" << arm
                  << "\",\"projection_split_forced_one\":" << serial_k;
        std::vector<uint16_t> all_taps(size_t(root) * 5 * d.hidden);
        DrainOnError drain{r};
        int pos = 0, last = -1;
        auto pref = [&](int m) {
            check_stop();
            audit.position(pos);
            last = d.prefill(prompt.data() + pos, m, pos, true);
            if (!partition)
                qual::read(r, all_taps.data() + size_t(pos) * 5 * d.hidden, d.taps,
                           size_t(m) * 5 * d.hidden * sizeof(uint16_t));
            pos += m;
        };
        if (writes >= 0) {
            pref(64);
            pref(11);
            if (writes == 0) {
                initial.read(d, boundary, 11);
            } else {
                Prefix ckpt(r, boundary);
                audit.enable(false);
                d.root_token(prime.back());
                Tokens prior;
                for (int i = 0; i < writes; ++i) {
                    MuseVerdict vote{};
                    d.step(0, false, vote);
                    prior.push_back(vote.ids[0]);
                }
                ckpt.copy(false);
                audit.enable(true);
                Snapshot restored;
                restored.read(d, boundary, 11);
                std::cout << ",\"prior_ids\":";
                ids(prior);
                std::cout << ",\"restored\":";
                restored.compare(initial, d);
            }
            pref(9);
            pref(7);
        } else {
            while (pos < root)
                pref(std::min(batch, root - pos));
        }
        qual::read(r, logits.data(), d.prefill_logits(last), size_t(vocab_n) * 4);
        qual::sync(r);
        if (arm == "single")
            pref_ref = logits;
        std::cout << ",\"prefill_logit_diff\":" << diffs(logits, pref_ref);
        if (!partition) {
            Snapshot pref_state;
            pref_state.read(d, root, last + 1);
            pref_state.taps = std::move(all_taps);
            if (arm == "single")
                pref_oracle = pref_state;
            if (arm == "fresh")
                pref_standard = pref_state;
            std::cout << ",\"prefill_vs_single\":";
            pref_state.compare(pref_oracle, d);
            std::cout << ",\"layers_vs_single\":";
            state.compare(oracle, 0, root);
            if (writes >= 0) {
                std::cout << ",\"prefill_vs_fresh\":";
                pref_state.compare(pref_standard, d);
                std::cout << ",\"layers_vs_fresh\":";
                state.compare(standard, 0, root);
            }
            d.root_token(prompt.back());
            std::cout << ",\"steps\":[";
            for (int step = 0; step < 13; ++step) {
                check_stop();
                const int audit_pos = root + step;
                audit.position(audit_pos, physical.data());
                MuseVerdict v{};
                d.step(0, false, v);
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
                state.compare(oracle, audit_pos, audit_pos + 1);
                Snapshot decoded;
                decoded.read(d, audit_pos + 1, 0);
                require(!decoded.synced && decoded.last == v.ids[0], "Muse replay decode cursor");
                if (arm == "single")
                    ref_kv[step] = decoded;
                std::cout << ",\"kv_vs_single\":";
                decoded.compare(ref_kv[step], d);
                std::cout << "}";
                d.root_token(teacher[step]);
            }
            std::cout << "]";
        }
        std::cout << "}\n" << std::flush;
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
        qual::read(r, seed.back().second.data(), ptr, n);
    }
    MuseSeed(const muse_audit::Device &d, int shared, int n) : r(d.r) {
        if (n == 0) return;
        muse_audit::DrainOnError drain{r};
        save(d.cursor, sizeof(Cursor));
        for (const auto *rings : {&d.trunk, &d.dflash}) {
            for (const auto &l : rings->layers) {
                int start = shared % l.capacity, hi = std::min(n, l.capacity - start);
                for (auto *ptr : {l.key, l.value}) {
                    save(ptr + size_t(start) * rings->row_bytes, hi * rings->row_bytes);
                    if (hi < n)
                        save(ptr, (n - hi) * rings->row_bytes);
                }
            }
        }
        qual::sync(r);
    }
    void restore() const {
        check_stop();
        qual::reset(r);
        std::vector<uint8_t> check;
        muse_audit::DrainOnError drain{r};
        for (const auto &part : seed) {
            check.resize(part.second.size());
            qual::write(r, part.first, part.second.data(), check.size());
            qual::read(r, check.data(), part.first, check.size());
            qual::sync(r);
            require(check == part.second, "Muse benchmark state restore");
        }
    }
};

// Exercise the actual checkpoint, overwrite guard and decoder. At large
// depths, share only an immutable prefix ending 63 tokens BEFORE the cache
// boundary. The reference does not restore the session checkpoint. The
// 63-token lead-in also shifts the final batch partition on every cache hit.
void muse_cache_parity(Runtime &r, int argc, char **argv, bool nested) {
    using namespace muse_audit;
    const muse_audit::Device d(r);
    require(d.enabled && argc == 7, "muse-cache-parity PROMPT.i32 PRIME.i32 0|4|both DEPTH");
    Tokens prompt = read_i32_tokens(argv[3], d.vocab), prime = read_i32_tokens(argv[4], d.vocab);
    require(prompt.size() == root + 1 && prime.size() == boundary + 1 &&
            std::equal(prime.begin(), prime.end() - 1, prompt.begin()), "Muse cache fixture");
    int depth = std::stoi(argv[6]);
    require(depth == boundary || depth == d.window - 1 || depth == d.capacity - 1, "Muse cache depth");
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
        qual::reset(r);
        fill(r, seq, shared, true);
    }
    MuseSeed seed(d, shared, deep ? 160 : 0);
    auto decode = [&](int k) {
        d.root_token(prompt.back());
        Tokens out;
        while (out.size() < 13) {
            check_stop();
            MuseVerdict v{};
            d.step(k, k != 0, v);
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
            d.prefill(seq.data() + shared, depth + suffix - shared, shared, true);
            Tokens fresh = decode(k);
            for (int w : {1, 9, 16, 17, 64, 128, 2047, 2048}) {
                if (deep && w != 16 && w != 17)
                    continue;
                seed.restore();
                d.prefill(seq.data() + shared, depth - shared, shared, true);
                Prefix checkpoint(r, depth);
                bool hit = checkpoint.can_restore(depth + w);
                if (!hit && w >= 2047 && misses.count(w)) {
                    misses.at(w)->restore();
                } else {
                    d.prefill(overwrite.data(), w, depth, true);
                    if (!hit && w >= 2047)
                        misses[w] = std::make_unique<MuseSeed>(d, 0, 2048);
                }
                Cursor cur{};
                qual::read(r, &cur, d.cursor, sizeof(cur));
                qual::sync(r);
                require(cur.pos == depth + w && hit == checkpoint.can_restore(cur.pos), "prior write cursor");
                if (hit) {
                    checkpoint.copy(false);
                    for (int m, i = 0; i < suffix; i += m) {
                        m = chunk(suffix - i);
                        d.prefill(seq.data() + depth + i, m, depth + i, true);
                    }
                } else {
                    seed.restore();
                    d.prefill(seq.data() + shared, depth + suffix - shared, shared, true);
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

void muse_trace_projections(Runtime &r) {
    const muse_audit::Device d(r);
    require(d.enabled, "muse-projections requires Muse");
    muse_audit::Trace timer(r, 0);
    const auto probes = muse_audit::projections(r);
    for (int m : {1, 4, 5, 8, 10, 16}) {
        for (const auto &probe : probes) {
            const int k = probe.inputs;
            std::vector<float> host(size_t(m) * k);
            for (size_t i = 0; i < host.size(); ++i)
                host[i] = float(int(i % 127) - 63) / 64;
            const auto buffers = muse_audit::projection_buffers(r, probe, m);
            muse_audit::DrainOnError drain{r};
            qual::write(r, buffers.input, host.data(), host.size() * sizeof(float));
            muse_audit::project(r, probe, m, buffers);
            qual::sync(r);
            for (int rep = 0; rep < 7; ++rep) {
                check_stop();
                timer.begin();
                muse_audit::project(r, probe, m, buffers);
                const auto timing = timer.finish(probe.name);
                std::cout << "{\"trace\":\"projection\",\"unix_us\":" << timing.unix_us
                          << ",\"m\":" << m << ",\"name\":\"" << probe.name << "\",\"n\":" << probe.outputs
                          << ",\"k\":" << k << ",\"rep\":" << rep << ",\"coexist\":" << int(d.paced)
                          << ",\"gpu_ms\":" << timing.gpu_ms << ",\"host_ms\":" << timing.host_ms << "}\n";
            }
        }
    }
}

void muse_trace_run(Runtime &r, int argc, char **argv) {
    const muse_audit::Device d(r);
    require(d.enabled && argc >= 5, "muse-trace TOKENS.i32 N [K ... | nested PROMPT.i32 PRIME.i32]");
    Tokens source = read_i32_tokens(argv[3], d.vocab);
    int n = std::stoi(argv[4]);
    bool nested = argc > 5 && string(argv[5]) == "nested";
    require(source.size() <= size_t(d.capacity) && n > 0 && n <= 512, "invalid Muse trace dimensions");
    Tokens depths, ks;
    if (nested) {
        require(d.paced && argc == 8 && source.size() == 65536, "nested requires --coexist and 65536 tokens");
        Tokens prime = read_i32_tokens(argv[7], d.vocab);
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
    const bool original = d.paced;
    qual::reset(r);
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
            d.prefill(source.data() + pos, m, pos, pos + m > depth - d.window);
            pos += m;
            if (original || pos % 1024 == 0 || pos == depth)
                d.sync_slice(true, original);
            if (pos % 2048 == 0)
                std::cout << "{\"trace\":\"prefill\",\"pos\":" << pos << "}\n" << std::flush;
        }
        MuseSeed state(d, depth, n + 16);
        Tokens prompt(source.begin(), source.begin() + depth);
        prompt.push_back(source[depth % source.size()]);
        muse_audit::Trace trace(r, depth);
        for (bool paced : {false, true}) {
            if (!nested && original != paced)
                continue;
            d.paced = paced;
            for (int k : ks) {
                Tokens control;
                for (int trial : {-1, 0, 1}) {
                    state.restore();
                    d.root_token(prompt.back());
                    qual::sync(r);
                    trace.attach(trial == 1, depth);
                    std::cout << "{\"trace\":\"begin\",\"pos\":" << pos << ",\"k\":" << k
                              << ",\"coexist\":" << int(paced) << ",\"instrumented\":" << (trial == 1)
                              << ",\"warmup\":" << (trial < 0) << "}\n" << std::flush;
                    auto out = generate(r, prompt, trial < 0 ? 2 : n, k, k != 0, true, true);
                    trace.attach(false, depth);
                    if (trial == 0) control = out;
                    if (trial == 1) require(control == out, "traced and untraced output mismatch");
                }
            }
        }
        d.paced = original;
        state.restore();
    }
}
} // namespace pdx::runtime
