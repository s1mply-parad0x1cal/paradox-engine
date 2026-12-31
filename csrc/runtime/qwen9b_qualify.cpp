#include "qwen9b_qualify.h"
#include "canonical_prefill.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>

namespace pdx::runtime {

// Offline Qwen3.5-9B qualification. One populated background per process.
// Use the shipping dispatch table and the existing arena/checkpoint only.
static void qwen9b_check(const qual::Qwen &q, int depth) {
    require(depth >= 4096 && depth <= q.ring, "expected greedy Qwen3.5-9B and a valid qualification depth");
}

static void qwen9b_fill(const qual::Qwen &q, const Tokens &tokens, int end, bool draft) {
    qual::reset(q.r);
    q.coexist = true;
    fill(q.r, tokens, end, draft);
    std::cerr << "prefix " << end << " / " << end << std::endl;
}

// Deliver the first output of a 512-token prompt extension, then decode
// another 64 tokens from it. This matches llama-server's predicted_n=65.
static void qwen9b_prompt(const qual::Qwen &q, Tokens &prompt, int k) {
    const int pos = q.ring - 72;
    const auto wall = std::chrono::system_clock::now();
    const auto begin = Clock::now();
    q.prefill(prompt.data() + pos - 512, 512, pos - 512, k != 0);
    q.read_root(prompt.back());
    qual::sync(q.r);
    double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::cout << R"({"pp":512,"root":)" << prompt.back() << R"(,"k":)" << k
              << R"(,"seconds":)" << std::setprecision(12) << seconds << R"(,"unix_us":)"
              << std::chrono::duration_cast<std::chrono::microseconds>(wall.time_since_epoch()).count()
              << "}" << std::endl;
}

static void qwen9b_warm(const qual::Qwen &q, int k) {
    // Match the exact bound used by generate() at ring - 72 with 64 outputs.
    q.warm_graph(k, k != 0, q.ring + 1, true);
    qual::reset(q.r);
}

void qwen9b_replay(Runtime &r, const std::vector<Row> &rows, int k) {
    qual::Qwen q(r);
    qwen9b_check(q, q.ring);
    require(!q.coexist && (k == 0 || k == 6), "expected production Qwen replay at K=0 or K=6");
    auto prompt = gemma_inputs(rows, q.ring - 71);
    qwen9b_warm(q, k);
    qwen9b_fill(q, prompt, q.ring - 584, k != 0);
    q.coexist = false;
    gemma_cool_start(std::getenv("PDX_PANEL_HOTSPOT"), 45000);
    qwen9b_prompt(q, prompt, k);
    generate(r, prompt, 64, k, k != 0, true, true);
}

// Compare all 512 final hidden rows, committed GDN + convolution state,
// and the 512 new K/V rows of all eight trunk layers. Partition sizes
// describe incoming fragments, not arbitrary GPU dispatches.
static void qwen9b_partitions(const qual::Qwen &q, const Tokens &tokens) {
    int start = q.ring - 1024;
    Prefix saved(q.r, start);
    struct Capture {
        std::vector<uint8_t> bytes;
        std::vector<float> logits;
    };
    auto run = [&](std::initializer_list<int> blocks) {
        saved.copy(false);
        Capture c;
        size_t span = q.kv_row_bytes * 512;
        c.bytes.resize(512 * q.hidden * 4 + q.state_bytes + q.conv_bytes + 16 * span);
        size_t at = 0;
        auto copy = [&](const void *p, size_t n) {
            require(at + n <= c.bytes.size(), "Qwen partition capture extent");
            qual::read(q.r, c.bytes.data() + at, p, n);
            at += n;
        };
        int pos = start;
        CanonicalPrefill input(512);
        auto submit = [&](int m) {
            q.prefill(tokens.data() + pos, m, pos, false);
            copy(q.hidden_rows(), size_t(m) * q.hidden * 4);
            pos += m;
        };
        for (int m : blocks)
            input.append(m, submit);
        input.flush(submit);
        require(pos == start + 512, "Qwen partition length");
        copy(q.state(), q.state_bytes);
        copy(q.convolution(), q.conv_bytes);
        for (int i = 0; i < 8; ++i) {
            copy(q.kv(i, start, false), span);
            copy(q.kv(i, start, true), span);
        }
        require(at == c.bytes.size(), "Qwen partition missing state");
        c.logits.resize(q.vocab);
        q.read_logits(c.logits.data(), 1);
        qual::sync(q.r);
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
    qual::Qwen q(r);
    qwen9b_check(q, q.ring);
    require(q.coexist && q.prefill_chunk == 512, "expected --coexist --prefill-chunk 512");
    auto tokens = gemma_inputs(rows, q.ring);
    for (int pos : {511, 4095}) {
        qual::reset(q.r);
        check_rollback(r, tokens, pos);
    }
    for (int k : {0, 6})
        qwen9b_warm(q, k);
    // Exercise the other nine dispatches eagerly, exactly as in the
    // sweep below, before measuring steady-state driver residency.
    for (int k : {6, 1, 2, 4, 8})
        for (bool hot : {true, false}) {
            if (k == 6 && hot) continue;
            q.step(k, hot);
            qual::reset(q.r);
        }
    q.warm_graph(0, false, q.ring + 5, false); // final rollback at ring - 4
    qwen9b_fill(q, tokens, q.ring - 1024, true);
    qwen9b_partitions(q, tokens);
    int pos = q.ring - 72;
    q.prefill(tokens.data() + pos - 952, 440, pos - 952, true);
    qual::sync(q.r);
    Prefix prefix(r, pos - 512);
    Tokens prompt(tokens.begin(), tokens.begin() + pos + 1);
    q.coexist = q.poll_interrupt = false;
    qwen9b_prompt(q, prompt, 0);
    auto greedy = generate(r, prompt, 64, 0, false, true, true);
    int root = prompt.back();
    prefix.copy(false);
    qwen9b_prompt(q, prompt, 6);
    require(prompt.back() == root, "Qwen MTP prefill changed root");
    Prefix decode(r, pos);
    for (int k : {6, 1, 2, 4, 8})
        for (bool hot : {true, false}) {
            decode.copy(false);
            require(generate(r, prompt, 64, k, hot, k == 6 && hot, true) == greedy, "Qwen depth parity");
        }
    decode.copy(false);
    q.coexist = true;
    q.prefill(tokens.data() + pos, 68, pos, false);
    check_rollback(r, tokens, q.ring - 4, 8, true);
    std::cout << R"({"done_ns":)" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                      Clock::now().time_since_epoch()).count() << "}" << std::endl;
}

// Keep the same 64-row trunk and dequantized Q8 keys and values. Replace
// only attention with row-by-row decode (FP32 probabilities and weighted
// accumulation instead of prefill's packed P8/V8). All 64 causal tail
// slots are already populated by prepare_heads before this callback.
void qwen9b_oracle(Runtime &r, const std::vector<Row> &rows, int depth, const char *path) {
    qual::Qwen q(r);
    qwen9b_check(q, depth);
    auto tokens = gemma_inputs(rows, depth);
    qwen9b_fill(q, tokens, depth - 64, false);
    Prefix prefix(r, depth - 64);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<float> logits(size_t(8) * q.vocab);
    for (int pass = 0; pass < 2; ++pass) {
        prefix.copy(false);
        if (pass)
            q.oracle_prefill(tokens.data() + depth - 64, depth - 64);
        else
            q.prefill(tokens.data() + depth - 64, 64, depth - 64, false);
        for (int i = 0; i < 64; i += 8) {
            q.read_logits(logits.data(), 8, i);
            qual::sync(q.r);
            out.write(reinterpret_cast<char *>(logits.data()), logits.size() * 4);
        }
    }
    out.close();
}

} // namespace pdx::runtime
