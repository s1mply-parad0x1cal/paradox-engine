#include "adaptive_spec.h"
#include "pdx_descriptors.h"
#include "pdx_image.h"
#include "responses.h"
#include "server.h"
#include <cassert>
#include <chrono>
#include <stdexcept>
#include <string_view>
#include <vector>

static int sim_commits(int k, double alpha, int step) {
    // Deterministic sequential Bernoulli realization of conditional acceptance rate alpha.
    int acc = 0;
    for (int j = 0; j < k; ++j) {
        double thresh = double(((step * 37 + j * 29) % 100) + 0.5) / 100.0;
        if (thresh < alpha)
            acc++;
        else
            break;
    }
    return 1 + acc;
}

int main() {
    assert(pdx::parse_weight_cache_policy("auto") == -1);
    assert(pdx::parse_weight_cache_policy("temporal") == 0);
    assert(pdx::parse_weight_cache_policy("slc") == 1);
    assert(pdx::parse_weight_cache_policy("glc-slc") == 2);
    assert(pdx::parse_weight_cache_policy("mall-noalloc") == 3);
    assert(pdx::parse_weight_cache_policy("invalid") == -2);

    // Auto selection qualifies mall-noalloc on gfx1030 only.
    assert(pdx::resolve_weight_cache_policy(-1, "gfx1030", "gfx1030") == 3);
    assert(pdx::resolve_weight_cache_policy(-1, "gfx1031", "gfx1031") == 0);
    assert(pdx::resolve_weight_cache_policy(-1, "gfx1100", "gfx1100") == 0);
    assert(pdx::resolve_weight_cache_policy(-1, "gfx1101", "gfx1101") == 0);
    assert(pdx::resolve_weight_cache_policy(-1, "gfx1201", "gfx1201") == 0);
    assert(pdx::resolve_weight_cache_policy(-1, "sm_61", "sm_61") == 0);
    assert(pdx::resolve_weight_cache_policy(-1, "sm_89", "sm_89") == 0);
    assert(pdx::resolve_weight_cache_policy(0, "gfx1030", "gfx1030") == 0);
    assert(pdx::resolve_weight_cache_policy(2, "gfx1030", "gfx1030") == 2);
    assert(std::string_view(pdx::weight_cache_policy_name(3)) == "mall-noalloc");

    assert(pdx::parse_qsa_kpool_bf16("bf16") == 1);
    assert(pdx::parse_qsa_kpool_bf16("fp32") == 0);
    assert(pdx::parse_qsa_kpool_bf16("bad") == -1);

    assert(pdx::parse_kv_quant_bits("fp16") == 16 && pdx::qsa_kv_row_bytes(16) == 1024);
    assert(pdx::parse_kv_quant_bits("q8") == 8 && pdx::qsa_kv_row_bytes(8) == 544);
    assert(pdx::parse_kv_quant_bits("q4") == 4 && pdx::qsa_kv_row_bytes(4) == 288);
    assert(pdx::parse_kv_quant_bits("bad") == 0);
    assert((pdx::qsa_kv_row_bytes(16) % 16) == 0);
    assert((pdx::qsa_kv_row_bytes(8) % 16) == 0);
    assert((pdx::qsa_kv_row_bytes(4) % 16) == 0);

    assert(pdx::parse_mtp_ring_tokens("full") == 0);
    assert(pdx::parse_mtp_ring_tokens("8k") == 8192);
    assert(pdx::parse_mtp_ring_tokens("16K") == 16384);
    assert(pdx::parse_mtp_ring_tokens("32k") == 32768);
    assert(pdx::parse_mtp_ring_tokens("64k") == 65536);
    assert(pdx::parse_mtp_ring_tokens("100") == -1);
    assert(pdx::parse_mtp_ring_tokens("bad") == -1);
    assert(pdx::effective_mtp_ring(131072, 0) == 131072);
    assert(pdx::effective_mtp_ring(131072, 8192) == 8192);
    assert(pdx::effective_mtp_ring(4096, 8192) == 4096);

    // Stock Qwen4-35B-A3B shape: 40 decoder layers (30 GDN + 10 QSA) + 1 MTP QSA = 11 QSA pools.
    pdx::PdxImageMetadata meta{};
    meta.is_moe_qsa = true;
    meta.file_bytes = 12418711552ull;
    meta.shape.hidden = 2048;
    meta.shape.decoder_layers = 40;
    meta.shape.linear_layers = 30;
    meta.shape.value_heads = 32;
    meta.shape.key_heads = 16;
    meta.shape.context = 65536;
    meta.hybrid_state.push_back({meta.file_bytes, 1055588352ull});
    meta.scratchpad.push_back({meta.file_bytes + 1055588352ull, 201326592ull});

    for (int ctx : {4096, 8192, 16384, 32768, 65536, 131072, 262144}) {
        pdx::PdxImageMetadata m_fp32 = meta, m_bf16 = meta, m_fp16kv = meta, m_q4kv = meta, m_mtp8k = meta;
        m_fp32.size_v2_context(ctx, false, 8, 0);
        m_bf16.size_v2_context(ctx, true, 8, 0);
        m_fp16kv.size_v2_context(ctx, true, 16, 0);
        m_q4kv.size_v2_context(ctx, true, 4, 0);
        m_mtp8k.size_v2_context(ctx, true, 8, 8192);
        size_t expected_saving = 11ull * size_t(ctx / 4) * 128ull * 2ull;
        assert(m_fp32.arena_bytes > m_bf16.arena_bytes);
        assert(m_fp32.arena_bytes - m_bf16.arena_bytes == expected_saving);
        assert(m_fp16kv.arena_bytes > m_bf16.arena_bytes);
        assert(m_bf16.arena_bytes > m_q4kv.arena_bytes);
        if (ctx <= 8192)
            assert(m_mtp8k.arena_bytes == m_bf16.arena_bytes);
        else
            assert(m_mtp8k.arena_bytes < m_bf16.arena_bytes);
    }

    char a0[] = "paradox-run", a1[] = "--serve", a2[] = "--model", a3[] = "m.pdx",
         a4[] = "--tokenizer", a5[] = "t.json", a6[] = "--weight-cache-policy", a7[] = "mall-noalloc",
         a8[] = "--qsa-kpool", a9[] = "fp32", a10[] = "--kv-quant", a11[] = "q4",
         a12[] = "--mtp-ring", a13[] = "16k", a14[] = "--spec-mode", a15[] = "adaptive",
         a16[] = "--spec-max-k", a17[] = "6";
    char *argv[] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17};
    auto opts = pdx::server::options(18, argv);
    assert(opts.weight_cache_policy == 3);
    assert(opts.qsa_kpool_bf16 == 0);
    assert(opts.kv_quant_bits == 4);
    assert(opts.mtp_ring_tokens == 16384);
    assert(opts.spec_mode == 2);
    assert(opts.spec_max_k == 6);

    assert(pdx::parse_spec_mode("off") == 0);
    assert(pdx::parse_spec_mode("fixed") == 1);
    assert(pdx::parse_spec_mode("adaptive") == 2);
    assert(pdx::parse_spec_mode("invalid") == -2);

    assert(pdx::resolve_serve_spec_mode(true, -1, -1) == 2);
    assert(pdx::resolve_serve_spec_mode(true, 1, -1) == 1);
    assert(pdx::resolve_serve_spec_mode(true, 0, -1) == 0);
    assert(pdx::resolve_serve_spec_mode(true, -1, 6) == -1);
    assert(pdx::resolve_serve_spec_mode(true, -1, 0) == -1);
    assert(pdx::resolve_serve_spec_mode(false, -1, -1) == -1);

    assert(pdx::supports_adaptive_spec_mode(true, false));
    assert(pdx::supports_adaptive_spec_mode(false, true));
    assert(!pdx::supports_adaptive_spec_mode(false, false));

    {
        std::string raw = R"({"model":"Qwen4-35B-A3B-pdx","input":"hi","speculative_mode":"fixed","speculative_k":4})";
        pdx::server::Json j(256);
        j.parse(raw.data(), raw.size());
        pdx::server::ResponseStore store;
        std::string norm;
        pdx::server::normalize_responses(j, store, norm);
        assert(norm.find(R"("speculative_mode":"fixed")") != std::string::npos);
        assert(norm.find(R"("speculative_k":4)") != std::string::npos);
    }

    // 1. High-predictability workload (alpha=0.90) climbs from K=3 to K=6 and stabilizes.
    auto hw_sec = [](int k) { return 0.0124 * pdx::AdaptiveSpecController::prior_ratio(k); };
    {
        pdx::AdaptiveSpecController ctrl;
        ctrl.reset(8);
        assert(ctrl.current_k() == 3);
        for (int s = 0; s < 30; ++s) {
            int k = ctrl.current_k();
            ctrl.observe_and_select(k, sim_commits(k, 0.90, s), hw_sec(k));
        }
        assert(ctrl.settled_k() >= 4 && ctrl.settled_k() <= 8);
        assert(ctrl.switches <= 6);
    }

    // 2. High-entropy prose (alpha=0.36) drops quickly to K=1 (beating K=6 and K=0).
    {
        pdx::AdaptiveSpecController ctrl;
        ctrl.reset(6);
        for (int s = 0; s < 20; ++s) {
            int k = ctrl.current_k();
            ctrl.observe_and_select(k, sim_commits(k, 0.36, s), hw_sec(k));
        }
        assert(ctrl.settled_k() == 1 || ctrl.settled_k() == 2);
    }

    // 3. Adversarial zero-acceptance (alpha=0.05) falls back to K=0, probes K=1 periodically every 8 steps,
    //    and recovers when workload transitions to structured JSON (alpha=0.92).
    {
        pdx::AdaptiveSpecController ctrl;
        ctrl.reset(6);
        for (int s = 0; s < 18; ++s) {
            int k = ctrl.current_k();
            ctrl.observe_and_select(k, sim_commits(k, 0.05, s), hw_sec(k));
        }
        assert(ctrl.settled_k() == 0);
        assert(ctrl.depth_hist[0] >= 8);
        // Transition to predictable JSON: periodic K=1 reassessment probe detects high acceptance and climbs!
        for (int s = 18; s < 45; ++s) {
            int k = ctrl.current_k();
            ctrl.observe_and_select(k, sim_commits(k, 0.92, s), hw_sec(k));
        }
        assert(ctrl.settled_k() >= 4);
    }

    // 4. Controller CPU overhead check: 200,000 steps must take well under 100 ms (< 500 ns/step).
    {
        pdx::AdaptiveSpecController ctrl;
        ctrl.reset(8);
        auto t0 = std::chrono::steady_clock::now();
        int sink = 0;
        for (int s = 0; s < 200000; ++s) {
            int k = ctrl.current_k();
            sink ^= ctrl.observe_and_select(k, 1 + (s % (k + 1)), 0.020);
        }
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        assert(elapsed_ms < 100.0 && sink != 0x7fffffff);
    }
    return 0;
}
