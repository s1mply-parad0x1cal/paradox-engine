#include "server.h"
#include "pdx_descriptors.h"
#include "tokenizer.h"
#include "gemma_depth.h"
#include "chat_template.h"
#include "gemma_chat.h"
#include <iostream>
#include <iterator>

namespace pdx::server {

static constexpr int kMaxServerContext = 262144;

static int integer(View v) {
    int n;
    auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    demand(ec == std::errc{} && p == v.end(), "invalid integer");
    return n;
}

Options options(int argc, char **argv) {
    Options o;
    o.self_exe = argv[0];
    for (int i = 2; i < argc; ++i) {
        View key = argv[i];
        if (key == "--coexist") {
            o.coexist = true;
            continue;
        }
        if (key == "--pdxe-vram") {
            o.pdxe_mode = "vram";
            continue;
        }
        if (key == "--pdxe-demand-paged") {
            o.pdxe_mode = "demand-paged";
            continue;
        }
        if (key == "--allow-pdxv-dev-mismatch") {
            o.allow_pdxv_dev_mismatch = true;
            continue;
        }
        demand(i + 1 < argc, "missing serve option");
        View value = argv[++i];
        if (key == "--host")
            demand(value == "127.0.0.1", "server requires loopback");
        else if (key == "--port")
            o.port = integer(value);
        else if (key == "--ctx-size") {
            o.context = integer(value);
            o.context_explicit = true;
        } else if (key == "--model")
            o.image = argv[i];
        else if (key == "--tokenizer")
            o.tokenizer = argv[i];
        else if (key == "--profile")
            o.profile = argv[i];
        else if (key == "--pdxe")
            o.pdxe = argv[i];
        else if (key == "--vision")
            o.vision = argv[i];
        else if (key == "--vision-device")
            o.vision_device = argv[i];
        else if (key == "--pdxe-mode") {
            demand(value == "host" || value == "demand-paged" || value == "demand_paged" || value == "vram" ||
                       value == "device" || value == "auto",
                   "pdxe-mode must be host, demand-paged, vram, or auto");
            o.pdxe_mode = argv[i];
        } else if (key == "--device") {
            if (value == "auto")
                o.device = -1;
            else {
                bool all_digits = !value.empty() &&
                                  std::all_of(value.begin(), value.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; });
                if (all_digits) {
                    o.device = integer(value);
                    demand(o.device >= 0, "invalid device index");
                } else {
                    o.device_selector = argv[i];
                }
            }
        } else if (key == "--vram-reserve-mib") {
            int mib = integer(value);
            demand(mib >= 0, "invalid vram reserve");
            o.vram_reserve_mib = size_t(mib);
        } else if (key == "--prefill-chunk") {
            o.prefill_chunk = integer(value);
        } else if (key == "--yield-budget-ms") {
            o.yield_budget_ms = integer(value);
        } else if (key == "--coexist-yield-us") {
            o.coexist_yield_us = integer(value);
        } else if (key == "--max-queue-depth") {
            o.max_queue_depth = integer(value);
            demand(o.max_queue_depth >= 0 && o.max_queue_depth <= 16, "max-queue-depth must be 0..16");
        } else if (key == "--spec-depth") {
            demand(o.default_spec_k < 0 && !o.gemma_depth_option, "conflicting speculative options");
            o.gemma_depth_option = true;
            o.default_spec_k = gemma::parse_depth(value);
        } else if (key == "--spec-mode") {
            demand(!o.gemma_depth_option, "conflicting speculative options");
            o.spec_mode = pdx::parse_spec_mode(value);
            demand(o.spec_mode >= 0, "spec-mode must be off, fixed, or adaptive");
        } else if (key == "--spec-max-k") {
            o.spec_max_k = integer(value);
            demand(o.spec_max_k >= 0 && o.spec_max_k <= 15, "spec-max-k must be 0..15");
        } else if (key == "--spec-k") {
            demand(!o.gemma_depth_option, "conflicting speculative options");
            o.default_spec_k = integer(value);
            demand(o.default_spec_k >= 0 && o.default_spec_k <= 15, "spec-k must be 0..15");
        } else if (key == "--spec-p-min") {
            o.spec_p_min = std::stof(std::string(value));
            demand(std::isfinite(o.spec_p_min) && o.spec_p_min >= 0.0f && o.spec_p_min <= 1.0f,
                   "spec-p-min must be in 0..1");
        } else if (key == "--weight-cache-policy") {
            o.weight_cache_policy = pdx::parse_weight_cache_policy(value);
            demand(o.weight_cache_policy >= -1, "weight-cache-policy must be auto, temporal, slc, glc-slc, or mall-noalloc");
        } else if (key == "--qsa-kpool") {
            o.qsa_kpool_bf16 = pdx::parse_qsa_kpool_bf16(value);
            demand(o.qsa_kpool_bf16 >= 0, "qsa-kpool must be bf16 or fp32");
        } else if (key == "--kv-quant") {
            o.kv_quant_bits = pdx::parse_kv_quant_bits(value);
            demand(o.kv_quant_bits != 0, "kv-quant must be fp16, q8, or q4");
        } else if (key == "--mtp-ring") {
            o.mtp_ring_tokens = pdx::parse_mtp_ring_tokens(value);
            demand(o.mtp_ring_tokens >= 0, "mtp-ring must be full, 8k, 16k, 32k, or 64k");
        } else if (key == "--render-chat") {
            demand(value == "auto" || value == "qwen35" || value == "qwen4" || value == "muse_atem" || value == "gemma4_unified",
                   "render-chat mode must be auto, qwen35, qwen4, muse_atem, or gemma4_unified");
            o.render_chat_override = argv[i];
        } else
            throw std::runtime_error("unknown serve option");
    }
    if (o.coexist && o.yield_budget_ms == 0)
        o.yield_budget_ms = 16;
    if (o.prefill_chunk != 0)
        demand(o.prefill_chunk >= 64 && o.prefill_chunk <= 512 && (o.prefill_chunk % 64 == 0),
               "invalid prefill-chunk");
    demand(o.yield_budget_ms >= 0 && o.coexist_yield_us >= 0, "invalid coexist budget");
    demand(!(o.spec_mode == 2 && o.default_spec_k >= 0), "conflicting --spec-mode adaptive and --spec-k");
    demand(!(o.spec_mode == 0 && o.default_spec_k > 0), "conflicting --spec-mode off and --spec-k");
    if (o.spec_mode == 0)
        o.default_spec_k = 0;
    demand(o.port >= 0 && o.port <= 65535 && o.context > 0 && o.context <= kMaxServerContext && o.image && o.tokenizer,
           "invalid serve options");
    return o;
}

int render_chat_cli(const char *mode, const char *tokenizer_path, const char *family_override) {
    try {
        std::string body((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        demand(!body.empty() && body.size() <= size_t(max_input_bytes), "invalid input JSON size");
        Json j(65536);
        j.parse(body.data(), body.size());
        demand(j[0].type == '{', "expected object");
        Tokenizer tok(tokenizer_path, kMaxServerContext);
        View eff_mode = View(mode);
        demand(eff_mode == "auto" || eff_mode == "qwen35" || eff_mode == "qwen4" || eff_mode == "muse_atem" || eff_mode == "gemma4_unified",
               "render-chat mode must be auto, qwen35, qwen4, muse_atem, or gemma4_unified");
        if (eff_mode == "auto") {
            if (family_override && *family_override)
                eff_mode = View(family_override);
            else if (tok.is_gemma4())
                eff_mode = "gemma4_unified";
            else if (tok.piece(200022) == "<|start|>")
                eff_mode = "muse_atem";
            else
                eff_mode = tok.has_nfc_normalizer() ? "qwen35" : "qwen4";
        }
        std::string prompt, buffer;
        bool thinking = true;
        demand((eff_mode == "gemma4_unified") == tok.is_gemma4(), "incompatible Gemma tokenizer");
        if (eff_mode == "gemma4_unified") {
            render_chat_gemma4(j, j.field(0, "messages"), thinking, prompt, buffer);
        } else if (eff_mode == "qwen4") {
            render_chat_qwen4(j, j.field(0, "messages"), thinking, prompt, buffer);
        } else if (eff_mode == "muse_atem") {
            render_chat_muse_atem(j, j.field(0, "messages"), prompt, buffer);
            thinking = false;
        } else if (eff_mode == "qwen35") {
            int et = j.field(0, "enable_thinking");
            int ctk_et = j.field(j.field(0, "chat_template_kwargs"), "enable_thinking");
            bool dflt = (ctk_et >= 0 && j[ctk_et].type != 'n') ? j.boolean(ctk_et, true) : true;
            thinking = (et >= 0 && j[et].type != 'n') ? j.boolean(et, dflt) : dflt;
            render_chat(j, j.field(0, "messages"), thinking, prompt, buffer);
        } else {
            demand(false, "render-chat mode must be auto, qwen35, qwen4, muse_atem, or gemma4_unified");
        }
        std::vector<int> ids;
        tok.encode(prompt, ids);
        std::string out = "{\"prompt\":";
        quote(out, prompt);
        out += thinking ? ",\"thinking\":true,\"token_ids\":[" : ",\"thinking\":false,\"token_ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i)
                out += ',';
            out += std::to_string(ids[i]);
        }
        out += "]}\n";
        fwrite(out.data(), 1, out.size(), stdout);
        fflush(stdout);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}

} // namespace pdx::server
