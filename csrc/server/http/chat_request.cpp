#include "handler.h"
#include "chat_template.h"
#include "gemma_chat.h"
#include "gemma_mm_host.h"

namespace pdx::server {

void Handler::read_stops() {
    ns = ni = 0;
    auto add = [&](int i) {
        if (json[i].type == '"') {
            auto s = json.str(i);
            demand(ns < 32 && !s.empty() && s.size() < 4096, "invalid stop string");
            stops[ns++] = s;
        } else {
            int id = json.number(i, -1);
            demand(ni < 32 && id >= 0 && id < (tokenizer.is_gemma4() ? 262144 : 248320), "invalid stop ID");
            stop_ids[ni++] = id;
        }
    };
    for (View key : {"stop", "stop_token_ids"}) {
        int i = json.field(0, key);
        if (i < 0 || json[i].type == 'n')
            continue;
        if (json[i].type == '[') {
            for (int j = i + 1; j < json[i].end; j = json[j].end)
                add(j);
        } else
            add(i);
    }
}

void Handler::extract_last_user_preview(char *dst, size_t cap) {
    dst[0] = '\0';
    int msgs = json.field(0, "messages");
    if (msgs < 0 || json[msgs].type != '[')
        return;
    View last_user;
    for (int m = msgs + 1; m < json[msgs].end; m = json[m].end) {
        if (json[m].type != '{')
            continue;
        int r = json.field(m, "role");
        int c = json.field(m, "content");
        if (r >= 0 && json[r].type == '"' && json[r].text == "user" && c >= 0) {
            if (json[c].type == '"') {
                last_user = json.str(c);
            } else if (json[c].type == '[') {
                preview_tmp.clear();
                for (int a = c + 1; a < json[c].end && preview_tmp.size() < cap; a = json[a].end) {
                    if (json[a].type == '"') {
                        preview_tmp += json[a].text;
                    } else if (json[a].type == '{') {
                        int tp = json.field(a, "type");
                        View pt = (tp >= 0 && json[tp].type == '"') ? json[tp].text : View{};
                        if (pt == "text") {
                            int tf = json.field(a, "text");
                            if (tf >= 0 && json[tf].type == '"')
                                preview_tmp += json[tf].text;
                        } else if (pt == "image" || pt == "image_url") {
                            preview_tmp += "[image] ";
                        }
                    }
                }
                last_user = preview_tmp;
            }
        }
    }
    copy_preview(dst, cap, last_user);
}

Handler::ChatRequest Handler::prepare_chat(bool detached) {
    double image_decode_ms = 0;
    auto field = [&](View name) { return json.field(0, name); };
    int requested = field("model");
    demand(requested < 0 || json.str(requested) == engine.model_id(), "unknown model");
    const bool is_gemma = tokenizer.is_gemma4();
    const bool is_atem = (chat_family == "muse_atem");
    sampling::Params cfg;
    cfg.presence = json.number(field("presence_penalty"), 0.f);
    cfg.frequency = json.number(field("frequency_penalty"), 0.f);
    cfg.repetition = json.number(field("repetition_penalty"), 1.f);
    int temp_field = field("temperature");
    bool temp_omitted = (temp_field < 0 || json[temp_field].type == 'n');
    if (is_gemma) {
        cfg.temperature = temp_omitted ? 1.f : json.number(temp_field, 1.f);
        cfg.top_p = json.number(field("top_p"), .95f);
        cfg.top_k = json.number(field("top_k"), 64);
    } else if (temp_omitted && is_atem) {
        cfg.temperature = 0.6f;
        cfg.top_p = json.number(field("top_p"), 0.95f);
        cfg.top_k = json.number(field("top_k"), 64);
    } else {
        cfg.temperature = json.number(temp_field, 0.f);
        cfg.top_p = json.number(field("top_p"), 1.f);
        cfg.top_k = json.number(field("top_k"), 0);
    }
    cfg.seed = json.number<uint64_t>(field("seed"), uint64_t(Time::now().time_since_epoch().count()));
    demand(std::abs(cfg.presence) <= 2 && std::abs(cfg.frequency) <= 2 && cfg.repetition > 0 &&
               cfg.temperature >= 0 && cfg.top_k >= 0 && cfg.top_k <= (is_gemma ? 262144 : 248320) && cfg.top_p > 0 &&
               cfg.top_p <= 1,
           "invalid sampling parameter");
    const int max_spec_k = is_atem ? 15 : 8;
    const int spec_field = field("speculative_k");
    const int mode_field = field("speculative_mode");
    int req_mode = -1;
    if (mode_field >= 0 && json[mode_field].type != 'n') {
        demand(json[mode_field].type == '"', "speculative_mode must be string");
        req_mode = pdx::parse_spec_mode(json.str(mode_field));
        demand(req_mode >= 0, "speculative_mode must be off, fixed, or adaptive");
    }
    const bool has_explicit_k = (spec_field >= 0 && json[spec_field].type != 'n');
    const bool adaptive = (req_mode == 2) || (req_mode < 0 && auto_depth && !has_explicit_k);
    int k = (req_mode == 0) ? 0 : json.number(spec_field, default_spec_k);
    demand(k >= 0 && k <= max_spec_k, "speculative_k out of range");
    bool stream = (!detached) && json.boolean(field("stream"), false);
    int so = field("stream_options");
    bool include_usage = (!detached) && (so >= 0 && json[so].type == '{')
                             ? json.boolean(json.field(so, "include_usage"), false)
                             : false;
    int max_field = field("max_tokens");
    if (max_field < 0 || json[max_field].type == 'n')
        max_field = field("max_completion_tokens");
    int maximum = (max_field >= 0 && json[max_field].type != 'n') ? json.number(max_field, 16384) : 16384;
    demand(maximum > 0, "invalid max_tokens");

    int tools_idx = field("tools");
    int tc_choice = field("tool_choice");
    bool choice_none = (tc_choice >= 0 && json[tc_choice].type == '"' && json[tc_choice].text == "none");
    bool has_tools = !choice_none && tools_idx >= 0 && json[tools_idx].type == '[' &&
                     json[tools_idx].end > tools_idx + 1;
    std::vector<ToolParamRule> tool_rules;
    if (has_tools) {
        for (int t = tools_idx + 1; t < json[tools_idx].end; t = json[t].end) {
            if (json[t].type != '{')
                continue;
            int fn = json.field(t, "function");
            int src = (fn >= 0 && json[fn].type == '{') ? fn : t;
            int nm = json.field(src, "name");
            if (nm < 0 || json[nm].type != '"')
                continue;
            View fname = json[nm].text;
            int params = json.field(src, "parameters");
            int props = json.field(params, "properties");
            if (props >= 0 && json[props].type == '{') {
                for (int p = props + 1; p < json[props].end; p = json[p].end) {
                    int tf = json.field(p, "type");
                    std::string ptype;
                    if (tf >= 0 && json[tf].type == '"') {
                        ptype = std::string(json[tf].text);
                    } else if (tf >= 0 && json[tf].type == '[') {
                        for (int u = tf + 1; u < json[tf].end; u = json[u].end) {
                            if (json[u].type == '"' && json[u].text != "null") {
                                ptype = std::string(json[u].text);
                                break;
                            }
                        }
                    }
                    tool_rules.push_back({std::string(fname), std::string(json[p].key), std::move(ptype)});
                }
            }
        }
    }

    bool thinking = true;
    read_stops();
    if (is_gemma) {
        render_chat_gemma4(json, field("messages"), thinking, prompt, response, true);
    } else if (chat_family == "qwen4") {
        render_chat_qwen4(json, field("messages"), thinking, prompt, response, true);
    } else if (is_atem) {
        render_chat_muse_atem(json, field("messages"), prompt, response, true);
        thinking = false;
    } else if (chat_family == "qwen35") {
        int et = field("enable_thinking");
        int ctk = field("chat_template_kwargs");
        int ctk_et = json.field(ctk, "enable_thinking");
        bool has_et = (et >= 0 && json[et].type != 'n') || (ctk_et >= 0 && json[ctk_et].type != 'n');
        int re_idx = field("reasoning_effort");
        if (re_idx < 0 && ctk >= 0 && json[ctk].type == '{')
            re_idx = json.field(ctk, "reasoning_effort");
        bool has_re = (re_idx >= 0 && json[re_idx].type != 'n');
        bool re_off = false;
        if (has_re) {
            demand(json[re_idx].type == '"', "Unexpected reasoning_effort. Expected string or null.");
            View re = json[re_idx].text;
            demand(re == "max" || re == "xhigh" || re == "high" || re == "medium" || re == "low" ||
                       re == "minimal" || re == "off" || re == "none",
                   "Unexpected reasoning effort.");
            re_off = (re == "off" || re == "none");
        }
        if (has_et) {
            bool dflt = (ctk_et >= 0 && json[ctk_et].type != 'n') ? json.boolean(ctk_et, true) : true;
            thinking = (et >= 0 && json[et].type != 'n') ? json.boolean(et, dflt) : dflt;
            if (has_re) {
                if (thinking)
                    demand(!re_off, "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
                else
                    demand(re_off, "Conflicting thinking settings: enable_thinking=false with reasoning_effort.");
            }
        } else if (has_re) {
            thinking = !re_off;
        }
        render_chat(json, field("messages"), thinking, prompt, response, true);
    } else {
        demand(false, "unsupported chat_template_family");
    }

    tr = ParadoxEventRing::TurnReceipt{};
    extract_last_user_preview(tr.user_preview, sizeof(tr.user_preview));
    {
        int ctk = field("chat_template_kwargs");
        int re_idx = field("reasoning_effort");
        if (re_idx < 0 && ctk >= 0 && json[ctk].type == '{')
            re_idx = json.field(ctk, "reasoning_effort");
        if (re_idx >= 0 && json[re_idx].type == '"') {
            size_t len = std::min(json[re_idx].text.size(), sizeof(tr.reasoning_effort) - 1);
            std::memcpy(tr.reasoning_effort, json[re_idx].text.data(), len);
            tr.reasoning_effort[len] = '\0';
        } else if (is_gemma) {
            std::snprintf(tr.reasoning_effort, sizeof(tr.reasoning_effort), "%s", thinking ? "medium" : "off");
        } else if (is_atem) {
            std::snprintf(tr.reasoning_effort, sizeof(tr.reasoning_effort), "medium");
        }
    }

    decoded_images_used = 0;
    size_t audio_count = 0;
    req_images.clear();
    {
        int msgs = field("messages");
        for (int m = msgs + 1; m < json[msgs].end; m = json[m].end) {
            if (json[m].type != '{')
                continue;
            int c = json.field(m, "content");
            if (c < 0 || json[c].type != '[')
                continue;
            // Match template order per message, even for interleaved wire arrays.
            size_t first = req_images.size();
            for (int a = c + 1; a < json[c].end; a = json[a].end) {
                if (json[a].type != '{')
                    continue;
                int tp = json.field(a, "type");
                View pt = (tp >= 0 && json[tp].type == '"') ? json[tp].text : View{};
                if (pt == "input_audio" || pt == "audio") {
                    demand(is_gemma && engine.has_vision(), "Gemma audio sidecar required");
                    demand(req_images.size() < decoded_wav.size(), "too many media parts");
                    int wav = json.field(a, "input_audio");
                    demand(wav >= 0 && json.str(json.field(wav, "format")) == "wav", "expected input_audio WAV");
                    auto &slot = decoded_wav[audio_count++];
                    image::decode_base64_strict_into(json.str(json.field(wav, "data")), slot, audio::max_wav_bytes);
                    auto view = audio::parse_wav(slot.data(), slot.size());
                    MultimodalImageInput inp{};
                    inp.wav_data = slot.data();
                    inp.wav_bytes = slot.size();
                    inp.n_tokens = int(view.frames());
                    auto digest = Sha256::hash(slot.data(), slot.size());
                    std::memcpy(inp.image_sha256, digest.data(), 32);
                    tr.audio_frames += inp.n_tokens;
                    tr.audio_ms += double(view.samples) / 16;
                    req_images.push_back(inp);
                    continue;
                }
                if (pt != "image" && pt != "image_url")
                    continue;
                demand(engine.has_vision(), "vision sidecar not loaded (--vision PATH.pdxv required)");
                demand(!is_gemma || req_images.size() < decoded_wav.size(), "too many media parts");
                int iu = json.field(a, "image_url");
                if (iu < 0)
                    iu = json.field(a, "image");
                demand(iu >= 0, "missing image_url payload");
                View uri;
                if (json[iu].type == '{') {
                    int uf = json.field(iu, "url");
                    demand(uf >= 0 && json[uf].type == '"', "image_url.url must be string");
                    uri = json.str(uf);
                } else if (json[iu].type == '"') {
                    uri = json.str(iu);
                } else {
                    demand(false, "invalid image_url field");
                }
                auto image_start = Time::now();
                pdx::image::decode_data_image_uri_into(uri, encoded_img_buf);
                if (decoded_images_used >= decoded_images.size())
                    decoded_images.emplace_back();
                auto &slot = decoded_images[decoded_images_used++];
                pdx::image::decode_image_rgb_into(encoded_img_buf.data(), encoded_img_buf.size(), slot);
                image_decode_ms += std::chrono::duration<double, std::milli>(Time::now() - image_start).count();
                int n_vis = 0, gh = 0, gw = 0;
                MultimodalImageInput inp{};
                if (is_gemma) {
                    int budget = json.field(a, "visual_token_budget");
                    if (budget < 0)
                        budget = json.field(iu, "visual_token_budget");
                    if (budget < 0)
                        budget = field("visual_token_budget");
                    const int detail = json.field(iu, "detail");
                    inp.visual_token_budget = json.number(budget, detail >= 0 && json.str(detail) == "high" ? 1120 : 280);
                    auto grid = gemma_mm::grid(slot.height, slot.width, inp.visual_token_budget);
                    gh = grid.first;
                    gw = grid.second;
                    n_vis = gh * gw;
                    tr.visual_token_budget += inp.visual_token_budget;
                } else {
                    engine.compute_image_grid(slot.height, slot.width, n_vis, gh, gw);
                }
                demand(n_vis > 0, "invalid image grid");
                inp.n_tokens = n_vis;
                inp.grid_h = gh;
                inp.grid_w = gw;
                inp.raw_width = slot.width;
                inp.raw_height = slot.height;
                std::memcpy(inp.image_sha256, slot.sha256.data(), 32);
                req_images.push_back(inp);
            }
            if (is_gemma)
                std::stable_partition(req_images.begin()+first, req_images.end(),
                                      [](const auto &item) { return !item.wav_data; });
        }
        size_t image_index = 0;
        for (auto &inp : req_images) {
            if (!inp.wav_data) {
                auto &slot = decoded_images[image_index++];
                inp.rgb_data = slot.rgb.data();
                inp.rgb_bytes = slot.rgb.size();
            }
        }
    }

    tokens.clear();
    const int img_tok_id = engine.vision_image_token_id();
    if (!req_images.empty()) {
        demand(img_tok_id >= 0, "vision image_token_id unavailable");
        raw_tokens.clear();
        tokenizer.encode(prompt, raw_tokens);
        size_t img_idx = 0;
        for (int tid : raw_tokens) {
            if (tid == img_tok_id || (is_gemma && tid == 258881)) {
                demand(img_idx < req_images.size(), "unexpected extra image placeholder token");
                auto &inp = req_images[img_idx++];
                demand(!is_gemma || (tid == 258881) == bool(inp.wav_data), "media order mismatch");
                if (is_gemma)
                    tokens.push_back(inp.wav_data ? 256000 : 255999);
                inp.span_start = int(tokens.size());
                demand(tokens.size() + inp.n_tokens < size_t(context), "media exceeds context");
                tokens.insert(tokens.end(), size_t(inp.n_tokens), tid);
                if (is_gemma)
                    tokens.push_back(inp.wav_data ? 258883 : 258882);
            } else {
                tokens.push_back(tid);
            }
        }
        demand(img_idx == req_images.size(), "image placeholder count mismatch");
    } else {
        tokenizer.encode(prompt, tokens, chat_family == "qwen35");
        if (is_gemma)
            demand(std::find(tokens.begin(), tokens.end(), 258881) == tokens.end(), "missing audio payload");
        if (img_tok_id >= 0)
            demand(std::find(tokens.begin(), tokens.end(), img_tok_id) == tokens.end(),
                   "unexpected image placeholder token without image payload");
    }
    demand(tokens.size() < size_t(context), "context limit exceeded");
    maximum = std::min<int>(maximum, context - int(tokens.size()));
    auto last = std::find_if(tokens.rbegin(), tokens.rend(), [&](int id) {
        return is_gemma ? (id == 105 || id == 51) : id == (is_atem ? 200022 : 248045);
    });
    demand(last != tokens.rend(), "missing chat boundary");
    int boundary = std::min(int(last.base() - tokens.begin()), int(tokens.size()) - 1);
    return {.cfg = cfg,
            .k = k,
            .maximum = maximum,
            .boundary = boundary,
            .adaptive = adaptive,
            .stream = stream,
            .include_usage = include_usage,
            .has_tools = has_tools,
            .thinking = thinking,
            .tool_rules = std::move(tool_rules),
            .image_decode_ms = image_decode_ms};
}

} // namespace pdx::server
