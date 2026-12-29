#include "server.h"
#include "http_parse.h"
#include "gemma_mm_host.h"
#include "../common/gemma_depth.h"
#include "paradox_tap.h"
#include "telemetry.h"
#include "tokenizer.h"
#include "turn_queue.h"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace pdx::server {
using namespace std::literals;
volatile sig_atomic_t quitting = 0;
static constexpr int kMaxServerContext = 262144;
static constexpr size_t kMaxHttpWireBytes = 16u << 20;
using Time = std::chrono::steady_clock;
static void terminate(int) { quitting = 1; }
static int integer(View v) {
    int n;
    auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    demand(ec == std::errc{} && p == v.end(), "invalid integer");
    return n;
}
static void append_k_hist_json(std::string &out, const ParadoxEventRing::TurnReceipt &tr, bool dflash_mode = false) {
    const int n = (dflash_mode || tr.spec_k > 8) ? 16 : 9;
    out += "\"k_hist\":[";
    for (int i = 0; i < n; ++i) {
        if (i)
            out.push_back(',');
        out += std::to_string(tr.k_hist[i]);
    }
    out.push_back(']');
}
static uint64_t parse_u64_safe(View v, uint64_t fallback = 0) {
    uint64_t n = fallback;
    auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    return (ec == std::errc{} && p == v.end()) ? n : fallback;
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
        } else if (key == "--spec-k") {
            demand(!o.gemma_depth_option, "conflicting speculative options");
            o.default_spec_k = integer(value);
            demand(o.default_spec_k >= 0 && o.default_spec_k <= 15, "spec-k must be 0..15");
        } else if (key == "--spec-p-min") {
            o.spec_p_min = std::stof(std::string(value));
            demand(std::isfinite(o.spec_p_min) && o.spec_p_min >= 0.0f && o.spec_p_min <= 1.0f,
                   "spec-p-min must be in 0..1");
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
    demand(o.port >= 0 && o.port <= 65535 && o.context > 0 && o.context <= kMaxServerContext && o.image && o.tokenizer,
           "invalid serve options");
    return o;
}
struct Fd {
    int fd;
    ~Fd() {
        if (fd >= 0)
            close(fd);
    }
};
static int bound_listen_port = 0;
int listen_local(int port) {
    struct sigaction action{};
    action.sa_handler = terminate;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, nullptr);
    sigaction(SIGINT, &action, nullptr);
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd >= 0 && port > 0) {
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    demand(fd >= 0 && bind(fd, (sockaddr *)&addr, sizeof(addr)) == 0 && listen(fd, 32) == 0,
           "localhost bind failed");
    socklen_t n = sizeof(addr);
    demand(getsockname(fd, (sockaddr *)&addr, &n) == 0, "getsockname");
    bound_listen_port = ntohs(addr.sin_port);
    fprintf(stderr, "{\"listen\":\"127.0.0.1\",\"port\":%d}\n", bound_listen_port);
    return fd;
}
static int ready(int fd, short flags, int ms) {
    pollfd p{fd, flags, 0};
    int n = poll(&p, 1, ms);
    if (n <= 0)
        return 0;
    return p.revents;
}
static std::atomic<int> active_client{-1};
static std::atomic<bool> explicit_abort{false};
void request_explicit_abort() { explicit_abort.store(true, std::memory_order_release); }
void clear_explicit_abort() { explicit_abort.store(false, std::memory_order_release); }
bool interrupted() {
    if (quitting || explicit_abort.load(std::memory_order_acquire))
        return true;
    int cli = active_client.load(std::memory_order_acquire);
    return cli >= 0 && (ready(cli, POLLRDHUP, 0) & (POLLHUP | POLLERR | POLLRDHUP));
}
static bool send_all(int fd, View msg) {
    if (fd < 0)
        return true;
    auto deadline = Time::now() + 5s;
    while (!msg.empty() && !quitting) {
        auto n = send(fd, msg.data(), msg.size(), MSG_NOSIGNAL);
        if (n > 0)
            msg.remove_prefix(n);
        else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            if (Time::now() >= deadline)
                return false;
            ready(fd, POLLOUT, 25);
        } else
            return false;
    }
    return msg.empty();
}
static bool reply(int fd, const char *status, View body) {
    char header[256];
    int n = snprintf(
        header, sizeof(header),
        "HTTP/1.1 %s\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n",
        status, body.size());
    return send_all(fd, bounded_snprintf_view(header, sizeof(header), n)) && send_all(fd, body);
}
static Request read_request(int fd, std::vector<char> &buf) {
    auto deadline = Time::now() + 5s;
    size_t used = 0, body = 0, length = 0, start = 0;
    View line;
    Request out{};
    while (!quitting && Time::now() < deadline) {
        if (!ready(fd, POLLIN, 25))
            continue;
        auto n = recv(fd, buf.data() + used, buf.size() - used, 0);
        demand(n > 0, "incomplete request");
        used += size_t(n);
        if (try_parse_http_request(buf.data(), used, buf.size(), start, body, length, line, out))
            return out;
    }
    throw std::runtime_error("request timeout");
}
static void warm(std::string &s, size_t n) {
    prefault(s, n);
}
} // namespace pdx::server
#include "chat_template.h"
#include "gemma_chat.h"
#include "tool_parse.h"
#include "response_events.h"
#include "retrieval.h"
namespace pdx::server {

struct Handler {
    Engine &engine;
    Tokenizer tokenizer;
    int context;
    Json json{131072};
    std::string wire;
    std::string prompt, content, reasoning, pending, packet, response, tap_buf, step_text, draft_text, tool_capture,
        preview_tmp;
    std::vector<int> tokens, raw_tokens;
    std::vector<uint8_t> encoded_img_buf;
    std::vector<pdx::image::RgbImage> decoded_images;
    size_t decoded_images_used = 0;
    std::array<std::vector<uint8_t>, 16> decoded_wav;
    std::vector<MultimodalImageInput> req_images;
    std::array<View, 32> stops{};
    std::array<int, 32> stop_ids{};
    int ns = 0, ni = 0;
    int default_spec_k = 6;
    bool auto_depth = false;
    std::string chat_family;
    bool is_dflash_model = false;
    ResponseStore store;
    ResponseEvents events{send_all};
    retrieval::Plan lookup;
    std::string retrieval_metadata;
    std::string history;
    int reasoning_tokens = 0;
    ParadoxEventRing &ring;
    GpuPowerReader &power;
    GpuPowerReader &vision_power;
    bool vision_offload = false;
    ParadoxEventRing::TurnReceipt tr{};
    uint64_t turn = 0;

    Handler(Engine &e, const Options &o, ParadoxEventRing &r, GpuPowerReader &pw,
            GpuPowerReader &vpw, bool vis_offload)
        : engine(e), tokenizer(o.tokenizer, o.context), context(o.context),
          default_spec_k(o.default_spec_k >= 0 ? o.default_spec_k : e.default_speculative_k()),
          auto_depth(o.default_spec_k < 0 && e.chat_template_family() == "gemma4_unified"),
          chat_family((o.render_chat_override && View(o.render_chat_override) != "auto")
                          ? std::string(o.render_chat_override)
                          : std::string(e.chat_template_family())),
          is_dflash_model(e.info().spec_mode == "MTP_DFLASH_16"),
          ring(r), power(pw), vision_power(vpw), vision_offload(vis_offload) {
        demand(tokenizer.is_gemma4() == (chat_family == "gemma4_unified") &&
               tokenizer.is_gemma4() == (e.chat_template_family() == "gemma4_unified"),
               "Gemma model, template and tokenizer mismatch");
        warm(prompt, max_input_bytes);
        warm(content, 4 * max_input_bytes);
        warm(reasoning, 4 * max_input_bytes);
        warm(pending, 65536);
        warm(packet, 8 * max_input_bytes);
        warm(response, 32 * max_input_bytes);
        warm(tap_buf, 4096);
        warm(step_text, 4096);
        warm(draft_text, 4096);
        warm(tool_capture, 4 * max_input_bytes);
        warm(preview_tmp, 1024);
        prefault(tokens, context + 1024);
        prefault(raw_tokens, context + 1024);
        decoded_images.reserve(16);
        req_images.reserve(16);
        if (engine.has_vision()) {
            prefault(encoded_img_buf, 4u << 20);
            encoded_img_buf.clear();
            if (tokenizer.is_gemma4())
                for (auto &wav : decoded_wav) {
                    prefault(wav, audio::max_wav_bytes);
                    wav.clear();
                }
            decoded_images.resize(4);
            for (auto &slot : decoded_images) {
                prefault(slot.rgb, 4u << 20);
                slot.rgb.clear();
            }
        }
        warm(wire, kMaxHttpWireBytes + max_input_bytes);
        warm(history, max_input_bytes);
        warm(retrieval_metadata, 256 << 10);
        auto *tp = reinterpret_cast<volatile unsigned char *>(&tr);
        for (size_t i = 0; i < sizeof(tr); i += 4096)
            tp[i] = 0;
    }

    void read_stops() {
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

    void envelope(std::string &s, bool stream) {
        s = "{\"id\":\"chatcmpl-";
        char id[32];
        auto [p, ec] = std::to_chars(id, id + 32, turn);
        s.append(id, p);
        s += "\",\"created\":";
        char now[32];
        auto [t, err] = std::to_chars(now, now + 32, std::time(nullptr));
        s.append(now, t);
        s += ",\"model\":";
        quote(s, engine.model_id());
        s += ",\"object\":\"chat.completion";
        if (stream)
            s += ".chunk";
        s += "\",\"choices\":[{\"index\":0,";
    }

    bool event(int fd, View key, View value, const char *finish = nullptr, View metadata = {}) {
        if (fd < 0)
            return true;
        if (events.enabled)
            return events.delta(key == "reasoning_content", value);
        envelope(packet, true);
        packet += "\"delta\":{";
        if (!key.empty()) {
            quote(packet, key);
            packet += ':';
            quote(packet, value);
        }
        packet += "},\"finish_reason\":";
        if (finish)
            quote(packet, finish);
        else
            packet += "null";
        packet += "}]";
        if (!metadata.empty()) {
            packet += R"(,"retrieval":)";
            packet += metadata;
        }
        packet += '}';
        return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
    }

    bool tool_call_event(int fd, int idx, const ParsedToolCall &tc) {
        if (fd < 0)
            return true;
        if (events.enabled)
            return events.tool(tc);
        envelope(packet, true);
        packet += "\"delta\":{\"tool_calls\":[{\"index\":";
        packet += std::to_string(idx);
        packet += ",\"id\":";
        quote(packet, tc.id);
        packet += ",\"type\":\"function\",\"function\":{\"name\":";
        quote(packet, tc.name);
        packet += ",\"arguments\":";
        quote(packet, tc.arguments);
        packet += "}}]},\"finish_reason\":null}]}";
        return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
    }

    bool usage_event(int fd, size_t prompt_toks, int generated, int cached) {
        if (fd < 0)
            return true;
        packet = "{\"id\":\"chatcmpl-";
        packet += std::to_string(turn);
        packet += "\",\"created\":";
        packet += std::to_string(std::time(nullptr));
        packet += ",\"model\":";
        quote(packet, engine.model_id());
        packet += ",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":";
        packet += std::to_string(prompt_toks);
        packet += ",\"completion_tokens\":";
        packet += std::to_string(generated);
        packet += ",\"total_tokens\":";
        packet += std::to_string(prompt_toks + size_t(generated));
        packet += ",\"prompt_tokens_details\":{\"cached_tokens\":";
        packet += std::to_string(cached);
        packet += R"(},"completion_tokens_details":{"reasoning_tokens":)";
        packet += std::to_string(reasoning_tokens);
        packet += "}}}";
        return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
    }

    static void copy_preview(char *dst, size_t cap, std::string_view src) {
        size_t n = std::min(cap - 1, src.size());
        // Avoid truncating mid-UTF-8 multibyte sequence
        while (n > 0 && n < src.size() && (static_cast<unsigned char>(src[n]) & 0xC0) == 0x80)
            --n;
        if (n > 0)
            std::memcpy(dst, src.data(), n);
        dst[n] = '\0';
    }

    struct PrefillTapCtx {
        Handler *self;
        uint64_t turn_id;
        Time::time_point last_tp;
        double *joules_acc;
    };

    static void on_prefill_chunk(void *vctx, int pos, int chunk_len, int total) {
        auto *ctx = static_cast<PrefillTapCtx *>(vctx);
        auto now = Time::now();
        double dt = std::chrono::duration<double>(now - ctx->last_tp).count();
        ctx->last_tp = now;
        auto ps = ctx->self->power.sample_active();
        if (ps.valid && dt > 0.0)
            *(ctx->joules_acc) += ps.watts * dt;
        {
            std::lock_guard<std::mutex> lk(ctx->self->ring.mu);
            ctx->self->ring.ring_pos = pos;
            if (ps.valid)
                ctx->self->ring.last_watts = ps.watts;
            if (ps.pstate >= 0)
                ctx->self->ring.last_pstate = ps.pstate;
            ctx->self->ring.last_active_tp = now;
        }
        char buf[ParadoxEventRing::kSlotBytes];
        int n = snprintf(buf, sizeof(buf),
                         "{\"type\":\"prefill_chunk\",\"turn_id\":%llu,\"pos\":%d,\"chunk\":%d,"
                         "\"total\":%d,\"power_w\":%.2f,\"pstate\":%d}",
                         (unsigned long long)ctx->turn_id, pos, chunk_len, total,
                         ps.valid ? ps.watts : 0.0, ps.pstate);
        if (n > 0)
            ctx->self->ring.publish(bounded_snprintf_view(buf, sizeof(buf), n));
    }

    void extract_last_user_preview(char *dst, size_t cap) {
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

    void delete_response(int fd, View id) {
        if (!store.erase(id)) {
            reply(fd, "404 Not Found", R"({"error":{"type":"invalid_request_error","message":"Unknown response","code":"response_not_found"}})");
            return;
        }
        packet = R"({"object":"response.deleted","deleted":true,"id":)";
        quote(packet, id);
        packet += '}';
        reply(fd, "200 OK", packet);
    }

    void turn_error(int fd, bool started, View message) {
        if (started) {
            if (events.enabled)
                events.finish("failed", response);
            return;
        }
        packet = R"({"error":{"type":"invalid_request_error","message":)";
        quote(packet, message);
        packet += R"(,"code":)";
        if (message == "previous_response_not_found")
            quote(packet, message);
        else
            packet += "null";
        packet += "}}";
        reply(fd, "400 Bad Request", packet);
    }

    void persist(View answer, View thought, const std::vector<ParsedToolCall> &calls) {
        if (!events.store || history.empty()) {
            events.store = false;
            return;
        }
        history += R"(,{"role":"assistant","content":)";
        quote(history, answer);
        if (!thought.empty()) {
            history += R"(,"reasoning_content":)";
            quote(history, thought);
        }
        if (!calls.empty()) {
            history += R"(,"tool_calls":[)";
            for (const auto &tc : calls) {
                if (&tc != &calls.front())
                    history += ',';
                wire::call(history, tc.id, tc.name, tc.arguments);
            }
            history += ']';
        }
        history += '}';
        events.store = store.put(events.id(), history);
    }

#include "retrieval_turn.inc"

    // The same decoder and prefix checkpoint serve both wire protocols.
    void execute_turn(int fd, char *body, size_t bytes, bool detached, uint64_t assigned_turn_id,
                      uint64_t pre_start_seq, bool &started, ClientTag client, WireSurface surface) {
        auto request_start = Time::now();
        double image_decode_ms = 0, ttft_ms = 0;
        active_client.store(detached ? -1 : fd, std::memory_order_release);
        events.enabled = surface == WireSurface::Responses;
        reasoning_tokens = 0;
        json.parse(body, bytes);
        demand(json[0].type == '{', "expected object");
        int retrieval_index = json.field(0, "retrieval");
        if (retrieval_index >= 0) {
            demand(!detached, "retrieval requires a connected client");
            execute_retrieval(fd, retrieval_index, assigned_turn_id, started, client, surface);
            return;
        }
        if (events.enabled) {
            auto range = normalize_responses(json, store, wire);
            history.clear();
            if (range.length < max_input_bytes && json.boolean(json.field(0, "store"), true))
                history.assign(wire, range.start, range.length);
            json.parse(wire.data(), wire.size());
            events.reset(fd, json, engine.model_id());
        } else if (wire::normalize_chat(json, wire)) {
            json.parse(wire.data(), wire.size());
        }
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
        const bool adaptive = auto_depth && (spec_field < 0 || json[spec_field].type == 'n');
        int k = json.number(spec_field, default_spec_k);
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

        turn = assigned_turn_id ? assigned_turn_id : (turn + 1);
        tr.turn_id = turn;
        tr.client_tag = client;
        tr.wire_surface = surface;
        tr.queued_requests = ring.queued_requests.load(std::memory_order_relaxed);
        tr.prompt_tokens = int(tokens.size());
        if (adaptive) k = gemma::cursor_depth(tr.prompt_tokens - 1);
        tr.spec_k = k;
        tr.detached = detached;

        auto turn_t0 = Time::now();
        double total_joules = 0.0;

        // Publish turn_start into observer ring
        tap_buf.clear();
        tap_buf += "{\"type\":\"turn_start\",\"turn_id\":";
        tap_buf += std::to_string(turn);
        tap_buf += ",\"detached\":";
        tap_buf += detached ? "true" : "false";
        tap_buf += ",\"prompt_tokens\":";
        tap_buf += std::to_string(tokens.size());
        tap_buf += ",\"spec_k\":";
        tap_buf += std::to_string(k);
        tap_buf += ",\"thinking\":";
        tap_buf += thinking ? "true" : "false";
        tap_buf += ",\"visual_tokens\":";
        {
            int vt = 0;
            for (const auto &im : req_images)
                if (!im.wav_data)
                    vt += im.n_tokens;
            tr.visual_tokens = vt;
            tap_buf += std::to_string(vt);
            append_turn_media_json(tap_buf, tr);
        }
        tap_buf += ",\"reasoning_effort\":";
        json_append_escaped(tap_buf, tr.reasoning_effort);
        tap_buf += ",\"user_preview\":";
        const size_t preview_start = tap_buf.size();
        json_append_escaped(tap_buf, tr.user_preview);
        if (tap_buf.size() + 1 > ParadoxEventRing::kSlotBytes - 42) {
            tap_buf.resize(preview_start);
            tap_buf += "\"\"";
        }
        tap_buf += '}';
        uint64_t start_seq = ring.publish(tap_buf);
        tr.start_seq = pre_start_seq ? pre_start_seq : start_seq;
        TurnObserverGuard observer_guard(ring, tr);
        {
            std::lock_guard<std::mutex> lk(ring.mu);
            ring.busy = true;
            ring.client_tag = client;
            ring.wire_surface = surface;
            ring.cached_tokens = 0;
            ring.active_turn_id = turn;
            ring.active_turn_start_seq = tr.start_seq;
        }

        constexpr View stream_header =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if (events.enabled && stream) {
            started = true;
            events.input = int(tokens.size());
            if (!send_all(fd, stream_header) || !events.begin())
                return;
        }

        PrefillTapCtx pctx{this, turn, turn_t0, &total_joules};
        engine.set_prefill_progress(&Handler::on_prefill_chunk, &pctx);
        int cached = 0;
        MultimodalBeginStats mm{};
        bool aborted_prefill = false;
        const GpuPowerReader &vit_pw = vision_offload ? vision_power : power;
        auto pw_before_mm = !req_images.empty() ? vit_pw.sample_active() : GpuPowerReader::Sample{};
        try {
            mm = engine.begin_multimodal(tokens, boundary, req_images, cfg, adaptive ? -1 : k);
            cached = mm.cached_tokens;
        } catch (const std::exception &e) {
            engine.set_prefill_progress(nullptr, nullptr);
            if (View(e.what()) == "request interrupted") {
                aborted_prefill = true;
            } else {
                {
                    std::lock_guard<std::mutex> lk(ring.mu);
                    ring.busy = false;
                    ring.active_turn_id = 0;
                }
                throw;
            }
        }
        engine.set_prefill_progress(nullptr, nullptr);

        auto prefill_t1 = Time::now();
        double prefill_s = std::max(1e-6, std::chrono::duration<double>(prefill_t1 - turn_t0).count());
        int prefilled = std::max(0, int(tokens.size()) - cached);
        tr.cached_tokens = cached;
        ring.publish_cache(turn, cached);
        events.cached = cached;
        events.input = int(tokens.size());
        tr.prefix_reuse_pct = tokens.empty() ? 0.0 : (100.0 * double(cached) / double(tokens.size()));
        tr.pp_tok_s = (prefilled > 0) ? (double(prefilled) / prefill_s) : 0.0;
        if (!aborted_prefill)
            tr.visual_tokens = mm.visual_tokens;
        tr.images_encoded = mm.images_encoded;
        tr.images_cached = mm.images_cached;
        tr.vit_ms = mm.vit_ms;
        tr.audio_embed_ms = mm.audio_embed_ms;
        observer_guard.progress(0, 0, engine.current_pos(), total_joules, 0);
        if (mm.images_encoded > 0 && mm.vit_ms > 0.0) {
            auto pw_after_mm = vit_pw.sample_active();
            double avg_w = 0.0;
            if (pw_before_mm.valid && pw_after_mm.valid)
                avg_w = 0.5 * (pw_before_mm.watts + pw_after_mm.watts);
            else if (pw_after_mm.valid)
                avg_w = pw_after_mm.watts;
            else if (pw_before_mm.valid)
                avg_w = pw_before_mm.watts;
            if (avg_w > 0.0) {
                tr.j_per_image = (avg_w * (mm.vit_ms / 1000.0)) / double(mm.images_encoded);
                tr.j_per_image_available = true;
            }
        }

        if (aborted_prefill) {
            if (events.enabled) {
                if (events.finish("failed", response) && !stream)
                    reply(fd, "200 OK", response);
                return;
            }
            if (!detached)
                throw std::runtime_error("request interrupted");
            return;
        }

        auto before = traffic();
        if (stream && !events.enabled) {
            started = true;
            if (!send_all(fd, stream_header) || !event(fd, "role", "assistant"))
                return;
        }
        const bool emit_output = stream || events.enabled;
        content.clear();
        reasoning.clear();
        pending.clear();
        tool_capture.clear();
        std::vector<ParsedToolCall> parsed_tool_calls;
        bool in_tool_capture = false;
        GemmaOutput gemma(is_gemma && prompt.ends_with("<|channel>thought\n"));
        bool atem_in_header = is_atem;
        std::string atem_header;
        std::string atem_recipient;
        int generated = 0, steps = 0;
        bool stopped = false, disconnected = false, aborted = false;
        uint64_t pdxe_h2d_total = 0;

        auto drain_atem_capture = [&]() {
            if (tool_capture.empty())
                return;
            const size_t prev_n = parsed_tool_calls.size();
            if (parse_atem_tool_calls(tool_capture, atem_recipient, tool_rules, turn, parsed_tool_calls)) {
                for (size_t idx = prev_n; idx < parsed_tool_calls.size(); ++idx) {
                    if (emit_output && !tool_call_event(fd, int(idx), parsed_tool_calls[idx])) {
                        disconnected = true;
                        break;
                    }
                }
            } else {
                content += tool_capture;
                if (emit_output && !event(fd, "content", tool_capture))
                    disconnected = true;
            }
            tool_capture.clear();
        };

        auto drain_tool_capture = [&](bool final_drain) {
            constexpr View open_tag = "<tool_call>";
            constexpr View close_tag = "</tool_call>";
            for (;;) {
                auto open_pos = tool_capture.find(open_tag);
                if (open_pos == std::string::npos)
                    break;
                auto close_pos = tool_capture.find(close_tag, open_pos + open_tag.size());
                if (close_pos == std::string::npos)
                    break;
                View inner(tool_capture.data() + open_pos + open_tag.size(),
                           close_pos - (open_pos + open_tag.size()));
                ParsedToolCall tc;
                if (parse_tool_call_block(inner, tool_rules, turn, int(parsed_tool_calls.size()), tc)) {
                    int idx = int(parsed_tool_calls.size());
                    parsed_tool_calls.push_back(std::move(tc));
                    if (emit_output && !tool_call_event(fd, idx, parsed_tool_calls.back())) {
                        disconnected = true;
                        return;
                    }
                }
                tool_capture.erase(0, close_pos + close_tag.size());
            }
            if (final_drain && !tool_capture.empty()) {
                if (parsed_tool_calls.empty()) {
                    content += tool_capture;
                    if (emit_output && !event(fd, "content", tool_capture))
                        disconnected = true;
                }
                tool_capture.clear();
            }
        };

        auto flush = [&](bool final) {
            constexpr View tc_open = "<tool_call>";
            size_t n = pending.size(), keep = 0;
            for (int i = 0; i < ns; ++i) {
                auto at = pending.find(stops[i]);
                if (at != View::npos) {
                    stopped = true;
                    n = std::min(n, at);
                }
                if (!final)
                    for (size_t len = 1; len < stops[i].size() && len <= pending.size(); ++len)
                        if (View(pending).ends_with(stops[i].substr(0, len)))
                            keep = std::max(keep, len);
            }
            if (!final && !stopped && has_tools && !thinking && !in_tool_capture && !is_atem && !is_gemma) {
                for (size_t len = 1; len < tc_open.size() && len <= pending.size(); ++len)
                    if (View(pending).ends_with(tc_open.substr(0, len)))
                        keep = std::max(keep, len);
                if (content.empty() && parsed_tool_calls.empty() && pending.size() <= 4 &&
                    View(pending).find_first_not_of("\r\n") == View::npos)
                    keep = std::max(keep, pending.size());
            }
            if (!stopped)
                n = std::min(n, pending.size() - keep);
            size_t pos = 0, valid = 0;
            while (pos < n) {
                unsigned c = (unsigned char)pending[pos];
                int width = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
                if (pos + width > n)
                    break;
                size_t next = pos;
                try {
                    codepoint(View(pending).substr(0, n), next);
                } catch (const std::exception &) {
                    pending.replace(pos, 1, "\xef\xbf\xbd");
                    n += 2;
                    next = pos + 3;
                }
                pos = next;
                valid = next;
            }
            if ((stopped || final) && valid < n) {
                pending.replace(valid, n - valid, "\xef\xbf\xbd");
                valid += 3;
            }
            View piece(pending.data(), valid);
            if ((has_tools && !thinking && !is_atem && !is_gemma) || (is_atem && in_tool_capture)) {
                if (!in_tool_capture) {
                    auto at = piece.find(tc_open);
                    if (at != View::npos) {
                        View prefix = piece.substr(0, at);
                        if (!(content.empty() && prefix.find_first_not_of("\r\n") == View::npos) &&
                            !prefix.empty()) {
                            demand(content.size() + prefix.size() <= 4 * max_input_bytes, "response too large");
                            content += prefix;
                            if (emit_output && !event(fd, "content", prefix))
                                disconnected = true;
                        }
                        in_tool_capture = true;
                        tool_capture.append(piece.data() + at, piece.size() - at);
                        pending.erase(0, valid);
                        if (stopped)
                            pending.clear();
                        drain_tool_capture(final || stopped);
                        return;
                    }
                } else {
                    demand(tool_capture.size() + valid <= 4 * max_input_bytes, "response too large");
                    tool_capture.append(piece.data(), valid);
                    pending.erase(0, valid);
                    if (stopped)
                        pending.clear();
                    if (!is_atem)
                        drain_tool_capture(final || stopped);
                    return;
                }
            }
            auto &dest = thinking ? reasoning : content;
            demand(dest.size() + valid <= 4 * max_input_bytes, "response too large");
            dest += piece;
            if (emit_output && valid && !event(fd, thinking ? "reasoning_content" : "content", piece))
                disconnected = true;
            pending.erase(0, valid);
            if (stopped)
                pending.clear();
        };

        auto decode_t0 = Time::now();
        auto step_prev_tp = decode_t0;
        double decode_joules = 0.0;
        auto last_pw_sample_tp = decode_t0;
        auto last_pw = power.sample_active();

        while (generated < maximum && !stopped && !disconnected && !quitting) {
            if (explicit_abort.load(std::memory_order_acquire)) {
                aborted = true;
                break;
            }
            if (!detached && fd >= 0 && (ready(fd, POLLRDHUP, 0) & (POLLERR | POLLHUP | POLLRDHUP))) {
                disconnected = true;
                break;
            }
            int ids[16]{};
            int draft_ids[16]{};
            int draft_n = 0;
            size_t step_h2d = 0;
            const bool want_drafts = (ring.active_observers.load(std::memory_order_relaxed) > 0);
            int n = engine.next_with_drafts(ids, draft_ids, &draft_n, &step_h2d, want_drafts);
            auto step_now = Time::now();
            if (!steps && n > 0) ttft_ms = std::chrono::duration<double, std::milli>(step_now - request_start).count();
            double step_dt = std::max(1e-6, std::chrono::duration<double>(step_now - step_prev_tp).count());
            step_prev_tp = step_now;
            if (std::chrono::duration<double>(step_now - last_pw_sample_tp).count() >= 0.05) {
                last_pw = power.sample_active();
                last_pw_sample_tp = step_now;
            }
            if (last_pw.valid) {
                decode_joules += last_pw.watts * step_dt;
                total_joules += last_pw.watts * step_dt;
            }
            pdxe_h2d_total += step_h2d;
            ++steps;
            int acc_drafts = std::max(0, std::min(15, n - 1));
            tr.k_hist[acc_drafts]++;

            // Collect committed step text for observer event without affecting main UTF-8 stream
            int step_committed = 0;
            step_text.clear();
            bool step_thinking = thinking;
            for (int i = 0; i < n && generated < maximum && !stopped && !disconnected; ++i) {
                int id = ids[i];
                ++generated;
                events.generated = generated;
                ++step_committed;
                if (is_gemma) {
                    if (std::find(stop_ids.begin(), stop_ids.begin() + ni, id) != stop_ids.begin() + ni) {
                        flush(true);
                        stopped = true;
                        break;
                    }
                    ParsedToolCall tc;
                    using Kind = GemmaOutput::Kind;
                    auto kind = gemma.push(id, tokenizer.piece(id), turn, parsed_tool_calls.size(), tc);
                    if (kind == Kind::Stop) {
                        flush(true);
                        stopped = true;
                    } else if (kind == Kind::Tool) {
                        flush(true);
                        if (!has_tools)
                            stopped = true;
                        if (!stopped && !disconnected) {
                            int idx = int(parsed_tool_calls.size());
                            parsed_tool_calls.push_back(std::move(tc));
                            if (emit_output && !tool_call_event(fd, idx, parsed_tool_calls.back()))
                                disconnected = true;
                        }
                    } else if (kind == Kind::Text || kind == Kind::Reasoning) {
                        const bool channel = kind == Kind::Reasoning;
                        if (thinking != channel)
                            flush(true);
                        if (stopped || disconnected)
                            break;
                        if (channel)
                            events.thought = ++reasoning_tokens;
                        step_thinking = thinking = channel;
                        pending += gemma.text;
                        step_text += gemma.text;
                        flush(false);
                    }
                    continue;
                }
                if (is_atem) {
                    if (id == 200001 || id == 200008 ||
                        std::find(stop_ids.begin(), stop_ids.begin() + ni, id) != stop_ids.begin() + ni) {
                        flush(true);
                        if (in_tool_capture) {
                            drain_atem_capture();
                            in_tool_capture = false;
                        }
                        stopped = true;
                        break;
                    }
                    if (id == 200022) { // <|start|>
                        flush(true);
                        if (in_tool_capture) {
                            drain_atem_capture();
                            in_tool_capture = false;
                        }
                        atem_in_header = true;
                        atem_header.clear();
                        continue;
                    }
                    if (id == 200007) { // <|eom|>
                        flush(true);
                        if (in_tool_capture) {
                            drain_atem_capture();
                            in_tool_capture = false;
                        }
                        atem_in_header = true;
                        atem_header.clear();
                        continue;
                    }
                    if (atem_in_header) {
                        if (id == 200023) { // <|message|>
                            View hv = trim(atem_header);
                            if (hv.starts_with("assistant"))
                                hv = trim(hv.substr(9));
                            atem_recipient.clear();
                            if (hv == "thought") {
                                atem_recipient = "self";
                            } else if (hv.starts_with("to=")) {
                                atem_recipient = std::string(trim(hv.substr(3)));
                            }
                            if (atem_recipient == "self") {
                                thinking = true;
                                in_tool_capture = false;
                            } else if (atem_recipient.empty() || atem_recipient == "user") {
                                thinking = false;
                                in_tool_capture = false;
                            } else {
                                thinking = false;
                                in_tool_capture = true;
                                tool_capture.clear();
                            }
                            step_thinking = thinking;
                            atem_in_header = false;
                            atem_header.clear();
                        } else {
                            View hp = tokenizer.piece(id);
                            if (atem_header.size() + hp.size() <= 4096)
                                atem_header.append(hp.data(), hp.size());
                        }
                        continue;
                    }
                    View piece = tokenizer.piece(id);
                    if (thinking)
                        events.thought = ++reasoning_tokens;
                    pending += piece;
                    if (!in_tool_capture)
                        step_text.append(piece.data(), piece.size());
                    flush(false);
                    continue;
                }
                if (id == 248044 || id == 248046 ||
                    std::find(stop_ids.begin(), stop_ids.begin() + ni, id) != stop_ids.begin() + ni) {
                    flush(true);
                    stopped = true;
                    break;
                }
                View piece = tokenizer.piece(id);
                if (piece == "<think>" || piece == "</think>") {
                    flush(true);
                    thinking = piece == "<think>";
                    step_thinking = thinking;
                } else {
                    if (thinking)
                        events.thought = ++reasoning_tokens;
                    pending += piece;
                    step_text.append(piece.data(), piece.size());
                    flush(false);
                }
            }

            double inst_tps = double(std::max(1, step_committed)) / step_dt;
            double inst_jpt = last_pw.valid ? (last_pw.watts / std::max(1e-3, inst_tps)) : 0.0;

            // Build draft lookahead text (only when drafts were captured for active observers)
            draft_text.clear();
            for (int di = 0; di < draft_n && di < 15; ++di) {
                int did = draft_ids[di];
                if (did >= 0 && did < 248320 && did != 248044 && did != 248046 &&
                    !(is_atem && (did == 200001 || did == 200007 || did == 200008 || did == 200022 || did == 200023))) {
                    View dp = tokenizer.piece(did);
                    if (dp != "<think>" && dp != "</think>")
                        draft_text.append(dp.data(), dp.size());
                }
            }

            // Emit compact decode_step event into pre-allocated ring (single lock acquisition)
            tap_buf.clear();
            tap_buf += "{\"type\":\"decode_step\",\"turn_id\":";
            tap_buf += std::to_string(turn);
            tap_buf += ",\"pos\":";
            tap_buf += std::to_string(engine.current_pos());
            tap_buf += ",\"accepted_count\":";
            tap_buf += std::to_string(acc_drafts);
            tap_buf += ",\"committed_count\":";
            tap_buf += std::to_string(step_committed);
            tap_buf += ",\"thinking\":";
            tap_buf += step_thinking ? "true" : "false";
            tap_buf += ",\"committed_ids\":[";
            for (int i = 0; i < step_committed; ++i) {
                if (i)
                    tap_buf.push_back(',');
                tap_buf += std::to_string(ids[i]);
            }
            tap_buf += "],\"committed_text\":";
            json_append_escaped(tap_buf, step_text);
            tap_buf += ",\"drafted_ids\":[";
            for (int di = 0; di < draft_n; ++di) {
                if (di)
                    tap_buf.push_back(',');
                tap_buf += std::to_string(draft_ids[di]);
            }
            tap_buf += "],\"drafted_text\":";
            json_append_escaped(tap_buf, draft_text);
            char numbuf[192];
            int nn = snprintf(numbuf, sizeof(numbuf),
                              ",\"inst_tok_s\":%.2f,\"inst_j_per_tok\":%.4f,\"power_w\":%.2f,"
                              "\"pstate\":%d,\"pdxe_h2d_bytes\":%zu}",
                              inst_tps, inst_jpt, last_pw.valid ? last_pw.watts : 0.0, last_pw.pstate, step_h2d);
            if (nn > 0)
                tap_buf.append(bounded_snprintf_view(numbuf, sizeof(numbuf), nn));
            {
                std::lock_guard<std::mutex> lk(ring.mu);
                ring.ring_pos = engine.current_pos();
                ring.cached_prefix = engine.cached_prefix();
                if (last_pw.valid)
                    ring.last_watts = last_pw.watts;
                if (last_pw.pstate >= 0)
                    ring.last_pstate = last_pw.pstate;
                ring.last_active_tp = step_now;
                ring.publish_locked(tap_buf);
            }
            ring.signal_observers();
            observer_guard.progress(generated, steps, engine.current_pos(), total_joules, pdxe_h2d_total);
        }

        if (!stopped && !disconnected && !aborted)
            flush(true);
        if (in_tool_capture && !disconnected && !aborted) {
            if (is_atem) {
                drain_atem_capture();
                in_tool_capture = false;
            } else {
                drain_tool_capture(true);
            }
        }
        const char *finish = aborted ? "aborted" : (!parsed_tool_calls.empty() ? "tool_calls" : (stopped ? "stop" : "length"));
        if (events.enabled && !disconnected && !quitting) {
            if (!aborted)
                persist(content, reasoning, parsed_tool_calls);
            View status = aborted ? "failed" : (!stopped && parsed_tool_calls.empty() ? "incomplete" : "completed");
            if (!events.finish(status, response) || (!stream && !reply(fd, "200 OK", response)))
                disconnected = true;
        } else if (!detached && !disconnected && !quitting && !aborted) {
            if (stream) {
                if (!event(fd, {}, {}, finish) ||
                    (include_usage && !usage_event(fd, tokens.size(), generated, cached)) ||
                    !send_all(fd, "data: [DONE]\n\n"))
                    disconnected = true;
            } else {
                envelope(response, false);
                response += "\"message\":{\"role\":\"assistant\",\"content\":";
                if (!parsed_tool_calls.empty() && content.empty())
                    response += "null";
                else
                    quote(response, content);
                response += ",\"reasoning_content\":";
                quote(response, reasoning);
                if (!parsed_tool_calls.empty()) {
                    response += ",\"tool_calls\":[";
                    for (size_t idx = 0; idx < parsed_tool_calls.size(); ++idx) {
                        if (idx)
                            response += ',';
                        response += "{\"id\":";
                        quote(response, parsed_tool_calls[idx].id);
                        response += ",\"type\":\"function\",\"function\":{\"name\":";
                        quote(response, parsed_tool_calls[idx].name);
                        response += ",\"arguments\":";
                        quote(response, parsed_tool_calls[idx].arguments);
                        response += "}}";
                    }
                    response += ']';
                }
                response += "},\"finish_reason\":";
                quote(response, finish);
                char tail[256];
                int tln = snprintf(tail, sizeof(tail),
                                   "}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                                   "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
                                   "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}}",
                                   tokens.size(), generated, tokens.size() + generated, cached, reasoning_tokens);
                response += bounded_snprintf_view(tail, sizeof(tail), tln);
                reply(fd, "200 OK", response);
            }
        }

        auto decode_t1 = Time::now();
        if (!req_images.empty() && std::getenv("PDX_MM_TRACE"))
            std::fprintf(stderr, R"(PDX_MM {"image_decode_ms":%.6f,"vit_wall_ms":%.6f,"trunk_wall_ms":%.6f,"ttft_ms":%.6f,"decode_ms":%.6f,"request_wall_ms":%.6f})" "\n",
                         image_decode_ms, mm.vit_ms, mm.trunk_wall_ms, ttft_ms,
                         std::chrono::duration<double, std::milli>(decode_t1 - decode_t0).count(),
                         std::chrono::duration<double, std::milli>(decode_t1 - request_start).count());
        double decode_s = std::max(1e-6, std::chrono::duration<double>(decode_t1 - decode_t0).count());
        auto after = traffic();
        tr.completion_tokens = generated;
        tr.steps = steps;
        tr.ring_pos = engine.current_pos();
        tr.tg_tok_s = (generated > 0) ? (double(generated) / decode_s) : 0.0;
        tr.total_joules = total_joules;
        tr.j_per_tok = (generated > 0 && decode_joules > 0.0) ? (decode_joules / double(generated)) : 0.0;
        tr.pdxe_h2d_bytes = pdxe_h2d_total;
        tr.aborted = aborted || disconnected;
        tr.atem_to_self = !reasoning.empty();
        tr.tool_calls_count = int(parsed_tool_calls.size());
        if (!parsed_tool_calls.empty()) {
            size_t ln = std::min(parsed_tool_calls.back().name.size(), sizeof(tr.last_tool_name) - 1);
            for (size_t i = 0; i < ln; ++i) {
                char c = parsed_tool_calls.back().name[i];
                tr.last_tool_name[i] = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                               (c >= '0' && c <= '9') || c == '.' || c == '-' ? c : '_';
            }
            tr.last_tool_name[ln] = '\0';
        }
        std::strncpy(tr.finish_reason, finish, sizeof(tr.finish_reason) - 1);
        copy_preview(tr.content_preview, sizeof(tr.content_preview), content);
        copy_preview(tr.reasoning_preview, sizeof(tr.reasoning_preview), reasoning);

        tap_buf.clear();
        char rbuf[ParadoxEventRing::kSlotBytes];
        int rn = snprintf(
            rbuf, sizeof(rbuf),
            "{\"type\":\"turn_receipt\",\"turn_id\":%llu,\"prompt_tokens\":%d,\"cached_tokens\":%d,"
            "\"completion_tokens\":%d,\"steps\":%d,\"spec_k\":%d,\"ring_pos\":%d,"
            "\"pp_tok_s\":%.2f,\"tg_tok_s\":%.2f,\"total_joules\":%.4f,\"j_per_tok\":%.4f,"
            "\"prefix_reuse_pct\":%.2f,\"pdxe_h2d_bytes\":%llu,\"visual_tokens\":%d,"
            "\"images_encoded\":%d,\"images_cached\":%d,\"vit_ms\":%.3f,\"j_per_image\":%.4f,\"j_per_image_available\":%s,"
            "\"reasoning_effort\":\"%s\",\"atem_to_self\":%s,\"tool_calls_count\":%d,"
            "\"last_tool_name\":\"%s\",\"aborted\":%s,\"finish_reason\":\"%s\",",
            (unsigned long long)tr.turn_id, tr.prompt_tokens, tr.cached_tokens, tr.completion_tokens,
            tr.steps, tr.spec_k, tr.ring_pos, tr.pp_tok_s, tr.tg_tok_s, tr.total_joules, tr.j_per_tok,
            tr.prefix_reuse_pct, (unsigned long long)tr.pdxe_h2d_bytes, tr.visual_tokens,
            tr.images_encoded, tr.images_cached, tr.vit_ms, tr.j_per_image, tr.j_per_image_available ? "true" : "false",
            tr.reasoning_effort, tr.atem_to_self ? "true" : "false", tr.tool_calls_count,
            tr.last_tool_name, tr.aborted ? "true" : "false", tr.finish_reason);
        if (rn > 0) {
            tap_buf.append(bounded_snprintf_view(rbuf, sizeof(rbuf), rn));
            append_k_hist_json(tap_buf, tr, is_dflash_model);
            append_turn_media_json(tap_buf, tr);
            tap_buf.push_back('}');
        }
        observer_guard.finish(tap_buf, engine.cached_prefix());
        active_client.store(-1, std::memory_order_release);
        clear_explicit_abort();

        fprintf(stderr,
                "{\"request\":%llu,\"prompt_tokens\":%zu,\"cached_tokens\":%d,\"prefilled_tokens\":%zu,"
                "\"completion_tokens\":%d,\"steps\":%d,\"tool_calls\":%zu,\"disconnect\":%s,\"timed_h2d\":%llu,"
                "\"timed_d2h\":%llu,\"malloc_calls\":%llu}\n",
                (unsigned long long)turn, tokens.size(), cached, tokens.size() - cached, generated, steps,
                parsed_tool_calls.size(), (disconnected || aborted) ? "true" : "false",
                (unsigned long long)(after.h2d - before.h2d), (unsigned long long)(after.d2h - before.d2h),
                (unsigned long long)after.allocations);
    }
};

// Fixed-capacity non-blocking observer multiplexer (0 threads, 0 heap allocs per observer).
struct ObserverSlot {
    int fd = -1;
    uint64_t last_seq = 0;
    size_t pending_off = 0;
    size_t pending_len = 0;
    char pending_buf[ParadoxEventRing::kSlotBytes + 128]{};
};

static void build_state_json(std::string &out,
                             std::array<ParadoxEventRing::TurnReceipt, ParadoxEventRing::kMaxReceipts> &copy_rec,
                             const EngineInfo &info, const ParadoxEventRing &ring_c,
                             const GpuPowerReader &power, int listen_port, int active_ctx, int spec_k) {
    auto &ring = const_cast<ParadoxEventRing &>(ring_c);
    out.clear();

    bool busy = false;
    uint64_t active_tid = 0, active_sseq = 0, latest_seq = 0;
    int rpos = 0, cpref = 0, lpstate = -1;
    double lwatts = 0.0;
    double idle_s = 0.0;
    size_t n_rec = 0, head_rec = 0;
    ClientTag client;
    WireSurface surface;
    int cached;
    {
        std::lock_guard<std::mutex> lk(ring.mu);
        busy = ring.busy;
        client = ring.client_tag;
        surface = ring.wire_surface;
        cached = ring.cached_tokens;
        active_tid = ring.active_turn_id;
        active_sseq = ring.active_turn_start_seq;
        latest_seq = ring.next_seq - 1;
        rpos = ring.ring_pos;
        cpref = ring.cached_prefix;
        lwatts = ring.last_watts;
        lpstate = ring.last_pstate;
        idle_s = std::chrono::duration<double>(Time::now() - ring.last_active_tp).count();
        n_rec = ring.receipt_count;
        head_rec = ring.receipt_head;
        for (size_t i = 0; i < n_rec; ++i)
            copy_rec[i] = ring.receipts[(head_rec + ParadoxEventRing::kMaxReceipts - n_rec + i) %
                                        ParadoxEventRing::kMaxReceipts];
    }
    if (!busy) {
        auto ps = power.sample_passive_idle(idle_s);
        if (ps.valid) {
            lwatts = ps.watts;
            if (ps.pstate >= 0)
                lpstate = ps.pstate;
        } else if (ps.pstate >= 0) {
            lpstate = ps.pstate;
            lwatts = ps.watts;
        }
    }

    std::string pseudo = info.device_pseudonym.empty()
                             ? compute_device_pseudonym(info.backend, info.arch, info.device_bdf)
                             : info.device_pseudonym;

    out += "{\"schema_version\":1,\"pid\":";
    out += std::to_string(long(getpid()));
    out += ",\"listen_addr\":\"127.0.0.1:";
    out += std::to_string(listen_port);
    out += "\",\"backend\":";
    json_append_escaped(out, info.backend);
    out += ",\"arch\":";
    json_append_escaped(out, info.arch);
    out += ",\"device_bdf\":";
    json_append_escaped(out, info.device_bdf);
    out += ",\"device_pseudonym\":";
    json_append_escaped(out, pseudo);
    out += ",\"model_id\":";
    json_append_escaped(out, info.model_id);
    out += ",\"engram_mode\":";
    json_append_escaped(out, info.engram_mode);
    out += ",\"vision_enabled\":";
    out += info.vision_enabled ? "true" : "false";
    out += ",\"vision_local_arena\":";
    out += info.vision_local_arena ? "true" : "false";
    out += ",\"vision_offload\":";
    out += info.vision_offload ? "true" : "false";
    out += ",\"vision_operator\":";
    json_append_escaped(out, info.vision_operator);
    out += ",\"vision_device_bdf\":";
    json_append_escaped(out, info.vision_device_bdf);
    out += ",\"vision_role\":";
    json_append_escaped(out, info.vision_role);
    out += ",\"trunk_role\":\"trunk\",\"trunk_pid\":";
    out += std::to_string(long(getpid()));
    out += ",\"vision_worker_pid\":";
    out += std::to_string(info.vision_worker_pid);
    out += ",\"vision_arena_bytes\":";
    out += std::to_string(info.vision_arena_bytes);
    out += ",\"spec_mode\":";
    json_append_escaped(out, info.spec_mode);
    out += ",\"chat_family\":";
    json_append_escaped(out, info.chat_family);
    append_capabilities(out, active_ctx, true, info.vision_enabled,
                        info.vision_enabled && info.chat_family == "gemma4_unified");
    out += R"(,"client_tag":)";
    json_append_escaped(out, client_name(client));
    out += R"(,"wire_surface":)";
    json_append_escaped(out, surface_name(surface));
    out += R"(,"cached_tokens":)";
    out += std::to_string(cached);
    out += R"(,"queued_requests":)";
    out += std::to_string(ring.queued_requests.load(std::memory_order_relaxed));
    char num[512];
    int n = snprintf(
        num, sizeof(num),
        ",\"arena_bytes\":%llu,\"weight_bytes\":%llu,\"state_bytes\":%llu,\"scratch_bytes\":%llu,"
        "\"vram_total_bytes\":%llu,\"engram_bytes\":%llu,\"max_ctx\":%d,\"spec_k\":%d,"
        "\"busy\":%s,\"active_turn_id\":%llu,\"active_turn_start_seq\":%llu,\"latest_seq\":%llu,"
        "\"ring_pos\":%d,\"cached_prefix\":%d,\"power_w\":%.2f,\"pstate\":%d,\"idle_seconds\":%.2f,\"turns\":[",
        (unsigned long long)info.arena_bytes, (unsigned long long)info.weight_bytes,
        (unsigned long long)info.state_bytes, (unsigned long long)info.scratch_bytes,
        (unsigned long long)info.vram_total_bytes, (unsigned long long)info.engram_bytes,
        active_ctx, spec_k, busy ? "true" : "false", (unsigned long long)active_tid,
        (unsigned long long)active_sseq, (unsigned long long)latest_seq, rpos, cpref, lwatts, lpstate, idle_s);
    out.append(bounded_snprintf_view(num, sizeof(num), n));

    for (size_t i = 0; i < n_rec; ++i) {
        if (i)
            out.push_back(',');
        const auto &tr = copy_rec[i];
        char tb[1024];
        int tn = snprintf(
            tb, sizeof(tb),
            "{\"turn_id\":%llu,\"start_seq\":%llu,\"end_seq\":%llu,\"prompt_tokens\":%d,\"cached_tokens\":%d,"
            "\"completion_tokens\":%d,\"steps\":%d,\"spec_k\":%d,\"ring_pos\":%d,"
            "\"pp_tok_s\":%.2f,\"tg_tok_s\":%.2f,\"total_joules\":%.4f,\"j_per_tok\":%.4f,"
            "\"prefix_reuse_pct\":%.2f,\"pdxe_h2d_bytes\":%llu,\"visual_tokens\":%d,"
            "\"images_encoded\":%d,\"images_cached\":%d,\"vit_ms\":%.3f,\"j_per_image\":%.4f,\"j_per_image_available\":%s,"
            "\"reasoning_effort\":\"%s\",\"atem_to_self\":%s,\"tool_calls_count\":%d,"
            "\"last_tool_name\":\"%s\",\"aborted\":%s,\"detached\":%s,"
            "\"finish_reason\":\"%s\",",
            (unsigned long long)tr.turn_id, (unsigned long long)tr.start_seq, (unsigned long long)tr.end_seq,
            tr.prompt_tokens, tr.cached_tokens, tr.completion_tokens, tr.steps, tr.spec_k, tr.ring_pos,
            tr.pp_tok_s, tr.tg_tok_s, tr.total_joules, tr.j_per_tok, tr.prefix_reuse_pct,
            (unsigned long long)tr.pdxe_h2d_bytes, tr.visual_tokens,
            tr.images_encoded, tr.images_cached, tr.vit_ms, tr.j_per_image, tr.j_per_image_available ? "true" : "false",
            tr.reasoning_effort, tr.atem_to_self ? "true" : "false", tr.tool_calls_count,
            tr.last_tool_name, tr.aborted ? "true" : "false", tr.detached ? "true" : "false",
            tr.finish_reason);
        out.append(bounded_snprintf_view(tb, sizeof(tb), tn));
        append_k_hist_json(out, tr, info.spec_mode == "MTP_DFLASH_16");
        append_turn_media_json(out, tr);
        out += ",\"user_preview\":";
        json_append_escaped(out, tr.user_preview);
        out += ",\"content\":";
        json_append_escaped(out, tr.content_preview);
        out += ",\"reasoning\":";
        json_append_escaped(out, tr.reasoning_preview);
        out.push_back('}');
    }
    out += "]}";
}

void serve(int fd, Options opts, Engine *(*load)(Options &)) {
    // Keep worker & HTTP threads sharing the pre-warmed main glibc arena (0 B steady-state RssAnon growth)
    mallopt(M_ARENA_MAX, 1);
    Fd listener{fd};
    auto ring = std::make_unique<ParadoxEventRing>();
    GpuPowerReader power;
    GpuPowerReader vision_power;
    InstanceBeacon beacon;

    // Shared work queue between HTTP/observer multiplexer (main thread) and dedicated GPU inference worker thread.
    std::mutex work_mu;
    std::condition_variable work_cv;
    TurnQueue work(opts.max_queue_depth, kMaxHttpWireBytes, ring->queued_requests);

    std::atomic<bool> engine_ready{false};
    std::atomic<bool> engine_failed{false};
    std::string engine_error;
    EngineInfo cached_info;
    uint64_t next_turn_id = 1;

    // Dedicated GPU worker thread creates, runs, and destroys Engine on ONE single OS thread (CUDA/HIP affinity).
    std::thread worker([&]() {
        std::unique_ptr<Engine> engine;
        std::unique_ptr<Handler> handler;
        try {
            engine.reset(load(opts));
            demand(opts.context <= engine->max_context(), "ctx-size exceeds loaded model context");
            {
                std::string fam = opts.render_chat_override ? std::string(opts.render_chat_override)
                                                            : std::string(engine->chat_template_family());
                int max_k = (fam == "muse_atem") ? 15 : 8;
                demand(opts.default_spec_k < 0 || opts.default_spec_k <= max_k, "spec-k out of range for model");
            }
            cached_info = engine->info();
            cached_info.device_pseudonym =
                compute_device_pseudonym(cached_info.backend, cached_info.arch, cached_info.device_bdf);
            power.init(cached_info);
            if (cached_info.vision_enabled && cached_info.vision_offload)
                vision_power.init_for_bdf("auto", cached_info.vision_device_bdf, true);
            handler = std::make_unique<Handler>(*engine, opts, *ring, power, vision_power,
                                                cached_info.vision_enabled && cached_info.vision_offload);
            engine_ready.store(true, std::memory_order_release);
        } catch (const std::exception &e) {
            engine_error = e.what();
            engine_failed.store(true, std::memory_order_release);
            return;
        }

        while (!quitting) {
            TurnWorkItem *job;
            {
                std::unique_lock<std::mutex> lk(work_mu);
                work_cv.wait_for(lk, 25ms, [&]() { return work.busy() || quitting; });
                if (quitting)
                    break;
                job = work.acquire();
                if (!job)
                    continue;
                clear_explicit_abort();
            }
            bool started = false;
            const int cli_fd = job->fd;
            const bool det = job->kind == WorkKind::Detached;
            try {
                if (job->kind == WorkKind::DeleteResponse) {
                    handler->delete_response(cli_fd, View(job->payload.data(), job->bytes));
                } else {
                    const auto surface = job->kind == WorkKind::Responses ? WireSurface::Responses : WireSurface::Chat;
                    // The active slot remains reserved until finish(). No HTTP
                    // buffer references or raw headers cross the thread boundary.
                    handler->execute_turn(cli_fd, job->payload.data(), job->bytes, det, job->turn,
                                          0, started, job->client, surface);
                }
            } catch (const std::exception &e) {
                if (!started && View(e.what()) == "request interrupted")
                    fprintf(stderr, "{\"aborted\":true,\"disconnect\":%s,\"quitting\":%s}\n",
                            quitting ? "false" : "true", quitting ? "true" : "false");
                if (!det && !quitting)
                    handler->turn_error(cli_fd, started, e.what());
                {
                    std::lock_guard<std::mutex> lk(ring->mu);
                    ring->busy = false;
                    ring->active_turn_id = 0;
                }
            }
            active_client.store(-1, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(work_mu);
                work.finish();
                clear_explicit_abort();
            }
        }
        handler.reset();
        engine.reset();
    });

    // Serve 503 loading responses until Engine initializes
    while (!engine_ready.load(std::memory_order_acquire) && !engine_failed.load(std::memory_order_acquire) && !quitting) {
        if (!ready(fd, POLLIN, 15))
            continue;
        Fd client{accept4(fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)};
        if (client.fd >= 0) {
            char h[1024];
            if (ready(client.fd, POLLIN, 30))
                recv(client.fd, h, sizeof(h), 0);
            reply(client.fd, "503 Service Unavailable", "{\"status\":\"loading\"}");
        }
    }
    if (engine_failed.load(std::memory_order_acquire)) {
        worker.join();
        throw std::runtime_error(engine_error);
    }
    if (quitting) {
        worker.join();
        return;
    }

    int eff_spec_k = (opts.default_spec_k >= 0) ? opts.default_spec_k : cached_info.default_spec_k;
    beacon.publish(cached_info, bound_listen_port, opts.context, eff_spec_k);
    auto init = traffic();
    fprintf(stderr, "{\"ready\":true,\"malloc_calls\":%llu,\"arena_bytes\":%llu}\n",
            (unsigned long long)init.allocations, (unsigned long long)init.allocated_bytes);

    // Pre-allocated HTTP request buffer, state JSON buffer & 16-slot observer array (0 heap allocations in steady state)
    std::vector<char> http_buf(kMaxHttpWireBytes + 16384);
    {
        volatile unsigned char *p = reinterpret_cast<volatile unsigned char *>(http_buf.data());
        for (size_t i = 0; i < http_buf.size(); i += 4096)
            p[i] = 0;
    }
    std::string state_buf, models_buf;
    warm(state_buf, 512 * 1024);
    warm(models_buf, 4096);
    models_buf = "{\"object\":\"list\",\"data\":[{\"id\":";
    quote(models_buf, cached_info.model_id);
    append_capabilities(models_buf, opts.context, true, cached_info.vision_enabled,
                        cached_info.vision_enabled && cached_info.chat_family == "gemma4_unified");
    models_buf += R"(,"object":"model","owned_by":"local"}]})";
    auto state_copy_rec = std::make_unique<std::array<ParadoxEventRing::TurnReceipt, ParadoxEventRing::kMaxReceipts>>();
    {
        volatile unsigned char *p = reinterpret_cast<volatile unsigned char *>(state_copy_rec->data());
        for (size_t i = 0; i < sizeof(*state_copy_rec); i += 4096)
            p[i] = 0;
    }
    constexpr int kMaxObservers = 16;
    std::array<ObserverSlot, kMaxObservers> obs{};
    {
        volatile unsigned char *p = reinterpret_cast<volatile unsigned char *>(obs.data());
        for (size_t i = 0; i < sizeof(obs); i += 4096)
            p[i] = 0;
    }

    auto close_observer = [&](ObserverSlot &o) {
        if (o.fd >= 0) {
            close(o.fd);
            o.fd = -1;
            o.pending_off = 0;
            o.pending_len = 0;
            ring->active_observers.fetch_sub(1, std::memory_order_relaxed);
        }
    };

    auto pump_observer = [&](ObserverSlot &o) {
        while (o.fd >= 0) {
            if (o.pending_off < o.pending_len) {
                ssize_t n = send(o.fd, o.pending_buf + o.pending_off, o.pending_len - o.pending_off, MSG_NOSIGNAL);
                if (n > 0) {
                    o.pending_off += size_t(n);
                    continue;
                }
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
                    return;
                // EPIPE / ECONNRESET / broken observer -> silently detach WITHOUT touching inference!
                close_observer(o);
                return;
            }
            size_t ev_len = 0;
            uint64_t got_seq = ring->read_next(o.last_seq, o.pending_buf, ev_len);
            if (got_seq == 0)
                return;
            o.last_seq = got_seq;
            o.pending_off = 0;
            o.pending_len = ev_len;
        }
    };

    while (!quitting) {
        pollfd pfds[2 + kMaxObservers]{};
        int nfds = 0;
        pfds[nfds++] = {fd, POLLIN, 0};
        int notify_idx = -1;
        if (ring->notify_fd >= 0) {
            notify_idx = nfds;
            pfds[nfds++] = {ring->notify_fd, POLLIN, 0};
        }
        int obs_map[kMaxObservers]{};
        for (int i = 0; i < kMaxObservers; ++i) {
            if (obs[i].fd >= 0) {
                obs_map[nfds - (notify_idx >= 0 ? 2 : 1)] = i;
                short ev = POLLRDHUP;
                if (obs[i].pending_off < obs[i].pending_len)
                    ev |= POLLOUT;
                pfds[nfds++] = {obs[i].fd, ev, 0};
            }
        }

        int pr = poll(pfds, nfds_t(nfds), 25);
        if (pr < 0) {
            if (errno == EINTR)
                continue;
            break;
        }

        if (ring->queued_requests.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(work_mu);
            work.prune();
        }

        // 1. Drain eventfd notifications & pump all attached observers
        if (notify_idx >= 0 && (pfds[notify_idx].revents & POLLIN)) {
            uint64_t drained = 0;
            while (read(ring->notify_fd, &drained, sizeof(drained)) > 0) {
            }
            for (int i = 0; i < kMaxObservers; ++i)
                if (obs[i].fd >= 0)
                    pump_observer(obs[i]);
        }

        // 2. Handle observer writability / disconnects (never perturbs inference!)
        int obs_base = (notify_idx >= 0 ? 2 : 1);
        for (int pi = obs_base; pi < nfds; ++pi) {
            int slot_i = obs_map[pi - obs_base];
            if (obs[slot_i].fd < 0)
                continue;
            if (pfds[pi].revents & (POLLERR | POLLHUP | POLLRDHUP)) {
                close_observer(obs[slot_i]);
            } else if (pfds[pi].revents & POLLOUT) {
                pump_observer(obs[slot_i]);
            }
        }

        // 3. Accept incoming HTTP connections
        if (pfds[0].revents & POLLIN) {
            for (;;) {
                int cfd = accept4(fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd < 0)
                    break;
                try {
                    auto req = read_request(cfd, http_buf);
                    if (req.line == "GET /health HTTP/1.1") {
                        bool is_busy = false;
                        {
                            std::lock_guard<std::mutex> lk(work_mu);
                            is_busy = work.busy();
                        }
                        reply(cfd, "200 OK", is_busy ? "{\"status\":\"ok\",\"busy\":true}" : "{\"status\":\"ok\",\"busy\":false}");
                        close(cfd);
                    } else if (req.line == "GET /v1/models HTTP/1.1") {
                        reply(cfd, "200 OK", models_buf);
                        close(cfd);
                    } else if (req.line == "GET /v1/paradox/state HTTP/1.1") {
                        build_state_json(state_buf, *state_copy_rec, cached_info, *ring, power, bound_listen_port,
                                         opts.context, eff_spec_k);
                        reply(cfd, "200 OK", state_buf);
                        close(cfd);
                    } else if (req.line.starts_with("GET /v1/paradox/events") && req.line.ends_with(" HTTP/1.1")) {
                        // Parse optional ?since=<seq>
                        uint64_t since = 0;
                        auto qpos = req.line.find("since=");
                        if (qpos != View::npos) {
                            View tail = req.line.substr(qpos + 6);
                            auto sp = tail.find_first_of(" &");
                            if (sp != View::npos)
                                tail = tail.substr(0, sp);
                            since = parse_u64_safe(tail, 0);
                        }
                        int free_slot = -1;
                        for (int i = 0; i < kMaxObservers; ++i) {
                            if (obs[i].fd < 0) {
                                free_slot = i;
                                break;
                            }
                        }
                        if (free_slot < 0) {
                            reply(cfd, "503 Service Unavailable", "{\"error\":\"observer slots full\"}");
                            close(cfd);
                        } else {
                            constexpr View sse_hdr =
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                "Connection: close\r\n\r\n";
                            auto &o = obs[free_slot];
                            o.fd = cfd;
                            o.last_seq = since;
                            std::memcpy(o.pending_buf, sse_hdr.data(), sse_hdr.size());
                            o.pending_off = 0;
                            o.pending_len = sse_hdr.size();
                            ring->active_observers.fetch_add(1, std::memory_order_relaxed);
                            pump_observer(o);
                        }
                    } else if (req.line == "POST /v1/paradox/abort HTTP/1.1") {
                        bool was_busy = false;
                        {
                            std::lock_guard<std::mutex> lk(work_mu);
                            was_busy = work.decoding();
                            if (was_busy)
                                request_explicit_abort();
                        }
                        reply(cfd, "200 OK", was_busy ? "{\"aborted\":true,\"was_busy\":true}" : "{\"aborted\":true,\"was_busy\":false}");
                        close(cfd);
                    } else if (req.line == "POST /v1/paradox/turns HTTP/1.1" ||
                               req.line == "POST /v1/chat/completions HTTP/1.1" ||
                               req.line == "POST /v1/responses HTTP/1.1" ||
                               (req.line.starts_with("DELETE /v1/responses/") && req.line.ends_with(" HTTP/1.1"))) {
                        WorkKind kind = WorkKind::Chat;
                        View payload(req.body, req.bytes);
                        if (req.line.starts_with("DELETE ")) {
                            constexpr View prefix = "DELETE /v1/responses/";
                            kind = WorkKind::DeleteResponse;
                            payload = req.line.substr(prefix.size(), req.line.size() - prefix.size() - 9);
                            demand(!payload.empty() && req.bytes == 0, "invalid delete request");
                        } else if (req.line.starts_with("POST /v1/responses ")) {
                            kind = WorkKind::Responses;
                        } else if (req.line.starts_with("POST /v1/paradox/turns ")) {
                            kind = WorkKind::Detached;
                        }
                        const auto client = infer_client_tag(req.header("X-Paradox-Client"), req.header("User-Agent"));
                        const uint64_t tid = next_turn_id;
                        uint64_t since = 0;
                        bool accepted;
                        {
                            std::lock_guard<std::mutex> lk(work_mu);
                            if (kind == WorkKind::Detached) {
                                // Observer cursor at admission. The receipt uses the
                                // actual turn_start sequence once this job runs.
                                std::lock_guard<std::mutex> rlk(ring->mu);
                                since = ring->next_seq;
                            }
                            accepted = work.enqueue(kind, client, cfd, tid, payload);
                        }
                        if (!accepted) {
                            reply(cfd, "429 Too Many Requests",
                                  R"({"error":{"message":"Inference queue full","type":"rate_limit_error","code":"queue_full"}})");
                            close(cfd);
                        } else {
                            if (kind != WorkKind::DeleteResponse)
                                ++next_turn_id;
                            work_cv.notify_one();
                            if (kind == WorkKind::Detached) {
                                char abody[128];
                                int an = snprintf(abody, sizeof(abody),
                                                  "{\"turn_id\":%llu,\"start_seq\":%llu,\"status\":\"accepted\"}",
                                                  (unsigned long long)tid, (unsigned long long)since);
                                reply(cfd, "202 Accepted", bounded_snprintf_view(abody, sizeof(abody), an));
                                close(cfd);
                            }
                        }
                    } else {
                        reply(cfd, "404 Not Found", "{\"error\":\"unknown endpoint\"}");
                        close(cfd);
                    }
                } catch (const std::exception &e) {
                    std::string err = R"({"error":{"type":"invalid_request_error","message":)";
                    quote(err, e.what());
                    err += "}}";
                    reply(cfd, "400 Bad Request", err);
                    close(cfd);
                }
            }
        }
    }

    for (int i = 0; i < kMaxObservers; ++i)
        close_observer(obs[i]);
    work_cv.notify_all();
    worker.join();
    beacon.remove();
    if (listener.fd >= 0) {
        close(listener.fd);
        listener.fd = -1;
    }
    const auto end_tr = traffic();
    fprintf(stderr, "{\"arena_released\":%s}\n",
            (end_tr.allocations >= 1 && end_tr.frees == end_tr.allocations) ? "true" : "false");
    report_exit_traffic();
    fflush(nullptr);
    std::_Exit(0);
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
