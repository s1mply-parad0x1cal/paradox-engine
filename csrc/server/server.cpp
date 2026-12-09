#include "server.h"
#include "telemetry.h"
#include "tokenizer.h"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace pdx::server {
using namespace std::literals;
volatile sig_atomic_t quitting = 0;
static constexpr int kMaxServerContext = 65536;
using Time = std::chrono::steady_clock;
static void terminate(int) { quitting = 1; }
static int integer(View v) {
    int n;
    auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    demand(ec == std::errc{} && p == v.end(), "invalid integer");
    return n;
}
Options options(int argc, char **argv) {
    Options o;
    for (int i = 2; i < argc; ++i) {
        View key = argv[i];
        if (key == "--coexist") {
            o.coexist = true;
            continue;
        }
        demand(i + 1 < argc, "missing serve option");
        View value = argv[++i];
        if (key == "--host")
            demand(value == "127.0.0.1", "server requires loopback");
        else if (key == "--port")
            o.port = integer(value);
        else if (key == "--ctx-size")
            o.context = integer(value);
        else if (key == "--model")
            o.image = argv[i];
        else if (key == "--tokenizer")
            o.tokenizer = argv[i];
        else if (key == "--profile")
            o.profile = argv[i];
        else if (key == "--pdxe")
            o.pdxe = argv[i];
        else if (key == "--device") {
            if (value == "auto")
                o.device = -1;
            else {
                o.device = integer(value);
                demand(o.device >= 0, "invalid device index");
            }
        }
        else if (key == "--vram-reserve-mib") {
            int mib = integer(value);
            demand(mib >= 0, "invalid vram reserve");
            o.vram_reserve_mib = size_t(mib);
        } else if (key == "--prefill-chunk") {
            o.prefill_chunk = integer(value);
        } else if (key == "--yield-budget-ms") {
            o.yield_budget_ms = integer(value);
        } else if (key == "--coexist-yield-us") {
            o.coexist_yield_us = integer(value);
        } else if (key == "--render-chat") {
            demand(value == "auto" || value == "qwen35" || value == "qwen4",
                   "render-chat mode must be auto, qwen35, or qwen4");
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
int listen_local(int port) {
    struct sigaction action{};
    action.sa_handler = terminate;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, nullptr);
    sigaction(SIGINT, &action, nullptr);
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    demand(fd >= 0 && bind(fd, (sockaddr *)&addr, sizeof(addr)) == 0 && listen(fd, 16) == 0,
           "localhost bind failed");
    socklen_t n = sizeof(addr);
    demand(getsockname(fd, (sockaddr *)&addr, &n) == 0, "getsockname");
    fprintf(stderr, "{\"listen\":\"127.0.0.1\",\"port\":%d}\n", ntohs(addr.sin_port));
    return fd;
}
static int ready(int fd, short flags, int ms) {
    pollfd p{fd, flags, 0};
    int n = poll(&p, 1, ms);
    if (n <= 0)
        return 0;
    return p.revents;
}
static int active_client = -1;
bool interrupted() {
    return quitting ||
           (active_client >= 0 && (ready(active_client, POLLRDHUP, 0) & (POLLHUP | POLLERR | POLLRDHUP)));
}
static bool send_all(int fd, View msg) {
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
    return send_all(fd, {header, size_t(n)}) && send_all(fd, body);
}
struct Request {
    View line;
    char *body;
    size_t bytes;
};
static Request read_request(int fd, std::vector<char> &buf) {
    auto deadline = Time::now() + 5s;
    size_t used = 0, body = 0, length = 0, start = 0;
    View line;
    while (!quitting && Time::now() < deadline) {
        if (!ready(fd, POLLIN, 25))
            continue;
        auto n = recv(fd, buf.data() + used, buf.size() - used, 0);
        demand(n > 0, "incomplete request");
        used += n;
        View data(buf.data(), used);
        if (!body) {
            auto stop = data.find("\r\n\r\n", start);
            start = used > 3 ? used - 3 : 0;
            if (stop == View::npos) {
                demand(used < 16384, "headers too large");
                continue;
            }
            demand(stop <= 16384, "headers too large");
            body = stop + 4;
            auto first = data.find("\r\n");
            line = data.substr(0, first);
            size_t at = first + 2;
            bool seen = false;
            while (at < stop) {
                auto end = data.find("\r\n", at);
                auto h = data.substr(at, end - at);
                auto colon = h.find(':');
                demand(colon != View::npos, "invalid header");
                auto k = h.substr(0, colon);
                auto eq = [&](View key) {
                    return k.size() == key.size() && !strncasecmp(k.data(), key.data(), k.size());
                };
                demand(!eq("Transfer-Encoding"), "unsupported transfer encoding");
                if (eq("Content-Length")) {
                    demand(!seen, "duplicate length");
                    seen = true;
                    int amount = integer(trim(h.substr(colon + 1)));
                    demand(amount >= 0 && size_t(amount) <= buf.size() - body, "invalid content length");
                    length = amount;
                }
                at = end + 2;
            }
        }
        if (used >= body + length)
            return {line, buf.data() + body, length};
        demand(used < buf.size(), "request too large");
    }
    throw std::runtime_error("request timeout");
}
static void warm(std::string &s, size_t n) {
    prefault(s, n);
}
} // namespace pdx::server
#include "chat_template.h"
namespace pdx::server {
inline void compact_json(const Json &j, int i, std::string &s) {
    const auto &node = j[i];
    if (node.type == '[' || node.type == '{') {
        s += node.type;
        for (int n = i + 1; n < node.end; n = j[n].end) {
            if (n != i + 1)
                s += ',';
            if (node.type == '{') {
                quote(s, j[n].key);
                s += ':';
            }
            compact_json(j, n, s);
        }
        s += node.type == '{' ? '}' : ']';
    } else if (node.type == '"') {
        quote(s, node.text);
    } else {
        s += node.text;
    }
}

struct ToolParamRule {
    std::string func;
    std::string param;
    std::string type;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

inline View lookup_param_type(const std::vector<ToolParamRule> &rules, View func, View param) {
    for (const auto &r : rules) {
        if (r.func == func && r.param == param)
            return r.type;
    }
    return {};
}

inline void coerce_param_value(View raw_val, View expected_type, std::string &out) {
    if (expected_type == "string") {
        quote(out, raw_val);
        return;
    }
    View tv = trim(raw_val);
    if (!tv.empty()) {
        std::string cand(tv);
        if (cand == "True")
            cand = "true";
        else if (cand == "False")
            cand = "false";
        else if (cand == "None")
            cand = "null";
        try {
            std::string parse_buf = cand;
            Json sub(2048);
            sub.parse(parse_buf.data(), parse_buf.size());
            char rt = sub[0].type;
            bool ok = false;
            if (expected_type == "boolean")
                ok = (rt == 't' || rt == 'f' || rt == 'n');
            else if (expected_type == "integer" || expected_type == "number")
                ok = (rt == '-' || (rt >= '0' && rt <= '9') || rt == 'n');
            else if (expected_type == "object")
                ok = (rt == '{' || rt == 'n');
            else if (expected_type == "array")
                ok = (rt == '[' || rt == 'n');
            else
                ok = (rt == '{' || rt == '[' || rt == 't' || rt == 'f' || rt == 'n' || rt == '-' ||
                      (rt >= '0' && rt <= '9') || rt == '"');
            if (ok) {
                compact_json(sub, 0, out);
                return;
            }
        } catch (...) {
        }
    }
    quote(out, raw_val);
}

inline bool parse_tool_call_block(View raw_inner, const std::vector<ToolParamRule> &rules, uint64_t turn,
                                  int call_idx, ParsedToolCall &out) {
    View inner = trim(raw_inner);
    auto fn_pos = inner.find("<function=");
    if (fn_pos != View::npos) {
        size_t name_start = fn_pos + 10;
        auto name_end = inner.find('>', name_start);
        if (name_end == View::npos)
            return false;
        View fname = trim(inner.substr(name_start, name_end - name_start));
        if (fname.empty())
            return false;
        auto fn_close = inner.rfind("</function>");
        View body = inner.substr(name_end + 1,
                                 (fn_close != View::npos && fn_close > name_end) ? (fn_close - (name_end + 1))
                                                                                  : View::npos);
        std::string args_json = "{";
        bool first = true;
        size_t cur = 0;
        while (cur < body.size()) {
            auto p_open = body.find("<parameter=", cur);
            if (p_open == View::npos)
                break;
            size_t pk_start = p_open + 11;
            auto pk_end = body.find('>', pk_start);
            if (pk_end == View::npos)
                break;
            View pname = trim(body.substr(pk_start, pk_end - pk_start));
            size_t val_start = pk_end + 1;
            auto p_close = body.find("</parameter>", val_start);
            size_t val_end = (p_close != View::npos) ? p_close : body.size();
            View pval = body.substr(val_start, val_end - val_start);
            if (pval.starts_with("\r\n"))
                pval.remove_prefix(2);
            else if (pval.starts_with('\n'))
                pval.remove_prefix(1);
            if (pval.ends_with("\r\n"))
                pval.remove_suffix(2);
            else if (pval.ends_with('\n'))
                pval.remove_suffix(1);
            if (!pname.empty()) {
                if (!first)
                    args_json += ',';
                first = false;
                quote(args_json, pname);
                args_json += ':';
                coerce_param_value(pval, lookup_param_type(rules, fname, pname), args_json);
            }
            cur = (p_close != View::npos) ? (p_close + 12) : body.size();
        }
        args_json += '}';
        out.id = "call_" + std::to_string(turn) + "_" + std::to_string(call_idx);
        out.name = std::string(fname);
        out.arguments = std::move(args_json);
        return true;
    }
    if (!inner.empty() && inner.front() == '{') {
        try {
            std::string buf(inner);
            Json tj(4096);
            tj.parse(buf.data(), buf.size());
            if (tj[0].type != '{')
                return false;
            int fn = tj.field(0, "function");
            int src = (fn >= 0 && tj[fn].type == '{') ? fn : 0;
            int nm = tj.field(src, "name");
            if (nm < 0 || tj[nm].type != '"')
                return false;
            View fname = trim(tj[nm].text);
            if (fname.empty())
                return false;
            std::string args_json = "{}";
            int af = tj.field(src, "arguments");
            if (af >= 0 && tj[af].type == '{') {
                args_json.clear();
                compact_json(tj, af, args_json);
            } else if (af >= 0 && tj[af].type == '"') {
                std::string abuf(trim(tj[af].text));
                if (!abuf.empty()) {
                    Json aj(2048);
                    aj.parse(abuf.data(), abuf.size());
                    if (aj[0].type == '{') {
                        args_json.clear();
                        compact_json(aj, 0, args_json);
                    }
                }
            }
            out.id = "call_" + std::to_string(turn) + "_" + std::to_string(call_idx);
            out.name = std::string(fname);
            out.arguments = std::move(args_json);
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

struct Handler {
    Engine &engine;
    Tokenizer tokenizer;
    int context;
    Json json{131072};
    std::vector<char> wire = std::vector<char>(max_input_bytes + 16384);
    std::string prompt, content, reasoning, pending, packet, response;
    std::vector<int> tokens;
    std::array<View, 32> stops{};
    std::array<int, 32> stop_ids{};
    int ns = 0, ni = 0;
    std::string chat_family;
    Handler(Engine &e, const Options &o)
        : engine(e), tokenizer(o.tokenizer, o.context), context(o.context),
          chat_family((o.render_chat_override && View(o.render_chat_override) != "auto")
                          ? std::string(o.render_chat_override)
                          : std::string(e.chat_template_family())) {
        warm(prompt, max_input_bytes);
        warm(content, 4 * max_input_bytes);
        warm(reasoning, 4 * max_input_bytes);
        warm(pending, 65536);
        warm(packet, 8 * max_input_bytes);
        warm(response, 32 * max_input_bytes);
        prefault(tokens, context + 1024);
        auto *wp = reinterpret_cast<volatile unsigned char *>(wire.data());
        for (size_t i = 0; i < wire.size(); i += 4096)
            wp[i] = 0;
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
                demand(ni < 32 && id >= 0 && id < 248320, "invalid stop ID");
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
    bool event(int fd, View key, View value, const char *finish = nullptr) {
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
        packet += "}]}";
        return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
    }
    bool tool_call_event(int fd, int idx, const ParsedToolCall &tc) {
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
        packet += "}}}";
        return send_all(fd, "data: ") && send_all(fd, packet) && send_all(fd, "\n\n");
    }
    uint64_t turn = 0;
    void chat(int fd, Request req, bool &started) {
        json.parse(req.body, req.bytes);
        demand(json[0].type == '{', "expected object");
        auto field = [&](View name) { return json.field(0, name); };
        int requested = field("model");
        demand(requested < 0 || json.str(requested) == engine.model_id(), "unknown model");
        sampling::Params cfg;
        cfg.presence = json.number(field("presence_penalty"), 0.f);
        cfg.frequency = json.number(field("frequency_penalty"), 0.f);
        cfg.repetition = json.number(field("repetition_penalty"), 1.f);
        cfg.temperature = json.number(field("temperature"), 0.f);
        cfg.top_p = json.number(field("top_p"), 1.f);
        cfg.top_k = json.number(field("top_k"), 0);
        cfg.seed = json.number<uint64_t>(field("seed"), uint64_t(Time::now().time_since_epoch().count()));
        demand(std::abs(cfg.presence) <= 2 && std::abs(cfg.frequency) <= 2 && cfg.repetition > 0 &&
                   cfg.temperature >= 0 && cfg.top_k >= 0 && cfg.top_k <= 248320 && cfg.top_p > 0 &&
                   cfg.top_p <= 1,
               "invalid sampling parameter");
        int k = json.number(field("speculative_k"), 6);
        demand(k == 0 || k == 6, "speculative_k must be 0 or 6");
        bool stream = json.boolean(field("stream"), false);
        int so = field("stream_options");
        bool include_usage = (so >= 0 && json[so].type == '{')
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
        if (chat_family == "qwen4") {
            render_chat_qwen4(json, field("messages"), thinking, prompt, response, true);
        } else if (chat_family == "qwen35") {
            int et = field("enable_thinking");
            int ctk = field("chat_template_kwargs");
            int ctk_et = json.field(ctk, "enable_thinking");
            bool has_et = (et >= 0 && json[et].type != 'n') || (ctk_et >= 0 && json[ctk_et].type != 'n');
            if (has_et) {
                bool dflt = (ctk_et >= 0 && json[ctk_et].type != 'n') ? json.boolean(ctk_et, true) : true;
                thinking = (et >= 0 && json[et].type != 'n') ? json.boolean(et, dflt) : dflt;
            } else {
                int re_idx = field("reasoning_effort");
                if (re_idx < 0 && ctk >= 0 && json[ctk].type == '{')
                    re_idx = json.field(ctk, "reasoning_effort");
                if (re_idx >= 0 && json[re_idx].type != 'n') {
                    demand(json[re_idx].type == '"', "Unexpected reasoning_effort. Expected string or null.");
                    View re = json[re_idx].text;
                    demand(re == "xhigh" || re == "high" || re == "medium" || re == "low" || re == "minimal" ||
                               re == "off" || re == "none",
                           "Unexpected reasoning effort.");
                    thinking = !(re == "off" || re == "none");
                }
            }
            render_chat(json, field("messages"), thinking, prompt, response, true);
        } else {
            demand(false, "unsupported chat_template_family");
        }
        tokens.clear();
        tokenizer.encode(prompt, tokens);
        demand(tokens.size() < size_t(context), "context limit exceeded");
        maximum = std::min<int>(maximum, context - int(tokens.size()));
        auto last = std::find(tokens.rbegin(), tokens.rend(), 248045);
        demand(last != tokens.rend(), "missing chat boundary");
        int boundary = int(last.base() - tokens.begin());
        int cached = engine.begin(tokens, boundary, cfg, k);
        auto before = traffic();
        ++turn;
        started = stream;
        if (stream && (!send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                                     "no-cache\r\nConnection: close\r\n\r\n") ||
                       !event(fd, "role", "assistant")))
            return;
        content.clear();
        reasoning.clear();
        pending.clear();
        std::string tool_capture;
        std::vector<ParsedToolCall> parsed_tool_calls;
        bool in_tool_capture = false;
        int generated = 0, steps = 0;
        bool stopped = false, disconnected = false;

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
                    if (stream && !tool_call_event(fd, idx, parsed_tool_calls.back())) {
                        disconnected = true;
                        return;
                    }
                }
                tool_capture.erase(0, close_pos + close_tag.size());
            }
            if (final_drain && !tool_capture.empty()) {
                if (parsed_tool_calls.empty()) {
                    content += tool_capture;
                    if (stream && !event(fd, "content", tool_capture))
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
            if (!final && !stopped && has_tools && !thinking && !in_tool_capture) {
                for (size_t len = 1; len < tc_open.size() && len <= pending.size(); ++len)
                    if (View(pending).ends_with(tc_open.substr(0, len)))
                        keep = std::max(keep, len);
                if (content.empty() && parsed_tool_calls.empty() && pending.size() <= 4 &&
                    View(pending).find_first_not_of("\r\n") == View::npos)
                    keep = std::max(keep, pending.size());
            }
            if (!stopped)
                n = std::min(n, pending.size() - keep);
            // Token boundaries can bisect UTF-8. Hold incomplete sequences across steps.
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
            if (has_tools && !thinking) {
                if (!in_tool_capture) {
                    auto at = piece.find(tc_open);
                    if (at != View::npos) {
                        View prefix = piece.substr(0, at);
                        if (!(content.empty() && prefix.find_first_not_of("\r\n") == View::npos) &&
                            !prefix.empty()) {
                            demand(content.size() + prefix.size() <= 4 * max_input_bytes, "response too large");
                            content += prefix;
                            if (stream && !event(fd, "content", prefix))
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
                    drain_tool_capture(final || stopped);
                    return;
                }
            }
            auto &dest = thinking ? reasoning : content;
            demand(dest.size() + valid <= 4 * max_input_bytes, "response too large");
            dest += piece;
            if (stream && valid && !event(fd, thinking ? "reasoning_content" : "content", piece))
                disconnected = true;
            pending.erase(0, valid);
            if (stopped)
                pending.clear();
        };
        while (generated < maximum && !stopped && !disconnected && !quitting) {
            if (ready(fd, POLLRDHUP, 0) & (POLLERR | POLLHUP | POLLRDHUP)) {
                disconnected = true;
                break;
            }
            int ids[9];
            int n = engine.next(ids);
            ++steps;
            for (int i = 0; i < n && generated < maximum && !stopped && !disconnected; ++i) {
                int id = ids[i];
                ++generated;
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
                } else {
                    pending += piece;
                    flush(false);
                }
            }
        }
        if (!stopped && !disconnected)
            flush(true);
        if (in_tool_capture && !disconnected)
            drain_tool_capture(true);
        const char *finish = !parsed_tool_calls.empty() ? "tool_calls" : (stopped ? "stop" : "length");
        if (!disconnected && !quitting) {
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
                snprintf(tail, sizeof(tail),
                         "}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                         "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                         tokens.size(), generated, tokens.size() + generated, cached);
                response += tail;
                reply(fd, "200 OK", response);
            }
        }
        auto after = traffic();
        fprintf(stderr,
                "{\"request\":%llu,\"prompt_tokens\":%zu,\"cached_tokens\":%d,\"prefilled_tokens\":%zu,"
                "\"completion_tokens\":%d,\"steps\":%d,\"tool_calls\":%zu,\"disconnect\":%s,\"timed_h2d\":%llu,"
                "\"timed_d2h\":%llu,\"malloc_calls\":%llu}\n",
                (unsigned long long)turn, tokens.size(), cached, tokens.size() - cached, generated, steps,
                parsed_tool_calls.size(), disconnected ? "true" : "false",
                (unsigned long long)(after.h2d - before.h2d), (unsigned long long)(after.d2h - before.d2h),
                (unsigned long long)after.allocations);
    }
    void handle(int fd) {
        active_client = fd;
        bool started = false;
        try {
            auto r = read_request(fd, wire);
            if (r.line == "GET /health HTTP/1.1")
                reply(fd, "200 OK", "{\"status\":\"ok\"}");
            else if (r.line == "GET /v1/models HTTP/1.1") {
                std::string models_json = "{\"object\":\"list\",\"data\":[{\"id\":";
                quote(models_json, engine.model_id());
                models_json += ",\"object\":\"model\",\"owned_by\":\"local\"}]}";
                reply(fd, "200 OK", models_json);
            } else if (r.line == "POST /v1/chat/completions HTTP/1.1")
                chat(fd, r, started);
            else
                reply(fd, "404 Not Found", "{\"error\":\"unknown endpoint\"}");
        } catch (const std::exception &e) {
            if (!started && View(e.what()) == "request interrupted")
                fprintf(stderr, "{\"aborted\":true,\"disconnect\":%s,\"quitting\":%s}\n",
                        quitting ? "false" : "true", quitting ? "true" : "false");
            if (!started && !quitting) {
                packet = "{\"error\":";
                quote(packet, e.what());
                packet += '}';
                reply(fd, "400 Bad Request", packet);
            }
        }
        active_client = -1;
    }
};
void serve(int fd, const Options &opts, Engine *(*load)(const Options &)) {
    Fd listener{fd};
    std::atomic_bool loading{true};
    std::jthread health([&](std::stop_token stop) {
        while (!stop.stop_requested() && loading && !quitting) {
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
    });
    std::unique_ptr<Engine> engine(load(opts));
    demand(opts.context <= engine->max_context(), "ctx-size exceeds loaded model context");
    auto *handler = new Handler(*engine, opts);
    loading = false;
    health.join();
    auto init = traffic();
    fprintf(stderr, "{\"ready\":true,\"malloc_calls\":%llu,\"arena_bytes\":%llu}\n",
            (unsigned long long)init.allocations, (unsigned long long)init.allocated_bytes);
    while (!quitting) {
        if (!ready(fd, POLLIN, 25))
            continue;
        Fd client{accept4(fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)};
        if (client.fd >= 0)
            handler->handle(client.fd);
    }
    engine.reset();
    if (listener.fd >= 0) {
        close(listener.fd);
        listener.fd = -1;
    }
    fprintf(stderr, "{\"arena_released\":%s}\n", traffic().frees == 1 ? "true" : "false");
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
        Tokenizer tok(tokenizer_path, 65536);
        View eff_mode = View(mode);
        demand(eff_mode == "auto" || eff_mode == "qwen35" || eff_mode == "qwen4",
               "render-chat mode must be auto, qwen35, or qwen4");
        if (eff_mode == "auto") {
            if (family_override && *family_override)
                eff_mode = View(family_override);
            else
                eff_mode = tok.has_nfc_normalizer() ? "qwen35" : "qwen4";
        }
        std::string prompt, buffer;
        bool thinking = true;
        if (eff_mode == "qwen4") {
            render_chat_qwen4(j, j.field(0, "messages"), thinking, prompt, buffer);
        } else if (eff_mode == "qwen35") {
            int et = j.field(0, "enable_thinking");
            int ctk_et = j.field(j.field(0, "chat_template_kwargs"), "enable_thinking");
            bool dflt = (ctk_et >= 0 && j[ctk_et].type != 'n') ? j.boolean(ctk_et, true) : true;
            thinking = (et >= 0 && j[et].type != 'n') ? j.boolean(et, dflt) : dflt;
            render_chat(j, j.field(0, "messages"), thinking, prompt, buffer);
        } else {
            demand(false, "render-chat mode must be auto, qwen35, or qwen4");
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
