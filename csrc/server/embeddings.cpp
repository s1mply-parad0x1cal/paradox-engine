// Text-only PDX v2 encoder. Each physical request has one ordered packed
// batch. No chat template, decoder session, KV cache or token sampler.
#include "http_parse.h"
#include "paradox_tap.h"
#include "telemetry.h"
#include "tokenizer.h"
#include <arpa/inet.h>
#include <bit>
#include <malloc.h>
#include <memory>
#include <poll.h>
#include <sys/socket.h>

namespace pdx::server {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int width = 768, max_items = 32;
constexpr size_t body_bytes = 1 << 20;
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

void append_integer(std::string &s, uint64_t v) {
    char buf[32];
    s.append(buf, std::to_chars(buf, buf + sizeof(buf), v).ptr);
}
void append_vector(std::string &s, const float *v, int n, bool binary) {
    if (!binary) {
        s += '[';
        for (int i = 0; i < n; ++i) {
            if (i)
                s += ',';
            char buf[32];
            s.append(buf, std::to_chars(buf, buf + sizeof(buf), v[i]).ptr);
        }
        s += ']';
        return;
    }
    static constexpr char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto p = reinterpret_cast<const unsigned char *>(v);
    int size = n * 4;
    s += '"';
    for (int i = 0; i < size; i += 3) {
        unsigned x = (unsigned(p[i]) << 16) | (i + 1 < size ? unsigned(p[i + 1]) << 8 : 0) |
                     (i + 2 < size ? p[i + 2] : 0);
        s += table[x >> 18];
        s += table[(x >> 12) & 63];
        s += (i + 1 < size ? table[(x >> 6) & 63] : '=');
        s += (i + 2 < size ? table[x & 63] : '=');
    }
    s += '"';
}
struct Batch {
    Json json{8400};
    std::vector<int> ids;
    int splits[max_items + 1]{};
    float result[max_items * width]{};
    int count = 0, dim = width;
    bool binary = false;
    std::string text;
    Batch() {
        prefault(ids, 8192);
        prefault(text, body_bytes + 128);
    }
    View option(View key, View fallback = {}) const {
        int i = json.field(0, key);
        return i < 0 ? fallback : json.str(i);
    }
    void format(View raw, View task, View title) {
        demand(!trim(raw).empty(), "empty encoder input");
        if (task == "raw") {
            demand(title.empty(), "title requires document");
            text.assign(raw);
            return;
        }
        View t = trim(raw);
        demand(!t.starts_with("task:") && !t.starts_with("title:"), "managed input already has a prefix");
        if (task == "document" || task == "Document" || task == "Retrieval-document") {
            demand(title.find(" | text:") == View::npos, "invalid title");
            text = "title: ";
            text.append(title.empty() ? View("none") : title);
            text += " | text: ";
        } else {
            demand(title.empty(), "title requires document");
            if (task == "query" || task == "Retrieval" || task == "SearchQuery" ||
                task == "Retrieval-query" || task == "search_query")
                text = "task: search result | query: ";
            else if (task == "CodeRetrieval" || task == "code_query" || task == "code")
                text = "task: code retrieval | query: ";
            else if (task == "STS" || task == "sts" || task == "SentenceSimilarity")
                text = "task: sentence similarity | query: ";
            else if (task == "classification" || task == "Classification")
                text = "task: classification | query: ";
            else if (task == "clustering" || task == "Clustering")
                text = "task: clustering | query: ";
            else
                throw std::runtime_error("unknown encoder task");
        }
        text.append(raw);
    }
    void parse(Request req, Tokenizer &tok, const EngineInfo &info) {
        json.parse(req.body, req.bytes);
        demand(json[0].type == '{', "expected object");
        for (int i = 1; i < json[0].end; i = json[i].end) {
            View k = json[i].key;
            demand(json.field(0, k) == i, "duplicate field");
            demand(k == "input" || k == "model" || k == "dimensions" || k == "encoding_format" ||
                       k == "task" || k == "prompt_name" || k == "title" || k == "user",
                   "unsupported encoder field");
        }
        auto model = option("model");
        demand(model == info.model_id || model == "google/embeddinggemma-2" || model == "embeddinggemma-2",
               "unknown embedding model");
        dim = json.number<int>(json.field(0, "dimensions"), width);
        demand(dim == 768 || dim == 512 || dim == 256 || dim == 128, "invalid embedding dimension");
        View enc = option("encoding_format", "float");
        demand(enc == "base64" || enc == "float", "unsupported encoding");
        binary = enc == "base64";
        demand(json.field(0, "task") < 0 || json.field(0, "prompt_name") < 0, "ambiguous task");
        View task = option("task", option("prompt_name", "raw")), title = option("title");
        (void)option("user");
        int input = json.field(0, "input");
        demand(input >= 0, "missing input");
        count = 0;
        ids.clear();
        auto item = [&](int i) {
            demand(count < max_items, "batch exceeds 32");
            if (json[i].type == '"') {
                format(json.str(i), task, title);
                tok.encode(text, ids);
            } else {
                demand(task == "raw" && title.empty() && json[i].type == '[', "expected raw token array");
                for (int k = i + 1; k < json[i].end; k = json[k].end) {
                    int id = json.number<int>(k, -1);
                    demand(id >= 0 && id < 262144 && int(ids.size()) < info.max_ctx,
                           "invalid token ID or length");
                    ids.push_back(id);
                }
            }
            demand(int(ids.size()) > splits[count] && int(ids.size()) <= info.max_ctx,
                   "empty or oversized batch");
            splits[++count] = int(ids.size());
        };
        if (json[input].type == '[' && json[input].end > input + 1 &&
            (json[input + 1].type == '"' || json[input + 1].type == '[')) {
            for (int i = input + 1; i < json[input].end; i = json[i].end) {
                demand(json[i].type == json[input + 1].type, "mixed input types");
                item(i);
            }
        } else
            item(input);
        for (int id : ids)
            demand(id != 5 && id != 255999 && id != 256000 && (id < 258880 || id > 258884),
                   "text-only encoder");
    }
    void serialize(std::string &s, View model) const {
        s = R"({"object":"list","model":)";
        quote(s, model);
        s += R"(,"data":[)";
        for (int i = 0; i < count; ++i) {
            if (i)
                s += ',';
            s += R"({"object":"embedding","index":)";
            append_integer(s, i);
            s += R"(,"embedding":)";
            append_vector(s, result + i * dim, dim, binary);
            s += '}';
        }
        s += R"(],"usage":{"prompt_tokens":)";
        append_integer(s, ids.size());
        s += R"(,"total_tokens":)";
        append_integer(s, ids.size());
        s += "}}";
    }
};

// Energy is a board estimate, never a fabricated idle value. Take a
// sample only on demand and leave unavailable readings explicitly unset.
struct Meter {
    GpuPowerReader hw;
    void *lib = nullptr, *device = nullptr;
    using Read = int (*)(void *, unsigned *);
    Read power = nullptr;
    int (*shutdown)() = nullptr;
    explicit Meter(const EngineInfo &info) {
        hw.init(info);
        if (info.backend != "cuda" || hw.sample_active().valid)
            return;
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib)
            return;
        auto init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
        auto get =
            reinterpret_cast<int (*)(const char *, void **)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        auto end = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlShutdown"));
        if (!init || !end || !get || init() != 0)
            return;
        shutdown = end;
        if (!get(info.device_bdf.c_str(), &device))
            power = reinterpret_cast<Read>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
    }
    double watts() const {
        unsigned mw = 0;
        if (power && power(device, &mw) == 0)
            return mw / 1000.0;
        return hw.sample_active().watts;
    }
    ~Meter() {
        if (shutdown)
            shutdown();
        if (lib)
            dlclose(lib);
    }
};
struct Client {
    int fd = -1;
    bool events = false;
    uint64_t seq = 0;
    size_t used = 0, scan = 0, body = 0, len = 0;
    View line;
    Clock::time_point last;
    std::vector<char> bytes;
    Client() : bytes(body_bytes + 16384) {}
    ~Client() { drop(); }
    void drop() {
        if (fd >= 0)
            close(fd);
        fd = -1;
        events = false;
        seq = 0;
        reset();
    }
    void reset() {
        used = scan = body = len = 0;
        line = {};
        last = Clock::now();
    }
    bool send_data(View s) {
        auto until = Clock::now() + std::chrono::seconds(5);
        while (!s.empty() && !quitting) {
            auto n = send(fd, s.data(), s.size(), MSG_NOSIGNAL);
            if (n > 0)
                s.remove_prefix(n);
            else if (!events && n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) &&
                     Clock::now() < until) {
                pollfd p{fd, POLLOUT, 0};
                poll(&p, 1, 10);
            } else
                return false;
        }
        return s.empty();
    }
    void respond(const char *status, View data, bool keep) {
        char header[256];
        int n = std::snprintf(header, sizeof(header),
                              "HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: "
                              "%zu\r\nConnection: %s\r\n\r\n",
                              status, data.size(), keep ? "keep-alive" : "close");
        if (!send_data({header, size_t(n)}) || !send_data(data) || !keep)
            drop();
        else
            reset();
    }
    bool receive(Request &r) {
        ssize_t n = recv(fd, bytes.data() + used, bytes.size() - used, 0);
        if (n < 0 && (errno == EINTR || errno == EAGAIN))
            return false;
        if (n <= 0) {
            drop();
            return false;
        }
        used += n;
        if (!try_parse_http_request(bytes.data(), used, bytes.size(), scan, body, len, line, r))
            return false;
        demand(used == body + len && len <= body_bytes, "unsupported framing");
        return true;
    }
    void pump(ParadoxEventRing &ring) {
        char buf[ParadoxEventRing::kSlotBytes];
        size_t size;
        while (events) {
            auto next = ring.read_next(seq, buf, size);
            if (!next)
                break;
            if (!send_data({buf, size})) {
                drop();
                break;
            }
            seq = next;
        }
    }
};
} // namespace

void serve_embeddings(int fd, const Options &opts, const EngineInfo &info, void *ctx, EmbedFn embed) {
    sockaddr_in addr{};
    socklen_t n = sizeof(addr);
    demand(getsockname(fd, (sockaddr *)&addr, &n) == 0, "encoder listener");
    const int port = ntohs(addr.sin_port);
    Tokenizer tokenizer(opts.tokenizer, info.max_ctx, Tokenizer::Family::EmbeddingGemma);
    Meter meter(info);
    auto ring = std::make_unique<ParadoxEventRing>();
    auto batch = std::make_unique<Batch>();
    std::array<Client, 16> clients;
    std::string reply, metadata;
    prefault(reply, 2 << 20);
    metadata = R"({"topology":"ENCODER","pid":)";
    append_integer(metadata, getpid());
    metadata += R"(,"listen_addr":"127.0.0.1:)" + std::to_string(port) + "\"";
    metadata += R"(,"backend":)";
    quote(metadata, info.backend);
    metadata += R"(,"arch":)";
    quote(metadata, info.arch);
    metadata += R"(,"device_bdf":)";
    quote(metadata, info.device_bdf);
    metadata += R"(,"device_pseudonym":)";
    quote(metadata, compute_device_pseudonym(info.backend, info.arch, info.device_bdf));
    metadata += R"(,"model_id":)";
    quote(metadata, info.model_id);
    metadata += R"(,"arena_bytes":)";
    append_integer(metadata, info.arena_bytes);
    metadata += R"(,"weight_bytes":)";
    append_integer(metadata, info.weight_bytes);
    metadata += R"(,"scratch_bytes":)";
    append_integer(metadata, info.scratch_bytes);
    metadata += R"(,"vram_total_bytes":)";
    append_integer(metadata, info.vram_total_bytes);
    metadata += R"(,"max_ctx":)";
    append_integer(metadata, info.max_ctx);
    metadata += R"(,"spec_k":0,"state_bytes":0,"busy":false,"latest_seq":)";
    uint64_t requests = 0;
    std::array<double, 100> times{};
    size_t completed = 0;
    InstanceBeacon beacon;
    beacon.publish(info, port, info.max_ctx, 0);
    const auto initial = traffic();
    std::fprintf(stderr,
                 "{\"ready\":true,\"topology\":\"ENCODER\",\"malloc_calls\":%llu,"
                 "\"arena_bytes\":%llu}\n",
                 (unsigned long long)initial.allocations, (unsigned long long)initial.allocated_bytes);
    auto pump = [&]() {
        for (auto &c : clients)
            if (c.events)
                c.pump(*ring);
    };
    bool processing = false;
    auto handle = [&](Client &client, Request r) {
        View headers(client.bytes.data(), client.body);
        bool keep = headers.find("Connection: close") == View::npos;
        if (r.line == "GET /health HTTP/1.1")
            return client.respond("200 OK", R"({"status":"ok"})", keep);
        if (r.line == "GET /v1/models HTTP/1.1") {
            reply =
                R"({"object":"list","data":[{"object":"model","owned_by":"local","task":"embedding","id":)";
            quote(reply, info.model_id);
            reply += "}]}";
            return client.respond("200 OK", reply, keep);
        }
        if (r.line == "GET /v1/paradox/state HTTP/1.1") {
            reply = metadata;
            append_integer(reply, ring->next_seq - 1);
            reply += R"(,"turns":[)";
            uint64_t cursor = ring->next_seq > 65 ? ring->next_seq - 65 : 0;
            char buf[ParadoxEventRing::kSlotBytes];
            size_t size;
            bool first = true;
            while (auto next = ring->read_next(cursor, buf, size)) {
                cursor = next;
                View event(buf + 6, size - 8);
                if (event.find("\"type\":\"batch\"") == View::npos)
                    continue;
                if (!first)
                    reply += ',';
                first = false;
                reply.append(event);
            }
            reply += "]}";
            return client.respond("200 OK", reply, keep);
        }
        if (r.line.starts_with("GET /v1/paradox/events") && r.line.ends_with(" HTTP/1.1")) {
            View route = r.line.substr(0, r.line.size() - 9);
            if (route != "GET /v1/paradox/events") {
                constexpr View path = "GET /v1/paradox/events?since=";
                demand(route.starts_with(path), "bad event path");
                auto [end, err] =
                    std::from_chars(route.data() + path.size(), route.data() + route.size(), client.seq);
                demand(err == std::errc{} && end == route.end(), "bad event sequence");
            }
            client.events = true;
            if (!client.send_data("HTTP/1.1 200 OK\r\nContent-Type: "
                                  "text/event-stream\r\nCache-Control: "
                                  "no-cache\r\nConnection: keep-alive\r\n\r\n"))
                client.drop();
            else
                client.pump(*ring);
            return;
        }
        if (r.line != "POST /v1/embeddings HTTP/1.1")
            return client.respond("404 Not Found", R"({"error":{"message":"text embedding endpoint only"}})",
                                  false);
        auto start = Clock::now();
        batch->parse(r, tokenizer, info);
        processing = true;
        auto &b = *batch;
        EmbeddingRequest job{client.fd, int(b.ids.size()), b.count, b.dim, b.ids.data(), b.splits, b.result};
        char note[256];
        ++requests;
        int bytes =
            std::snprintf(note, sizeof(note),
                          R"({"type":"batch_start","turn_id":%llu,"batch":%d,"dim":%d,"prompt_tokens":%d})",
                          (unsigned long long)requests, b.count, b.dim, job.tokens);
        ring->publish({note, size_t(bytes)});
        pump();
        auto before = traffic();
        double p0 = meter.watts();
        bool ok = embed(ctx, job);
        double p1 = meter.watts();
        if (ok)
            b.serialize(reply, info.model_id);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (ok)
            times[completed++ % times.size()] = ms;
        auto sorted = times;
        size_t count = std::min(completed, times.size());
        std::sort(sorted.begin(), sorted.begin() + count);
        double p95 = count ? sorted[(count * 95 + 99) / 100 - 1] : 0;
        ring->publish_batch(requests, b.count, job.tokens, b.dim, ms, p95, ms * (p0 + p1) / 2000,
                            p0 > 0 && p1 > 0, !ok);
        auto after = traffic();
        if (std::getenv("PDX_REPORT_TRAFFIC"))
            std::fprintf(
                stderr,
                R"({"batch_id":%llu,"completed":%s,"tokens":%d,"count":%d,"dim":%d,"ms":%.5f,"h2d":%llu,"d2h":%llu,"alloc":%llu,"free":%llu,"heap_B":%zu})"
                "\n",
                (unsigned long long)requests, ok ? "true" : "false", job.tokens, b.count, b.dim, ms,
                (unsigned long long)(after.h2d - before.h2d), (unsigned long long)(after.d2h - before.d2h),
                (unsigned long long)after.allocations, (unsigned long long)after.frees, mallinfo2().uordblks);
        if (ok)
            client.respond("200 OK", reply, keep);
        else
            client.drop();
        pump();
        processing = false;
    };
    while (!quitting) {
        pollfd p[17] = {{fd, POLLIN, 0}};
        for (int i = 0; i < 16; ++i)
            p[i + 1] = {clients[i].fd, POLLIN | POLLRDHUP, 0};
        if (poll(p, 17, 250) < 0 && errno != EINTR)
            break;
        if (quitting)
            break;
        for (int i = 0; i < 16; ++i) {
            auto &c = clients[i];
            if (c.fd < 0)
                continue;
            if (!p[i + 1].revents) {
                if (!c.events && Clock::now() - c.last > std::chrono::seconds(c.used ? 5 : 60))
                    c.drop();
                continue;
            }
            if (c.events || !(p[i + 1].revents & POLLIN)) {
                c.drop();
                continue;
            }
            try {
                Request r{};
                if (c.receive(r))
                    handle(c, r);
            } catch (const std::runtime_error &) {
                // Sensor and GPU faults must stop the worker, not be counted as bad requests.
                if (processing && !quitting)
                    throw;
                if (quitting)
                    break;
                if (c.fd >= 0)
                    c.respond(
                        "400 Bad Request",
                        R"({"error":{"type":"invalid_request_error","message":"Invalid embedding request"}})",
                        false);
            }
        }
        if (p[0].revents & POLLIN) {
            int cli = accept4(fd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (cli < 0)
                continue;
            auto it = std::find_if(clients.begin(), clients.end(), [](auto &c) { return c.fd < 0; });
            if (it == clients.end())
                close(cli);
            else {
                it->fd = cli;
                it->reset();
            }
        }
    }
    close(fd);
}
} // namespace pdx::server
