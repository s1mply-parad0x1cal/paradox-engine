#include "http/handler.h"
#include "http/observer_state.h"
#include "http/transport.h"
#include "telemetry.h"
#include "turn_queue.h"
#include <condition_variable>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace pdx::server {

using namespace std::literals;

static uint64_t parse_u64_safe(View v, uint64_t fallback = 0) {
    uint64_t n = fallback;
    auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    return (ec == std::errc{} && p == v.end()) ? n : fallback;
}

struct Fd {
    int fd;
    ~Fd() {
        if (fd >= 0)
            close(fd);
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
            set_active_client(-1);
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
    beacon.publish(cached_info, listen_port(), opts.context, eff_spec_k);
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
    prefault(state_buf, 512 * 1024);
    prefault(models_buf, 4096);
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
                        build_state_json(state_buf, *state_copy_rec, cached_info, *ring, power, listen_port(),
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

} // namespace pdx::server
