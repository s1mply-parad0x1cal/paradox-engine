#pragma once
#include "../common/json.h"
#include "../common/sha256.h"
#include "server.h"
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pdx::server {

// Only these labels may cross the observer boundary. No raw HTTP field survives.
enum class ClientTag : uint8_t { Http, Pi, Codex, OpenCode, Freehand, Hermes, Cline, Aider, Goose, OpenAiSdk, Pdxh };
enum class WireSurface : uint8_t { Chat, Responses, Embeddings };

inline constexpr const char *client_name(ClientTag tag) {
    constexpr const char *names[]{"http", "pi", "codex", "opencode", "freehand", "hermes", "cline", "aider",
                                  "goose", "openai-sdk", "pdxh"};
    static_assert(std::size(names) == static_cast<size_t>(ClientTag::Pdxh) + 1, "ClientTag names mismatch");
    return names[static_cast<size_t>(tag)];
}

inline constexpr const char *surface_name(WireSurface surface) {
    return surface == WireSurface::Responses ? "responses" :
           surface == WireSurface::Embeddings ? "embeddings" : "chat_completions";
}

inline ClientTag infer_client_tag(std::string_view explicit_tag, std::string_view user_agent) {
    auto match = [](std::string_view name) {
        auto eq = [name](std::string_view label) {
            if (name.size() != label.size())
                return false;
            for (size_t i = 0; i < label.size(); ++i) {
                char c = name[i];
                if ((c >= 'A' && c <= 'Z' ? char(c + 'a' - 'A') : c) != label[i])
                    return false;
            }
            return true;
        };
        for (int i = 1; i <= int(ClientTag::Pdxh); ++i)
            if (eq(client_name(ClientTag(i))))
                return ClientTag(i);
        if (eq("pi-coding-agent") || eq("pi-ai")) return ClientTag::Pi;
        if (eq("codex_cli_rs") || eq("codex-cli")) return ClientTag::Codex;
        if (eq("hermes-agent")) return ClientTag::Hermes;
        if (eq("cline-cli")) return ClientTag::Cline;
        if (eq("paradox-harness")) return ClientTag::Pdxh;
        if (eq("openai") || eq("openai-python") || eq("openai-js") || eq("openai-node"))
            return ClientTag::OpenAiSdk;
        return ClientTag::Http;
    };
    if (!explicit_tag.empty())
        return match(explicit_tag);
    // Match complete product names, never substrings like "pi" in "api".
    ClientTag fallback = ClientTag::Http;
    while (!user_agent.empty()) {
        size_t end = user_agent.find_first_of(" \t");
        auto product = user_agent.substr(0, end);
        auto tag = match(product.substr(0, product.find('/')));
        if (tag == ClientTag::OpenAiSdk)
            fallback = tag;
        else if (tag != ClientTag::Http)
            return tag;
        if (end == std::string_view::npos)
            break;
        user_agent.remove_prefix(end + 1);
    }
    return fallback;
}

// Resolve runtime discovery root:
//   PARADOX_RUNTIME_DIR -> $XDG_RUNTIME_DIR/paradox -> /tmp/paradox-<uid>
inline std::string resolve_runtime_dir() {
    if (const char *env = std::getenv("PARADOX_RUNTIME_DIR"); env && *env)
        return std::string(env);
    if (const char *xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && *xdg)
        return std::string(xdg) + "/paradox";
    return "/tmp/paradox-" + std::to_string(static_cast<unsigned long>(geteuid()));
}

inline bool ensure_dir_0700(const std::string &path) {
    if (path.empty())
        return false;
    struct stat st{};
    if (stat(path.c_str(), &st) == 0) {
        if (!S_ISDIR(st.st_mode))
            return false;
        (void)chmod(path.c_str(), 0700);
        return true;
    }
    // Recursively ensure parent exists if needed
    auto slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        std::string parent = path.substr(0, slash);
        struct stat pst{};
        if (stat(parent.c_str(), &pst) != 0)
            ensure_dir_0700(parent);
    }
    if (mkdir(path.c_str(), 0700) == 0 || errno == EEXIST) {
        (void)chmod(path.c_str(), 0700);
        return true;
    }
    return false;
}

inline std::string compute_device_pseudonym(std::string_view backend, std::string_view arch,
                                            std::string_view pci_bdf) {
    std::string key;
    key.reserve(backend.size() + arch.size() + pci_bdf.size() + 4);
    key.append(backend);
    key.push_back('|');
    key.append(arch);
    key.push_back('|');
    key.append(pci_bdf);
    auto hex = pdx::Sha256::hex(pdx::Sha256::hash(key.data(), key.size()));
    return std::string(hex.data(), 12);
}

inline void json_append_escaped(std::string &out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
}

// Atomic discovery beacon at <runtime_dir>/instances/<pid>.json (mode 0600, unlinked cleanly on exit).
class InstanceBeacon {
  public:
    std::string path;

    InstanceBeacon() = default;
    InstanceBeacon(const InstanceBeacon &) = delete;
    InstanceBeacon &operator=(const InstanceBeacon &) = delete;

    void publish(const EngineInfo &info, int listen_port, int active_ctx, int active_spec_k) {
        std::string root = resolve_runtime_dir();
        if (!ensure_dir_0700(root))
            return;
        std::string inst_dir = root + "/instances";
        if (!ensure_dir_0700(inst_dir))
            return;
        (void)ensure_dir_0700(root + "/probes");

        const long pid = static_cast<long>(getpid());
        std::string final_path = inst_dir + "/" + std::to_string(pid) + ".json";
        std::string tmp_path = final_path + ".tmp";

        std::string pseudo = info.device_pseudonym.empty()
                                 ? compute_device_pseudonym(info.backend, info.arch, info.device_bdf)
                                 : info.device_pseudonym;

        std::string js;
        js.reserve(1024);
        js += "{\"schema_version\":1,\"pid\":";
        js += std::to_string(pid);
        js += ",\"listen_addr\":\"127.0.0.1:";
        js += std::to_string(listen_port);
        js += "\",\"backend\":";
        json_append_escaped(js, info.backend);
        js += ",\"arch\":";
        json_append_escaped(js, info.arch);
        js += ",\"device_bdf\":";
        json_append_escaped(js, info.device_bdf);
        js += ",\"device_pseudonym\":";
        json_append_escaped(js, pseudo);
        js += ",\"model_id\":";
        json_append_escaped(js, info.model_id);
        js += info.encoder ? ",\"topology\":\"ENCODER\"" : ",\"topology\":\"DECODER\"";
        js += ",\"engram_mode\":";
        json_append_escaped(js, info.engram_mode);
        js += ",\"arena_bytes\":";
        js += std::to_string(info.arena_bytes);
        js += ",\"weight_bytes\":";
        js += std::to_string(info.weight_bytes);
        js += ",\"state_bytes\":";
        js += std::to_string(info.state_bytes);
        js += ",\"scratch_bytes\":";
        js += std::to_string(info.scratch_bytes);
        js += ",\"vram_total_bytes\":";
        js += std::to_string(info.vram_total_bytes);
        js += ",\"engram_bytes\":";
        js += std::to_string(info.engram_bytes);
        js += ",\"vision_enabled\":";
        js += info.vision_enabled ? "true" : "false";
        js += ",\"vision_local_arena\":";
        js += info.vision_local_arena ? "true" : "false";
        js += ",\"vision_offload\":";
        js += info.vision_offload ? "true" : "false";
        js += ",\"vision_operator\":";
        json_append_escaped(js, info.vision_operator);
        js += ",\"vision_device_bdf\":";
        json_append_escaped(js, info.vision_device_bdf);
        js += ",\"vision_arena_bytes\":";
        js += std::to_string(info.vision_arena_bytes);
        js += ",\"spec_mode\":";
        json_append_escaped(js, info.spec_mode);
        js += ",\"chat_family\":";
        json_append_escaped(js, info.chat_family);
        js += ",\"max_ctx\":";
        js += std::to_string(active_ctx);
        js += ",\"spec_k\":";
        js += std::to_string(active_spec_k);
        js += "}\n";

        int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0)
            return;
        size_t off = 0;
        while (off < js.size()) {
            ssize_t w = write(fd, js.data() + off, js.size() - off);
            if (w <= 0) {
                if (w < 0 && errno == EINTR)
                    continue;
                close(fd);
                unlink(tmp_path.c_str());
                return;
            }
            off += size_t(w);
        }
        (void)fsync(fd);
        close(fd);
        if (rename(tmp_path.c_str(), final_path.c_str()) == 0) {
            path = final_path;
        } else {
            unlink(tmp_path.c_str());
        }
    }

    void remove() {
        if (!path.empty()) {
            unlink(path.c_str());
            path.clear();
        }
    }

    ~InstanceBeacon() { remove(); }
};

// Pure passive Linux hwmon sysfs GPU power reader:
// - Prefers /sys/class/drm/card*/device/hwmon/hwmon*/power1_average (or power1_input) matching pci_bdf.
// - Falls back to lazy dlopen("libnvidia-ml.so.1") ONLY for explicit offloaded NVIDIA vision workers
//   when hwmon is absent (zero extra DT_NEEDED; zero NVML touch on resident Pascal P8 trunk).
class GpuPowerReader {
    std::string backend_;
    int hwmon_fd_ = -1;
    void *nvml_lib_ = nullptr;
    void *nvml_dev_ = nullptr;
    int (*nvml_power_usage_)(void *, unsigned int *) = nullptr;
    int (*nvml_shutdown_)() = nullptr;

    static std::string lower_str(std::string_view s) {
        std::string r(s);
        for (char &c : r)
            if (c >= 'A' && c <= 'Z')
                c = char(c - 'A' + 'a');
        return r;
    }

    void close_nvml() {
        if (nvml_lib_) {
            if (nvml_shutdown_)
                (void)nvml_shutdown_();
            dlclose(nvml_lib_);
            nvml_lib_ = nullptr;
            nvml_dev_ = nullptr;
            nvml_power_usage_ = nullptr;
            nvml_shutdown_ = nullptr;
        }
    }

    void init_nvml(std::string_view pci_bdf) {
        if (pci_bdf.empty())
            return;
        void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib)
            return;
        using InitFn = int (*)();
        using HandleByBusFn = int (*)(const char *, void **);
        using PowerFn = int (*)(void *, unsigned int *);
        using ShutdownFn = int (*)();
        auto fn_init = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit_v2"));
        auto fn_h = reinterpret_cast<HandleByBusFn>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        auto fn_p = reinterpret_cast<PowerFn>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
        auto fn_sd = reinterpret_cast<ShutdownFn>(dlsym(lib, "nvmlShutdown"));
        if (!fn_init || !fn_h || !fn_p || !fn_sd || fn_init() != 0) {
            dlclose(lib);
            return;
        }
        std::string bdf_s(pci_bdf);
        void *dev = nullptr;
        if (fn_h(bdf_s.c_str(), &dev) != 0 || !dev) {
            (void)fn_sd();
            dlclose(lib);
            return;
        }
        nvml_lib_ = lib;
        nvml_dev_ = dev;
        nvml_power_usage_ = fn_p;
        nvml_shutdown_ = fn_sd;
    }

    void init_sysfs(std::string_view pci_bdf) {
        std::string want = lower_str(pci_bdf);
        DIR *drm = opendir("/sys/class/drm");
        if (!drm)
            return;
        while (dirent *ent = readdir(drm)) {
            std::string name(ent->d_name);
            if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos)
                continue;
            std::string dev_dir = "/sys/class/drm/" + name + "/device";
            if (!want.empty()) {
                FILE *uf = fopen((dev_dir + "/uevent").c_str(), "r");
                bool match = false;
                if (uf) {
                    char uline[256]{};
                    while (fgets(uline, sizeof(uline), uf)) {
                        std::string ls = lower_str(uline);
                        if (ls.find("pci_slot_name=") != std::string::npos && ls.find(want) != std::string::npos) {
                            match = true;
                            break;
                        }
                    }
                    fclose(uf);
                }
                if (!match)
                    continue;
            }
            std::string hw_dir = dev_dir + "/hwmon";
            DIR *hw = opendir(hw_dir.c_str());
            if (!hw)
                continue;
            while (dirent *he = readdir(hw)) {
                if (std::strncmp(he->d_name, "hwmon", 5) != 0)
                    continue;
                for (const char *fname : {"/power1_average", "/power1_input"}) {
                    std::string ppath = hw_dir + "/" + he->d_name + fname;
                    int fd = open(ppath.c_str(), O_RDONLY | O_CLOEXEC);
                    if (fd >= 0) {
                        hwmon_fd_ = fd;
                        break;
                    }
                }
                if (hwmon_fd_ >= 0)
                    break;
            }
            closedir(hw);
            if (hwmon_fd_ >= 0)
                break;
        }
        closedir(drm);
    }

  public:
    struct Sample {
        double watts = 0.0;
        int pstate = -1; // -1 = unknown / passive
        bool valid = false;
    };

    void init_for_bdf(std::string_view backend, std::string_view pci_bdf, bool allow_nvml = false) {
        backend_ = std::string(backend);
        if (hwmon_fd_ >= 0) {
            close(hwmon_fd_);
            hwmon_fd_ = -1;
        }
        close_nvml();
        init_sysfs(pci_bdf);
        if (hwmon_fd_ < 0 && allow_nvml)
            init_nvml(pci_bdf);
    }

    void init(const EngineInfo &info) {
        init_for_bdf(info.backend, info.device_bdf, false);
    }

    ~GpuPowerReader() {
        if (hwmon_fd_ >= 0)
            close(hwmon_fd_);
        close_nvml();
    }

    Sample sample_active() const {
        Sample s{};
        if (hwmon_fd_ >= 0) {
            char buf[64]{};
            ssize_t n = pread(hwmon_fd_, buf, sizeof(buf) - 1, 0);
            if (n > 0) {
                unsigned long long uw = std::strtoull(buf, nullptr, 10);
                if (uw > 0) {
                    s.watts = double(uw) / 1e6;
                    s.valid = true;
                }
            }
        } else if (nvml_dev_ && nvml_power_usage_) {
            unsigned int mw = 0;
            if (nvml_power_usage_(nvml_dev_, &mw) == 0 && mw > 0) {
                s.watts = double(mw) / 1000.0;
                s.valid = true;
            }
        }
        return s;
    }

    Sample sample_passive_idle(double idle_seconds) const {
        if (hwmon_fd_ >= 0)
            return sample_active();
        Sample s{};
        if (backend_ == "cuda") {
            s.pstate = (idle_seconds >= 25.0) ? 8 : 2;
            s.watts = (idle_seconds >= 25.0) ? 5.5 : 35.0;
            s.valid = false;
        }
        return s;
    }
};

inline std::string_view bounded_snprintf_view(const char *buf, size_t cap, int n) noexcept {
    if (n <= 0 || cap == 0)
        return {};
    size_t len = (size_t(n) < cap) ? size_t(n) : (cap - 1);
    return {buf, len};
}

// Pre-allocated, zero-steady-state-allocation event ring + turn receipt history for /v1/paradox/*.
struct ParadoxEventRing {
    static constexpr size_t kCapacity = 4096;
    // Allow the complete 16-bin receipt plus media and client labels in one SSE frame.
    static constexpr size_t kSlotBytes = 1536;
    static constexpr size_t kMaxReceipts = 32;
    static constexpr size_t kTextPreviewCap = 4096;

    struct Slot {
        uint64_t seq = 0;
        uint32_t len = 0;
        char data[kSlotBytes]{};
    };

    struct TurnReceipt {
        uint64_t turn_id = 0;
        uint64_t start_seq = 0;
        uint64_t end_seq = 0;
        int prompt_tokens = 0;
        int cached_tokens = 0;
        ClientTag client_tag = ClientTag::Http;
        WireSurface wire_surface = WireSurface::Chat;
        int queued_requests = 0;
        int completion_tokens = 0;
        int steps = 0;
        int spec_k = 0;
        int ring_pos = 0;
        double pp_tok_s = 0.0;
        double tg_tok_s = 0.0;
        double total_joules = 0.0;
        double j_per_tok = 0.0;
        double prefix_reuse_pct = 0.0;
        uint64_t pdxe_h2d_bytes = 0;
        int visual_tokens = 0;
        int visual_token_budget = 0;
        int audio_frames = 0;
        double audio_ms = 0.0;
        double audio_embed_ms = 0.0;
        int images_encoded = 0;
        int images_cached = 0;
        double vit_ms = 0.0;
        double j_per_image = 0.0;
        bool j_per_image_available = false;
        uint32_t k_hist[16]{};
        bool aborted = false;
        bool detached = false;
        bool atem_to_self = false;
        int tool_calls_count = 0;
        char finish_reason[24]{};
        char reasoning_effort[16]{};
        char last_tool_name[48]{};
        char user_preview[512]{};
        char content_preview[kTextPreviewCap]{};
        char reasoning_preview[kTextPreviewCap]{};
    };

    std::mutex mu;
    std::array<Slot, kCapacity> slots{};
    uint64_t next_seq = 1;

    std::array<TurnReceipt, kMaxReceipts> receipts{};
    size_t receipt_count = 0;
    size_t receipt_head = 0;

    // Live state snapshot fields (protected by mu)
    bool busy = false;
    uint64_t active_turn_id = 0;
    uint64_t active_turn_start_seq = 0;
    int ring_pos = 0;
    int cached_prefix = 0;
    int cached_tokens = 0;
    ClientTag client_tag = ClientTag::Http;
    WireSurface wire_surface = WireSurface::Chat;
    std::atomic<int> queued_requests{0};
    double last_watts = 0.0;
    int last_pstate = -1;
    std::chrono::steady_clock::time_point last_active_tp = std::chrono::steady_clock::now();
    std::atomic<int> active_observers{0};
    int notify_fd = -1;

    ParadoxEventRing() {
        notify_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        // Pre-fault all slots & receipts once at startup for 0 B steady-state RssAnon growth
        volatile unsigned char *p = reinterpret_cast<volatile unsigned char *>(slots.data());
        for (size_t i = 0; i < sizeof(slots); i += 4096)
            p[i] = 0;
        volatile unsigned char *r = reinterpret_cast<volatile unsigned char *>(receipts.data());
        for (size_t i = 0; i < sizeof(receipts); i += 4096)
            r[i] = 0;
    }

    ~ParadoxEventRing() {
        if (notify_fd >= 0)
            close(notify_fd);
    }

    uint64_t publish_locked(std::string_view json_payload) {
        uint64_t seq = next_seq++;
        Slot &s = slots[seq % kCapacity];
        s.seq = seq;
        char prefix[40];
        int pn_raw = snprintf(prefix, sizeof(prefix), "data: {\"seq\":%llu,", (unsigned long long)seq);
        size_t pn = (pn_raw > 0 && size_t(pn_raw) < sizeof(prefix)) ? size_t(pn_raw) : 0;
        size_t tail_off = (!json_payload.empty() && json_payload[0] == '{') ? 1 : 0;
        size_t avail_len = json_payload.size() - tail_off;
        size_t max_tail = (kSlotBytes > pn + 2) ? (kSlotBytes - pn - 2) : 0; // room for "\n\n"
        if (pn > 0)
            std::memcpy(s.data, prefix, pn);
        if (avail_len > max_tail) {
            size_t copy_len = max_tail > 1 ? max_tail - 1 : 0;
            if (copy_len > 0)
                std::memcpy(s.data + pn, json_payload.data() + tail_off, copy_len);
            s.data[pn + copy_len] = '}';
            s.data[pn + copy_len + 1] = '\n';
            s.data[pn + copy_len + 2] = '\n';
            s.len = uint32_t(pn + copy_len + 3);
        } else {
            if (avail_len > 0)
                std::memcpy(s.data + pn, json_payload.data() + tail_off, avail_len);
            s.data[pn + avail_len] = '\n';
            s.data[pn + avail_len + 1] = '\n';
            s.len = uint32_t(pn + avail_len + 2);
        }
        return seq;
    }

    void signal_observers() {
        if (notify_fd >= 0 && active_observers.load(std::memory_order_relaxed) > 0) {
            uint64_t one = 1;
            ssize_t ignored = write(notify_fd, &one, sizeof(one));
            (void)ignored;
        }
    }

    uint64_t publish(std::string_view json_payload) {
        uint64_t seq = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            seq = publish_locked(json_payload);
        }
        signal_observers();
        return seq;
    }

    void publish_cache(uint64_t turn, int cached) {
        char buf[160];
        {
            std::lock_guard<std::mutex> lk(mu);
            cached_tokens = cached;
            int n = snprintf(buf, sizeof(buf),
                R"({"type":"turn_cache","turn_id":%llu,"cached_tokens":%d,"queued_requests":%d})",
                (unsigned long long)turn, cached, queued_requests.load(std::memory_order_relaxed));
            publish_locked(bounded_snprintf_view(buf, sizeof(buf), n));
        }
        signal_observers();
    }

    // Batches carry numeric summaries and allowlisted routing labels. Never put token IDs,
    // input text or vector coordinates on the local telemetry stream.
    uint64_t publish_batch(uint64_t id, int count, int tokens, int dim, double ms,
                           double p95, double joules, bool metered, bool aborted,
                           int visual_tokens = 0, int images_encoded = 0, double vit_ms = 0.0,
                           double j_per_image = 0.0, ClientTag client = ClientTag::Http, int queued = 0) {
        char payload[kSlotBytes];
        int n = snprintf(payload, sizeof(payload),
            R"({"type":"batch","topology":"ENCODER","client_tag":"%s","wire_surface":"embeddings","queued_requests":%d,"cached_tokens":0,)"
            R"("turn_id":%llu,"batch":%d,"prompt_tokens":%d,"dim":%d,"ms":%.5f,"p95_ms":%.5f,"vectors_s":%.5f,"j_per_vec":%.8f,"metered":%s,"aborted":%s,"visual_tokens":%d,"images_encoded":%d,"vit_ms":%.3f,"j_per_image":%.4f})",
            client_name(client), queued,
            (unsigned long long)id, count, tokens, dim, ms, p95, aborted || ms <= 0 ? 0 : count * 1000.0 / ms,
            metered && !aborted ? joules / count : 0.0, metered ? "true" : "false", aborted ? "true" : "false",
            visual_tokens, images_encoded, vit_ms, j_per_image);
        demand(n > 0 && size_t(n) < sizeof(payload), "batch event too large");
        return publish(bounded_snprintf_view(payload, sizeof(payload), n));
    }

    void record_receipt(const TurnReceipt &tr) {
        std::lock_guard<std::mutex> lk(mu);
        record_receipt_locked(tr);
    }

    void record_receipt_locked(const TurnReceipt &tr) {
        receipts[receipt_head] = tr;
        receipt_head = (receipt_head + 1) % kMaxReceipts;
        if (receipt_count < kMaxReceipts)
            ++receipt_count;
    }

    // Copy next available event with seq > after_seq into out_buf; returns event seq (0 if none ready).
    uint64_t read_next(uint64_t after_seq, char *out_buf, size_t &out_len) {
        std::lock_guard<std::mutex> lk(mu);
        uint64_t latest = next_seq - 1;
        if (latest == 0 || after_seq >= latest)
            return 0;
        uint64_t oldest = (latest >= kCapacity) ? (latest - kCapacity + 1) : 1;
        uint64_t want = (after_seq + 1 < oldest) ? oldest : (after_seq + 1);
        const Slot &s = slots[want % kCapacity];
        if (s.seq != want)
            return 0;
        std::memcpy(out_buf, s.data, s.len);
        out_len = s.len;
        return s.seq;
    }
};

inline void append_turn_media_json(std::string &out, const ParadoxEventRing::TurnReceipt &tr) {
    char buf[192];
    int n = snprintf(buf, sizeof(buf), R"(,"client_tag":"%s","wire_surface":"%s","queued_requests":%d)",
                     client_name(tr.client_tag), surface_name(tr.wire_surface), tr.queued_requests);
    out.append(bounded_snprintf_view(buf, sizeof(buf), n));
    if (!tr.visual_token_budget && !tr.audio_frames)
        return;
    n = snprintf(buf, sizeof(buf),
        R"(,"visual_token_budget":%d,"audio_frames":%d,"audio_ms":%.10g,"audio_embed_ms":%.8g)",
        tr.visual_token_budget, tr.audio_frames, tr.audio_ms, tr.audio_embed_ms);
    out.append(bounded_snprintf_view(buf, sizeof(buf), n));
}

// A socket disconnect can unwind next_with_drafts before the usual epilogue.
// Keep the last completed step and publish exactly one terminal event, including
// on early returns. The unwind path uses only fixed storage and no socket I/O.
class TurnObserverGuard {
    ParadoxEventRing &ring;
    ParadoxEventRing::TurnReceipt &tr;

  public:
    TurnObserverGuard(ParadoxEventRing &r, ParadoxEventRing::TurnReceipt &t) : ring(r), tr(t) {}
    TurnObserverGuard(const TurnObserverGuard &) = delete;
    TurnObserverGuard &operator=(const TurnObserverGuard &) = delete;

    void progress(int generated, int steps, int pos, double joules, uint64_t h2d) {
        tr.completion_tokens = generated;
        tr.steps = steps;
        tr.ring_pos = pos;
        tr.total_joules = joules;
        tr.pdxe_h2d_bytes = h2d;
    }

    void finish(std::string_view payload, int cached_prefix) {
        if (tr.end_seq)
            return;
        char buf[ParadoxEventRing::kSlotBytes];
        // Leave room for the ring's SSE header, sequence number and newlines.
        if (payload.empty() || payload.size() > sizeof(buf) - 42) {
            const int n = snprintf(buf, sizeof(buf),
                R"({"type":"turn_receipt","turn_id":%llu,"prompt_tokens":%d,"cached_tokens":%d,)"
                R"("client_tag":"%s","wire_surface":"%s","queued_requests":%d,)"
                R"("completion_tokens":%d,"steps":%d,"spec_k":%d,"ring_pos":%d,"total_joules":%.10g,)"
                R"("pdxe_h2d_bytes":%llu,"visual_tokens":%d,"visual_token_budget":%d,"audio_frames":%d,)"
                R"("audio_ms":%.10g,"audio_embed_ms":%.8g,"aborted":%s,"finish_reason":"%s"})",
                (unsigned long long)tr.turn_id, tr.prompt_tokens, tr.cached_tokens,
                client_name(tr.client_tag), surface_name(tr.wire_surface), tr.queued_requests, tr.completion_tokens,
                tr.steps, tr.spec_k, tr.ring_pos, tr.total_joules, (unsigned long long)tr.pdxe_h2d_bytes,
                tr.visual_tokens, tr.visual_token_budget, tr.audio_frames, tr.audio_ms, tr.audio_embed_ms,
                tr.aborted ? "true" : "false", tr.finish_reason);
            payload = bounded_snprintf_view(buf, sizeof(buf), n);
        }
        {
            std::lock_guard<std::mutex> lk(ring.mu);
            tr.end_seq = ring.publish_locked(payload);
            ring.record_receipt_locked(tr);
            ring.busy = false;
            ring.active_turn_id = 0;
            ring.ring_pos = tr.ring_pos;
            ring.cached_prefix = cached_prefix;
            ring.last_active_tp = std::chrono::steady_clock::now();
            ring.publish_locked(R"({"type":"idle_state","busy":false})");
        }
        ring.signal_observers();
    }

    ~TurnObserverGuard() noexcept {
        if (tr.end_seq)
            return;
        tr.aborted = true;
        std::memcpy(tr.finish_reason, "aborted", sizeof("aborted"));
        try {
            finish({}, 0);
        } catch (...) {
            // A mutex failure must not replace the original exception.
        }
    }
};

} // namespace pdx::server
