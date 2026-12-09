#pragma once
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_map>

namespace pdx {

struct VramTelemetry {
    size_t total_bytes = 0;
    size_t free_bytes = 0;
    size_t process_vram_bytes = 0;
    size_t process_gtt_bytes = 0;
    std::string source;
};

namespace detail {

inline bool has_linux_drm_sysfs_vram() {
    DIR *dir = opendir("/sys/class/drm");
    if (!dir)
        return false;
    bool found = false;
    while (dirent *ent = readdir(dir)) {
        std::string name(ent->d_name);
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos)
            continue;
        std::string probe = "/sys/class/drm/" + name + "/device/mem_info_vram_total";
        if (access(probe.c_str(), F_OK) == 0) {
            found = true;
            break;
        }
    }
    closedir(dir);
    return found;
}

inline std::string lower_ascii(std::string s) {
    for (char &c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool read_u64_file(const std::string &path, size_t &out) {
    std::ifstream f(path);
    if (!f)
        return false;
    uint64_t val = 0;
    if (!(f >> val))
        return false;
    out = static_cast<size_t>(val);
    return true;
}

inline void query_self_drm_fdinfo(std::string_view pci_bdf, size_t &vram_bytes, size_t &gtt_bytes) {
    vram_bytes = 0;
    gtt_bytes = 0;
    DIR *dir = opendir("/proc/self/fdinfo");
    if (!dir)
        return;

    const std::string target_bdf = lower_ascii(std::string(pci_bdf));
    struct ClientMem {
        size_t vram = 0;
        size_t gtt = 0;
    };
    std::unordered_map<std::string, ClientMem> clients;

    while (dirent *ent = readdir(dir)) {
        if (ent->d_name[0] == '.')
            continue;
        std::string p = std::string("/proc/self/fdinfo/") + ent->d_name;
        std::ifstream f(p);
        if (!f)
            continue;
        std::string line, pdev, client_id;
        size_t vram = 0, gtt = 0;
        bool has_vram = false;
        while (std::getline(f, line)) {
            if (line.rfind("drm-pdev:", 0) == 0) {
                pdev = line.substr(9);
                size_t first = pdev.find_first_not_of(" \t");
                pdev = (first == std::string::npos) ? "" : lower_ascii(pdev.substr(first));
            } else if (line.rfind("drm-client-id:", 0) == 0) {
                client_id = line.substr(14);
                size_t first = client_id.find_first_not_of(" \t");
                client_id = (first == std::string::npos) ? "" : client_id.substr(first);
            } else if (line.rfind("drm-memory-vram:", 0) == 0) {
                has_vram = true;
                std::istringstream iss(line.substr(16));
                size_t n = 0;
                std::string unit;
                if (iss >> n >> unit) {
                    if (unit == "KiB") n *= 1024ULL;
                    else if (unit == "MiB") n *= 1024ULL * 1024ULL;
                    vram = n;
                }
            } else if (line.rfind("drm-memory-gtt:", 0) == 0) {
                std::istringstream iss(line.substr(15));
                size_t n = 0;
                std::string unit;
                if (iss >> n >> unit) {
                    if (unit == "KiB") n *= 1024ULL;
                    else if (unit == "MiB") n *= 1024ULL * 1024ULL;
                    gtt = n;
                }
            }
        }
        if (has_vram && !client_id.empty()) {
            if (!target_bdf.empty() && !pdev.empty() && pdev != target_bdf)
                continue;
            auto &slot = clients[client_id];
            slot.vram = std::max(slot.vram, vram);
            slot.gtt = std::max(slot.gtt, gtt);
        }
    }
    closedir(dir);
    for (const auto &[id, mem] : clients) {
        vram_bytes += mem.vram;
        gtt_bytes += mem.gtt;
    }
}

inline bool query_drm_sysfs_vram(std::string_view pci_bdf, size_t &total_bytes, size_t &free_bytes) {
    if (pci_bdf.empty())
        return false;
    DIR *dir = opendir("/sys/class/drm");
    if (!dir)
        return false;
    const std::string target = lower_ascii(std::string(pci_bdf));
    bool found = false;
    while (dirent *ent = readdir(dir)) {
        std::string name(ent->d_name);
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos)
            continue;
        std::string dev_link = "/sys/class/drm/" + name + "/device";
        char resolved[512];
        ssize_t len = readlink(dev_link.c_str(), resolved, sizeof(resolved) - 1);
        if (len <= 0)
            continue;
        resolved[len] = '\0';
        std::string dev_str = lower_ascii(std::string(resolved));
        if (dev_str.find(target) == std::string::npos)
            continue;
        size_t total = 0, used = 0;
        if (read_u64_file(dev_link + "/mem_info_vram_total", total) &&
            read_u64_file(dev_link + "/mem_info_vram_used", used) && total > 0) {
            total_bytes = total;
            free_bytes = (used <= total) ? (total - used) : 0;
            found = true;
            break;
        }
    }
    closedir(dir);
    return found;
}

inline bool query_nvml_vram(std::string_view pci_bdf, int device_idx, size_t &total_bytes, size_t &free_bytes,
                            size_t &proc_bytes) {
    void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!lib)
        return false;
    struct NvmlMem {
        uint64_t total, free, used;
    };
    struct NvmlProc {
        uint32_t pid;
        uint64_t usedGpuMemory;
    };
    using InitFn = int (*)();
    using ShutFn = int (*)();
    using HandleBdfFn = int (*)(const char *, void **);
    using HandleIdxFn = int (*)(unsigned int, void **);
    using MemFn = int (*)(void *, NvmlMem *);
    using ProcFn = int (*)(void *, uint32_t *, NvmlProc *);

    auto init = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit_v2"));
    auto shut = reinterpret_cast<ShutFn>(dlsym(lib, "nvmlShutdown"));
    auto by_bdf = reinterpret_cast<HandleBdfFn>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto by_idx = reinterpret_cast<HandleIdxFn>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto get_mem = reinterpret_cast<MemFn>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
    auto get_proc = reinterpret_cast<ProcFn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses"));

    bool ok = false;
    if (init && get_mem && init() == 0) {
        void *dev = nullptr;
        if (!pci_bdf.empty() && by_bdf) {
            std::string bdf_str(pci_bdf);
            if (by_bdf(bdf_str.c_str(), &dev) != 0)
                dev = nullptr;
        }
        if (dev == nullptr && by_idx && device_idx >= 0) {
            if (by_idx(static_cast<unsigned int>(device_idx), &dev) != 0)
                dev = nullptr;
        }
        if (dev != nullptr) {
            NvmlMem m{};
            if (get_mem(dev, &m) == 0) {
                total_bytes = static_cast<size_t>(m.total);
                free_bytes = static_cast<size_t>(m.free);
                ok = true;
            }
            if (ok && get_proc) {
                uint32_t count = 64;
                NvmlProc procs[64]{};
                if (get_proc(dev, &count, procs) == 0) {
                    const uint32_t self_pid = static_cast<uint32_t>(getpid());
                    for (uint32_t i = 0; i < count && i < 64; ++i) {
                        if (procs[i].pid == self_pid && procs[i].usedGpuMemory != ~0ULL)
                            proc_bytes = static_cast<size_t>(procs[i].usedGpuMemory);
                    }
                }
            }
        }
        if (shut)
            shut();
    }
    dlclose(lib);
    return ok;
}

} // namespace detail

inline bool is_wsl2_dxg() {
    const char *sim = std::getenv("PDX_SIMULATE_WSL2_DXG");
    if (sim != nullptr && sim[0] == '1')
        return true;
    return access("/dev/dxg", F_OK) == 0 && !detail::has_linux_drm_sysfs_vram();
}

inline size_t effective_vram_reserve_mib(size_t requested_reserve_mib, bool wsl2_dxg) {
    if (wsl2_dxg && requested_reserve_mib < 512)
        return 512;
    return requested_reserve_mib;
}

inline size_t query_host_mem_available_bytes(long long simulate_avail_mib = -1) {
    if (simulate_avail_mib >= 0)
        return static_cast<size_t>(simulate_avail_mib) * (1ull << 20);
    std::ifstream f("/proc/meminfo");
    if (!f)
        return 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            uint64_t kb = 0;
            if (iss >> kb)
                return static_cast<size_t>(kb) * 1024ull;
        }
    }
    return 0;
}

enum class PdxeResidency : int {
    Host = 0,
    DemandPaged = 1,
    Vram = 2,
    Auto = 3,
};

inline PdxeResidency parse_pdxe_residency(std::string_view s) {
    if (s.empty() || s == "host")
        return PdxeResidency::Host;
    if (s == "demand-paged" || s == "demand_paged")
        return PdxeResidency::DemandPaged;
    if (s == "vram" || s == "device")
        return PdxeResidency::Vram;
    if (s == "auto")
        return PdxeResidency::Auto;
    throw std::runtime_error("invalid --pdxe-mode (expected host, demand-paged, vram, or auto)");
}

inline const char *pdxe_residency_name(PdxeResidency r) {
    switch (r) {
    case PdxeResidency::Host:
        return "host";
    case PdxeResidency::DemandPaged:
        return "demand_paged";
    case PdxeResidency::Vram:
        return "vram";
    case PdxeResidency::Auto:
        return "auto";
    }
    return "host";
}

inline size_t required_host_ram_for_sidecar(size_t sidecar_bytes,
                                            PdxeResidency residency = PdxeResidency::Host) {
    if (sidecar_bytes == 0 || residency == PdxeResidency::Vram)
        return 0;
    if (residency == PdxeResidency::DemandPaged)
        return 512ull << 20; // Minimal 512 MiB OS headroom for demand-paged NVMe mmap
    constexpr size_t kMinProductionQ6RamBytes = 19864223744ull; // 18.5 GiB for 15.50 GiB Q6 sidecar
    if (sidecar_bytes >= (14ull << 30))
        return kMinProductionQ6RamBytes;
    if (sidecar_bytes >= (1ull << 30))
        return sidecar_bytes + (1792ull << 20); // e.g. 10.73 GiB Q4 + 1.75 GiB = ~12.48 GiB
    return sidecar_bytes + (512ull << 20);
}

inline VramTelemetry query_vram_telemetry(std::string_view backend, std::string_view pci_bdf,
                                          size_t api_free_bytes, size_t api_total_bytes, int device_idx = 0) {
    VramTelemetry out;
    out.total_bytes = api_total_bytes;
    out.free_bytes = api_free_bytes;
    const bool wsl2 = is_wsl2_dxg();

    if (backend == "cuda") {
        size_t nvml_total = 0, nvml_free = 0, nvml_proc = 0;
        if (detail::query_nvml_vram(pci_bdf, device_idx, nvml_total, nvml_free, nvml_proc)) {
            out.total_bytes = nvml_total;
            out.free_bytes = std::min(api_free_bytes, nvml_free);
            out.process_vram_bytes = nvml_proc;
            out.source = wsl2 ? "wsl2_dxg+nvml+cuda_mem_info" : "nvml+cuda_mem_info";
        } else {
            out.source = wsl2 ? "wsl2_dxg+cuda_mem_info" : "cuda_mem_info";
        }
        return out;
    }

    size_t sysfs_total = 0, sysfs_free = 0;
    detail::query_self_drm_fdinfo(pci_bdf, out.process_vram_bytes, out.process_gtt_bytes);
    if (detail::query_drm_sysfs_vram(pci_bdf, sysfs_total, sysfs_free)) {
        out.total_bytes = sysfs_total;
        out.free_bytes = std::min(api_free_bytes, sysfs_free);
        out.source = "drm_sysfs+hip_mem_info";
    } else {
        out.source = wsl2 ? "wsl2_dxg+hip_mem_info" : "hip_mem_info";
    }
    return out;
}

inline void enforce_vram_reserve(size_t arena_bytes, size_t reserve_mib, const VramTelemetry &tel) {
    if (reserve_mib == 0)
        return;
    const size_t reserve_bytes = reserve_mib * (1ull << 20);
    if (tel.free_bytes < arena_bytes || (tel.free_bytes - arena_bytes) < reserve_bytes) {
        const double free_mib = double(tel.free_bytes) / (1024.0 * 1024.0);
        const double need_mib = double(arena_bytes + reserve_bytes) / (1024.0 * 1024.0);
        throw std::runtime_error("insufficient free VRAM for arena + --vram-reserve-mib: free=" +
                                 std::to_string(size_t(free_mib)) + " MiB, required=" +
                                 std::to_string(size_t(need_mib)) + " MiB (reserve=" +
                                 std::to_string(reserve_mib) + " MiB, source=" + tel.source + ")");
    }
}

} // namespace pdx
