#pragma once
#include "arch_traits.h"
#include "json.h"
#include <array>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pdx {

struct ProjectionProfile {
    int m1_threads = 0;
    std::string verify_variant;
    int split_k_m1_goal = 0;
    int split_k_batch_goal = 0;
    int split_k_max = 0;
};

struct ArchProfile {
    int schema_version = 0;
    std::string arch;
    std::string backend;
    std::string display_name;
    int wave_size = 0;
    int max_shared_mem_bytes = 0;
    int max_registers_per_thread = 0;
    bool use_model_rsqrt = false;
    int gdn_verify_threads = 0;
    ProjectionProfile projection{};
    std::string support_level;
    // A profile can lower the default. Explicit --ctx-size still goes through
    // the normal device reserve check, including any vision sidecar.
    int qwen35_9b_context = 131072;
    int qwen9b_default(size_t total_bytes) const {
        const int tier = total_bytes >= (15ull << 30) ? 131072 :
                         total_bytes >= (7ull << 30) ? 65536 : 32768;
        return qwen35_9b_context < tier ? qwen35_9b_context : tier;
    }
};

struct DeviceInventory {
    bool device_present = false;
    int device_index = 0;
    int device_count = 0;
    bool is_wsl2_dxg = false;
    std::string backend;
    std::string compiled_arch;
    std::string detected_arch;
    std::string device_name;
    std::string pci_bdf;
    int warp_size = 0;
    int multiprocessors = 0;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    size_t host_mem_available_bytes = 0;
    size_t host_mem_required_bytes = 0;
    std::string telemetry_source;
};

namespace profile_detail {

inline void reject_unsafe_chars(std::string_view s, const char *field_name) {
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7f || c == ';' || c == '|' || c == '&' || c == '$' ||
            c == '`' || c == '<' || c == '>' || c == '\'' || c == '"' || c == '\\') {
            throw std::runtime_error(std::string("unsafe character in profile field: ") + field_name);
        }
    }
}

inline int require_field(const Json &json, int obj, std::string_view name) {
    int idx = json.field(obj, name);
    if (idx < 0)
        throw std::runtime_error("missing required profile field: " + std::string(name));
    return idx;
}

template <size_t N>
inline void reject_unknown_keys(const Json &json, int obj, const std::array<std::string_view, N> &allowed,
                                const char *section_name) {
    if (json[obj].type != '{')
        throw std::runtime_error(std::string(section_name) + " must be a JSON object");
    for (int j = json[obj].type == '{' ? obj + 1 : obj; j < json[obj].end; j = json[j].end) {
        bool ok = false;
        for (auto k : allowed) {
            if (json[j].key == k) {
                ok = true;
                break;
            }
        }
        if (!ok)
            throw std::runtime_error("unknown field in " + std::string(section_name) + ": " + std::string(json[j].key));
    }
}

inline bool is_integer_node(const Json &json, int idx) {
    char t = json[idx].type;
    if (t != '-' && (t < '0' || t > '9'))
        return false;
    View v = json[idx].text;
    return v.find('.') == View::npos && v.find('e') == View::npos && v.find('E') == View::npos;
}

inline int require_int(const Json &json, int obj, std::string_view name) {
    int idx = require_field(json, obj, name);
    if (!is_integer_node(json, idx))
        throw std::runtime_error("expected integer for profile field: " + std::string(name));
    return json.number<int>(idx, 0);
}

inline std::string require_string(const Json &json, int obj, std::string_view name) {
    int idx = require_field(json, obj, name);
    std::string out(json.str(idx));
    reject_unsafe_chars(out, std::string(name).c_str());
    return out;
}

inline bool require_bool(const Json &json, int obj, std::string_view name) {
    int idx = require_field(json, obj, name);
    if (json[idx].type != 't' && json[idx].type != 'f')
        throw std::runtime_error("expected boolean for profile field: " + std::string(name));
    return json.boolean(idx, false);
}

} // namespace profile_detail

inline ArchProfile default_compiled_profile() {
    const ArchTraits t = traits_for(compiled_arch_id());
    if (t.id == ArchId::Unknown)
        throw std::runtime_error("compiled target architecture is unsupported: " + std::string(compiled_arch_str()));
    ArchProfile p;
    p.schema_version = 1;
    p.arch = std::string(t.arch_name);
    p.backend = std::string(t.backend_name);
    p.display_name = std::string(t.arch_name);
    p.wave_size = t.wave_size;
    p.max_shared_mem_bytes = t.max_shared_mem_bytes;
    p.max_registers_per_thread = t.max_registers_per_thread;
    p.use_model_rsqrt = t.use_model_rsqrt;
    p.gdn_verify_threads = t.gdn_verify_threads;
    p.projection.m1_threads = t.m1_threads;
#ifdef PDX_VERIFY_LDS
    p.projection.verify_variant = "lds";
#else
    p.projection.verify_variant = "register";
#endif
    p.projection.split_k_m1_goal = t.split_k_m1_goal;
    p.projection.split_k_batch_goal = t.split_k_batch_goal;
    p.projection.split_k_max = t.split_k_max;
    p.support_level = std::string(t.support_level);
    return p;
}

inline ArchProfile load_and_validate_profile(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open profile file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string raw = ss.str();
    if (raw.empty() || raw.size() > (256u << 10))
        throw std::runtime_error("profile JSON size out of bounds");

    std::vector<char> buf(raw.begin(), raw.end());
    Json json(1024);
    json.parse(buf.data(), buf.size());

    static constexpr std::array<std::string_view, 12> kTopKeys = {
        "schema_version", "arch", "backend", "display_name", "wave_size",
        "max_shared_mem_bytes", "max_registers_per_thread", "use_model_rsqrt",
        "gdn_verify_threads", "projection", "support_level", "qwen35_9b_context"
    };
    profile_detail::reject_unknown_keys(json, 0, kTopKeys, "profile");

    ArchProfile p;
    p.schema_version = profile_detail::require_int(json, 0, "schema_version");
    if (p.schema_version != 1)
        throw std::runtime_error("unsupported profile schema_version");

    if (json.field(0, "qwen35_9b_context") >= 0) {
        p.qwen35_9b_context = profile_detail::require_int(json, 0, "qwen35_9b_context");
        if (p.qwen35_9b_context != 32768 && p.qwen35_9b_context != 65536 && p.qwen35_9b_context != 131072)
            throw std::runtime_error("invalid profile qwen35_9b_context");
    }
    p.arch = profile_detail::require_string(json, 0, "arch");
    p.backend = profile_detail::require_string(json, 0, "backend");
    p.display_name = profile_detail::require_string(json, 0, "display_name");
    if (p.display_name.empty() || p.display_name.size() > 128)
        throw std::runtime_error("invalid profile display_name length");

    const ArchId parsed_id = parse_arch_id(p.arch);
    if (parsed_id == ArchId::Unknown)
        throw std::runtime_error("unsupported profile arch: " + p.arch);
    const ArchTraits expected = traits_for(parsed_id);
    if (p.backend != "cuda" && p.backend != "hip")
        throw std::runtime_error("unsupported profile backend: " + p.backend);
    if (p.backend != expected.backend_name)
        throw std::runtime_error("profile backend does not match arch " + p.arch);

    p.wave_size = profile_detail::require_int(json, 0, "wave_size");
    if (p.wave_size != 32)
        throw std::runtime_error("profile wave_size must be 32");

    p.max_shared_mem_bytes = profile_detail::require_int(json, 0, "max_shared_mem_bytes");
    if (p.max_shared_mem_bytes < 16384 || p.max_shared_mem_bytes > 262144)
        throw std::runtime_error("profile max_shared_mem_bytes out of range");

    p.max_registers_per_thread = profile_detail::require_int(json, 0, "max_registers_per_thread");
    if (p.max_registers_per_thread < 32 || p.max_registers_per_thread > 256)
        throw std::runtime_error("profile max_registers_per_thread out of range");

    p.use_model_rsqrt = profile_detail::require_bool(json, 0, "use_model_rsqrt");
    p.gdn_verify_threads = profile_detail::require_int(json, 0, "gdn_verify_threads");
    if (p.gdn_verify_threads != 256 && p.gdn_verify_threads != 512)
        throw std::runtime_error("profile gdn_verify_threads must be 256 or 512");

    int proj = profile_detail::require_field(json, 0, "projection");
    static constexpr std::array<std::string_view, 5> kProjKeys = {
        "m1_threads", "verify_variant", "split_k_m1_goal", "split_k_batch_goal", "split_k_max"
    };
    profile_detail::reject_unknown_keys(json, proj, kProjKeys, "profile.projection");

    p.projection.m1_threads = profile_detail::require_int(json, proj, "m1_threads");
    if (p.projection.m1_threads != 64 && p.projection.m1_threads != 128)
        throw std::runtime_error("profile projection.m1_threads must be 64 or 128");

    p.projection.verify_variant = profile_detail::require_string(json, proj, "verify_variant");
    if (p.projection.verify_variant != "register" && p.projection.verify_variant != "lds")
        throw std::runtime_error("profile projection.verify_variant must be register or lds");

    p.projection.split_k_m1_goal = profile_detail::require_int(json, proj, "split_k_m1_goal");
    if (p.projection.split_k_m1_goal < 1 || p.projection.split_k_m1_goal > 65536)
        throw std::runtime_error("profile projection.split_k_m1_goal out of range");

    p.projection.split_k_batch_goal = profile_detail::require_int(json, proj, "split_k_batch_goal");
    if (p.projection.split_k_batch_goal < 1 || p.projection.split_k_batch_goal > 65536)
        throw std::runtime_error("profile projection.split_k_batch_goal out of range");

    p.projection.split_k_max = profile_detail::require_int(json, proj, "split_k_max");
    if (p.projection.split_k_max < 1 || p.projection.split_k_max > 32)
        throw std::runtime_error("profile projection.split_k_max out of range");

    p.support_level = profile_detail::require_string(json, 0, "support_level");
    if (p.support_level != "L0" && p.support_level != "L1" && p.support_level != "L2" &&
        p.support_level != "L3" && p.support_level != "L4" && p.support_level != "L5" &&
        p.support_level != "L6")
        throw std::runtime_error("invalid profile support_level: " + p.support_level);

    return p;
}

inline void validate_profile_and_device(const ArchProfile &profile, const DeviceInventory &inv,
                                        std::string &out_status, std::string &out_reason) {
    const ArchId compiled = compiled_arch_id();
    if (compiled == ArchId::Unknown) {
        out_status = "unsupported_target";
        out_reason = "compiled architecture is unsupported: " + std::string(compiled_arch_str());
        return;
    }
    const ArchTraits expected = traits_for(compiled);
    if (profile.backend != expected.backend_name) {
        out_status = "incompatible_profile";
        out_reason = "profile backend '" + profile.backend + "' does not match compiled backend '" +
                     std::string(expected.backend_name) + "'";
        return;
    }
    if (profile.arch != expected.arch_name) {
        out_status = "incompatible_profile";
        out_reason = "profile arch '" + profile.arch + "' does not match compiled arch '" +
                     std::string(expected.arch_name) + "'";
        return;
    }
    if (profile.gdn_verify_threads != expected.gdn_verify_threads ||
        profile.use_model_rsqrt != expected.use_model_rsqrt ||
        profile.projection.m1_threads != expected.m1_threads) {
        out_status = "incompatible_profile";
        out_reason = "profile execution parameters are incompatible with compiled kernels for " +
                     std::string(expected.arch_name);
        return;
    }
#ifdef PDX_VERIFY_LDS
    if (profile.projection.verify_variant != "lds") {
        out_status = "incompatible_profile";
        out_reason = "binary compiled with PDX_VERIFY_LDS requires verify_variant='lds'";
        return;
    }
#else
    if (profile.backend == "hip" && profile.projection.verify_variant != "register") {
        out_status = "incompatible_profile";
        out_reason = "binary compiled for register verify requires verify_variant='register'";
        return;
    }
#endif
    if (!inv.device_present) {
        out_status = "unsupported_target";
        out_reason = "no compatible GPU device detected for backend " + std::string(expected.backend_name);
        return;
    }
    if (inv.warp_size != 32) {
        out_status = "unsupported_target";
        out_reason = "device warp/wave size must be 32 (detected " + std::to_string(inv.warp_size) + ")";
        return;
    }
    if (inv.detected_arch != expected.arch_name) {
        out_status = "unsupported_target";
        out_reason = "live device arch '" + inv.detected_arch + "' does not match compiled target '" +
                     std::string(expected.arch_name) + "'";
        return;
    }
    out_status = "ok";
    out_reason.clear();
}

inline std::string format_l0_inventory_json(const DeviceInventory &inv, const ArchProfile *profile,
                                            std::string_view status, std::string_view reason) {
    std::string out = "{\"support_level\":\"L0\",\"status\":";
    quote(out, status);
    out += ",\"reason\":";
    quote(out, reason);
    out += ",\"arena_allocations\":0";
    out += ",\"compiled_backend\":";
    quote(out, compiled_backend_str());
    out += ",\"compiled_arch\":";
    quote(out, compiled_arch_str());
    out += ",\"device_present\":";
    out += (inv.device_present ? "true" : "false");
    out += ",\"device_index\":" + std::to_string(inv.device_index);
    out += ",\"device_count\":" + std::to_string(inv.device_count);
    out += ",\"is_wsl2_dxg\":";
    out += (inv.is_wsl2_dxg ? "true" : "false");
    out += ",\"detected_arch\":";
    quote(out, inv.detected_arch);
    out += ",\"device_name\":";
    quote(out, inv.device_name);
    out += ",\"pci_bdf\":";
    quote(out, inv.pci_bdf);
    out += ",\"warp_size\":" + std::to_string(inv.warp_size);
    out += ",\"multiprocessors\":" + std::to_string(inv.multiprocessors);
    out += ",\"total_vram_bytes\":" + std::to_string(inv.total_vram_bytes);
    out += ",\"free_vram_bytes\":" + std::to_string(inv.free_vram_bytes);
    out += ",\"host_mem_available_bytes\":" + std::to_string(inv.host_mem_available_bytes);
    out += ",\"host_mem_required_bytes\":" + std::to_string(inv.host_mem_required_bytes);
    out += ",\"telemetry_source\":";
    quote(out, inv.telemetry_source);
    if (profile != nullptr) {
        out += ",\"profile_arch\":";
        quote(out, profile->arch);
        out += ",\"profile_backend\":";
        quote(out, profile->backend);
        out += ",\"profile_support_level\":";
        quote(out, profile->support_level);
    }
    out += "}";
    return out;
}

} // namespace pdx
