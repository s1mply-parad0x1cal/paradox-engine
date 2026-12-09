#pragma once
#include <string_view>

namespace pdx {

enum class BackendKind { Cuda, Hip, Unknown };

enum class ArchId {
    Sm61,
    Sm75,
    Sm86,
    Sm89,
    Sm120,
    Gfx1030,
    Gfx1031,
    Gfx1100,
    Gfx1101,
    Gfx1201,
    Unknown
};

struct ArchTraits {
    ArchId id;
    std::string_view arch_name;
    std::string_view backend_name;
    int wave_size;
    int max_shared_mem_bytes;
    int max_registers_per_thread;
    bool use_model_rsqrt;
    int gdn_verify_threads;
    int m1_threads;
    int split_k_m1_goal;
    int split_k_batch_goal;
    int split_k_max;
    std::string_view support_level;
};

constexpr ArchId parse_arch_id(std::string_view arch) {
    if (arch == "sm_61") return ArchId::Sm61;
    if (arch == "sm_75") return ArchId::Sm75;
    if (arch == "sm_86") return ArchId::Sm86;
    if (arch == "sm_89") return ArchId::Sm89;
    if (arch == "sm_120") return ArchId::Sm120;
    if (arch == "gfx1030") return ArchId::Gfx1030;
    if (arch == "gfx1031") return ArchId::Gfx1031;
    if (arch == "gfx1100") return ArchId::Gfx1100;
    if (arch == "gfx1101") return ArchId::Gfx1101;
    if (arch == "gfx1201") return ArchId::Gfx1201;
    return ArchId::Unknown;
}

constexpr ArchTraits traits_for(ArchId id) {
    switch (id) {
    case ArchId::Sm61:
        return {ArchId::Sm61, "sm_61", "cuda", 32, 49152, 64, false, 256, 128, 30, 30, 4, "L6"};
    case ArchId::Sm75:
        return {ArchId::Sm75, "sm_75", "cuda", 32, 49152, 64, false, 256, 128, 30, 30, 4, "L1"};
    case ArchId::Sm86:
        return {ArchId::Sm86, "sm_86", "cuda", 32, 49152, 64, false, 256, 128, 30, 30, 4, "L1"};
    case ArchId::Sm89:
        return {ArchId::Sm89, "sm_89", "cuda", 32, 49152, 64, false, 256, 128, 30, 30, 4, "L1"};
    case ArchId::Sm120:
        return {ArchId::Sm120, "sm_120", "cuda", 32, 49152, 64, false, 256, 128, 30, 30, 4, "L1"};
    case ArchId::Gfx1030:
        return {ArchId::Gfx1030, "gfx1030", "hip", 32, 32768, 128, true, 512, 64, 4096, 160, 8, "L6"};
    case ArchId::Gfx1031:
        return {ArchId::Gfx1031, "gfx1031", "hip", 32, 32768, 128, true, 512, 64, 4096, 160, 8, "L1"};
    case ArchId::Gfx1100:
        return {ArchId::Gfx1100, "gfx1100", "hip", 32, 32768, 128, true, 512, 64, 4096, 160, 8, "L1"};
    case ArchId::Gfx1101:
        return {ArchId::Gfx1101, "gfx1101", "hip", 32, 32768, 128, true, 512, 64, 4096, 160, 8, "L1"};
    case ArchId::Gfx1201:
        return {ArchId::Gfx1201, "gfx1201", "hip", 32, 32768, 128, true, 512, 64, 4096, 160, 8, "L1"};
    default:
        return {ArchId::Unknown, "unknown", "unknown", 0, 0, 0, false, 0, 0, 0, 0, 0, "L0"};
    }
}

inline std::string_view compiled_backend_str() {
#if defined(PARADOX_BACKEND_HIP) || defined(__HIPCC__) || defined(PDX_AMD)
    return "hip";
#elif defined(PARADOX_BACKEND_CUDA) || defined(__CUDACC__)
    return "cuda";
#else
    return "unknown";
#endif
}

inline std::string_view compiled_arch_str() {
#ifdef PARADOX_ARCH_STR
    return PARADOX_ARCH_STR;
#elif defined(__HIPCC__) || defined(PDX_AMD)
    return "gfx1030";
#else
    return "sm_61";
#endif
}

inline ArchId compiled_arch_id() { return parse_arch_id(compiled_arch_str()); }

} // namespace pdx
