#pragma once

#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>

namespace pdx::roctx {

namespace detail {

struct Symbols {
    void (*mark)(const char *) = nullptr;
    int (*range_push)(const char *) = nullptr;
    int (*range_pop)() = nullptr;
    int (*profiler_pause)(std::uint64_t) = nullptr;
    int (*profiler_resume)(std::uint64_t) = nullptr;
};

inline const Symbols &symbols() {
    static Symbols cached;
    static std::once_flag once;
    static std::atomic<bool> ready{false};
    // After the first call, skip the loader and call_once even if ROCtx is absent.
    if (!ready.load(std::memory_order_acquire)) {
        std::call_once(once, [] {
            constexpr const char *libraries[]{
                "librocprofiler-sdk-roctx.so.1", "libroctx64.so.4", "libroctx64.so",
            };
            for (const char *library : libraries) {
                if (void *handle = dlopen(library, RTLD_LAZY | RTLD_LOCAL)) {
                    // Keep the handle alive for the lifetime of the cached functions.
                    cached.mark = reinterpret_cast<decltype(cached.mark)>(dlsym(handle, "roctxMarkA"));
                    cached.range_push = reinterpret_cast<decltype(cached.range_push)>(dlsym(handle, "roctxRangePushA"));
                    cached.range_pop = reinterpret_cast<decltype(cached.range_pop)>(dlsym(handle, "roctxRangePop"));
                    cached.profiler_pause = reinterpret_cast<decltype(cached.profiler_pause)>(dlsym(handle, "roctxProfilerPause"));
                    cached.profiler_resume = reinterpret_cast<decltype(cached.profiler_resume)>(dlsym(handle, "roctxProfilerResume"));
                    break;
                }
            }
            ready.store(true, std::memory_order_release);
        });
    }
    return cached;
}

} // namespace detail

inline void mark(const char *message) {
    if (auto fn = detail::symbols().mark)
        fn(message);
}

inline int range_push(const char *message) {
    if (auto fn = detail::symbols().range_push)
        return fn(message);
    return 0;
}

inline int range_pop() {
    if (auto fn = detail::symbols().range_pop)
        return fn();
    return 0;
}

inline int profiler_pause(std::uint64_t thread_id) {
    if (auto fn = detail::symbols().profiler_pause)
        return fn(thread_id);
    return 0;
}

inline int profiler_resume(std::uint64_t thread_id) {
    if (auto fn = detail::symbols().profiler_resume)
        return fn(thread_id);
    return 0;
}

} // namespace pdx::roctx
