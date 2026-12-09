// Linker interposition covers each application runtime allocation and copy,
// including calls from template libraries instantiated into the executable.
#include "telemetry.h"
#include <cstdio>
#include <cstdlib>
#if defined(PDX_AMD)
#include <hip/hip_runtime_api.h>
#define API(name) hip##name
#else
#include <cuda_runtime_api.h>
#define API(name) cuda##name
#endif
#define WRAP2(name) __wrap_##name
#define WRAP1(name) WRAP2(name)
#define REAL2(name) __real_##name
#define REAL1(name) REAL2(name)
#define WRAP(name) WRAP1(API(name))
#define REAL(name) REAL1(API(name))
namespace pdx::server {
static Traffic totals;
static bool exit_reported = false;
Traffic traffic() { return totals; }
void report_exit_traffic() {
    if (!exit_reported && std::getenv("PDX_REPORT_TRAFFIC")) {
        exit_reported = true;
        std::fprintf(stderr, "PDX_EXIT_TRAFFIC %llu %llu %llu\n",
                     (unsigned long long)totals.allocations, (unsigned long long)totals.allocated_bytes,
                     (unsigned long long)totals.frees);
    }
}
struct ExitReport {
    ~ExitReport() { report_exit_traffic(); }
};
static ExitReport exit_report;
static void copy(size_t bytes, API(MemcpyKind) kind) {
    if (kind == API(MemcpyHostToDevice))
        totals.h2d += bytes;
    if (kind == API(MemcpyDeviceToHost))
        totals.d2h += bytes;
}
extern "C" API(Error_t) REAL(Malloc)(void **, size_t);
extern "C" API(Error_t) WRAP(Malloc)(void **p, size_t n) {
    auto status = REAL(Malloc)(p, n);
    if (status == API(Success)) {
        ++totals.allocations;
        totals.allocated_bytes += n;
    }
    return status;
}
extern "C" API(Error_t) REAL(Free)(void *);
extern "C" API(Error_t) WRAP(Free)(void *p) {
    auto status = REAL(Free)(p);
    if (status == API(Success) && p)
        ++totals.frees;
    return status;
}
extern "C" API(Error_t) REAL(Memcpy)(void *, const void *, size_t, API(MemcpyKind));
extern "C" API(Error_t) WRAP(Memcpy)(void *dst, const void *src, size_t n, API(MemcpyKind) k) {
    auto status = REAL(Memcpy)(dst, src, n, k);
    if (status == API(Success))
        copy(n, k);
    return status;
}
extern "C" API(Error_t) REAL(MemcpyAsync)(void *, const void *, size_t, API(MemcpyKind), API(Stream_t));
extern "C" API(Error_t)
    WRAP(MemcpyAsync)(void *dst, const void *src, size_t n, API(MemcpyKind) k, API(Stream_t) stream) {
    auto status = REAL(MemcpyAsync)(dst, src, n, k, stream);
    if (status == API(Success))
        copy(n, k);
    return status;
}
} // namespace pdx::server
