#pragma once
#include <cstdint>
namespace pdx::server {
struct Traffic {
    uint64_t allocations = 0, frees = 0, allocated_bytes = 0, h2d = 0, d2h = 0;
};
Traffic traffic();
void report_exit_traffic();
} // namespace pdx::server
