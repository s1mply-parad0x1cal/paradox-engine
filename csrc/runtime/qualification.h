#pragma once

#include "runner_host.h"
#include "../common/pdx_descriptors.h"

namespace pdx::runtime {

// CLI-only entry points. All three drivers use the runner's existing Runtime,
// dispatch table and Prefix. No kernel definitions are included by host TUs.
void qwen9b_depth(Runtime &r, const std::vector<Row> &rows);
void qwen9b_replay(Runtime &r, const std::vector<Row> &rows, int k);
void qwen9b_oracle(Runtime &r, const std::vector<Row> &rows, int depth, const char *path);

Tokens gemma_inputs(const std::vector<Row> &rows, int count);
void gemma_cool_start(const char *sensor, int limit);
void gemma_append(Runtime &r, const Tokens &tokens, int end, int limit = 512);
void gemma_check(Runtime &r, const std::vector<Row> &rows);
void gemma_depth(Runtime &r, const std::vector<Row> &rows);
void gemma_replay(Runtime &r, const std::vector<Row> &rows, int k);
void gemma_calibrate(Runtime &r, const string &path, bool validate);

void muse_trace_run(Runtime &r, int argc, char **argv);
void muse_trace_projections(Runtime &r);
void muse_cache_parity(Runtime &r, int argc, char **argv, bool nested = false);
void muse_cache_isolate(Runtime &r, int argc, char **argv);

namespace qual {
void reset(Runtime &r);
void sync(Runtime &r);
// Transfers enqueue on the runtime stream. Buffers must stay alive until sync.
void read(Runtime &r, void *dst, const void *device_src, size_t bytes);
void write(Runtime &r, void *device_dst, const void *src, size_t bytes);
} // namespace qual

} // namespace pdx::runtime
