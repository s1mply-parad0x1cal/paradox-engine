#pragma once
#include "../common/pdx_descriptors.h"
#include <array>
#include <memory>
#include <vector>

namespace pdx::runtime {
struct Group;
struct Runtime;

namespace muse_audit {
struct Ring {
    uint8_t *key, *value;
    int capacity;
};

struct Rings {
    size_t row_bytes, quant_bytes;
    std::vector<Ring> layers;
};

// Addresses and dimensions are fixed for the lifetime of the loaded Muse image.
struct Device {
    explicit Device(Runtime &r);
    Runtime &r;
    bool enabled;
    int vocab, layers, hidden, capacity, window, audit_rows;
    const int &last;
    const bool &synced;
    bool &paced;
    Cursor *cursor;
    const int *output_map;
    const uint16_t *taps;
    Rings trunk, dflash;

    int prefill(const int *tokens, int n, int pos, bool mtp) const;
    void step(int k, bool hot, MuseVerdict &result) const;
    void root_token(int id) const;
    const float *prefill_logits(int last_row) const;
    void sync_slice(bool prefill, bool yield) const;
};

// Scoped bindings restore previous hooks if a diagnostic unwinds.
class Audit {
    struct State;
    std::unique_ptr<State> state;
public:
    Audit(Runtime &r, bool legacy, bool serial);
    ~Audit();
    void enable(bool enabled);
    void capture(float *raw, float *context, uint16_t *residual);
    void position(int pos, float *scores = nullptr);
};

class Trace {
    struct State;
    std::unique_ptr<State> state;
public:
    Trace(Runtime &r, int position);
    ~Trace();
    void attach(bool enabled, int position);
    void begin();
    struct Timing { int64_t unix_us; double host_ms; float gpu_ms; };
    Timing finish(const char *name);
};

struct ProjectionProbe {
    const char *name;
    const Group *group;
    int inputs, outputs;
};
struct ProjectionBuffers {
    float *input, *output;
    size_t offset;
};
std::array<ProjectionProbe, 4> projections(Runtime &r);
ProjectionBuffers projection_buffers(Runtime &r, const ProjectionProbe &probe, int m);
void project(Runtime &r, const ProjectionProbe &probe, int m, ProjectionBuffers buffers);
} // namespace muse_audit
} // namespace pdx::runtime
