#pragma once
#include "../common/encoder_mm_layout.h"
#include "encoder_kernels.cuh"
#include "vision.cuh"
#include <array>
#include <poll.h>

namespace pdx::encoder {
extern "C" const unsigned char encoder_math_begin[], encoder_math_end[];
constexpr unsigned math_bytes = 5778140;
using runtime::require;
using std::string;

// SHA pin covers both the complete execution plan (including scale_dtype)
// and every offset. Never accept another v2 layout by filename or shape.
constexpr char model_sha[] = "3694acc07ae7820961a3eb85fb95d537cf2200789994cb0435e8932116de955f";
constexpr size_t arena_bytes = 360681472, image_bytes = 175042560;
constexpr int max_tokens = 8192, max_items = 32;
using runtime::quitting;

__global__ void vis_scatter_both_bf16_k(float *original, float *hidden, const uint16_t *src_bf16,
                                        int start_idx, int count) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(count) * 512u;
    if (idx < tot) {
        uint32_t u = uint32_t(src_bf16[idx]) << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        size_t dst = size_t(start_idx) * 512u + idx;
        original[dst] = f;
        hidden[dst] = f;
    }
}

struct Pacing {
    struct Disconnected {};
    using Clock = std::chrono::steady_clock;
    Clock::time_point last{};
    int client = -1, budget_ms = 0, yield_us = 0, tile = 512;
    void poll_client() const {
        if (client < 0)
            return;
        pollfd p{client, POLLRDHUP, 0};
        if (quitting || (poll(&p, 1, 0) > 0 && p.revents))
            throw Disconnected{};
    }
    void boundary(backend::Stream stream) {
        if (client < 0)
            return;
        CU(backend::stream_sync(stream));
        poll_client();
        if (budget_ms && Clock::now() - last >= std::chrono::milliseconds(budget_ms)) {
            for (int left = yield_us; left > 0; left -= 1000) {
                usleep(std::min(left, 1000));
                poll_client();
            }
            last = Clock::now();
        }
    }
    int sensor = -1;
    int waits = 0;
    Pacing() {
#ifdef PDX_AMD
        if (const auto *path = std::getenv("PDX_ENCODER_HOTSPOT")) {
            sensor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
            require(sensor >= 0, "missing junction sensor");
        }
#endif
    }
    ~Pacing() {
        if (sensor >= 0)
            close(sensor);
    }
    void check(backend::Stream stream) {
        runtime::check_stop();
        if (sensor < 0)
            return;
        CU(backend::stream_sync(stream));
        for (int tries = 0; tries <= 1200; ++tries) {
            char buffer[32] = {};
            require(!quitting && pread(sensor, buffer, sizeof(buffer) - 1, 0) > 0,
                    "encoder interrupted or sensor lost");
            int hot = std::atoi(buffer);
            require(hot > 0 && hot < 100000, "junction stop");
            if (hot < (tries ? 80000 : 93000))
                return;
            if (!tries)
                ++waits;
            if (client < 0)
                usleep(50000);
            else
                for (int i = 0; i < 50; ++i) {
                    usleep(1000);
                    poll_client();
                }
        }
        throw std::runtime_error("encoder cooldown timeout");
    }
};
struct Layer {
    Matrix q, k, v, o, gate, up, down, ple_gate, ple_out;
    const BF *in, *qn, *kn, *post, *pre_ff, *post_ff, *post_ple, *scalar;
};
struct GraphBucket {
    int cap;
    backend::GraphExec exec{};
    int nodes{};
    ~GraphBucket() {
        if (exec)
            (void)backend::graph_exec_destroy(exec);
    }
};
struct Queue {
    backend::Stream stream{};
    Queue() { CU(backend::stream_create_nonblocking(&stream)); }
    ~Queue() { (void)backend::stream_destroy(stream); }
};

class Engine {
    backend::StaticArena arena{arena_bytes};
    Queue queue;
    backend::Stream stream = queue.stream;
    GraphBucket graphs[3] = {{32}, {64}, {128}};
    Layer layers[24];
    Packed packed{};
    Activation act{};
    unsigned *math;
    float *original, *hidden, *phase, *tmp, *freq, *pooled, *result;
    const BF *final_norm, *projection, *ple_norm;
    Matrix embedding, ple;
    Pacing pacing;
    bool tracing = false;
    int layer = -1;
    int longest = 0;
    const uint16_t *vis_dev_bf16 = nullptr;
    int vis_start = 0;
    int vis_count = 0;
    void tap(const char *name, const void *data, int n, bool bytes = false) {
        if (!tracing)
            return;
        std::vector<char> host(n * (bytes ? 1 : 4));
        CU(backend::memcpy_d2h_async(host.data(), data, host.size(), stream));
        CU(backend::stream_sync(stream));
        if (layer >= 0)
            std::cout << layer << '.';
        std::cout << name << ' ' << n << ' ' << int(bytes) << '\n';
        std::cout.write(host.data(), host.size());
    }
    void tap_rms(const char *name, int t, float *x, const BF *w) {
        if (!tracing)
            return;
        rms<512><<<grid(t), 128, 0, stream>>>(packed.req, x, result, w);
        tap(name, result, t * 512);
    }

    static int grid(int waves) { return (waves + 3) / 4; }
    void rotate_input(int t, Matrix w, const float *x, const char *name = nullptr, int first = 0) {
        rotate<<<grid(t * w.blocks), 128, 0, stream>>>(packed.req, x, w.diag, w.blocks, act, first);
        if (tracing && name) {
            tap((string(name) + "_q8").c_str(), act.q, t * w.blocks * 128, true);
            tap((string(name) + "_scale").c_str(), act.dx, t * w.blocks);
        }
    }
    template <bool Audit = false>
    void linear(int t, Matrix w, float *y, int start = 0, int *audit = nullptr, int first = 0) {
        int n = (w.rows == 12288 ? 512 : w.rows);
        if (t <= 128 && first == 0) {
            // The upper half of tmp is idle in short graphs. Partials
            // use at most 128 * 2048 * 4 floats, also 128 * 512 * 16.
            auto *partials = tmp + 4194304;
            query_project<Audit><<<dim3(n / 32, (t + 31) / 32, w.blocks), 128, 0, stream>>>(
                packed.req, w, act, partials, n, start, audit);
            if (w.blocks == 4)
                query_reduce<4><<<t * n / 128, 128, 0, stream>>>(packed.req, partials, y, n);
            else if (w.blocks == 8)
                query_reduce<8><<<t * n / 128, 128, 0, stream>>>(packed.req, partials, y, n);
            else
                query_reduce<16><<<t * n / 128, 128, 0, stream>>>(packed.req, partials, y, n);
            return;
        }
        // Only serving slices projections. Keep the original K order and
        // absolute token offsets, including the second half of wide inputs.
        int tile = pacing.client >= 0 ? pacing.tile : t;
        for (int i = 0; i < t; i += tile) {
            Activation part{act.q + i * w.blocks * 32, act.dx + i * w.blocks};
            int count = std::min(tile, t - i);
            project<Audit><<<dim3(n / 64, (count + 63) / 64), 128, 0, stream>>>(
                packed.req, w, part, y + i * n, n, start, audit, first + i);
            pacing.boundary(stream);
        }
    }
    void wide(int t, Matrix w, float *x, float *y, const char *name) {
        for (int first = 0; first < t; first += 4096) {
            int count = std::min(t - first, 4096);
            rotate_input(count, w, x + first * w.blocks * 128, name, first);
            linear(count, w, y + first * w.rows, 0, nullptr, first);
        }
    }
    template <int D> void self_attention(int t, const Layer &l) {
        constexpr int kv = 512 / D;
        float *q = phase, *k = q + 4 * D * t, *v = k + t * 512;
        auto r = packed.req;
        rms<512><<<grid(t), 128, 0, stream>>>(r, hidden, tmp, l.in);
        tap("input_norm", tmp, t * 512);
        rotate_input(t, l.q, tmp, "q");
        linear(t, l.q, q);
        linear(t, l.k, k);
        linear(t, l.v, v);
        tap("q", q, t * 4 * D);
        tap("k", k, t * 512);
        tap("v", v, t * 512);
        if (tracing) {
            rms<D><<<grid(4 * t), 128, 0, stream>>>(r, q, tmp, l.qn, 4);
            tap("qn", tmp, t * 4 * D);
            rms<D><<<grid(kv * t), 128, 0, stream>>>(r, k, tmp, l.kn, kv);
            tap("kn", tmp, t * 512);
        }
        const float *f = freq + (D == 512 ? 128 : 0);
        rms<D, true><<<grid(4 * t), 128, 0, stream>>>(r, q, q, l.qn, 4, packed.position, f);
        rms<D, true><<<grid(kv * t), 128, 0, stream>>>(r, k, k, l.kn, kv, packed.position, f);
        rms<D><<<grid(kv * t), 128, 0, stream>>>(r, v, v, nullptr, kv);
        tap("qrope", q, t * 4 * D);
        tap("krope", k, t * 512);
        tap("vn", v, t * 512);
        // A local tile spans at most 512 + 32 + 512 keys. Each sweep
        // materializes four score rows per token in the 32 MiB FP32 tile.
        int stride = std::min(longest ? longest : t, D == 512 ? 8192 : 1056);
        int chunk = std::min((2097152 / stride) & ~31, t > 2048 ? (D == 512 ? 256 : 1024) : 2048);
        if (pacing.client >= 0)
            chunk = std::min(chunk, D == 512 ? 64 : 256);
        for (int first = 0; first < t; first += chunk) {
            if (t > 2048)
                pacing.check(stream);
            int count = std::min(t - first, chunk), tiles = (count + 31) / 32;
            Sweep s{packed, q, tmp, k, v, first, count, stride, math};
            if (t <= 128)
                query_attention<D, false><<<dim3((stride + 15) / 16, (t + 15) / 16, 4), 64, 0, stream>>>(s);
            else
                product<D, false><<<dim3((stride + 63) / 64, tiles, 4), 128, 0, stream>>>(s);
            tap("scores", tmp, 4 * 13 * 13);
            softmax<D><<<grid(4 * count), 128, 0, stream>>>(s);
            tap("prob", tmp, 4 * 13 * 13);
            if (t <= 128)
                query_attention<D, true><<<dim3(D / 16, (t + 15) / 16, 4), 64, 0, stream>>>(s);
            else
                product<D, true><<<dim3(D / 64, tiles, 4), 128, 0, stream>>>(s);
            pacing.boundary(stream);
        }
        tap("attention", q, t * 4 * D);
        wide(t, l.o, q, tmp, "o");
        tap("o", tmp, t * 512);
        tap_rms("post_attn", t, tmp, l.post);
        rms<512><<<grid(t), 128, 0, stream>>>(r, tmp, hidden, l.post, 1, nullptr, nullptr, true);
        tap("residual_attn", hidden, t * 512);
    }
    void forward(int t) {
        auto r = packed.req;
        lookup<<<grid(4 * t), 128, 0, stream>>>(packed, embedding, original, hidden);
        if (vis_dev_bf16 != nullptr && vis_count > 0) {
            size_t tot = size_t(vis_count) * 512u;
            vis_scatter_both_bf16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                original, hidden, vis_dev_bf16, vis_start, vis_count);
        }
        tap("lookup", hidden, t * 512);
        for (int i = 0; i < 24; ++i) {
            layer = i;
            auto &l = layers[i];
            if (i % 6 == 5)
                self_attention<512>(t, l);
            else
                self_attention<256>(t, l);

            rms<512><<<grid(t), 128, 0, stream>>>(r, hidden, tmp, l.pre_ff);
            tap("ff_norm", tmp, t * 512);
            rotate_input(t, l.gate, tmp, "gate");
            // tmp is dead until down. The contiguous phase + tmp interval
            // is exactly 2 x 8192 x 2048 FP32 values.
            float *up = phase + t * 2048;
            linear(t, l.gate, phase);
            linear(t, l.up, up);
            tap("gate", phase, t * 2048);
            tap("up", up, t * 2048);
            modulate<<<t * 8, 256, 0, stream>>>(r, phase, up, 2048, tracing ? tmp : nullptr, math);
            tap("ff_gelu", tmp, t * 2048);
            tap("ff_product", phase, t * 2048);
            wide(t, l.down, phase, tmp, "down");
            tap("down", tmp, t * 512);
            tap_rms("post_ff", t, tmp, l.post_ff);
            rms<512><<<grid(t), 128, 0, stream>>>(r, tmp, hidden, l.post_ff, 1, nullptr, nullptr, true);
            tap("residual_ff", hidden, t * 512);

            rotate_input(t, ple, original, "ple");
            linear(t, ple, phase, i * 512);
            tap("ple", phase, t * 512);
            rms<512><<<grid(t), 128, 0, stream>>>(r, phase, phase, ple_norm, 1, nullptr, nullptr, false, nullptr,
                                                  0.044194173824f);
            tap("ple_norm", phase, t * 512);
            rotate_input(t, l.ple_gate, hidden, "ple_gate");
            linear(t, l.ple_gate, tmp);
            tap("ple_gate", tmp, t * 512);
            modulate<<<t * 2, 256, 0, stream>>>(r, tmp, phase, 512, tracing ? result : nullptr, math);
            tap("ple_gelu", result, t * 512);
            tap("ple_product", tmp, t * 512);
            rotate_input(t, l.ple_out, tmp, "ple_out");
            linear(t, l.ple_out, phase);
            tap("ple_out", phase, t * 512);
            tap_rms("post_ple", t, phase, l.post_ple);
            rms<512>
                <<<grid(t), 128, 0, stream>>>(r, phase, hidden, l.post_ple, 1, nullptr, nullptr, true, l.scalar);
            tap("hidden", hidden, t * 512);
        }
        layer = -1;
        rms<512><<<grid(t), 128, 0, stream>>>(r, hidden, tmp, final_norm);
        tap("final_norm", tmp, t * 512);
        output_projection<<<dim3(48, (t + 15) / 16), 256, 0, stream>>>(r, tmp, projection, phase);
        tap("projection", phase, t * 768);
        pool<<<dim3(6, max_items), 128, 0, stream>>>(packed, phase, pooled);
        tap("pooled", pooled, 768);
        normalize<<<grid(max_items), 128, 0, stream>>>(r, pooled, result);
    }

  public:
    explicit Engine(const MappedPdxImage &img) {
        const auto &m = img.meta;
        require(m.sha256 == model_sha && m.file_bytes == image_bytes && m.arena_bytes == arena_bytes &&
                    m.hybrid_state.empty() && m.scratchpad.size() == 16 && !m.use_replay,
                "wrong encoder topology");
        arena.load(img, true);
        auto scratch = [&](int i) { return arena.base + m.scratchpad.at(i).offset; };
        // Pair adjacent eight-MiB storage slices for FP32 original and hidden.
        // Q/K/V occupy up to 96 MiB. The residual tile borrows 16 of 32 MiB.
        original = reinterpret_cast<float *>(scratch(0));
        hidden = reinterpret_cast<float *>(scratch(2));
        phase = reinterpret_cast<float *>(scratch(4));
        tmp = reinterpret_cast<float *>(scratch(5));
        require(scratch(0) + 32 * 1024 * 1024 == scratch(4) && scratch(4) + 96 * 1024 * 1024 == scratch(5) &&
                    scratch(5) + 32 * 1024 * 1024 == scratch(6),
                "noncontiguous encoder workspace");
        act = {reinterpret_cast<int *>(scratch(6)), reinterpret_cast<float *>(scratch(7))};
        // Wide projections consume at most 4096 rows of 2048 Q8 codes.
        // Use the second half of that 16 MiB tile for scalar ULP intervals.
        math = reinterpret_cast<unsigned *>(scratch(6) + 8388608);
        static_assert(math_bytes <= 8388608);
        std::vector<unsigned char> lut(math_bytes);
        uLongf size = math_bytes;
        require(uncompress(lut.data(), &size, encoder_math_begin, encoder_math_end - encoder_math_begin) == Z_OK &&
                    size == math_bytes,
                "encoder math table");
        CU(backend::memcpy_h2d_async(math, lut.data(), math_bytes, stream));
        freq = reinterpret_cast<float *>(scratch(8));
        packed = {reinterpret_cast<Request *>(scratch(15)), reinterpret_cast<int *>(scratch(9)),
                  reinterpret_cast<int *>(scratch(10)), reinterpret_cast<int *>(scratch(11)),
                  reinterpret_cast<int *>(scratch(12))};
        pooled = reinterpret_cast<float *>(scratch(13));
        result = reinterpret_cast<float *>(scratch(14));

        std::map<string, TensorDesc> entries;
        for (const auto &e : m.tensors)
            entries.emplace(e.name, e);
        auto bf = [&](const string &name) {
            const auto &e = entries.at(name);
            require(e.kind == "BF16", "invalid encoder BF16 tensor");
            return reinterpret_cast<const BF *>(arena.base + e.offset);
        };
        auto matrix = [&](const string &name) {
            const auto &e = entries.at(name + ".weight");
            const auto &d = entries.at("@transform/" + e.group);
            require(e.kind == "quant" && e.rate == (name == "embed_tokens" ? 24 : 16) && d.kind == "transform" &&
                        e.k == d.n,
                    "invalid encoder matrix");
            return Matrix{reinterpret_cast<const uint32_t *>(arena.base + e.offset),
                          reinterpret_cast<const BF *>(arena.base + e.scales),
                          reinterpret_cast<const float *>(arena.base + d.offset), e.n, e.k / 128};
        };
        embedding = matrix("embed_tokens");
        ple = matrix("ple.per_layer_model_projection");
        ple_norm = bf("ple.per_layer_projection_norm.weight");
        final_norm = bf("norm.weight");
        projection = bf("embedding_projection.weight");
        for (int i = 0; i < 24; ++i) {
            string p = "layers." + std::to_string(i) + ".";
            layers[i] = {matrix(p + "self_attn.q_proj"),
                         matrix(p + "self_attn.k_proj"),
                         matrix(p + "self_attn.v_proj"),
                         matrix(p + "self_attn.o_proj"),
                         matrix(p + "mlp.gate_proj"),
                         matrix(p + "mlp.up_proj"),
                         matrix(p + "mlp.down_proj"),
                         matrix(p + "ple_block.per_layer_input_gate"),
                         matrix(p + "ple_block.per_layer_projection"),
                         bf(p + "input_layernorm.weight"),
                         bf(p + "self_attn.q_norm.weight"),
                         bf(p + "self_attn.k_norm.weight"),
                         bf(p + "post_attention_layernorm.weight"),
                         bf(p + "pre_feedforward_layernorm.weight"),
                         bf(p + "post_feedforward_layernorm.weight"),
                         bf(p + "ple_block.post_per_layer_input_norm.weight"),
                         bf(p + "layer_scalar")};
        }
        static constexpr float f[] = {
#include "encoder_rope.inc"
        };
        static_assert(sizeof(f) == 384 * 4);
        CU(backend::memcpy_h2d_async(freq, f, sizeof(f), stream));
        CU(backend::stream_sync(stream));
        for (auto &g : graphs) {
            backend::Graph captured{};
            CU(backend::graph_begin_capture(stream));
            forward(g.cap);
            CU(backend::graph_end_capture(stream, &captured));
            g.nodes = backend::graph_kernel_node_count(captured);
            auto rc = backend::graph_instantiate(&g.exec, captured);
            CU(backend::graph_destroy(captured));
            CU(rc);
        }
    }
    int graph_nodes() const { return graphs[0].nodes; }
    int cooldowns() const { return pacing.waits; }
    backend::Stream encoder_stream() const { return stream; }
    float *encoder_tmp() const { return tmp; }
#ifdef PDX_SERVER
    bool serve_batch(const server::EmbeddingRequest &r, const server::Options &opts, vision::VisionEngine *ve = nullptr) {
        pacing.client = r.fd;
        pacing.tile = opts.prefill_chunk ? opts.prefill_chunk : 512;
        pacing.budget_ms = opts.coexist ? opts.yield_budget_ms : 0;
        pacing.yield_us = opts.coexist_yield_us ? opts.coexist_yield_us : 100;
        pacing.last = Pacing::Clock::now();
        try {
            pacing.poll_client();
            if (r.image_count == 0 || r.images == nullptr) {
                embed({r.tokens, r.count, r.width}, r.ids, r.splits, r.output);
                pacing.poll_client();
                return true;
            }
            require(ve != nullptr && ve->is_active(), "vision sidecar not loaded");
            uint16_t *d_vis = ve->has_local_arena()
                                  ? reinterpret_cast<uint16_t *>(ve->scratch_ptr())
                                  : reinterpret_cast<uint16_t *>(tmp);
            size_t d_vis_cap_bytes = ve->has_local_arena() ? ve->scratch_bytes() : (32ull << 20);
            auto vit_t0 = std::chrono::steady_clock::now();
            int tot_vis = 0, enc_imgs = 0;
            for (int item = 0; item < r.count; ++item) {
                int i_beg = r.splits[item];
                int i_end = r.splits[item + 1];
                int n_tok = i_end - i_beg;
                int local_splits[2]{0, n_tok};
                int img_lo = r.item_image_offsets ? r.item_image_offsets[item] : 0;
                int img_hi = r.item_image_offsets ? r.item_image_offsets[item + 1] : 0;
                if (img_lo < img_hi) {
                    const auto &im = r.images[img_lo];
                    pdx::image::RgbImage rgb{};
                    rgb.width = im.raw_width;
                    rgb.height = im.raw_height;
                    rgb.rgb.assign(im.rgb_data, im.rgb_data + im.rgb_bytes);
                    int n_out = 0, gh = 0, gw = 0;
                    auto bf16 = ve->encode_rgb_bf16(rgb, n_out, &gh, &gw);
                    require(n_out == im.n_tokens, "encoder vision token count mismatch");
                    require(bf16.size() * sizeof(uint16_t) <= d_vis_cap_bytes, "vision-embed stage overflow");
                    const int local_span_start = im.span_start - i_beg;
                    pdx::encoder_mm::validate_encoder_image_span(r.ids + i_beg, 0, n_tok, local_span_start, n_out);
                    CU(backend::memcpy_h2d_async(d_vis, bf16.data(), bf16.size() * sizeof(uint16_t), stream));
                    embed_multimodal({n_tok, 1, r.width}, r.ids + i_beg, local_splits, d_vis, local_span_start,
                                     n_out, r.output + size_t(item) * size_t(r.width));
                    tot_vis += n_out;
                    ++enc_imgs;
                } else {
                    embed_multimodal({n_tok, 1, r.width}, r.ids + i_beg, local_splits, nullptr, 0, 0,
                                     r.output + size_t(item) * size_t(r.width));
                }
                pacing.poll_client();
            }
            if (r.mm_stats) {
                r.mm_stats->visual_tokens = tot_vis;
                r.mm_stats->images_encoded = enc_imgs;
                r.mm_stats->vit_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vit_t0).count();
            }
            return true;
        } catch (const Pacing::Disconnected &) {
            CU(backend::stream_sync(stream));
            return false;
        }
    }
#endif
    void embed(const Request &r, const int *ids, const int *splits, float *out, bool trace = false) {
        runtime::check_stop();
        require(!trace || (r.tokens == 13 && r.batch == 1 && r.width == 768), "trace requires 13 tokens");
        tracing = trace;
        require(r.tokens >= 1 && r.tokens <= max_tokens && r.batch >= 1 && r.batch <= max_items &&
                    (r.width == 768 || r.width == 512 || r.width == 256 || r.width == 128),
                "invalid encoder shape");
        require(!splits[0] && splits[r.batch] == r.tokens, "invalid encoder offsets");
        for (int j = 0; j < r.batch; ++j)
            require(splits[j] < splits[j + 1], "empty encoder item");
        longest = 0;
        for (int j = 0; j < r.batch; ++j)
            longest = std::max(longest, splits[j + 1] - splits[j]);
        for (int j = 0; j < r.tokens; ++j)
            require(unsigned(ids[j]) < 262144u, "invalid encoder token");
        auto before = server::traffic();
        CU(backend::memcpy_h2d_async(packed.req, &r, sizeof(r), stream));
        CU(backend::memcpy_h2d_async(packed.ids, ids, r.tokens * 4, stream));
        CU(backend::memcpy_h2d_async(packed.splits, splits, (r.batch + 1) * 4, stream));
        if (r.tokens > 128 || trace)
            forward(r.tokens);
        else {
            for (auto &g : graphs)
                if (r.tokens <= g.cap) {
                    CU(backend::graph_launch(g.exec, stream));
                    break;
                }
        }
#ifdef PDX_AMD
        // A single pageable D2H above 64 KiB grew the client's DRM VRAM
        // at 22 x 768. Keep each read below the transition (two at most).
        constexpr int chunk = 16 * 768;
        for (int i = 0; i < r.batch * r.width; i += chunk) {
            int count = std::min(chunk, r.batch * r.width - i);
            CU(backend::memcpy_d2h_async(out + i, result + i, count * sizeof(float), stream));
        }
#else
        CU(backend::memcpy_d2h_async(out, result, r.batch * r.width * 4, stream));
#endif
        CU(backend::stream_sync(stream));
        if (trace)
            return;
        auto after = server::traffic();
        require(before.allocations >= 1 && after.allocations == before.allocations && !after.frees &&
                    after.h2d - before.h2d == sizeof(r) + 4 * (r.tokens + r.batch + 1) &&
                    after.d2h - before.d2h == size_t(4 * r.batch * r.width),
                "encoder traffic violation");
    }

    void embed_multimodal(const Request &r, const int *ids, const int *splits, const uint16_t *d_vis,
                          int v_start, int v_count, float *out) {
        runtime::check_stop();
        tracing = false;
        require(r.tokens >= 1 && r.tokens <= max_tokens && r.batch >= 1 && r.batch <= max_items &&
                    (r.width == 768 || r.width == 512 || r.width == 256 || r.width == 128),
                "invalid encoder shape");
        require(!splits[0] && splits[r.batch] == r.tokens, "invalid encoder offsets");
        longest = 0;
        for (int j = 0; j < r.batch; ++j) {
            require(splits[j] < splits[j + 1], "empty encoder item");
            longest = std::max(longest, splits[j + 1] - splits[j]);
        }
        for (int j = 0; j < r.tokens; ++j)
            require(unsigned(ids[j]) < 262144u, "invalid encoder token");
        if (d_vis != nullptr && v_count > 0) {
            require(r.batch == 1, "embed_multimodal requires batch == 1");
            pdx::encoder_mm::validate_encoder_image_span(ids, 0, r.tokens, v_start, v_count);
        }
        CU(backend::memcpy_h2d_async(packed.req, &r, sizeof(r), stream));
        CU(backend::memcpy_h2d_async(packed.ids, ids, r.tokens * 4, stream));
        CU(backend::memcpy_h2d_async(packed.splits, splits, (r.batch + 1) * 4, stream));
        vis_dev_bf16 = d_vis;
        vis_start = v_start;
        vis_count = v_count;
        forward(r.tokens);
        vis_dev_bf16 = nullptr;
        vis_start = 0;
        vis_count = 0;
#ifdef PDX_AMD
        constexpr int chunk = 16 * 768;
        for (int i = 0; i < r.batch * r.width; i += chunk) {
            int count = std::min(chunk, r.batch * r.width - i);
            CU(backend::memcpy_d2h_async(out + i, result + i, count * sizeof(float), stream));
        }
#else
        CU(backend::memcpy_d2h_async(out, result, r.batch * r.width * 4, stream));
#endif
        CU(backend::stream_sync(stream));
    }

    // Qualification only. Raw operators use the same BF16 epilogue with
    // optional integer-dot taps and never execute in the serving path.
    void probe(int j, int t) {
        Matrix ops[] = {layers[0].q, layers[0].o, layers[5].o, layers[0].down};
        require(j >= 0 && j < 4 && t >= 1 && t <= 513, "invalid operator fixture");
        Matrix w = ops[j];
        Request r{t, 1, 768};
        int b = w.blocks;
        std::vector<float> x(128 * t * b);
        require(bool(std::cin.read(reinterpret_cast<char *>(x.data()), x.size() * 4)), "truncated operator");
        CU(backend::memcpy_h2d_async(packed.req, &r, sizeof(r), stream));
        CU(backend::memcpy_h2d_async(phase, x.data(), x.size() * 4, stream));
        rotate_input(t, w, phase);
        int *audit = reinterpret_cast<int *>(tmp);
        linear<true>(t, w, phase, 0, audit);
        auto send = [&](void *src, size_t bytes) {
            std::vector<char> host(bytes);
            CU(backend::memcpy_d2h_async(host.data(), src, bytes, stream));
            CU(backend::stream_sync(stream));
            std::cout.write(host.data(), bytes);
        };
        send(act.q, 128 * b * t);
        send(act.dx, 4 * b * t);
        send(audit, 4 * 32 * b * t);
        send(phase, 4 * t * w.rows);
        std::cout.flush();
    }
};

// Standalone packed-ID transport for offline verification. Little-endian
// int32 T,B,d, B+1 cumulative lengths, T ids -> B*d floats. EOF shuts down.
inline int run(int argc, char **argv) {
    const char *cli_vision = nullptr;
    const char *cli_vision_device = "same";
    int req_dev = -1;
    bool allow_dev_mismatch = false;
    std::vector<char *> pos_args;
    pos_args.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        string a(argv[i]);
        if (a == "--embed") {
            pos_args.push_back(argv[i]);
        } else if (a == "--vision") {
            require(i + 1 < argc, "--vision requires path");
            cli_vision = argv[++i];
        } else if (a == "--vision-device") {
            require(i + 1 < argc, "--vision-device requires device");
            cli_vision_device = argv[++i];
        } else if (a == "--device") {
            require(i + 1 < argc, "--device requires selector");
            req_dev = backend::resolve_device_selector(argv[++i]);
        } else if (a == "--allow-pdxv-dev-mismatch") {
            allow_dev_mismatch = true;
        } else {
            pos_args.push_back(argv[i]);
        }
    }
    if (cli_vision != nullptr) {
        int pargc = int(pos_args.size());
        char **pargv = pos_args.data();
        require(pargc >= 5, "usage: paradox-run --embed IMAGE.pdx --vision VIS.pdxv (vit-dump|vision-embed) ...");
        DeviceInventory inv;
        runtime::validate_preflight(nullptr, nullptr, inv, false, req_dev);
        require(inv.free_vram_bytes >= arena_bytes, "insufficient VRAM");
        MappedPdxImage image(pargv[2], model_sha);
        size_t exp_allocs = 1;
        {
            Engine engine(image);
            vision::VisionEngine ve{};
            ve.init(cli_vision, cli_vision_device, model_sha, allow_dev_mismatch, engine.encoder_stream(), argv[0],
                    inv.pci_bdf);
            if (ve.has_local_arena())
                exp_allocs = 2;
            string sub = pargv[3];
            if (sub == "vit-dump") {
                require(pargc == 6, "vit-dump IMAGE_SPEC OUT_BF16.bin");
                auto img = runtime::load_image_or_raw(pargv[4]);
                int n_out = 0, gh = 0, gw = 0;
                auto bf16 = ve.encode_rgb_bf16(img, n_out, &gh, &gw);
                std::ofstream out(pargv[5], std::ios::binary | std::ios::trunc);
                require(bool(out), "cannot open vit-dump output");
                int32_t hdr[4]{n_out, gh, gw, 512};
                out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
                out.write(reinterpret_cast<const char *>(bf16.data()), bf16.size() * sizeof(uint16_t));
                require(bool(out), "failed writing vit-dump output");
                std::cout << "{\"n_out\":" << n_out << ",\"grid_h\":" << gh << ",\"grid_w\":" << gw
                          << ",\"d_model\":512}\n";
            } else if (sub == "vision-embed") {
                require(pargc == 6, "vision-embed BATCH.bin OUT_EMB.f32");
                std::ifstream in(pargv[4], std::ios::binary);
                require(bool(in), "cannot open BATCH.bin");
                int32_t count = 0, width = 0;
                in.read(reinterpret_cast<char *>(&count), 4);
                in.read(reinterpret_cast<char *>(&width), 4);
                require(bool(in) && count >= 1 && (width == 768 || width == 512 || width == 256 || width == 128),
                        "invalid BATCH.bin header");
                std::vector<float> all_out(size_t(count) * size_t(width));
                uint16_t *d_vis = ve.has_local_arena()
                                      ? reinterpret_cast<uint16_t *>(ve.scratch_ptr())
                                      : reinterpret_cast<uint16_t *>(engine.encoder_tmp());
                size_t d_vis_cap_bytes = ve.has_local_arena() ? ve.scratch_bytes() : (32ull << 20);
                for (int i = 0; i < count; ++i) {
                    int32_t hdr[5]{}; // n_tokens, has_image, span_start, span_count, img_spec_len
                    in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
                    require(bool(in) && hdr[0] >= 1 && hdr[0] <= max_tokens, "invalid BATCH.bin item");
                    std::vector<int> ids(hdr[0]);
                    in.read(reinterpret_cast<char *>(ids.data()), size_t(hdr[0]) * 4);
                    string img_spec(size_t(std::max(0, hdr[4])), '\0');
                    if (hdr[4] > 0)
                        in.read(img_spec.data(), hdr[4]);
                    require(bool(in), "truncated BATCH.bin item");
                    int splits[2]{0, hdr[0]};
                    Request req{hdr[0], 1, width};
                    if (hdr[1]) {
                        int n_out = 0;
                        std::vector<uint16_t> bf16;
                        if (img_spec.rfind("bf16:", 0) == 0) {
                            size_t p1 = img_spec.find(':', 5);
                            size_t p2 = (p1 != string::npos) ? img_spec.find(':', p1 + 1) : string::npos;
                            size_t p3 = (p2 != string::npos) ? img_spec.find(':', p2 + 1) : string::npos;
                            require(p1 != string::npos && p2 != string::npos && p3 != string::npos,
                                    "invalid bf16:N:GH:GW:PATH spec");
                            n_out = std::stoi(img_spec.substr(5, p1 - 5));
                            string path = img_spec.substr(p3 + 1);
                            bf16.resize(size_t(n_out) * 512u);
                            std::ifstream bin(path, std::ios::binary);
                            require(bool(bin.read(reinterpret_cast<char *>(bf16.data()),
                                                 bf16.size() * sizeof(uint16_t))),
                                    "read bf16 spec");
                        } else {
                            auto img = runtime::load_image_or_raw(img_spec);
                            int gh = 0, gw = 0;
                            bf16 = ve.encode_rgb_bf16(img, n_out, &gh, &gw);
                        }
                        require(hdr[3] == 0 || hdr[3] == n_out, "vision span count mismatch");
                        pdx::encoder_mm::validate_encoder_image_span(ids.data(), 0, hdr[0], hdr[2], n_out);
                        require(bf16.size() * sizeof(uint16_t) <= d_vis_cap_bytes, "vision-embed stage overflow");
                        CU(backend::memcpy_h2d_async(d_vis, bf16.data(), bf16.size() * sizeof(uint16_t), engine.encoder_stream()));
                        engine.embed_multimodal(req, ids.data(), splits, d_vis, hdr[2], n_out,
                                                all_out.data() + size_t(i) * size_t(width));
                    } else {
                        engine.embed_multimodal(req, ids.data(), splits, nullptr, 0, 0,
                                                all_out.data() + size_t(i) * size_t(width));
                    }
                }
                std::ofstream out(pargv[5], std::ios::binary | std::ios::trunc);
                require(bool(out), "cannot open OUT_EMB.f32");
                out.write(reinterpret_cast<const char *>(all_out.data()), all_out.size() * sizeof(float));
                require(bool(out), "failed writing OUT_EMB.f32");
                std::cout << "{\"count\":" << count << ",\"width\":" << width << "}\n";
            } else {
                require(false, "unknown --embed --vision subcommand");
            }
            ve.reset();
        }
        auto v = server::traffic();
        require(v.allocations == exp_allocs && v.frees == exp_allocs, "invalid encoder vision allocations");
        std::cerr << "ENCODER_EXIT " << v.allocations << " " << v.frees << " " << v.allocated_bytes << " " << v.h2d
                  << " " << v.d2h << "\n";
        return 0;
    }
    bool probe = argc == 4 && string(argv[3]) == "--operators";
    bool trace = argc == 4 && string(argv[3]) == "--trace";
    require(argc == 3 || probe || trace, "usage: paradox-run --embed IMAGE.pdx [--operators|--trace]");
    std::signal(SIGPIPE, SIG_IGN);
    DeviceInventory inv;
    runtime::validate_preflight(nullptr, nullptr, inv, false);
    require(inv.free_vram_bytes >= arena_bytes, "insufficient VRAM");
    MappedPdxImage image(argv[2], model_sha);
    {
        Engine engine(image);
        std::cerr << "ENCODER_READY " << engine.graph_nodes() << "\n" << std::flush;
        int ids[max_tokens], splits[max_items + 1];
        float out[max_items * 768];
        Request r;
        while (!quitting && std::cin.read(reinterpret_cast<char *>(&r), sizeof(r))) {
            if (probe) {
                engine.probe(r.batch, r.tokens);
                continue;
            }
            require(r.batch >= 1 && r.batch <= max_items && r.tokens >= 1 && r.tokens <= max_tokens,
                    "invalid encoder request");
            require(bool(std::cin.read(reinterpret_cast<char *>(splits), 4 * (r.batch + 1))) &&
                        bool(std::cin.read(reinterpret_cast<char *>(ids), 4 * r.tokens)),
                    "truncated encoder input");
            engine.embed(r, ids, splits, out, trace);
            if (trace)
                std::cout << "result 768 0\n";
            std::cout.write(reinterpret_cast<char *>(out), 4 * r.batch * r.width).flush();
            if (!std::cout)
                break;
        }
        std::cerr << "ENCODER_COOLDOWNS " << engine.cooldowns() << "\n";
        require(quitting || !std::cout || (std::cin.eof() && !std::cin.gcount()), "truncated encoder header");
    }
    auto v = server::traffic();
    require(v.allocations == 1 && v.frees == 1 && v.allocated_bytes == arena_bytes, "invalid encoder allocations");
    std::cerr << "ENCODER_EXIT " << v.allocations << " " << v.frees << " " << v.allocated_bytes << " " << v.h2d
              << " " << v.d2h << "\n";
    return 0;
}
} // namespace pdx::encoder
