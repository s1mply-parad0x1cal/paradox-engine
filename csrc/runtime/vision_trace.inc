// Included inside pdx::vision. No worker protocol changes: parent and worker
// emit separate records to stderr in the order of their synchronous requests.
struct VisionTrace {
    using Clock = std::chrono::steady_clock;
    static double since(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    bool enabled = std::getenv("PDX_MM_TRACE") != nullptr;
    enum Stage { Linear, KV, Attention, Merger, Upload, Count };
    struct Mark {
#ifdef __HIP_PLATFORM_AMD__
        hipEvent_t a{}, b{};
#else
        cudaEvent_t a{}, b{};
#endif
        Stage stage{};
    };
    std::vector<Mark> pool;
    size_t used = 0;
    double ms[Count]{};
    size_t rows = 0, kv_rows = 0, h2d_bytes = 0;
    double d2h_ms = 0;
    int chunk = 0, tile = 0;
    bool merger = false, kv = false;

    ~VisionTrace() {
        for (auto &m : pool) {
#ifdef __HIP_PLATFORM_AMD__
            if (m.a) (void)hipEventDestroy(m.a);
            if (m.b) (void)hipEventDestroy(m.b);
#else
            if (m.a) (void)cudaEventDestroy(m.a);
            if (m.b) (void)cudaEventDestroy(m.b);
#endif
        }
    }
    void begin(Stage stage, vis_stream_t s) {
        if (!enabled) return;
        if (used == pool.size()) {
            auto &m = pool.emplace_back();
#ifdef __HIP_PLATFORM_AMD__
            vis_check(hipEventCreate(&m.a), "vision trace begin");
            vis_check(hipEventCreate(&m.b), "vision trace end");
#else
            vis_check(cudaEventCreate(&m.a), "vision trace begin");
            vis_check(cudaEventCreate(&m.b), "vision trace end");
#endif
        }
        auto &m = pool[used];
        m.stage = stage;
#ifdef __HIP_PLATFORM_AMD__
        vis_check(hipEventRecord(m.a, s), "vision trace start");
#else
        vis_check(cudaEventRecord(m.a, s), "vision trace start");
#endif
    }
    void end(vis_stream_t s) {
        if (!enabled) return;
#ifdef __HIP_PLATFORM_AMD__
        vis_check(hipEventRecord(pool[used++].b, s), "vision trace stop");
#else
        vis_check(cudaEventRecord(pool[used++].b, s), "vision trace stop");
#endif
    }
    // Drain only after existing stream fences. No sync per kernel.
    void drain() {
        for (size_t i = 0; i < used; ++i) {
            auto &m = pool[i];
            float dt = 0;
#ifdef __HIP_PLATFORM_AMD__
            vis_check(hipEventElapsedTime(&dt, m.a, m.b), "vision trace elapsed");
#else
            vis_check(cudaEventElapsedTime(&dt, m.a, m.b), "vision trace elapsed");
#endif
            ms[m.stage] += dt;
        }
        used = 0;
    }
    void image_start() {
        used = 0;
        merger = kv = false;
        d2h_ms = 0;
        rows = kv_rows = 0;
        std::fill(ms, ms + Upload, 0.);
    }
    void image_end(double resize_ms, double wall_ms, size_t bytes) {
        drain();
        std::fprintf(stderr, "PDX_VIT {\"resize_ms\":%.6f,\"vit_encode_ms\":%.6f,"
                     "\"projection_ms\":%.6f,\"kv_projection_ms\":%.6f,\"attention_ms\":%.6f,"
                     "\"merger_ms\":%.6f,\"d2h_ms\":%.6f,\"d2h_bytes\":%zu,\"premerge_rows\":%zu,"
                     "\"kv_rows\":%zu,\"chunk_rows\":%d,\"kv_tile\":%d}\n",
                     resize_ms, wall_ms - d2h_ms, ms[Linear] + ms[KV], ms[KV], ms[Attention],
                     ms[Merger], d2h_ms, bytes, rows, kv_rows, chunk, tile);
    }
    void upload_end() {
        if (!enabled) return;
        drain();
        std::fprintf(stderr, "PDX_UPLOAD {\"h2d_bytes\":%zu,\"h2d_ms\":%.6f}\n", h2d_bytes, ms[Upload]);
        h2d_bytes = 0;
        ms[Upload] = 0.;
    }
};
