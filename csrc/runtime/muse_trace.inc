// Optional CLI-only timing. Each event ends a disjoint interval on the
// inference stream. Read events after the step, never after each launch.
struct MuseTrace {
    struct Event {
        pdx::backend::Event handle{};
        const char *name = nullptr;
    };
    std::vector<Event> events;
    int used = 0, pos = 0;
    double sync_ms = 0, yield_ms = 0, ready = 0;
    Clock::time_point start;
    int64_t unix_us = 0;
    explicit MuseTrace(int position) : events(640), pos(position) {
        for (auto &e : events) {
#ifdef PARADOX_BACKEND_HIP
            CU(hipEventCreate(&e.handle));
#else
            CU(cudaEventCreate(&e.handle));
#endif
        }
    }
    ~MuseTrace() {
        for (auto &e : events)
            (void)pdx::backend::event_destroy(e.handle);
    }
    void mark(pdx::backend::Stream s, const char *name) {
        auto &event = events.at(used++);
        event.name = name;
        CU(pdx::backend::event_record(event.handle, s));
    }
    void begin(pdx::backend::Stream s) {
        used = 0;
        sync_ms = yield_ms = ready = 0;
        unix_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        start = Clock::now();
        mark(s, nullptr);
    }
    static double elapsed(Clock::time_point from, Clock::time_point to = Clock::now()) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    }
    float interval(int i) const {
        float dt = 0;
#ifdef PARADOX_BACKEND_HIP
        CU(hipEventElapsedTime(&dt, events[i-1].handle, events[i].handle));
#else
        CU(cudaEventElapsedTime(&dt, events[i-1].handle, events[i].handle));
#endif
        return dt;
    }
    void end(int k, int m, int count, bool paced) {
        auto wait = Clock::now();
        CU(pdx::backend::event_sync(events.at(used-1).handle));
        sync_ms += elapsed(wait);
        double next = elapsed(start);
        std::map<string, double> stage;
        for (int i = 1; i < used; ++i)
            stage[events[i].name] += interval(i);
        std::cout << "{\"trace\":\"step\",\"unix_us\":" << unix_us << ",\"pos\":" << pos
                  << ",\"k\":" << k << ",\"m\":" << m << ",\"count\":" << count
                  << ",\"coexist\":" << int(paced) << ",\"token_ready_ms\":" << ready
                  << ",\"next_ready_ms\":" << next << ",\"sync_ms\":" << sync_ms
                  << ",\"yield_ms\":" << yield_ms << ",\"dispatch_ms\":" << next - sync_ms - yield_ms
                  << ",\"gpu_ms\":{";
        bool first = true;
        for (const auto &[name, ms] : stage) {
            std::cout << (first ? "" : ",") << "\"" << name << "\":" << ms;
            first = false;
        }
        std::cout << "}}\n";
        pos += count;
    }
};
MuseTrace *muse_trace = nullptr;
void muse_mark(const char *name) {
    if (muse_trace)
        muse_trace->mark(stream, name);
}
