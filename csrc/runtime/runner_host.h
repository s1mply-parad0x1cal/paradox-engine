#pragma once
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef PDX_SERVER
#include "../server/server.h"
#endif

namespace pdx::runtime {

using std::string;
using Clock = std::chrono::steady_clock;

inline void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

#ifdef PDX_SERVER
using pdx::server::quitting;
#else
inline volatile sig_atomic_t quitting = 0;
#endif

inline void check_stop() {
    if (quitting)
        throw std::runtime_error("request interrupted");
}

// Opt-in for correctness replays only. Never pace timed queries here.
inline void panel_cooldown(const char *sensor) {
    if (!sensor)
        return;
    auto deadline = Clock::now() + std::chrono::seconds(60);
    for (int threshold = 88000;; threshold = 70000) {
        check_stop();
        int junction = 0;
        require(bool(std::ifstream(sensor) >> junction) && junction > 0, "missing panel junction sensor");
        require(junction < 100000 && Clock::now() < deadline, "panel junction stop");
        if (junction <= threshold)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// Host code can hold a checkpoint, but only the runner knows how to move
// its state to or from the device. The runtime must outlive each Prefix.
struct Runtime;
using Tokens = std::vector<int>;
struct Row {
    Tokens ids, targets;
};

struct Prefix {
    Runtime &r;
    int position;
    int32_t saved_prev1 = -1;
    int32_t saved_prev2 = -1;
    int32_t saved_last_tok = -1;
    bool saved_df_synced = false;
    bool full_bench_backup = false;
    std::vector<uint8_t> muse_ext_host;
    Prefix(Runtime &runtime, int pos, bool full_backup = false);
    bool can_restore(int current) const;
    void copy(bool save);

  private:
    void copy_muse(bool save);
    void copy_v2(bool save);
};

int chunk(int n, int limit = 512);
void fill(Runtime &r, const Tokens &tokens, int end, bool mtp);
Tokens generate(Runtime &r, const Tokens &prompt, int length, int k, bool hot, bool graphs,
                bool prepared = false, Clock::time_point *first_token = nullptr);
void check_rollback(Runtime &r, const Tokens &tokens, int pos, int max_k = 8, bool prepared = false);
Tokens read_i32_tokens(const string &path, int vocab_size);

} // namespace pdx::runtime
