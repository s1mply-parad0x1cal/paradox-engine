#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace pdx {

// Lightweight zero-allocation adaptive speculative depth controller.
// Optimizes committed_output_tokens / elapsed_step_seconds using exact causal
// counterfactual commit counts, online per-depth execution-time EWMAs,
// hysteresis, cooldowns, bounded exploration, and K=0 fallback reassessment.
struct AdaptiveSpecController {
    static constexpr int kMaxDepth = 15;
    static constexpr int kMaxCands = 9;

    std::array<int, kMaxCands> cands{};
    std::array<double, kMaxCands> commit_ewma{};
    std::array<double, kMaxCands> tau_ewma{};
    std::array<double, kMaxCands> realized_tps{};
    std::array<int, kMaxCands> obs_count{};
    std::array<int, kMaxDepth + 1> depth_hist{};

    int num_cands = 1;
    int max_k = 8;
    int cur_idx = 0;
    int next_override_idx = -1;
    bool tau_anchored = false;
    double alpha_ewma = 0.62;
    int total_steps = 0;
    int total_committed = 0;
    int switches = 0;
    int cooldown = 0;
    int k0_streak = 0;
    int zero_accept_streak = 0;
    int full_accept_streak = 0;
    int since_explore = 0;

    static constexpr double prior_ratio(int k) {
        constexpr double table[9] = {1.00, 1.28, 1.53, 1.72, 1.89, 2.08, 2.28, 2.48, 2.68};
        if (k <= 0) return 1.00;
        if (k <= 8) return table[k];
        return 2.68 + 0.22 * double(k - 8);
    }

    void reset(int spec_max_k = 8, int initial_hint = -1) {
        max_k = std::clamp(spec_max_k, 0, kMaxDepth);
        cands.fill(0);
        obs_count.fill(0);
        realized_tps.fill(0.0);
        depth_hist.fill(0);
        num_cands = 0;

        constexpr int base_grid[7] = {0, 1, 2, 3, 4, 6, 8};
        for (int g : base_grid) {
            if (g <= max_k)
                cands[num_cands++] = g;
        }
        if (max_k > 0 && cands[num_cands - 1] != max_k && num_cands < kMaxCands) {
            cands[num_cands++] = max_k;
            std::sort(cands.begin(), cands.begin() + num_cands);
        }

        tau_anchored = false;
        alpha_ewma = 0.62;
        for (int i = 0; i < num_cands; ++i) {
            int k = cands[i];
            tau_ewma[i] = 0.0125 * prior_ratio(k);
            double c = 1.0, pw = 1.0;
            for (int j = 0; j < k; ++j) {
                pw *= alpha_ewma;
                c += pw;
            }
            commit_ewma[i] = c;
        }

        int target_start = (initial_hint >= 0) ? std::min(initial_hint, max_k) : std::min(3, max_k);
        cur_idx = 0;
        for (int i = 0; i < num_cands; ++i) {
            if (cands[i] <= target_start)
                cur_idx = i;
        }
        next_override_idx = -1;
        total_steps = 0;
        total_committed = 0;
        switches = 0;
        cooldown = 0;
        k0_streak = 0;
        zero_accept_streak = 0;
        full_accept_streak = 0;
        since_explore = 0;
    }

    int current_k() const {
        int idx = (next_override_idx >= 0 && next_override_idx < num_cands) ? next_override_idx : cur_idx;
        return cands[idx];
    }

    int settled_k() const { return cands[cur_idx]; }

    int find_cand_idx(int k) const {
        for (int i = 0; i < num_cands; ++i)
            if (cands[i] == k)
                return i;
        return 0;
    }

    double estimate_tps(int idx) const {
        double model_tps = commit_ewma[idx] / std::max(1e-6, tau_ewma[idx]);
        if (idx == cur_idx && obs_count[idx] >= 3)
            return 0.75 * model_tps + 0.25 * realized_tps[idx];
        return model_tps;
    }

    int observe_and_select(int executed_k, int committed_count, double exec_sec) {
        const bool was_probe = (next_override_idx >= 0);
        next_override_idx = -1;

        executed_k = std::clamp(executed_k, 0, kMaxDepth);
        committed_count = std::clamp(committed_count, 1, executed_k + 1);
        depth_hist[executed_k]++;
        total_steps++;
        total_committed += committed_count;
        since_explore++;

        const int exec_idx = find_cand_idx(executed_k);
        if (exec_sec > 1e-6) {
            if (!tau_anchored) {
                double base0 = exec_sec / prior_ratio(executed_k);
                for (int i = 0; i < num_cands; ++i)
                    tau_ewma[i] = base0 * prior_ratio(cands[i]);
                tau_anchored = true;
            } else {
                double prev_tau = tau_ewma[exec_idx];
                tau_ewma[exec_idx] = 0.75 * prev_tau + 0.25 * exec_sec;
                double base0_est = tau_ewma[exec_idx] / prior_ratio(executed_k);
                for (int i = 0; i < num_cands; ++i) {
                    if (obs_count[i] == 0)
                        tau_ewma[i] = 0.85 * tau_ewma[i] + 0.15 * (base0_est * prior_ratio(cands[i]));
                }
            }
            double step_tps = double(committed_count) / exec_sec;
            realized_tps[exec_idx] = (obs_count[exec_idx] == 0) ? step_tps : (0.70 * realized_tps[exec_idx] + 0.30 * step_tps);
        }
        obs_count[exec_idx]++;

        if (executed_k > 0) {
            const int accepted = committed_count - 1;
            const double r_step = (accepted < executed_k)
                                      ? (double(accepted) / double(accepted + 1))
                                      : (double(executed_k) / (double(executed_k) + 0.35));
            alpha_ewma = 0.70 * alpha_ewma + 0.30 * r_step;

            for (int i = 0; i < num_cands; ++i) {
                const int k = cands[i];
                if (k == 0) {
                    commit_ewma[i] = 1.0;
                } else if (k <= executed_k || committed_count <= executed_k) {
                    const double cf = double(std::min(committed_count, k + 1));
                    commit_ewma[i] = 0.68 * commit_ewma[i] + 0.32 * cf;
                } else {
                    double extra = 0.0, pw = 1.0;
                    for (int j = 0; j < k - executed_k; ++j) {
                        pw *= alpha_ewma;
                        extra += pw;
                    }
                    const double cf = double(executed_k + 1) + extra;
                    commit_ewma[i] = 0.68 * commit_ewma[i] + 0.32 * cf;
                }
            }

            if (committed_count == 1) {
                zero_accept_streak++;
                full_accept_streak = 0;
            } else if (committed_count == executed_k + 1) {
                full_accept_streak++;
                zero_accept_streak = 0;
            } else {
                zero_accept_streak = 0;
                full_accept_streak = 0;
            }
        }

        if (num_cands <= 1)
            return 0;

        // 1. Handle K=0 fallback maintenance and periodic reassessment (every 8 K=0 steps).
        if (cur_idx == 0) {
            if (was_probe && executed_k > 0) {
                if (committed_count >= 2) {
                    commit_ewma[1] = std::max(commit_ewma[1], 1.42);
                    cur_idx = 1;
                    cooldown = 2;
                    k0_streak = 0;
                    zero_accept_streak = 0;
                    switches++;
                } else {
                    k0_streak = 0;
                }
                return current_k();
            }
            k0_streak++;
            if (k0_streak >= 8) {
                k0_streak = 0;
                next_override_idx = 1; // Single-step K=1 reassessment probe
            }
            return current_k();
        }

        // 2. Fast downshift on 2 consecutive zero-accept steps at K >= 2: land on K=1 (keeping draft
        //    visibility alive) rather than jumping straight to blind K=0 on short coin-flip streaks.
        if (zero_accept_streak >= 2 && cur_idx > 1) {
            int best_low = 1;
            double best_sc = estimate_tps(1);
            for (int i = 2; i < cur_idx; ++i) {
                double sc = estimate_tps(i);
                if (sc > best_sc * 1.005) {
                    best_sc = sc;
                    best_low = i;
                }
            }
            cur_idx = best_low;
            cooldown = 2;
            zero_accept_streak = 0;
            switches++;
            return current_k();
        }

        // 3. Respect minimum observation count (2) and post-switch cooldown (2).
        if (total_steps < 2)
            return current_k();
        if (cooldown > 0) {
            cooldown--;
            return current_k();
        }

        // 4. Select throughput-maximizing depth with 3.5% hysteresis (tie-broken to smaller K).
        //    Require >=4 observations at K>=1 and >=3 zero-accept streak before entering blind K=0 fallback.
        const bool allow_k0_fallback = (cur_idx == 1 && obs_count[1] >= 4 && zero_accept_streak >= 3);
        int best_idx = allow_k0_fallback ? 0 : 1;
        double best_tps = estimate_tps(best_idx);
        for (int i = best_idx + 1; i < num_cands; ++i) {
            double sc = estimate_tps(i);
            if (sc > best_tps * 1.005) {
                best_tps = sc;
                best_idx = i;
            }
        }
        const double cur_tps = estimate_tps(cur_idx);
        if (best_idx != cur_idx && best_tps > cur_tps * 1.035) {
            int target_idx = (best_idx > cur_idx) ? std::min(best_idx, cur_idx + 2) : best_idx;
            cur_idx = target_idx;
            cooldown = 2;
            k0_streak = 0;
            since_explore = 0;
            switches++;
            return current_k();
        }

        // 5. Occasional bounded +1 tier exploration on saturation or unvisited upper neighbor.
        if (cur_idx > 0 && cur_idx + 1 < num_cands) {
            if (full_accept_streak >= 3 || (since_explore >= 16 && obs_count[cur_idx + 1] == 0)) {
                since_explore = 0;
                full_accept_streak = 0;
                next_override_idx = cur_idx + 1;
            }
        }
        return current_k();
    }
};

} // namespace pdx
