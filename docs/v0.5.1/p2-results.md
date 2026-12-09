# Gate `V5.1-P2` Results: CUDA Loaded-Idle Residency & Power Qualification (`GTX 1070 FE`)

**Status:** **PASS** (Documentation-First Qualification; Zero Runtime/CLI Override Flags Added)  
**Hardware:** `NVIDIA GeForce GTX 1070` (`0000:05:00.0`, `sm_61`), Driver `580.196.07`, Kernel `7.3.7-2-cachyos`  
**Receipts:** [`stage-attribution.json`](receipts/p2/stage-attribution.json), [`env-ab-results.json`](receipts/p2/env-ab-results.json), [`gate.json`](receipts/p2/gate.json)  
**Documentation:** [`docs/power-tuning.md`](../power-tuning.md)

---

## Summary of Findings
1. **9-Stage Attribution (`stage-attribution.json`, `120 s` x `2` runs/stage):**
   - `Stages 1, 2, 4, 9` (`no_cuda`, `cuInit`, unpopulated `cudaMalloc 5.17 GB`, post-`cudaDeviceReset`) idle in `P8` (`4.75–4.85 W`) immediately (`0.0 s`).
   - `Stages 3, 5, 6, 7` (retained context, populated arena, graph/stream instantiation, kernel execution) decay `P2 -> P5 -> P8` in `~22–23 s` and settle at identical `P8` (`4.78–4.85 W`, `139 / 405 MHz`).
2. **Environment Matrix & Unpolled `180 s` Observer Check (`env-ab-results.json`):**
   - Default **`Case_A` (`Unset / Unset`)** settles natively to **`P8` (`4.843 W` polled / `4.894 W` unpolled `180 s` energy average)** in **`23.07 s`**, proving `1 Hz` NVML polling does not block `P8` entry and resolving `v0.4.1`'s `44.655 W` figure as a `1 s` post-burst `P2` transient.
   - `Cases B–E` (`CUDA_DISABLE_PERF_BOOST` / `CUDA_DROP_TO_IDLE`) all settle at the same `4.892–4.929 W` `P8` floor while holding `P2` longer (`41.10–41.12 s`) under `580.196.07` PowerMizer hysteresis.
   - Because `Case_A` already reaches the `no-CUDA` hardware floor (`4.894 W` vs `4.848 W`), no runtime flags, internal driver overrides, or lifecycle edits to `paradox-run` are needed (`0` C++ edits in `V5.1-P2`).
3. **25-Cycle `P8 -> P0` Cold-Wake Torture & Sustained Regression:**
   - All `25/25` cold bursts woke strictly from `P8` (`139 / 405 MHz`) with **`0` greedy/prefix divergences**, **`alloc=1, free=1`**, and **`malloc_calls == 1`** per request (`383.569 ms` cold `P8` median TTFT vs `343.192 ms` warm `P2` median TTFT -> `45.995 ms` hardware PLL clock-ramp delta).
   - Sustained `bench 4096` + `27/27` rollbacks passed on both `Case_A` (`pp512 = 649.30`, `pp2048 = 658.42`, `Hot K=6 = 89.52 tok/s`, `1.5285 J/tok`) and `Case_D` (`-1.472%` / `-1.625%` prefill, `-0.424%` `Hot K=6`, `27/27` rollbacks).
