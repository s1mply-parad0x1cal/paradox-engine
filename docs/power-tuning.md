# CUDA Loaded-Idle Residency & Power Tuning Guide

This guide documents Paradox Engine's empirical investigation and qualification of CUDA loaded-idle GPU power states (`GTX 1070 FE` / `sm_61`, NVIDIA driver `580.196.07`, Linux kernel `7.3.7-2-cachyos`) using `Qwen3.5-9B-idp-v2-v0.5.1.pdx` (`5,169,451,008`-byte static GPU arena).

**Key Finding:** On Pascal (`sm_61`) under driver `580.196.07`, a resident `paradox-run --serve --coexist` worker natively decays `P2 -> P5 -> P8` (`139 / 405 MHz`) in `23–50 s` and settles at **`4.894 W`** (measured over an unpolled `180 s` `nvmlDeviceGetTotalEnergyConsumption` quiet window — within `+0.045 W` of an unloaded `no-CUDA` system). No internal runtime overrides or CLI flags are needed or added to `paradox-run`.

---

## 1. 9-Stage Power-State Attribution (`GTX 1070 FE`, `0000:05:00.0`)

Each stage in `tools/cuda_power_stage_probe.cu` held steady for `120 s` across `2` independent runs (`docs/v0.5.1/receipts/p2/stage-attribution.json`):

| Stage | Description | Final `P-State` | Tail-`30 s` Power (Median) | `120 s` Energy Avg (Median) | Clocks (`gr / mem` MHz) | Settle to `P8` |
|---:|---|:---:|---:|---:|---:|---:|
| 1 | No CUDA process (`baseline`) | `P8` | `4.769 W` | `4.848 W` | `139 / 405` | `0.00 s` |
| 2 | `cuInit` + device enum only (`0` ctx) | `P8` | `4.758 W` | `4.829 W` | `139 / 405` | `0.00 s` |
| 3 | Retained CUDA primary context (`0 B`) | `P8` | `4.827 W` | `9.020 W` | `139 / 405` | `~23.06 s` |
| 4 | `5.17 GB` `cudaMalloc` (unpopulated) | `P8` | `4.750 W` | `4.869 W` | `139 / 405` | `0.00 s` |
| 5 | `5.17 GB` populated (`cudaMemset`) | `P8` | `4.798 W` | `8.868 W` | `139 / 405` | `~22.05 s` |
| 6 | Stream + CUDA Graph instantiated | `P8` | `4.777 W` | `8.973 W` | `139 / 405` | `~23.07 s` |
| 7 | Graph kernel exec + sync + idle | `P8` | `4.850 W` | `9.043 W` | `139 / 405` | `~23.06 s` |
| 8 | Resources freed (`ctx` retained) | `P8` | `4.809 W` | `5.484 W` | `139 / 405` | `~6.02 s` |
| 9 | Released CUDA ctx (`cudaDeviceReset`) | `P8` | `4.821 W` | `4.841 W` | `139 / 405` | `0.00 s` |

- **Why earlier `v0.4.1` telemetry reported `44.655 W` loaded idle:** Earlier short `~1 s` telemetry snapshots sampled immediately after GPU initialization/inference caught the driver inside Pascal PowerMizer's `23 s` post-burst `P2` hold before stepping down to `P8`.

---

## 2. Environment-Variable A/B Matrix & Observer-Effect Verification

Fresh `paradox-run --serve --coexist` daemons (`5,178.31 MiB` resident VRAM) were tested after warm prefill + `Hot K=6` decode across both a **`1 Hz` NVML-polled `120 s` window** and a **strictly unpolled `180 s` quiet window** (closing NVML completely during the `180 s` sleep and reading only pre/post hardware `nvmlDeviceGetTotalEnergyConsumption` millijoules; `docs/v0.5.1/receipts/p2/env-ab-results.json`):

| Case | `CUDA_DISABLE_PERF_BOOST` | `CUDA_DROP_TO_IDLE` | Polled `P-State` (`tail30` W) | Unpolled `180 s` Energy Avg (`P-State`) | Post Clocks (`MHz`) | Notes (`580.196.07` Pascal) |
|---|---|---|---|---|---|---|
| **Case A** | Unset | Unset | `P8` (`4.843 W`) | **`4.894 W` (`P8`)** | `139 / 405` | Native `23.07 s` decay (`9.277 W` initial `120 s` avg) |
| **Case B** | `1` | Unset | `P8` (`4.847 W`) | `4.907 W` (`P8`) | `139 / 405` | `41.12 s` hysteresis (`15.402 W` initial `120 s` avg) |
| **Case C** | Unset | `1000` | `P8` (`4.796 W`) | `4.902 W` (`P8`) | `139 / 405` | `41.10 s` hysteresis (`15.458 W` initial `120 s` avg) |
| **Case D** | `1` | `1000` | `P8` (`4.826 W`) | `4.929 W` (`P8`) | `139 / 405` | `41.10 s` hysteresis (`15.658 W` initial `120 s` avg) |
| **Case E** | `1` | `5000` | `P8` (`4.872 W`) | `4.892 W` (`P8`) | `139 / 405` | `41.12 s` hysteresis (`15.702 W` initial `120 s` avg) |

- **Observer-Effect Check:** `1 Hz` NVML polling did **not** block or delay `P8` entry (`4.843 W` polled vs `4.894 W` unpolled in Case A).
- **PowerMizer Hysteresis:** On repeated consecutive bursts, `GTX 1070 FE` natively lengthens its idle decay timer (`24.1 s` after burst 0 -> `48–53 s` after subsequent bursts) before settling reliably at `P8` (`4.89 W`).

---

## 3. 25-Cycle `P8 -> P0` Cold-Wake Torture & Throughput Qualification

Across `25` consecutive wake cycles (`Hot K=6` greedy `T=0`, stochastic `T=0.6`, and cached prefix resume + `GDN` state carry), waking from settled `P8` (`139 / 405 MHz`) vs a back-to-back warm `P2` reference pass (`Qwen3.5-9B`, `32K`):

- **Warm `P2` TTFT (`25/25` cycles):** `343.192 ms` median, `415.610 ms` p95, `416.896 ms` p99.
- **Cold `P8` TTFT (`25/25` cycles pre-wake in `P8`):** `383.569 ms` median, `464.925 ms` p95, `466.876 ms` p99.
- **Matched Per-Cycle `P8 -> P2` Clock-Ramp Overhead (`delta_TTFT`):** `45.995 ms` median (`54.755 ms` p95, `85.634 ms` max). Note: Hardware PLL ramp from `P8` (`139 MHz`) to active compute (`~1898 MHz`) incurs ~`46 ms` hardware clock-ramp latency with **zero** post-init GPU allocations (`alloc=1, free=1`, `malloc_calls=1` on all `26` logged requests per pass), zero CUDA Graph rebuilds, zero reloads, and **`0` greedy/prefix output divergences**.
- **Sustained `bench 4096` & `27/27` Rollbacks (`Case_A` vs `Case_D`):**
  - `Case_A`: `pp512 = 649.30 tok/s`, `pp2048 = 658.42 tok/s`, `K=0 = 31.32 tok/s`, `Hot K=6 = 89.52 tok/s` (`1.528542 J/tok`), `27/27` zero-diff rollbacks, `alloc=1, free=1`.
  - `Case_D` (`CUDA_DISABLE_PERF_BOOST=1 CUDA_DROP_TO_IDLE=1000`): `pp512 = 639.74 tok/s` (`-1.472% <= 2%`), `pp2048 = 647.72 tok/s` (`-1.625% <= 2%`), `K=0 = 31.02 tok/s`, `Hot K=6 = 89.14 tok/s` (`-0.424% <= 1%`, `1.541206 J/tok`), `27/27` zero-diff rollbacks, `alloc=1, free=1`.

---

## 4. Annual Residency Energy & Cost Impact (`$0.22315 / kWh` Reference)

Assuming a 24/7 loaded daemon (`8,760 h/yr` at `$0.22315 / kWh`):

| Power State / Measurement | Power Draw | Annual Energy | Annual Cost |
|---|---:|---:|---:|
| Transient `1 s` post-burst `P2` (`v0.4.1` short-window reading) | `44.655 W` | `391.18 kWh/yr` | `$87.29 / yr` |
| Qualified settled `P8` (`paradox-run`, `> 23–50 s` idle) | **`4.894 W`** | **`42.87 kWh/yr`** | **`$9.57 / yr`** |
| **Savings vs sustained `P2` hold** | **`-39.761 W`** | **`-348.31 kWh/yr`** | **`-$77.72 / yr`** |

---

## 5. Architecture & Driver Guidance

- **Pascal (`sm_61`) on `580.xx` Linux drivers (`GTX 1070 FE`):** Leave `CUDA_DISABLE_PERF_BOOST` and `CUDA_DROP_TO_IDLE` **unset** (`Case A`). Wait `> 25–55 s` after bursts when measuring true idle power; the GPU settles natively to `P8` (`~4.89 W`) even with `5.17 GiB` static arena and CUDA Graphs resident.
- **Ada / Blackwell (`sm_89` / `sm_120`) on `590+` drivers:** On newer driver branches where persistent CUDA contexts or boost heuristics hold higher `P-states` after activity, wrap the daemon invocation externally via `env CUDA_DISABLE_PERF_BOOST=1 CUDA_DROP_TO_IDLE=1000` in your service unit or `llama-swap` configuration (note: `paradox-run` itself intentionally omits driver-override flags to preserve clean process isolation and portability).
