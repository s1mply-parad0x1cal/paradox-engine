# Paradox-Inference `v0.8.0` — `Gate V8-P2` Runtime Qualification Results

**Verdict:** `GATE_V8_P2_PASS` (`9 / 9` checks passed, `optimal_k = 4`)
**Artifact:** `artifacts/Muse-Glimmer-30B-idp-v2-v0.8.pdx`
- `sha256`: `ba2abb25967510b23706a6ec4dfbe7933210f3965b6fd45c2bb6cb3e5818e700`
- `file_bytes`: `12,947,632,128` B (`12.0584 GiB`)
- `64K` static `arena_bytes`: `13,522,272,256` B (`12.5936 GiB <= 12.60 GiB`)

---

## 1. 10-Target ISA & Zero-Spill Compile Matrix (`receipts/p2/compile-matrix.json`)
- **Result:** `10 / 10` targets passed (`0` spills, `0` unmasked CUDA warp collectives, `0` forbidden `DT_NEEDED`, `0` embedded host paths).
  - **CUDA (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120`):** `335` kernels each, `max_regs = 224..250`, `spills_total = 0`, `unmasked_warp_ops = 0`.
  - **HIP Wave32 (`gfx1030`, `gfx1031`, `gfx1100`, `gfx1101`, `gfx1201`):** `507` kernels each, `non_wave32_kernels = 0`, `max_vgpr = 143..147`, `max_sgpr = 83..85`, `spills_total = 0`.

## 2. `v0.7.0` 5-Model Non-Regression (`receipts/p2/nonreg-v07.json`)
- **Result:** `5 / 5` models passed on `AMD Radeon RX 6900 XT (gfx1030)` (`0` divergences, `alloc_calls = [1, 1]`):
  - `Qwen3.5-9B-idp-v2-v0.5.1` (`32/32`), `Qwen3.5-27B-idp-v2-v0.5.1` (`8/8`), `Qwen4-35B-A3B-idp-v2-v0.5` (`8/8`), `Qwen3.5-2B-idp-v2-v0.6` (`32/32`), `EmbeddingGemma-2-270M-idp-v2-v0.7` (`--embed`, `dim=768`, `l2_norm=1.0`).

## 3. `GTX 1070 FE` (`sm_61`) Synthetic 2-Layer `Muse + DFlash` `L3` Check (`receipts/p2/sm61-muse-l3.json`)
- **Result:** `PASS` (`arena_bytes = 2,140,430,336`, `greedy_matched = 4/4`, `rollback_passed = 9/9`, `alloc_calls = [1, 1]`).

## 4. Sealed `16,384`-Token `RX 6900 XT` Runtime KL Parity (`receipts/p2/kl-parity.json`)
- `p1_mean_kl_nats`: `0.034142`
- `runtime_gfx1030_mean_kl_nats`: `0.03406858`
- `delta_vs_p1_nats`: `-0.00007342` (`<= +0.00020`)
- `top1_agreement`: `0.92321777` (`15,126 / 16,384`), `high_confidence_flips (p > 0.90)`: `0 / 6,139`
- `arena_malloc_calls`: `1`, `gtt_delta_bytes`: `0`

## 5. Two-Stratum `DFlash1` `K_verify` & `--spec-p-min` Sweep + `40,960`-Token Greedy Parity (`receipts/p2/greedy-40960.json`)
- **Two-Stratum `K_verify` Sweep (`8 x 128` per stratum on `RX 6900 XT`, all `gtt_delta_bytes = 0`):**

| `K` | Mode | Prose `tok/s` (`tok/step`) | ATEM `tok/s` (`tok/step`) | Combined `tok/s` | Combined `J/tok` |
|---:|:---:|---:|---:|---:|---:|
| `0` | `full` | `20.24` (`1.000`) | `17.26` (`1.000`) | `18.63` | `11.1848` |
| `3` | `hot` | `25.55` (`2.586`) | `20.14` (`2.667`) | `22.52` | `8.6313` |
| **`4`** | **`hot`** | **`26.06` (`2.852`)** | **`20.17` (`2.917`)** | **`22.74`** | **`8.4584`** |
| `7` | `hot` | `23.03` (`3.210`) | `16.82` (`3.210`) | `19.44` | `9.6395` |
| `15` | `hot` | `12.35` (`3.507`) | `9.18` (`3.471`) | `10.53` | `18.1909` |

- **`--spec-p-min` Confidence Cutoff (`4 x 128` per stratum):**
  - `K=4`: `p=0.0 -> 21.35`, `p=0.25 -> 23.69`, `p=0.40 -> 23.70` combined `tok/s`.
  - `K=15`: `p=0.0 -> 9.36`, `p=0.25 -> 21.79`, `p=0.40 -> 22.66` combined `tok/s`.
- **Full `64 x 640 = 40,960`-Token Greedy Parity (`K=0` vs `Hot K*=4`):**
  - `divergences`: `0 / 40,960`
  - `hot_k_star_tok_s`: `20.57` (`3.048 tok/step`, `188.66 W`, `9.1695 J/tok`)
  - `max_timed_h2d_bytes`: `0`, `max_d2h_bytes_per_step`: `68.0`, `gtt_delta_bytes`: `0`, `alloc_calls`: `[1, 1]`

## 6. Forced Rollbacks & Stochastic Parity (`receipts/p2/rollbacks.json`, `stochastic-parity.json`)
- **Forced Rollbacks (`36 / 36` bit-exact, `gtt_delta_bytes = 0`):** `9/9` at each of `pos in {511, 2047, 4095, 65532}` (covering `64K` Global ring wrap and `2048`-SWA wrap).
- **Stochastic Parity:** `paradox-primitives --stochastic-mc` `PASS` (`mc_max_tvd = 0.008544 <= 0.012`), `T=0.6` & `T=1.0` `top_k=1` divergences `0`, `T=0.6` (`top_p=0.95, top_k=20`) `29.84 tok/s`, `T=1.0` `23.48 tok/s` (`gtt_delta_bytes = 0`).

## 7. `4K / 32K / 64K` Throughput & `Joules/tok` (`receipts/p2/bench-64k.json`)

| Depth | `pp512` (`tok/s`) | `pp2048` (`tok/s`) | `K=0` (`tok/s`) | `Hot K*=4` (`tok/s`) | `T=0.6 Hot K*=4` (`tok/s`) | `K=0` `J/tok` | `Hot K*=4` `J/tok` | `GTT delta` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` | `149.94` | `155.44` | `17.36` | `28.24` | `19.05` | `11.6748` | `7.1786` | `0 B` |
| `32768` | `64.14` | `65.14` | `9.66` | `13.59` | `15.41` | `20.2273` | `14.3868` | `0 B` |
| `65536` | `38.73` | `39.10` | `6.42` | `12.64` | `9.93` | `30.3688` | `15.4188` | `0 B` |

*(All depths verified `arena_malloc_calls = 1` and `gtt_delta_bytes = 0`.)*

## 8. `ATEM` HTTP Server Smoke & Surface Fuzzing (`receipts/p2/atem-server-smoke.json`)
- `--serve --coexist --ctx-size 65536 --spec-k 4`: `98` SSE events, `reasoning_content` + `content` streaming verified, Turn 2 `tool_calls = 1` (`finish_reason = "tool_calls"`), `state_turns_recorded = 2`, `"arena_released": true`.
- `tests/fuzz/fuzz_server_surface.cpp` (`-DPDX_LIBFUZZER -fsanitize=fuzzer,address,undefined -lpcre2-8`): `25,000` runs completed in `2 s` (`cov: 715`, `0` sanitizer/fuzzer findings).
