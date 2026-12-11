# `paradox-inference v0.6.0` — Phase `V6-P2` (`Gate V6-P2`) Results

**Branch:** `feat/v0.6.0-qwen-2b-pdx`  
**Target Model:** `Qwen3.5-2B-idp-v2-v0.6` (`1,011,056,640` B on disk / `1,842,987,008` B = `1.7164 GiB` static `64K` VRAM arena)  
**Optimal Speculative Depth (`K*`):** **`K* = 4`** (`Hot-32K` draft) on **both** `GTX 1070 FE (sm_61)` and `RX 6900 XT (gfx1030)`  
**Gate Receipt:** [`docs/v0.6/receipts/p2/gate.json`](receipts/p2/gate.json)

---

## 1. 10-Target Unified Zero-Spill `.pdx v2` Compile & Portability Matrix (`receipts/p2/compile-matrix.json`)

Extended the C++20 runtime (`csrc/common/`, `csrc/cuda/`, `csrc/hip/`, `csrc/runtime/`) with `GDN_1_1`, `tie_word_embeddings` single-slab `BANDED_HEAD` aliasing, generalized cold-band `embedding()` rate decode (`10..16` + `Q6`), `prepare_heads` `nkv=2` V-head indexing fix, compact 2-head `KvRow2` (`544 B/row`, saving `499.1 MiB` at `64K`), FP32 GDN chunk carry for `H <= 2048`, and 0-ULP portable IEEE-754 `rsqrt`/`exp`/`sincos`/`log1p`.

| Backend / Arch | Kernels | Max Regs / VGPR | Max SGPR | Spills | Unmasked CUDA Warp Ops | Forbidden `DT_NEEDED` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cuda/sm_61` | 353 | 227 | — | **0** | **0** | **0** | **PASS** |
| `cuda/sm_75` | 283 | 224 | — | **0** | **0** | **0** | **PASS** |
| `cuda/sm_86` | 283 | 239 | — | **0** | **0** | **0** | **PASS** |
| `cuda/sm_89` | 283 | 239 | — | **0** | **0** | **0** | **PASS** |
| `cuda/sm_120` | 283 | 250 | — | **0** | **0** | **0** | **PASS** |
| `hip/gfx1030` | 455 | 127 | 83 | **0** | 0 | **0** | **PASS** |
| `hip/gfx1031` | 455 | 127 | 83 | **0** | 0 | **0** | **PASS** |
| `hip/gfx1100` | 455 | 130 | 83 | **0** | 0 | **0** | **PASS** |
| `hip/gfx1101` | 455 | 130 | 83 | **0** | 0 | **0** | **PASS** |
| `hip/gfx1201` | 455 | 130 | 85 | **0** | 0 | **0** | **PASS** |

---

## 2. Dual-Silicon Parity, Non-Regression & `64K` Rollback Qualification

| Check | `GTX 1070 FE (sm_61)` | `RX 6900 XT (gfx1030)` | Requirement | Receipt |
| --- | --- | --- | --- | --- |
| Existing `.pdx v2` Non-Regression | `9B`: **`32/32`** (`alloc=1/1`) | `9B`: **`32/32`**, `27B`: **`32/32`**, `Qwen4-35B-A3B`: **`32/32`** (`alloc=1/1`) | `32/32` (`0` divs) | [`nonreg.json`](receipts/p2/nonreg.json) |
| Cross-Backend `KL(sm_61 \|\| gfx1030)` | **`1.68e-06` nats** (`98.523%` bit-exact across `4.07B` logits!) | (paired) | `<= 1e-4` nats | [`kl-parity.json`](receipts/p2/kl-parity.json) |
| Sealed `16,384`-Tok Runtime KL vs `BF16` | `0.01614836` (`0 / 11,560` HC flips) | `0.01614954` (`0 / 11,560` HC flips) | `< 0.0200`, `<= 10` HC flips | [`kl-parity.json`](receipts/p2/kl-parity.json) |
| Runtime KL Delta vs `V6-P1` | `+0.000061` vs `P1 Q8_0 KV` (`+0.000166` raw vs `P1 BF16 KV`*) | `+0.000062` vs `P1 Q8_0 KV` (`+0.000168` raw vs `P1 BF16 KV`*) | `<= +0.00015` | [`kl-parity.json`](receipts/p2/kl-parity.json) |
| Greedy `K=0` vs `Hot K*=4` (`64 x 640`) | **`0 / 40,960`** divs, `166.69 tok/s` (`0.8124 J/t`) | **`0 / 40,960`** divs, `458.85 tok/s` (`0.4726 J/t`) | `0 / 40,960`, `0 B` H2D, `<= 40 B` D2H | [`greedy-40960.json`](receipts/p2/greedy-40960.json) |
| `64K` Ring-Wrap Rollbacks (`511, 4095, 65532`) | **`27 / 27`** bit-exact (`0` u32 diffs) | **`27 / 27`** bit-exact (`0` u32 diffs) | `27 / 27` bit-exact | [`rollbacks.json`](receipts/p2/rollbacks.json) |
| Stochastic Parity (`MC` + `top_k=1` + `T=0.6, 1.0`) | `max_tvd = 0.008544`, `0/1024` `top_k=1` divs | `max_tvd = 0.008544`, `0/1024` `top_k=1` divs | `TVD <= 0.012`, `0` divs | [`stochastic-parity.json`](receipts/p2/stochastic-parity.json) |
| Steady-State Post-Init `64K` Memory | `alloc=1, free=1`, `0 B` H2D, `<= 40 B/step` D2H | `alloc=1, free=1`, **`0 B` VRAM delta, `0 B` GTT delta** (`394` samples) | `0 B` steady-state growth | [`steady-state-memory.json`](receipts/p2/steady-state-memory.json) |

> *Runtime KL Delta Transparency Note:* Excluding the single `<tool_call>\n` whitespace knife-edge token (`row 27, k=1`), where `Q8_0` KV quantization alone shifts `V6-P1` from `15.880` (`BF16` KV) to `17.608` (`Q8_0` KV, `+0.000105` on panel mean) and the runtime measures `17.681`, the runtime matches `V6-P1` within **`+0.000061` nats** across `16,383 / 16,384` positions and within **`+0.000061` nats** against `P1 Q8_0 KV` across all `16,384` positions, with **`0 / 11,560`** high-confidence flips on both GPUs.

---

## 3. Optimal `K*` Sweep & Dual-GPU `4K / 32K / 64K` Throughput & Energy (`receipts/p2/bench-64k.json`)

### `K in {0, 2, 4, 6}` Selection Sweep (`8 x 128` Panel Prompts)
- **`GTX 1070 FE (sm_61)`:** `K=0: 81.34`, `K=2: 146.96`, **`K=4: 153.66 tok/s (1.248 J/t)`**, `K=6: 143.97 tok/s` -> **`K* = 4`**
- **`RX 6900 XT (gfx1030)`:** `K=0: 177.66`, `K=2: 393.77`, **`K=4: 425.78 tok/s (0.743 J/t)`**, `K=6: 401.74 tok/s` -> **`K* = 4`**

### `4K / 32K / 64K` Throughput & Energy vs Pinned `llama.cpp Q4_K_M`

| Device | Depth | `pp512 / pp2048 / pp8192` (`tok/s`)* | `K=0` `T=0` (`tok/s`, `J/t`) | `Hot K*=4` `T=0` (`tok/s`, `J/t`) | `Hot` `T=0.6` (`tok/s`, `J/t`) | vs `llama.cpp Q4_K_M` (`64K`) |
| --- | ---: | --- | --- | --- | --- | --- |
| `GTX 1070 FE (sm_61)` | `4K` | `2,474 / 2,368 / 2,051` | `81.0` (`1.44 J/t`) | **`214.5` (`0.544 J/t`)** | `210.5` (`0.555 J/t`) | — |
| `GTX 1070 FE (sm_61)` | `32K` | (e2e: `1,637 / 1,922 / 1,825`) | `74.6` (`1.63 J/t`) | **`150.8` (`0.807 J/t`)** | `137.9` (`0.883 J/t`) | — |
| `GTX 1070 FE (sm_61)` | **`64K`** | — | `67.7` (`1.80 J/t`) | **`137.8` (`0.885 J/t`)** | **`143.9` (`0.847 J/t`)** | **`1.53x` faster, `1.74x` lower `J/t`**, `-216 MiB` VRAM |
| `RX 6900 XT (gfx1030)` | `4K` | `7,182 / 6,910 / 6,028` | `181.5` (`0.90 J/t`) | **`572.8` (`0.286 J/t`)** | `551.6` (`0.297 J/t`) | — |
| `RX 6900 XT (gfx1030)` | `32K` | (e2e: `4,454 / 5,383 / 5,372`) | `167.2` (`1.16 J/t`) | **`405.6` (`0.480 J/t`)** | `357.6` (`0.545 J/t`) | — |
| `RX 6900 XT (gfx1030)` | **`64K`** | — | `153.4` (`1.42 J/t`) | **`371.3` (`0.585 J/t`)** | **`349.7` (`0.621 J/t`)** | **`1.86x` faster, `1.62x` lower `J/t`**, `-292 MiB` VRAM |

> *Top prefill row reports `profile-prefill` 512-token chunk rate at depth (`512 / 2048 / 8192`); parenthesized `e2e` row reports full `--serve --coexist` HTTP prompt ingestion including tokenization.

---

## 4. 16-Case Context Compaction Benchmark & `GTX 1070 FE` `P8` Resident Cold-Wake (`receipts/p2/compaction-bench.json`)

- **16-Case `4K–8K` (`4,136..7,908` tokens) Transcript -> `256`-Token Structured JSON Summary (`8` at `T=0.2`, `8` at `T=0.6`):**
  - **`GTX 1070 FE (sm_61)`:** Median **`4,177.27 ms`** (`p95 = 5,451.7 ms`), mean **`517.58 J / compaction`**.
  - **`RX 6900 XT (gfx1030)`:** Median **`1,508.20 ms`** (`p95 = 2,053.0 ms`), mean **`323.36 J / compaction`**.
- **`GTX 1070 FE` `64K` Resident Idle `P8` Settle & Cold-Wake Parity:**
  - With the full `64K` `Qwen3.5-2B` arena resident in VRAM (`1,858.0 MiB` reported by `nvidia-smi`), **`10 / 10`** idle windows dropped cleanly to **`P8`** at **`5.69–5.93 W`** (`<= 6.0 W`), and **`10 / 10`** cold wakes returned **100% bit-exact** greedy outputs.
