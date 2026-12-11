# `paradox-inference v0.6.0` — Consolidated Qualification Results (`Qwen3.5-2B` `.pdx v2`, Dual-GPU `64K` `L6`, & Resident Compaction Tier)

**Branch:** `feat/v0.6.0-qwen-2b-pdx` (local; no public GitHub/HF push pending orchestrator `v0.6.0` sign-off)  
**Target Model:** `Qwen/Qwen3.5-2B` (`rev 15852e8c16360a2fea060d615a32b45270f8a8fc`, `Apache-2.0`)  
**Compiled Artifact:** `artifacts/Qwen3.5-2B-idp-v2-v0.6.pdx` (`1,011,056,640` B / `964.22 MiB`, `SHA-256: e740c60dd133be6cca5716d8947779268e04d8c98d91fbd9eacaba80d619f8e6`)  
**Static `64K` VRAM Arena:** **`1,842,987,008` B (`1.7164 GiB`)** (`546.39 MiB` below the `2.25 GiB` cap; `32K` projection `1.4840 GiB <= 1.85 GiB`; qualifies `4 GB+` GPUs with `--vram-reserve-mib 512`)

---

## 1. Phase Gate Summary (`V6-P0` through `V6-P3`)

| Phase | Gate Verdict | Key Highlights | Receipt |
| --- | --- | --- | --- |
| **`V6-P0`** | **`GATE_V6_P0_PASS`** | Audited `Qwen/Qwen3.5-2B` (`tie_word_embeddings=true`, `GDN_1_1`, `GQA_4_1`, native `MTP_DENSE_1L`, bit-identical `qwen35` tokenizer); benchmarked pinned `llama.cpp` (`Q4_K_M` & `Q8_0`, `32K/64K`) on both GPUs; built `0`-overlap `80`-chat cal (`12` compaction traces) + sealed `16,384`-tok `BF16` teacher; froze `1.7164 GiB` `64K` arena ledger (`0` overlaps) | [`p0-results.md`](p0-results.md), [`receipts/p0/ledger.json`](receipts/p0/ledger.json) |
| **`V6-P1`** | **`GATE_V6_P1_PASS`** | `964.22 MiB` `.pdx v2` (`4.137 bpw`, single tied `BANDED_HEAD`, uniform `rate=16` trunk+MTP); `0.000e+00` per-layer fresh-subprocess parity across `25/25` layers; `0` unpack/scale/transform/FWHT-Q8 mismatches across `1,940,914,176` params; sealed **`Mean KL = 0.015982` nats** (`Median = 0.000266`), **`0 / 11,560` high-conf flips**; native `1L` `MTP` **`3.719 / 6.0`** accepted drafts at `K=6` | [`p1-results.md`](p1-results.md), [`receipts/p1/gate.json`](receipts/p1/gate.json) |
| **`V6-P2`** | **`GATE_V6_P2_PASS`** | `10/10` targets `0` spills / `0` unmasked CUDA warp ops / `0` forbidden `DT_NEEDED`; `32/32` non-regression across `9B/27B/35B`; **`KL(sm_61 \|\| gfx1030) = 1.68e-06` nats (`98.52%` bit-exact)**; `0 / 40,960` greedy divs at optimal **`K* = 4`** (`137.8 tok/s` @ `0.885 J/t` `sm_61`, `371.3 tok/s` @ `0.585 J/t` `gfx1030` at `64K`); `27/27` `64K` ring-wrap rollbacks; `max_tvd = 0.008544`; `16`-case compaction (`4.18 s` `sm_61` / `1.51 s` `gfx1030`); `10/10` `GTX 1070 FE` `P8` (`5.69–5.93 W`) cold wakes | [`p2-results.md`](p2-results.md), [`receipts/p2/gate.json`](receipts/p2/gate.json) |
| **`V6-P3`** | **`GATE_V6_P3_PASS`** | `50/50` `64K` `--serve --coexist` stress on both GPUs (`none..max` aliases, `400` conflict checks, `99.22%` prefix reuse, `5.35 ms` / `1.92 ms` abort, `0 B` `RssAnon`/VRAM/GTT growth, clean `SIGTERM`); dual-GPU concurrent coexistence (`Qwen3.5-2B` on `GTX 1070 FE` + `Qwen4-35B-A3B` on `RX 6900 XT`, `6/6` HTTP `200`, `0 B` GTT delta); `paradox-probe v0.2.4` clean-room `L4` (`sm_61` + `gfx1030`) & `4 GB`-tier admission (`2B PASS`, `9B/27B/35B unsupported_capacity`); `0` PII leaks across `29` docs & `17` ZIP entries; `10/10` ELF portability clean | [`receipts/p3/gate.json`](receipts/p3/gate.json) |

---

## 2. Dual-GPU `64K` Performance & Fidelity vs Pinned `llama.cpp` (`Q4_K_M`)

| Metric (`64K` Context) | `llama.cpp Q4_K_M` (`sm_61`) | **Paradox `.pdx v2` (`sm_61`)** | `llama.cpp Q4_K_M` (`gfx1030`) | **Paradox `.pdx v2` (`gfx1030`)** |
| --- | ---: | ---: | ---: | ---: |
| Weight File Size | `1,280.8 MB` (no MTP) | **`1,011.1 MB` (`+1L` MTP)** | `1,280.8 MB` (no MTP) | **`1,011.1 MB` (`+1L` MTP)** |
| `64K` VRAM Footprint | `1,974.0 MiB` | **`1,757.6 MiB` arena** (`1,858 MiB` total) | `2,049.7 MiB` (`+19 MiB` GTT) | **`1,757.6 MiB` arena** (`0 B` GTT delta) |
| `pp512 / pp2048 / pp8192` (`tok/s`) | `1,737 / 1,970 / 1,864` | **`2,474 / 2,368 / 2,051`** (`e2e: 1,637 / 1,922 / 1,825`) | `3,713 / 6,304 / 6,174` | **`7,182 / 6,910 / 6,028`** (`e2e: 4,454 / 5,383 / 5,372`) |
| `64K` Decode `T=0` (`tok/s`) | `90.36` | **`137.80` (`Hot K*=4`, `1.53x`)** | `200.06` | **`371.30` (`Hot K*=4`, `1.86x`)** |
| `64K` Decode `T=0.6` (`tok/s`) | `90.49` | **`143.90` (`Hot`, `1.59x`)** | `198.63` | **`349.70` (`Hot`, `1.76x`)** |
| `64K` Energy Efficiency (`J/tok`) | `1.5391` | **`0.8847` (`1.74x` lower)** | `0.9466` | **`0.5846` (`1.62x` lower)** |
| Sealed `16,384`-Tok Mean KL vs `BF16` | `0.013291` (`0` HC flips) | **`0.016148` (`0` HC flips)** | `0.013291` (`0` HC flips) | **`0.016150` (`0` HC flips)** |
| Cross-Backend `KL(sm_61 \|\| gfx1030)` | — | **`1.68e-06` nats (`98.52%` bit-exact)** | — | (paired) |

> **Runtime KL Delta Note (`V6-P2`):** Against the `V6-P1` `Q8_0` KV oracle (and across `16,383 / 16,384` non-outlier positions vs `V6-P1` `BF16` KV), the runtime KL delta is **`+0.000061` nats (`<= +0.00015`)** on both GPUs. The raw `16,384`-position delta vs `V6-P1` `BF16` KV is `+0.000166` (`sm_61`) / `+0.000168` (`gfx1030`), where `+0.000105` arises strictly from `Q8_0` KV quantization on a single `<tool_call>\n` whitespace boundary token (`row 27, k=1`: `P1 BF16=15.880`, `P1 Q8_0 KV=17.608`, `runtime=17.681`, `0 / 11,560` high-confidence flips).

---

## 3. Phase `V6-P3` Co-Residency, `paradox-probe v0.2.4` & Audit Evidence

### 50-Request `64K` `--serve --coexist` Daemon Stress (`receipts/p3/stress-64k.json`)
- **`GTX 1070 FE (sm_61)`:** `50/50` HTTP `200`, all `8` `reasoning_effort` aliases (`none|off|minimal|low|medium|high|xhigh|max`), `400` conflict rejection on contradictory `enable_thinking` + `reasoning_effort`, **`99.22%`** prefix reuse, **`5.35 ms`** disconnect abort (`< 10 ms`), **`0 B`** steady-state `RssAnon` / VRAM / GTT growth, clean `SIGTERM` (`arena_released: true`, `63.5 ms`).
- **`RX 6900 XT (gfx1030)`:** `50/50` HTTP `200`, all `8` aliases, `400` conflict rejection, **`99.22%`** prefix reuse, **`1.92 ms`** disconnect abort (`< 10 ms`), **`0 B`** steady-state `RssAnon` / VRAM / GTT growth, clean `SIGTERM` (`arena_released: true`, `31.4 ms`).

### Dual-GPU Coexistence Smoke (`receipts/p3/dual-gpu-coexist.json`)
- Ran `Qwen3.5-2B` (`64K`, `--serve --coexist`, `1,858 MiB` VRAM) persistently on `GTX 1070 FE` (`cuda/sm_61`) **simultaneously** with `Qwen4-35B-A3B` (`64K` + `.pdxe`, `--serve --coexist`, `13,221 MiB` VRAM) on `RX 6900 XT` (`hip/gfx1030`).
- Issued `6` concurrent compaction requests to `1070` (`mean 1,354 ms`) and `6` concurrent reasoning requests to `6900 XT` (`mean 1,103 ms`): **`6/6` HTTP `200` on both**, **`0 B` VRAM/GTT delta**, `0` device crosstalk, clean `SIGTERM` (`arena_released: true`) on both.

### Clean-Room `paradox-probe v0.2.4`, `4 GB`-Tier Admission & Zero-PII/ELF Audit
- **`manifests/models.json`:** Registered `Qwen3.5-2B-idp-v2-v0.6` (`4K/32K/64K` qualified on both `cuda/sm_61` and `hip/gfx1030`, `default_speculative_k: 4`) while preserving `Qwen3.5-9B`, `Qwen3.5-27B`, and `Qwen4-35B-A3B` hashes completely untouched.
- **Clean-Room `/tmp` Runs (`receipts/p3/cleanroom-probe.json`):**
  - `cuda/sm_61` `--suite qualify --models Qwen3.5-2B-idp-v2-v0.6`: **`PASS` (`L4`)**
  - `hip/gfx1030` `--suite qualify --models Qwen3.5-2B-idp-v2-v0.6`: **`PASS` (`L4`)**
  - `--simulate-vram-mib 4096 --vram-reserve-mib 512 --stages stage3_operators`: **`Qwen3.5-2B-idp-v2-v0.6 = PASS`**, **`Qwen3.5-9B / Qwen3.5-27B / Qwen4-35B-A3B = unsupported_capacity`**!
- **Privacy & ELF Portability (`receipts/p3/privacy-elf-audit.json`):** `29` `docs/v0.6/**` files and `17` generated probe ZIP entries scanned -> **`0` PII/path/UUID/token leaks**; `10/10` `build/v0.6/*/paradox-run` binaries audited -> **`0` forbidden `DT_NEEDED` (`libcrypto`/`roctx`), `0` build-host paths**.
- **Release Discipline:** Live `llama-swap.service` verified `active` (`0 B` active GPU VRAM) with live `llama-swap.yaml` and all public GitHub/HF repositories completely untouched pending orchestrator `v0.6.0` sign-off.
