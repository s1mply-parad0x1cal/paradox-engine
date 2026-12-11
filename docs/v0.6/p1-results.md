# `paradox-inference v0.6.0` — Phase `V6-P1` (`Gate V6-P1`) Results

**Branch:** `feat/v0.6.0-qwen-2b-pdx`  
**Artifact:** `artifacts/Qwen3.5-2B-idp-v2-v0.6.pdx` (`1,011,056,640` B / `964.22 MiB`, `SHA-256: e740c60dd133be6cca5716d8947779268e04d8c98d91fbd9eacaba80d619f8e6`)  
**Gate Verdict:** **`GATE_V6_P1_PASS`** (`7/7` checks passed; `0` high-confidence flips; `1.7164 GiB` `64K` arena)

---

## 1. Gate Check Matrix (`docs/v0.6/receipts/p1/gate.json`)

| Check | Requirement | Measured | Status |
| --- | --- | --- | --- |
| `parity_100pct_bit_exact` | `0` weight, scale, transform, or `FWHT-Q8` mismatches across 100% of params | `0` mismatches across **`1,940,914,176` params**, `473,856` tiles, `102` transforms, `4,096` FWHT-Q8 vectors (`16.78M` elems) | **PASS** |
| `stage4a_fresh_subprocess_parity` | Per-layer cold subprocess `rel_rms <= 1e-5` | **`0.000e+00`** max `rel_rms` across all `25/25` layers (`0..23` + `MTP`) | **PASS** |
| `optimizer_storage_clean` | `0` trellis word mutations, `[0.80, 1.25]` bounds, tied `BANDED_HEAD` intact | `0` mutations, scale ratio `[0.800, 1.250]`, tied `BANDED_HEAD` unchanged | **PASS** |
| `arena_64k_le_2_25_gib` | Static `64K` VRAM arena `<= 2,415,919,104` B (`2.25 GiB`) | **`1,842,987,008` B (`1.7164 GiB`, `-546.39 MiB` headroom)** | **PASS** |
| `host_rss_anon_le_32gib` | Peak `RssAnon <= 32.0 GiB` across all stages | `5.18 GiB` (`encode`), `1.98 GiB` (`distill`), `1.46 GiB` (`qualify`) | **PASS** |
| `sealed_mean_kl_lt_0_0200` | Sealed `16,384`-tok `Mean KL(BF16 \|\| PDX) < 0.0200` nats | **`0.015982` nats** (`Median = 0.000266` nats, `Top-1 = 96.5393%`) | **PASS** |
| `high_confidence_flips_le_10` | `p > 0.90` flips `<= 10` / `11,560` | **`0` / `11,560` (`0.000%`)** | **PASS** |
| `mtp_k1_6_characterized` | Native `1L` `MTP` evaluated `K = 1..6` | **`3.7188 / 6.0`** mean accepted drafts at `K=6` (`4.719` tok/step) | **PASS** |

---

## 2. Sealed `16,384`-Token Fidelity vs Pinned `llama.cpp` GGUF Baselines

| Format | On-Disk Size | Mean bpw | Native `1L` MTP | `64K` VRAM Footprint | Mean KL (nats) | Median KL (nats) | Top-1 Agreement | High-Conf Flips (`p > 0.90`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` GGUF (`llama.cpp`) | `2,012.0 MB` | `~8.50` | No | `2,672 MiB` (`sm_61`) / `2,746 MiB` (`gfx1030`) | `0.000730` | — | `99.054%` | `0` |
| `Q4_K_M` GGUF (`llama.cpp`) | `1,280.8 MB` | `~5.15` | No | `1,974 MiB` (`sm_61`) / `2,050 MiB` (`gfx1030`) | `0.013291` | — | `97.028%` | `0` |
| **Paradox `.pdx v2` (`v0.6.0`)** | **`1,011.1 MB` (`964.2 MiB`)** | **`4.137`** | **Yes (`MTP_DENSE_1L`)** | **`1,757.6 MiB` (`1.716 GiB`, single arena)** | **`0.015982`** | **`0.000266`** | **`96.539%`** | **`0`** |

- **Tied `BANDED_HEAD` Ablation:** Replacing `BF16` `lm_head` with the single shared `Hot-32K Q6 + Cold-215K rate=15` `.pdx v2` `BANDED_HEAD` adds only **`0.000670` nats** KL on `cal_80` validation while eliminating ~`267 MiB` of duplicate embedding/LM-head VRAM.

---

## 3. Native `1L` `MTP_DENSE_1L` Acceptance (`docs/v0.6/receipts/p1/mtp.json`, `128` Sealed Anchors)

| Speculative Depth `K` | Mean Accepted Drafts | Mean Tokens / Verify Step | Draft Acceptance Rate | Exact `K/K` Match Rate |
| --- | ---: | ---: | ---: | ---: |
| `K=1` | `0.8906` | `1.8906` | `89.06%` | `89.06%` |
| `K=2` | `1.6641` | `2.6641` | `83.20%` | `77.34%` |
| `K=3` | `2.3203` | `3.3203` | `77.34%` | `65.62%` |
| `K=4` | `2.8672` | `3.8672` | `71.68%` | `54.69%` |
| `K=5` | `3.3438` | `4.3438` | `66.87%` | `47.66%` |
| `K=6` | `3.7188` | `4.7188` | `61.98%` | `37.50%` |

---

## 4. Wave32 IEEE-754 Compiler Library Digests (`-ffp-contract=off`)

- `build/v0.6/eval.so`: `292ae95830485fe489c81473e97393a6fd23cc9d7901d00a85f001b1091d9999`
- `build/v0.6/unpack.so`: `d10d06df1bab34a90a5f9f2ee6a9114f633e274bbcd9b81c9085a21064773415`
- `build/v0.6/viterbi-hip.so`: `94edb17b8ea8751849d9160a5e731faa3c00385a784c015ca89a92a3d9f6237e`
- `build/v0.6/q6-hip.so`: `6b43980517f94fb31004b1951a071631ab1be01c1a1a86581714f36a36e72042`
