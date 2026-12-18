# `paradox-inference v0.8.0` — Phase `V8-P1` Results (`Muse-Glimmer-30B` `.pdx v2` + `MTP_DFLASH_16`)

**Status:** **GATE V8-P1 PASSED** (`docs/v0.8/receipts/p1/gate.json`)  
**Artifact:** `artifacts/Muse-Glimmer-30B-idp-v2-v0.8.pdx` (`sha256: ba2abb25967510b23706a6ec4dfbe7933210f3965b6fd45c2bb6cb3e5818e700`, `12,947,632,128` bytes / `12.0584 GiB`)

---

## 1. `v1.1` Static Arena & `PE_VIT` Co-Residency Budget

| Arena Component | Bytes | Size | Ceiling / Constraint |
|---|---:|---:|---|
| `HEADER_AND_DIR` + `SPINE` | `12,845,056` | `12.25 MiB` | `4096`-byte aligned norms + FWHT-128 `@transform` diagonals (incl. `@transform/lm_head`) |
| `BANDED_HEAD` (`embed_tokens` + `lm_head`) | `1,215,860,736` | `1,159.54 MiB` | Untied `202,048 × 6,656` (`Hot-32K Q6` + `Cold-169K`: `rate=10` embed, `rate=14` GPTQ `lm_head`) |
| `TRELLIS_TRUNK` (`52` layers, `3.477 bpw`) | `10,935,648,256` | `10.1846 GiB` | Layers `0..39` (`q=14, gu=12, dn=15, k/v/o=16, gate=12`); Layers `40..51` (`q=16, gu=13, dn=16`) |
| `MTP_DFLASH_16` (`5` layers + `encoder.fc`, `2.452 bpw`) | `783,278,080` | `746.99 MiB` | `encoder.fc=11`, `5L` attention `=10`, `5L` FFN `=9` (`512` FWHT-128 slots total vs `K=128..33,280`) |
| `HYBRID_STATE` (`64K Q8_0`) + `SCRATCHPAD` (`256 MiB`) | `574,640,128` | `548.02 MiB` | `13` Global `64K` + `39` SWA `4K` + `5` DFlash `4K` rings + checkpoints + runtime workspace |
| **Text + 64K Q8_0 + DFlash + Scratch Static Arena** | **`13,522,272,256`** | **`12.5936 GiB`** | **`<= 12.60 GiB` (`13,529,146,982` B ceiling, `+6.56 MiB` headroom)** |
| `PE_VIT` Sidecar `VISION_ARENA` (`Muse-Glimmer-30B-vision-v0.8.pdxv`) | `1,187,332,096` | `1,132.33 MiB` | `1.1058 GiB` full static vision arena (`160.00 MiB` `VISION_SCRATCH`) |
| **Same-GPU Co-Resident Combined Arenas** | **`14,709,604,352`** | **`13.6994 GiB`** | **`<= 13.75 GiB` (`14,763,950,080` B ceiling, `+51.83 MiB` headroom)** |

---

## 2. Sealed `16,384`-Token Quality & `v1.0 -> v1.1` Ablation (`BF16` Teacher Oracle)

All evaluations were measured against exact `BF16` logits (zero GGUF proxy, zero runtime changes to the frozen `PDXPAN01` panel `panel_64x256.bin`, `sha256: 052033f078cd8720...`):

| Configuration | `trunk_mean_bpw` | Static Arena | Mean KL (nats) | Median KL | Prose KL | ATEM/Code KL | `p > 0.90` Flips | Top-1 Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1.0` Baseline | `3.032` | `11.3823 GiB` (`12,221,689,856` B) | `0.054468` | `0.029541` | `0.066658` | `0.042278` | `0 / 6,139` | `—` |
| `v1.1` Initial (Pre-Head GPTQ) | `3.423` | `12.5273 GiB` (`13,451,079,680` B) | `0.038158` | `0.020301` | `0.052144` | `0.024173` | `0 / 6,139` | `91.94%` |
| **`v1.1` Final (`lm_head=14` GPTQ + Layers `40..51` Boost)** | **`3.477`** | **`12.5936 GiB` (`13,522,272,256` B)** | **`0.034142`** | **`0.018981`** | **`0.045740`** | **`0.022544`** | **`0 / 6,139` (`0.0000%`)** | **`92.24%`** |
| `llama.cpp Q4_K_M` (`17 GB` GGUF, `15.97 GB` VRAM) | `~4.89` | `14.8768 GiB` peak VRAM | `0.015474` | `0.008931` | `0.018246` | `0.012701` | `0 / 6,139` | `94.35%` |

Key architectural findings resolved cleanly during `V8-P1`:
- **Post-Trunk `lm_head.weight` Cholesky-GPTQ + Tail Boost:** Moving untied `lm_head.weight` (`202,048 × 6,656`) encoding from pre-Layer-0 (`metric=None, head_s=1, rate=10` cold rows) to post-Layer-51 Cholesky-GPTQ on `final_norm(h51)` (`@transform/lm_head`, `rate=14` cold rows) plus reallocating `228.5 MiB` from the lossless drafter (`MTP_DFLASH_16`, `2.452 bpw`) into trunk layers `40..51` dropped Mean KL by **`-0.0203` nats** (`-37.3%`) vs `v1.0` and cleared `Mean KL <= 0.0350` inside `12.5936 GiB` (`receipts/p1/gate.json`).

---

## 3. Calibration Disjointness, Replay Parity & Stage 4B Validation Guard

- **Zero-Overlap `cal_80.json` (`receipts/p1/panel-disjointness.json`):** Rebuilt `80` traces (`64` train / `16` validation, max `1,166` tokens) from `48` distinct Python stdlib source modules and `32` pairwise-disjoint `pydoc_data.topics` chapters:
  - `cal` vs `panel_64x256.bin`: **`0` shared 13-grams**, **`0` shared 8-grams**.
  - `train (64)` vs `validation (16)`: **`0` shared 8-grams**, max 5-word Jaccard **`0.0024`** (`< 0.15`).
- **Stage 4B Monotonic Validation Guard (`receipts/p1/distill.json`):**
  - Trunk distillation (`FrozenHead`, batch size `32`, gentle `lr = 4.5e-5` ratios / `1.5e-5` norms) improved disjoint validation KL monotonically from `0.026329` (`54/1536` flips) -> `0.025994` (`53/1536`) -> **`0.025786` (`50/1536`)** at Epoch 2.
  - Subprocess isolation (`--stage trunk` then `--stage dflash`) capped peak process RSS well below the `32.0 GiB` ceiling (`within_anon_cap: true` across `encode-trunk.json`, `distill.json`, and `gate.json`).
- **Bit-Exact Unpack & Cold Replay Verification:**
  - `456 / 456` quantized matrices (`12,933,165,056` bytes): **`0` unpack / scale / FWHT-Q8 mismatches** (`receipts/p1/gate.json`).
  - `52 / 52` trunk layers (`receipts/p1/encode-trunk.json`) and `5 / 5` `DFlash` layers (`MTP_DFLASH_16_all_5L`) fresh-subprocess cold replay `rel_rms = 0.0` (`<= 1e-5`).

---

## 4. `DFlash1` (`MuseGlimmerAssistantModel`) Unscaled-Logit Fix & On-Policy Drafting

- **Unscaled-Logit Fix (`receipts/p1/micro-parity.json`):** Verified against upstream `Muse-Glimmer-30B-assistant` and `llama.cpp` `dflash.cpp`: `VARIANT_DFLASH` omits `output_multiplier (0.196116)` and `tanh` softcapping (`20.0`), raising first-slot top-1 softmax confidence from `~0.002` to **`0.999972`** (`5/5` greedy match against `BF16` trunk generation).
- **Stage 4B BF16-Teacher Sparse-KL Alignment (`receipts/p1/distill.json`):** Aligning `2.452 bpw` `MTP_DFLASH_16` via top-64 sparse KL against the unquantized 5-layer BF16 `DFlash1` teacher improved `val_kl` from `0.05807` -> `0.05648` nats (`84.58%` teacher slot agreement, `9.69 / 15` teacher prefix).
- **On-Policy `15`-Token Student Rollout & `tau(p_min)` Calibration (`receipts/p1/gate.json`):**

| Panel Stratum | Mean Slot-1 Top-1 Prob | On-Policy Accepted Prefix (`tau=0.0`) | `tau=0.25` (Drafted / Accepted / Wasted) | `tau=0.55` (Drafted / Accepted / Wasted) | `tau=0.70` (Drafted / Accepted / Wasted) |
|---|---:|---:|---:|---:|---:|
| **`atem_code_tool` (32 anchors)** | `0.9979` | **`14.0312 / 15`** (`100%` slots `1..10`) | `14.81 / 14.00 / 0.81` | `14.13 / 13.81 / 0.31` | `13.16 / 13.13 / 0.03` |
| **`prose` (32 anchors)** | `0.1600` | `0.1875 / 15` | `0.38 / 0.16 / 0.22` | `0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` |

Confidence-gated early stopping (`tau` in `0.25..0.55`) eliminates almost all speculative waste on high-entropy prose transitions while preserving `~13.8–14.0` accepted tokens per verification batch on structured `ATEM`/code generation.
