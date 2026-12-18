# `paradox-inference v0.8.0` — Phase `V8-P0` (`Gate V8-P0`) Results & Architecture Freeze

**Branch:** `feat/v0.8.0-muse-glimmer-pdxv` (cut from `v0.7.0` `main` at `0854b3d`)  
**Gate Verdict:** **`GATE_V8_P0_PASS`** (`0` frozen-path diffs, `0` host GCC warnings, `250k` ASan/UBSan libFuzzer pass, `10/10` zero-spill targets, `cold_mirror.py` `18`-repo snapshot verified, `64K` `Muse-Glimmer-30B` + `6` `.pdxv v1` ledgers frozen, and RX 6900 XT `llama.cpp` baseline captured)  
**Receipt:** [`docs/v0.8/receipts/p0/gate.json`](receipts/p0/gate.json)

---

## 1. Pre-Flight Hygiene, GCC Warning Fix & Open-Weight Cold Mirror (`V8-P0.1`)

- **Disk Budget Verified (`df -BM`):** `910,210 MiB` (`888.88 GiB`) free on root NVMe and `834,779 MiB` (`815.21 GiB`) free on cold archive mount prior to `P0`; `.p0-cache/v0.8/` settled at `160 MiB` postflight after removing temporary GGUF baseline weights.
- **Deferred `v0.7.0` Telemetry-Ring Warning Fixed (`csrc/server/`):**
  - Added `bounded_snprintf_view()` in `csrc/server/paradox_tap.h`, sized event-ring staging buffers (`payload`, `note`, `buf`, `abuf`, `rbuf`) to `ParadoxEventRing::kSlotBytes` (`1,024` B), clamped unsigned lengths across `publish_locked()`, `embeddings.cpp`, and `server.cpp`, and annotated unused `draft_ids` in `server.h`.
  - **Verification ([`compile-hygiene.json`](receipts/p0/compile-hygiene.json)):** `0` warnings under strict `g++-14 -O3 -std=c++20 -Wall -Wextra -Wformat-truncation -Warray-bounds -Werror`; `ALL SERVER PARSER & TOKENIZER HARDENING CHECKS PASSED` + `250,000` `libFuzzer` ASan/UBSan runs (`0` findings); **`10/10` GPU zero-spill matrix** (`sm_61..sm_120`: `310`/`226` kernels, `0` stack/`ptxas` spills, `0` unmasked post-Volta warp ops; `gfx1030..gfx1201`: `482`/`398` Wave32 kernels, `0` VGPR/SGPR/scratch spills); Ubuntu `22.04` server link check passed `GLIBC <= 2.35` (`max 2.34`) and `GLIBCXX <= 3.4.30` (`max 3.4.29`) with `0` forbidden `DT_NEEDED` and `0` host-path leaks.
- **Cold-Mirror Preservation Tool (`tools/cold_mirror.py` + `manifests/upstream_preservation.json`):**
  - Pinned `18` open-weight repositories with exact 40-char HF commit SHAs and SPDX/license flags (`16` Apache-2.0 entries + `2` explicit non-Apache `LiquidAI/LFM2.5` entries).
  - Unit tests (`tests/test_cold_mirror.py`, `4/4` passing) verify dry-run `--plan`, disk-budget abort (`INSUFFICIENT_DISK_BUDGET`, exit code `2`), SHA-256 verification, and index-selective vision shard filtering (`1/4` shards on `Qwen3.5-9B`, `1/11` on `Qwen3.5-27B`, `4/33` on `Qwen4-35B-A3B`).
  - Executed `python3 tools/cold_mirror.py --metadata-only --pull` ([`cold-mirror-snapshot.json`](receipts/p0/cold-mirror-snapshot.json)): `18` repositories snapshotted in **`158.683 MiB`** (`< 200 MiB` cap) with `REMOTE_SHARDS.SHA256SUMS` pinning every LFS weight shard digest.

---

## 2. `Muse Glimmer 30B` + `DFlash` Structural Audit, `llama.cpp` Baseline & `64K` Ledger (`V8-P0.2`)

### Architectural Highlights ([`muse-glimmer-audit.json`](receipts/p0/muse-glimmer-audit.json))
- **Trunk (`meta-models/Muse-Glimmer-30B`, `1297fd7dfeac4598948a5d15886968435c81c2b7`):** `52` layers (`3:1` SWA `W=2048` NeoX RoPE `theta=500000` / Global NoPE `layer_rope_theta=0`), `32Q / 2KV` (`16:1` GQA, `head_dim=128`), `hidden_size=6,656` (`52 * 128`), `intermediate_size=19,968` (`156 * 128`), untied `202,048 x 6,656` `embed_tokens`/`lm_head`, parameterless input `RMSNorm(1e-5)`, `4` zero-centered (`1 + w`) norms per layer (`1e-5` pre / `1e-8` post), scaleless Q/K `RMSNorm` with `qk_scale_factor=3.87`, gated SDPA `sigmoid(gate_proj(x)) * attn_out`, `output_multiplier=0.19611613513818404`, and `final_logit_softcapping=20.0`.
- **ATEM Protocol:** `bos=200000`, `eot=200001`, `<|patch|>=200092`, `Reasoning strength: low|medium|high|xhigh.` (`to=self`, `to=<tool>` with `<atem:function_calls>`, `to=user`).
- **`DFlash` Drafter (`meta-models/Muse-Glimmer-30B-assistant`, `c676cce91658f9568aaf264a416211e2782735b7`):** `5` SWA layers (`W=2048`, `32Q/8KV`, `head_dim=128`, `H=6,656`, `I=19,968`, `58` tensors = `2.556B` 2D params), `target_layer_ids=[1, 13, 25, 37, 49]` post-layer taps fused via `encoder.fc [6656, 33280]` (`+ output_norm_enc`), `block_size=16`, `mask_token_id=201818`, `0`-shift standard `RMSNorm(1e-5)`, and `100%` `BANDED_HEAD` aliasing (`0 B` duplicate vocab).

### Pinned `llama.cpp` Baseline on `RX 6900 XT` (`16 GB` `hip/gfx1030`) ([`llamacpp-muse-baseline.json`](receipts/p0/llamacpp-muse-baseline.json))

Tested `llama.cpp 1.1.0-dev` (`build 69`, `commit 09f5f6d`) with `meta-models/Muse-Glimmer-30B-GGUF` (`b44f1072cf75e918a1b82a3a17b45c4389b076e7`: `Q4_K_M` `15.61 GiB` + `DFlash` `1.52 GiB` + `mmproj` `1.30 GiB`, `-ctk q8_0 -ctv q8_0 -fa on`):

| Case | Result | Peak VRAM | Peak GTT Spill | `pp512` / `pp2048` (`tok/s`) | `tg128` (`tok/s`) | `Joules/tok` | Max Junc |
|---|---|---:|---:|---:|---:|---:|---:|
| **`4K` Text-Only (`-ngl 99 -fit off`)** | Loaded w/ massive GTT spill | `15,586 MiB` | **`15,295 MiB`** | `452.20` / `493.39` | `25.65` (`pp512`), `14.21` (`pp2048`), `24.66` (`T=1`) | `11.36` / `19.96` / `11.52` | `92°C` |
| **`64K` `+ DFlash + mmproj` (`-ngl 99 -fit off`)** | **OOM Crash (`rc=1`)** | `16,152 MiB` | `15,850 MiB` | `—` | `—` | `—` | `54°C` |
| **`4K` Text-Only (`-fit on`)** | Loaded (`CPU`-split) | `15,171 MiB` | `20.1 MiB` | `418.54` / `477.66` | `18.89` (`T=0`), `18.43` (`pp2048`), `18.88` (`T=1`) | `11.39` / `18.28` / `11.28` | **`94°C`** |
| **`4K` `+ DFlash` (`-fit on`)** | **OOM Fail (`rc=1`)** (`dflash` `1,543 MiB`) | `15,112 MiB` | `20.1 MiB` | `—` | `—` | `—` | `53°C` |
| **`4K` `+ DFlash + mmproj` (`-fit on`)** | **OOM Abort (`rc=-6`)** (`mmproj` `1,335 MiB`) | `15,865 MiB` | `15,406 MiB` | `—` | `—` | `—` | `49°C` |
| **`64K` `+ DFlash + mmproj` (`-fit on`)** | **OOM Abort (`rc=-6`)** (`mmproj` `1,335 MiB`) | `15,860 MiB` | `13,508 MiB` | `—` | `—` | `—` | `47°C` |

**Baseline Conclusion:** Official `llama.cpp` GGUFs cannot run `Muse-Glimmer-30B + DFlash` or `+ mmproj` on a `16 GB` `RX 6900 XT` (even with `--fit on`), and `4K` text-only already saturates VRAM (`15.17–15.59 GiB`), spilling or partial-offloading at `14.2–25.7 tok/s` and `11.3–20.0 J/tok`.

### `Muse-Glimmer-30B-idp-v2-v0.8.pdx` `64K` Static Arena Ledger ([`muse-ledger-64k.json`](receipts/p0/muse-ledger-64k.json))

| Slab | `4096`-Aligned Extent (`B`) | Size (`MiB` / `GiB`) | Notes |
|---|---:|---:|---|
| `HEADER_AND_DIR` + `SPINE` | `12,849,152` | `12.25 MiB` | Norms + `FWHT-128` `@transform` diagonals |
| `BANDED_HEAD` | `1,074,380,800` | `1.001 GiB` | Untied `202,048 x 6,656` (`Hot-32K Q6` + `Cold rate=10`), aliased `100%` by `DFlash` |
| `TRELLIS_TRUNK` (`52L`, **`3.032 bpw`**) | `9,594,437,632` | `8.936 GiB` | `k/v_proj` `rate=16`, `q/gate/o` `rate=13`, Global+Edge `FFN` `rate=12`, SWA `FFN` `rate=11` |
| `MTP_DFLASH_16` (`5L`, **`3.202 bpw`**) | `1,024,573,440` | `0.954 GiB` | `encoder.fc` `rate=14`, `q/k/v/o` `rate=13`, `FFN` `rate=12` |
| `HYBRID_STATE` (`64K` `Q8_0`) | `603,979,776` | `576.00 MiB` | `13` Global `64K` (`442.3 MiB`) + `39` SWA `4K` (`82.9 MiB`) + `5L` `DFlash` `4K` (`42.5 MiB`) + rollback/ckpt |
| `SCRATCHPAD` | `268,435,456` | `256.00 MiB` | `M=16` verify + `[16, 5, 6656]` tap buffers + `M=512` prefill workspace |
| **Total `file_bytes` / `arena_bytes`** | **`11,647,049,728` / `12,221,689,856`** | **`10.847 GiB` / `11.382 GiB`** | **`1.468 GiB` below `12.85 GiB` cap (`1.383 GiB` below `27B` envelope)**; co-resident w/ `.pdxv` (`1.106 GiB`) = **`12.488 GiB`** (`<= 12.765 GiB`, `0 B` GTT spill) |

---

## 3. Six-Model Vision Tower Audit & `.pdxv v1` Ledgers (`V8-P0.3`)

Receipts: [`vision-towers-audit.json`](receipts/p0/vision-towers-audit.json), [`vision-ledgers.json`](receipts/p0/vision-ledgers.json), and [`docs/v0.8/pdxv-spec.md`](pdxv-spec.md).

- **Shared Operators vs Distinct Checkpoints (`Qwen3.5-9B / 27B / Qwen4-35B-A3B`):** While `Qwen3.5-9B`, `Qwen3.5-27B`, and `Qwen4-35B-A3B` share the exact `27L, H=1152, I=4304` `QWEN_MROPE_VIT` kernel geometry, `4 KiB` safetensors sample SHA-256 checks (`patch_embed.proj.weight`, `blocks.0.attn.qkv.weight`, `blocks.26.mlp.linear_fc2.weight`) confirmed all three carry distinct fine-tuned ViT weights (isolated to `1/4` shards on `9B`, `1/11` on `27B`, and `4/33` on `35B-A3B`). Each model therefore ships its own `.pdxv v1` sidecar (`FP32` compute mandate inside `VISION_ARENA`, `0 B` when `--vision` is omitted, `--vision-device` `[N_vis, d_model]` `BF16` cross-GPU handoff).

| Model | `.pdxv v1` File | Operator Family | Shards Needed (`index.json`) | File Size (`MiB`) | Static `VISION_ARENA` |
|---|---|---|---|---:|---:|
| `EmbeddingGemma-2-270M` | `EmbeddingGemma-2-270M-vision-v0.8.pdxv` | `GEMMA4_BIDIR_VIT` (`16L, 768`) | `1 / 1` (excludes audio) | `144.01` | **`208.01 MiB`** |
| `Qwen3.5-2B` | `Qwen3.5-2B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` (`24L, 1024`) | `1 / 1` | `249.03` | **`377.03 MiB`** |
| `Qwen3.5-9B` | `Qwen3.5-9B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` (`27L, 1152`) | **`1 / 4`** (`3.10 GiB`) | `342.08` | **`470.08 MiB`** |
| `Qwen3.5-27B` | `Qwen3.5-27B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` (`27L, 1152`) | **`1 / 11`** (`2.00 GiB`) | `345.53` | **`473.53 MiB`** |
| `Qwen4-35B-A3B` | `Qwen4-35B-A3B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` (`27L, 1152`) | **`4 / 33`** (`~19.7 GiB` vs `105.9 GiB`) | `335.19` | **`463.19 MiB`** |
| `Muse-Glimmer-30B` | `Muse-Glimmer-30B-vision-v0.8.pdxv` | `PE_VIT` (`50L, 1536`) | `2 / 2` | `972.33` | **`1,132.33 MiB`** |
