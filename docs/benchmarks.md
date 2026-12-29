# Benchmarks, Hardware Support Matrix & Compression Fidelity

This document consolidates the hardware qualification tiers, static VRAM sizing, throughput and `Joules/tok` receipts, and `BF16` / `GGUF` compression-fidelity summaries across Paradox Engine releases. Raw JSON receipts live under [`benchmarks/`](benchmarks/) and per-release `docs/v0.*/receipts/`.

---

## Warm tool turns

On Qwen3.5-9B, each task primes its opening request and then times a two-turn `pdxh` session through tool execution, citation verification and client exit. The three tasks read JSON, prose and code. All six candidate sessions succeeded. Totals use one timed session per task for v0.9.5 and the mean of three Radeon or two Pascal rotations for the v0.9.4 baseline. The rebuilt v0.9.1 benchmark client reproduced all six opening request hashes.

| GPU and capacity | Baseline | v0.9.5 | Reduction in time |
| --- | ---: | ---: | ---: |
| RX 6900 XT, 128K | 5.142 s | 2.918 s | 43.3% |
| GTX 1070 FE, 64K | 14.749 s | 6.893 s | 53.3% |

Exact repeats reuse state on the GPU, and a prefix cache avoids tokenizing unchanged text. For growing transcripts, a 64-row checkpoint preserves the FP32 accumulator to reproduce the original 512-row computation. These tasks replayed 31–36 prior tokens on Radeon and 15–20 on Pascal. An edited prefix, a short suffix or an unsafe ring position can require more replay.

The gains apply to these warm tasks. On the populated 128K Radeon panel, K=6 measured 137.26 tokens/s against 137.28 for the installed v0.9.4 control. K=4 measured 130.38, below the historical 137.48 target. Cold requests still launched a full 512-row tile. Median cold server prefill time rose from 272.62 to 272.67 ms on Radeon and from 882.87 to 886.05 ms on Pascal across 12 paired prompts per GPU.

## Hardware Support Matrix (`L6` Physically Qualified, `L2` Silicon Bringup vs `L1` Cross-Compiled)

The [v0.9.4 build audit](v0.9.4/receipts/b/packaged-isa.json) covers five CUDA and five Wave32 HIP targets. It found zero spills, unmasked CUDA warp operations, or forbidden `DT_NEEDED` libraries. The `support_level` in each architecture profile (`../profiles/<arch>.json`) records how far testing has progressed on physical hardware. See the [hardware qualification guide](hardware-qualification.md) to test another GPU with `paradox-probe v0.2.8`.

| Tier | Backend | Architecture (`PARADOX_ARCH`) | Hardware / Verification Status |
|---|---|---|---|
| **Physically Qualified (`L6`)** | `cuda` | `sm_61` (`NVIDIA Pascal`) | End-to-end silicon qualification on **NVIDIA GeForce GTX 1070 FE (`8 GiB`)**: `Qwen3.5-2B` (`64K`, `137.8 tok/s` `Hot K=4`, `4.889 W` `P8` resident with `.pdxv` + `10/10` exact cold wakes), `Qwen3.5-9B` (`64K` default, `128K` headless text), `EmbeddingGemma-2-270M` (`8K` + `.pdxv`), `3`-model `.pdxv v1` co-residency, synthetic `Muse + DFlash` `L3`, cross-GPU `--vision-device` offload (`0`-ULP parity), and `KL(sm_61 \|\| gfx1030) = 1.68e-06` (`98.52%` bit-exact cross-backend logits). |
| **Physically Qualified (`L6`)** | `hip` | `gfx1030` (`AMD RDNA2`, Wave32) | End-to-end silicon qualification on **AMD Radeon RX 6900 XT (`16 GiB`)**: `Gemma-4-12B-it` (`256K` + `GEMMA4_UNIFIED_MM`), `Muse-Glimmer-30B` (`64K`, `12.59 GiB`, `13.70 GiB` co-resident with `PE_VIT`), `Qwen4-35B-A3B` + `PDXE_HOST_Q6`/`Q4` (`64K`), `Qwen3.5-27B` (`64K`), `Qwen3.5-9B` (`128K` default), `Qwen3.5-2B` (`64K`, `371.3 tok/s` `Hot K=4`), `EmbeddingGemma-2-270M` (`8K`), `6`-model `.pdxv v1` sidecar co-residency (`0 B` GTT spill), `--coexist` stress, dual-GPU `1070 + 6900 XT` offload, and `Joules/tok` telemetry (independently reproduced at `L4` on external `RX 6900 XT` host in [#1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1#issuecomment-7574374305)). |
| **Silicon Bringup Verified (`L2`)** | `hip` | `gfx1201` (`AMD RDNA4` Navi 48, Wave32) | Independent on-silicon `paradox-probe v0.2.2 --suite bringup` verification on **AMD Radeon RX 9070 XT (`16 GiB`)** ([#1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1#issuecomment-7574374305)): `7/7` primitive tests PASS (`0`-bit `1MAD`/trellis `8..16`, `Q6`, `FP16`/`BF16`, `GDN` rollback, causal split-KV, HIP Graph capture/replay; `0`-ULP `FWHT-128` `Q8` projections) and `556.7–609.6 GB/s` GDDR6 bandwidth; awaiting `--suite qualify` model run for `L4+`. |
| **Cross-Compiled (`L1`)** | `cuda` | `sm_75` (Turing), `sm_86` (Ampere), `sm_89` (Ada), `sm_120` (Blackwell) | Cross-compiled zero-spill binary targets and architecture profiles shipped and ISA-audited in CI (`0` spills, `0` unmasked warp collectives); awaiting independent on-silicon verification via `paradox-probe` ([guide](hardware-qualification.md)). |
| **Cross-Compiled (`L1`)** | `hip` | `gfx1031` (Navi 22), `gfx1100` (Navi 31), `gfx1101` (Navi 32) | Cross-compiled Wave32 (`-mno-wavefrontsize64`) zero-spill binary targets and architecture profiles shipped and ISA-audited in CI (`0` spills); awaiting independent on-silicon verification via `paradox-probe` ([guide](hardware-qualification.md)). |

---

## `Qwen3.5-9B` Context Sizing (`v0.9.3+`)

| Launch option | Text arena | Recommended use |
|---|---:|---|
| `--ctx-size 32768` | `4.81 GiB` (`5,169,451,008 B`) | Multi-process coexistence and original `32K` baseline comparisons |
| `--ctx-size 65536` | `5.47 GiB` (`5,875,675,136 B`) | `8 GiB` GPUs (default on `sm_61`) and clients requiring `>= 64,000` tokens |
| `--ctx-size 131072` | `6.80 GiB` (`7,302,000,640 B`) | `16 GiB` GPUs (default on `gfx1030`) and long coding-agent / retrieval sessions |

Allow additional headroom for the display driver, desktop compositor, and optional `.pdxv` vision sidecar (`0.46 GiB`). See [client configuration and context discovery](harnesses.md#qwen35-9b-context).

---

## Qualified Model Manifest & Throughput ([`../manifests/models.json`](../manifests/models.json))

The Qwen rows report throughput at the original manifest depths on `L6` hardware (`Qwen3.5-9B` rates below were measured at `32K`). `Muse-Glimmer-30B` includes both the short `v0.8.0` sweep (`8` prose prompts of `342–366` tokens and `8` ATEM prompts of `759–826` tokens, generating `128` tokens each; combined rates divide total tokens by total decode time) and the populated-depth `v0.8.1` benchmarks. `Gemma-4-12B-it` (`v0.9.0`) reports thermally paced `--coexist` `pp512`/`tg64` rates across `4K`–`256K` on `RX 6900 XT`. For `EmbeddingGemma-2-270M`, [paired native tests](v0.7/embeddinggemma2/p2-results.md) measured `3.57×` (`GTX 1070`) and `1.72×` (`RX 6900 XT`) the fastest quality-qualified `GGUF` `768d` indexing rates.

| Model ID | VRAM Tier | Container | Max Context | Single Arena | Ordinary `K=0` Greedy | Verified `Hot K*` Speculative |
|---|---|---|---:|---:|---|---|
| **`Qwen3.5-2B-idp-v2-v0.6`** | **`4 GB+`** | `.pdx v2` (`1.01 GB`, tied head + `1L` MTP) | **`65,536`** | **`1.84 GB` (`1.72 GiB`)** | `67.7 tok/s` (`GTX 1070`, `64K`) · `153.4 tok/s` (`RX 6900 XT`, `64K`) | **`K=4` greedy (`tg128`):** `137.78 tok/s` (`GTX 1070`, `0.8847 J/tok`) · `371.30 tok/s` (`RX 6900 XT`, `0.5846 J/tok`) · **`K=6` `T=0.6`:** `143.91 tok/s` (`GTX 1070`, est. `0.8470 J/tok`) · `349.69 tok/s` (`RX 6900 XT`, est. `0.6208 J/tok`) |
| `Qwen3.5-9B-idp-v2-v0.5.1` | `8 GB+` | `.pdx v2` (`3.70 GB`) | `131,072` | `5.17–7.30 GB` (`4.81–6.80 GiB`) | `28.66 tok/s` (`GTX 1070`, `32K`) · `71.09 tok/s` (`RX 6900 XT`, `32K`) | `71.79 tok/s` greedy / `72.11 tok/s` `T=0.6` (`GTX 1070`) · `223.00 tok/s` greedy / `215.14 tok/s` `T=0.6` (`RX 6900 XT`) |
| `Gemma-4-12B-it-idp-v2-v0.9` | `12 GB+` | `.pdx v2` (`8.97 GB`, `Gemma4MTP`) + `.pdxv` (`105 MB`) | `262,144` | `10.57 GB` (`9.84 GiB` @ `256K`) | `18.92` (`4K`) · `18.14` (`32K`) · `15.91` (`128K`) · `13.48 tok/s` (`256K`) (`RX 6900 XT`, `--coexist`) | **`K=4` (`tg64`, `--coexist`):** `30.32 tok/s` @ `5.09 J/tok` (`4K`) · `59.75 tok/s` @ `2.92 J/tok` (`32K`) · `20.74 tok/s` @ `8.01 J/tok` (`128K`) (`RX 6900 XT`; `--spec-depth auto` disables draft @ `256K`) |
| `Qwen3.5-27B-idp-v2-v0.5.1` | `16 GB+` | `.pdx v2` (`10.77 GB`) | `65,536` | `13.71 GB` (`12.76 GiB`) | `23.24 tok/s` (`RX 6900 XT`, `64K`) | `63.33 tok/s` greedy / `58.12 tok/s` `T=0.6` (`RX 6900 XT`, `64K`; `93.19 tok/s` @ `4K`) |
| `Qwen4-35B-A3B-idp-v2-v0.5` | `16 GB+` | `.pdx v2` (`12.42 GB`) + **CPU-RAM** `Q6` (`16.64 GB`) or `Q4` (`11.52 GB`) `.pdxe` (`--pdxe-vram` needs `>= 24 GiB`) | `65,536` | `13.68 GB` (`host`) · `25.20 GB` (`Q4 --pdxe-vram`) | `79.54 tok/s` (`RX 6900 XT`, `64K`) | `148.89 tok/s` greedy @ `1.34 J/tok` (`RX 6900 XT`, `64K`; `171.97 / 241.6 tok/s` thinking / non-thinking `--serve`) |
| `Muse-Glimmer-30B-idp-v2-v0.8` | `16 GB+` | `.pdx v2` (`12.06 GiB`, `5L` `MTP_DFLASH_16`) + optional `PE_VIT` `.pdxv` (`1.11 GiB`) | `65,536` | `12.59 GiB` (`text`) · `13.70 GiB` (`+PE_VIT`) | `20.24 tok/s` (prose) / `17.26 tok/s` (ATEM) / `18.63 tok/s` (combined) · `17.42` (`4K`) · `9.68` (`32K`) · `6.42` (`64K`) (`RX 6900 XT`) | `26.06 tok/s` (prose) / `20.17 tok/s` (ATEM) / `22.74 tok/s` (combined, `Hot K=4`) · `23.73` (`4K`, `24.19` `T=0.6`) · `21.56` (`32K`, `22.21` `T=0.6`) · `11.82` (`64K`, `11.51` `T=0.6`) (`RX 6900 XT`) |

---

## Compression Fidelity & Downstream Task Quality ([`quality-evaluation.md`](quality-evaluation.md))

> **Note on "Lossless" Terminology:** Ahead-of-time `.pdx v2` IDP-Trellis weight compression (`2.77–4.14 bpw`) is **lossy** relative to the `16.00 bpw` `BF16` checkpoint. "Lossless" in Paradox Engine refers specifically to **speculative verification** (`Hot K=6` / `K=4`, `Gemma4MTP`, `MTP_DFLASH_16`, which preserve the exact target token distribution of `K=0` decode) and **`.pdx v1 -> v2` container transcoding** (`0` weight/scale bit changes).

Full rate-distortion baselines against `BF16` and `llama.cpp` `GGUF` (`UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-IQ4_XS`, `UD-Q4_K_M`) and reproduction scripts are published in [`quality-evaluation.md`](quality-evaluation.md) and [`benchmarks/quality-evaluation.json`](benchmarks/quality-evaluation.json):

| Model / Sidecar | Effective `bpw` | Sealed `16,384`-Tok `KL(BF16 \|\| PDX)` | High-Conf Flips (`p > 0.90`) | `WikiText-2` PPL (`ctx=512`) | OpenAI `HumanEval` (`164/164` `pass@1`) | OpenAI `GSM8K` (`test[0:100]` EM) | `ToolUse-24` Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-2B-idp-v2-v0.6` (`1.01 GB`)** | `4.14 bpw` | `0.01615` mean / `0.00026` median | **`0 / 11,560` (`0.000%`)** | — (see [`v0.6/results.md`](v0.6/results.md)) | — | — | — |
| `Qwen3.5-9B-idp-v2-v0.5.1` (`3.70 GB`) | `3.12 bpw` | `0.01850` nats | `4 / 13,182` (`0.030%`) | `9.48` (`gfx1030` & `sm_61`) | `81.71%` (`134/164`) | `93.00%` (`93/100`) | `100.00%` (`24/24`) |
| `Gemma-4-12B-it-idp-v2-v0.9` (`8.97 GB`) | `~5.8 bpw` | `0.02197` (`0.02206` `gfx1030`) | `20 / 12,519` (`0.160%`) | — (see [`v0.9/p1r-results.md`](v0.9/p1r-results.md)) | — | — | — |
| `Qwen3.5-27B-idp-v2-v0.5.1` (`10.77 GB`) | `3.11 bpw` | `0.01173` nats | `0 / 12,552` (`0.000%`) | `7.72` | `94.51%` (`155/164`) | `98.00%` (`98/100`) | `100.00%` (`24/24`) |
| `Qwen4-35B-A3B` + `PDXE_HOST_Q6` (`12.42 + 16.64 GB`) | `2.77 bpw` | `0.05954` mean / `0.00050` median | `47 / 12,330` (`0.381%`) | `7.79` | `90.24%` (`148/164`) | `100.00%` (`100/100`) | `95.83%` (`23/24`) |
| `Qwen4-35B-A3B` + `PDXE_HOST_Q4` (`12.42 + 11.52 GB`) | `2.77 bpw` | — (`+0.00115` nats NLL vs `Q6`) | — | `7.80` (`+0.009` vs `Q6`) | `90.85%` (`149/164`) | `98.00%` (`98/100`) | `100.00%` (`24/24`) |
| `Muse-Glimmer-30B-idp-v2-v0.8` (`12.06 GiB`) | `3.477 bpw` (`2.452` DFlash) | `0.03414` mean / `0.01898` median | `0 / 6,139` (`0.000%`) | — (see [`v0.8/results.md`](v0.8/results.md)) | — | — | — |

### Multimodal Sidecar Fidelity & Cross-Version Methodology Notes

- **Incremental `.pdxv v1` Vision Sidecar `KL` (`v0.8.0`):** `Mean KL(BF16 ViT || PDXV)` on the fixed `.pdx` trunk (`1,024` assistant positions each, `<= 0.0250` nats sidecar gate; distinct from full-teacher `BF16 -> PDX + PDXV` KL) measured `0.00152` (`Qwen3.5-2B`), `0.00167` (`Qwen3.5-9B`), `0.00163` (`Qwen3.5-27B`), `0.02028` (`Qwen4-35B-A3B`), and `0.00780` (`Muse-Glimmer-30B`). The separate [v0.8.0 Muse full-teacher comparison](v0.8/receipts/p3/multimodal-fidelity.json) measured `0.08965` nats.
- **MRL Multimodal & Code Retrieval (`EmbeddingGemma-2-270M`):** Text/code calibration scored `78.9204` across 12 `MTEB(Code, v1)` tasks (`0.3497` below `BF16`, `0.6045` above `Q4_0`; [`v0.7/embeddinggemma2/p1-results.md`](v0.7/embeddinggemma2/p1-results.md)). Adding `GEMMA4_BIDIR_VIT` preserved `|Delta nDCG@10| <= 0.00474` across `768 / 512 / 256 / 128` MRL dimensions ([`v0.8/p3-results.md`](v0.8/p3-results.md)).
- **Source-Verified Retrieval (`v0.9.4`):** Opt-in `lookup` and `Qwen3.5-9B` shared-prefix `copy` benchmarks at `128K` context (`0` false-positive unverified emissions across sealed replays) are documented in [`v0.9.4/results.md`](v0.9.4/results.md) and [`harnesses.md`](harnesses.md#source-verified-retrieval).
- **Cross-Version Errata (`v0.8.1`):** See [`v0.8/errata-v0.8.1.md`](v0.8/errata-v0.8.1.md) for `v0.8.0` methodology errata, populated-depth `Muse-Glimmer-30B` decode measurements, and the `V1a` HTTP image-embedding re-index advisory (text-only embeddings unaffected).
