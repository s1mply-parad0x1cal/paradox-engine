# Paradox Engine (`paradox-inference v0.9.0`)

![Paradox Workbench in standby, with a striped amber sun above teal mountain contours and Qwen3.5 9B selected in Pi](docs/images/paradox-workbench.png)

Paradox Engine serves Gemma 4 12B IT, Qwen chat models, Muse-Glimmer-30B (`ATEM` + `DFlash`), and EmbeddingGemma 2 text and code embeddings—with optional companion `.pdxv v1` vision sidecars—on NVIDIA CUDA and AMD HIP. Each worker loads a PDX v2 image into one static GPU arena (plus one static `VISION_ARENA` when `--vision` is enabled). The optional Rust Wayland HUD and workbench use shared CPU memory and open no GPU devices.

## New in v0.9.0

**Gemma 4 12B IT** accepts text, images and speech in one request. The decoder and its four-layer assistant share a 262,144-token context. On a 16 GiB RX 6900 XT the two static arenas together use just under 10 GiB. The [native evaluation](docs/v0.9/p2-results.md) measured 0.022065 nats mean KL against BF16. Greedy decoding with and without four speculative drafts produced identical results across 40,960 tokens.

At 32K, four drafts improved throughput from 18.14 to 59.75 tokens/s on the paced 64-token test. At 256K, ordinary greedy decoding was faster at 13.48 versus 10.12 tokens/s. These are single samples on repeated inputs. See the [depth measurements](docs/v0.9/p2-results.md#populated-context-and-energy) before choosing a draft length.

The Workbench and HUD show the requested visual budget and audio duration. Disconnected streams now leave a terminal receipt. Probe 0.2.8 adds a synthetic Gemma image and audio check.

## New in v0.8.2

- **Muse prefix reuse.** Muse now sums attention scores in the same order across prefill chunk sizes. This fixes a case where a cached conversation stopped earlier than a fresh replay. The [cache investigation](docs/v0.8.2/p2a-trace-and-cache-report.md) covers 159 comparisons, including cache reuse and cases where the worker rebuilt the prefix.
- **Decoder and vision kernels.** Muse groups four query heads in one Wave32 workgroup for greedy and K=4 global attention on gfx1030. The Muse and Qwen vision encoders use padded shared-memory tiles on CUDA and HIP. Both changes preserve the existing model files and arena sizes.
- **Vision placement.** On a 16 GB RX 6900 XT, serving Muse with its vision encoder on the same GPU left about 862 MiB free during the [initial measurements](docs/v0.8.2/receipts/a2/multimodal-stage-trace.json). If the GPU also drives a desktop, use `--vision-device` with the PCI address of a second supported GPU to leave more room for other applications.
- **Linux packages.** The [Ubuntu 22.04 build guide](tools/release/README.md) lists the shorter archive names, four verified evaluation panels and steps to reproduce a build. The model files and `paradox-probe v0.2.7` remain compatible.

## New in v0.8.1

- **Multimodal & Speculative Correctness (`V1a`, `V1b`, `R1–R5`, `V1d/V1e`):** Shared CLI/HTTP `/v1/embeddings` image token-span layout (`V1a`; re-embed `v0.8.0` HTTP image-derived index rows on `v0.8.1`, text-only unaffected), zero-arena-growth immutable per-layer `LN1` ViT snapshot fixing multi-tile K/V read-after-write across `PE_VIT`, `QWEN_MROPE_VIT`, and `GEMMA4_BIDIR_VIT` (`V1b`; `359` CUDA / `531` Wave32 HIP zero-spill kernels), `M=1..16` Muse greedy argmax bounds + reconciled `--dump-arena-map` (`R2/R3`), chunked prefill final-row indexing (`R1`), server checkpoint invalidation & fresh-snapshot benchmark prefix restore (`R4`), explicit `T=0` greedy penalties (`R5`), and exact PCI BDF `--vision-device` offload attribution + worker `J/image` (`V1d/V1e`).
- **4-Panel Public Tarball Reproducibility (`M1`) & Errata:** Clean-checkout Ubuntu 22.04 LTS release packaging (`GLIBC <= 2.34`) parameterized solely on 4 SHA-256-verified evaluation panels. See [`docs/v0.8.1/results.md`](docs/v0.8.1/results.md) and [`docs/v0.8/errata-v0.8.1.md`](docs/v0.8/errata-v0.8.1.md).

## New in v0.8.0

- **`Muse-Glimmer-30B-idp-v2-v0.8` (`12.06 GiB` `.pdx v2`, `64K` `12.59 GiB <= 12.60 GiB` arena):** `52`-layer `3.477 bpw` trunk + `5`-layer `2.452 bpw` `MTP_DFLASH_16` block-diffusion drafter (`0.0341` nats sealed `16,384`-token `KL(BF16 || PDX)`, `0 / 6,139` `p > 0.90` flips, `0 / 40,960` greedy `K=0` vs `Hot K*=4` divergences, `36/36` ring-wrap rollbacks), native `ATEM` `reasoning_effort` (`low|medium|high|xhigh`) and `<|call|>` tool-call protocol, and `--vision` `PE_VIT` co-residency inside `13.70 GiB <= 13.75 GiB` on a single `16 GB` GPU (`0 B` GTT spill).
- **Additive `.pdxv v1` Companion Vision Sidecars Across All 6 Models:** Zero overhead when `--vision` is omitted (`alloc=1, free=1`); single-GPU co-residency (`alloc=2, free=2`, `0 B` GTT spill) across all 6 models on `RX 6900 XT` and 3 models on `GTX 1070 FE`; and cross-GPU `--vision-device <BDF>` offload (`0`-ULP visual token parity, `32/32` exact greedy token match, `alloc=1, free=1` on trunk GPU).
- **Air-Gapped Multimodal `/v1/chat/completions` & `/v1/embeddings`:** In-tree `PNG` / `JPEG` / `VP8`+`VP8L` `WebP` decode (`0` external image library `DT_NEEDED`, `250,000`-run ASan+UBSan libFuzzer soak PASS), strict `data:image/{png,jpeg,webp};base64,...` SSRF guard (`0` outbound sockets), `SHA-256` image-digest multi-turn prefix-cache reuse, `paradox-ui v0.8.0` (`16`-bin `DFlash` histogram + `[IMG n | vit ms | J/img]` telemetry), and `paradox-probe v0.2.7` (`--with-vision`). See [`docs/v0.8/results.md`](docs/v0.8/results.md).

---

## Hardware Support Matrix (`L6` Physically Qualified, `L2` Silicon Bringup vs `L1` Cross-Compiled)

The [v0.8.2 baseline build audit](docs/v0.8.2/receipts/a3/jammy.json) covers five CUDA and five Wave32 HIP targets. It found zero spills, unmasked CUDA warp operations or forbidden `DT_NEEDED` libraries. The `support_level` in each architecture profile records how far testing has progressed on hardware. See the [hardware qualification guide](docs/hardware-qualification.md) to test another GPU with `paradox-probe v0.2.7`.

| Tier | Backend | Architecture (`PARADOX_ARCH`) | Hardware / Verification Status |
|---|---|---|---|
| **Physically Qualified (`L6`)** | `cuda` | `sm_61` (`NVIDIA Pascal`) | End-to-end silicon qualification on **NVIDIA GeForce GTX 1070 FE (`8 GiB`)**: `Qwen3.5-2B` (`64K`, `137.8 tok/s` `Hot K=4`, `4.889 W` `P8` resident with `.pdxv` + `10/10` exact cold wakes), `Qwen3.5-9B` (`32K`), `EmbeddingGemma-2-270M` (`8K` + `.pdxv`), `3`-model `.pdxv v1` co-residency, synthetic `Muse + DFlash` `L3`, cross-GPU `--vision-device` offload (`0`-ULP parity), and `KL(sm_61 \|\| gfx1030) = 1.68e-06` (`98.52%` bit-exact cross-backend logits). |
| **Physically Qualified (`L6`)** | `hip` | `gfx1030` (`AMD RDNA2`, Wave32) | End-to-end silicon qualification on **AMD Radeon RX 6900 XT (`16 GiB`)**: `Muse-Glimmer-30B` (`64K`, `12.59 GiB`, `13.70 GiB` co-resident with `PE_VIT`), `Qwen4-35B-A3B` + `PDXE_HOST_Q6`/`Q4` (`64K`), `Qwen3.5-27B` (`64K`), `Qwen3.5-9B` (`32K`), `Qwen3.5-2B` (`64K`, `371.3 tok/s` `Hot K=4`), `EmbeddingGemma-2-270M` (`8K`), `6`-model `.pdxv v1` sidecar co-residency (`0 B` GTT spill), `--coexist` stress, dual-GPU `1070 + 6900 XT` offload, and `Joules/tok` telemetry (independently reproduced at `L4` on external `RX 6900 XT` host in [#1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1#issuecomment-7574374305)). |
| **Silicon Bringup Verified (`L2`)** | `hip` | `gfx1201` (`AMD RDNA4` Navi 48, Wave32) | Independent on-silicon `paradox-probe v0.2.2 --suite bringup` verification on **AMD Radeon RX 9070 XT (`16 GiB`)** ([#1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1#issuecomment-7574374305)): `7/7` primitive tests PASS (`0`-bit `1MAD`/trellis `8..16`, `Q6`, `FP16`/`BF16`, `GDN` rollback, causal split-KV, HIP Graph capture/replay; `0`-ULP `FWHT-128` `Q8` projections) and `556.7–609.6 GB/s` GDDR6 bandwidth; awaiting `--suite qualify` model run for `L4+`. |
| **Cross-Compiled (`L1`)** | `cuda` | `sm_75` (Turing), `sm_86` (Ampere), `sm_89` (Ada), `sm_120` (Blackwell) | Cross-compiled zero-spill binary targets and architecture profiles shipped and ISA-audited in CI (`0` spills, `0` unmasked warp collectives); awaiting independent on-silicon verification via `paradox-probe` ([guide](docs/hardware-qualification.md)). |
| **Cross-Compiled (`L1`)** | `hip` | `gfx1031` (Navi 22), `gfx1100` (Navi 31), `gfx1101` (Navi 32) | Cross-compiled Wave32 (`-mno-wavefrontsize64`) zero-spill binary targets and architecture profiles shipped and ISA-audited in CI (`0` spills); awaiting independent on-silicon verification via `paradox-probe` ([guide](docs/hardware-qualification.md)). |

---

## Key Architecture Highlights

- **Unified `.pdx v2` Format ([`docs/v0.5/pdx-v2-spec.md`](docs/v0.5/pdx-v2-spec.md)):** Self-describing 4,096-byte page-aligned weight & state slabs (`SPINE`, single tied or untied `BANDED_HEAD`, `TRELLIS_TRUNK`, optional `EXPERT_BANK`, `HYBRID_STATE`, `SCRATCHPAD`), generic layer opcode descriptors (`STD_RESIDUAL_1S`, `HYPER_RESIDUAL_4x2048_R256`, `GDN_1_1`, `GDN_2_1`, `GDN_3_1`, `GQA_4_1`, `GQA_6_1`, `QSA_8_1_IDX4`, `FFN_DENSE_SWIGLU`, `MOE_256_8_1`, `ENGRAM_8B_8T`, `MTP_DENSE_1L`, `MTP_GRAFT_1L`), compact `544 B` 2-head `KvRow2`, and family/normalizer metadata (`qwen35` / `qwen4`).
- **Single GPU Arena & Zero Runtime Allocations:** Allocates one contiguous device buffer (`cudaMalloc` / `hipMalloc`, `alloc=1, free=1`), zero post-init GPU allocations, zero GTT spill (`0 B` `drm-memory-gtt` growth on AMD HIP), and zero host repacking across CUDA & HIP.
- **Flexible `.pdxe` Engram Sidecar Residency (`Qwen4-35B-A3B`, `v0.5.3`):** Supports both `PDXE_HOST_Q6` (`16.64 GB`, `104 B/row`) and compact `PDXE_HOST_Q4` (`11.52 GB`, `72 B/row`, `+0.009` `WikiText-2` PPL) across four runtime modes (`--pdxe-mode <host|demand-paged|vram|auto>`):
  - `host` (default on `16 GiB` GPUs): Pre-populated CPU `mmap` + single `2 MiB` pinned DMA buffer overlapped across Layer 0 (`0 B` GTT spill; requires `>= 18.5 GiB` `MemAvailable` for `Q6` or `>= 12.48 GiB` for `Q4`).
  - `demand-paged` (`--pdxe-demand-paged`): `MADV_RANDOM` OS page-cache paging requiring only `>= 512 MiB` `MemAvailable` (enabling `16 GB` RAM hosts and default WSL2 VMs on fast NVMe storage).
  - `vram` (`--pdxe-vram`): Extends the **single** `StaticArena` allocation (`alloc=1, free=1`) by `align4096(pdxe.data_bytes)` (`23.47 GiB` total `64K` arena with `Q4` on `24 GiB` GPUs; `28.24 GiB` with `Q6` on `>= 32 GiB` GPUs), unmaps the host `.pdxe` file after load (`0 B` runtime host RAM / `0 B` pinned DMA), and gathers `16` hash rows directly on-device (`0 B` timed H2D).
  - `auto`: Automatically selects `vram` whenever free VRAM fits the combined `.pdx + .pdxe` arena, else `host` if `MemAvailable` meets the sidecar floor, else `demand-paged`.
- **Lossless Stochastic `Hot K=6` Speculative Decoding & Hardened Loopback Serving:** On-device rejection sampling across `temperature >= 0`, `--coexist` desktop pacing, sub-`10 ms` client-disconnect abort recovery, multi-turn prefix checkpointing (`> 99%` reuse), OpenAI-compatible `reasoning_effort` + `preserve_thinking`, structured `tool_calls`, strict UTF-8/HTTP/NFC hardening, and continuous `libFuzzer + ASan/UBSan` coverage (`make fuzz`).
- **CUDA Loaded-Idle Residency & Power Tuning ([`docs/power-tuning.md`](docs/power-tuning.md)):** Empirical attribution and cold-wake qualification showing Pascal (`GTX 1070 FE`, `sm_61`, `580.196.07`) drops natively `P2 -> P8` (`4.894 W`) in `~23–50 s` with zero engine flags required, plus `590+` Ada/Blackwell guidance.
- **Wayland telemetry.** The worker publishes local beacons and events for the optional CPU-only UI. Decoder observation cost 0.30% in the original two-GPU replay. Encoder observation measured 0.505% on Pascal and −0.151% on RDNA2, within timing variation on Radeon. The UI recorded zero commits during five idle seconds. See [observer tests](docs/v0.7/embeddinggemma2/results.md).

---

## Qualified Model Manifest & Throughput ([`manifests/models.json`](manifests/models.json))

The Qwen rows report throughput at each model’s maximum qualified context on `L6` hardware. Muse includes the short v0.8.0 sweep and the populated-depth v0.8.1 benchmarks. The short sweep used eight prose prompts (342–366 tokens) and eight ATEM prompts (759–826 tokens), each generating 128 tokens. Combined rates use total tokens divided by total decode time.

| Model ID | VRAM Tier | Container | Max Context | Single Arena | Ordinary `K=0` Greedy (`tg128`) | Verified `Hot K*` Speculative (`tg128`) |
|---|---|---|---:|---:|---|---|
| **`Qwen3.5-2B-idp-v2-v0.6`** | **`4 GB+`** | `.pdx v2` (`1.01 GB`, tied head + `1L` MTP) | **`65,536`** | **`1.84 GB` (`1.72 GiB`)** | `67.7 tok/s` (`GTX 1070`, `64K`) · `153.4 tok/s` (`RX 6900 XT`, `64K`) | **`K=4` greedy:** `137.78 tok/s` (`GTX 1070`) · `371.30 tok/s` (`RX 6900 XT`) · **`K=6` `T=0.6`:** `143.91 tok/s` (`GTX 1070`, estimated `0.8470 J/tok`) · `349.69 tok/s` (`RX 6900 XT`, estimated `0.6208 J/tok`) |
| `Qwen3.5-9B-idp-v2-v0.5.1` | `8 GB+` | `.pdx v2` (`3.70 GB`) | `32,768` | `5.17 GB` | `28.66 tok/s` (`GTX 1070`) · `71.09 tok/s` (`RX 6900 XT`) | `71.79 tok/s` greedy / `72.11 tok/s` `T=0.6` (`GTX 1070`) · `223.00 tok/s` greedy / `215.14 tok/s` `T=0.6` (`RX 6900 XT`) |
| `Qwen3.5-27B-idp-v2-v0.5.1` | `16 GB+` | `.pdx v2` (`10.77 GB`) | `65,536` | `13.71 GB` | `23.24 tok/s` (`RX 6900 XT`, `64K`) | `63.33 tok/s` greedy / `58.12 tok/s` `T=0.6` (`RX 6900 XT`, `64K`) |
| `Qwen4-35B-A3B-idp-v2-v0.5` | `16 GB+` | `.pdx v2` (`12.42 GB`) + **CPU-RAM** `Q6` (`16.64 GB`) or `Q4` (`11.52 GB`) `.pdxe` (`--pdxe-vram` needs `>= 24 GiB`) | `65,536` | `13.68 GB` (`host`) · `25.20 GB` (`Q4 --pdxe-vram`) | `79.54 tok/s` (`RX 6900 XT`, `64K`) | `148.89 tok/s` greedy @ `1.34 J/tok` (`RX 6900 XT`, `64K`; `171.97 / 241.6 tok/s` thinking / non-thinking `--serve`) |
| `Muse-Glimmer-30B-idp-v2-v0.8` | `16 GB+` | `.pdx v2` (`12.06 GiB`, `5L` `MTP_DFLASH_16`) + optional `PE_VIT` `.pdxv` (`1.11 GiB`) | `65,536` | `12.59 GiB` (`text`) · `13.70 GiB` (`+PE_VIT`) | `20.24 tok/s` (`342–366` tok prose) / `17.26 tok/s` (ATEM) / `18.63 tok/s` (combined) · `17.42` (`4K` bench) · `9.68` (`32K` bench) · `6.42` (`64K` bench) (`RX 6900 XT`) | `26.06 tok/s` (`342–366` tok prose) / `20.17 tok/s` (ATEM) / `22.74 tok/s` (combined, `Hot K=4`) · `23.73` (`4K` bench, `24.19` `T=0.6`) · `21.56` (`32K` bench, `22.21` `T=0.6`) · `11.82` (`64K` bench, `11.51` `T=0.6`) (`RX 6900 XT`) |

---

## Compression Fidelity & Downstream Task Quality ([`docs/quality-evaluation.md`](docs/quality-evaluation.md))

> **Note on "Lossless" Terminology:** Ahead-of-time `.pdx v2` IDP-Trellis weight compression (`2.77–3.12 bpw`) is **lossy** relative to the `16.00 bpw` `BF16` checkpoint. "Lossless" in Paradox Engine refers specifically to **`Hot K=6` speculative verification** (which produces the exact same token distribution as `K=0` target decode) and **`.pdx v1 -> v2` container transcoding** (`0` weight/scale bit changes).

Full rate-distortion baselines against `BF16` and `llama.cpp` `GGUF` (`UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-IQ4_XS`, `UD-Q4_K_M`) and reproduction scripts are published in [`docs/quality-evaluation.md`](docs/quality-evaluation.md) and [`docs/benchmarks/quality-evaluation.json`](docs/benchmarks/quality-evaluation.json):

| Model / Sidecar | Effective `bpw` | Sealed `16,384`-Tok `KL(BF16 \|\| PDX)` | High-Conf Flips (`p > 0.90`) | `WikiText-2` PPL (`ctx=512`) | OpenAI `HumanEval` (`164/164` `pass@1`) | OpenAI `GSM8K` (`test[0:100]` EM) | `ToolUse-24` Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-2B-idp-v2-v0.6` (`1.01 GB`)** | `4.14 bpw` | `0.01615` mean / `0.00026` median | **`0 / 11,560` (`0.000%`)** | — (see [`docs/v0.6/results.md`](docs/v0.6/results.md)) | — | — | — |
| `Qwen3.5-9B-idp-v2-v0.5.1` (`3.70 GB`) | `3.12 bpw` | `0.01850` nats | `4 / 13,182` (`0.030%`) | `9.48` (`gfx1030` & `sm_61`) | `81.71%` (`134/164`) | `93.00%` (`93/100`) | `100.00%` (`24/24`) |
| `Qwen3.5-27B-idp-v2-v0.5.1` (`10.77 GB`) | `3.11 bpw` | `0.01173` nats | `0 / 12,552` (`0.000%`) | `7.72` | `94.51%` (`155/164`) | `98.00%` (`98/100`) | `100.00%` (`24/24`) |
| `Qwen4-35B-A3B` + `PDXE_HOST_Q6` (`12.42 + 16.64 GB`) | `2.77 bpw` | `0.05954` mean / `0.00050` median | `47 / 12,330` (`0.381%`) | `7.79` | `90.24%` (`148/164`) | `100.00%` (`100/100`) | `95.83%` (`23/24`) |
| `Qwen4-35B-A3B` + `PDXE_HOST_Q4` (`12.42 + 11.52 GB`) | `2.77 bpw` | — (`+0.00115` nats NLL vs `Q6`) | — | `7.80` (`+0.009` vs `Q6`) | `90.85%` (`149/164`) | `98.00%` (`98/100`) | `100.00%` (`24/24`) |
| `Muse-Glimmer-30B-idp-v2-v0.8` (`12.06 GiB`) | `3.477 bpw` (`2.452` DFlash) | `0.03414` mean / `0.01898` median | `0 / 6,139` (`0.000%`) | `—` (see [`docs/v0.8/results.md`](docs/v0.8/results.md)) | `—` | `—` | `—` |

The v0.8.0 incremental `.pdxv v1` sidecar `Mean KL(BF16 ViT || PDXV)` on the fixed `.pdx` trunk (`1,024` assistant positions each, `<= 0.0250` nats sidecar gate; distinct from full-teacher `BF16 -> PDX + PDXV` KL) measured `0.00152` (`Qwen3.5-2B`), `0.00167` (`Qwen3.5-9B`), `0.00163` (`Qwen3.5-27B`), `0.02028` (`Qwen4-35B-A3B`), and `0.00780` (`Muse-Glimmer-30B`). The separate [v0.8.0 Muse full-teacher comparison](docs/v0.8/receipts/p3/multimodal-fidelity.json) measured `0.08965` nats. `EmbeddingGemma-2-270M` `GEMMA4_BIDIR_VIT` MRL retrieval preserved `|Delta nDCG@10| <= 0.00474` across `768 / 512 / 256 / 128` dims ([`docs/v0.8/p3-results.md`](docs/v0.8/p3-results.md)). See [`docs/v0.8/errata-v0.8.1.md`](docs/v0.8/errata-v0.8.1.md) for `v0.8.0` errata (including the `V1a` HTTP image-embedding re-index advisory; text-only unaffected).

---

## Design Trade-offs vs. GGUF & Loopback Security Model

- **Compiled Hardware-Envelope Containers vs. General-Purpose `GGUF`:** `llama.cpp` / `GGUF` prioritizes broad model-architecture portability across hundreds of model families via general runtime dequantization. Paradox Engine intentionally makes the opposite trade: `.pdx v2` is an ahead-of-time compiled slab format paired with zero-spill architecture-specific kernel tiles (`ArchTraits` CUDA + Wave32 HIP). Supporting a new model architecture requires explicit `.pdx v2` block-descriptor opcodes and 10-target ISA spill qualification, in return for fitting full `64K` `27B` and `35B-A3B` + `Hot K=6` MTP inside a single `16 GiB` GPU allocation (`0 B` GTT spill, `148.89–241.6 tok/s` on `RX 6900 XT`).
- **Loopback-Only Server Surface & Continuous Fuzzing:** `paradox-run --serve` is designed as a zero-allocation (`0 B` post-init `RssAnon` growth) local inference worker behind a local router (such as `llama-swap`) or desktop agent, and **refuses to bind non-loopback interfaces** (`127.0.0.1` only). If exposing endpoints across a network, place a hardened TLS/auth reverse proxy in front of `127.0.0.1`. All HTTP request framing, UTF-8 JSON parsing, NFC/PCRE2 BPE pretokenization, and `<tool_call>` parsers are continuously verified under `clang++ -fsanitize=fuzzer,address,undefined` (`make fuzz`, gated in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Source and release packages

Build v0.9.0 from source using the commands below. The [releases page](https://github.com/s1mply-parad0x1cal/paradox-engine/releases) lists available prebuilt packages by version. Use a matching engine, probe and manifest.

## Building & Fuzzing from Source

Explicit backend and target architecture selection is required (`PARADOX_ARCH=native` is disallowed):

```sh
# NVIDIA CUDA (L6: sm_61 | L1: sm_75, sm_86, sm_89, sm_120)
make -j8 PARADOX_BACKEND=cuda PARADOX_ARCH=sm_61 all primitives

# AMD HIP Wave32 (L6: gfx1030 | L2: gfx1201 | L1: gfx1031, gfx1100, gfx1101)
make -j8 PARADOX_BACKEND=hip PARADOX_ARCH=gfx1030 all primitives

# Host HTTP / JSON / Tokenizer / Tool-Call ASan+UBSan + libFuzzer regression gate
make fuzz FUZZ_RUNS=250000

# Optional pure-CPU native Wayland HUD & Bistable Workbench (requires Rust/Cargo; zero GPU deps)
make ui
./ui/target/release/paradox-ui --both   # --hud | --client | --both | ctl <ping|toggle-hud|toggle-client|invert|abort|quit>
```

## Text and code embeddings

Download the [pinned encoder](https://huggingface.co/s1mply-parad0x1cal/EmbeddingGemma-2-270M-IDP-PDX) into a separate directory. The following example uses the CUDA build. For Radeon, use `hip-gfx1030` with `profiles/gfx1030.json`.

```sh
hf download s1mply-parad0x1cal/EmbeddingGemma-2-270M-IDP-PDX \
  --revision 8cf9de60e0b9ea06ced1496ff3aa9de70c14e6ef --local-dir models/eg2
(cd models/eg2 && sha256sum --strict -c SHA256SUMS)
./build/v0.9/cuda-sm_61/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --profile profiles/sm_61.json --model models/eg2/EmbeddingGemma-2-270M-idp-v2-v0.7.pdx \
  --tokenizer models/eg2/tokenizer.json
```

Use the printed port in a second terminal.

```sh
curl -fsS "http://127.0.0.1:${PORT}/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"EmbeddingGemma-2-270M-idp-v2-v0.7","input":"Find a CUDA prefix scan","task":"code_query","dimensions":256}'
```

The [model card](docs/v0.7/embeddinggemma2/bundle/README.md) covers document indexing, task prefixes, token arrays and base64. [Paired native tests](docs/v0.7/embeddinggemma2/p2-results.md) measured 3.57× and 1.72× the fastest quality-qualified GGUF indexing rates on GTX 1070 and RX 6900 XT. These ratios apply to 768d indexing.

## Decoder verification and serving

For [Gemma 4](docs/v0.9/hf-bundle/README.md), use inline `image_url` data URLs and `input_audio` with base64 WAV (16 kHz mono PCM16 or float32). External image URLs are rejected. The server places images before text and audio after it. The default visual budget is 280 tokens, or 1120 with high detail. You can set `visual_token_budget` to 70, 140, 280, 560 or 1120. Select `reasoning_effort` to receive separate `reasoning_content`. Sampling defaults to temperature 1, top-p 0.95 and top-k 64. Use temperature 0 for greedy decoding.


Verify downloaded `.pdx v2` and optional `.pdxv v1` artifacts, check hardware compatibility with `paradox-probe` (`v0.2.8`), and launch the OpenAI-compatible `--serve --coexist` server:

```sh
./tools/paradox-probe --version
./tools/paradox-probe --device auto --with-vision --models-dir ./models --stages stage0_inventory,stage3_operators,stage4_qualify

# Gemma 4 on the RX 6900 XT. Use the matching tokenizer and sidecar.
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 262144 --spec-k 4 --profile ./profiles/gfx1030.json \
  --model ./models/Gemma-4-12B-it-idp-v2-v0.9.pdx \
  --vision ./models/Gemma-4-12B-it-vision-v0.9.pdxv \
  --tokenizer ./models/tokenizer.json

# 4 GB+ GPU (or 24/7 resident GTX 1070 FE compaction tier, 64K ctx, optimal --spec-k 4):
./build/v0.9/cuda-sm_61/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --spec-k 4 --profile ./profiles/sm_61.json \
  --model ./models/Qwen3.5-2B-idp-v2-v0.6.pdx \
  --tokenizer ./models/tokenizer.json

# 16 GiB GPU Muse-Glimmer-30B + PE_VIT co-resident (13.70 GiB) or cross-GPU --vision-device offload:
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --spec-k 4 --profile ./profiles/gfx1030.json \
  --model ./models/Muse-Glimmer-30B-idp-v2-v0.8.pdx \
  --vision ./models/Muse-Glimmer-30B-vision-v0.8.pdxv \
  --tokenizer ./models/tokenizer.json

# 16 GiB GPU + >= 18.5 GiB free RAM (default host Q6 .pdxe):
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --profile ./profiles/gfx1030.json \
  --model ./models/Qwen4-35B-A3B-idp-v2-v0.5.pdx \
  --pdxe ./models/Qwen4-35B-A3B-engram-q6-v0.5.pdxe \
  --tokenizer ./models/tokenizer.json

# Low-RAM / WSL2 (Q4 .pdxe + --pdxe-demand-paged) OR >= 24 GiB VRAM GPU (--pdxe-mode auto / --pdxe-vram):
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --profile ./profiles/gfx1030.json \
  --model ./models/Qwen4-35B-A3B-idp-v2-v0.5.pdx \
  --pdxe ./models/Qwen4-35B-A3B-engram-q4-v0.5.3.pdxe --pdxe-mode auto \
  --tokenizer ./models/tokenizer.json
```

## Attribution, Upstream Research & Credits

### Base Models & Ecosystem Tooling

* **Google:** [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it) and its [speculative assistant](https://huggingface.co/google/gemma-4-12B-it-assistant).
* **Meta (`Muse-Glimmer-30B`):** Upstream [`Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) and [`Muse-Glimmer-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant) (`PE_VIT` vision tower, `MTP_DFLASH_16` block-diffusion drafter, and `ATEM` chat/tool-call template).

* **Google** provided the [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) base checkpoint, tokenizer and task configuration. See the [encoder notice](docs/v0.7/embeddinggemma2/bundle/NOTICE).

* **Qwen Team (Alibaba Cloud):** Upstream Apache-2.0 base checkpoints, tokenizers, and Jinja chat templates for [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B), [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B), and [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (including native `1L` multi-token prediction heads, `Qwen Sparse Attention`, and `Layer-2` bigram/trigram `Engram` tables).
* **`llama.cpp` ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)):** Reference GGUF implementation used as our pinned hardware baseline for `64K` memory residency, throughput, energy telemetry, and sealed-panel `KL` rate-distortion comparisons.
* **`llama-swap` ([`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap)):** Process-level local model router used for multi-model hot-swapping and deterministic static-arena eviction in live deployments.
* **GPU & Telemetry Toolchains:** NVIDIA CUDA (`nvcc`, `NVML`, `cuobjdump`/`nvdisasm` across `sm_61`–`sm_120`) and AMD ROCm / HIP (`hipcc` Wave32, `llvm-objdump`, Linux `amdgpu` / `KFD` `sysfs` & `hwmon` across `gfx1030`–`gfx1201`).

### Foundational Research

* **Lookup-Free Trellis Quantization & Hadamard Incoherence:** Albert Tseng et al., [*QTIP: Quantization with Trellises and Incoherence Processing*](https://arxiv.org/abs/2406.11235) (`1MAD` bitshift trellis & `FWHT` rotation) and [*QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*](https://arxiv.org/abs/2402.04396); Elias Frantar et al., [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323) (Cholesky Hessian error compensation).
* **Lossless Speculative Decoding & Rejection Sampling:** Yaniv Leviathan, Matan Kalman & Yossi Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192); Charlie Chen et al., [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318).
* **Hybrid Recurrence & Multi-Stream Residual Architectures:** Songlin Yang, Jan Kautz & Ali Hatamizadeh, [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464); Defa Zhu et al., [*Hyper-Connections*](https://arxiv.org/abs/2409.19606).
* **Counter-Based Device PRNG:** John K. Salmon, Mark A. Moraes, Ron O. Dror & David E. Shaw, [*Parallel Random Numbers: As Easy as 1, 2, 3*](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) (`Philox-4x32-10` deterministic on-device stochastic sampling).

### Engineering & AI Collaboration Disclosure

Paradox Engine was developed through a human-directed, hardware-gated engineering workflow combining bare-metal validation with multi-model AI collaboration:

* **Human Direction, Hardware Testbed & Release Gates ([`s1mply-parad0x1cal`](https://github.com/s1mply-parad0x1cal)):** System objectives, static-arena and residency constraints, physical GPU operation (`GTX 1070 FE` & `RX 6900 XT`), and final release sign-off. Every milestone is gated by deterministic hardware receipts rather than trust—including 10-target zero-spill SASS/AMDGPU ISA audits, bit-exact unpack and speculative rollback checks, sealed `16,384`-token `BF16` teacher `KL` panels, and hardware `Joules/token` telemetry.
* **Gemini (`Carbon` / `Neon` / `Hydrogen`):** Systems architecture and phase orchestration, `.pdx v2` / `.pdxe` residency and roofline trade-off modeling, rate-distortion and speculative rejection-sampling analysis, cross-architecture failure forensics, and gate review.
* **Codex (`Astra` / `Sol`):** C++20, CUDA, Wave32 HIP, and Python compiler/runtime implementation, kernel tuning, cross-compile matrix and `paradox-probe` harnesses, and automated verification suites.
* **Self-Hosted Dogfooding & Community Silicon:** Ongoing maintenance passes are increasingly dogfooded locally on `Qwen4-35B-A3B` running directly inside Paradox Engine, alongside external GPU qualification receipts contributed by the community in [Issue #1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1).

## License

Released under the [Apache-2.0 License](LICENSE). See [`NOTICE`](NOTICE) for upstream Qwen model attributions.
