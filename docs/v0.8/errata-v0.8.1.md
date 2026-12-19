# Errata & Audit Corrections for `paradox-inference v0.8.0` (Addressed in `v0.8.1`)

This document records factual corrections, scope clarifications, and runtime/harness defects discovered after publishing `paradox-inference v0.8.0` (`ec5f6112263d7c93f0366c6339144789cfebf92f` internal / `d4879dad4c7cdcfee8e94365f5a0df77f9e214c5` public). Historical `docs/v0.8/receipts/**` files and published `.pdx` / `.pdxv` / `.pdxe` artifacts remain immutable.

---

## 1. Multimodal Quality Gate Scope (`<= 0.0250` nats) & EmbeddingGemma Retrieval Metrics

- **Incremental `.pdxv` sidecar KL vs. full-teacher KL:** The `<= 0.0250` nats gate in `v0.8.0` governed **incremental `.pdxv` sidecar divergence** (`BF16 ViT -> PDXV` on the fixed compiled `.pdx` trunk), which measured `0.00152` (`Qwen3.5-2B`), `0.00167` (`Qwen3.5-9B`), `0.00163` (`Qwen3.5-27B`), `0.02028` (`Qwen4-35B-A3B`), and `0.00780` (`Muse-Glimmer-30B`). It should not be conflated with full-teacher `BF16 (ViT + LLM) -> PDX + PDXV` KL, which includes the underlying `.pdx` trunk quantization KL.
- **EmbeddingGemma-2-270M MRL retrieval drift:** Across `768 / 512 / 256 / 128` Matryoshka widths, directional gain and absolute drift are reported separately; `|Delta nDCG@10| <= 0.00474` denotes the absolute magnitude bound relative to the reference embeddings.

---

## 2. Runtime Correctness Fixes in `v0.8.1`

### 2.1 `V1a` — HTTP `/v1/embeddings` Image Token Span Offset
- **Defect in `v0.8.0`:** `csrc/server/embeddings.cpp` recorded `MultimodalImageInput::span_start` before pushing `BOI (255999)`, causing the scatter kernel to overwrite `BOI` and leave the trailing `258880` image placeholder unreplaced on HTTP multimodal `/v1/embeddings` requests (including multi-item ragged batches).
- **Advisory:** Users who indexed **HTTP image-derived embedding rows** with `v0.8.0` should re-embed those image rows on `v0.8.1`. **Text-only embeddings are unaffected.**
- **Fix in `v0.8.1`:** Extracted shared `csrc/common/encoder_mm_layout.h` used by both CLI and HTTP `/v1/embeddings`, placing `span_start` strictly after `BOI (255999)` with hard runtime assertions verifying `tokens[span_start - 1] == 255999`, all `N` image tokens equal `258880`, and `tokens[span_start + N] == 258882`.

### 2.2 `V1b` — Multi-Tile ViT K/V Read-After-Write Hazard
- **Defect in `v0.8.0`:** When an image required multiple K/V tiles (`n_tok > kv_tile`) across `PE_VIT`, `QWEN_MROPE_VIT`, or `GEMMA4_BIDIR_VIT`, `vis_add_resid_chunk_k` mutated `d_x` in-place after `q_chunk 0` while subsequent `q_chunk`s reloaded K/V tile 0 from `d_x`. Two latent planning bugs (`kv_tile` clamped up to `2048` and fixed `active_k0[32]` truncation) were also present.
- **Fix in `v0.8.1`:** Pre-computes immutable per-layer `LN1(d_x)` inside the existing `VISION_ARENA` scratch slab (exact FP32 when headroom permits, else block-128 Q8 + FP32 scales, `~24.75 MiB` at `16,384 x 1,536`) before any residual update mutates `d_x`, replaces `active_k0[32]` with a dynamic vector, fixes `kv_tile` sizing, and fails fast if a shape cannot fit without buffer overlap. **Zero static-arena growth.**

### 2.3 `R2 / R3` — Speculative Subarena Bounds & Reconciled Muse Ring Map
- **Muse greedy argmax (`M=1..16`):** Widened stage-1 `muse_argmax_tiles_k` from `256` to `1,024` vocab items/block so `202,048`-vocab partials drop from `790` to `198` records/row (`16 * 198 = 3,168 <= 4,096` records inside the existing `32,768 B` buffer). Also guarded `omap == nullptr` for canonical mode.
- **Unprovisioned full-vocab stochastic `K` guard:** Added `Runtime::validate_speculative_mode(k, hot)` rejecting unprovisioned `full`-vocab stochastic `K` combinations before kernel launch (preserving `hot`-vocab stochastic `K` and `greedy` `K=0..15`).
- **Reconciled Muse KV ring byte map (`--dump-arena-map`):**
  - `13` Global trunk layers (`65,536` slots x `K+V` x `272 B`): **`463,470,592 B`** (`231,735,296 B` was K-only or V-only, half of `K+V`).
  - `39` SWA trunk layers (`2,048` slots x `K+V` x `272 B`): **`43,450,368 B`** (previously mislabeled `4k` in `muse-ledger-64k.json`; actual ring capacity is `2,048` slots).
  - `5` DFlash layers (`2,048` slots x `K+V` x `1,088 B`): **`22,282,240 B`** (actual ring capacity is `2,048` slots).

### 2.4 `R1` — Chunked Prefill Final Row Indexing
- `muse_pref` now returns `(m - 1) % 64`, and `bench()` indexes `v2_target_h + ((pm - 1) % 64) * H` instead of `(pm - 1) * H`.

### 2.5 `R4` — Server Session Checkpoint Invalidation & Benchmark Prefix Restore
- `ServingEngine::begin_multimodal` now invalidates the cached checkpoint (`valid = false`, clearing saved tokens/visuals) **before** mutating trunk or DFlash rings, re-enabling it only after both commits finish.
- Moved the interruptible `sync_slice` out from between `muse_commit_trunk_kv_k` and `muse_df_commit_taps` in `muse_run_step` so trunk and DFlash commits cannot tear on client disconnect.
- `bench()` and `stochastic_bench()` rebuild prefixes outside the timed window when repeats overwrite more slots than the GPU checkpoint holds.

### 2.6 `R5` — Explicit `T = 0` Greedy Penalties on Muse
- Applied `sampling::adjust(...)` across committed + tentative draft history **before** argmax when explicit `temperature = 0` is combined with nonzero `presence_penalty`, `frequency_penalty`, or `repetition_penalty` (preserving `0`-penalty bit-identity and omitted-temperature `ATEM` defaults).

### 2.7 `V1d / V1e` — Device BDF Identity, Telemetry Attribution & Equal-Byte Negative Probe
- `--vision-device` resolves against exact PCI BDF identity (never backend vendor alone), verifies the worker init handshake, and fails fast on unresolved devices or missing peer binaries.
- `/v1/paradox/state` reports trunk and vision worker PIDs, roles, BDFs, and arena bytes separately (`13,522,272,256 B` Muse trunk vs `1,187,332,096 B` vision worker).
- Cross-GPU offload `J/image` reads the vision-worker device power reader instead of trunk-GPU power and emits `j_per_image_available: false` when unavailable.
- `paradox-probe` negative parent-SHA verification uses an equal-byte-size `.pdxv` copy with a mutated `parent_pdx_sha256` and asserts `"parent_pdx_sha256 mismatch"`.

---

## 3. Historical Table & Documentation Label Corrections

- **`Qwen3.5-2B` `64K` throughput labels:** Split **`K=4` greedy** (`137.78 tok/s` `GTX 1070`, `371.30 tok/s` `RX 6900 XT`) from **`K=6` stochastic `T=0.6`** (`143.91 tok/s` `GTX 1070`, `349.69 tok/s` `RX 6900 XT`). Any universal "25% greedy deficit" claim is retired (`Qwen3.5-9B` `32K` is a counterexample).
- **`Muse-Glimmer-30B` short-sweep prompt lengths:** The `v0.8.0` prose (`20.24 / 26.06 tok/s`) and ATEM (`18.63 / 22.74 tok/s` combined) short sweeps used **`342–366` prose / `759–826` ATEM prompt tokens**, distinct from the populated **`4K`** (`4,096`-token) benchmark.
- **`Qwen3.5-27B` control labeling:** The `10.73 GB` imatrix **`i1-IQ3_XXS`** artifact is distinct from the `12.00 GB` Unsloth **`UD-IQ3_XXS`** `WikiText-2` perplexity control and planner policy exclusions.
- **`Qwen4-35B-A3B` `.pdxe` Engram placement:** Default `host` / `demand-paged` modes place the `.pdxe` Engram sidecar (`16.64 GB` `Q6` or `11.52 GB` `Q4`) in **CPU RAM**, not VRAM (`--pdxe-vram` requires `>= 24 GiB` GPUs).
- **Kernel-count & UI-metric sync (`v0.8.0` -> `v0.8.1`):** `v0.8.0` baseline shipped `357` CUDA kernels per `sm_*` target / `529` Wave32 HIP kernels per `gfx*` target; `v0.8.1` adds the 2 zero-spill Q8 LN1 snapshot helpers (`vis_quantize_q8_128_k`, `vis_dequant_q8_128_k`) for `359` CUDA / `531` Wave32 HIP kernels (`0` spills, `0` unmasked CUDA warp ops). Cross-GPU `paradox-ui` co-observation recorded `12.46 MiB` `RssAnon` and `80` active commits (`0` idle commits, `0` GPU FDs).
