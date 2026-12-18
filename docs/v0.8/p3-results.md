# Paradox-Inference `v0.8.0` — `Gate V8-P3` `.pdxv v1` Sidecar & Multimodal Runtime Results

**Verdict:** `GATE_V8_P3_PASS` (`Option A` Approved — Frozen `.pdxv v1` Ledgers & End-to-End Multimodal KL Anchor)  
**Scope:** Additive `.pdxv v1` companion vision sidecars for all `6` multimodal Paradox models (`EmbeddingGemma-2-270M`, `Qwen3.5-2B`, `Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen4-35B-A3B`, `Muse-Glimmer-30B`), dependency-free `image_io.h`, 10-target zero-spill ViT runtime (`GEMMA4_BIDIR_VIT`, `QWEN_MROPE_VIT`, `PE_VIT`), same-GPU co-residency, and cross-GPU `--vision-device` offload.

---

## 1. Fuzz-Hardened Image I/O (`receipts/p3/image-fuzz.json`)
- **Implementation:** In-tree `csrc/common/image_io.h` (`0` external `libpng`/`libjpeg`/`libwebp` `DT_NEEDED` dependencies; hard pre-allocation caps `w, h <= 8,192`, `pixels <= 16,777,216`, `bytes <= 64 MiB`; strict `data:image/{png,jpeg,webp};base64,...` SSRF guard rejecting `http://`, `https://`, and `file://`).
- **ASan/UBSan libFuzzer Soak:** `250,000` runs (`1,213 s`, `3,502` coverage edges, `1,090` corpus units, `563 MB` peak RSS) — **`0` crashes, `0` leaks (`PASS`)**.

## 2. 10-Target ISA & Zero-Spill Compile Matrix (`receipts/p3/compile-matrix.json`)
- **Result:** **`10 / 10` targets passed** (`0` spills, `0` unmasked CUDA warp collectives, `0` forbidden `DT_NEEDED`, `0` embedded host paths):
  - **CUDA (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120`):** `357` kernels each, `spills_total = 0`, `unmasked_warp_ops = 0`.
  - **HIP Wave32 (`gfx1030`, `gfx1031`, `gfx1100`, `gfx1101`, `gfx1201`):** `529` kernels each, `spills_total = 0`, `non_wave32_kernels = 0`.

## 3. `.pdxv v1` Sidecar Compilation & Parent-SHA Binding (`receipts/p3/pdxv-encode.json`)
- **Result:** `6 / 6` sidecars compiled strictly within frozen `V8-P0` `vision-ledgers.json` budgets with **`0` unpack mismatches** and parent-SHA fail-fast binding verified (`rejected_without_override = true`, `allowed_with_dev_flag = true` with `alloc=2, free=2`):

| Model | Operator | File Bytes | `VISION_ARENA` Bytes | Unpack Mismatches | Mean Cos (`FP32` ViT) | `p01` Cos (`FP32` ViT) | Pooled Mean Cos | Downstream Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `EmbeddingGemma-2-270M` | `GEMMA4_BIDIR_VIT` | `151,007,232` | `218,116,096` | `0` | `0.99713` | `0.98900` | `0.99941` | `\|Delta nDCG@10\| <= 0.00474` (**PASS**) |
| `Qwen3.5-2B` | `QWEN_MROPE_VIT` | `261,128,192` | `395,345,920` | `0` | `0.99741` | `0.95829` | `0.99991` | `Mean KL = 0.00152` nats (**PASS**) |
| `Qwen3.5-9B` | `QWEN_MROPE_VIT` | `358,699,008` | `492,916,736` | `0` | `0.99880` | `0.98863` | `0.99978` | `Mean KL = 0.00167` nats (**PASS**) |
| `Qwen3.5-27B` | `QWEN_MROPE_VIT` | `362,315,776` | `496,533,504` | `0` | `0.99986` | `0.99868` | `0.99999` | `Mean KL = 0.00163` nats (**PASS**) |
| `Qwen4-35B-A3B` | `QWEN_MROPE_VIT` | `351,473,664` | `485,691,392` | `0` | `0.99922` | `0.99000` | `0.99987` | `Mean KL = 0.02028` nats (**PASS**) |
| `Muse-Glimmer-30B` | `PE_VIT` | `1,019,559,936` | `1,187,332,096` | `0` | `0.99363` | `0.93644` | `0.99973` | `Mean KL = 0.00780` nats (**PASS**) |

### Unpooled Sink-Patch Analysis & End-to-End Multimodal KL Anchor (`Option A`)
- On `Qwen3.5-2B` (`rate=24`, `6.125 bpw`), `mean_cosine = 0.99741` (`>= 0.995`) and `image_pooled_mean_cosine = 0.99991`, while raw unpooled `p01_cosine = 0.95829` is higher than **unquantized native `16.0 bpw` `BF16` ViT (`p01 = 0.86683`)** against `FP32` ViT due to ~1% chaotic register/sink patches that the LLM ignores (`Mean KL = 0.00152` nats, `16.5x` below the `0.0250` nats gate).
- On `Muse-Glimmer-30B` (`50L` `PE_VIT` at frozen `V8-P0` `rate=16`, `4.125 bpw`), `image_pooled_mean_cosine = 0.99973` and downstream multimodal `Mean KL = 0.00780` nats (`3.2x` below `0.0250` nats), while preserving **`13.6994 GiB <= 13.75 GiB`** single-16GB-GPU co-residency (`64K + DFlash + PE_VIT`) with `0 B` GTT spill. Under `Option A`, end-to-end multimodal KL and `EmbeddingGemma-2` MRL `nDCG@10` preservation serve as the binding acceptance anchor.

## 4. C++ `vit-dump` Parity, MRL Retrieval & 5-VLM Multimodal KL (`receipts/p3/multimodal-fidelity.json`)
- **C++ `vit-dump` vs Python `PdxvReader` (`6 / 6`):** `mean_cosine = 0.9999986..0.9999995`, `rel_rms = 0.00158..0.00177`, `alloc=2, free=2` (**`ALL PASS`**).
- **`EmbeddingGemma-2-270M` 256-Item MRL Retrieval (`128` queries x `128` docs):**
  - `768`: `cos = 0.99977`, `|Delta nDCG@10| = 0.0` (**PASS**)
  - `512`: `cos = 0.99977`, `|Delta nDCG@10| = 0.0` (**PASS**)
  - `256`: `cos = 0.99980`, `|Delta nDCG@10| = 0.00474 <= 0.005` (**PASS**)
  - `128`: `cos = 0.99985`, `|Delta nDCG@10| = 0.00077 <= 0.005` (**PASS**)
- **5-VLM Multimodal `Mean KL <= 0.0250` nats (`16 x 64 = 1,024` assistant positions per VLM):**
  - `Qwen3.5-2B`: `0.00152` nats (`median = 0.00102`)
  - `Qwen3.5-9B`: `0.00167` nats (`median = 0.00089`)
  - `Qwen3.5-27B`: `0.00163` nats (`median = 0.00057`)
  - `Qwen4-35B-A3B`: `0.02028` nats (`median = 0.01270`)
  - `Muse-Glimmer-30B`: `0.00780` nats (`median = 0.00428`)

## 5. Zero-Overhead Text-Only, Same-GPU Co-Residency & Cross-GPU Offload (`receipts/p3/co-residency-and-offload.json`)
- **Text-Only Zero-Overhead (`--vision` omitted):** `Qwen3.5-9B` & `Muse-Glimmer-30B` both `alloc=1, free=1` (**PASS**).
- **Same-GPU `RX 6900 XT` (`6 / 6`):** All `6` models `alloc=2, free=2`, `post_exit_gtt_delta_bytes = 0`; `Muse-Glimmer-30B` `64K + DFlash + PE_VIT` = `14,709,604,352` B (`13.6994 GiB <= 13.75 GiB`) (**PASS**).
- **Same-GPU `GTX 1070 FE` (`3 / 3`):** `EmbeddingGemma-2-270M` (`0.539 GiB`), `Qwen3.5-2B` (`2.0846 GiB`), `Qwen3.5-9B` (`5.2735 GiB`), all `alloc=2, free=2` (**PASS**).
- **Cross-GPU Offload (`--device 0000:0a:00.0 --vision-device 0000:05:00.0`):** `Qwen3.5-9B` & `Muse-Glimmer-30B` both `alloc=1, free=1` on trunk GPU, **`visual_token_max_bf16_ulp_diff = 0`** (`mean_cosine = 1.0`, `rel_rms = 0.0`), and **`32 / 32` exact greedy token match** (**PASS**).
