# Paradox Engine (`paradox-inference v0.9.5`)

![Paradox Workbench in standby, with a striped amber sun above teal mountain contours and Qwen3.5 9B selected in Pi](docs/images/paradox-workbench.png)

Paradox Engine is a static-arena local LLM, multimodal, and embedding inference runtime for NVIDIA CUDA (`sm_61`–`sm_120`) and AMD Wave32 HIP (`gfx1030`–`gfx1201`). Each worker maps a compiled `.pdx v2` slab image into a **single** GPU allocation (`alloc=1, free=1`, zero post-init allocations, `0 B` GTT spill; plus one static `VISION_ARENA` when `--vision` is enabled), pairs lossless on-device speculative verification (`Hot K*`, `Gemma4MTP`, `MTP_DFLASH_16`) with a loopback-only (`127.0.0.1`) OpenAI-compatible HTTP/SSE server, and ships an optional zero-VRAM Rust Wayland HUD & Workbench (`paradox-ui`).

**New in `v0.9.5`** — Qwen3.5-9B reuses exact prompt state on the GPU, caches unchanged prefix tokens and resumes eligible tool transcripts at 64-token checkpoints. Three warm [Paradox Harness](docs/harnesses.md#paradox-harness-pdxh) tasks took **43.3% less time on Radeon at 128K** and **53.3% less time on Pascal at 64K**. See the [measurements and limits](docs/benchmarks.md#warm-tool-turns) and [changelog](CHANGELOG.md).

**Contributing** · [Propose a change](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/new?template=spec_proposal.yml) or [submit a redacted hardware qualification receipt](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/new?template=hardware-qualification.yml). Only repository collaborators can open pull requests. See the [contribution policy](CONTRIBUTING.md) and [private security reporting instructions](SECURITY.md#reporting-a-vulnerability).

## Quickstart

Explicit `PARADOX_BACKEND` and `PARADOX_ARCH` are required (`PARADOX_ARCH=native` is forbidden). Prebuilt Linux x86-64 tarballs are published on [GitHub Releases](https://github.com/s1mply-parad0x1cal/paradox-engine/releases) (use matching engine, `paradox-probe v0.2.8`, and `manifests/models.json`).

```sh
# 1. Build engine + primitive suite from source (select target GPU architecture)
make -j8 PARADOX_BACKEND=cuda PARADOX_ARCH=sm_61 all primitives      # CUDA: sm_61 | sm_75 | sm_86 | sm_89 | sm_120
make -j8 PARADOX_BACKEND=hip  PARADOX_ARCH=gfx1030 all primitives    # HIP Wave32: gfx1030 | gfx1201 | gfx1031 | gfx1100 | gfx1101
make check-host                                                      # Fast CPU-only manifests, host tests, ASan/UBSan & UI checks
make fuzz FUZZ_RUNS=250000                                           # Full 250k libFuzzer + ASan/UBSan soak

# 2. Optional zero-VRAM Rust Wayland HUD & Bistable Workbench (pure CPU; opens zero GPU devices)
make ui
./ui/target/release/paradox-ui --both   # --hud | --client | --both | ctl <ping|toggle-hud|toggle-client|invert|abort|quit>

# 3. Verify local GPU hardware (< 30 s zero-model bringup, or full .pdx/.pdxv qualification)
./tools/paradox-probe --version
./tools/paradox-probe --device auto --suite bringup --out-dir ./probe-runs
```

### Serving Decoders & Embeddings on Loopback (`127.0.0.1`)

```sh
# 4 GB+ GPU (or 24/7 resident Pascal P8 tier, 64K ctx, Hot K=4):
./build/v0.9/cuda-sm_61/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --spec-k 4 --profile ./profiles/sm_61.json \
  --model ./models/Qwen3.5-2B-idp-v2-v0.6.pdx --tokenizer ./models/tokenizer.json

# 12–16 GiB GPU Gemma 4 12B IT (256K ctx, inline data: image_url + 16 kHz WAV input_audio):
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 262144 --spec-depth auto --profile ./profiles/gfx1030.json \
  --model ./models/Gemma-4-12B-it-idp-v2-v0.9.pdx \
  --vision ./models/Gemma-4-12B-it-vision-v0.9.pdxv --tokenizer ./models/tokenizer.json

# 16 GiB GPU Muse-Glimmer-30B + PE_VIT co-resident (13.70 GiB) or cross-GPU --vision-device offload:
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --spec-k 4 --profile ./profiles/gfx1030.json \
  --model ./models/Muse-Glimmer-30B-idp-v2-v0.8.pdx \
  --vision ./models/Muse-Glimmer-30B-vision-v0.8.pdxv --tokenizer ./models/tokenizer.json

# 16 GiB GPU Qwen4-35B-A3B + Q4/Q6 .pdxe (--pdxe-mode auto selects vram, host, or demand-paged):
./build/v0.9/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --profile ./profiles/gfx1030.json \
  --model ./models/Qwen4-35B-A3B-idp-v2-v0.5.pdx \
  --pdxe ./models/Qwen4-35B-A3B-engram-q4-v0.5.3.pdxe --pdxe-mode auto --tokenizer ./models/tokenizer.json

# 270M Text/Code Embeddings (768/512/256/128d MRL; verify SHA256SUMS after hf download):
hf download s1mply-parad0x1cal/EmbeddingGemma-2-270M-IDP-PDX \
  --revision 8cf9de60e0b9ea06ced1496ff3aa9de70c14e6ef --local-dir models/eg2
(cd models/eg2 && sha256sum --strict -c SHA256SUMS)
./build/v0.9/cuda-sm_61/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --profile ./profiles/sm_61.json --model models/eg2/EmbeddingGemma-2-270M-idp-v2-v0.7.pdx \
  --tokenizer models/eg2/tokenizer.json
curl -fsS "http://127.0.0.1:${PORT}/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"EmbeddingGemma-2-270M-idp-v2-v0.7","input":"Find a CUDA prefix scan","task":"code_query","dimensions":256}'
```

For [Gemma 4](docs/v0.9/hf-bundle/README.md), external image URLs are rejected; `visual_token_budget` supports `{70, 140, 280, 560, 1120}` (`280` default, `1120` high detail), and `reasoning_effort` emits separate `reasoning_content`. See the [EmbeddingGemma 2 model card](docs/v0.7/embeddinggemma2/bundle/README.md) for task prefixes, token arrays, and base64 output.

## Model, Hardware & VRAM Selector ([`manifests/models.json`](manifests/models.json))

| Model ID | Tier | Container (+ Optional Sidecars) | Max Context | Static VRAM Arena | Speculative / Capability |
|---|---|---|---:|---:|---|
| `EmbeddingGemma-2-270M-idp-v2-v0.7` | `4 GB+` | `.pdx v2` (`175 MB`) + `.pdxv` (`151 MB`) | `8,192` | `0.34 GiB` (`+0.20 GiB` ViT) | `768/512/256/128d` MRL text, code & image retrieval |
| `Qwen3.5-2B-idp-v2-v0.6` | `4 GB+` | `.pdx v2` (`1.01 GB`) + `.pdxv` (`261 MB`) | `65,536` | `1.72 GiB` (`+0.37 GiB` ViT) | `Hot K=4` (`137.8` / `371.3 tok/s` on `1070` / `6900 XT`) |
| `Qwen3.5-9B-idp-v2-v0.5.1` | `8 GB+` | `.pdx v2` (`3.70 GB`) + `.pdxv` (`359 MB`) | `131,072` | `4.81` / `5.47` / `6.80 GiB` (`32K`/`64K`/`128K`) | `Hot K=6` + source-verified `copy` retrieval |
| `Gemma-4-12B-it-idp-v2-v0.9` | `12 GB+` | `.pdx v2` (`8.97 GB`) + `.pdxv` (`105 MB`) | `262,144` | `9.84 GiB` (`+0.16 GiB` MM) | `Gemma4MTP` (`--spec-depth auto`), vision + 16 kHz audio |
| `Qwen3.5-27B-idp-v2-v0.5.1` | `16 GB+` | `.pdx v2` (`10.77 GB`) + `.pdxv` (`362 MB`) | `65,536` | `12.76 GiB` (`+0.46 GiB` ViT) | `Hot K=6` dense coding & tool use (`94.5%` HumanEval) |
| `Muse-Glimmer-30B-idp-v2-v0.8` | `16 GB+` | `.pdx v2` (`12.06 GiB`) + `PE_VIT` `.pdxv` (`1.11 GiB`) | `65,536` | `12.59 GiB` (`13.70 GiB` `+PE_VIT`) | `5L` `MTP_DFLASH_16` block-diffusion + `ATEM` tools |
| `Qwen4-35B-A3B-idp-v2-v0.5` | `16 GB+` | `.pdx v2` (`12.42 GB`) + `Q6`/`Q4` `.pdxe` + `.pdxv` | `65,536` | `12.74 GiB` (`host`/`paged`) · `23.47 GiB` (`Q4 vram`) | `256`-expert MoE + `160M×128` Engram (`148.9–241.6 tok/s`) |

### `Qwen3.5-9B` Context Sizing

| Launch Option | Text Arena | Recommended Use |
|---|---:|---|
| `--ctx-size 32768` | `4.81 GiB` | Coexistence and original `32K` baseline comparisons |
| `--ctx-size 65536` | `5.47 GiB` | `8 GiB` GPUs (default on `sm_61`) and clients requiring `>= 64,000` tokens |
| `--ctx-size 131072` | `6.80 GiB` | `16 GiB` GPUs (default on `gfx1030`) and long agent / retrieval sessions |

Allow headroom for the display driver, desktop, and optional `.pdxv` sidecar; see [client context discovery](docs/harnesses.md#qwen35-9b-context).

**Hardware Qualification Summary** (all 10 targets pass CI zero-spill & warp-mask ISA audits; see [`docs/hardware-qualification.md`](docs/hardware-qualification.md)):
- **`L6` Physically Qualified:** `cuda/sm_61` (GTX 1070 FE `8 GiB`) and `hip/gfx1030` (RX 6900 XT `16 GiB`, independently reproduced at `L4` in [#1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1)).
- **`L2` Silicon Bringup Verified:** `hip/gfx1201` (RX 9070 XT `16 GiB`, `7/7` primitive parity & `556.7–609.6 GB/s` GDDR6 bandwidth in [#1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1)).
- **`L1` Cross-Compiled:** `cuda` `{sm_75, sm_86, sm_89, sm_120}` and Wave32 `hip` `{gfx1031, gfx1100, gfx1101}`.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — Static-arena `.pdx v2` / `.pdxe` / `.pdxv` slab layout, opcodes, demand-paging/GTT residency, Wave32/Pascal zero-spill kernel invariants, and GGUF trade-offs.
- [`docs/benchmarks.md`](docs/benchmarks.md) — Full `L6`/`L2`/`L1` hardware matrix, `Qwen3.5-9B` context sizing, throughput, `J/tok`, perplexity, `BF16` KL divergence, and cross-version methodology/errata.
- [`docs/harnesses.md`](docs/harnesses.md) — Loopback HTTP/SSE wire contract, `X-Paradox-Client` / `pdxh` configuration, context discovery, and source-verified `retrieval`.
- [`docs/hardware-qualification.md`](docs/hardware-qualification.md) — Testing and promoting `L1` GPUs to `L2`–`L6` with redacted `paradox-probe v0.2.8` bundles.
- [`docs/quality-evaluation.md`](docs/quality-evaluation.md) — Rate-distortion vs. `BF16` and `llama.cpp` `GGUF`, `WikiText-2` PPL, `HumanEval`, `GSM8K`, and `ToolUse-24` reproduction.
- [`docs/power-tuning.md`](docs/power-tuning.md) — CUDA `P8` loaded-idle residency (`4.89 W` Pascal) and `590+` Ada/Blackwell power guidance.
- [`docs/provenance.md`](docs/provenance.md) — Base-model credits, foundational research, and human-directed multi-model AI engineering history.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`SECURITY.md`](SECURITY.md) — Hybrid AI-Only Contribution Policy, Tier-1 Spec-Issue intake, and loopback security model.
- [`CHANGELOG.md`](CHANGELOG.md) — Earlier releases, fixes, and upgrade notes.

## License & Third-Party Notices

Released under the [Apache-2.0 License](LICENSE). See [`NOTICE`](NOTICE) for upstream Qwen (Alibaba Cloud), Google (`Gemma 4`, `EmbeddingGemma 2`), and Meta (`Muse-Glimmer-30B`) model attributions alongside C/C++ (`PCRE2`, `zlib`, `stb_image.h`) and `paradox-ui` Rust third-party notices.
