# Paradox Engine (`paradox-inference v0.5.2`)

Single-allocation static-arena GPU inference engine targeting NVIDIA CUDA (`sm_61..sm_120`) and AMD HIP Wave32 (`gfx1030..gfx1201`) across hybrid linear/full-attention dense models (`Qwen3.5-9B`, `Qwen3.5-27B`) and MoE + Sparse Attention + Host-Engram models (`Qwen4-35B-A3B`) using the unified `.pdx v2` container format.

---

## Hardware Support Matrix (`L6` Physically Qualified vs `L1` Cross-Compiled)

All 10 target architectures share a unified `.pdx v2` kernel tile union compiled with **zero register/LDS/local-memory spills** and **zero unmasked CUDA warp collectives** ([`docs/v0.5.1/receipts/p1/compile-matrix.json`](docs/v0.5.1/receipts/p1/compile-matrix.json)), matching the `support_level` tiers declared in `profiles/*.json`:

| Tier | Backend | Architecture (`PARADOX_ARCH`) | Hardware / Verification Status |
|---|---|---|---|
| **Physically Qualified (`L6`)** | `cuda` | `sm_61` (`NVIDIA Pascal`) | End-to-end silicon qualification on **NVIDIA GeForce GTX 1070 FE (`8 GiB`)**: `Qwen3.5-9B` up to `32K` ctx, bit-exact `Hot K=6` parity/rollback, and native `P8` (`4.894 W`) loaded-idle power telemetry. (`27B` and `35B-A3B` exceed `8 GiB` VRAM and are rejected by admission checks.) |
| **Physically Qualified (`L6`)** | `hip` | `gfx1030` (`AMD RDNA2`, Wave32) | End-to-end silicon qualification on **AMD Radeon RX 6900 XT (`16 GiB`)**: `Qwen3.5-9B` (`32K`), `Qwen3.5-27B` (`64K`), and `Qwen4-35B-A3B` + `.pdxe` (`64K`), `0 B` GTT spill, `--coexist` stress, and `Joules/tok` telemetry. |
| **Cross-Compiled (`L1`)** | `cuda` | `sm_75` (Turing), `sm_86` (Ampere), `sm_89` (Ada), `sm_120` (Blackwell) | Cross-compiled zero-spill binary targets and architecture profiles shipped and ISA-audited (`0` spills, `0` unmasked warp collectives); awaiting independent on-silicon verification via `paradox-probe`. |
| **Cross-Compiled (`L1`)** | `hip` | `gfx1031` (Navi 22), `gfx1100` (Navi 31), `gfx1101` (Navi 32), `gfx1201` (Navi 48) | Cross-compiled Wave32 (`-mno-wavefrontsize64`) zero-spill binary targets and architecture profiles shipped and ISA-audited (`0` spills); awaiting independent on-silicon verification via `paradox-probe`. |

---

## Key Architecture Highlights

- **Unified `.pdx v2` Format ([`docs/v0.5/pdx-v2-spec.md`](docs/v0.5/pdx-v2-spec.md)):** Self-describing 4,096-byte page-aligned weight & state slabs (`SPINE`, `BANDED_HEAD`, `TRELLIS_TRUNK`, optional `EXPERT_BANK`, `HYBRID_STATE`, `SCRATCHPAD`), generic layer opcode descriptors (`STD_RESIDUAL_1S`, `HYPER_RESIDUAL_4x2048_R256`, `GDN_2_1`, `GDN_3_1`, `GQA_4_1`, `GQA_6_1`, `QSA_8_1_IDX4`, `FFN_DENSE_SWIGLU`, `MOE_256_8_1`, `ENGRAM_8B_8T`, `MTP_DENSE_1L`, `MTP_GRAFT_1L`), and family/normalizer metadata (`qwen35` / `qwen4`). Legacy `.pdx v1` containers are retired in `v0.5.1`.
- **Single GPU Arena & Zero Runtime Allocations:** Allocates one contiguous device buffer (`cudaMalloc` / `hipMalloc`, `alloc=1, free=1`), zero post-init GPU allocations, zero GTT spill (`0 B` `drm-memory-gtt` growth on AMD HIP), and zero host repacking across CUDA & HIP.
- **B2_PDXE_Q6 Host Engram Sidecar (`Qwen4-35B-A3B`):** Streams exact Layer-1 Engram lookups (`160M x 128`) from CPU `mmap` via a single `2 MiB` pinned DMA buffer overlapped across Layer 0 (`0 B` GTT spill, enabling full `64K` `Qwen4-35B-A3B` residency inside a 16 GiB GPU; requires `>= 18.5 GiB` `MemAvailable`).
- **Lossless Stochastic `Hot K=6` Speculative Decoding & OpenAI Agentic Serving:** On-device rejection sampling across `temperature >= 0`, `--coexist` desktop pacing, sub-`10 ms` client-disconnect abort recovery, multi-turn prefix checkpointing (`> 99%` reuse), OpenAI-compatible `reasoning_effort` (`off|none|minimal|low|medium|high|xhigh`) + `preserve_thinking`, JSON-string `tool_calls` history ingestion, and structured `tool_calls` SSE/JSON output.
- **CUDA Loaded-Idle Residency & Power Tuning ([`docs/power-tuning.md`](docs/power-tuning.md)):** Empirical attribution and cold-wake qualification showing Pascal (`GTX 1070 FE`, `sm_61`, `580.196.07`) drops natively `P2 -> P8` (`4.894 W`) in `~23–50 s` with zero engine flags required, plus `590+` Ada/Blackwell guidance.

---

## Qualified Model Manifest ([`manifests/models.json`](manifests/models.json))

All figures below are measured on `L6` silicon at each model's maximum qualified context (`32,768` for `9B`, `65,536` for `27B` and `35B-A3B`). Ordinary `K=0` decode and verified lossless `Hot K=6` speculative decode are reported separately to match `manifests/models.json`:

| Model ID | Container | Max Context | Single Arena | Ordinary `K=0` Greedy (`tg128`) | Verified `Hot K=6` Speculative (`tg128`) |
|---|---|---:|---:|---|---|
| `Qwen3.5-9B-idp-v2-v0.5.1` | `.pdx v2` (`3.70 GB`) | `32,768` | `5.17 GB` | `28.66 tok/s` (`GTX 1070`) · `71.09 tok/s` (`RX 6900 XT`) | `71.79 tok/s` greedy / `72.11 tok/s` `T=0.6` (`GTX 1070`) · `223.00 tok/s` greedy / `215.14 tok/s` `T=0.6` (`RX 6900 XT`) |
| `Qwen3.5-27B-idp-v2-v0.5.1` | `.pdx v2` (`10.77 GB`) | `65,536` | `13.71 GB` | `23.24 tok/s` (`RX 6900 XT`, `64K`) | `63.33 tok/s` greedy / `58.12 tok/s` `T=0.6` (`RX 6900 XT`, `64K`) |
| `Qwen4-35B-A3B-idp-v2-v0.5` | `.pdx v2` (`12.42 GB`) + `.pdxe` (`16.64 GB`) | `65,536` | `13.68 GB` | `79.54 tok/s` (`RX 6900 XT`, `64K`) | `148.89 tok/s` greedy @ `1.34 J/tok` (`RX 6900 XT`, `64K`; `171.97 / 241.6 tok/s` thinking / non-thinking `--serve`) |

---

## Prebuilt Release Binaries & Paradox Probe Packages

Download prebuilt multi-target binaries (`paradox-engine-v0.5.2-linux-x86_64-{cuda,rocm}.tar.gz`) and standalone hardware qualification kits (`paradox-probe-v0.2.1-v0.5.2-linux-x86_64-{cuda,rocm}.tar.gz`) with `SHA256SUMS` from the [GitHub Releases](https://github.com/s1mply-parad0x1cal/paradox-engine/releases/latest) page:

```sh
# 1. Verify release tarball checksums
sha256sum --strict -c SHA256SUMS

# 2. Run zero-model primitive + microbenchmark bringup with paradox-probe v0.2.1
./paradox-probe --device auto --suite bringup

# 3. Run model qualification after placing .pdx v2 / .pdxe artifacts into ./models/
./paradox-probe --device auto --models-dir ./models --stages stage0_inventory,stage3_operators,stage4_qualify
```

## Building from Source

Explicit backend and target architecture selection is required (`PARADOX_ARCH=native` is disallowed):

```sh
# NVIDIA CUDA (L6: sm_61 | L1: sm_75, sm_86, sm_89, sm_120)
make -j8 PARADOX_BACKEND=cuda PARADOX_ARCH=sm_61 all primitives

# AMD HIP Wave32 (L6: gfx1030 | L1: gfx1031, gfx1100, gfx1101, gfx1201)
make -j8 PARADOX_BACKEND=hip PARADOX_ARCH=gfx1030 all primitives
```

## Verification & Serving

Verify downloaded `.pdx v2` artifacts from this repository checkout, check hardware compatibility with `paradox-probe` (`v0.2.1`), and launch the OpenAI-compatible `--serve --coexist` server:

```sh
./tools/paradox-probe --version
./tools/paradox-probe --device auto --models-dir ./models --stages stage0_inventory,stage3_operators,stage4_qualify

./build/v0.5.2/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --profile ./profiles/gfx1030.json \
  --model ./artifacts/Qwen4-35B-A3B-idp-v2-v0.5.pdx \
  --pdxe ./artifacts/Qwen4-35B-A3B-engram-q6-v0.5.pdxe \
  --tokenizer ./tokenizer.json
```

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for Apache-2.0 licensing and upstream Qwen model attributions.
