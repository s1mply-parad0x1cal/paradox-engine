# Paradox Engine (`paradox-inference v0.5.1`)

Single-allocation static-arena GPU inference engine supporting CUDA (`sm_61..sm_120`) and HIP Wave32 (`gfx1030..gfx1201`) across hybrid linear/full-attention dense models (`Qwen3.5-9B`, `Qwen3.5-27B`) and MoE + Sparse Attention + Host-Engram models (`Qwen4-35B-A3B`) using the unified `.pdx v2` container format.

---

## Key Architecture Highlights

- **Unified `.pdx v2` Format ([`docs/v0.5/pdx-v2-spec.md`](docs/v0.5/pdx-v2-spec.md)):** Self-describing 4,096-byte page-aligned weight & state slabs (`SPINE`, `BANDED_HEAD`, `TRELLIS_TRUNK`, optional `EXPERT_BANK`, `HYBRID_STATE`, `SCRATCHPAD`), generic layer opcode descriptors (`STD_RESIDUAL_1S`, `HYPER_RESIDUAL_4x2048_R256`, `GDN_2_1`, `GDN_3_1`, `GQA_4_1`, `GQA_6_1`, `QSA_8_1_IDX4`, `FFN_DENSE_SWIGLU`, `MOE_256_8_1`, `ENGRAM_8B_8T`, `MTP_DENSE_1L`, `MTP_GRAFT_1L`), and family/normalizer metadata (`qwen35` / `qwen4`). Legacy `.pdx v1` containers are retired in `v0.5.1`.
- **Single GPU Arena & Zero Runtime Allocations:** Allocates one contiguous device buffer (`cudaMalloc` / `hipMalloc`, `alloc=1, free=1`), zero post-init GPU allocations, zero GTT spill (`0 B` `drm-memory-gtt` growth on AMD HIP), and zero host repacking across CUDA & HIP.
- **B2_PDXE_Q6 Host Engram Sidecar (`Qwen4-35B-A3B`):** Streams exact Layer-1 Engram lookups (`160M x 128`) from CPU `mmap` via a single `2 MiB` pinned DMA buffer overlapped across Layer 0 (`0 B` GTT spill, enabling full `64K` `Qwen4-35B-A3B` residency inside a 16 GiB GPU).
- **Lossless Stochastic `Hot K=6` Speculative Decoding & `--coexist` Pacing:** On-device rejection sampling across `temperature >= 0`, sub-`10 ms` client-disconnect abort recovery, multi-turn prefix checkpointing (`> 99%` reuse), and Qwen4 `reasoning_effort` (`off|low|high|xhigh`) + `preserve_thinking` OpenAI-compatible serving.
- **CUDA Loaded-Idle Residency & Power Tuning ([`docs/power-tuning.md`](docs/power-tuning.md)):** Empirical attribution and cold-wake qualification showing Pascal (`GTX 1070 FE`, `sm_61`, `580.196.07`) drops natively `P2 -> P8` (`4.894 W`) in `~23–50 s` with zero engine flags required, plus `590+` Ada/Blackwell guidance.

---

## Qualified Model Manifest ([`manifests/models.json`](manifests/models.json))

| Model ID | Container | Context | Single Arena | Highlight Performance (`Hot K=6`) |
|---|---|---:|---:|---|
| `Qwen3.5-9B-idp-v2-v0.5.1` | `.pdx v2` (`3.70 GB`) | `32,768` | `5.17 GB` | `72.11 tok/s` (`GTX 1070`, `T=0.6`) · `215.14 tok/s` (`RX 6900 XT`, `T=0.6`) |
| `Qwen3.5-27B-idp-v2-v0.5.1` | `.pdx v2` (`10.77 GB`) | `65,536` | `13.71 GB` | `63.33 tok/s` greedy / `58.12 tok/s` `T=0.6` (`RX 6900 XT`, `64K`) |
| `Qwen4-35B-A3B-idp-v2-v0.5` | `.pdx v2` (`12.42 GB`) + `.pdxe` (`16.64 GB`) | `65,536` | `13.68 GB` | `148.89 tok/s` greedy @ `1.34 J/tok` (`64K`) · `174.3 / 241.6 tok/s` (`--serve`) |

---

## Building from Source

Explicit backend and target architecture selection is required (`PARADOX_ARCH=native` is disallowed):

```sh
# NVIDIA CUDA (sm_61, sm_75, sm_86, sm_89, sm_120)
make -j8 PARADOX_BACKEND=cuda PARADOX_ARCH=sm_61 all primitives

# AMD HIP Wave32 (gfx1030, gfx1031, gfx1100, gfx1101, gfx1201)
make -j8 PARADOX_BACKEND=hip PARADOX_ARCH=gfx1030 all primitives
```

## Verification & Serving

Verify downloaded `.pdx v2` artifacts, check hardware compatibility with `paradox-probe` (`v0.2.1`), and launch the OpenAI-compatible `--serve --coexist` server:

```sh
./tools/paradox-probe --version
./tools/paradox-probe --device auto --models-dir ./models --stages stage0_inventory,stage3_operators,stage4_qualify

./build/v0.5.1/hip-gfx1030/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --ctx-size 65536 --profile ./profiles/gfx1030.json \
  --model ./artifacts/Qwen4-35B-A3B-idp-v2-v0.5.pdx \
  --pdxe ./artifacts/Qwen4-35B-A3B-engram-q6-v0.5.pdxe \
  --tokenizer ./tokenizer.json
```

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for Apache-2.0 licensing and upstream Qwen model attributions.
