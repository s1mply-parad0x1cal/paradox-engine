# Paradox Engine Architecture (`.pdx v2`, `.pdxe`, `.pdxv` & Static-Arena Runtime)

Paradox Engine compiles open-weight transformer, hybrid-recurrence (`GDN`), sparse/MoE (`QSA` + `256`-expert MoE + `Engram`), block-diffusion (`DFlash`), and bidirectional encoder checkpoints into page-aligned hardware-envelope slab images executed inside a single static GPU allocation.

---

## Key Architecture Highlights

- **Unified `.pdx v2` Format ([`v0.5/pdx-v2-spec.md`](v0.5/pdx-v2-spec.md)):** Self-describing 4,096-byte page-aligned weight & state slabs (`SPINE`, single tied or untied `BANDED_HEAD`, `TRELLIS_TRUNK`, optional `EXPERT_BANK`, `HYBRID_STATE`, `SCRATCHPAD`), generic layer opcode descriptors (`STD_RESIDUAL_1S`, `HYPER_RESIDUAL_4x2048_R256`, `GDN_1_1`, `GDN_2_1`, `GDN_3_1`, `GQA_4_1`, `GQA_6_1`, `QSA_8_1_IDX4`, `FFN_DENSE_SWIGLU`, `FFN_DENSE_SWIGLU_POSTNORM`, `MOE_256_8_1`, `ENGRAM_8B_8T`, `MUSE_SWA_GATED_32_2`, `MUSE_GLOBAL_NOPE_GATED_32_2`, `MTP_DENSE_1L`, `MTP_GRAFT_1L`, `MTP_DFLASH_16`), compact `544 B` 2-head `KvRow2`, and family/normalizer metadata (`qwen35`, `qwen4`, `muse_atem`, `gemma4_unified`, `NONE`).
- **Companion `.pdxv v1` Multimodal Sidecars:** Optional vision/audio sidecars (`QWEN_MROPE_VIT`, `PE_VIT`, `GEMMA4_BIDIR_VIT`, `GEMMA4_UNIFIED_MM`) verified against `parent_pdx_sha256` and mapped into one dedicated static `VISION_ARENA` (either co-resident on the primary GPU or isolated on a secondary GPU via `--vision-device` with `0`-ULP cross-GPU projection parity).
- **Single GPU Arena & Zero Runtime Allocations:** Allocates one contiguous device buffer (`cudaMalloc` / `hipMalloc`, `alloc=1, free=1`, or `alloc=2, free=2` when `--vision` adds `VISION_ARENA`), zero post-init GPU allocations, zero GTT spill (`0 B` `drm-memory-gtt` growth on AMD HIP), and zero host repacking across CUDA & HIP.
- **Flexible `.pdxe` Engram Sidecar Residency (`Qwen4-35B-A3B`, `v0.5.3`):** Supports both `PDXE_HOST_Q6` (`16.64 GB`, `104 B/row`) and compact `PDXE_HOST_Q4` (`11.52 GB`, `72 B/row`, `+0.009` `WikiText-2` PPL) across four runtime modes (`--pdxe-mode <host|demand-paged|vram|auto>`):
  - `host` (default on `16 GiB` GPUs): Pre-populated CPU `mmap` + single `2 MiB` pinned DMA buffer overlapped across Layer 0 (`0 B` GTT spill; requires `>= 18.5 GiB` `MemAvailable` for `Q6` or `>= 12.48 GiB` for `Q4`).
  - `demand-paged` (`--pdxe-demand-paged`): `MADV_RANDOM` OS page-cache paging requiring only `>= 512 MiB` `MemAvailable` (enabling `16 GB` RAM hosts and default WSL2 VMs on fast NVMe storage).
  - `vram` (`--pdxe-vram`): Extends the **single** `StaticArena` allocation (`alloc=1, free=1`) by `align4096(pdxe.data_bytes)` (`23.47 GiB` total `64K` arena with `Q4` on `24 GiB` GPUs; `28.24 GiB` with `Q6` on `>= 32 GiB` GPUs), unmaps the host `.pdxe` file after load (`0 B` runtime host RAM / `0 B` pinned DMA), and gathers `16` hash rows directly on-device (`0 B` timed H2D).
  - `auto`: Automatically selects `vram` whenever free VRAM fits the combined `.pdx + .pdxe` arena, else `host` if `MemAvailable` meets the sidecar floor, else `demand-paged`.
- **Canonical Input Tiles & Lossless Speculative Decoding:**
  - `CanonicalPrefill` replays incomplete trailing input tiles on cached `Qwen3.5-9B` continuations so multi-turn prompt arithmetic matches full-segment evaluation regardless of chunk arrival boundaries.
  - On-device rejection sampling across `temperature >= 0` (`Hot K=6` / `Hot K=4`, `Gemma4MTP`, and `5L` `MTP_DFLASH_16`), `--coexist` desktop pacing, sub-`10 ms` client-disconnect abort recovery, multi-turn prefix checkpointing (`> 99%` reuse), OpenAI-compatible `reasoning_effort` + `preserve_thinking`, structured `tool_calls`, opt-in source-verified `retrieval`, strict UTF-8/HTTP/NFC hardening, and continuous `libFuzzer + ASan/UBSan` coverage (`make fuzz` / `make check-host`).
- **10-Target Wave32 & Pascal-to-Blackwell Zero-Spill Kernel Invariants:**
  - Explicit `PARADOX_BACKEND` and `PARADOX_ARCH` builds (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120` on CUDA; `gfx1030`, `gfx1031`, `gfx1100`, `gfx1101`, `gfx1201` on Wave32 HIP via `-mno-wavefrontsize64`).
  - Every shipped CUDA kernel is CI-audited for `STACK:0`, `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`, and mandatory `.sync.` warp masks (`shfl.sync.*` / `vote.sync.*`) on all post-Volta (`sm_75+`) targets (`../tools/ci/audit_cuda_spills.py`).
  - Every shipped HIP kernel is CI-audited for `.wavefront_size: 32`, `.private_segment_fixed_size: 0`, `.vgpr_spill_count: 0`, `.sgpr_spill_count: 0`, and zero `scratch_load`/`scratch_store` instructions (`../tools/ci/audit_hip_spills.py`).
- **CUDA Loaded-Idle Residency & Power Tuning ([`power-tuning.md`](power-tuning.md)):** Empirical attribution and cold-wake qualification showing Pascal (`GTX 1070 FE`, `sm_61`, `580.196.07`) drops natively `P2 -> P8` (`4.894 W`, `4.889 W` co-resident with `.pdxv` across `10/10` exact cold wakes) in `~23–50 s` with zero engine flags required, plus `590+` Ada/Blackwell guidance.
- **Zero-VRAM Wayland Telemetry (`paradox-ui`):** The worker publishes local shared-memory beacons and events for the optional CPU-only Rust Wayland HUD and Bistable Workbench (`ui/`). Decoder observation cost `0.30%` in the original two-GPU replay; encoder observation measured `0.505%` on Pascal and `-0.151%` on RDNA2 (within timing variation on Radeon). The UI recorded zero surface commits during five idle seconds and opens zero GPU device nodes. See [observer tests](v0.7/embeddinggemma2/results.md).

---

## Design Trade-offs vs. GGUF & Loopback Security Model

- **Compiled Hardware-Envelope Containers vs. General-Purpose `GGUF`:** `llama.cpp` / `GGUF` prioritizes broad model-architecture portability across hundreds of model families via general runtime dequantization. Paradox Engine intentionally makes the opposite trade: `.pdx v2` is an ahead-of-time compiled slab format paired with zero-spill architecture-specific kernel tiles (`ArchTraits` CUDA + Wave32 HIP). Supporting a new model architecture requires explicit `.pdx v2` block-descriptor opcodes and 10-target ISA spill qualification, in return for fitting full `64K` `27B` and `35B-A3B` + `Hot K=6` MTP inside a single `16 GiB` GPU allocation (`0 B` GTT spill, `148.89–241.6 tok/s` on `RX 6900 XT`).
- **Loopback-Only Server Surface & Continuous Fuzzing ([`../SECURITY.md`](../SECURITY.md)):** `paradox-run --serve` is designed as a zero-allocation (`0 B` post-init `RssAnon` growth) local inference worker behind a local router (such as `llama-swap`) or desktop agent, and **refuses to bind non-loopback interfaces** (`127.0.0.1` only). If exposing endpoints across a network, place a hardened TLS/auth reverse proxy in front of `127.0.0.1`. All HTTP request framing, UTF-8 JSON parsing, NFC/PCRE2 BPE pretokenization, multimodal `image_io`, source-verified `retrieval`, and `<tool_call>` parsers are continuously verified under `clang++ -fsanitize=fuzzer,address,undefined` (`make fuzz`, gated in [`../.github/workflows/ci.yml`](../.github/workflows/ci.yml)).

---

## Loopback HTTP server

`csrc/server/server.cpp` owns the listener, request routing, admission queue and worker
lifecycle. The worker owns one `http/handler.h` instance across turns. It retains the
tokenizer and rendered role prefix, retrieval scratch, and stored Responses history.
Request views borrow the active queue slot or the worker's wire buffer only until
`execute_turn` returns. The runtime still owns model state and device checkpoints.

Under `csrc/server/http/`, `transport.cpp` handles socket I/O, `options.cpp` parses
startup options, and `observer_state.cpp` serves the observer endpoints. The worker
enters `handler.cpp` for turn setup and calls `responses.cpp` or `retrieval_turn.cpp`
for their respective API operations. Chat preparation, decoding and JSON/SSE output
live in `chat_request.cpp`, `chat_decode.cpp` and `chat_output.cpp`. The worker passes
the prepared request directly to decoding while the underlying buffers remain alive.

`make check-host` links those same sources to a deterministic CPU worker for loopback
tests, including exact-repeat cache accounting, cancellation and response history.

## Runtime qualification

The GPU runner owns the model, dispatch table, streams, arena and checkpoint transfers.
`csrc/runtime/runner_host.h` exposes the panel rows, token sequences and checkpoint
operations to ordinary C++ callers. `qualification.h` declares the offline commands.
The Qwen, Gemma and Muse drivers use the narrow device operations declared beside each
driver. A driver borrows the loaded runtime for one command. Host buffers used in
asynchronous transfers must remain alive until the runtime stream synchronizes.

The default build links `qwen9b_qualify.cpp`, `gemma_qualify.cpp` and `muse_audit.cpp`
as separate host objects. `PARADOX_QUALIFY=0` omits those objects and their runner
entry points for development. `PARADOX_REPRODUCIBLE=1` always enables qualification.
Use a separate build directory for reproducible builds. `make check-host` exercises
the drivers against mock operations and checks both backend link plans without GPU access.

## Foundational Research

- **Lookup-Free Trellis Quantization & Hadamard Incoherence:** Albert Tseng et al., [*QTIP: Quantization with Trellises and Incoherence Processing*](https://arxiv.org/abs/2406.11235) (`1MAD` bitshift trellis & `FWHT` rotation) and [*QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*](https://arxiv.org/abs/2402.04396); Elias Frantar et al., [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323) (Cholesky Hessian error compensation).
- **Lossless Speculative Decoding & Rejection Sampling:** Yaniv Leviathan, Matan Kalman & Yossi Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192); Charlie Chen et al., [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318).
- **Hybrid Recurrence & Multi-Stream Residual Architectures:** Songlin Yang, Jan Kautz & Ali Hatamizadeh, [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464); Defa Zhu et al., [*Hyper-Connections*](https://arxiv.org/abs/2409.19606).
- **Counter-Based Device PRNG:** John K. Salmon, Mark A. Moraes, Ron O. Dror & David E. Shaw, [*Parallel Random Numbers: As Easy as 1, 2, 3*](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) (`Philox-4x32-10` deterministic on-device stochastic sampling).
