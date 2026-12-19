# Paradox Engine v0.8.1 requalification

**Gate V8.1-B** · `GATE_V8_1_B_PASS`

The hardware run used commit `cae803dc7a03d6a7f51d1974ff7ae806f7e38f13`. The `csrc/` tree stayed at `b7c2c831fbcd43c9192c97180ae31f93fe40587a` through packaging. All ten targets passed. The two Q8 snapshot helpers increased runner counts from 357 to 359 on CUDA and from 529 to 531 on Wave32 HIP.

**11 hardware checks and 1 clean packaging check passed under the recorded criteria.** The separate HTTP cache comparison accepted one prefix match. See the replay details below before interpreting this as an exactness claim.

> **Upgrade action** — Re-embed image-derived rows indexed through the v0.8.0 HTTP embeddings endpoint. Text-only rows are unaffected. See the [v0.8.0 errata](../v0.8/errata-v0.8.1.md).

## 1. Gate Check Matrix

| Check | Status |
|---|---|
| `compile_matrix_10_targets_zero_spill` | `PASS` |
| `muse_52l_arena_map` | `PASS` |
| `muse_52l_r1_prefill_parity` | `PASS` |
| `r5_independent_python_penalty_oracle` | `PASS` |
| `muse_52l_r4_extended_rollbacks_and_server_replay` | `PASS` |
| `muse_40960_greedy_stoch_and_64k_bench` | `PASS` |
| `pdxv_6sidecar_disk_unpack_and_equal_byte_neg` | `PASS` |
| `multimodal_fidelity_and_pe_vit_multitile` | `PASS` |
| `http_6parent_and_cross_gpu_offload` | `PASS` |
| `paradox_probe_v027_with_vision_full_sha` | `PASS` |
| `v070_text_only_non_regression_5_models` | `PASS` |
| `clean_ubuntu2204_tarballs_and_smoke` | `PASS` |

## 2. Step 1 — `52L` `Muse-Glimmer-30B` & `R5` Oracle (`gfx1030` + `sm_61`)

- **R2 and R3** verified a 13,522,272,256 B static arena with no persistent overlaps, one allocation and one free. The 13 global KV rings use 463,470,592 B, the 39 sliding-window rings use 43,450,368 B and the five DFlash rings use 22,282,240 B.
- **R1** passed 10/10 final-row checks at 63, 64, 65, 512 and 2,048 tokens in ordinary and `--coexist` modes. Minimum cosine was 0.99996200.
- **R5** matched the independent Python oracle in all 12 comparisons at K=0 and hot K=4. Presence, frequency and repetition penalties each changed token selection.
- **R4** passed 96/96 forced rollbacks at K=15 across positions 511, 2,047, 2,048, 4,095, 65,520 and 65,532. The split-K transition, confidence truncation and post-interruption replay passed. Four of five cached HTTP responses matched exactly. The `w17` response passed a prefix exception.
- **Greedy verification** found zero divergences across 40,960 tokens between K=0 and hot K=4 with zero GTT growth in both runs.
- **Stochastic verification** passed 17/17 checks on both GPUs at vocabulary size 202,048. The separate 248,320-token Monte Carlo fixture measured a maximum total variation distance of 0.008544.

### Fresh-Snapshot `Muse-Glimmer-30B` Depth Benchmarks (`gfx1030`, Per-Mode Energy Estimates)

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `K=0 T=0` (tok/s / J/tok) | `hot K=4 T=0` (tok/s / J/tok) | `K=0 T=0.6` (tok/s / J/tok) | `hot K=4 T=0.6` (tok/s / J/tok) | GTT Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` | 149.56 | 155.12 | 17.42 / 11.6871 | 23.73 / 8.2672 | 17.32 / 11.8308 | 24.19 / 7.95 | 0 B |
| `32768` | 64.16 | 65.17 | 9.68 / 16.1343 | 21.56 / 8.1832 | 9.67 / 16.1437 | 22.21 / 7.9127 | 0 B |
| `65536` | 38.74 | 39.1 | 6.42 / 21.4735 | 11.82 / 14.3494 | 6.42 / 21.4657 | 11.51 / 14.7194 | 0 B |

Energy per output is derived from sampled power and mode throughput. The measurements describe the listed depths and K values. They do not establish an optimal drafting policy on independent prompts.

## 3. Step 2 — Multimodal Fidelity, 6-Parent HTTP & `v0.7.0` Non-Regression

- All six sidecars passed disk-byte unpacking. The equal-size fixture with an altered parent SHA was rejected.
- All six `vit-dump` comparisons against the untiled Python FP32 reference passed with minimum cosine 0.99999881.
- **Muse PE_VIT** at 1920×1072 measured cosine 0.99996436 and maximum absolute difference 3.5 between default tiling and forced `kv_tile=64`. The default large-image result scored 0.99987525 against untiled FP32. The six small-image comparisons use a separate fixture set.
- Ten native HTTP server runs covered all six parents and cross-GPU offload.
- `paradox-probe v0.2.7 --with-vision` passed with full SHA-256 checks on CUDA and HIP.
- **Five v0.7.0 models** passed same-build checks across 5,120 decoder tokens and one encoder norm check. The anchor stores expectations, without archived token IDs or vectors for an exact cross-version comparison.

## 4. Step 3 — Clean Ubuntu 22.04 LTS Release Tarballs & Smoke

| Tarball | SHA-256 | Bytes |
|---|---|---:|
| `paradox-engine-v0.8.1-linux-x86_64-cuda.tar.gz` | `04ee082758c295c8f24aabe458e18da8b508fad0e4d5e57fd4217b0f1f6b77d5` | 70,087,244 |
| `paradox-engine-v0.8.1-linux-x86_64-rocm.tar.gz` | `149a64f18e444833cd198430a3c3bdf4a174e2fb2f06e0346661d20574aa464a` | 20,344,013 |
| `paradox-probe-v0.2.7-v0.8.1-linux-x86_64-cuda.tar.gz` | `99920d42b31e57bf3a21a94b1bc63daf8774134d0319c5d6ddff60984a167b55` | 113,368,431 |
| `paradox-probe-v0.2.7-v0.8.1-linux-x86_64-rocm.tar.gz` | `38a6dac12eb228cede3d8ec522a598d1bb5e124d2fae6d01e7572f6176a3713c` | 24,646,583 |

The [packaging receipt](receipts/step3/tarballs-and-smoke.json) binds the [ABI audit](receipts/step3/packaged-abi.json), [ISA audit](receipts/step3/packaged-isa.json), live evidence and all 11 input receipts by SHA-256. Ten runtime receipts include native fingerprints. The standalone compile matrix has no embedded binary fingerprint. The packaged binaries were audited separately.

**Build inputs.** A clean export of source commit `8612381a324b78a130b7c86022e1d72d13c3a073`, tree `d0a782674e9fef166d6177e2a48fb0d398b2525f` contained 385 tracked files, no `eval/` tree and no calibration cache. Both backends used only the [four externally verified panels](../../tools/release/README.md). The final public commit adds the qualification records. For a repeat build, set export mtimes to Unix second `1797701448` with `git archive --mtime=@1797701448`, then set `SOURCE_DATE_EPOCH=1797699904` and `RELEASE_JOBS=4`. CUDA can embed source timestamps even when the tar header timestamp is fixed.

**Diagnostic correction.** The first HIP release diagnostic ran past the last allocated target row. At K=15 the host fixture read a nonexistent sixteenth draft index before testing the bound. The lookup now runs only when a restore is needed. All four kits were rebuilt. [Code comparison](receipts/step3/packaged-runner-comparison.json) found matching host and device code on all ten targets. All five HIP runners matched byte for byte. The five CUDA runner hashes changed with embedded source timestamps and GNU build IDs, so whole-file equality across the two exports failed. The fixture links only into `paradox-primitives`. Original native hashes, supplemental native tests and packaged hashes are separate in the receipt.

**ABI and ISA.** All 30 ELF copies passed. The peak requirements were GLIBC 2.34 and GLIBCXX 3.4.30. No forbidden dependencies or build-host search paths were found. Each CUDA target has 359 runner and 226 diagnostic kernels. Each Wave32 HIP target has 531 and 398 respectively. The audits found zero spills, unmasked CUDA warp operations or non-Wave32 HIP kernels. Each engine runner is byte-identical to its copy in the matching probe kit.

| Target | `paradox-run` SHA-256 | `paradox-primitives` SHA-256 |
|---|---|---|
| `hip-gfx1030` | `fede6a4367038d76b1f082e70c65ac379c44b1c26de8996f83df8573872422de` | `f0c4f8daa7666596d5fa7e01305d31e64ca5ad05c4d6761ed39347706a2901aa` |
| `hip-gfx1031` | `0ca78e0f746282e234c9294e38699e687e59d1395cfff4424b18cabf386c4870` | `dd46cf68135e932799295931e870a0d1b636138b18c5ab0a81b7cf63a248b696` |
| `hip-gfx1100` | `007aa9bdfbd066ac8ce95d5a10f5310554c2e729a4df8e65e83f00cd13b47551` | `9a704c6275e84646036927df1c78251d426292d0ac52666c6b31372c735f9b1c` |
| `hip-gfx1101` | `54fa464d1e3e0993c705bf222a97fdee30ec7e995aa3478d720df154282ca874` | `133c46e956df464b7552976f107ef63219014806abec103a81e2b168b693fa57` |
| `hip-gfx1201` | `b6d2ae80b0b62bbe17f7803be2364893f2c1f2d7e802dfb32a38b06bb9534201` | `c5c8b5e63195044aa840a252f197f2aca764f2f4a44f2a8e0f0d13ba720504db` |
| `cuda-sm_120` | `8d03e8219bf87823f90211cb0c7133f69e414bea4211e46e9b1b77625078e3fa` | `426edbc249ee3d3128c12bf23b9e2b3ffce99e844b918908070e44581e7b5c1a` |
| `cuda-sm_61` | `badd9f5514ff28c5e610dd3d273637319c557445afd62ce7ced01c1bc8024ff7` | `7d6cbcf6da835d3d26178ee0e2adbdb4fabdfaf0dab99bd8cb024d9568d2ffa5` |
| `cuda-sm_75` | `79b61eb14f5561605827f467a7015c670ae336de03700a80d976c20832eebb8e` | `3e9b862bc721603bbc96fcb1c4b4d8df6eeda5b58195e5813ac5107310842aab` |
| `cuda-sm_86` | `e2fa3791ad4e75ad7e3cbdb1f75379cc8621937048a6cacb718c6008580bc240` | `85798a55bcc2817b3744e61af8002e12bc5d2c3158a29f81f7637ee59a8c113c` |
| `cuda-sm_89` | `2fb8865acd00bb474788c4febf20b858f35b7d8f5f6f704b94b1cdec9c333c47` | `beaad721841636d0f9a8436870a908362eb16de0f1e09d75471e1fb01176f794` |

## 5. Live checks and independent audit

**GTX 1070 FE and RX 6900 XT.** Both clean-room bringup suites passed inventory, primitives and microbenchmarks. ZIP and internal file checksums verified. Both packaged probes passed 7/7 primitives and 17/17 checks at vocabulary size 202,048, with zero canary corruption. Both packaged runners served a four-row mixed embedding batch at 768, 512, 256 and 128 dimensions. The two standalone image rows in each batch matched the CLI with maximum absolute error 0. All rows had unit norm within 0.0001. Both encoder servers reported two allocations and two frees at exit (578,797,568 B). Muse reported one allocation and one free (13,522,272,256 B) on the Radeon.

**HTTP replay.** The [original R4 record](receipts/step1/muse-r4-rollbacks.json) includes 96 exact forced rollbacks. Its separate HTTP comparison accepted `w17` when the cached text was a prefix and reasoning matched. The long `w2047` and `w2048` fixtures used long prompts followed by 16 generated tokens. The short `w17` case is below the sliding-window wrap boundary.

The packaged replay reused 75 prompt tokens. At output position 6 the cached turn emitted stop token 200008. The fresh turn emitted 372 and continued until position 13. Both returned `stop`. The difference reproduced with speculation disabled at all three priming lengths (1, 16, 17) with the second request held fixed. It does not require K=4 or 17 prior writes. The cached turn processed a 9+7 token suffix and the fresh turn processed 91 tokens. The event stream contains no score margins, so an EOS score tie remains unproven.

**Review scope.** V1a–e cover image placement, tiled attention, fidelity definitions, device attribution and parent rejection. The six HTTP parents include an offloaded Muse run with separate trunk and vision accounting. Some native vision dumps infer frees from pre-exit counters. The exit figures above come directly from the packaged processes. Historical fixed-trunk KL and retrieval comparisons remain distinct from these implementation checks. No new full-teacher quality panel was scored.

R1–R5 cover prefill rows, speculative workspace limits, the physical ring map, transaction boundaries and explicit greedy penalties. Q1–Q3 cover malformed or incomplete evidence, exact K selection and mode-level measurement. The independent static audit rechecked the matrix counters and four native binary digests. No fresh disjoint policy selection or universal throughput improvement is claimed.

**Live installation.** The atomic switch verified 28 files, preserved the 24-file v0.8.0 rollback installation and retained the unchanged UI. The router returned HTTP 200 with no loaded workers, GPU handles or attributed VRAM before and after. All 14 model and sidecar pins remain unchanged.
