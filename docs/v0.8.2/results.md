# Paradox Engine v0.8.2 qualification

**Scope.** This maintenance release corrects Muse prefix reuse and accelerates Muse global attention and high-resolution vision. The model format, artifact pins, static arena sizes and speculative policy are unchanged. Measurements used the RX 6900 XT at its existing −50 mV setting and a GTX 1070 FE. Cross-compilation extends to ten targets. Only these two devices have new measurements.

## B1 — Isolated comparisons

The [Phase A profile](p2a-trace-and-cache-report.md) identified two expensive operations. Each experiment held the other path at revision `f2a400e9466a`. These instrumented test builds are identified separately from the subsequent release binaries. Speedup is mean baseline time divided by mean candidate time. The acceptance rule required both orders to improve and the mean time saved to exceed the larger of the two within-arm sample standard deviations. The small samples measure repeatability on this workstation.

### Muse on the Radeon

For M=1 and M=5 global attention, one Wave32 group handles four query heads. The kernel preserves the 16 splits, FP32 reduction order and exponential precision. Other widths, architectures, local attention and the DFlash policy keep their prior dispatch. [Decoder trials](receipts/b1/decoder.json) used one populated ring per depth, identical restored state and prompt hashes, and 32 output tokens per trial with coexistence enabled. ABBA and BAAB yielded four measurements per arm. Each began at or below 55°C. Warmups compared the actual partial maxima, normalizers and context bytes. All token hashes agreed across kernels and K. Cooldown and restore copies are outside the measured windows.

| Context | K | Baseline → candidate tok/s | Speedup | Board J/token |
|---|---:|---:|---:|---:|
| 4K | 0 | 17.30 → 18.68 | 1.080× | 11.11 → 10.71 |
| 4K | 4 | 29.46 → 31.45 | 1.068× | 6.11 → 5.82 |
| 32K | 0 | 9.67 → 14.29 | 1.478× | 15.81 → 12.76 |
| 32K | 4 | 22.42 → 31.91 | 1.423× | 7.50 → 5.69 |
| 64K | 0 | 6.43 → 11.20 | 1.742× | 21.18 → 14.85 |
| 64K | 4 | 8.60 → 14.50 | 1.686× | 19.42 → 13.05 |

The [release binary confirmation](receipts/b2/decoder-confirmation.json) reproduced all 16 Phase A trace token hashes. At 64K the uninstrumented coexistence runs improved 1.736× for K=0 and 1.679× for K=4. At 512 tokens they measured 0.999× and 1.005×. Expect the benefit primarily at longer contexts.

### Vision worker

The 72- and 96-wide head specializations compact the shared query tile and add one float4 to the pitch of each K/V row. This distributes simultaneous reads across banks while preserving FP32 accumulation order. The [worker comparison](receipts/b1/vision.json) covers pipe transfer, resize, encoder and BF16 readback with the trunk absent. Both orders matched the baseline BF16 bytes on the same device. The first Pascal Muse pair started 10°C apart and is retained but excluded. The replacement pair and reversed order brought the largest start difference among retained pairs to 2°C and the largest mean core clock difference below 2%. A 384×384 warmup preceded both measured sizes.

| GPU | Parent | Pixels | Baseline → candidate seconds | Speedup | Board J/image |
|---|---|---|---:|---:|---:|
| GTX | Muse | 1024×768 | 10.60 → 8.05 | 1.317× | 1145 → 1003 |
| GTX | Muse | 1920×1072 | 51.79 → 37.64 | 1.376× | 5514 → 4793 |
| GTX | 9B | 1024×768 | 4.42 → 2.86 | 1.545× | 429 → 343 |
| GTX | 9B | 1920×1072 | 28.92 → 17.82 | 1.622× | 2873 → 2314 |
| Radeon | Muse | 1024×768 | 3.57 → 2.93 | 1.219× | 713 → 666 |
| Radeon | Muse | 1920×1072 | 17.75 → 14.06 | 1.262× | 3149 → 2876 |
| Radeon | 9B | 1024×768 | 1.53 → 1.07 | 1.433× | 247 → 204 |
| Radeon | 9B | 1920×1072 | 9.44 → 6.20 | 1.523× | 1628 → 1360 |

## B2 — Release binaries

### Muse fresh snapshots

[All six depth runs](receipts/b2/muse-depth.json) used the pinned evaluation panel and the extracted Radeon runner. Each trial restored a populated prefix. These results use 128-token generations with coexistence disabled, a different workload from the 32-token cyclic traces above. The cells show median tok/s over three trials. Decode cells also give median J/token integrated from device power over the timestamped generation interval. Prefill energy in the receipt uses an estimated end time from stdout and should be treated separately. Process GTT growth was zero at every depth.

| Context | pp512 | pp2048 | Greedy | Hot K=4 | Sampled K=0 | Sampled K=4 |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 154.49 | 159.31 | 18.77 / 11.32 | 25.23 / 7.82 | 18.63 / 11.44 | 27.40 / 7.19 |
| 32K | 71.78 | 72.84 | 14.30 / 13.26 | 30.51 / 6.39 | 14.27 / 13.29 | 30.41 / 6.39 |
| 64K | 44.43 | 44.80 | 11.25 / 15.45 | 20.91 / 9.34 | 11.25 / 15.62 | 16.51 / 11.96 |

Sampling used T=0.6, top-p 0.95, top-k 20 and seed 42. The JSON includes K=3, 7 and 15 and all individual windows. Token acceptance depends on prompt and sampling policy.

### Correctness

- [159 cache comparisons](receipts/b2/cache-parity.json) passed. The 39 HTTP comparisons cover Muse and Qwen. The 120 direct comparisons include 80 hits and 40 guarded replays. The original Muse stop case matches through EOS.
- [40,960 greedy tokens](receipts/b2/muse-greedy.json) agreed across K=0 and hot K=4. All [96 K=15 rollbacks](receipts/b2/rollbacks.json) preserved the ring, including both 64K wrap positions. All [12 penalty cases](receipts/b2/penalties.json) agreed with the oracle.
- **Observer limitation.** A deliberate SSE disconnect during a sliced step can return the server to idle without a terminal turn receipt. An initial test timed out waiting for that receipt. The [event-based replay](receipts/b2/http-interrupt-gfx1030.json) observed six committed tokens before interruption, an idle server, zero cached tokens on retry and 24/24 matching committed IDs plus an identical response hash versus fresh. The mid-step exception path invalidates the session but bypasses normal receipt finalization. Follow-up should publish one terminal abort event there and test both disconnect timings.
- [Pascal](receipts/b2/primitives-sm_61.json) and [Radeon](receipts/b2/primitives-gfx1030.json) each passed 7/7 primitives and 17/17 stochastic checks over the 202K vocabulary with no canary corruption.
- [Five historical checks](receipts/b2/nonreg-v070.json) passed. Four Qwen hot runs each matched a v0.7.0 digest covering 32 × 64 tokens, in addition to the configured greedy comparisons. EmbeddingGemma matched three reference FP32 vectors byte for byte and passed the independent norm test.
- [Host checks](receipts/b2/host.json) passed 250,000 server and 250,000 image fuzz iterations with ASan/UBSan and 11 Rust release tests.

### Paired vision placement

Multimodal HTTP passed on all six parents across nine model/device combinations. Full-digest qualification with `paradox-probe 0.2.7 --with-vision` passed all five stages on [Pascal](receipts/b2/probe-sm_61.json) and [Radeon](receipts/b2/probe-gfx1030.json) with three parents per device. Both ZIPs passed internal and external checksum verification and privacy checks. A [wrong-parent sidecar](receipts/b2/probe-sm_61-negative.json) failed as expected.

[Two mirrored blocks](receipts/b2/placement.json) used a new process per placement, three uncached requests per process, T=0 and eight output tokens. All 24 responses matched their Phase A hashes and all six model/size pairs agreed across placements. Across pairs, idle board headroom differed by at most 71.5 MiB and per-request Radeon starting junction by at most 4°C. The desktop remained live. The reverse Muse pair includes a wait for headroom between arms.

The Radeon always ran the trunk. “GTX” offloads the encoder only. Times are means in ms, with the single Phase A TTFT for orientation. Use B1 for controlled kernel comparisons. Stage timers can overlap. Energy integrates board power across the entire client request, including idle draw, on the Radeon alone for local vision or both cards for offload. Memory figures are per-process maxima in MiB across the two trials.

| Parent | Image | Encoder | Encode | Transfer | Trunk prefill | TTFT A → B | Decode | J/image | VRAM AMD / NV | AMD GTT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse | 384×384 | Radeon | 526.0 | 0.79 | 1155.8 | 1789 → 1728 | 205.7 | 392.6 | 14195.4 / — | 10.07 |
| Muse | 384×384 | GTX | 1450.0 | 5.92 | 2301.7 | 4061 → 3807 | 206.6 | 809.4 | 13063.6 / 1220.0 | 10.07 |
| Muse | 1024×768 | Radeon | 2962.9 | 2.74 | 4156.9 | 7770 → 7180 | 232.0 | 1612.6 | 14195.4 / — | 10.07 |
| Muse | 1024×768 | GTX | 7908.4 | 26.84 | 10504.5 | 21071 → 18505 | 231.9 | 3785.4 | 13063.6 / 1220.0 | 10.07 |
| Muse | 1920×1072 | Radeon | 14062.6 | 7.16 | 13495.4 | 31311 → 27646 | 266.8 | 5754.1 | 14195.4 / — | 10.07 |
| Muse | 1920×1072 | GTX | 38150.2 | 71.32 | 30792.3 | 82195 → 69108 | 267.7 | 12780.8 | 13063.6 / 1220.0 | 10.07 |
| 9B | 384×384 | Radeon | 174.1 | 0.43 | 176.0 | 394 → 379 | 48.6 | 68.4 | 5565.3 / — | 10.07 |
| 9B | 384×384 | GTX | 455.9 | 2.66 | 175.8 | 718 → 668 | 49.4 | 112.1 | 5094.2 / 558.0 | 10.07 |
| 9B | 1024×768 | Radeon | 1048.2 | 1.04 | 473.2 | 2033 → 1569 | 48.9 | 348.0 | 5565.3 / — | 10.07 |
| 9B | 1024×768 | GTX | 2737.2 | 12.81 | 472.1 | 4809 → 3284 | 49.2 | 588.8 | 5094.2 / 558.0 | 10.07 |
| 9B | 1920×1072 | Radeon | 6199.1 | 2.87 | 1172.9 | 10683 → 7459 | 49.3 | 1721.8 | 5565.3 / — | 10.07 |
| 9B | 1920×1072 | GTX | 17519.7 | 32.57 | 1168.0 | 29743 → 18843 | 49.4 | 3282.2 | 5094.2 / 558.0 | 10.07 |

Radeon process GTT stayed flat throughout each of the 24 requests. At 1920×1072, offloading Muse saved 1,132 MiB of Radeon VRAM but added 41.46 seconds to first token. Encoder time accounted for 24.09 seconds of the difference and measured trunk prefill for another 17.30 seconds. Transfer alone took about 71 ms. The reason for the longer trunk time remains open.

**Desktop policy.** Same-device Muse used two allocations totaling 14,709,604,352 bytes and freed both. Free board memory bottomed out at 861.3 and 842.8 MiB on the completed runs. Keep the existing `--vision-device 0000:05:00.0` offload route for desktop use. The faster local placement needs a quiet desktop.

### Workstation safeguards

[Excluded attempts](receipts/b2/watchdog.json) contributed no rows to the reported results. The first Muse greedy run stopped after 41 rows when free board memory fell to 670 MiB. A complete 64-row retry supplied the result. A Qwen 27B hot run stopped after 24 rows at 100°C. The complete replacement used the earlier 20 ms coexistence yield and peaked at 78°C. Both stopped processes reported one allocation and one free. Two reverse-order Muse vision attempts stopped at 765 and 751 MiB free. Both released both arenas. The retry required a quiet desktop before startup. The guard retained its 32 GiB memory scope, 93–94°C pause, 78°C resume, 100°C hard stop and 768 MiB emergency floor. The [gate](gate-v8.2-b.json) summarizes completed runs separately from these stops.

## B3 — Ubuntu 22.04 release kits and local installation

The [build inventory](receipts/b3/packaged-validation.json) binds internal freeze `b7611fbb42962a27187ee23c42e35715a7553ef0` to public build commit `4bbe1aceb961499af4188096598505893b732096`, tree `75c8dd0c98d5a49150a0df943a27196a9222800c` and epoch `1797718915`. The final staged update adds qualification documents only. The 400-file export had no internal evaluation tree and used four external SHA-verified panels. Shared runtime, UI, tools, manifest and profile blobs matched. Four older differences remain unchanged in the v5 compiler and three v0.7 EmbeddingGemma reports. All [14 artifact hashes](receipts/b3/artifacts.json) match Phase A.

The [ELF audit](receipts/b3/packaged-abi.json) covered 30 occurrences of 20 distinct program/target pairs. Maximum requirements were GLIBC 2.34 and GLIBCXX 3.4.30, with zero forbidden dependencies or host paths. The [ISA audit](receipts/b3/packaged-isa.json) passed all ten targets with zero spills, unmasked CUDA warp operations, non-Wave32 HIP kernels or compiler warnings. Per target, CUDA had 361 runner and 226 diagnostic kernels. HIP had 534 and 398. The HIP linker still emitted 55 prefill occupancy advisories, 11 per architecture, for seven waves versus eight requested.

The [local cutover](receipts/b3/cutover.json) verified 28 files and switched the current symlink atomically. The previous v0.8.1 installation passed all 28 checks unchanged. The UI binary was unchanged. The router stayed running, healthy and idle with zero GPU bytes before and after the switch. The gate records local qualification. Publication requires separate approval.

| File | SHA-256 |
|---|---|
| `paradox-engine-v0.8.2-cuda.tar.gz` | `e83a0ef70a8473d04414f0533e14d69bcec62e0d516d6a71d398f1dc816f3b25` |
| `paradox-probe-v0.2.7-v0.8.2-cuda.tar.gz` | `542a1439e9a794adf359e08238f4088a0d3cf40f9f0a65b799e8ae27b2d26fab` |
| `paradox-engine-v0.8.2-rocm.tar.gz` | `33e7a69567ab67431221510554df934746fb59efeb5f536839a9019924dff2d0` |
| `paradox-probe-v0.2.7-v0.8.2-rocm.tar.gz` | `70d9e91e917a45251b1ca025debc376f6588ac0c2e0eff5120d9f66bbabfcf54` |
| `SHA256SUMS` | `44af54bcf10cb24fe18bb240e8dd25cc1f9900c37cc2057d61b5bc9bceaee8cc` |
| `hip-gfx1030/paradox-run` | `9f4114a7b7743c4af89d7f29a489747807602887962629fe08fdec588f1654e0` |
| `hip-gfx1030/paradox-primitives` | `90a7126005f0cd00e1b54def71dc83714a7736f4d57fd3ca2a633984414c4915` |
| `cuda-sm_61/paradox-run` | `e8eaa98b1ee3f899be5c286f0bdd672a8e9ed41f94242a8ff898f92a77675942` |
| `cuda-sm_61/paradox-primitives` | `2b4ec7b44b4f869f0482acc854d01d652f30f485a9e5d0b679a45213561bd488` |
