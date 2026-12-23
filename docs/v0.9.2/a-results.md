# Gemma 4 12B IT performance experiments

**V9.2-A remains open.** The reference is internal v0.9.1 at `300504afff7c`. The production installation and pinned images have not changed.

## Asynchronous reference on RX 6900 XT

The [baseline](receipts/a/gemma-stage-baseline.json) records 24 windows. Prefixes are populated from repeated panel tokens. Each decode starts at the named depth minus 72. Prefill covers the preceding 512 tokens and a single head. The instrumented HIP build disables launch blocking and limits queued prefill work to two outstanding stage groups. No measurements below are sustained generation rates.

| Depth | Global prefill ms | Sliding prefill ms | Greedy FFN ms | Greedy head ms | Greedy global ms | K=4 global ms |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 133.4 | 127.0 | 25.0 | 4.3 | 0.9 | 1.7 |
| 32K | 1126.5 | 127.8 | 25.3 | 4.0 | 3.2 | 11.4 |
| 64K | 2235.7 | 126.0 | 25.1 | 4.0 | 5.3 | 22.3 |
| 128K | 4437.7 | 126.0 | 25.2 | 4.0 | 10.5 | 44.1 |

These are grouped events without coexistence. The global prefill times agree with the coexistence samples to within 0.2% at the three long depths. Both 128K K=4 wall times overlap cooling. The 32K coexistence prefill QKV, 128K regular prefill FFN and 128K regular K=4 finish events show likely submission stalls. Exclude those intervals from speedup claims. Host waits, overlapping cooling and device durations must not be added or subtracted as independent costs.

## Projection and tied head

The [split-K test](receipts/a/greedy-split.json) used 12 rotated single-step trials per configuration at a shared 4,024-token prefix. All 48 tokens matched the reference. Median latency fell from 43.115 to 29.471 ms using the 4,096-workgroup target. This is one position. Full-sequence parity remains a separate requirement. The projection uses the inactive attention partials on the same stream and leaves the checkpoint intact.

The first setup reached the 100°C cutoff with a 93°C soft threshold. It exited before timing, freed the arena and left the router idle. The retry used 74°C pause, 55°C resume and a 45°C start for each step. Peak during setup and measurement was 89°C. No measured step reached the pause threshold. The voltage offset stayed at −50 mV.

The [head experiment](receipts/a/head-ab.json) compared every FP32 output at M=1..5 with the original, using four rotations of three kernels. Only M=5 consistently improved with three-way unrolling (4.527 to 4.224 ms). M=1 already reads 2,013,265,920 table bytes in 4.001 ms, about 503 GB/s of logical table bandwidth. Keep its original math and the penalty-aware logit path.

## Context sizing

Each [initialization](receipts/a/arena.json) made one device allocation and one free. Only the eight global K=V rings scale with the cursor limit. The file remains unchanged. The CPU layout test also checks non-power-of-two capacities and invalid bounds.

| Configured tokens | Text arena bytes | Saved MiB |
|---:|---:|---:|
| 32,768 | 9,568,583,680 | 952 |
| 65,536 | 9,711,190,016 | 816 |
| 131,072 | 9,996,402,688 | 544 |
| 262,144 | 10,566,828,032 | 0 |

These are initialization measurements. The longest sealed sequence contains 1,213 tokens, below the 4,096-position dispatch boundary. Separate populated-prefix and partition tests are needed for long attention.

## Global attention

The [isolated attention trials](receipts/a/global-attention.json) measured median speedups of 1.302× at 32K (144 rows), 1.287× at 64K (80 rows) and 1.270× at 128K (40 rows). The 128K single-row and five-row scans improved by 1.410× and 1.550×. These are attention-only microbenchmarks. The tile shares K=V across two query rows and eight heads. Its ordered reduction retains the same logical splits across chunk boundaries. The partition checks include crossing 4,096 and an image case at 32,752. Maximum absolute difference from the old implementation was 1.19e−7.

## Speculation depth

[Calibration](receipts/a/k-train.json) minimizes mean milliseconds times mean board joules per committed token with equal weights for prose, code and tool JSON. The frozen policy selects four drafts below cursor 11,586, two below 185,364 and one thereafter. An empty cursor uses zero. Gemma accepts an explicit `--spec-depth auto|0|1|2|4`.

[Held-out results](receipts/a/k-validation.json) use three prompts per depth and 64 generated tokens per prompt. All four alternatives matched greedy across 960 positions each. Each cell reports elapsed ms and board J per committed token including thermal pauses.

| Depth | K=0 | K=1 | K=2 | K=4 | Auto |
|---|---:|---:|---:|---:|---:|
| 4K | 29.40 / 5.39 | 17.98 / 3.17 | 14.91 / 2.61 | 14.49 / 2.39 | 14.07 / 2.35 |
| 32K | 30.76 / 5.79 | 22.61 / 3.76 | 22.27 / 3.45 | 23.54 / 3.50 | 22.69 / 3.49 |
| 64K | 36.37 / 6.39 | 30.01 / 4.55 | 29.69 / 4.37 | 33.46 / 4.67 | 30.08 / 4.42 |
| 128K | 47.86 / 7.73 | 41.24 / 5.93 | 42.16 / 5.89 | 53.31 / 6.99 | 42.72 / 5.91 |
| 256K | 65.17 / 9.90 | 59.44 / 8.45 | 68.06 / 9.11 | 74.17 / 10.75 | 60.72 / 8.46 |

K=1 was fastest at 128K and 256K. Validation did not change the policy. Auto always ran last, so differences from its corresponding fixed depth include run order and thermal variation. A first attempt missed the sensor interval limit. A second run overlapped an active graphics client. The reported rerun began at 0% GPU activity. A slicer and browser were closed during background prefix setup before the last 15 timing windows. Maximum sensor gap was 7.3 ms, peak junction was 91°C and all three prompt types passed at every depth.

## Paired 512-token prefill

**A1 misses the 2.2× floor at both long depths.** [Twelve trials](receipts/a/pp-ab.json) switched only the attention path in the same instrumented executable. The reference used the v0.9.1 global scan and reduction. Both arms used the candidate to build the common prefix, restored the sliding window before each trial and agreed on the first generated token at each depth. The test used ABBA, BAAB and ABBA ordering, with two observations per arm at each depth. It does not compare two complete releases.

| Context | Populated prefix | Launch pairs before → after | Global ms before → after | All stage ms before → after | Stage speedup | Elapsed s before → after | Elapsed speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | 32,184 | 232 → 16 | 1,126 → 876 | 1,565 → 1,315 | 1.190× | 5.065 → 2.974 | 1.703× |
| 64K | 64,952 | 456 → 32 | 2,259 → 1,742 | 2,699 → 2,181 | 1.237× | 9.005 → 4.878 | 1.846× |
| 128K | 130,488 | 456 → 64 | 4,437 → 3,581 | 4,873 → 4,016 | 1.213× | 15.306 → 8.472 | 1.807× |

Trials started at ≤45°C. The HIP stream had at most two outstanding event groups. At 128K the harness capped each tiled launch at 64 rows to bound queued work. Stage sums can include stalls inside an event interval. Elapsed times include all watchdog pauses. Different cooling exposure explains why the elapsed ratios cannot establish kernel throughput. The sweep peaked at 96°C and released its single allocation. The router held zero GPU memory before and afterward.

Global attention still takes 80% and 89% of candidate stage time at 64K and 128K. Holding other stages constant, the global budget for 2.2× is reference total divided by 2.2 minus candidate non-global time. That gives 787 ms and 1,780 ms respectively, requiring another 2.21× and 2.01× on the current global stage. Reducing launch count alone did not deliver this.

The next experiment should separate rotary reconstruction, dot-product reductions and value accumulation on identical tiles. Test reuse of pre-rotated prefix blocks across more heads and rows within the existing workspace, then a different wave reduction layout. Reject regressions on chunk boundaries and verify long-prefix logits directly. The short sealed panel alone cannot establish that a different arithmetic order is safe.

## Qualification status

**HOLD at V9.2-A.** The [gate receipt](receipts/a/gate.json) records the missed prefill target. The [Ubuntu 22.04 build](receipts/a/jammy.json) covered 20 ELFs across ten architectures with zero spills, unmasked CUDA warp operations or forbidden dependencies. Maximum required versions were GLIBC 2.34 and GLIBCXX 3.4.30. LLVM occupancy advisories remain in the build counts.

[Sealed evaluation](receipts/a/a1-kl-parity.json) matched reference mean KL at 0.02206475268 nats on 16,384 positions, with 520 top-1 flips and 22 high-confidence flips versus the teacher. [Decoder checks](receipts/a/a1-decoder.json) passed 27 rollbacks, five cache termination cases and three stochastic replay pairs with intact canaries. The matched 512-token sweeps and synthetic long-context tests supplement the short sealed sequences. The measured A/B overlays have separate executable digests from the final native checks.

Phase B remains pending, including the full 40,960-token replay, controlled llama.cpp comparison, HTTP and family qualification, release packaging, installation, CI and tagging. No production deployment changed.
