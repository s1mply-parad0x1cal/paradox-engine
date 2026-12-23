# V9.2-A1-R · Gemma 4 12B IT global prefill

Reference trees are v0.9.1 (`300504afff7c`) for scalar attention and `e47379c` for the pre-remediation tile. Measurements use the RX 6900 XT. The A2 projection and tied-head schedules, A3 depth policy, model pins and arena layout remain fixed.

## Where the time went

[Isolation](receipts/a1r/isolation.json) used seeded Q8 data, the same 512 queries and populated prefix in three rotated cumulative builds of one global layer. Each trial sums HIP event durations over sixteen 32-row launches. The first cut retains observable LDS stores, the second also consumes all reduced scores, and the last runs the complete A1 kernel. Median differences estimate incremental cost. Removing work can change register pressure, instruction overlap and occupancy.

| Prefix | Reconstruction ms | Score and wave ms | Softmax, PV and reduction ms | Total ms |
|---:|---:|---:|---:|---:|
| 64,952 | 30.93 | 99.20 | 119.75 | 249.88 |
| 130,488 | 61.75 | 195.93 | 242.43 | 500.11 |

Reconstruction accounted for roughly 12% at both depths. Existing query preparation handles proportional RoPE on the first 64 NeoX pairs, dimensions 0–63 and 256–319. The candidate folds key gain for the other 384 coordinates into Q before the scan. It reconstructs rotated K for the 128 affected coordinates and packs unrotated K and V in separate access orders, along dimensions for QK and time for PV.

## Variant selection

[Direct write](receipts/a1r/micro-single.json), [four splits](receipts/a1r/micro-r4.json), [four-lane subgroups](receipts/a1r/micro-subgroup.json) and [scatter](receipts/a1r/micro-scatter.json) use two rows × 16 heads, eight-key blocks and four Q vectors per wave. Ratios below are attention-only averages of two reversed trials relative to the scalar scan. The initial [legacy split control](receipts/a1r/micro-legacy-splits.json) used smaller bursts and is excluded from selection.

| Variant | 64K, 128 rows | 128K, 64 rows |
|---|---:|---:|
| Direct, one split | 1.78× | 1.19× |
| Four splits, per-score wave sum | 2.27× | 1.93× |
| Four splits, four-lane subgroups | 1.93× | 1.64× |
| Four splits, scatter | 2.53× | 2.14× |

Scatter reduces 32 score vectors to one score per lane with 31 exchanges per wave instead of 160. It uses 17 KiB of shared storage on Navi 21. The tested kernel limits each launch to 128 rows through 64K and 64 rows through 128K. Four physical splits give 256 and 128 workgroups respectively. The same four absolute eight-key block partitions apply to short tails for deterministic chunking. The four-way split replaces the previous 128 logical splits. No additional arena space is needed.

HIP uses native packed FP16 dot products with FP32 accumulators for both QK and PV. Peak, mass and output accumulation stay FP32. CUDA widens packed halves to FP32 for the two products. Throughput and model quality here apply to the Radeon only.

The [CUDA half2 experiment](receipts/a1r/cuda-hfma2.json) compiled on all five CUDA targets with no spills. Using a zero addend and widening after the half products increased static prefill instruction counts and lost a nonzero cancellation residual in a two-element check. This is a compiler and arithmetic comparison only. It does not demonstrate CUDA throughput. The [packed ISA checks](receipts/a1r/packed-isa.json) and [forced Ubuntu 22.04 audit](receipts/a1r/jammy-forced.json) cover all ten targets. The latter checked 20 ELFs, including 390 CUDA and 563 HIP runtime kernels per respective target. All passed with zero spills, zero unmasked CUDA warp operations, no forbidden dependencies and GLIBC ≤2.34.

## Full prefill and numerical gate

[Paired results](receipts/a1r/pp-ab-r.json) use identical candidate-populated prefixes for both arms. Each scalar control recomputes the 512-row suffix with the v0.9.1 global dispatcher and FP32 kernels. This isolates the suffix, so it cannot establish parity of two separately built long caches. The sliding ring is restored between trials. A and B use the same frozen projections and head. The stage sum includes the first-token head and argmax, excluding subsequent logit diagnostics. Order is BAAB at 4K, then ABBA, BAAB and ABBA. Each arm has two trials per depth.

| Depth | Prefix | Global ms A → B | All stage ms A → B | Stage speedup | B stage tok/s | Wall s A → B |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3,512 | 131.88 → 52.61 | 566.56 → 487.31 | 1.16× | 1,051 | 1.51 → 1.25 |
| 32K | 32,184 | 1,114.10 → 443.17 | 1,549.02 → 955.62 | 1.62× | 536 | 4.73 → 2.32 |
| 64K | 64,952 | 2,234.34 → 889.95 | 2,669.25 → 1,325.19 | 2.01× | 386 | 8.44 → 3.37 |
| 128K | 130,488 | 4,437.36 → 2,081.53 | 4,872.50 → 2,516.68 | 1.94× | 203 | 15.28 → 5.50 |

Both long depths passed 1.75× and fell short of 2.20×. Event sums measure asynchronous device stages with two outstanding groups. The host watchdog can stall submission within an event. Elapsed times include cooling and should not be used as production rates. Each timed trial started at ≤45°C. The full run peaked at 90°C and released one 10,566,828,032-byte arena. A 74°C soft guard with 55°C resume bounded queued work under the 100°C cutoff.

The trailing-logit check computes forward KL and row cosine in FP64 over all 262,144 FP32 logits at each of 64 positions. Thresholds are mean KL ≤0.0005 nats and cosine ≥0.99995.

| Depth | Mean KL | Mean cosine | Top-1 changes | Miss |
|---|---:|---:|---:|---|
| 4K | 0.000959139 | 0.999465104 | 0/64 | KL and cosine |
| 32K | 0.000004000 | 0.998844027 | 0/64 | Cosine |
| 64K | 0.000001299 | 0.999971867 | 0/64 | None |
| 128K | 0.000000107 | 0.999804008 | 0/64 | Cosine |

All four depths passed exact repeat, 512 versus 256+256, 57 plus five repetitions of 75+9+7, and checkpoint replay of the last 9+7 as 16. Checks compare trailing logits, final hidden state, history, cursor and the last nine cache positions per layer. Those checks establish consistent partitioning within the candidate. Agreement of the winning tokens cannot substitute for the full-vector thresholds.

## Decision

**HOLD at V9.2-A.** The [forced sealed panel](receipts/a1r/a1r-kl-parity.json) reached 0.022686283 nats over all 16,384 positions versus the reference 0.022064753. The absolute delta of 0.000621530 exceeded the 0.000500 limit by 0.000121530. Top-1 flips versus the teacher fell from 520 to 516. High-confidence flips rose from 22 to 23 of 12,519 (0.184%, within 0.35%). The sealed-panel and paired comparison commands both returned nonzero after saving their complete failed receipts.

[Forced synthetic checks](receipts/a1r/micro-forced.json) passed five-row partition equality including the image mask at 32,752. This fixture tests attention with bidirectional image masking, not a full image request. Use the original alternating selection trials for attention speed. The repeat had watchdog pauses. A one-row forced scan at 130,488 took 8.91 ms against 1.28 ms for the scalar control. Four splits leave only four workgroups at one row. The [decoder check](receipts/a1r/a1r-decoder.json) passed all 27 rollback cases, five termination boundaries and three stochastic replay pairs.

The residual risk is numerical. These experiments changed operand precision, reduction order and gain placement together, so they do not isolate the cause. For the next decision, keep the current release path, measure the scalar and packed outputs immediately before and after Q8 quantization at each global layer, then isolate packed PV from packed QK and split order on a disjoint development set. Keep high-parallelism decode separate and test cache transitions between paths before proposing any dispatch change. Preserve the forced short-panel and long-prefix thresholds.

The packed candidate is disabled in default builds. No A2/A3 changes, artifact updates, Phase B benchmarks, installation, tags or pushes were made. [Gate evidence](receipts/a1r/gate.json) binds each input receipt and lists the missed checks.

### Reproduction

Use `python3 -m tools.v92.isolate build` for the pinned baseline, then `python3 -m tools.v92.forced fixture`, `python3 -m tools.v92.forced build` and `python3 -m tools.v92.pp_ab_r build` for the selected candidate. Run each measurement sequentially with the prefix `bash compiler/v8/run_guarded.sh --device navi21` followed by `tools.v92.isolate run`, `tools.v92.forced micro`, `tools.v92.forced check`, `tools.v92.forced score` or `tools.v92.pp_ab_r run`. The variants rejected during selection have digest-bound measurements only. Run `bash tools/v92/jammy_r.sh` for the forced offline matrix.
