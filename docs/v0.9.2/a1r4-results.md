# V9.2-A · Role-aware Gemma attention

[21/21 checks passed](receipts/a1r4/gate.json) on the RX 6900 XT. All prompt rows use the four-split, two-row × 16-head scaled FP16 QK and FP32 PV path. Decode and speculative verification retain 128 splits and FP32 arithmetic. No change to the A2 projection schedule, A3 cursor policy, model pins or arena capacity. A full-size text worker allocated and released one 10,566,828,032-byte arena.

## Populated 512-token prefill

[Paired device stages](receipts/a1r4/full-role.json) use a shared candidate prefix of depth minus 584 tokens and ABBA / BAAB / ABBA order. Compare the last 64 logits with scalar v0.9.1 on that prefix. The calibrated gate uses KL and top-1 changes. Final logit cosine is diagnostic. The unchanged kernel's [16 isolated layer comparisons](receipts/a1r3/a1r3-l5-isolation.json) passed the pre-quantization cosine and relative error limits.

| Depth | Stage speedup | Mean KL | Raw cosine | Centered cosine |
|---|---:|---:|---:|---:|
| 4K | 1.005× | 0.000497218 | 0.999450 | 0.999719 |
| 32K | 1.728× | 0.000002618 | 0.998593 | 0.995608 |
| 64K | 1.922× | 0.000000820 | 0.999889 | 0.997683 |
| 128K | 1.779× | 0.000000392 | 0.999806 | 0.995081 |

The 64K and 128K stages cleared the 1.75× floor and fell short of 2.20×. No top-1 changes across 256 rows. Every 1+511, 15+497 and 256+256 partition matched the single prefill bit for bit. [Sealed KL](receipts/a1r4/kl-parity.json) across 16,384 positions was 0.02192205, down 0.00014270 from the reference, with 21/12,519 high-confidence flips.

## Short prompts and cache integrity

[Eight-layer device time in ms](receipts/a1r4/m1-15-tail-latency.json) on populated synthetic inputs. Short prefill tails pay the higher cost once per call. Aggregate decode time was 0.9978× the fixed-128 control.

| Depth | Prefill 1 | 2 | 4 | 8 | 15 | 16 | 64 | Decode 1 | 2 | 3 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 2.73 | 2.72 | 2.72 | 2.79 | 3.43 | 3.36 | 9.37 | 0.41 | 0.61 | 0.83 | 1.24 |
| 32K | 21.01 | 20.97 | 20.95 | 21.05 | 28.06 | 27.00 | 72.81 | 2.04 | 3.38 | 4.68 | 7.55 |
| 64K | 42.06 | 41.93 | 41.80 | 42.18 | 55.95 | 53.84 | 145.83 | 3.75 | 6.43 | 9.09 | 14.52 |
| 128K | 84.47 | 84.74 | 85.02 | 84.34 | 110.61 | 108.78 | 292.41 | 7.40 | 12.58 | 17.91 | 28.43 |

[All four warm sessions](receipts/a1r4/session.json) reproduced committed IDs and finish reasons on greedy replay of the speculative extension. [Five termination cases, 27 forced rollbacks and stochastic canaries](receipts/a1r4/decoder.json) passed. The rollback oracle now commits each forced token through single-token decode to compare the same arithmetic role. The image mask at 32,752 had zero partition differences and zero future leaks. [Ten Jammy targets](receipts/a1r4/jammy-role.json) cleared the spill, warp and GLIBC 2.34 limits.
