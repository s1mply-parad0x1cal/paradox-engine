# Gemma 4 12B IT precision review · V9.2-A1-R2

**HOLD.** No four-split variant passed the raw trailing-logit cosine gate. The production dispatch remains unchanged, including the existing 16, 64 and 128 depth-dependent splits for decode and speculation. A2 and A3 are frozen. No Phase B, installation, tag or push.

## Forced precision comparison

The first letter selects QK operands and the second selects PV operands. P uses packed FP16, F uses FP32. All accumulate in FP32. Scale is PF with one FP32 max-absolute gain per 512-d query divided by 16, applied back to the dot once. PP sealed reproduces the archived A1-R binary. Short probes all use the instrumented tile. The 2 × 16 tile uses four splits and the same scatter tree throughout, with a single-row tail. All depths force the test path, including M = 1.

Sealed teacher KL covers 16,384 positions. Absolute delta must be at most 0.0005 nats against 0.0220648 and high-confidence flips at most 0.35%. Individual receipts also retain the unrounded reference.

| Variant | Mean KL | Δ nats | HC / 12,519 | Sealed |
|---|---|---|---|---|
| PP | 0.022686283 | +0.000621483 | 23 | FAIL |
| PF | 0.021987899 | -0.000076901 | 21 | PASS |
| FP | 0.021661900 | -0.000402900 | 18 | PASS |
| FF | 0.022082537 | +0.000017737 | 22 | PASS |
| SCALE | 0.021922050 | -0.000142750 | 21 | PASS |

### Scalar-built common prefix

The v0.9.1 FP32 attention control and candidate each ingest the same next 512 rows. Compare the final 64 × 262,144 logits. Control suffix digests match across all five probes at each depth. Limits are mean KL ≤ 0.0005 and mean raw cosine ≥ 0.99995. Centered cosine is diagnostic only. The no-prefix case supplements the required depths.

| Prior tokens | Variant | Mean KL | Raw cosine | Centered | Top-1 changes / 64 |
|---|---|---|---|---|---|
| 0 | PP | 0.000501020 | 0.999813461 | 0.999743793 | 1 |
| 0 | PF | 0.000630142 | 0.999748447 | 0.999690846 | 1 |
| 0 | FP | 0.000832789 | 0.999814216 | 0.999741688 | 1 |
| 0 | FF | 0.000501382 | 0.999766219 | 0.999699736 | 1 |
| 0 | SCALE | 0.000396470 | 0.999718419 | 0.999723654 | 1 |
| 3512 | PP | 0.001546781 | 0.999113141 | 0.999711669 | 0 |
| 3512 | PF | 0.001025257 | 0.999534066 | 0.999726190 | 0 |
| 3512 | FP | 0.001013327 | 0.999620546 | 0.999718310 | 0 |
| 3512 | FF | 0.001334531 | 0.999670025 | 0.999715347 | 1 |
| 3512 | SCALE | 0.001456666 | 0.999176956 | 0.999690134 | 0 |
| 32184 | PP | 0.000001299 | 0.998743993 | 0.997254692 | 0 |
| 32184 | PF | 0.000006300 | 0.998927610 | 0.996858216 | 0 |
| 32184 | FP | 0.000005845 | 0.997989539 | 0.995859864 | 0 |
| 32184 | FF | 0.000002835 | 0.999385686 | 0.998360885 | 0 |
| 32184 | SCALE | 0.000002166 | 0.999578104 | 0.998830161 | 0 |

## Where the divergence appears

Each cell is **before → after FWHT-Q8** relative L2 in percent over 4,194,304 elements. Before uses attention outputs. After uses actual signed codes times their FP32 scale in rotated coordinates, before the output projection consumes them. Deltas are cumulative across layers. See the short JSON captures for code counts, scales, projected outputs and per-layer Q distributions.

### 4K

| Layer | PP | PF | FP | FF | SCALE |
|---|---|---|---|---|---|
| 5 | 0.025588 → 0.16661 | 0.019763 → 0.15724 | 0.011655 → 0.095752 | 3.3148e-05 → 0.0064606 | 0.019305 → 0.15455 |
| 11 | 0.27464 → 0.6761 | 0.27255 → 0.6443 | 0.27299 → 0.64868 | 0.26971 → 0.64909 | 0.27424 → 0.66948 |
| 17 | 0.7439 → 1.2136 | 0.75841 → 1.2238 | 0.7477 → 1.2168 | 0.74854 → 1.214 | 0.74564 → 1.2116 |
| 23 | 1.4391 → 1.9567 | 1.5712 → 2.0785 | 2.1408 → 2.5642 | 1.4647 → 1.9668 | 1.556 → 2.0457 |
| 29 | 1.888 → 2.4302 | 2.6069 → 3.3043 | 4.1682 → 4.9493 | 2.2804 → 2.9217 | 2.4085 → 3.1075 |
| 35 | 2.0607 → 2.7146 | 1.9166 → 2.5185 | 2.5278 → 3.3869 | 2.2673 → 3.0333 | 1.7034 → 2.2258 |
| 41 | 1.6088 → 2.5569 | 1.4516 → 2.3479 | 1.7611 → 2.821 | 1.6936 → 2.7014 | 1.3028 → 2.0685 |
| 47 | 1.6713 → 2.3376 | 1.6176 → 2.28 | 1.6629 → 2.3266 | 1.6352 → 2.2958 | 1.6248 → 2.2929 |

### 32K

| Layer | PP | PF | FP | FF | SCALE |
|---|---|---|---|---|---|
| 5 | 0.029946 → 0.17403 | 0.02244 → 0.16677 | 0.012311 → 0.085781 | 0.00028385 → 0.015318 | 0.021831 → 0.16473 |
| 11 | 0.23024 → 0.5551 | 0.23294 → 0.55579 | 0.23177 → 0.5579 | 0.22577 → 0.54876 | 0.23559 → 0.56161 |
| 17 | 0.75216 → 1.3351 | 0.76523 → 1.3427 | 0.90908 → 1.5118 | 0.7591 → 1.3441 | 0.73807 → 1.3205 |
| 23 | 2.6922 → 3.5575 | 4.9271 → 5.7223 | 6.3741 → 7.0285 | 2.3873 → 3.2277 | 3.1418 → 3.7545 |
| 29 | 6.0532 → 7.608 | 9.3307 → 11.149 | 11.43 → 13.676 | 4.932 → 6.3697 | 5.3987 → 6.8344 |
| 35 | 10.26 → 12.811 | 13.495 → 15.901 | 14.459 → 17.677 | 9.5959 → 12.241 | 9.1735 → 10.685 |
| 41 | 8.6921 → 11.97 | 9.8448 → 13.824 | 10.466 → 14.957 | 7.4324 → 11.117 | 7.2739 → 10.302 |
| 47 | 4.0473 → 4.2464 | 4.8435 → 5.1055 | 4.1795 → 4.5686 | 3.3553 → 3.7142 | 3.6934 → 4.0499 |

At 4K, FF changes just 44 Q8 codes at L5, then 407,955 at L11. PF changes 31,962 at L5 and scaled PF changes 31,109. Restoring both sets of operands improves initial agreement but does not reproduce scalar attention. Four versus depth-dependent 16, 64 or 128 splits, gain placement, the order of summation and explicit fused operations still differ. The observed amplification is consistent with crossing quantization boundaries. The captures cannot assign all subsequent drift to FWHT alone.

Proportional RoPE rotates dimensions 0–63 and 256–319. The other 384 fold BF16 key gains into FP32 Q before packing. There is no extra inverse-square-root factor here. These are host rounding diagnostics on PF queries across all eight global layers, before optional dynamic scaling.

| Depth | Q | Peak abs | Nonzero below 2⁻¹⁴ | Round to zero | Overflow | Max layer rounding RMS |
|---|---|---|---|---|---|---|
| 512 | original | 19.6893 | 2833 | 0 | 0 | 0.000211818 |
| 512 | gain_folded | 19.6893 | 26101 | 14 | 0 | 0.000139806 |
| 4096 | original | 19.2691 | 2724 | 2 | 0 | 0.000213852 |
| 4096 | gain_folded | 19.2691 | 24272 | 9 | 0 | 0.000130369 |
| 32768 | original | 19.1537 | 2899 | 1 | 0 | 0.000214499 |
| 32768 | gain_folded | 19.1537 | 24873 | 13 | 0 | 0.000134279 |

Folding increased the subnormal count, with at most 14 of 33,554,432 operands per depth rounding to zero. No overflow occurred. Scaling did not restore cosine, and FF also missed, so the data do not support FP16 range as the sole cause.

## Dispatch crossover

One global layer, synthetic populated KV. Values are median current latency divided by median forced candidate latency from alternating HIP event trials. The current path switches implementation at 16. Keep M = 1–5 on the existing path with 128 splits at both tested depths. M = 15 is a provisional cutoff for a future passing tile. The tested points bracket the crossover, and do not certify every unmeasured size or bit-exact transitions between different kernels.

| Variant | KV | M=1 | M=5 | M=6 | M=8 | M=16 | M=32 | M=64 |
|---|---|---|---|---|---|---|---|---|
| PF | 32768 | 0.105× | 0.387× | 0.478× | 0.616× | 1.363× | 1.712× | 1.588× |
| PF | 131072 | 0.097× | 0.372× | 0.462× | 0.596× | 1.364× | 1.711× | 1.588× |
| SCALE | 32768 | 0.105× | 0.372× | 0.475× | 0.613× | 1.350× | 1.691× | 1.570× |
| SCALE | 131072 | 0.096× | 0.370× | 0.460× | 0.595× | 1.354× | 1.689× | 1.569× |

## Populated-prefix qualification

Within each depth both arms share one prefix built by that candidate. This isolates the next 512 rows. It does not measure end-to-end drift between separately built caches. Prefix contents can differ across candidates and from the scalar-built experiment above. A runs the v0.9.1 attention dispatcher in the same harness as B. Both share frozen A2 and A3. The sequences at 32K, 64K and 128K are ABBA, BAAB and ABBA. Times are mean summed GPU event milliseconds through argmax. The gate uses the ratio of means at each depth. Watchdog pauses remain enabled. Wall times include cooldowns, and queued GPU events can include stalls. These are device-stage measurements. They do not establish service rates.

| Variant | Prior tokens | A ms | B ms | All-stage | KL | Raw cosine | Centered | Top-1 changes / 64 |
|---|---|---|---|---|---|---|---|---|
| PF | 3512 | 566.41 | 491.86 | 1.1516× | 0.000740952 | 0.999280418 | 0.999638482 | 0 |
| PF | 32184 | 1548.94 | 956.92 | 1.6187× | 0.000005154 | 0.998728381 | 0.996182236 | 0 |
| PF | 64952 | 2669.40 | 1404.35 | 1.9008× | 0.000000995 | 0.999963910 | 0.998109180 | 0 |
| PF | 130488 | 4873.39 | 2742.64 | 1.7769× | 0.000000119 | 0.999935086 | 0.998654749 | 0 |
| SCALE | 3512 | 566.68 | 493.06 | 1.1493× | 0.000497218 | 0.999449519 | 0.999719336 | 0 |
| SCALE | 32184 | 1586.46 | 963.11 | 1.6472× | 0.000002618 | 0.998593111 | 0.995608136 | 0 |
| SCALE | 64952 | 2713.97 | 1414.10 | 1.9192× | 0.000000820 | 0.999889067 | 0.997683424 | 0 |
| SCALE | 130488 | 4873.81 | 2725.33 | 1.7883× | 0.000000392 | 0.999806227 | 0.995081011 | 0 |

| Variant | Depth (K) | Pair 1 | Pair 2 | Global + reduction ms |
|---|---|---|---|---|
| PF | 64 | 1.89806× | 1.90357× | 967.17 |
| PF | 128 | 1.74877× | 1.80594× | 2263.11 |
| SCALE | 64 | 1.88760× | 1.95084× | 979.10 |
| SCALE | 128 | 1.78835× | 1.78832× | 2290.21 |

## Controls and decision

* PF and Scale each reproduced all four depths bit for bit on repeat, 256 + 256, 57 + five repetitions of 75 + 9 + 7, and a restored checkpoint with a 16-row tail. Both passed 27/27 forced rollbacks, five termination cases and stochastic replay. The synthetic mask fixture at position 32,752 passed partition equality. At position zero with one row, all 48 empty head splits overwrote poisoned buffers with zero mass and numerator and a negative maximum-float sentinel.
* Four new variants passed 40/40 standalone ISA checks. On gfx1030 the prefill kernels use 197 VGPRs for PF and 201 for Scale, each with 25 KiB LDS. The FF control uses 232 and 32 KiB. Both finalists passed Ubuntu 22.04 checks on 10/10 targets each, with zero spills, unmasked CUDA warps or forbidden dependencies and maximum GLIBC 2.34.
* The model runs used one 10,566,828,032-byte arena and one free. No new device scratch. The Radeon peaked at 92 °C across the guarded checks. The router remained healthy with zero active GPU bytes at postflight.
* The mandated decision is **HOLD** even where the 1.75× ratio passes. A passing average KL or matching top token cannot substitute for raw cosine. Do not enable the crossover.

For the next review, first replay L5 with the same input and reproduce the scalar gain placement, per-lane summation and split merge tree. Check exact Q8 codes and scales before paying for another model run. Then vary one reduction boundary at a time. Test whether sharing KV reads while preserving the original arithmetic order keeps enough throughput. The present results do not establish that it will.

[Gate and evidence hashes](receipts/a1r2/gate.json) · [Previous comparison](a1r-results.md)
