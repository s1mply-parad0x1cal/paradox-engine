# Gemma 4 12B IT · V9.2-A1-R3

**HOLD on cross-cutoff KL at 4K.** The fixed-128 hybrid passed the calibrated operator, teacher, populated scalar-reference, cache replay, silicon and speed checks. Splitting the same 512 input rows into 15 + 497 changed the trailing distribution by **0.001369745 nats** at 4K, 2.74 times the 0.0005 limit. All 64 top tokens still matched. This is a partition-dependent numerical difference. No observed failure required a rejected cache restore or future-token leak.

Production remains on the previous dispatcher. A2, A3 and the 16 model pins are unchanged. No Phase B release, installation, CI or push.

[Gate receipt](receipts/a1r3/gate.json) · [Isolation](receipts/a1r3/a1r3-l5-isolation.json) · [Hybrid trials](receipts/a1r3/full-fixed128.json) · [Sealed panel](receipts/a1r3/forced-query-kl-parity.json)

## First divergence

The same scalar-built prefix, prepared queries, KV and BF16 gains feed all variants. Only the repeated scalar path advances the hidden state. Each L5 capture compares 512 × 8,192 FP32 elements and the actual output-projection prologue codes. The 4K suffix starts at 3,512 tokens. The v0.9.1 control has 16 splits there, 64 at 32,184 tokens and 128 above the 32K boundary.

| L5 variant | Relative L2 | Pre-Q8 cosine | Q8 flips | 64K / 128K attention speedup |
|---|---:|---:|---:|---:|
| Scalar repeat | 0 | 1 | 0 | 1.00 / 1.00 |
| Shared LDS reconstruction, original arithmetic | 0 | 1 | 0 | 1.04 / 1.04 |
| Add 31-exchange scatter | 0 | 1 | 0 | 1.18 / 1.18 |
| Change to four splits | 3.9212e-7 | 0.999999999999917 | 45 | 1.22 / 1.03 |
| Block softmax and FMA, FP32 with key gain | 3.3094e-7 | 0.999999999999939 | 45 | 2.04 / 1.73 |
| Same FP32 with query gain | 3.3148e-7 | 0.999999999999938 | 44 | 2.03 / 1.71 |
| Scaled FP16 QK, FP32 PV, key gain | 1.9873e-4 | 0.999999981130319 | 32,593 | 2.30 / 1.95 |
| Scaled FP16 QK, FP32 PV, query gain | 1.9305e-4 | 0.999999981929197 | 31,109 | 2.30 / 1.95 |

The [speed screen](receipts/a1r3/screen.json) uses synthetic populated KV, one global layer, 128 or 64 rows, two reversed orders and HIP events. Only the scaled variants reached 1.75× attention speed at both depths. The full stage measurements below include the rest of the decoder.

Shared reconstruction and scatter preserved all output, code and scale bits at all 16 layer-depth pairs. Changing the split tree alone moved 3,104,646 L5 elements by more than one ULP. The comparison therefore qualifies for Path B. Neither fast configuration cleared the original end-to-end cosine test.

Across L5, L11, L17, L23, L29, L35, L41 and L47 at 4K and 32K, query gain passed 16/16 with worst mean row cosine **0.999999809** and largest relative L2 **0.06055%**. Key gain passed 16/16 as well, with a slightly better worst layer but higher L5 error at 4K. Moving the gain to LDS did not improve measured speed or the end-to-end 4K comparison.

## Fixed 128 splits for M ≤ 15, four splits for M ≥ 16

Both arms consume the same candidate-built populated prefix. A invokes v0.9.1 scalar global attention. B invokes the hybrid dispatcher on the next 512 rows. KL uses FP64 arithmetic on the final 64 × 262,144 logits. Cross-cutoff KL uses B as the reference and the hybrid 15 + 497 execution as the candidate. The split and unsplit arms share the same starting prefix. Comparisons do not establish equivalence between two separately generated histories.

| Prior tokens | Oracle KL | Raw cosine | Centered cosine | Cross-cutoff KL | Oracle / cross top-1 changes |
|---:|---:|---:|---:|---:|---:|
| 3,512 | 0.000497218 | 0.999449519 | 0.999719336 | **0.001369745** | 0 / 0 |
| 32,184 | 0.000002618 | 0.998593111 | 0.995608136 | 0.000002740 | 0 / 0 |
| 64,952 | 0.000000820 | 0.999889067 | 0.997683424 | 0.000000525 | 0 / 0 |
| 130,488 | 0.000000392 | 0.999806227 | 0.995081011 | 0.000000114 | 0 / 0 |

| Depth | Order | A stage ms | B stage ms | Ratio of means |
|---|---|---:|---:|---:|
| 4K | BAAB | 605.77 | 530.23 | 1.142× |
| 32K | ABBA | 1,584.82 | 922.32 | 1.718× |
| 64K | BAAB | 2,669.07 | 1,414.01 | **1.888×** |
| 128K | ABBA | 4,871.80 | 2,724.96 | **1.788×** |

Times sum GPU stages through argmax. Guarded diagnostic runs include host pauses in wall time and may include GPU queue stalls in event intervals. These ratios do not measure production service throughput. The 4K paired ratios varied from 0.997× to 1.310×.

## Controls and integrity

* The [depth-dependent query-gain control](receipts/a1r3/full-hybrid.json) retains the original 16/64/128 small-batch split counts. It reached 1.888× / 1.788× but missed 4K cross-cutoff KL at 0.000623164. The [key-gain control](receipts/a1r3/full-lds.json) reached 1.889× / 1.788× but missed both 4K scalar KL (0.001261929) and cross-cutoff KL (0.001568265).
* Forcing every depth on 16,384 teacher positions gave 0.021922050 nats, −0.000142750 versus 0.0220648, and 21/12,519 high-confidence flips with query gain. [Key gain](receipts/a1r3/forced-lds-kl-parity.json) gave 0.022203394 nats and 23 flips.
* Each fixed-128 depth passed 512 versus 256 + 256 bitwise on trailing logits and state snapshots. Repeating 15 + 497 was deterministic. Two successive cached continuations of 15 and 17 rows reproduced their snapshots. [Decoder](receipts/a1r3/fixed128-decoder.json) passed 27/27 forced rollbacks, five termination cases and seeded stochastic replay with zero corrupt canary bytes. The 129 and 1,024 termination cases correctly required cold replay.
* [Image mask](receipts/a1r3/fixed128-mask.json) at position 32,752 matched 33 versus 16 + 17 bitwise. Zeroing the final patch changed all 32 earlier image rows and zero causal rows.
* [Static screen](receipts/a1r3/precision-isa.json) covered 90 variant-target pairs before the explicit fixed-128 switch. The final [Ubuntu 22.04 fixed-128 audit](receipts/a1r3/jammy-fixed128.json) covers the switched build on all ten targets and 20 ELFs. Zero spills, unmasked CUDA warps and forbidden dependencies. Maximum GLIBC 2.34. Model runs retained one 10,566,828,032-byte arena with one free. The synthetic mask and speed fixtures use a separate standalone test arena.
* All variants are opt-in builds. To reproduce, use the build commands in tools/v92/l5.py, precision.py, hybrid.py and screen.py. Run device actions only via compiler/v8/run_guarded.sh with the navi21 device. The gate evaluator is tools/v92/a1r3_gate.py. Its nonzero exit identifies the failed check.

## Recommendation

Keep the threshold and investigate a separate prefill-tail policy. For ordinary text prefill, test routing even short final spans through the same four-split arithmetic as long spans while retaining the legacy kernel for tentative decode. Measure that latency cost for M = 1–15 and confirm prefix-cache, role-boundary and speculative parity before considering promotion. This changes the approved M-only dispatch policy and was not applied here.
