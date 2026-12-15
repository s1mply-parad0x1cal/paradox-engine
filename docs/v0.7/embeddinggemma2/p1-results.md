# EmbeddingGemma 2 · V7E-P1R

**V7E-P1 passed all 30 [checks](receipts/p1/gate.json) on 14 December 2026.**
The clean image scored 78.9204 on MTEB Code, within 0.3497 points of BF16
and 0.6045 points ahead of Q4_0. All 1,956 high-margin sealed winners held.
These results qualify the compiler image. The runtime still needs the P2 gate.

## Calibration isolation

The [original overlap review](receipts/p1/overlap-review.json) supersedes the image from
`d866df4d14ac` (SHA-256 `5017bb969bbb55704f03e7c6c9753906f087dfc8965b82f01664cd4d392ce6be`).
One exact 18-token evaluation query was also among 94 calibration queries found as
reverse-retrieval documents. No official query, candidate or judgment was removed.

The [split lock](receipts/p1/scrub.json) covers all 2,589,339 MTEB Code inputs in both
roles, 2,758 STS sentences and the original 16,384 sealed inputs. The scrub removes
task and title prompts, applies Unicode NFKC and case folding and collapses whitespace.
Exact matches count at every length. The public inputs include one empty and 11
one-character bodies. To avoid excluding every text, bilateral containment requires
a complete shorter body of at least 24 Unicode characters. Five-word shingle sets
with Jaccard ≥ 0.80 also trigger exclusion.

| Partition | Original exact hits | Pairs replaced | Pairs retained | Packs |
|---|---:|---:|---:|---:|
| Train | 70 | 272 | 1,776 | 64 |
| Validation | 24 | 87 | 425 | 16 |

The broader audit flagged 676 original inputs. A hit on either side retires the pair.
Replacements came from pinned repositories
separated by partition. Hard negatives were mined again within each split. All three
final comparisons returned **zero** hits, including normalized SHA-256 matches.
The new blind set, original panel, training and validation have disjoint input IDs,
source groups, rendered hashes and token hashes. Raw exclusion lists remain private.
All 36 [P0 receipt hashes](receipts/p0/gate.json) and 18 evaluator hashes are unchanged.

## Frozen candidate and representation

| Item | Result |
|---|---|
| Local image | `artifacts/EmbeddingGemma-2-270M-idp-v2-v0.7.pdx` |
| SHA-256 | `3694acc07ae7820961a3eb85fb95d537cf2200789994cb0435e8932116de955f` |
| Image / with assets | 175,042,560 / 207,222,036 B |
| [8K layout](receipts/p0/arena-8192.json) | 360,681,472 B · 185,638,912 B scratch · 0 B hybrid state |
| Descriptor | Text encoder, PDX v2, signed Q6 lookup, rate-16 trellis, BF16 scales |
| [Unpack and dot checks](receipts/p1/bitexact.json) | 270,532,608 weights, 2,113,536 scale words, 2,113,536 block dots, 16,832 folded FWHT-Q8 rows · 0 mismatches |
| [Layer replay](receipts/p1/replay.json) | 24 fresh interpreters, 0 bit differences, max relative RMS 0 |

Independent repacking matched the image hash. Across 42,205,184 packed words,
0 changed during alignment. Scale ratios span 0.895683–1.107692.
The [Wave32 libraries](receipts/p1/libraries.json) use `-ffp-contract=off`. BF16 values
widen directly to FP32. Residuals, PLE, attention, pooling and prefix normalization
use FP32. The compiler materializes unpacked matrices. Runtime allocation and
cross-device parity need separate P2 measurements.

## Selection on validation

[Encoding](receipts/p1/encode.json) used the frozen 304 steps, two independent
24-step seams with 128-step passes, student-input FP64 Hessians, block trace
ordering and forward upper Cholesky. The 304 / 544 validation losses were
layer 0 0.005087 / 0.004914, layer 5 0.003423 / 0.003333, layer 23 0.000445 / 0.000477.

[Stage 4A](receipts/p1/calibration.json) used 116 training and 29 validation representatives.
[Paired ablations](receipts/p1/ablation.json) used 64 validation queries and 116
documents. The alternate lookup variants cover 12,018 sampled rows.

| Variant | Mean cosine | p01 | nDCG@10 |
|---|---:|---:|---:|
| BF16 | 1.000000 | 1.000000 | 0.981771 |
| Q6 lookup only | 0.999925 | 0.999757 | 0.983817 |
| Trellis trunk only | 0.994904 | 0.990895 | 0.982128 |
| Trellis and Q6 | 0.994849 | 0.990853 | 0.981771 |
| Add Q8 | 0.994827 | 0.990807 | 0.982128 |
| Add GPTQ | 0.995810 | 0.988745 | 0.983817 |
| Add Stage 4A | 0.995597 | 0.989966 | 0.983817 |
| 4A with rate-16 lookup | 0.995163 | 0.988658 | 0.983537 |
| 4A with Q6 hot 32K only | 0.995417 | 0.988080 | 0.983817 |
| Selected Stage 4B | 0.995647 | 0.989907 | 0.983537 |

[Stage 4B](receipts/p1/distill.json) used all 4,096 training inputs and 1,024 validation
inputs. It aligned 90,112 scales and 7,168 norm parameters in the last two
layers and final norm. The 768/512/256/128 weights remain 0.55/0.20/0.15/0.10.
Each prefix uses cosine loss, 0.25 × relational KL and 0.25 × student-query to
BF16-index KL at temperature 0.05. The scale anchor remains 0.001.
Validation nDCG@10 selected step **3** before scoring. Ties use the worst
stratum drop followed by mean cosine.

| Step | Validation nDCG@10 | Worst stratum drop | Mean cosine |
|---|---:|---:|---:|
| BF16 | 0.963346 | 0 | 1 |
| 0 | 0.965428 | 0.002883 | 0.995324 |
| 1 | 0.965541 | 0.002883 | 0.995322 |
| 2 | 0.964830 | 0.002883 | 0.995399 |
| 3 | 0.966244 | 0.002883 | 0.995366 |

## Sealed retrieval and Matryoshka prefixes

[Inference](receipts/p1/inference.json) produced 16,384 vectors for
15,102,146 tokens, maximum length 8,190 and maximum norm error
1.79e-07. Each prefix is L2-normalized. Drops are BF16 minus PDX
at matching widths. Negative values favor PDX.

| Width | BF16 nDCG@10 | PDX nDCG@10 | Drop | PDX Recall@10 | Drop | Cosine mean / p01 | Top-10 overlap | High-margin changes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 768 | 0.868670 | 0.867750 | 0.000920 | 0.918695 | -0.000144 | 0.995478 / 0.987082 | 0.88760 | 0 / 1,956 |
| 512 | 0.866349 | 0.865163 | 0.001186 | 0.915482 | 0.001772 | 0.995595 / 0.987394 | 0.88374 | 0 / 1,936 |
| 256 | 0.852735 | 0.853504 | -0.000769 | 0.906708 | 0.000040 | 0.996005 / 0.988293 | 0.87551 | 0 / 1,800 |
| 128 | 0.805759 | 0.806358 | -0.000599 | 0.871373 | 0.000035 | 0.997129 / 0.991346 | 0.84014 | 0 / 1,164 |

The [sealed evaluation](receipts/p1/sealed-quality.json) uses 10,000 paired
source-group resamples with equal stratum weights. At 768 dimensions, one-sided
95% upper bounds for nDCG and Recall drop were 0.002418 and
0.001875. Of 4,096 first results, 229 changed.
The high-margin set requires a relevant BF16 winner with at least 0.05 cosine gap.
The 0.85 overlap floor applies at 768 dimensions. At 128 dimensions, top-10
overlap was 0.84014, a limitation for users who need exact neighbor sets.

| Stratum · 1,024 queries each | nDCG@10 | Drop | Recall@10 | Drop | MRR@10 |
|---|---:|---:|---:|---:|---:|
| code | 0.879329 | 0.001911 | 0.942383 | 0.001953 | 0.858813 |
| long | 0.987618 | 0.001603 | 0.997070 | 0.000000 | 0.984505 |
| multi | 0.931176 | 0.000666 | 0.995280 | 0.000000 | 0.919282 |
| technical | 0.672879 | -0.000501 | 0.740046 | -0.002528 | 0.725221 |

## Offline index reuse

| Width | PDX queries → BF16 documents, nDCG / Recall | Drops | BF16 queries → PDX documents, nDCG / Recall | Drops |
|---:|---:|---:|---:|---:|
| 768 | 0.867627 / 0.917983 | 0.001044 / 0.000569 | 0.867831 / 0.919053 | 0.000839 / -0.000502 |
| 512 | 0.866405 / 0.916831 | -0.000055 / 0.000423 | 0.864974 / 0.916279 | 0.001375 / 0.000975 |
| 256 | 0.852513 / 0.905439 | 0.000222 / 0.001309 | 0.853364 / 0.905657 | -0.000629 / 0.001091 |
| 128 | 0.805549 / 0.869563 | 0.000210 / 0.001845 | 0.803811 / 0.869125 | 0.001948 / 0.002283 |

The [mixed indexes](receipts/p1/index-compatibility.json) use identical tokenizer,
prompts, segmentation, dimensions and normalization. The gate applies the retrieval
limits in both directions. Cross-GPU reuse requires separate runtime verification.

- `pdx_query_teacher_index` passed 11/11 checks.
- `teacher_query_pdx_index` passed 11/11 checks.

## Controls and blind confirmation

With the index restricted to the 3,072 code documents, the 1,024 code queries
scored 0.882405 for BF16, 0.880517 for PDX,
0.871372 for [Radeon Q4_0](receipts/p1/paired-hip.json) and
0.870824 for [Pascal Q4_0](receipts/p1/paired-cuda.json).
[STSBenchmark](receipts/p1/sts.json) Spearman on 1,379 pairs moved from
0.874952 to 0.872351, a drop of 0.002601.

The [blind panel](receipts/p1/blind.json) has 128 queries and 384 documents per
stratum, including six independent code repositories and eight multilingual slices.
The three encoders use the same 512 queries and 1,536 candidate documents.
The smaller index and distinct sources limit direct comparisons of absolute scores
to P0. The predeclared comparison uses paired BF16 drops within this panel.

| 768d on Radeon | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| teacher | 0.916798 | 0.960286 | 0.910131 |
| student | 0.916258 | 0.957357 | 0.910134 |
| Q4_0 | 0.912998 | 0.958008 | 0.906578 |

| Difference | nDCG@10 [p05, p95] | Recall@10 [p05, p95] |
|---|---:|---:|
| student − Q4_0 | 0.003261 [-0.001520, 0.007780] | -0.000651 [-0.005859, 0.004232] |
| teacher − Q4_0 | 0.003800 [-0.000936, 0.008549] | 0.002279 [-0.003255, 0.008138] |
| teacher − student | 0.000540 [-0.002862, 0.003997] | 0.002930 [-0.002604, 0.009115] |

The blind PDX–Q4_0 differences are small. Both paired intervals include zero.

## MTEB(Code, v1)

The [full matched evaluation](receipts/p1/mteb-code.json) uses the
[12 pinned tasks](receipts/p1/benchmark-inputs.json) from MTEB 2.28.6.
Every judged query sees every candidate in its official subset. We used
CodeRetrieval and Document prompts and identical input IDs on all three paths.
Of 181,216 queries and 2,408,123 documents across 39 subsets, 12 queries and
26 documents needed right truncation to 8,192 tokens preserving BOS and EOS.
All original rows contribute. Reuse of identical token arrays reduced computation to
2,529,850 unique sequences and 270,771,585 tokens per model.
The offline evaluator uses exhaustive FP32 cosine search with FP64 reranking
within 0.0001 of the tenth score, breaking ties by document ID. We averaged
nDCG@10 across subsets within tasks, then gave the tasks equal weight.

| Task | BF16 | PDX | Q4_0 |
|---|---:|---:|---:|
| AppsRetrieval | 0.893016 | 0.877104 | 0.858660 |
| COIRCodeSearchNetRetrieval | 0.868995 | 0.869178 | 0.865213 |
| CodeEditSearchRetrieval | 0.804980 | 0.802656 | 0.795270 |
| CodeFeedbackMT | 0.882416 | 0.874594 | 0.873257 |
| CodeFeedbackST | 0.821205 | 0.818967 | 0.815647 |
| CodeSearchNetCCRetrieval | 0.966223 | 0.964434 | 0.963030 |
| CodeSearchNetRetrieval | 0.908208 | 0.907740 | 0.905369 |
| CodeTransOceanContest | 0.834085 | 0.836516 | 0.834901 |
| CodeTransOceanDL | 0.348597 | 0.347801 | 0.335188 |
| CosQA | 0.432419 | 0.422167 | 0.409342 |
| StackOverflowQA | 0.873399 | 0.870743 | 0.865391 |
| SyntheticText2SQL | 0.878875 | 0.878554 | 0.876649 |
| **Macro** | 0.792702 | 0.789204 | 0.783160 |

PDX exceeded Q4_0 on all 12 tasks. The largest loss versus BF16 was on
AppsRetrieval (1.5912 points). The 1.50-point threshold applies to the macro.

## Workstation

[Telemetry](receipts/p1/memory.json) recorded 4.945 GiB
peak anonymous memory, 23.109 GiB peak sampled RSS,
23.872 GiB maximum scope charge including cache, 0 B
swap and a 93°C maximum sampled Radeon hotspot with −50 mV maintained.
We stopped inference at 23:58:39 Eastern on December 13 and resumed at 08:00
on December 14. The restart verified all 300 BF16 and 161 PDX chunk hashes.
The initial worker's stop discarded its in-memory samples. The independent
trace covers PDX chunks 53–161. Its scope peak covers the entire first run.
The thermal stop and memory limits were active throughout. All 900 chunks
were verified before the single ranking pass.
[Postflight](receipts/p1/postflight.json) checked production router identity and
device state. See the reproduction instructions
and CPU tests.
