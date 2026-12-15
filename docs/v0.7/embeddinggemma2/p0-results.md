# V7E-P0 · EmbeddingGemma 2 text and code

13 December 2026 · Internal v0.7.0 base `9f473f7c2222` · [Test protocol](receipts/p0/protocol.json) · Reproduce

**Approved and closed. [41/41 V7E-P0 checks passed](receipts/p0/gate.json). V7E-P1 authorized.** The evaluator sealed the full BF16 teacher panel, measured 160 GGUF workload cells on two GPUs and compared all eight controls on the fixed retrieval sample. The complete asset budget is larger than either four-bit GGUF. The strongest opportunity to investigate is lower process VRAM while preserving retrieval quality.

**Approved scope.** The reference, 8K allocation contract and comparison rules are frozen. Q8_0 preserved every sampled top-1 result on both GPUs. The four-bit controls changed five or six of 128. The sample cannot determine control eligibility. The full paired gate is still required.

## What was frozen

- [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) at `f9972ac` and [the text GGUFs](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/6ea3e3a309d12a4779cfda98b8c19800d2d5da71) at `6ea3e3a`. The converter reports the same source revision. All four upstream size and SHA pins matched locally. The [source lock](receipts/p0/sources.json) covers the tokenizer, prompt definitions, pooling modules, model data and dataset shards.
- The [checkpoint audit](receipts/p0/upstream-audit.json) accounts for every tensor range. Text uses 413 BF16 tensors and 271,002,648 parameters, including 270,925,824 matrix elements. No audio, vision, multimodal projector or generation operation participates.
- Text controls use the pinned `b12973-09f5f6d-sm61-gfx1030` server libraries. [Both four-bit conversions](receipts/p0/quantize-gguf.json) reproduced identical SHA-256s in two independent conversions from the verified BF16 GGUF. The [tensor audit](receipts/p0/gguf.json) shows the actual mixtures. Q4_K_M has 193 Q4_K and 25 Q6_K tensors. Q4_0 has 217 Q4_0 and one Q6_K tensor. Both retain one BF16 PLE projection and 194 F32 tensors.
- The same tokenizer data is present in all four GGUFs. BOS 2 and EOS 1 bracket the formatted input. `SearchQuery` handles prose, `CodeRetrieval` handles code queries, and the document form is `title: {title} | text: {body}` with `none` for a missing title. All prompts count toward the 8,192-token limit and mean. The [input audit](receipts/p0/inputs.json) found zero differences across 21,504 query/document records, including calibration. The fixture suite also covers STS, controls, Unicode, whitespace, right padding and boundary lengths. The 8,193-token fixture is tokenized without clipping and excluded from inference.

## Reference and seal

The reference runs the checkpoint's original BF16 values widened exactly to FP32 on the RX 6900 XT. It uses Transformers in evaluation mode with FP32 math. Query tiles of 512 rows see all permitted keys. Local attention includes both endpoints at ±512. Layers 5, 11, 17 and 23 use the complete sequence. Mean pooling follows per-token projection with valid tokens only. Each requested prefix is L2-normalized at its own width. The cache retains ragged IDs and offsets, representative layer 0, 5 and 23 outputs, pre-L2 vectors, final vectors and rankings. The CPU Sentence Transformers check loads only the text encoder.

The [split manifest](receipts/p0/splits.json) fixes 4,096 queries over the same 12,288 unique documents. Each stratum contributes 1,024 queries and 3,072 documents. The [independent checks](receipts/p0/inputs.json) cover normalized bodies, source groups, IDs, formatted text and token hashes. During selection a five-word shingle join rejects Jaccard similarity ≥0.8. No flagged pair was allowed to cross splits. The lexical negative is the highest scoring eligible TF-IDF neighbor in the same stratum and split, with language matching on MIRACL. Of 4,096 queries, 4,061 had a distractor with positive lexical similarity. The other 35 used a zero-score tie. Unjudged neighbors may include false negatives.

| Stratum | Source and judgment |
|---|---|
| Code | [CodeSearchNet](https://huggingface.co/datasets/code-search-net/code_search_net) test pairs in Go, Java, JavaScript, PHP, Python and Ruby. Search by documentation against function bodies and filenames. Strip Python docstrings and reject bodies containing the normalized query. Group by repository. |
| Technical English | [FiQA](https://huggingface.co/datasets/mteb/fiqa) test/dev, [SciFact](https://huggingface.co/datasets/mteb/SciFact) test and [NFCorpus](https://huggingface.co/datasets/mteb/NFCorpus) test supply 624, 250 and 150 queries respectively. Preserve grades in the selected corpus. |
| Multilingual | [MIRACL](https://huggingface.co/datasets/mteb/MIRACLRetrieval) dev in Arabic, Bengali, Finnish, Hindi, Indonesian, Korean, Swahili and Telugu. Each language has 128 queries and 384 passages. |
| Long | [LoCo QASPER title queries](https://huggingface.co/datasets/hazyresearch/LoCoV1-Queries) matched to [their papers](https://huggingface.co/datasets/hazyresearch/LoCoV1-Documents) supply 373 queries. [PubMed](https://huggingface.co/datasets/ccdv/pubmed-summarization) test abstracts supply 651, using article identity as a proxy positive. Whole articles contain 2,049–8,190 formatted tokens. |

Search is exhaustive at each width. The scorer reranks the top ten plus an additional 0.0001 cosine band in FP64 and resolves exact ties by document ID. It computes linear-gain nDCG@10, recall@10, MRR@10 and top-1 relevance against within-panel judgments. These are curated panel scores. PubMed and code pairing use source associations, and the long stratum has no sentence-level evidence annotations. The panel cannot support an MTEB leaderboard claim.

**Calibration firewall.** Each of 64 training and 16 validation packs contains 32 triples, eight from each stratum. The code split has 85–86 training and 21–22 validation pairs per language. The final exclusion pass screened 43,377 public groups, including every MIRACL dev article with a judgment. The stronger filter replaced calibration items while keeping sealed files byte-identical. Only private hashes and aggregates are recorded here. For P1, expose only train and validation inputs to tuning.

## Exact 8K layout

[Ledger and simultaneous-lifetime audit](receipts/p0/arena-8192.json) · All numbers in bytes. This is a layout contract for the proposed encoder profile. P0 produced no PDX weights or device allocation for that profile.

| Slab | Offset | Length | Purpose |
|---|---:|---:|---|
| SPINE | 0 | 1,994,752 | Header and 512 KiB directory region inclusive, 146 shared transforms, BF16 projection, norms and scalars |
| TRELLIS_TRUNK | 1,994,752 | 70,287,360 | Rate 16 with FP16 scales |
| BANDED_HEAD | 72,282,112 | 102,760,448 | Lookup only, signed Q6, canonical token rows |
| HYBRID_STATE | 175,042,560 | 0 | No persistent state |
| SCRATCHPAD | 175,042,560 | 185,638,912 | 8,192 total tokens, up to 32 sequences, lifetime-checked phase workspace, Q8, FP32 tiles and outputs |

**Image 175,042,560 B (166.93 MiB). Required model assets including the image 207,222,036 B (197.62 MiB). Single arena 360,681,472 B (343.97 MiB).** All fall inside the proposed 176, 220 and 384 MiB ceilings. The model asset total includes the JSON tokenizer and configuration files. Q4_0 and Q4_K_M GGUFs are self-contained and smaller than this complete asset set. A smaller standalone PDX file would not establish a deployment footprint win. The encoder profile, empty state and shared scratch intervals need explicit reader and runtime support in later gates.

## Full-panel BF16 results

[Teacher](receipts/p0/teacher.json) · [All width, stratum and language scores](receipts/p0/teacher-retrieval.json) · [Long-document coverage](receipts/p0/long-coverage.json)

All 16,384 embeddings were finite. The full panel contains 15,102,146 formatted tokens. Each width uses 50,331,648 query–document scores. An independent [exhaustive FP64 sort](receipts/p0/checks.json) matched all 163,840 ranked top-ten slots across the four widths. Six fixed inputs replayed with zero bit differences. The maximum component deviation was 1.75 × 10⁻⁷ versus the text-only CPU Sentence Transformers pipeline and 1.71 × 10⁻⁷ versus untiled eager FP32. The largest 768d unit-norm error was 1.19 × 10⁻⁷.

| Width | nDCG@10 | Recall@10 | MRR@10 | Hit@1 | Relevant top-1 with gap ≥0.05 |
|---:|---:|---:|---:|---:|---:|
| 768 | 0.86867 | 0.91855 | 0.87308 | 0.82520 | 1,956 |
| 512 | 0.86635 | 0.91725 | 0.87067 | 0.82202 | 1,936 |
| 256 | 0.85274 | 0.90675 | 0.85656 | 0.80347 | 1,800 |
| 128 | 0.80576 | 0.87141 | 0.80693 | 0.74902 | 1,164 |

| 768d slice | nDCG@10 | Recall@10 | High-margin queries |
|---|---:|---:|---:|
| Code | 0.88124 | 0.94434 | 447 |
| Technical English | 0.67238 | 0.73752 | 280 |
| Multilingual | 0.93184 | 0.99528 | 445 |
| Long | 0.98922 | 0.99707 | 784 |

**Interpretation.** The locked high-margin set exceeds the 500-query requirement. At the proposed 0.5% change ceiling it allows at most nine top-1 changes. The 512d teacher loses 0.00232 macro nDCG@10 versus 768d. At 128d that loss is 0.06291 even without weight compression. Compare any future model against the teacher at matching width. Technical English has the greatest headroom, while the title and abstract matching stratum is near saturation. Five-token matches to the query appeared in both the first and last 512 tokens for 526 long positives, and crossed a 512-token boundary for 212. This measures lexical coverage only.

### Code retrieval at each width

Each column reports teacher nDCG@10 against all 12,288 documents. The language refers to the target function. Sample sizes and repository mixes differ.

| Language | Queries | 768d | 512d | 256d | 128d |
|---|---:|---:|---:|---:|---:|
| Go | 170 | 0.97944 | 0.97887 | 0.97466 | 0.97639 |
| Java | 175 | 0.83548 | 0.83146 | 0.81014 | 0.74543 |
| JavaScript | 204 | 0.84327 | 0.83960 | 0.83495 | 0.76803 |
| PHP | 202 | 0.86968 | 0.85863 | 0.84285 | 0.75098 |
| Python | 177 | 0.90849 | 0.90000 | 0.88461 | 0.79110 |
| Ruby | 96 | 0.84553 | 0.85321 | 0.83012 | 0.74293 |
| **All code** | **1,024** | **0.88124** | **0.87680** | **0.86359** | **0.79703** |

At 512d, FP32 vectors take 2,048 bytes each and code nDCG@10 falls by 0.00444 from 768d. At 128d, the code loss reaches 0.08421, with the largest changes on PHP and Python. Keep 768d as the primary target. The separate full MTEB Code v1 and STSBenchmark comparisons remain pending.

## Matched GGUF retrieval sample

[Sample lock](receipts/p0/sample-lock.json) · [All dimensions and slices](receipts/p0/sample-retrieval.json)

The sample contains 128 queries and 384 documents, totaling 444,526 formatted tokens. Each stratum contributes 32 queries and 96 documents. Each MIRACL language contributes four queries and twelve passages. Hash ordering selected the rows before GGUF scoring and retained a positive and a mined negative per query. Every row used the same role and effective length on both GPUs. All controls embed both queries and documents. The teacher comparison below uses this exact smaller corpus, so its score differs from the full-panel score.

| Device | Control | nDCG@10 | Code nDCG@10 | Mean cosine | Cosine p01 | Top-10 overlap | Changed top-1 / 128 |
|---|---|---:|---:|---:|---:|---:|---:|
| Reference | BF16 weights, FP32 math | 0.95573 | 0.98847 | 1 | 1 | 1 | 0 |
| GTX 1070 | BF16 | 0.95573 | 0.98847 | 1.000000 | 0.999998 | 1.00000 | 0 |
| GTX 1070 | Q8_0 | 0.95573 | 0.98847 | 0.999861 | 0.999675 | 0.99063 | 0 |
| GTX 1070 | Q4_K_M | 0.94708 | 0.98847 | 0.991683 | 0.983859 | 0.90625 | 5 |
| GTX 1070 | Q4_0 | 0.93638 | 0.96540 | 0.983992 | 0.970879 | 0.86875 | 6 |
| RX 6900 XT | BF16 | 0.95573 | 0.98847 | 0.999996 | 0.999944 | 0.99531 | 0 |
| RX 6900 XT | Q8_0 | 0.95573 | 0.98847 | 0.999855 | 0.999668 | 0.98516 | 0 |
| RX 6900 XT | Q4_K_M | 0.94708 | 0.98847 | 0.991693 | 0.984029 | 0.90625 | 5 |
| RX 6900 XT | Q4_0 | 0.93638 | 0.96540 | 0.984004 | 0.970795 | 0.87656 | 6 |

At 768d, all rows scored 1.0 Recall@10 and all eight controls preserved the teacher's 90 high-margin top results. Cosines cover 512 corresponding vectors. Rounded cosine can hide small differences. Q4_K_M lost 0.00865 macro nDCG@10, concentrated in technical English (0.92671 to 0.89211). Q4_0 lost 0.01935 overall and 0.02307 on code. With only 32 questions per stratum, treat these as diagnostic signals. No GGUF has been excluded or qualified on this evidence.

## Dual-GPU GGUF baselines

[20 workload cells per control](receipts/p0/controls/) · [Aggregate and provisional absolute targets](receipts/p0/baselines.json) · [Environment and rejected attempts](receipts/p0/environment.json)

Figures below use 768d float JSON on ephemeral loopback. Query p95 covers 1,000 requests at 1 × 64. Indexing covers 100 batches at 16 × 512. Long p95 covers five 1 × 8,192 requests per control and is descriptive. VRAM is the highest sampled process reading over these three cells. Requests use fixed, exact-length synthetic text with changing keys, no response cache and prompt-token checks. Input JSON creation is outside timing. All 25/25 layers and the lookup table were placed on the requested device. A preliminary 25/25 CUDA load left 256 MiB of weights CPU-mapped. All retained controls explicitly place the token table on-device. Both pinned BF16 servers matched all 12,898 tokenizer fixtures, and their GGUF tokenizer fields also match the compressed files.

| Board | Control | Query p95 ms | Sustained vectors/s | Request-only vectors/s | Gross J/vector | 8K p95 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| GTX 1070 | BF16 | 25.141 | 5.169 | 5.169 | 20.795 | 4,189.1 | 1,844.3 |
| GTX 1070 | Q8_0 | 14.725 | 5.468 | 5.468 | 19.898 | 4,002.0 | 1,614.3 |
| GTX 1070 | Q4_K_M | 14.089 | 5.350 | 5.350 | 20.416 | 4,053.1 | 1,492.3 |
| GTX 1070 | Q4_0 | 14.229 | 5.504 | 5.504 | 19.951 | 3,938.1 | 1,488.3 |
| RX 6900 XT | BF16 | 14.435 | 22.393 | 25.259 | 9.207 | 863.2 | 2,054.6 |
| RX 6900 XT | Q8_0 | 8.308 | 25.520 | 29.307 | 7.413 | 775.6 | 1,815.5 |
| RX 6900 XT | Q4_K_M | 8.283 | 24.897 | 28.493 | 7.659 | 789.7 | 1,694.2 |
| RX 6900 XT | Q4_0 | 7.955 | 25.496 | 29.285 | 7.300 | 776.6 | 1,690.0 |

**Thermal conditions matter.** The Radeon stayed at −50 mV. Two preliminary windows stopped at the pilot's 100°C hotspot guard, one during the reference pass and one during concurrent BF16 indexing. Both were discarded. The replacement reference used checkpointed batches with 553.25 seconds of cooling pauses. The user added cooling before the retained Radeon timings. The GTX was then idle. The Radeon waited for ≤68°C hotspot before heavy requests and ≤83°C otherwise. Sustained indexing and integrated energy include those waits. HTTP latencies exclude waiting before submission. The retained BF16 indexing window reached 98°C, the complete BF16 sweep 99°C. Pascal timings overlapped a paced Radeon reference job. The two sensors cover different power domains. Use within-board comparisons with matched conditions. These measurements do not isolate voltage or cooling effects.

The [hotspot samples](receipts/p0/checks.json) cover the entire retained performance sweep for each GGUF. In BF16, 122 of 1,263 samples reached 95°C and five reached 98°C or higher. The compressed sweeps peaked at 94°C for Q8_0 and Q4_K_M and 92°C for Q4_0. Each 100-batch Radeon indexing window included 8.10–8.12 seconds outside the timed HTTP calls. Pascal used a single unpaced window. Its request-only figures come from the recorded individual latencies.

**Comparison rule.** The fastest query, highest indexing rate, lowest energy and smallest footprint may come from different controls. The provisional thresholds use the best observed control per metric across all four, pending full eligibility. These are baseline runs, with no candidate, confidence interval or competitive win. The 0.024 vectors/s difference between Q8_0 and Q4_0 on the Radeon is too small to establish an ordering on a single run. The later paired gate must recheck quality, residency and relative performance on both devices with matched cooling, independent blocks and the preregistered intervals.

### What a future candidate would have to beat

These provisional bounds apply the [proposed ratios](targets.json) to the raw best result for each metric. The paired gate must recalculate the bounds from controls that pass the full quality and residency tests. Each GPU needs all four floors and at least one material win. Use the unrounded JSON values when scoring.

| Board | Metric | Fastest or lowest control | Floor | Material win |
|---|---|---|---:|---:|
| GTX 1070 | Query p95, ms | Q4_K_M | ≤14.793 | ≤12.680 |
| GTX 1070 | Vectors/s | Q4_0 | ≥5.229 | ≥6.330 |
| GTX 1070 | Gross J/vector | Q8_0 | ≤20.893 | ≤16.914 |
| GTX 1070 | Peak process MiB | Q4_0 | ≤1,488.27 | ≤1,190.62 |
| RX 6900 XT | Query p95, ms | Q4_0 | ≤8.353 | ≤7.160 |
| RX 6900 XT | Vectors/s | Q8_0 | ≥24.244 | ≥29.348 |
| RX 6900 XT | Gross J/vector | Q4_0 | ≤7.665 | ≤6.205 |
| RX 6900 XT | Peak process MiB | Q4_0 | ≤1,690.05 | ≤1,352.04 |

The planned 343.97 MiB arena makes process memory the first opportunity to test. Runtime, driver and serving overhead still have to fit under the measured process limits. The matched 8K controls reserve large compute buffers. Keep that workload fixed and require full sequence processing when testing any alternative memory settings.

## Workstation and handoff

The measured reference and controls ran in 32 GiB memory scopes with worker swap disabled. The highest sampled anonymous RSS was 3.472 GiB, file-backed RSS 0.860 GiB and total RSS 4.011 GiB. These peaks occur independently. Worker swap was 0 B. Minimum free board memory was 6,186.75 MiB on the GTX and 9,786.69 MiB on the Radeon including the teacher, above the 1,024 MiB guard. The Radeon GGUF controls reached 20,004,864 B of process GTT. That value measures control memory and establishes no PDX residency claim.

The [postflight](receipts/p0/postflight.json) found the user router active and idle with unchanged process identity, zero test servers and zero CUDA compute processes. The GTX returned to P8 at 54°C with 76 MiB in use. The Radeon read 35°C edge, 40°C hotspot and 2,823.11 MiB in use with the desktop running at the original −50 mV offset. The pilot changed no board settings, live routes, engine binaries or tags.

The [gate receipt](receipts/p0/gate.json) binds the JSON evidence and evaluator files by SHA-256. Raw text, code, relevance labels, traces and embeddings remain in the local ignored cache. Use only the separate calibration folders for any authorized tuning. Process identifiers were verified locally and removed before the evidence hashes were regenerated. P0 made no PDX accuracy, speedup or release claim.
