# Paradox Engine v0.9.3 · Qwen3.5-9B

The existing 9B image supports a populated 128K context on both tested cards. The Radeon defaults to 128K. Use 64K on an 8 GiB GTX 1070 FE, or 32K to leave more space for other applications. The 128K GTX result covers headless text only. At 128K, all three engines exhausted the thinking budget on the retrieval task. Allow for this when choosing a context for an agent.

See the [configuration guide](../harnesses.md), [state and rollback checks](a-results.md), [full timing and energy tables](scorecard.md) and [retrieval and KL evidence](receipts/b/retrieval-and-kl.json).

## Populated context on the packaged binaries

| Limit | Arena bytes | RX 6900 XT peak GiB | Radeon teardown ms | GTX 1070 peak GiB | GTX minimum free MiB |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 5,169,451,008 | [4.962](receipts/b/depth-gfx1030-32768.json) | 18.4 | [4.920](receipts/b/depth-sm_61-32768.json) | 3,061.6 |
| 65,536 | 5,875,675,136 | [5.620](receipts/b/depth-gfx1030-65536.json) | 54.8 | [5.578](receipts/b/depth-sm_61-65536.json) | 2,387.6 |
| 131,072 | 7,302,000,640 | [6.948](receipts/b/depth-gfx1030-131072.json) | 17.8 | [6.906](receipts/b/depth-sm_61-131072.json) | 1,027.6 |

Each case used one allocation and one free. Steady process VRAM stayed flat on both devices, as did process GTT on the Radeon. The packaged runners reproduced Phase A’s state, token and partition results across 162 forced rollbacks. The 512 and 256 + 256 paths matched exactly. Repeated 75 + 9 + 7 + 421 partitions reproduced their own state and the same next token as 512, with different logits and state bytes. Arbitrary chunking can change floating-point results.

## Retrieval with thinking enabled

The three engines received identical token IDs within each test. Each register contained five hex keys, five JSON tool results and five C++ or Python declarations to retrieve among decoys. One of each appeared around 5%, 25%, 50%, 75% and 95% of the prompt. Greedy decoding used no drafts. The evaluator scored unique visible ID-value lines, requiring exact keys and station names and matching lexical tokens for signatures.

Each cell gives **correct / attempted / requested**. Missing answers count against task completion. There was one synthetic prompt per depth and budget. These counts do not estimate general retrieval accuracy.

| Capacity | Prompt tokens | Output limit | PDX | Q4_K_S | IQ3_M |
|---:|---:|---:|---:|---:|---:|
| 32K | 30,720 | 2,048 | 2 / 2 / 15 | 0 / 0 / 15 | 0 / 0 / 15 |
| 64K | 63,488 | 2,048 | 0 / 0 / 15 | 0 / 0 / 15 | 0 / 0 / 15 |
| 128K | 129,024 | 2,048 | 0 / 0 / 15 | 0 / 0 / 15 | 0 / 0 / 15 |
| 32K | 24,576 | 8,192 | 15 / 15 / 15 | 0 / 0 / 15 | 15 / 15 / 15 |
| 64K | 57,344 | 8,192 | 15 / 15 / 15 | 0 / 0 / 15 | 0 / 0 / 15 |
| 128K | 122,880 | 8,192 | 0 / 0 / 15 | 0 / 0 / 15 | 0 / 0 / 15 |

All nine [2,048-token trials](receipts/b/retrieval.json) reached the limit. PDX spent 2,021 tokens thinking at 32K. The [8,192-token follow-up](receipts/b/retrieval-8192.json) kept the answer keys and relative positions but removed 6,144 prompt tokens to fit. The larger budget and shorter haystack changed together. PDX finished in 2,613 and 2,237 tokens at 32K and 64K. IQ3_M finished in 3,942 at 32K. Every zero-attempt case spent the entire budget thinking. The server can mark an exactly full slot as truncated. Those trials were accepted only after checking both token counts against the requested lengths.

In a separate [128K diagnostic](receipts/b/retrieval-five.json), all three engines again used all 8,192 thinking tokens when asked for just five IDs in the same register. The test demonstrates an output-budget failure. It cannot tell whether the model recovered the facts internally. A follow-up should reserve a visible answer phase and vary thinking time at a fixed prompt length.

## Quality and numerical comparisons

The [full-vocabulary replay](receipts/b/quality.json) reproduced the original [P0 BF16 teacher digest](../p0/receipts/logits.sha256) using the pinned upstream tensors. The v0.9.2 default and v0.9.3 default, 32K, 64K and 128K each produced exactly the same 16,273,899,520 bytes of student logits. KL uses FP64 reductions over 16,384 positions and 248,320 logits per position.

| Radeon run | Mean KL (nats) | Top-1 flips | High-confidence flips |
|---|---:|---:|---:|
| [Historical v0.2](../v0.2/receipts/p2/hip/quality.json) | 0.01850108 | 470 | 4 / 13,182 |
| Installed v0.9.2 default | 0.01842841 | 470 | 3 / 13,182 |
| Packaged v0.9.3, all four settings | 0.01842841 | 470 | 3 / 13,182 |

The approved regression baseline is the replayed v0.9.2 default. The release delta is exactly zero. The historical student digest already differed before this change. The difference of −0.00007267 nats from the old receipt falls within the 0.0001 explicit-capacity tolerance. No improvement is attributed to resizing the arena.

For the [trailing 64 rows](receipts/b/oracle-gfx1030.json), both branches start from the same populated prefix and retain Q8 queries, keys and values. The reference uses the single-row decode path with FP32 softmax and weighted accumulation. Native prefill uses packed probabilities and values on full tiles. This comparison isolates attention dispatch from a full BF16 teacher comparison.

| Depth | Mean KL | Worst row KL | Raw cosine | Centered cosine | Top-1 changes |
|---:|---:|---:|---:|---:|---:|
| 32K | 0.00086986 | 0.03373017 | 0.999614 | 0.998999 | 0 / 64 |
| 64K | 0.00001449 | 0.00014345 | 0.999927 | 0.999839 | 0 / 64 |
| 128K | 0.00000149 | 0.00002447 | 0.999920 | 0.999807 | 0 / 64 |

The 32K row with the largest deviation warrants a closer look at packed attention. Repeating the entire 32K comparison inside a 128K arena reproduced both branches byte for byte. The different depths end on different tokens, so the table cannot establish an accuracy trend with increasing depth.

## Production comparison

The [54-trial replay](receipts/b/scorecard.json) used stock 281 W and 0 mV with PTM7950. Each measured interval began at or below 45°C. The hottest sample across setup and measurement was 82°C. No timed interval needed a thermal pause. The untimed fills used stricter pacing. The [controls](receipts/b/controls.json) used the original Q4_K_S and IQ3_M weights, Q8_0 KV and an extracted Unsloth assistant verified against all 18 donor tensors. All nine engine-depth pairs matched their own greedy sequence with K=6 across three rotations.

PDX led prefill with both draft settings and speculative decode at all three depths. At 128K it reached 137.32 tok/s with Hot K=6, compared with 87.24 for IQ3_M and 82.61 for Q4_K_S. At 64K the advantage over IQ3_M was just 3%. IQ3_M led greedy decode at 32K and 64K and used less memory in greedy mode at all depths. PDX had the lowest peak memory and interactive energy with speculation enabled.

The [scorecard](scorecard.md) separates engine timers from client times. Turnaround and energy include loopback HTTP for llama.cpp and use the native CLI for PDX. These are warm, populated-context measurements on one continuation per depth. Acceptance and speed can change with the prompt.

The [scratch cleanup](receipts/b/reclaim.json) removed 15.85 GiB of allocated comparison files after checking input hashes and reproducing the scorecards. Free space increased by 15.80 GiB after the filesystem committed the change.

## Frozen-binary qualification and local activation

- The [greedy replay](receipts/b/greedy-40960.json) matched Hot K=6 across 64 prompts × 640 tokens with zero divergences. The [stochastic observer](receipts/b/stochastic-128k.json) detected all 11 positive controls, restored the guard bytes and recorded zero corrupted bytes. The full-sort case started at position 130,944. The uninstrumented top-k 64 replay reproduced the instrumented output.
- The [32K](receipts/b/stress-32768.json), [64K](receipts/b/stress-65536.json) and [128K](receipts/b/stress-131072.json) daemons each completed 50 measured requests after 50 warmups. Each set included 25 Responses requests, 25 chat completions, 25 streams and 19 images. All nine oldest-valid response references succeeded in each set. The evicted ID returned HTTP 400. RSS, anonymous RSS, VRAM and GTT showed zero span from request 5 through 50. Each vision process allocated twice and freed twice. Measured generation traffic was 0 B H2D and 40 B D2H per step.
- All seven model families matched their installed v0.9.2 outputs at equal settings. The manifest and all 16 artifact digests are unchanged. The [Pascal](receipts/b/probe-sm_61.json) and [Radeon](receipts/b/probe-gfx1030.json) v0.2.8 probes passed through L4 using the existing 32K fixture. The populated depth runs above cover the extended limits.
- The [clean public export](receipts/b/packaged-validation.json) produced four Ubuntu 22.04 archives. All 32 packaged ELFs passed the [ABI audit](receipts/b/packaged-abi.json) at GLIBC 2.34 and GLIBCXX 3.4.30 or lower. The [ISA audit](receipts/b/packaged-isa.json) found zero spills and zero unmasked CUDA warp operations on the ten targets. The [host fuzzers](receipts/b/fuzz.json) completed 750,000 ASan/UBSan iterations and [Workbench](receipts/b/ui.json) passed 16/16 tests.
- The [local install](receipts/b/install.json) verified both 28-file trees and retained v0.9.2 for rollback. Only the [9B route](receipts/b/route.json) changed from 32K to 128K. [Pi, Codex CLI and Hermes](receipts/b/live.json) used isolated client configurations and the same live worker. All three received HTTP 200. Codex used the Responses endpoint and Hermes discovered 131,072 tokens against its 64,000-token minimum. After unload the healthy router held zero GPU VRAM.

The [gate receipt](receipts/b/gate.json) binds the evidence to the frozen runtime tree and the four archive digests. Public publication requires separate authorization.
