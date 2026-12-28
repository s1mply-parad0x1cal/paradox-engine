# V9.4-A · Canonical input and structured retrieval

[Gate receipt](receipts/a/gate.json) · [Research design](retrieval-study.md)

**The shipped 9B image and its arena stay unchanged.** Buffering operates on an immutable prompt, releases full ingestion tiles and flushes remaining IDs at semantic boundaries. An incomplete cached tile is replayed from the most recent safe recurrent checkpoint. Decode and speculative verification keep their existing launch paths. The API extension is opt-in. The default path performs no record scan.

| Check | Observed |
| --- | --- |
| [Six diagnostic arithmetic controls](receipts/a/partitions.json) | 72/72 exact for both 75 + 9 + 7 + 421 and 256 + 256 against 512, also 72/72 versus archived completions |
| [Radeon](receipts/a/cache-gfx1030.json) and [Pascal](receipts/a/cache-sm_61.json) packaged HTTP | 75/75 cold and warm pairs on each, including edited inputs, tool continuations and greedy versus K=6 |
| [Full-vocabulary sealed KL](receipts/a/quality.json) | 0.0184284115 nats over 16,384 positions. All four student files match v0.9.3 byte for byte, ΔKL = 0 |
| [Radeon arena maps](receipts/a/arena-gfx1030.json) | Unchanged at 32K, 64K and 128K. Six valid configurations, four invalid rejected before allocation |
| [Archived copy check](receipts/a/verifier.json) | All 14 parseable substitutions rejected. 68 verified values out of 90 |
| [Production copy check](receipts/a/copies.json) | **69/90** strict, 21 abstentions, zero unverified emissions, 90/90 deterministic lookups |
| [Parser and verifier](receipts/a/host.json) | 250,000 ASan/UBSan cases and loopback Chat and Responses checks |

Each of six production requests contained fifteen IDs at 122,880 input tokens per branch. The first branch was cold. Each subsequent ID reused 122,368 tokens, with an independent suffix, disabled reasoning and no speculation. Per-seed strict totals were 11, 10, 10, 13, 13 and 12. Production copy and archived offline extraction are separate runs and the individual hit sets differ. Source access is essential. Verification only establishes a match to the caller's supplied bytes.

## Timing interpretation

The [paired Radeon replay](receipts/a/paired-speed.json) used 36 populated-context runs with three rotations at each capacity and K. Each paired start was at or below 45°C, stock 281 W and 0 mV. All emitted token sequences matched. Changes are median paired rate differences relative to installed v0.9.3.

| Context | PP512 K=0 | PP512 K=6 | TG64 K=0 | TG64 K=6 |
| --- | ---: | ---: | ---: | ---: |
| 32K | −0.036% | −0.059% | +0.084% | −0.131% |
| 64K | −0.004% | −0.009% | +0.228% | +0.106% |
| 128K | +0.002% | +0.044% | −0.022% | −0.050% |

We interpret the throughput requirement as no reproducible slowdown in the paired tests. Across depths the median change was −0.0073% for prefill and −0.0851% for speculative decode. One-sided exact sign tests on 18 prefill and 9 speculative pairs yielded p = 0.240 and 0.254. These short runs cannot establish exact equality or exclude small losses. The [device-code check](receipts/a/instructions.json) separately found 404 of 418 exported gfx1030 functions byte-identical. The remaining 14 differed only in 18 PC-relative displacements, each pointing to identical constant data. This check does not cover host scheduling.
