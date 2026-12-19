# Muse cache parity and critical path · V8.2-A

**Phase A measurements complete. Awaiting orchestrator review.** This gate covers the correctness change and diagnostics only. No performance kernels, model images, installed binaries, historical receipts, tags or production routes were updated.

## Why the second turn ended early

**The cache restored correctly. The two prefill shapes used different floating-point reduction orders.** In v0.8.1 a 92-token Muse turn reserves the final token for decoding. A cold prefill processes 91 tokens as 64 + 27. On a hit, the engine reuses 75 tokens originally filled as 64 + 11. The server caps a remaining chunk under 64 at nine, so 16 new tokens arrive as 9 + 7.

The old dispatch split attention into eight ranges above 16 rows and sixteen ranges otherwise. The 27-row tail and 11-row tail therefore partitioned the same keys differently. This changes FP32 online softmax reductions, then BF16 rounding and downstream Q8 state. **Fresh 64 + 11 + 9 + 7 reproduced the hit without any restore.** Forcing projection split-K to one left that result unchanged.

| v0.8.1 schedule, greedy | Step 6 logit(372) − logit(200008) | Committed through stop |
|---|---:|---:|
| 91 sequential one-row calls | −0.085449219 | 6 |
| Fresh 64 + 27 | +0.034941673 | 13 |
| Fresh 64 + 11 + 9 + 7 | −0.050498009 | 6 |
| Restored 75 + 9 + 7, each of w1/w16/w17 | −0.050498009 | 6 |

- At 75 the checkpoint restored the cursor, last token, 7,800 trunk and 750 DFlash K/V rows (int8 payload and stored FP16 scales), and 732,160 bytes of live BF16 taps exactly. The model has no additional FP32 scale array in these rings.
- Comparing the two fresh schedules, the first different attention context and hidden state occur at layer 0, position 64. The first QKV difference occurs at layer 1, position 64. At 91, 2,702 of 9,464 trunk payload rows and 2,696 scale rows differ. Comparing standard prefill with the single-token oracle instead, context first differs at (0,14) and hidden state at (0,15). Indices are zero-based.
- [Runtime fix](../../csrc/runtime/runner_muse.inc) uses sixteen attention splits at every width. The context output precedes the partials in scratch space, so the output projection reuses those partials after reduction in stream order. The old schedule is reachable only by the isolation diagnostic. The server and test share the same overwrite guard.
- The [isolation receipt](receipts/a1/muse-cache-isolation.json) contains the exact rendered fixture and IDs, six failing packaged v0.8.1 HTTP pairs, 29 controlled arms, full-precision top five and margins for steps 1–13. The replay forces the original longer continuation after the first split decision to compare like prefixes. Live generation honors EOS.

**Corrected result** — all 202,048 post-prefill logits match the sequential oracle bit for bit for widths 1–16 and 64. All 13 teacher-forced comparisons match across the main arms. The real turn now ends with `[328, 76976, 200023, 6304, 26, 200008]`, `finish_reason=stop`, in both fresh and cached requests. At step 6, EOS scores 16.026124954 and token 372 scores 15.940675735. This intentionally changes the former cold answer.

### Multi-turn and wrap coverage

[Parity ledger](receipts/a1/muse-and-qwen-cache-parity.json) · **0 differences in 159 fresh versus reuse comparisons**. A guarded rebuild is counted separately from a cache hit.

- HTTP covered 6 Muse pairs (K=0/4 at w1/16/17) and 11 pairs apiece for Qwen3.5-2B on Pascal, Qwen3.5-9B and Qwen4-35B-A3B on Radeon. Qwen used w1/16/17/129 completion lengths for greedy and speculative generation, plus explicit physical-write probes at 16/17/129 under K=0. All 39 were real hits. IDs through EOS, finish reason and full response message digest matched.
- Direct Muse runtime covered 80 hits and 40 safe misses. The 75-token Cartesian grid crosses w1/9/16/17/64/128/2047/2048, suffix 1/7/9/16/65 and K=0/hot K=4. At 2,047 and 65,535, repeat w16/17 over both K and all suffixes. The checkpoint protects the first 16 overwritten rows. After wrap, the 17th write invalidates it. At depth 75 even w128 remains safe because those slots are still unused.
- The long cases share a populated immutable prefix up to 63 rows before the boundary. The cold branch rebuilds from there without the checkpoint. They test ring semantics past the HTTP context limit. The two longest invalidating overwrites at depth 75 are materialized once each, then reinstalled with byte checks. The direct comparison ends at EOS or 13 emitted tokens.

## Decoder budget on RX 6900 XT

[Trace and controls](receipts/a2/muse-critical-path-trace.json) · R = raw dispatch, C = `--coexist`. Depth is the starting cursor. Each depth uses the same cyclic 75-ID input, with a two-token warmup, an uninstrumented control and a trace of 32 emitted tokens per combination. K=0 is M=1. K=4 uses the hot draft head, a first target-only step and then M=5. The per-stage means exclude that first K=4 step. All four combinations at each depth agree on fixed-length outputs. These are populated-context timing probes, not natural-language acceptance estimates.

### Device intervals in ms per steady step

Percentages use host next-step-ready wall time. The four trunk projections include their input prologues. Attention includes QKV preparation and reduction. Draft tile covers the five layers' 20 projections at M=16. Head here combines target and draft vocabulary projections. Remaining time includes normalization, residuals, selection, state commit, pacing and host overhead.

| Cursor and mode | Steps | Next ready | Trunk projections | 39 SWA | 13 global | Draft tile | Draft attention | Heads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 R K0 | 32 | 46.76 | 35.80 (76.6%) | 3.69 (7.9%) | 1.22 (2.6%) | — | — | 1.45 (3.1%) |
| 512 R K4 | 7 | 87.19 | 53.83 (61.7%) | 5.49 (6.3%) | 1.82 (2.1%) | 15.15 (17.4%) | 2.88 (3.3%) | 2.19 (2.5%) |
| 512 C K0 | 32 | 47.15 | 35.80 (75.9%) | 3.69 (7.8%) | 1.22 (2.6%) | — | — | 1.44 (3.1%) |
| 512 C K4 | 7 | 87.66 | 53.84 (61.4%) | 5.49 (6.3%) | 1.82 (2.1%) | 15.11 (17.2%) | 2.88 (3.3%) | 2.19 (2.5%) |
| 4096 R K0 | 32 | 60.21 | 36.09 (59.9%) | 10.98 (18.2%) | 6.83 (11.3%) | — | — | 1.45 (2.4%) |
| 4096 R K4 | 9 | 116.29 | 54.23 (46.6%) | 17.33 (14.9%) | 11.16 (9.6%) | 15.14 (13.0%) | 10.35 (8.9%) | 2.19 (1.9%) |
| 4096 C K0 | 32 | 60.48 | 36.11 (59.7%) | 10.94 (18.1%) | 6.82 (11.3%) | — | — | 1.45 (2.4%) |
| 4096 C K4 | 9 | 116.68 | 54.07 (46.3%) | 17.33 (14.9%) | 11.18 (9.6%) | 15.15 (13.0%) | 10.35 (8.9%) | 2.18 (1.9%) |
| 32768 R K0 | 32 | 105.66 | 36.21 (34.3%) | 10.95 (10.4%) | 52.33 (49.5%) | — | — | 1.44 (1.4%) |
| 32768 R K4 | 7 | 190.86 | 54.09 (28.3%) | 17.32 (9.1%) | 85.87 (45.0%) | 15.15 (7.9%) | 10.34 (5.4%) | 2.19 (1.1%) |
| 32768 C K0 | 32 | 106.18 | 36.24 (34.1%) | 10.96 (10.3%) | 52.32 (49.3%) | — | — | 1.44 (1.4%) |
| 32768 C K4 | 7 | 191.55 | 54.26 (28.3%) | 17.32 (9.0%) | 85.88 (44.8%) | 15.11 (7.9%) | 10.35 (5.4%) | 2.18 (1.1%) |
| 65536 R K0 | 32 | 157.90 | 36.29 (23.0%) | 10.92 (6.9%) | 104.51 (66.2%) | — | — | 1.45 (0.9%) |
| 65536 R K4 | 13 | 276.30 | 54.25 (19.6%) | 17.33 (6.3%) | 171.17 (62.0%) | 15.14 (5.5%) | 10.38 (3.8%) | 2.19 (0.8%) |
| 65536 C K0 | 32 | 158.43 | 36.37 (23.0%) | 10.93 (6.9%) | 104.51 (66.0%) | — | — | 1.45 (0.9%) |
| 65536 C K4 | 13 | 276.90 | 54.23 (19.6%) | 17.35 (6.3%) | 171.29 (61.9%) | 15.13 (5.5%) | 10.35 (3.7%) | 2.19 (0.8%) |

### Projection, selection and accepted-state detail in ms

| Cursor and mode | Gate/up | Down | QKV | Out | Head | Select | Draft head | Draft select | Tap FC | Other DF commit | KV commit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 R K0 | 14.539 | 11.859 | 5.321 | 4.083 | 1.445 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 0.022 |
| 512 R K4 | 18.209 | 22.992 | 8.811 | 3.814 | 1.820 | 0.039 | 0.366 | 0.020 | 0.707 | 0.363 | 0.010 | 0.021 |
| 512 C K0 | 14.543 | 11.860 | 5.324 | 4.078 | 1.445 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 0.018 |
| 512 C K4 | 18.219 | 22.995 | 8.816 | 3.809 | 1.821 | 0.039 | 0.367 | 0.020 | 0.706 | 0.360 | 0.009 | 0.018 |
| 4096 R K0 | 14.602 | 11.994 | 5.393 | 4.097 | 1.448 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 0.020 |
| 4096 R K4 | 18.240 | 23.296 | 8.865 | 3.829 | 1.822 | 0.039 | 0.365 | 0.020 | 0.606 | 0.373 | 0.010 | 0.020 |
| 4096 C K0 | 14.720 | 11.959 | 5.336 | 4.096 | 1.447 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 0.019 |
| 4096 C K4 | 18.276 | 23.119 | 8.811 | 3.864 | 1.815 | 0.039 | 0.367 | 0.020 | 0.605 | 0.370 | 0.010 | 0.020 |
| 32768 R K0 | 14.706 | 12.010 | 5.357 | 4.138 | 1.441 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 0.021 |
| 32768 R K4 | 18.259 | 23.157 | 8.806 | 3.864 | 1.821 | 0.039 | 0.366 | 0.020 | 0.676 | 0.374 | 0.010 | 0.024 |
| 32768 C K0 | 14.698 | 12.023 | 5.388 | 4.127 | 1.442 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 0.019 |
| 32768 C K4 | 18.257 | 23.326 | 8.824 | 3.851 | 1.816 | 0.039 | 0.366 | 0.020 | 0.676 | 0.368 | 0.010 | 0.018 |
| 65536 R K0 | 14.790 | 12.011 | 5.369 | 4.121 | 1.455 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 0.026 |
| 65536 R K4 | 18.255 | 23.251 | 8.860 | 3.880 | 1.821 | 0.040 | 0.371 | 0.021 | 0.506 | 0.374 | 0.010 | 0.033 |
| 65536 C K0 | 14.831 | 12.031 | 5.365 | 4.138 | 1.454 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 0.020 |
| 65536 C K4 | 18.270 | 23.262 | 8.828 | 3.871 | 1.824 | 0.040 | 0.370 | 0.020 | 0.505 | 0.357 | 0.010 | 0.020 |

Tap FC projects the five taps [1, 13, 25, 37, 49]. Select includes argmax or probability processing and verification. A separate stochastic control uses BOS, 24 outputs, T=0.6, presence=0.6, top-p=0.95, top-k=20 and seed 42. The intervals below include penalty adjustment and stochastic selection together. This control checks trace coverage, not sampling quality.

| Mode | Target select ms | Draft select ms | Next ready ms |
|---|---:|---:|---:|
| 0 R K0 | 0.14 | 0.00 | 43.23 |
| 0 R K4 | 0.23 | 0.36 | 79.19 |
| 0 C K0 | 0.14 | 0.00 | 43.63 |
| 0 C K4 | 0.23 | 0.37 | 79.73 |

### Host budget and trace perturbation

Token-ready ends at the verdict sync. Tail ends at a diagnostic fence after accepted-state commit and cursor advance. Dispatch is wall time outside waits and yields. Waits **overlap** GPU execution and cannot be reclaimed by simply deleting synchronization. Pace measures stream gaps across slice boundaries. The final two columns use total generate time divided by steps, including the initial K=4 step and, for tracing, event reads and serialization. Muse calls its eager step path even when the generic CLI graph preference is set. Timed traffic stays at 0 B H2D and 68 B D2H per Muse verdict.

| Cursor and mode | Token ready | Tail | Dispatch | Wait | Yield | Pace | Plain | Traced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 R K0 | 46.74 | 0.02 | 1.88 | 44.88 | 0 | 0.00 | 44.28 | 46.91 |
| 512 R K4 | 86.12 | 1.07 | 1.84 | 85.35 | 0 | 0.00 | 79.66 | 82.34 |
| 512 C K0 | 47.12 | 0.03 | 1.94 | 45.19 | 0.02 | 0.41 | 44.64 | 47.25 |
| 512 C K4 | 86.57 | 1.09 | 1.96 | 85.68 | 0.03 | 0.50 | 80.08 | 82.80 |
| 4096 R K0 | 60.20 | 0.02 | 1.89 | 58.32 | 0 | 0.00 | 57.44 | 60.37 |
| 4096 R K4 | 115.31 | 0.98 | 1.84 | 114.45 | 0 | 0.00 | 107.74 | 110.88 |
| 4096 C K0 | 60.45 | 0.03 | 2.05 | 58.40 | 0.02 | 0.44 | 57.84 | 60.61 |
| 4096 C K4 | 115.68 | 1.00 | 2.01 | 114.64 | 0.03 | 0.52 | 108.28 | 111.28 |
| 32768 R K0 | 105.65 | 0.02 | 1.91 | 103.75 | 0 | 0.00 | 103.05 | 105.83 |
| 32768 R K4 | 189.81 | 1.05 | 1.86 | 189.00 | 0 | 0.00 | 177.51 | 180.44 |
| 32768 C K0 | 106.15 | 0.03 | 2.05 | 104.11 | 0.02 | 0.47 | 103.52 | 106.29 |
| 32768 C K4 | 190.49 | 1.07 | 2.00 | 189.53 | 0.03 | 0.54 | 178.21 | 181.09 |
| 65536 R K0 | 157.87 | 0.03 | 1.91 | 155.99 | 0 | 0.00 | 155.53 | 158.11 |
| 65536 R K4 | 275.43 | 0.88 | 2.00 | 274.31 | 0 | 0.00 | 265.11 | 268.07 |
| 65536 C K0 | 158.40 | 0.03 | 2.15 | 156.26 | 0.03 | 0.48 | 155.88 | 158.58 |
| 65536 C K4 | 276.02 | 0.88 | 2.20 | 274.68 | 0.03 | 0.57 | 265.61 | 268.68 |

### Layer 0 projection medians in ms

Seven timed repetitions after warmup. Each cell is raw / coexist. Weights are the live Muse layer, input activations a fixed nonzero pattern. These isolated timings do not replace the in-step measurements above.

| M | 39,936 × 6,656 | 6,656 × 19,968 | 8,704 × 6,656 | 6,656 × 4,096 |
|---|---:|---:|---:|---:|
| 1 | 0.2529 / 0.2529 | 0.2055 / 0.2056 | 0.0875 / 0.0872 | 0.0508 / 0.0511 |
| 4 | 0.3256 / 0.3258 | 0.3619 / 0.3621 | 0.1044 / 0.1046 | 0.0595 / 0.0596 |
| 5 | 0.3394 / 0.3393 | 0.4092 / 0.4089 | 0.1500 / 0.1502 | 0.0621 / 0.0620 |
| 8 | 0.3931 / 0.3920 | 0.5446 / 0.5440 | 0.2084 / 0.2089 | 0.0698 / 0.0697 |
| 10 | 1.0791 / 1.0814 | 1.0215 / 1.0246 | 0.3774 / 0.3787 | 0.2184 / 0.2184 |
| 16 | 1.0827 / 1.0824 | 1.0220 / 1.0261 | 0.3784 / 0.3792 | 0.2189 / 0.2182 |

### Matched K sweep

Four paired system prompts, identical within pair, with prose or ATEM user suffixes padded to 448 total tokens. Each cell pools 256 emitted tokens across four prompts under coexist. The first step and truncation to 64 tokens count. The five K settings agree on all eight output digests. These prompts were chosen for timing. A policy would need a separate held-out set.

| Group | K | ms/step | Emitted/step | tok/s |
|---|---:|---:|---:|---:|
| prose | 0 | 44.49 | 1.00 | 22.48 |
| atem | 0 | 44.53 | 1.00 | 22.45 |
| prose | 3 | 78.06 | 2.72 | 34.89 |
| atem | 3 | 77.96 | 2.69 | 34.57 |
| prose | 4 | 84.22 | 3.08 | 36.62 |
| atem | 4 | 84.16 | 3.01 | 35.79 |
| prose | 7 | 102.14 | 3.56 | 34.81 |
| atem | 7 | 102.04 | 3.46 | 33.90 |
| prose | 15 | 215.54 | 3.71 | 17.21 |
| atem | 15 | 215.68 | 4.00 | 18.55 |

## Vision and first-token latency

[Stage and transport receipt](receipts/a2/multimodal-stage-trace.json) · One uncached HTTP turn per cell on a loaded daemon, deterministic lighthouse PNG, eight-token cap. Widths denote 384×384, 1024×768 and 1920×1072. Offload runs vision on GTX 1070 FE and the trunk on RX 6900 XT. Same runs both on Radeon. Qwen uses 27-layer QWEN_MROPE_VIT with K=6 and Muse uses 50-layer PE_VIT with K=4. The supplemental Qwen CLI check exercises `vision-eval mm-generate`.

All times are ms. TTFT runs from server processing start through the first verified batch. Decode includes that first batch and response handling, so do not add it to TTFT. Wall excludes client transport. Transfer counts BF16 D2H and H2D and, when offloaded, both RGB and BF16 pipe payloads. Pipe waits for the worker's computation are excluded. Trunk excludes the BF16 upload interval. The trace is opt-in and does not change the state or tap wire format.

| Model, placement, width | Rows | Image + resize | Encode | Bytes | Transfer | Trunk | TTFT | Decode | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9B same 384 | 576 | 3.79 | 189.38 | 2359296 | 0.40 | 175.48 | 393.69 | 48.98 | 418.38 |
| 9B same 1024 | 3072 | 21.08 | 1513.26 | 12582912 | 1.02 | 471.79 | 2032.92 | 49.50 | 2057.86 |
| 9B same 1920 | 8160 | 59.68 | 9429.20 | 33423360 | 2.71 | 1166.31 | 10683.18 | 49.58 | 10707.96 |
| 9B offload 384 | 576 | 6.90 | 504.96 | 3981312 | 2.69 | 175.89 | 718.19 | 48.72 | 742.44 |
| 9B offload 1024 | 3072 | 37.10 | 4257.38 | 21233664 | 13.22 | 471.23 | 4809.42 | 50.54 | 4834.53 |
| 9B offload 1920 | 8160 | 101.92 | 28414.52 | 56309760 | 32.48 | 1165.78 | 29743.19 | 50.00 | 29767.86 |
| Muse same 384 | 784 | 1.38 | 591.41 | 5218304 | 0.73 | 1151.62 | 1789.33 | 206.14 | 1951.68 |
| Muse same 1024 | 3996 | 8.38 | 3562.64 | 26597376 | 2.60 | 4146.88 | 7770.46 | 236.00 | 7957.52 |
| Muse same 1920 | 10488 | 23.69 | 17758.23 | 69808128 | 6.57 | 13464.94 | 31311.48 | 277.95 | 31533.00 |
| Muse offload 384 | 784 | 1.90 | 1705.01 | 8269824 | 5.83 | 2299.68 | 4060.96 | 207.03 | 4223.93 |
| Muse offload 1024 | 3996 | 10.32 | 10480.86 | 42255360 | 28.61 | 10498.68 | 21070.78 | 236.92 | 21258.66 |
| Muse offload 1920 | 10488 | 31.07 | 51334.21 | 110886912 | 75.04 | 30694.07 | 82194.85 | 279.17 | 82417.22 |

### Encoder work

KV projection is a subset of projection. KV rows count actual rows projected across layers, including replays. Other includes patch work, normalization, host overhead and gaps. The last column is a percentage.

| Model, placement, width | Chunk | KV tile | KV rows | Projection | Of which KV | Attention | Merger | Other | Encode / TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9B same 384 | 576 | 576 | 15552 | 105.02 | 21.09 | 26.23 | 5.96 | 52.17 | 48.10 |
| 9B same 1024 | 1024 | 3072 | 82944 | 483.33 | 98.11 | 739.06 | 18.37 | 272.50 | 74.44 |
| 9B same 1920 | 1024 | 1344 | 1643328 | 3336.70 | 2312.45 | 5212.11 | 48.45 | 831.95 | 88.26 |
| 9B offload 384 | 576 | 576 | 15552 | 332.29 | 67.41 | 87.77 | 12.32 | 72.58 | 70.31 |
| 9B offload 1024 | 1024 | 3072 | 82944 | 1389.18 | 281.50 | 2525.74 | 41.33 | 301.12 | 88.52 |
| 9B offload 1920 | 1024 | 1344 | 1643328 | 9045.49 | 6091.21 | 17995.30 | 112.76 | 1260.97 | 95.53 |
| Muse same 384 | 784 | 784 | 39200 | 433.54 | 58.34 | 121.10 | 10.40 | 26.37 | 33.05 |
| Muse same 1024 | 1024 | 3996 | 199800 | 2082.69 | 279.96 | 1212.30 | 42.54 | 225.11 | 45.85 |
| Muse same 1920 | 1024 | 2048 | 2117480 | 9822.28 | 3812.48 | 6772.66 | 188.36 | 974.93 | 56.71 |
| Muse offload 384 | 784 | 784 | 39200 | 1156.19 | 150.55 | 401.70 | 24.85 | 122.27 | 41.99 |
| Muse offload 1024 | 1024 | 3996 | 199800 | 5830.33 | 750.39 | 4057.12 | 93.85 | 499.56 | 49.74 |
| Muse offload 1920 | 1024 | 2048 | 2117480 | 27029.89 | 10001.91 | 21718.27 | 334.73 | 2251.31 | 62.45 |

## What the measurements support

**The long-context cost is global attention.** At K=4 under coexist the global intervals grow from 1.82 ms at 512 to 85.88 ms at 32K and 171.29 ms at 64K. The 39 sliding-window layers stay near 17.3 ms after 4K. At K=0 the 13 global layers alone take 104.51 ms at 64K. The current M≤16 kernel uses a separate workgroup per token, head group and split, with block barriers in the key loop. The first experiment should isolate barrier cost from row reuse. At 32K a 15–30% global-stage saving would recover 12.88–25.76 ms per K=4 step.

**Short-context cost differs.** At 512 the draft tile costs 15.11 ms. Its 16 active rows use a 64-row projection tile. The nearly flat M=10 and M=16 projection medians support testing a narrow tile, but 48 inactive rows do not imply a fourfold speedup. K=4 wins both small strata. K=15 hits the M=16 target projection path, and fewer steps do not compensate for slower steps on these prompts. The observed pacing intervals under 0.6 ms at K=4 leave little budget for sync coalescing. Leave adaptive K and scheduling policy unchanged pending a held-out benefit.

**The [historical 50.23 s](../v0.8/receipts/release/live-llama-swap-smoke.json) was vision wall time.** This resolution-matched run measures 51.42 s, with 27.03 s in projection and 21.72 s in attention. There were 2,117,480 projected KV rows versus 524,400 for one pass through 50 layers (4.04×). Projection includes 10.00 s of KV work. The excess row count is a replay indicator, not a direct time saving. Even eliminating every measured transfer would save at most 75.0 ms here. Trunk prefill independently took 30.69 s. The image content, engine version and client differ from the historical run. These timings explain the cost class without claiming a byte-identical replay.

The same Radeon placement reduced Muse's widescreen TTFT from 82.19 s to 31.31 s in these single turns. The trunk also measured 13.46 s locally versus 30.69 s with offload on the same Radeon trunk. The runs were taken in separate desktop windows with one request per cell. Do not attribute the full TTFT difference to encoder placement. Repeat in interleaved order before changing the default. Offload remains useful where co-residency is unsafe.

The three same-GPU Muse requests returned HTTP 200 with no prefix reuse. The run started at 38°C with 15,134.27 MiB free, peaked at 77°C, retained at least 861.95 MiB free and released both arenas (14,709,604,352 bytes total). All six pairs of response-choice hashes match across placements. These short, eight-token completions check serving and latency, not semantic fidelity.

## Ranked Phase B experiments

Rank reflects critical-path leverage and ability to isolate the change. Savings are arithmetic scenarios on measured components, not implemented speedups, confidence bounds or additive promises. The vision rows use Pascal offload. The decoder rows use Radeon coexist.

| Rank | Target | Baseline ms | Assumed reduction | Projected saving | Unit |
|---|---:|---:|---:|---:|---:|
| 1 | Global NoPE at 64K, K=4 | 171.29 | 15–30% | 25.69–51.39 | ms/step |
| 2 | PE_VIT projections at 1920 × 1072, offload | 27029.89 | 10–20% | 2702.99–5405.98 | ms TTFT |
| 3 | PE_VIT attention at 1920 × 1072, offload | 21718.27 | 10–20% | 2171.83–4343.65 | ms TTFT |
| 4 | DFlash M=16 projections, K=4 at 64K | 15.13 | 25–40% | 3.78–6.05 | ms/step |

1. **Global NoPE at 64K, K=4** — Prototype one Wave32 per query head with four contiguous 32-wide dimension groups, reusing K/V across a small set of heads and query rows. Preserve each of the 16 split boundaries. Compare head grouping and M=5 reuse independently. Keep the current dispatch as fallback. Match the four ascending sub-sums, key order, portable exp, causal tail and final reduction. Require zero logit differences on A1 including wrap. Reject any K=0 or SWA regression.
2. **PE_VIT projections at 1920 × 1072, offload** — Amortize repeated weight dequantization across adjacent input chunks and retain the most reused projected KV rows in the existing vision workspace. Measure tile hits before changing loop order. Keep attention traversal unchanged. Preserve K accumulation and active-tile order, exact BF16 embeddings, window masks, resolution limits and zero arena growth. Check Qwen and Muse across both placements.
3. **PE_VIT attention at 1920 × 1072, offload** — Profile the existing 32-query by 16-key kernel, then parallelize independent online softmax rows and vectorize shared-memory reads. Keep the current dot, max and denominator reduction order per row. Require bitwise BF16 outputs, window and edge-mask tests, the 12 image cells and unchanged zero-spill resource audit.
4. **DFlash M=16 projections, K=4 at 64K** — Evaluate a 16-active-row Wave32 projection variant for the five draft layers. Retain the frozen prefill path for other batches. Benchmark M=10 and M=16 separately. Keep each block dot and FP32 accumulation order, check projection bits and draft IDs, greedy equivalence, stochastic replay and rollback. Do not alter the draft head or K policy.

For each experiment, compare paired uninstrumented runs on held-out inputs, alternate order, report variance and telemetry, and retain the old path if wall time fails to improve. Repeat the ten-target audit, A1, non-regression and static-arena checks. No cross-engine GGUF campaign is part of this gate.

## Qualification

- Runtime commit `fc95f6149e4f`, source tree `642709c47ebc9b0dd083ca61b67707bd2d6e160b`. Native runner digests, the frozen baseline, per-receipt hashes and test log digest are bound in [gate-v8.2-a.json](gate-v8.2-a.json). Hardware used the native builds. Portability was checked on separate Jammy builds from the same sources.
- [20 Jammy ELFs](receipts/a3/jammy.json) across five CUDA and five Wave32 targets passed. Per architecture, runner / primitives counts are 359 / 226 CUDA and 531 / 398 HIP. Zero spills, unmasked CUDA warp ops, forbidden dependencies or build-host search paths. Maximum GLIBC 2.34 and GLIBCXX 3.4.30. Builds use CUDA `--fmad=false` and HIP `-ffp-contract=off`.
- Compiler warnings were errors in the LTS build. The CUDA legacy-target deprecation was disabled there and NVCC diagnostic 550 scoped to vendor stb. HIP's linker still issued 11 occupancy advisories per architecture on the existing 64-row prefill family (7 waves versus a request for 8). They are distinct from compiler warnings and spill findings. The native CUDA toolchain also emitted its legacy-target deprecation notice.
- Both ASan/UBSan deterministic regression suites passed and the server and image fuzzers each ran 250,000 iterations. All 11 Rust release tests passed. All [14 artifact SHA-256 values](receipts/a3/artifacts.json) were checked locally against the unchanged manifest.
- Across 23 distinct guarded launches the highest observed runner RssAnon was 1189.43 MiB. The guard uses a 32 GiB scope with no swap, samples at approximately 50 ms, pauses the Radeon job at 94°C until 78°C and aborts at 100°C. The −50 mV setting was unchanged. Peak junction was 93°C, with 0 forced pauses and a minimum of 861.95 MiB free on the board. The service was healthy with zero models and zero GPU VRAM before and after every run.
- Muse text allocated and freed one 13,522,272,256-byte arena. Vision added 1,187,332,096 bytes on Muse and 492,916,736 on Qwen9B. Combined allocation/free counts were 2/2 for same GPU and 1/1 per process for offload. Diagnostic host snapshots and timing events are outside the model arenas. They do not change the image layout. See the JSON for sample counts, clocks, Radeon board power and initial headroom. Sub-sample projection timings use the nearest device poll.

### Replay notes

Use [the guarded launcher](../../compiler/v8/run_guarded.sh) with `--device navi21 tools.v82.exec_guarded python3 -u -m` followed by the driver and arguments below. Use `pascal` for the 2B HTTP run. Run only one driver at a time. Set `PDX_MODEL_ROOT` and `PDX_BUILD` if the local model and native runner directories use different layouts.

1. `tools.v82.a1_http` takes `baseline`, `muse-glimmer-30b`, `2b`, `9b` or `35b-a3b`. The baseline requires the pinned v0.8.1 installation. Run `tools.v82.a1 isolate` and `tools.v82.a1 parity --depth N` for 75 and 2047.
2. `tools.v82.decoder` takes `controls`, `nested` and `sweep`. The nested run supplies the last 20 A1 cases. The sweep requires the pinned internal Muse panel. No raw panel text is exported. Generate receipts via `python3 -m tools.v82.a1_receipts` and `python3 -m tools.v82.decoder summary`.
3. `tools.v82.multimodal` takes each combination of `9b` or `muse-glimmer-30b` and `same` or `offload`, then `cli` after the 9B same run. Use `python3 -m tools.v82.multimodal summary` to cross-check the image and token counts.
4. Build the offline release images with the existing release toolchain, then run `bash tools/v82/jammy.sh` with a clean output directory and `python3 -m tools.v82.audit`. Run the two scripts under `tests/fuzz` with `FUZZ_RUNS=250000` and `cargo test --locked --offline --release` under `ui`. Retain the concatenated host log under `build/v0.8.2/host-checks.log`.
5. `python3 -m tools.v82.gate` checks this capture against the original local builds and log. New measurements and nondeterministic fuzzer logs require fresh digests.

**Stop here.** Await orchestrator approval for Phase B.
