# Paradox Engine v0.9.2 qualification

Private staging for review. Public publication requires separate authorization.

## Gemma 4 12B IT

[Gate A](a1r4-results.md) passed 21/21 checks. Prefill uses four KV splits even for a single prompt row. Decode and verification retain the 128-split FP32 path. This keeps prefill chunk boundaries bit-exact. The 512-token prefill stage improved 1.922× at 64K and 1.779× at 128K against the scalar path, passing the 1.75× floor while falling short of 2.20×. At 4K the trailing-logit KL was 0.000497218 against a 0.0005 ceiling. The calibrated contract uses pre-quantization operator cosine and end-to-end KL. Final logit cosine remains diagnostic.

The [sealed 16,384-position panel](receipts/b/kl-parity.json) measured 0.02192205 nats and 21 high-confidence flips. [K4 and auto](receipts/b/greedy-40960.json) each reproduced 40,960/40,960 K0 tokens. These short prompts do not exercise every auto threshold. [Five cache terminations, 27 forced rollbacks and the 262,144-token vocabulary stochastic check](receipts/b/decoder.json) passed with no canary damage. Text uses one allocation. The context-sized arena saves 952, 816 and 544 MiB at 32K, 64K and 128K.

## Paired production replay

RX 6900 XT, 266 W, −50 mV, temporary 85% fan floor after interface replacement. [All 45 trials](receipts/b/scorecard.json) used a populated background, a final 512 tokens and 64 decode tokens. The [full scorecard](scorecard.md) includes the historical comparison, latency, energy, memory and server-only timers. Earlier v0.9.1-era diagnostics used different launch and pacing settings.

| Capacity | PDX PP / K0 / K4 / auto (tok/s) | llama.cpp Q4_K_M PP / K0 / K4 (tok/s) | Fastest PDX / GGUF 512+64 (s) |
|---|---|---|---|
| 32K | 539.09 / 32.37 / 85.13 / 67.37 | 644.90 / 41.56 / 98.61 | 1.701 / 1.442 |
| 64K | 354.05 / 30.54 / 60.53 / 59.59 | 478.09 / 34.19 / 70.76 | 2.504 / 1.974 |
| 128K | 186.38 / 27.43 / 42.61 / 48.87 | 316.19 / 25.86 / 37.08 | 4.058 / 3.336 |

PP uses the K0 cell. All modes agreed within each engine. At 32K the engines generated different continuations, which affects acceptance. At 128K PDX auto decoded 32% faster than GGUF K4 and used 4.60 vs 5.43 J/decode token. The longer prefill cost erased that advantage for this interaction. GGUF won total time and energy at every depth. Fixed K4 beat auto on this 32K sample. Prioritize long-prefix attention and evaluate acceptance-aware depth on more diverse held-out continuations before changing the frozen policy.

The first ten accepted cells used the original 45°C admission check. After repeated 46°C exclusions, the harness added a 44°C cooldown buffer before timing. All accepted cells satisfy the same ≤45°C external sample rule. The 100°C stop remained enabled. Peak junction was 82°C and the peak hotspot gap was 24°C. There were 18 sampled temperature-flag spans outside the measured windows and none inside. Timed GTT span was zero. [Thermal protocol](thermal-qualification.md) and [excluded pre-maintenance stops](receipts/b/thermal-stops.json).

## Binary and release checks

[Runtime tree and evidence index](receipts/b/gate.json). The local qualification runner is bound by SHA-256 to the native checks. Four [Ubuntu 22.04 kits](receipts/b/packaged-validation.json) came from clean public build commit `dec6ec557ee1fdfe394846c2626dcbdc7c8e58ee` with four externally verified panels. The [32 ELF copies](receipts/b/packaged-abi.json) meet GLIBC 2.34 and GLIBCXX 3.4.30. [Ten CUDA and Wave32 HIP targets](receipts/b/packaged-isa.json) passed with zero spills and zero unmasked CUDA warp operations. No model downloads changed.

Seven packaged model-family smoke comparisons matched v0.9.1. [Pascal](receipts/b/probe-sm_61.json) and [Radeon](receipts/b/probe-gfx1030.json) passed probe 0.2.8. [50 mixed requests](receipts/b/http.json) covered text, images, audio, Chat Completions and Responses. VRAM, GTT and RSS were flat from requests 5 to 50. Both arenas were freed. [750,000 sanitizer executions](receipts/b/fuzz.json) and [16 Workbench tests](receipts/b/ui.json) passed. The [installation receipt](receipts/b/install.json) records checksums and the preserved rollback.
