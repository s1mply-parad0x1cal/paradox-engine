# Paradox Engine v0.9.0 · Gemma 4 12B IT

This release adds a 262,144-position Gemma 4 decoder, the four-layer assistant, and an optional BF16 sidecar for images and speech. The full model was exercised on a 16 GiB RX 6900 XT. The 8 GiB GTX 1070 FE ran synthetic Gemma kernels and smaller resident models.

## Evidence through native qualification

* [V9-P0](p0-results.md) pins the upstream revisions, BF16 teacher, disjoint panel and controls. The initial compact candidate missed the KL gate. Its evidence remains separate from the release image.
* [V9-P1R](p1r-results.md) met the original quality thresholds at Tier 2. On 16,384 held-out positions, mean KL was 0.021966126 nats against a 0.0250 limit, with 517 changed top-1 predictions and 20 high-confidence flips out of 12,519. The 0.0180 stretch goal remains open.
* [V9-P2](p2-results.md) measured 0.022064753 nats in the native decoder, a shift of +0.000098626. Top-1 changed at 520 positions, with 22 high-confidence flips. Greedy K=0 and K=4 matched on 40,960 tokens. All 27 forced rollbacks passed.
* Text and media reserve 10,566,828,032 and 170,213,376 device bytes respectively. Their sum of 10,737,041,408 bytes leaves 376,832 bytes under 10 GiB before driver overhead. The 104,828,928-byte sidecar fits the revised 101 MiB file cap.

### Populated context on the Radeon

| Context | pp512 (tokens/s) | K=0 tg64 | K=4 tg64 |
|---|---:|---:|---:|
| 4K | 397.61 | 18.92 | 30.32 |
| 32K | 141.67 | 18.14 | 59.75 |
| 128K | 41.43 | 15.91 | 20.74 |
| 256K | 20.07 | 13.48 | 10.12 |

These [paced samples](receipts/p2/gate.json) include coexistence and thermal stops on repeated inputs. At 256K, K=0 won. The [native report](p2-results.md) records two stopped thermal trials and first-use VRAM changes of 180 and 196 KiB. The warmed repeat measurements and HTTP steady-state checks are separate observations.

## Serving and observability

The [CPU comparison](receipts/p3/chat-parity.json) matched 40 canonical template cases and 50 tokenization and decoding cases. Eight schema extensions and seven output-protocol cases cover constraints, historical reasoning and structured tool calls. Thinking defaults off. When enabled, the server reports reasoning separately. For Gemma, positive effort levels toggle thinking on. They do not set different token limits.

The [Jammy HTTP run](receipts/p3/http-jammy.json) used loopback, mixed modalities and all five image budgets. Ten seeds selected the correct tool and exact arguments from ten declarations, with zero runaway thought loops. Changed audio invalidated the cache. Reordering the same parts reused 115 tokens and preserved the greedy answer with K=0 versus K=4. Remote image URLs, an invalid budget and a malformed WAV returned 400. Both mid-stream disconnects left exactly one aborted turn each. The [UI checks](receipts/p3/ui.json) passed 14 tests with zero UI GPU descriptors and four standalone observer cleanup checks.

The first [development run](receipts/p3/http-initial.json) grew by 221,184 anonymous host bytes at request 12. It is excluded from passing evidence. The final implementation retains the bicubic resize scratch buffers in the media engine. This trades about 24 MiB of startup host memory for predictable reuse. [Twelve P2 fixtures replayed](receipts/p3/mm-eval.json) with identical FP32 output hashes.

| 50-request stress | [Local](receipts/p3/http.json) | [Ubuntu 22.04](receipts/p3/http-jammy.json) |
|---|---:|---:|
| JSON / SSE responses | 25 / 25 | 25 / 25 |
| VRAM / GTT span, bytes | 0 / 0 | 0 / 0 |
| Anonymous RSS span, bytes | 0 | 0 |
| H2D / D2H bytes per decode step | 0 / 40 | 0 / 40 |
| Arena allocations / frees | 2 / 2 | 2 / 2 |
| SIGTERM to harness return | 62.9 ms | 87.8 ms |

Steady memory covers requests 5 through 50 after warm-up. Host readings were taken after each response. Device readings also include intervening samples. Decode traffic excludes prompt and media uploads. The [model card](hf-bundle/README.md) gives the exact input formats and launch command.

## Private staging and clean packages

The private [model receipt](receipts/p3/staging.json) binds all 11 files to one commit, `f07055588e99585c0a54a3e7cfcb8e9de968c4da`. The six existing model rows changed only their engine ceilings. All 14 prior image and sidecar pins match v0.8.2.

The [build record](receipts/p3/packaged-validation.json) uses public staging source `3cfdda5d3a30de9b6433df5b2c659d7e54bb5862` with `SOURCE_DATE_EPOCH=1797860830`. The [build guide](../../tools/release/README.md) explains how to supply the four external evaluation panels. Compilation started in a clean export while the upload ran. Packaging used a fresh export with the final manifest. All 97 compiler inputs, 180 objects and 20 linked programs matched, so Make rebuilt zero objects.

The [ABI check](receipts/p3/packaged-abi.json) covered all 30 ELF copies across four archives. Maximum requirements were GLIBC 2.34 and GLIBCXX 3.4.30. No forbidden direct dependency or host search path was found. The [ISA audit](receipts/p3/packaged-isa.json) covered 384 runner kernels and 226 diagnostic kernels per CUDA target, and 557 and 398 per Wave32 target respectively. There were zero spills, unmasked warp collectives or compiler warnings. The HIP linker emitted 55 occupancy advisories.

| Archive | SHA-256 |
|---|---|
| `paradox-engine-v0.9.0-cuda.tar.gz` | `93dede42c8b3cec8968536f1a2fb50ad713541f2c4d000a9249db1e82a8dd606` |
| `paradox-engine-v0.9.0-rocm.tar.gz` | `8f68ccb94d33ba8b15473751eea2461a6d79259cdaf65c26602979e889f73efe` |
| `paradox-probe-v0.2.8-v0.9.0-cuda.tar.gz` | `89fe4f6157c47582cc2aaa30638d72355cad659e987fe9d795bae99d469bf7a3` |
| `paradox-probe-v0.2.8-v0.9.0-rocm.tar.gz` | `c6711353ca1a663c9921fa6425cff83113c0afc09a0b956fa120d8d0a15908fb` |

Both the [GTX 1070 FE](receipts/p3/cleanroom-sm_61.json) and [RX 6900 XT](receipts/p3/cleanroom-gfx1030.json) ran the extracted kits. Each passed 7/7 primitives and 17/17 stochastic checks. The [first full Radeon probe](receipts/p3/probe-excluded.json) was stopped by the workstation guard with a last recorded peak of 99°C. The triggering sample was not retained. The [retry](receipts/p3/probe-gfx1030.json) used blocking HIP launches and paused the child at 80°C until 61°C. It peaked at 87°C and passed all five stages including 27 rollbacks, K=0 versus K=4 replay, matching PCM16 and float32 WAV responses with an image, and ZIP privacy and checksum checks.

[Sanitizer runs](receipts/p3/sanitizers.json) completed 250,000 cases each for the server surface and image decoders under ASan and UBSan, with leak detection disabled. The [audio parser](receipts/p2/audio-fuzz.json) had its own 250,000-case run.

## Legacy model checks

One request per model compares the frozen Ubuntu executable against the installed v0.8.2 executable on the same device. For chat models the comparison covers the committed token IDs, finish reason and assistant message at T=0, K=0. The embedding check compares all 768 FP32 components. These are text regression smokes, separate from the historical full model qualification panels.

| Model | GPU | v0.8.2 comparison |
|---|---|---|
| [Qwen3.5 2B](receipts/p3/legacy-2b.json) | GTX 1070 FE | Matched 24 tokens and message |
| [Qwen3.5 9B](receipts/p3/legacy-9b.json) | GTX 1070 FE | Matched 24 tokens and message |
| [EmbeddingGemma 2](receipts/p3/legacy-embedding.json) | GTX 1070 FE | Matched 768 components |
| [Muse Glimmer 30B](receipts/p3/legacy-muse.json) | RX 6900 XT | Matched 24 tokens and message |
| [Qwen3.5 27B](receipts/p3/legacy-27b.json) | RX 6900 XT | Matched 24 tokens and message |
| [Qwen4 35B A3B](receipts/p3/legacy-35b.json) | RX 6900 XT | Matched 20 tokens and message |

All six comparisons passed. The tightest run left 780.8 MiB free on the board, above the 768 MiB workstation floor. Every text worker logged a single allocation and matching free.

## Live cutover

The [live router check](receipts/p3/router.json) verified 28 installed files, 28 rollback files and all 10 model bundle checksums. The configuration backup and v0.8.2 installation remain available. The new `gemma-4-12b-it-pdx` route shares the Radeon model group. All 15 previous routes remain configured, including `gemma-4-12b-it-stock`.

A streaming image, WAV and text request returned HTTP 200, identified the lighthouse and ended with the SSE completion marker. The router unloaded the worker in 161.4 ms. Its systemd journal did not include the worker's exit line. A separate read of the per-model log matched the single request (124 prompt and 11 completion tokens), zero H2D bytes and 120 D2H bytes over three steps. The worker reported two allocations totaling 10,737,041,408 bytes and two frees. The router returned to idle with zero GPU descriptors and 0 B VRAM.

The [V9-P3 gate](receipts/p3/gate.json) binds the local qualification to the exact release candidate binaries and model digests. Publication requires separate authorization.
