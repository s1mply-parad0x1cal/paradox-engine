# V9-P2 · Gemma 4 12B IT native runtime

The [P1R Tier 2 image](p1r-results.md) runs at 262,144 positions on the RX 6900 XT. Full-model measurements below use the local Wave32 executable `cead4ccd61de5c80fffc9729fea751719f0018fef279fc60663a8370e5c63615`. The GTX 1070 FE holds the synthetic attention and sampling fixtures. The 8 GiB card cannot hold the complete model.

## Numerical evidence

| Metric | Python P1R | Native gfx1030 |
|---|---:|---:|
| Mean KL against sealed BF16 teacher | 0.021966126 | 0.022064753 |
| Top-1 flips out of 16,384 | 517 | 520 |
| High-confidence flips out of 12,519 | 20 | 22 |

[Dense evaluation](receipts/p2/kl-parity.json) used all 262,144 post-softcap logits at every assistant position. The change in mean teacher KL was **+0.000098626 nats** against a 0.0005 absolute limit. Both scores clear 0.0250. The stretch goal of 0.0180 remains open.

The native trunk uses four norms per layer, GeGLU, a tied BF16 vocabulary matrix and a softcap of 30. Image and audio embeddings bypass text lookup and scaling. The 40 local layers attend over 1,024 positions. Each of eight global layers stores one 512-wide normalized Q8 value per position and derives the key with the learned gain and proportional RoPE. The four-layer assistant reads trunk KV and drafts over the entire vocabulary.

* [Radeon](receipts/p2/attention-gfx1030.json) and [Pascal](receipts/p2/attention-sm_61.json) each checked 200,704 synthetic attention outputs in nine cases. Maximum absolute error was 8.91e-7 or less against unsplit FP64 accumulation over the device Q8 KV. The fixtures include the last global position, two 1,120-row image spans, 30 rollback cases and 16 prefix checks.
* [Arena](receipts/p2/arena.json) contains 23 non-overlapping state and scratch slices matching the ledger. Text allocates and frees 10,566,828,032 bytes once. The sidecar adds 170,213,376 bytes in a separate allocation for 10,737,041,408 bytes combined. The draft probability buffer holds eight full rows. [Decoder](receipts/p2/decoder.json) checked 1,024 fence bytes in four scratch tails with zero corruption.
* All 27 forced verdicts at positions 31, 1,020 and 2,046 matched single-token replay. [Multi-turn tests](receipts/p2/turns.json) compared the histogram, cursor position, last hidden state and every live KV row before and after the next five outputs. Divergent suffixes of 1, 16, 17 and 88 rows restored at SWA wrap. Suffixes of 89, 129 and 1,024 rows took the cold path. A partly consumed K=8 verdict discarded two extra outputs. All eight cases matched cold replay exactly.
* [Greedy decoding](receipts/p2/greedy-40960.json) produced **zero differences across 64 × 640 tokens** with K=0 and K=4. Both streams hash to `92535ee479b00111da378ccdacb2def44f7b1bfc5e674e712f59b807bbf3887f`. The two arms took 40,960 and 10,264 steps respectively with coexistence enabled. Each step transferred 0 bytes H2D and 40 bytes D2H. Fixed-length generation continues beyond natural turn boundaries, so these acceptance counts do not predict interactive speed.
* Stochastic verification replayed K=8 at top-k 0, 64 and 300. Two seeded top-k 1 runs matched greedy with presence, frequency and repetition penalties. Independent [CUDA](receipts/p2/sampler-sm_61.json) and [HIP](receipts/p2/sampler-gfx1030.json) tests covered 262,144, 202,048 and 248,320 vocabulary sizes, tie order, four CDF tiles, physical remapping, rejection at every slot and the bonus draw.

An early replay on `824cb677…` was stopped cleanly to correct shared sampler synchronization and rank selection. The full replay above started over. Repeating the sealed run on the final binary reproduced the SHA-256 of the entire 16 GiB logit file (`6086fb4385859b94332deaf3b09403f81c70e92841ef4ecd9056020688a83bc8`).

## Encoder-free image and audio

[Device events](receipts/p2/mm-eval.json) measure normalization through projection, excluding CPU preprocessing and input upload. The slowest seven-run median was **5.5052 ms** for vision and **0.0836 ms** for audio. All twelve inputs reproduced preprocessed reference bytes. Minimum whole-fixture embedding cosine was 0.999999805. The two image shapes cover all five budgets. The WAV parser accepts mono 16 kHz PCM16 or IEEE float32. [ASan and UBSan](receipts/p2/audio-fuzz.json) ran 250,000 libFuzzer executions and 36 regression cases. LeakSanitizer was disabled.

[Splice evaluation](receipts/p2/mm-logits.json) measured one final row on each of ten image and two audio prompts. Replacing reference embeddings with native embeddings through the same native trunk changed no top-1 tokens and gave mean incremental KL **0.00185167**. Absolute BF16 teacher KL on those twelve rows was 0.057156 with reference embeddings and 0.060546 with native embeddings. These are separate from the 16,384-position text panel.

## Build coverage

The [Ubuntu 22.04 offline audit](receipts/p2/jammy.json) covers five CUDA and five HIP architectures, both runner and primitives on each. CUDA had 384 and 226 kernels respectively, HIP 557 and 398. All twenty binaries passed with zero spills, unmasked CUDA collectives, forbidden direct dependencies or host search paths. Maximum GLIBC was 2.34 and GLIBCXX 3.4.30. The ledger records 55 linker occupancy advisories. Hardware tests used locally built binaries. Packaged binary smoke checks belong to P3.

## Populated context and energy

**[Gate V9-P2 passed](receipts/p2/gate.json).** The table uses the last 512 prefill tokens and one tied head per depth, then 64 outputs per mode, with eight slots reserved for speculative overrun. Each cell reports **tokens/s and board joules/token** from the same wall interval, including thermal stops. These are single samples on repeated sealed-panel inputs, with coexistence and blocking HIP launches. They are unsuitable as estimates of unpaced production throughput.

| Context | pp512 | K=0 tg64 | K=4 tg64 |
|---|---:|---:|---:|
| 4K | 397.61 / 0.439 | 18.92 / 7.141 | 30.32 / 5.087 |
| 32K | 141.67 / 1.136 | 18.14 / 7.992 | 59.75 / 2.920 |
| 128K | 41.43 / 3.609 | 15.91 / 10.193 | 20.74 / 8.006 |
| 256K | 20.07 / 7.193 | 13.48 / 13.397 | 10.12 / 14.240 |

K=4 matched greedy at every depth. At 256K it took 19 steps and more energy than K=0. The K=4 window averaged 1,237 MHz versus 2,467 MHz for greedy. Prefix content, acceptance and cooling affect these samples. Longer global attention scans are a performance risk. No speed threshold was specified.

**First use and steady state are separate.** The [continuous sweep](receipts/p2/depth-first-use.json) retains a failed extra cold-window VRAM check. Process VRAM rose 180 KiB in the first greedy call and 196 KiB in the first K=4 call. GTT spans were zero throughout. All subsequent depths were flat at 10,733,203,456 bytes of process VRAM. There was one application allocation and one free. The readings alone cannot identify a specific driver allocation.

[Fresh processes](receipts/p2/depth-replay.json) replayed the identical 4K prefix and root three times per mode. Initial VRAM spans were 0 and 204 KiB respectively. Both subsequent calls per mode showed zero VRAM and GTT spans and equal peaks within each process. All six token hashes matched the original. The table takes the first warm call per mode at 4K, with the original prefill and all later depths unchanged. The original cold 4K results were 18.925 / 7.189 and 29.715 / 5.144. Steady HTTP residency is a separate P3 test.

[Excluded runs](receipts/p2/exclusions.json) include two 100°C watchdog stops at prefixes 14,264 and 41,400. Both freed the arena and left the router healthy. The completed sweep used an 82°C soft pause, 61°C resume, 15 ms polling target and unchanged 100°C hard stop. It included 4,180 s of cooling over the entire fill and reached 96°C. Airflow, voltage and router configuration were left alone. Across 14 completed hardware runs the minimum board headroom was 3,491 MiB and peak worker RssAnon was 637,868 KiB. Guard receipts show an idle router before and after each run.

## Reproduction

Build the runner locally and run `bash tools/v9/jammy.sh` for the offline matrix. Use the guarded Radeon entry point in `tools/v9/native.py` for score, check, greedy and depth. Retain the first-use report even on a cold VRAM span and run `tools.v9.depth_replay` under the same guard. The other guarded drivers are `tools.v9.turns`, `tools.v9.gemma_mm`, `tools.v9.sampler_test` and `tools.v9.attention_test`. Run `python3 -m unittest discover -s tests/v9` and `python3 -m tools.v9.p2_gate` on the P2 checkout with the bound binaries and images present.
