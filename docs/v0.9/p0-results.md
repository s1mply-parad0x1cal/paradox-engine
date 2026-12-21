# V9-P0 · Gemma 4 12B IT

[Gate V9-P0 passed](receipts/p0/gate.json) against internal v0.8.2.

## What the checkpoints require

The [upstream audit](receipts/p0/upstream.json) covers 677 tensors in the
[trunk](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d)
and 48 in the [assistant](https://huggingface.co/google/gemma-4-12B-it-assistant/tree/3b0b0a4a3b31b5556516329227fb55f275c23c9f).
Both Apache-2.0 pins postdate the trunk's PR 35 merge. Full LFS hashes,
sizes and header hashes are in [sources](receipts/p0/sources.json).

* The 48 layers have width 3,840 and a 15,360-wide tanh-GELU gated FFN.
  Each block uses four residual-path RMSNorms with direct multiplicative
  gain, two residual adds and a final layer scalar. No per-layer input or
  cross-layer cache sharing in the trunk. The tied 262,144-row table is
  scaled by sqrt(3840) on lookup (62 when cast to BF16). Soft embeddings
  replace those rows after scaling. The logit cap is 30.
* Five sliding layers (16 Q, 8 KV, 256 channels, 1,024 positions, base
  10,000) precede each global layer (16 Q, 1 KV, 512 channels, base
  1,000,000). Attention scale is one. Global RoPE rotates pairs (i, i+256)
  for i below 64. K and V share a projection. The unscaled RMS-normalized
  vector is V. K also needs learned gain and rotation.
* The pinned assistant class is `Gemma4UnifiedAssistantForCausalLM`.
  Its four 1,024-wide layers read target layers 46, 46, 46 and 47 (zero
  based). Concatenate target embedding then hidden state at a fixed root
  position. The assistant has its own tied output table, no logit cap,
  and projects recurrent output to width 3,840. Use the trunk tokenizer.
  Vocabulary IDs agree but BPE merges differ.
* The pinned template retains earlier tool reasoning with
  `preserve_thinking=true`. Its schema rendering omitted bounds, defaults
  and `anyOf` in the audit case. Preserving these in serving requires an
  explicit extension.

## Sealed reference

The [panel](receipts/p0/panel.json) has 64 independent sequences with
256 scored assistant positions each. Each of prose, code, tool calls and
reasoning has 16 sequences. The other 80 sequences supply 6,144 training
and 1,536 validation targets. All 24 pairwise content, source and wrapper
checks are empty. The upstream wire grammar is necessarily shared.
Counting it gives 40, 30 and 42 shared eight-token sequences respectively
for sealed/train, sealed/validation and train/validation. The disjointness
claim applies to application payloads, including tool schemas, before
chat serialization. These are controlled tests, not estimates of general
benchmark performance.

[Transformers 5.27.1](receipts/p0/teacher.json) runs the conditional
forward through the embedding splice and mask creation, then streams the
actual decoder layers with eager attention. The dense file stores all
262,144 post-softcap BF16 scores widened to FP32, in row order, for
each target t using logits at t−1. Calibration outputs stay separate.
The 12 multimodal fixtures store embedding vectors and final prompt
logits for the next token.

The two image inputs are the UI/OCR panel and its square crop at budgets
70, 140, 280, 560 and 1,120. Bicubic RGB / 255 goes through 16×16 patches
merged 3×3, internal normalization, projection and factorized X/Y lookup.
The actual token count follows the aspect ratio. Use the upstream eager
mask for same-image attention, including global layers. The compileable
cache helper takes a different path. The two ALSA voice clips are
converted to 16 kHz mono signed PCM and right-padded for 640-sample
frames, with a 750-frame limit.

## llama.cpp controls

The pinned build is `09f5f6d6e1efb2f63ffedbcd915f3936a90117d1`.
All arms use a 2,048-token context, Q8_0 KV and flash attention. All
49 layers offload. The standard input lookup remains on CPU.
Radeon uses batch and microbatch 512, Pascal 128. Timings use the first
eligible 512-token prefix, then 128 greedy steps, with one warmup and
three measured passes. Every arm checks repeat token equality. Energy is
integrated board power over synchronized intervals without idle subtraction.
The compact table reports medians and the higher sampled process VRAM of
the benchmark and scoring runs. Scores use FP64 full-vocabulary reductions.

| GPU | GGUF | pp512 tok/s | tg128 tok/s | pp J/tok | tg J/tok | Peak MiB | Mean KL | Flips | HC flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gfx1030 | Unsloth Q4_K_M | 1148.79 | 47.10 | 0.231 | 4.386 | 7851.1 | 0.048140 | 768 | 48 |
| gfx1030 | Bartowski IQ3_M | 1379.15 | 52.69 | 0.195 | 4.065 | 6752.5 | 0.149950 | 1402 | 229 |
| gfx1030 | Google QAT Q4_0 | 1528.89 | 47.99 | 0.171 | 3.791 | 7710.9 | 0.069563 | 973 | 92 |
| sm_61 | Unsloth Q4_K_M | 336.91 | 19.76 | 0.391 | 7.130 | 7404.0 | 0.048630 | 760 | 54 |
| sm_61 | Bartowski IQ3_M | 338.74 | 17.03 | 0.392 | 8.123 | 6306.0 | 0.148496 | 1388 | 227 |
| sm_61 | Google QAT Q4_0 | 436.08 | 21.50 | 0.305 | 6.381 | 7264.0 | 0.069801 | 985 | 92 |

Flips use all 16,384 positions. The high-confidence (HC) denominator is
12,519 positions with teacher probability above 0.90. All 786,432 token
ID comparisons matched. The short prefill windows contain as few as six
board-power polls, so the energy figures are estimates. The 13 guarded
runs all started and ended with the router healthy and idle. Radeon
junction peaked at 99°C during scoring. Timing windows had no thermal
pauses. These are separate experiments from the quality runs.

## Static memory decision

The [ledger](receipts/p0/gemma4-12b-ledger.json) prices 10,899,947,520
trunk matrix weights separately from the head, norms and assistant. The
primary profile uses 4.213035 bits per trunk weight including scales,
with Q6 global projections, extra precision on later output and down
projections, BF16 tied input/output and Q6 assistant matrices. The text
file is 8,084,881,408 bytes. The approved 101 MiB sidecar ceiling covers
104,759,808 BF16 payload bytes and 69,120 bytes of metadata and padding.
The 104,828,928-byte file needs 170,213,376 bytes at runtime including
scratch. Parent binding uses the final text SHA-256.

| Primary context | Text arena B | Including sidecar B | Combined GiB |
|---|---:|---:|---:|
| 65,536 | 8,826,454,016 | 8,996,667,392 | 8.378799 |
| 131,072 | 9,111,666,688 | 9,281,880,064 | 8.644424 |
| 262,144 | 9,682,092,032 | 9,852,305,408 | 9.175674 |

The 170 MiB committed sliding rings are fixed. The eight global rings add
4,352 bytes/token by storing V once and reconstructing K. Tentative rows,
the full image span and verifier scratch are budgeted separately. The
256K primary configuration leaves 76.11 MiB under 9.25 GiB. At 64K the
primary text arena alone exceeds 8 GiB by 225.56 MiB. An alternative
Q6-head layout totals 7,921,254,400 bytes including the sidecar at 64K.
That is a sizing study only. No PDX quality, physical residency or
throughput claim follows from either ledger.

## Reproduction

Use the pinned local Python stack in the receipts. Run
`python3 -m tools.v9.sources --fetch` for a new cache, or omit
`--fetch` to verify existing inputs. Regenerate the panel using the
environment in `tools/v9/panel.py`. Run the upstream and ledger modules
with `--check`. Build the baseline scorer with
`bash tools/v9/build_gguf.sh` against the matching llama.cpp checkout
and libraries. Keep the Transformers and torchvision installations in
the isolated cache paths in `tools/v9/measure.py`.

```sh
bash compiler/v8/run_guarded.sh --device navi21 tools.v9.measure teacher
for device in navi21 pascal; do
  bash compiler/v8/run_guarded.sh --device "$device" tools.v9.measure bench
  bash compiler/v8/run_guarded.sh --device "$device" tools.v9.measure score
done
python3 -m tools.v9.p0_gate --check
```
