# V9-P1R · Gemma 4 12B IT

**PASS on Tier 2 at 262,144 tokens.** The [gate](receipts/p1r/gate.json) binds the student, sidecar, compiler binaries, program sources, and successful and interrupted attempts. Mean KL was **0.021966126** against the 0.0250 limit. The 0.0180 stretch goal remains open. High-confidence flips were **20/12,519 (0.1598%)**, below 0.35%. No quality threshold changed.

## Blind confirmation

Each sealed comparison used the same 16,384 assistant positions, all 262,144 logits after softcapping, and FP64 forward KL reductions. Each domain contributed 4,096 positions. The 64 training and 16 validation traces were separate from that panel. [P0](receipts/p0/gate.json) recorded 24 overlap checks. The calibration corpus and wrappers did not change.

| Candidate | Mean KL | Top-1 flips | HC flips | Combined 256K arena, bytes |
|---|---:|---:|---:|---:|
| [Radeon Q4_K_M control](receipts/p0/gate.json) | 0.048140354 | 768 | 48 | — |
| [P1](receipts/p1/quality.json) | 0.034058565 | 642 | 36 | 9,852,305,408 |
| [Tier 1](receipts/p1r/A/quality.json) | 0.032912795 | 644 | 38 | 9,930,948,608 |
| [Tier 2](receipts/p1r/B/quality.json) | **0.021966126** | **517** | **20** | **10,737,041,408** |

Tier 2 reduced KL by 35.50% versus P1 and 54.37% versus Q4_K_M. The GGUF entry is the measured quality control. Its P0 throughput and residency have different context and execution conditions. Native PDX runtime comparisons belong to P2.

| Domain | P1 KL | Tier 1 KL | Tier 2 KL | Tier 2 flips | Tier 2 HC flips |
|---|---:|---:|---:|---:|---:|
| Prose | .057782 | .062513 | .040802 | 246 | 8/2,356 |
| Code | .055707 | .050154 | .035551 | 168 | 10/3,018 |
| Tools | .009602 | .007956 | .005840 | 49 | 2/3,616 |
| Reasoning | .013143 | .011028 | .005672 | 54 | 0/3,529 |

## Numerical floor and mechanism isolation

The [nine controls](receipts/p1r/ablation-floor.json) include every domain. Unquantized BF16 replay produced zero differing logits across 4,294,967,296 values. It reproduced the teacher's embedding scaling, four norms, scalar placement, nonlinearities, eager attention and proportional RoPE. The 48 trunk layers share no KV across layers. The four assistant layers all use trunk KV.

| Control | Mean KL | HC flips |
|---|---:|---:|
| Exact BF16 | 0 | 0 |
| Runtime FP32 math | .000889663 | 0 |
| FP32 with BF16 KV | .000905807 | 0 |
| P1 weights alone | .032664728 | 32 |
| FWHT-Q8 alone | .001243785 | 0 |
| GeGLU down input Q8 alone | .000954124 | 0 |
| Q8 KV alone | .001567693 | 0 |
| Global KV alone | .000939199 | 0 |
| Sliding KV alone | .001591303 | 0 |

The weights arm uses P1 codes and scales with upstream norms. The combined P1 score includes its fitted norms. These KL values are nonadditive. Even at a peak-to-RMS ratio of 2,212 for a down input, relative Q8 RMS error was 0.001929. Weights alone exceeded the gate and were the dominant arm in every domain. This and the [Tier 1 miss](receipts/p1r/A/decision.json) opened the conditional 10 GiB budget.

## Validation-only selection and training

The [ranking](receipts/p1r/sensitivity-ranking.json) measured 280 single-group BF16 restorations through the entire remaining student on all 16 validation traces. Each domain supplied four traces with 96 targets each. Baseline KL reproduced 0.058402320006280206. The solver priced exact aligned bytes and applied a noise-power heuristic to partial promotions. Restoring BF16 estimates opportunity. It cannot guarantee that re-encoding a group will improve KL.

Every solve used actual upstream student outputs and preceding packed projections inside each layer, FP64 Cholesky feedback in block energy order, and two 24+128 trellis passes or signed Q6. The new group captures address the previous within-layer BF16 approximation. One full-vocabulary gradient accumulated over 64 training traces, with checkpointed backward passes across all 48 layers. Each six-layer group was scored after FP16 scale and BF16 norm rounding. Only strict improvements survived. Validation scores had to match after reopening persisted bytes.

| Solve | Before fitting | After fitting | Retained layer groups |
|---|---:|---:|---|
| [Original rates](receipts/p1r/zero/stage4b.json) | .045545395 | .041038214 | 12–17, 42–47 |
| [Tier 1](receipts/p1r/A/stage4b.json) | .049272209 | .048311798 | 24–29, 42–47 |
| [Tier 2](receipts/p1r/B/stage4b.json) | .026459920 | .025655095 | 0–5, 12–17, 36–41 |

The original-rate remediation stayed validation-only. [Tier 1](receipts/p1r/A/plan.json) spent 78,643,200 bytes on 35 attention groups and scored worse on validation than the zero-byte rebuild. [Tier 2](receipts/p1r/B/plan.json) used the same frozen ranking, spending 884,736,000 bytes versus P0 across 141 groups, including 22 down and 24 paired gate/up groups. Global attention already had Q6. All packed rates remain 15, 16 or 24 with unchanged prologues and scale formats.

## Artifact and execution evidence

The [Tier 2 ledger](receipts/p1r/B/gemma4-12b-ledger.json) locks OPTION_P1R_B_AMENDED_10G_256K. Trunk density is 4.862386 bpw including scales. The text and multimodal arenas are 10,566,828,032 and 170,213,376 bytes, leaving 376,832 bytes under the 10 GiB target. This is a layout calculation pending native residency measurements.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Gemma-4-12B-it-idp-v2-v0.9.pdx | 8,969,617,408 | `4088714e20b617494ad31d9b758723fb37dd5b96d45f5d83de4db4d657a45190` |
| Gemma-4-12B-it-vision-v0.9.pdxv | 104,828,928 | `93b90119f8a21bef0c4881fb929b32743cdfa87747bf82089771e1325da91272` |

- [Audit](receipts/p1r/B/audit.json) and [sidecar](receipts/p1r/B/sidecar.json) checked 925 primary records, 11 sidecar records, 11,322,785,792 packed weights, 88,459,264 scales and 43,952 Q8 vectors with zero mismatches. [Fresh replay](receipts/p1r/B/replay.json) matched 52/52 layers at zero relative RMS.
- [Tied head](receipts/p1r/B/head.json) had zero table mismatches and 0.000215548 KL from the FP32 projection relative to BF16. Minimum cosine was 0.9999999999999998 across ten image and two audio fixtures. Mean incremental multimodal KL was zero.
- The [four-layer assistant](receipts/p1r/B/assistant.json) was re-encoded against the final student. Alignment rejected the extra optimizer step sequence because validation KL rose from .001649 to .002184. First-draft agreement was 1,208/1,536 (78.65%) at independent teacher-forced roots. Autoregressive acceptance, speculative parity and speed require P2.
- Guarded qualification recorded peak anonymous RSS of 7,191,240 KiB and 94°C peak junction. One interrupted attempt overlapped a live router load and has incomplete postflight telemetry. It contributed zero checkpoints. The operator authorized unloading that Qwen worker. All successful runs required a healthy idle router at entry and exit.
- [Excluded attempts](receipts/p1r/restart-review.json) include a corrupt host boundary, a transfer mismatch, the router interruption and a failed layer-29 recomputation. Failed diagnostic runs were repeated with resident hidden states. The final solves used checked transfers, including packed input and BF16 source reads, and 3,840 exact activation boundary checks each. A validation path which ignored trial scale ratios was corrected before accepting updates. The Tier 2 assistant retry restored the exact pre-alignment hash after a nonfinite score. The underlying cause of the transient copy failures remains unproven.

The [original P1 report](v9-p0-p1-orchestrator-report.md) records the earlier hold. P1R supersedes that decision. The P0 receipts remain frozen. P2 must independently verify native KL, memory, speculation, latency and ISA on the deployed paths.
