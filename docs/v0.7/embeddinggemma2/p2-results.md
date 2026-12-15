# EmbeddingGemma 2 · V7E-P2 native encoder

**V7E-P2 passed all 11 checks.** The [gate](receipts/p2/gate.json) records qualification against
the 175,042,560-byte P1R image approved at `38acfd3d06fd`. P0 and P1R remain
frozen. All performance measurements are specific to the physical device.

Both boards cleared all four performance floors and all four material-win
thresholds at 768d. The [paired measurements](#paired-performance) show
3.57× the best eligible indexing rate on GTX 1070 and 1.72× on RX 6900 XT.
The Radeon comparison includes the approved thermal pacing. This stage
qualifies the native encoder. The public API and UI remain subject to P3.

## Why the vectors differed

The [trace](receipts/p2/parity-trace.json) compares 1,085 activation taps
on a 13-token witness through all 24 layers. The first change occurs at
layer 0 input RMSNorm. P1R single and grouped FP32 lookup outputs after
multiplication by √512 agree exactly. Adding a single masked token to the
one-item batch leaves every tap unchanged. Repeating the unpadded input
32 times reproduces every tap of the original 32×14 group at the selected
slot. These controls isolate the effect of batch geometry.

The FP32 mean-square reduction uses four components per lane. Replaying it
with 64 lanes reproduces every single-input layer 0 RMSNorm value. With 32
lanes it reproduces every grouped value. Between them, 971 elements change
by at most 1.526×10⁻⁵. The initial native kernel also diverged from P1R
single at the same norm, with 308 changes up to 1.907×10⁻⁶. In both cases
the first Q8 change is one unit at offset 3,302 entering the layer 0
attention output projection. By the end, single and grouped P1R differ by
0.0120452 in L2.

P1R already uses FWHT-Q8. Its FP32 batch matrix multiply takes integer-valued
operands and yields exact 128-wide integer dots. Both paths use explicit
bidirectional attention, direct widened RMS weights, the original token
embedding for each PLE projection and the tanh approximation to GELU.
The new native path fixes the norm tree at 32 lanes, specifies the order
of FP32 fused multiply-adds in attention, and always starts the key range
inside the current document. Short local tiles use cyclic K traversal
based on document-local coordinates. A neighboring item cannot change
that order. Final projection precedes masked mean and MRL normalization.

The old host power calculation changed 25 of 128 local and 54 of 256
global RoPE frequencies. Both targets now use P1R's FP32 constants.
A reproducible scalar approximation also matches the reference device's
exp and tanh rounding. The generator
uses uniform scalar inputs only. It reproduces a 2,376,152-byte compressed
table of signed ULP intervals, including every FP32 input in the correction
ranges. This adds 5,778,140 startup H2D bytes and uses the second half of
the Q8 scratch tile. Wide projections therefore work in groups of at most
4,096 token rows. No model tensor or evaluation text enters that table.
All 1,085 native taps agree across the two GPUs. Native agrees with grouped
P1R through final RMSNorm, then differs by 2.44×10⁻⁷ in final-vector L2.

## Short-query graphs

The original graphs ran each small projection on as few as eight workgroups.
The short attention path also accumulated one output at a time. In a
100-request tuning pilot at 64 tokens, the original Radeon and GTX p95s
were 15.31 ms and 19.45 ms. Those pilots do not enter the paired result.

The 32, 64 and 128-token graphs now compute independent integer dots
for each 32 × 32 tile and 128-wide input block. A second kernel adds
the scaled partials in ascending block order. They occupy at most 4 MiB
of the existing FP32 workspace. A 16 × 16 attention tile restarts at
each document and uses its own local stagger and tail. The graphs have
989 nodes each. Longer inputs retain the direct tiled implementation.
The [audit](receipts/p2/compile-matrix.json) identifies the approved
image, host-only stop-handler revision and subsequent query build separately.

## Measured parity

The [operator tests](receipts/p2/operator-parity.json) cover 4, 8 and 16
K-blocks and 21 lengths from 1 to 513. On each device, 12,688,896 Q8 values,
99,132 scales, 3,172,224 sampled integer dots and all 5,767,680 projection
outputs agree exactly. The [build audit](receipts/p2/compile-matrix.json)
covers all five CUDA and five HIP targets. Only the GTX 1070 and RX 6900 XT
were physically tested.

The canonical oracle uses the frozen
Python Student, unpacked integer weights, ATen nonlinearities and a separate
one-output-per-thread FP32 matrix kernel. Across [27 inputs](receipts/p2/vector-parity.json)
of 10 to 8,190 tokens, the lowest Tier A cosine exceeded 0.999999999999
on each device. Every direct GPU pair was bit-identical, so the following
measurements apply to both devices. The stored-vector thresholds apply
to the same fixed 27 inputs.

| Width | Tier A max absolute error | Tier C min cosine | Tier C mean cosine |
|---:|---:|---:|---:|
| 768 | 4.71×10⁻⁷ | 0.99994324 | 0.99997681 |
| 512 | 5.58×10⁻⁷ | 0.99994670 | 0.99997752 |
| 256 | 5.91×10⁻⁷ | 0.99994950 | 0.99997961 |
| 128 | 6.10×10⁻⁷ | 0.99996639 | 0.99998587 |

[Batch isolation](receipts/p2/batch-isolation.json) passed on 1,132
cases per device, including 8,190+2 tokens, reordered inputs, replacement
neighbors, poisoned unused rows and fresh workers after an interrupted
request. All 6,334 compared rows per device matched the single-item
outputs byte for byte. Ten graph replays and ten direct replays agreed.

## Arena and thermal controls

The [traffic counters](receipts/p2/residency-dma.json) include one
360,681,472-byte arena and one free. Startup H2D is 180,822,236 bytes.
Each 108-request parity run added 331,568 bytes H2D and 179,712 bytes D2H.
The runtime checks every request against its token, offset and output
counts. Trace and projection diagnostics explicitly read intermediate
tensors and are excluded from serving traffic. The Radeon exposes
process GTT through DRM. NVML exposes dedicated process memory on Pascal
and has no corresponding GTT counter.

The initial 95°C guard stopped a request at a sampled 96°C. The revised
guard leaves the −50 mV setting intact and stops at 100°C junction.
Bulk inputs above 2,048 tokens check the sensor at bounded attention
sweeps, with up to 256 global or 1,024 local query rows. A reading of
93°C triggers cooldown to below 80°C. The interactive harness waits for
a junction reading under 85°C before dispatch. Injected SIGTERM during
a 4,096-token job yielded one allocation and one free on each GPU.

### Readback boundary

On the first full Radeon replay, process VRAM rose 12,288 B about 50 s
after load. Process GTT stayed at 18,935,808 B. A single allocation was
insufficient evidence for the independent zero-growth check.

Three synthetic sweeps varied batch size from 1 to 32 using the same
one-token input. With a single pageable read, the first increase occurred
at batch 22. At 768d the output grows from 64,512 to 67,584 B across this
boundary. Both DRM total and resident VRAM rose 12 KiB. The KFD process
VRAM reading and the DRM GTT reading were unchanged. That isolates the
readback transition without assuming a particular internal driver allocation.

HIP now issues at most two reads of up to 49,152 B each. The repeated
96-request experiment moved the same 4,866,048 output bytes. Process VRAM
and GTT were flat, and every vector matched the single-input result. Both
the original and corrected measurements are in the readback audit within
[residency-dma.json](receipts/p2/residency-dma.json). No CUDA read changed.

## Full retrieval and index reuse

The sealed panel covers 4,096 queries and 12,288 documents, 15,102,146
tokens total. The native encoder processes 2,001 ragged batches, restores
the sealed row order and returns 768d vectors. The evaluator takes the
first d coordinates and renormalizes before ranking. The separate 27-input
test above requests each width on the device. The 0.00025 absolute nDCG@10
bound applies to the 768d primary result. Shorter prefixes retain the
original 0.015 loss bound against the teacher.

| Width | Native nDCG@10 | Native − P1R | BF16 − native | High-margin flips |
|---:|---:|---:|---:|---:|
| 768 | 0.86773059 | −0.00001978 | +0.00093961 | 0 / 1,956 |
| 512 | 0.86483436 | −0.00032858 | +0.00151507 | 0 / 1,936 |
| 256 | 0.85333480 | −0.00016885 | −0.00059978 | 0 / 1,800 |
| 128 | 0.80614804 | −0.00020999 | −0.00038892 | 0 / 1,164 |

At 768d, mean and first-percentile corresponding cosines against the
teacher were 0.995478 and 0.987111. Against stored P1R, the full-panel
mean was 0.999977 and the minimum was 0.999570. The latter is below
the 27-input minimum required for that smaller suite. These two
populations are reported separately. The [retrieval receipt](receipts/p2/runtime-quality.json)
also includes every index pairing. CUDA and HIP each passed 15/15 native
checks. Each of the six ordered cross-index combinations among CUDA, HIP
and BF16 passed 11/11 checks.

All 12,582,912 FP32 coordinates matched bit for bit between the GTX 1070
and Radeon before and after the graph change. The original Radeon replay
also agrees. The NumPy files share SHA-256
`fef78cf35a51a107bb8e6d0d5cacea67e58a0efd55357a365053cc3faffd0c13`.
Each final process recorded one allocation and one release, 60,506,136 B
of request H2D after startup, and 50,331,648 B of output D2H.

| Final panel | Active samples | Cold process VRAM (B) | VRAM span (B) | Process GTT span (B) | Peak temperature |
|---|---:|---:|---:|---:|---|
| GTX 1070 | 38,724 | 476,053,504 | 0 | unavailable | 81°C GPU |
| RX 6900 XT | 37,087 | 510,210,048 | 0 | 0 | 89°C junction |

Each final panel replay shared the workstation with an untimed GGUF
eligibility pass on the other GPU. The Radeon yielded when the GTX
approached its thermal ceiling. These elapsed times include cooling
and are excluded from the paired comparison.

## Decoder shutdown and regression

The [Qwen 2B comparison](receipts/p2/qwen-regression.json) on Radeon
matched 32/32 prompts at 64 tokens each, greedy against Hot K=6. The
subsequent unpaced 9B greedy run reached the hard stop. The last four
junction readings were 83, 97, 99 and 101°C over 243 ms. The monitor
sent SIGTERM at the first reading at or above 100°C. Edge temperature
was 60°C, and board headroom exceeded 9,294 MiB throughout.

The [interruption record](receipts/p2/qwen-watchdog.json) preserves
the trace digest and idle check. The original decoder CLI installed its
cooperative SIGTERM handler only under `--coexist`. The unpaced process
exited with signal 15, with one 5,169,451,008-byte allocation and no
explicit free receipt. The subsequent check found no test worker, the
same idle production router, a 45°C Radeon junction at −50 mV and
the GTX at P8. Process exit alone cannot prove an explicit arena free.

The corrected CLI registers SIGTERM and SIGINT before allocation and uses
the server's stop flag. Checks at chunk and step boundaries unwind the
runtime and let the arena destructor run. With traffic reporting enabled
the harness checks for one successful free. It allows three seconds after
SIGTERM before escalating. The [build audit](receipts/p2/compile-matrix.json)
binds the original qualification hashes to the new binaries. All ten
embedded GPU sections matched byte for byte after the host changes.

The [exit tests](receipts/p2/qwen-exit-test.json) interrupted 9B after
its first completed row. SIGTERM with `--coexist` took 31 ms and SIGINT
without it took 264 ms. Both reported one allocation and one free. On the
first 27B attempt, free board VRAM briefly reached 1,022.57 MiB. The
1,024 MiB guard stopped the worker. It freed the 13,705,961,472-byte
arena and exited in 664 ms without escalation. This attempt provides
shutdown evidence only.

A second 27B attempt reached 1,017.28 MiB free and released in 31 ms.
After desktop memory fell, 27B greedy completed with a 99°C peak.
Hot K=6 reached the hard 100°C cutoff. SIGTERM released its arena in
63 ms. None of these interrupted attempts counts toward token parity.

The retry uses `--coexist --prefill-chunk 512`. On Radeon the gap between
slices is 5 ms for 2B and 9B and 20 ms for 27B and 35B. Loads start at
or below 65°C. Between prompts, a junction temperature above 88°C triggers
a wait until at most 70°C. These are correctness runs. The 1,024 MiB live
reserve, 100°C cutoff and −50 mV setting remain unchanged.

| Device | Decoder | Matched prompts | Peak °C greedy / Hot K=6 | Minimum board free MiB |
|---|---|---:|---:|---:|
| GTX 1070 | Qwen3.5-2B | 32/32 | 48 / 55 | 6,249.44 |
| GTX 1070 | Qwen3.5-9B | 32/32 | 73 / 75 | 2,937.44 |
| RX 6900 XT | Qwen3.5-2B | 32/32 | 63 / 65 | 12,801.59 |
| RX 6900 XT | Qwen3.5-9B | 32/32 | 89 / 91 | 9,598.16 |
| RX 6900 XT | Qwen3.5-27B | 32/32 | 82 / 81 | 1,328.01 |
| RX 6900 XT | Qwen4-35B-A3B | 32/32 | 65 / 66 | 1,467.96 |

The [final replay](receipts/p2/qwen-regression.json) matches 12,288
positions across six model and device pairs. Every 64-token sequence
matches between greedy and Hot K=6 and against the respective run before
short-query optimization. Each of the twelve final processes recorded
one allocation and one free. Temperatures are GPU on NVIDIA and junction
on AMD. The production router kept the same identity.

## Control eligibility

The full panel replaces the 512-vector P0 diagnostic for eligibility.
The harness rechecks each pinned server, library, GGUF, tokenizer length
and placement of all 25 layers, including the token table. Each control
embeds all 15,102,146 tokens. All four widths are scored against the
same teacher rankings and frozen high-margin IDs.

Radeon Q8_0 and Q4_K_M reached 100°C in separate long-document attempts.
The harness rejected both attempts. Q8_0 completed after colder starts.
For subsequent untimed Radeon eligibility runs, a test-only HIP helper
drains the launch queue every 12 kernel submissions and waits below 72°C
if the junction reaches 85°C. Graph capture is disabled in that server
process. The first 32 Q4_K_M batches reproduced the original outputs
exactly. Neither the production service nor the paired tests load this
helper. Rebuild it for the local test harness with

```sh
g++ -std=c++20 -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -fPIC -shared \
  compiler/v7e/p2_cooldown.cpp -ldl -L/opt/rocm/lib -lamdhip64 -o build/v7e/gguf-cooldown.so
```

All eight device/control pairs finished the full 16,384-input panel.
The table reports 768d results. Cosine and overlap are means against the
frozen teacher, with overlap measured on the top ten documents. Flips use
the same 1,956 high-margin queries. The GGUF BF16 rows are independent
executions of the pinned servers. Values are rounded to six decimals.

| GPU | GGUF | Cosine | Overlap | nDCG@10 | Recall@10 | Flips | Eligibility |
|---|---|---:|---:|---:|---:|---:|---|
| GTX 1070 | BF16 | 1.000000 | 0.999536 | 0.868645 | 0.918470 | 0 | Pass |
| GTX 1070 | Q4_0 | 0.983665 | 0.826758 | 0.863196 | 0.915129 | 0 | Excluded |
| GTX 1070 | Q4_K_M | 0.991683 | 0.866577 | 0.865653 | 0.917874 | 0 | Pass |
| GTX 1070 | Q8_0 | 0.999856 | 0.978296 | 0.868672 | 0.918838 | 0 | Pass |
| RX 6900 XT | BF16 | 0.999995 | 0.994629 | 0.868634 | 0.918551 | 0 | Pass |
| RX 6900 XT | Q4_0 | 0.983668 | 0.827783 | 0.862798 | 0.914846 | 0 | Excluded |
| RX 6900 XT | Q4_K_M | 0.991683 | 0.865991 | 0.865707 | 0.918496 | 0 | Pass |
| RX 6900 XT | Q8_0 | 0.999851 | 0.975903 | 0.868478 | 0.918561 | 0 | Pass |

Q4_0 fell below both the 0.990 mean cosine and 0.85 teacher-overlap
limits on each board. BF16, Q8_0 and Q4_K_M passed all 14 screening
checks on both. This screening covers the sealed retrieval panel.

The overnight pause interrupted GTX Q4_K_M and Radeon Q4_0. After the
workstation reboot the harness verified the new idle router and resumed
at batches 480 and 1,664 respectively. The panel, model and server pins
matched. The router identity check applies within each run. Each resumed
run recomputed any work after its last complete checkpoint.

## Paired performance

The [measurements](receipts/p2/paired-performance.json) compare against
the best eligible GGUF for **each metric**. All runs use one loopback
client and the same formatted texts. For this gate a test-only HTTP
adapter tokenizes the request, sends packed IDs to the native encoder
and returns float JSON. The measurements include that extra transport,
response serialization and client parsing. The production HTTP endpoint
has a separate P3 gate.

Each block rotates the controls around two native runs in mirrored order.
Five blocks give 1,000 measured 64-token queries per configuration and
10 sustained 16×512 indexing windows of at least 31 seconds each. Query
latency is the mean of paired window p95s. Indexing includes admission
waits. Gross energy integrates board power on the same clock. The net
estimate subtracts loaded-idle power. The 768d high-water mark includes
one 8,192-token document per window in addition to the primary cells.
Timing intervals use 10,000 paired block resamples, choosing the strongest
control afresh in each draw. Memory uses the observed maximum.

### GTX 1070

| 768d metric | PDX | Best GGUF | Control | PDX / control | Paired 95% interval |
|---|---:|---:|---|---:|---:|
| Query p95, ms | 9.979 | 13.393 | Q4_K_M | 0.745 | 0.736–0.754 |
| Index vectors/s | 19.755 | 5.530 | Q8_0 | 3.572 | 3.570–3.575 |
| Gross J/vector | 6.700 | 19.479 | Q8_0 | 0.344 | 0.343–0.345 |
| Process VRAM, MiB | 454.00 | 1,492.27 | Q4_K_M | 0.304 | Peak |

All four metrics cleared their material-win thresholds. The 390 native
indexing batches averaged 4.732 net J/vector. Q8_0 used 12.383 net
J/vector across 110 batches. The highest observed GPU temperature in
the primary comparison was 74°C.

| Width | Native p95, ms | Native vectors/s | Gross J/vector | Peak MiB |
|---:|---:|---:|---:|---:|
| 512 | 9.835 | 19.752 | 6.705 | 454 |
| 256 | 9.842 | 19.684 | 6.745 | 454 |
| 128 | 9.845 | 19.627 | 6.766 | 454 |

### RX 6900 XT

The 100°C watchdog interrupted the first BF16 comparison at the P0
68°C indexing admission limit. At 52°C one attempt completed indexing
but stopped on the long document. Another stopped during indexing.
The GGUF server logged cleanup on all three attempts. No measurement
from these blocks enters a ratio.

The approved retry keeps the −50 mV offset and 100°C cutoff. Both sides
wait for junction at or below 52°C before a full batch. After a sampled
peak of at least 95°C, wait at least three seconds from the last such
sample and require a full second at or below 44°C before the next full
batch. The long-document memory check always requires that cold start.
This changes the absolute indexing duty cycle relative to P0. The paired
comparison uses the same rule on all four configurations. Query timing
retains the P0 rule and has no injected sleep inside a request.

A production lease appeared during the fourth primary block. The
watchdog stopped the test at 44°C. After the service's single worker
was confirmed idle, the operator authorized its eviction. The service
released it without a restart. The entire block was repeated after the
router was idle. No router configuration or GPU setting changed.

| 768d metric | PDX | Best GGUF | Control | PDX / control | Paired 95% interval |
|---|---:|---:|---|---:|---:|
| Query p95, ms | 6.556 | 7.963 | Q8_0 | 0.823 | 0.792–0.876 |
| Index vectors/s | 33.765 | 19.624 | Q8_0 | 1.721 | 1.584–1.898 |
| Gross J/vector | 4.598 | 7.710 | Q8_0 | 0.596 | 0.567–0.638 |
| Process VRAM, MiB | 486.58 | 1,680.08 | Q4_K_M | 0.290 | Peak |

All four 768d metrics cleared their material-win thresholds. Across 660
native indexing batches, the mean net cost was 3.432 J/vector. Q8_0
used 5.878 net J/vector across 390 batches.

| Width | Native p95, ms | Native vectors/s | Gross J/vector | Peak MiB |
|---:|---:|---:|---:|---:|
| 512 | 6.241 | 35.292 | 4.404 | 486.58 |
| 256 | 6.253 | 35.011 | 4.429 | 486.58 |
| 128 | 6.189 | 35.477 | 4.409 | 486.58 |

Both GPUs also cleared the paired thresholds at every shorter width.
PDX returned the requested dimension. The pinned GGUF servers returned
768 floats, so the timed client sliced and renormalized their responses.
The shorter-width memory rows cover query and indexing only. Two attempts
at the first Radeon shorter-width block ended with signal 15 before
complete receipts. The sender was unknown. Both were discarded, and
all five blocks then completed with a maximum junction reading of 95°C.

### Did the cooldowns account for the lower Radeon hotspot?

The difference was visible **before the first 95°C cooldown**. During
the final 250 ms of the first 16×512 warm-up, the sampled PDX junction
peak ranged from 69 to 76°C across ten windows. The corresponding ranges
were 81–89°C for Q8_0, 83–89°C for Q4_K_M and 86–93°C for BF16. No
sample before or during those warm-ups reached 95°C.

| 768d path | Mean batch ms | Request-only vectors/s | Sustained vectors/s | Mean peak °C | Mean peak W | Mean W | 95°C waits |
|---|---:|---:|---:|---:|---:|---:|---:|
| PDX | 304 | 52.83 | 33.76 | 82.3 | 225.8 | 154.1 | 0 |
| Q8_0 | 542 | 29.51 | 19.62 | 94.4 | 266.6 | 150.6 | 8 |
| Q4_K_M | 560 | 28.57 | 18.35 | 94.6 | 266.6 | 147.9 | 9 |
| BF16 | 634 | 25.25 | 10.60 | 95.5 | 277.2 | 114.8 | 53 |

Peaks are means of the ten sampled indexing maxima per configuration.
Mean watts include admission waits. Wait counts cover the whole window,
including warm-ups and the long document. The native 93°C internal
guard also recorded zero waits. All paths still followed the 52°C
admission rule. Time outside each indexing request averaged 173 ms
for PDX and 283 ms for Q8_0. PDX completed more work per second and
spent less time idle, which explains how it could average slightly
more board watts while using less energy per vector.

The trace analysis supports shorter
bursts with lower sampled peak board power. It cannot isolate the effects
of weight format, packing, kernel scheduling or cooling hardware. These
are observations of the complete serving paths on this board. Sampling
at approximately 80 ms can miss brief peaks.
