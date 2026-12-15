# EmbeddingGemma 2 · V7E-P3 serving qualification

**V7E-P2 and V7E-P3 approved for v0.7.0. All 63 serving checks passed.**
The service, probe and UI are integrated on
`codex/v7e-embeddinggemma2`. The tree already includes the Wayland branch
at `02d2c2a6332c`, including `d433b36`. The [gate](receipts/p3/gate.json)
pins all five evidence files and the P2 gate. The [release notes](../results.md)
cover the unified Wayland client and model distribution.

## What changed

The [P2 native encoder](p2-results.md) at `19dc76bbfb21` passed all eleven
checks. It used the [P1R image](p1-results.md) without another training
or evaluation pass over the benchmark. The native retrieval panel
produced 16,384 identical vectors across the two boards. The 768d nDCG@10
absolute change was 0.00001978, with zero flips on 1,956 high-margin pairs.
The paired P2 indexing comparisons were 3.57× on Pascal and 1.72× on RDNA2
against the fastest eligible GGUF at 768d. Those results include thermal
pacing and use the P2 test adapter. They do not estimate production HTTP
throughput.

The worker recognizes the pinned encoder descriptor and tokenizer, exposes
`GET /health`, `GET /v1/models` and `POST /v1/embeddings` on loopback, and
keeps the decoder API separate. The [model card](bundle/README.md)
includes startup, prompt roles and paired indexing/query examples.
Requests support raw strings, integer IDs and ordered arrays, up to 32
items and 8,192 total tokens. An oversized batch is rejected without
truncation. Outputs are L2 normalized after slicing to 768, 512, 256
or 128 dimensions. Float JSON and base64 little-endian FP32 round-trip
to the same values.

| Measured on the serving worker | GTX 1070 FE | RX 6900 XT |
|---|---:|---:|
| Valid requests, direct and allocation-instrumented | 50 + 50 | 50 + 50 |
| Negative cases per run | 23 | 23 |
| Managed roles matched to explicit IDs | 6/6 | 6/6 |
| HTTP vs P2 bit-identical vectors | 172/172 | 172/172 |
| Largest packed batch | 32 × 256 | 32 × 256 |
| Worst reset to cancellation receipt, six attempts | 2.762 ms | 0.427 ms |
| Worst SIGTERM to process exit, API stress | 63.5 ms | 63.6 ms |
| Process VRAM, direct run | 454.00 MiB | 486.57 MiB |
| Anonymous RSS span, requests 5–50 | 0 B | 0 B |
| Process VRAM span, requests 5–50 | 0 B | 0 B |
| Process GTT span, requests 5–50 | Unavailable | 0 B |
| New application heap calls, requests 5–50 | 0 | 0 |

The [API evidence](receipts/p3/api-stress.json) checks one allocation
and one free of 360,681,472 bytes. The application heap counter covers
calls from the executable. Driver libraries are outside its scope.
Radeon had 18.06 MiB of process GTT at steady state. The gate measures
growth. NVML exposes dedicated memory only. Input traffic covers packed
IDs, offsets and shape. Output traffic is exactly four bytes per returned
component. Cancellation tests reset an active 8,192-token request after
50 ms, waited for a distinct aborted batch record, and checked the next
valid vector. A reset does not send an output vector.

For each of the four widths we compared 27 individual inputs up to
8,190 tokens and a packed 16-item batch of 8,166 tokens with the frozen
P2 vectors. Both GPUs returned identical FP32 bits for every component.
The separate 8,192-token stress case exercises the exact capacity limit.

## Desktop behavior and power

The [tap](receipts/p3/tap.json) carries batch size, token count, active
dimension, duration, rolling p95, vectors/s and estimated board J/vector.
It carries neither input text nor vector contents. Energy uses endpoint
power samples during a request and may include other board activity.
Use P2 integrated energy for comparative claims. Ctrl+I inverts batch
receipts. Encoder lanes have no chat composer or generation controls.

The first 30 Hz observer trial measured 0.493% overhead on Pascal and
1.652% on Radeon. The latter exceeded the 1% ceiling. The client now
drains all encoder events together every third 33 ms tick. Decoder
events and controls keep their prior cadence. The same ten alternating
ABBA/BAAB blocks then measured **0.505% on Pascal and −0.151% on Radeon**.
The negative difference is within timing variation.

Tests used the release Rust client and a private Wayland mock compositor.
HUD, workbench and combined modes received live events. Each board passed
20 detach cycles with identical outputs and zero buffer commits during
five idle seconds. The UI mapped zero GPU libraries and held zero GPU
file descriptors. The maximum UI anonymous RSS during the observer tests
was 11.10 MiB. The tests did not replace the running desktop UI.

The [idle and concurrency evidence](receipts/p3/idle-coexist.json) records
870,123 mJ over 180.027 unpolled seconds on Pascal, **4.833 W** at P8,
139/405 MHz, with **10/10** bit-identical wakes. The Radeon retained
the −50 mV setting, 100°C hard junction cutoff and 1,024 MiB free floor.
The production router remained active throughout measured runs.

### Concurrent serving with the UI attached

Each trial overlapped greedy chat capped at 32 tokens and repeated two-item embedding
requests on the same GPU. Rates include loopback transport. The isolated
columns run one task at a time while both workers are resident. The
concurrent columns are medians over three overlapping trials. These are
short, warmed smoke workloads with prefix reuse, distinct from P2 indexing.

| Pair | Isolated chat tok/s | Concurrent chat tok/s | Isolated vectors/s | Concurrent vectors/s |
|---|---:|---:|---:|---:|
| GTX 1070 FE + Qwen 2B | 155.80 | 81.70 | 288.82 | 168.41 |
| RX 6900 XT + Qwen 2B, supplementary | 351.95 | 350.88 | 366.51 | 321.28 |
| RX 6900 XT + Qwen4 35B, required | 156.53 | 154.05 | 370.39 | 271.90 |

All three pairs matched isolated outputs in every trial. Each worker's
measured VRAM and available GTT counters stayed flat. All six workers
released their arenas. The largest UI anonymous RSS with both workers
was 15.96 MiB. The Radeon 2B run provides additional coverage only.

The five-second admission window for Qwen4 35B plus the encoder showed
at least 14,993.38 MiB free, 104.38 MiB above the planned requirement
including the 160 MiB startup buffer. With both workers loaded the
minimum was **1,089.89 MiB free**, just 65.89 MiB above the hard floor.
Peak junction temperature was 65°C during this run. Recheck desktop
usage before admitting this pair. A change in other applications can
consume that margin.

An initial Pascal monitor treated a second
in-scope worker and a retiring CUDA context as competing leases. The
guard now recognizes only worker executables in the same guarded scope
and a previously identified process during exit. The entire Pascal pair
was rerun.

## Decoder regressions and packaging

The [decoder replay](receipts/p3/qwen-nonreg.json) compares greedy and
Hot K=6 on 32 prompts of 64 output tokens for each model and checks both
token digests against P2. Qwen3.5 2B and 9B matched on both boards.
Qwen3.5 27B and Qwen4 35B matched on Radeon. This covers 12,288 output
tokens per mode over six model and GPU pairs with zero differences.
All twelve scope rates were within the 2% regression limit. Scope wall
times include startup, admission and pacing, so they cannot establish
a decode speedup. The highest Radeon junction temperature during these
replays was 81°C.

All **162/162 forced rollbacks** matched across three positions and
nine acceptance counts per pair. The 2B checks include a ring wrap
starting at 65,532 on each GPU. Each process recorded one allocation
and one free. The first 35B run passed position 511 but the next worker
failed admission while the previous allocation still appeared in board
telemetry. The harness now waits up to 30 seconds for free VRAM before
starting the monitor and repeats its full admission check. The entire
35B rollback sweep passed on retry with the original limits.

Both [clean-room rehearsals](receipts/p3/cleanroom.json) copied 14 files
into fresh private directories, checked SHA-256, ran all five stages of
`paradox-probe 0.2.6`, verified internal and external ZIP checksums,
and cold-launched the worker from the staged files. The operator fixture
uses a synthetic P2 projection. The retrieval fixture contains a synthetic
query and two documents. All four widths selected the expected document,
with cosine above 0.99999 and norm error below 1e-5. The standalone
HTTP vectors matched direct execution exactly.

The kits had no forbidden dynamic dependencies or build-host search
paths. The local CUDA build contained compiler line tables with a home
path, so the private CUDA kit was rebuilt under a neutral temporary
source root. The two local runner audits counted 310 CUDA and 482 HIP
kernels with zero spills. These are **local ABI results**. The runners
require GLIBC 2.38 and GLIBCXX 3.4.32, and the Rust UI requires GLIBC
2.43. A portable LTS release needs a separate build and ABI check.

The [manifest](../../../manifests/models.json) pins the PDX, upstream
revision, tokenizer, role configuration and probe fixture. Its encoder
matrix lists only the two tested GPUs and uses the higher process VRAM
peak of the two API stress runs on each. Both private rehearsals were
repeated with this manifest. The four Qwen entries are unchanged.
Their version ranges retain each repository’s previous bounds. The
decoder replays above document the v0.7.0 tests independently.

The Rust release suite passed 10 tests, including the combined encoder
and decoder display and Wayland lifecycle checks. The Python probe and
ELF tests passed 6/6. The privacy scan covered all files under
`docs/v0.7/` and both V7E harness directories. No raw inputs, outputs
or private runtime paths are included in the P3 receipts.
