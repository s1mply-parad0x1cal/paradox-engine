# Paradox Engine v0.9.4 qualification

[Canonical input and retrieval](a-results.md) · [Retrieval study](retrieval-study.md) · [Three-tier measurements](benchmarks.md) · [Client and wire contract](../harnesses.md#source-verified-retrieval)

**Both local qualification gates passed.** The [V9.4-A receipt](receipts/a/gate.json) covers canonical input and verified retrieval. The [V9.4-B receipt](receipts/b/gate.json) binds the measurements to the packaged runners, archived inputs and live installation. Remote CI is checked separately on the release commit and tag.

## What changed

For supplied records with explicit IDs, use `lookup` when the schema is known. It verifies the source and extracts fields on the host. Use `copy` to have Qwen3.5-9B select each record from a shared prefix. An exact source match is required before the host returns a field. Callers should inspect each status and handle omissions. The 122,880-token test measured **69/90** strict answers for production copy with 21 abstentions and zero unverified values, and **90/90** for deterministic lookup. These scores describe synthetic registers. Neither the parser nor the model checks whether a supplied record is true.

Ordinary requests do not opt into retrieval. Cached Qwen3.5-9B continuations replay the incomplete tile, preserving the cold arithmetic across irregular input fragments. This can add latency to a short follow-up. All 16 artifact pins and the shipping KV, recurrence and thinking defaults are unchanged.

## Regression and memory

| Test | Result |
| --- | --- |
| [16,384 positions](receipts/a/quality.json) | 0.0184284115 nats, ΔKL = 0 at default, 32K, 64K and 128K |
| [Greedy vs hot K=6](receipts/b/greedy-40960.json) | 0 differences in 40,960 tokens |
| [Stochastic verifier](receipts/b/stochastic-128k.json) | 128K, 0 corrupted canary bytes |
| [Chunk partitions](receipts/a/partitions.json) | 72/72 for both fragment patterns. Packaged HTTP cold and warm replays matched in 75/75 cases per GPU |
| Forced rollbacks | 162/162 bit-exact. Both cards passed 27 cases at each capacity, including accepted drafts 0–8 starting four tokens before ring wrap |
| Shipped models | 7/7 v0.9.3 output comparisons, 16/16 artifact hashes |
| [Retrieval fuzzing](receipts/a/host.json) and [general fuzzing](receipts/b/fuzz.json) | 250,000 plus 750,000 sanitizer runs |
| [Workbench](receipts/b/ui.json) | 16/16 tests including launcher and raster checks |
| [Pascal](receipts/b/probe-sm_61.json) and [Radeon](receipts/b/probe-gfx1030.json) | L4 on each card with probe v0.2.8. The L4 fixture uses a 32K arena at 4K depth |

The [GTX 1070 FE 128K replay](receipts/b/depth-sm_61-131072.json) used one 7,302,000,640-byte text arena and freed it on exit. It retained at least 972.9 MiB free, reached 78°C and showed zero steady VRAM growth. Both fragmented input orders reproduced the contiguous state and logits. All ten speculative settings matched the 64-token greedy control.

### Mixed HTTP stress

The RX 6900 XT ran **450/450 scored requests** in three processes. Each process ran 150 conditioning requests, idled for a fixed 300 seconds and served 150 measured requests without a restart. Each measured set contained 102 ordinary, 24 lookup and 24 copy requests, split evenly between Chat and Responses, with 75 streams. It included 36 image turns. Each process also rejected seven malformed requests, recovered from a mid-request disconnect and an explicit cancellation, and freed both allocations. These are short requests at the stated capacities. The populated-prefix checks are separate.

| Capacity | Text arena B | With vision B | RSS, VRAM, GTT span B | Junction peak °C | Teardown ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [32K](receipts/b/stress-32768.json) | 5,169,451,008 | 5,662,367,744 | 0, 0, 0 | 80 | 31.4 |
| [64K](receipts/b/stress-65536.json) | 5,875,675,136 | 6,368,591,872 | 0, 0, 0 | 79 | 63.4 |
| [128K](receipts/b/stress-131072.json) | 7,302,000,640 | 7,794,917,376 | 0, 0, 0 | 79 | 63.4 |

**Why the idle interval matters.** [Earlier runs](receipts/b/stress-initial-observation.json) showed a single 216 KiB increase in host RSS at different request numbers. In a diagnostic process, heap huge-page coverage grew while the heap mapping stayed fixed. The allocator's in-use count fell by 10,272 bytes at that instant. The 32K and 128K stock workers reproduced the 216 KiB rise during the fixed idle interval with no requests. Both showed increased huge-page coverage. The stock allocator, kernel settings and packaged ELF were unchanged. The table reports observed steady residency after settling. The diagnostic allocator count also drifted by about 30 KiB per 50-request cycle, so these measurements cannot establish an unbounded leak-free lifetime.

## First-party client

The [H0–H7 evidence](receipts/b/pdxh.json) binds the installed pdxh 0.9.1 client (Blood 0.0.22), harness source revision, worker executables and GPU guards. The live route served Qwen3.5-9B on the Radeon and ran the vision worker on the GTX. All edits were confined to disposable clones. The harness source checkout stayed clean.

| Case | Result |
| --- | --- |
| H0 · Discovery | The router and client both reported 131,072 tokens on the local port 18080 |
| H1 · Inspection | One successful read, exact source citation at line 4 and no file changes |
| H2 · Edit and rollback | The unmodified smoke script passed the verifier and restored the original file after undo |
| H3 · Tool follow-up | One correct read and answer. Turn two reused 1,024 of 1,396 tokens. TTFT fell from 912 to 269 ms |
| H4 · Compaction | The worker retained 128K. An 8,192-token client budget exercised the 70%, 85% and 95% thresholds. No reduction at 71%, one at 86% (5,614 to 3,533), successful recall after resume, and refusal before an over-budget exchange |
| H5 · Retrieval | All three lookup streams matched the direct lookup bytes. Model scores follow below |
| H6 · Cancellation | The client canceled during output. The same worker returned to observed idle in 68.6 ms and reproduced the control answer |
| H7 · Maintenance | One approved edit at line 28 in a disposable smoke script. The new `--usage` alias and both existing help flags returned identical output |

An independent check reconstructed H7 from the pinned source, matched both file digests and compared all three help outputs. The driver verified file mode, the single changed file, approval scope and tool receipts before cleanup. The disposable approval and tool database are not retained.

| Input tokens | Direct mixed | Verified copy | Copy abstentions | Host lookup | Cumulative cached tokens across 15 copy branches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 5/15 | 10/15 | 5 | 15/15 | 451,584 |
| 65,536 | 3/15 | 9/15 | 6 | 15/15 | 910,336 |
| 122,880 | 0/15 | 11/15 | 4 | 15/15 | 1,713,152 |

H5 reuses seed 910. The middle register drops complete distractor lines. These are matched controls within a single seed, not three additional independent samples. Direct and copy used the live Chat endpoint at T=0, K=0 with thinking disabled. The installed pdxh client cannot send a custom retrieval field. A fixed local adapter added `retrieval` and `X-Paradox-Client: pdxh` for the lookup arm and relayed its SSE body unchanged. Clients that omit an identifying header or user agent can still appear as generic HTTP traffic.

The [other clients](receipts/b/live.json) also passed on one shared worker. Pi and Hermes used Chat Completions. Codex CLI used Responses. All three received HTTP 200, the expected reply and the correct client label.

## Reading the performance numbers

At populated 128K on the Radeon, PDX reached 137.48 speculative tokens/s versus 87.11 for IQ3_M and 82.00 for Q4_K_S. With the warm coding client, Q4_K_S completed the same three 128K tasks in 2.34 s and PDX in 5.10 s, at 178 and 448 J per completion respectively. Across all three depths PDX completed 9/9 tasks, Q4_K_S 8/9 and IQ3_M 3/9. The samples are small. Profile the cost of incomplete-tile replay and host tool handling before optimizing the smallest warm requests. The [paired v0.9.3 comparison](a-results.md#timing-interpretation) found small negative pooled medians and no statistically clear slowdown.

## Shipping files

The [Ubuntu 22.04 build](receipts/b/packaged-validation.json) used a clean local public export with four external evaluation panels. All 32 packaged ELF copies passed the [ABI checks](receipts/b/packaged-abi.json), with maxima GLIBC 2.34 and GLIBCXX 3.4.30. The [ISA audit](receipts/b/packaged-isa.json) examined the 20 distinct device executables across ten targets, with zero spills or unmasked CUDA warp operations. Engine and probe packages share runner bytes per architecture. Only the GTX 1070 FE and RX 6900 XT received live hardware qualification.

The [installation check](receipts/b/install.json) verified 29 active files and 28 rollback files. Both before and after activation the router returned HTTP 200 with zero loaded models and zero GPU memory attributed to the service. The [comparison inputs](receipts/b/cleanup.json) were hashed before reclaiming 33.77 GiB. The three research archives remain separate from the release packages.
