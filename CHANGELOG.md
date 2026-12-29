# Paradox Engine changelog

Public releases are listed newest first. For binaries and checksums, see [GitHub Releases](https://github.com/s1mply-parad0x1cal/paradox-engine/releases).

<!-- Add each release here and replace the single "New in" section in README.md. -->

## v0.9.5

- **Reduced warm Qwen3.5-9B latency.** Exact text repeats reuse device-resident state before the final prompt token. The tokenizer caches unchanged rendered prefixes at role boundaries.
- **Reduced replay on growing tool transcripts.** Bit-exact 64-token checkpoints retain the FP32 recurrent state. Bulk prefill still uses full 512-token launches, with a conservative fallback when the shorter checkpoint cannot be reused safely.
- **Kept K=6 as the default.** K=4 saved time and energy on short tool requests but missed the populated-context decode target. See [warm tool measurements](docs/benchmarks.md#warm-tool-turns).
- **Kept all 16 model artifacts and existing GPU arena sizes.** The engine and UI are v0.9.5. The bundled probe remains v0.2.8.

## v0.9.4

- **Added** opt-in structured retrieval on both OpenAI endpoints and a loopback helper, `tools/paradox-retrieve`. A verified value includes its source byte range. A failed copy returns no value.
- **Fixed** Qwen3.5-9B prompt partition drift by buffering incomplete input tiles and replaying the uncached tail from the last complete checkpoint.
- **Added** Paradox Harness as the first Workbench launcher. The client selector still supports all eight earlier tools.
- **Kept** the model downloads, KV precision, reasoning defaults and GPU arena sizes unchanged.

## v0.9.3

- **Extended** Qwen3.5-9B to 131,072 tokens on the existing PDX v2 image. The context limit sets the size of the nine KV rings and attention workspace at launch.
- **Changed** the default 9B context to 128K on the RX 6900 XT and 64K on the GTX 1070. Existing explicit `--ctx-size` settings take precedence.
- **Kept** the Qwen3.5-9B hardware probe at the original 32K manifest setting for comparable results.

## v0.9.2

- **Improved** Gemma 4 12B IT long-context prefill, single-token projections and five-row output scoring. Short prompt tails use the same tiled attention as full chunks. Decode and verification keep FP32 attention.
- **Added** automatic Gemma draft depth based on cursor position. Use `--spec-depth 0` for greedy decoding at temperature zero or select a fixed depth of 1, 2 or 4.
- **Reduced** Gemma's static KV allocation at launch when `--ctx-size` is below 262144. The existing model and media files need no changes.

## v0.9.1

- **Added** native `/v1/responses` with streaming, function calls, optional in-memory history and deletion. The default queue holds eight waiting requests per worker.
- **Improved** model capability discovery, cache and reasoning usage reports, tool-result arrays and malformed-request recovery.
- **Added** a Workbench selector for eight [coding clients](docs/harnesses.md), per-turn attribution and cache counts. Both Linux engine kits include the Wayland UI.
- **Fixed** truncation of multibyte characters at the end of turn previews. Existing model files and GPU arena sizes are unchanged.

## v0.9.0

- **Added** Gemma 4 12B IT with a 256K context, the official four-layer speculative assistant and an optional BF16 sidecar for images and 16 kHz WAV audio. The HUD and Workbench show visual token budgets and audio duration.
- **Added** synthetic Gemma image and audio checks to `paradox-probe` v0.2.8.
- **Fixed** missing terminal receipts when an SSE client disconnects during a decode step.
- **Performance** on the RX 6900 XT varied by context. Four drafts improved throughput at 32K, while greedy decoding was faster at 256K. See the [measurements and limits](docs/v0.9/results.md).

## v0.8.2

- **Fixed** early termination in Muse conversations that reused a cached prefix. Attention scores now accumulate in the same order across prefill chunk sizes. All [159 comparisons](docs/v0.8.2/p2a-trace-and-cache-report.md) passed.
- **Improved** Muse global attention on Wave32 and high-resolution Muse and Qwen vision processing on CUDA and HIP. Model files and arena sizes stayed unchanged.
- **Deployment** on a 16 GiB RX 6900 XT left about 862 MiB free when Muse and its vision encoder shared the GPU. Use `--vision-device` to offload vision to a second supported GPU if the desktop needs more room. See the [release measurements](docs/v0.8.2/results.md).

## v0.8.1

- **Upgrade** — Re-embed image-derived rows created through the v0.8.0 HTTP `/v1/embeddings` endpoint. Text-only rows are unaffected. The HTTP and CLI paths now use the same image token layout.
- **Fixed** vision attention across multiple tiles, Muse greedy token selection, chunked prefill indexing, checkpoint invalidation and temperature-zero penalties. Corrected arena reporting and per-device vision energy attribution. See the [v0.8.0 errata](docs/v0.8/errata-v0.8.1.md).
- **Changed** [Ubuntu 22.04 packaging](tools/release/README.md) to support a clean public checkout with four checksum-verified external evaluation panels. See the [requalification report](docs/v0.8.1/results.md).

## v0.8.0

- **Added** Muse-Glimmer-30B with a 64K context, a five-layer DFlash drafter, ATEM reasoning controls and structured tool calls.
- **Added** optional `.pdxv` vision sidecars for all six models, including cross-GPU placement with `--vision-device`. Chat and embedding endpoints accept inline PNG, JPEG and WebP images and reject remote image URLs.
- **Added** image telemetry and a DFlash histogram to the Wayland UI, plus `--with-vision` in `paradox-probe` v0.2.7. See the [vision results](docs/v0.8/results.md) and [subsequent corrections](docs/v0.8/errata-v0.8.1.md).

## v0.7.0

- **Added** EmbeddingGemma 2 for text and code retrieval through `POST /v1/embeddings`, with 768, 512, 256 or 128 output dimensions. Probe v0.2.6 added encoder and retrieval checks.
- **Added** a CPU-only Wayland HUD and Workbench for decoder and encoder telemetry. Launch both with `paradox-ui --both`. See the [release results](docs/v0.7/results.md).

## v0.6.0

- **Added** Qwen3.5-2B with a 64K context in a 1.72 GiB arena for the 4 GB GPU tier. Probe v0.2.4 checks model capacity. See the [dual-GPU results](docs/v0.6/results.md).
- **Improved** portability by removing mandatory OpenSSL and ROCtx linkage. Probe distinguishes environment errors from hardware failures.

## v0.5.3

- **Added** a smaller Q4 Engram sidecar for Qwen4-35B-A3B, demand paging and GPU residency options.
- **Improved** HTTP, JSON and tokenizer validation with continuous fuzz testing. Published [quality comparisons](docs/quality-evaluation.md) covering WikiText-2, HumanEval and GSM8K.

## v0.5.2

- **Improved** OpenAI compatibility with reasoning-effort aliases, support for string-encoded tool arguments in conversation history, structured streaming tool calls and context-aware limits on `max_tokens`.

## v0.5.1

- **Changed** the runtime and Qwen model suite to [PDX v2](docs/v0.5/pdx-v2-spec.md). The public suite included Qwen3.5-9B, Qwen3.5-27B and Qwen4-35B-A3B.
- **Added** [GTX 1070 loaded-idle power qualification](docs/v0.5.1/results.md) and `paradox-probe` v0.2.1.
