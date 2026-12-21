# Paradox Engine v0.9.1 qualification

**V9.1-A and [V9.1-B local qualification](receipts/gate-v9.1-b.json) passed.** All seven paired model replays matched v0.9.0. All 24 client scenarios passed across three decoder families, including nine installed CLI runs and fifteen protocol fixtures.

[Server and UI tests](a-results.md) · [Client guide](../harnesses.md) · [Client evidence](receipts/harness-matrix.json) · [Mixed workload](receipts/http.json) · [Installation checks](receipts/install.json)

## Client compatibility

These checks used the installed v0.9.1 workers through loopback llama-swap. Each client ran in a disposable Bubblewrap namespace with an isolated home and a toy workspace. An allowlisted relay forwarded only requests for the selected model. Model discovery, state and deletion used the router's model-specific upstream path. The POST requests used the standard Chat and Responses paths.

| Client | Execution | Qwen 3.5 2B | Gemma 4 12B IT | Muse-Glimmer 30B |
|---|---|---|---|---|
| Pi 1.10.0 | CLI | Pass | Pass | Pass |
| Codex 0.179.0-alpha.5.1 | CLI and wire checks | Pass | Pass | Pass |
| OpenCode | Wire fixture | Pass | Pass | Pass |
| FreeHand | Wire fixture | Pass | Pass | Pass |
| Hermes 1.0.6 | CLI and wire checks | Pass | Pass | Pass |
| Cline | Wire fixture | Pass | Pass | Pass |
| Aider | Wire fixture | Pass | Pass | Pass |
| Goose | Wire fixture | Pass | Pass | Pass |

The five fixture clients were absent from the workstation. Those rows test request and streaming behavior only. The matrix records the exact exported Hermes Git revision. No account settings were imported.

- Pi performed read, edit and shell checks in order. Its second turns reused 1,385 prompt tokens on Qwen, 1,190 on Gemma and 1,500 on Muse. Muse initially tried an extra shell command. The final prompt specified the starting directory and required reading the file first. Its fourth turn on Muse had zero cached tokens.
- The initial Qwen Codex prompt yielded a tool call with an invalid optional justification. The client returned an error to the model and exited successfully without reading the file. The final test requests only the required command argument and checks both the function output round trip and the known file contents. State chaining, full replay, deletion and missing-ID recovery were tested separately. The Gemma image request used the Responses API. The Muse CLI replay reused zero tokens on its second turn. The separate Muse previous-ID test reused 401 tokens.
- The OpenCode fixture queued a title request during a streaming coding turn and then replayed the reasoning in a follow-up. The Hermes CLI offered 19 tools through a local provider. A separate 16-tool request and a concurrent auxiliary request verified serialization on the same worker. Both streams in each overlap test parsed through the finish, usage and termination frames. Chat has no sequence numbers to independently detect a missing intermediate delta.
- FreeHand checked tool-result arrays, prefix rebuilding after transcript edits, image input and HTTP 400 recovery. Cline changed reasoning effort, Aider applied a streamed search/replace edit and Goose executed a two-step checklist. The initial Muse FreeHand request produced no tool call within 160 tokens. With a 512-token allowance it completed at 190. The final Muse driver uses that allowance for FreeHand and Goose. The other two families retained their original settings. The scenario hashes begin with `5e8f75e0` for Qwen and Gemma and `d5d589cb` for Muse. The matrix recorded 76 successful POST requests and nine expected HTTP 400 responses across the three families.

## Packaged runtime

The [compiler audit](receipts/packaged-isa.json) and [ABI audit](receipts/packaged-abi.json) cover 32 ELF copies and 21 unique programs across both vendors. GLIBC 2.34 and GLIBCXX 3.4.30 were the highest requirements. The preliminary and clean builds have different file hashes. All 20 host code sections and 2,300 embedded device code sections [matched](receipts/packaged-code-identity.json). The live checks use the clean kits' exact hashes.

| Packaged check | Outcome |
|---|---|
| GTX 1070 FE | [L4 probe](receipts/probe-sm_61.json), five stages passed, 27 rollbacks, zero greedy vs hot draft divergences |
| RX 6900 XT | [L4 probe](receipts/probe-gfx1030.json), five stages passed, 27 rollbacks, zero greedy vs full draft divergences |
| Paired v0.9.0 replays | [2B](receipts/legacy-2b.json), [9B](receipts/legacy-9b.json), [27B](receipts/legacy-27b.json), [35B](receipts/legacy-35b.json), [Muse](receipts/legacy-muse.json), [EmbeddingGemma](receipts/legacy-embedding.json) and [Gemma 4 text, image and audio](receipts/legacy-gemma.json) matched |
| Gemma 4 mixed requests | 16 warmups, 25 Chat and 25 Responses requests, 25 JSON and 25 SSE, 270 decode steps |
| Steady memory | Zero range in VRAM, GTT, total RSS and anonymous RSS across requests 5–50, including 970 GPU samples |
| Device traffic | Zero H2D bytes and 40 D2H bytes per step. Two allocations and two frees with vision enabled |

The 768 MiB free-memory guard stopped an initial Muse v0.9.0 load at 756.64 MiB. The worker freed its arena. After desktop memory was released, both versions completed under the same guard. The combined Muse client run kept at least 1,060 MiB free and peaked at 87 °C junction. The highest junction temperature in the three client runs was 96 °C on Gemma. These were paced correctness checks.

The local installation and rollback installation each passed 28 checksums. The router reported HTTP 200 and zero GPU descriptors or resident VRAM at idle. The [packaging record](receipts/packaged-validation.json) contains the archive hashes and build inputs. After checking the installed Codex profile, we updated the guide in all four archives. All 120 other files, including the 32 ELF copies, stayed byte-identical.
