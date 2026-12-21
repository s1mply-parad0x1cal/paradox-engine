# V9.1-A · Wire protocols and Workbench

[Gate record](receipts/gate-v9.1-a.json) · [Compiler and ISA](receipts/jammy.json) · [Sanitizers](receipts/fuzz.json) · [Workbench](receipts/ui.json)

| Check | Result |
|---|---|
| Loopback with a deterministic decoder | 12/12 including queue saturation, cancellation, error recovery, UTF-8, streaming order, abort, tool replay, expiry and deletion |
| Prompt renderers | 24/24 across Qwen 3.5, Qwen 4, Muse and Gemma 4 at six effort settings |
| Server, image and audio fuzzers | 250,000 executions each with address, undefined behavior and leak checks |
| CUDA and Wave32 HIP | 10 targets, 20 programs, zero spills, unmasked CUDA collectives, compiler warnings or forbidden dependencies |
| Workbench release tests | 16/16 on each of two systems with the same Jammy UI executable, GLIBC 2.34 |
| Mock Wayland compositor | Zero GPU descriptors and zero idle surface commits for at least three seconds. Host 1080p raster time 1.60 ms |

The compiler gate treats warnings as errors. The linker separately reported 11 occupancy advisories per HIP target. The device kernels, runtime arena layout, model manifest and hardware profiles match v0.9.0. The CPU tests exercise the real HTTP server using a scripted token source. See the phase B evidence for hardware and installed client coverage.

## Behavior and limits

The worker serializes turns with eight waiting slots by default. Set `--max-queue-depth 0` to refuse overlap. Saturation returns HTTP 429. Malformed requests return HTTP 400. Only an allowlisted client label and the API surface are retained for attribution.

Chat and Responses share the same decoder, prompt renderers and prefix cache. Responses history is a per-worker FIFO of up to 16 entries within 4 MiB including metadata. Oversized histories are not retained. Instructions apply only to the current response. Persist conversation history on the client if a worker can be unloaded. A missing previous ID requires full replay.

Tool choice and structured text formats guide generation through the prompt. Clients must validate generated JSON and tool arguments. Hosted search and interactive tools are unavailable. The adapter omits the single unavailable request for user input advertised by headless Codex. Other namespace tools are rejected.
