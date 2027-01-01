# Security Policy & Threat Model

Paradox Engine (`paradox-run` and `paradox-ui`) is engineered as a local, static-arena inference runtime with a narrow loopback network surface and continuous sanitizer/fuzzer enforcement.

---

## Supported Versions

Security fixes apply to the latest release on `main` (currently `v0.9.4` and `paradox-probe v0.2.8`). Always pair matching engine binaries, `paradox-probe`, and [`manifests/models.json`](manifests/models.json) SHA-256 digests.

---

## Security Boundaries & Runtime Invariants

1. **Loopback-Only HTTP/SSE Boundary (`127.0.0.1`):**
   - `paradox-run --serve` refuses to bind non-loopback network interfaces (`127.0.0.1` only). It is designed to run behind a local process router (such as `llama-swap`) or local desktop client.
   - Do **not** expose `paradox-run` directly to untrusted LAN/WAN traffic. If remote access is required, terminate TLS, authentication, rate limiting, and request-size enforcement in a hardened reverse proxy forwarding to `127.0.0.1`.
   - External `http://` / `https://` media fetches are rejected by the server; multimodal requests accept only bounded inline base64 `data:` images and 16 kHz WAV `input_audio`.
   - Client telemetry attribution across `/v1/paradox/state` and `/v1/paradox/events` is restricted to the fixed `ClientTag` enum allowlist in `csrc/server/paradox_tap.h` (never echoing arbitrary `X-Paradox-Client` or `User-Agent` strings).

2. **Static-Arena, Zero-Post-Init Allocation Model:**
   - Each worker performs a single static GPU arena allocation at startup (`alloc=1, free=1`, plus one static `VISION_ARENA` when `--vision` is active), zero post-init device allocations, zero AMD HIP GTT spill (`0 B` `drm-memory-gtt` growth), and bounded pre-allocated host buffers (`0 B` steady-state `RssAnon` growth).
   - `paradox-ui` is a pure-CPU Rust Wayland client that reads local shared-memory telemetry and Unix control sockets without opening GPU device nodes or network sockets.

3. **ASan/UBSan + libFuzzer Parser Gates:**
   - Every untrusted wire and media parser—HTTP request framing, UTF-8 JSON parsing, NFC/PCRE2 BPE pretokenization, `<tool_call>` XML/JSON extraction, opt-in source-verified `retrieval`, and PNG/JPEG/WebP/WAV loaders—is gated in CI under `clang++ -fsanitize=fuzzer,address,undefined` (`tests/fuzz/run_fuzz.sh`, `tests/fuzz/run_image_fuzz.sh`, `tests/fuzz/run_retrieval_fuzz.sh`, and `make check-host`).

4. **Model Artifact & Release Supply-Chain Trust:**
   - `.pdx v2`, `.pdxe`, and `.pdxv v1` loaders validate magic headers, format versions, 4,096-byte slab alignment, compressed directory SHA-256 digests, slab bounds against `arena_bytes`, and optional full-file `--expect-sha256` verification.
   - Only load `.pdx`, `.pdxe`, `.pdxv`, and `tokenizer.json` files from trusted sources verified against `SHA256SUMS` and [`manifests/models.json`](manifests/models.json).
   - Official release archives are built offline with `PARADOX_REPRODUCIBLE=1` in digest-pinned containers and audited by `tools/check_elf_portability.py` for minimal `DT_NEEDED` dependencies, `GLIBC_2.34` ceilings, and zero leaked host strings.

5. **Untrusted Pull Request Isolation:**
   - GitHub restricts pull request creation to repository collaborators (`pull_request_creation_policy=collaborators_only`). Each CI job also checks the PR author's association before checkout. External contributors use the [public issue forms](CONTRIBUTING.md#1-tier-1-external-intake).

---

## Reporting a Vulnerability

Please **do not** report suspected memory-safety bugs, parser crashes/escapes, loopback-bind bypasses, or artifact-validation bypasses in public GitHub issues.

Report vulnerabilities privately via **GitHub Private Vulnerability Reporting**:
<https://github.com/s1mply-parad0x1cal/paradox-engine/security/advisories/new>

Include:
- Affected version / commit SHA and target `PARADOX_BACKEND` + `PARADOX_ARCH`
- Minimal reproduction payload or command line (CPU-only / sanitizer repro preferred where applicable)
- Observed vs. expected security boundary behavior
