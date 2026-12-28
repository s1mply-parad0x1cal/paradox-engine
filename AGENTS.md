# Working on `paradox-engine`

Keep automated host/CPU verification strictly offline and CPU-only. Never start GPU compilation,
hardware qualification, or `paradox-run` inference benchmarks without explicit user approval.
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the Hybrid AI-Only Contribution Policy and required
commit provenance trailers (`tools/ci/check_provenance.py`).

## Mandatory Build Contract (`Makefile`)

Both `PARADOX_BACKEND` and an explicit `PARADOX_ARCH` are required (`native` is forbidden):

- `PARADOX_BACKEND=cuda` → `PARADOX_ARCH` ∈ `{sm_61, sm_75, sm_86, sm_89, sm_120}`
- `PARADOX_BACKEND=hip` → `PARADOX_ARCH` ∈ `{gfx1030, gfx1031, gfx1100, gfx1101, gfx1201}`
- `PARADOX_VERIFY_VARIANT` ∈ `{register, lds}` (default `register`)
- `PARADOX_REPRODUCIBLE=1` enables deterministic builds (required for release tarballs).

```sh
make check-host   # Fast CPU-only manifests, provenance, C++/Python host tests, FUZZ_RUNS=0, UI tests
make -j4 PARADOX_BACKEND=cuda PARADOX_ARCH=sm_61 BUILD_DIR=build/dev/cuda-sm_61 all primitives
make -j4 PARADOX_BACKEND=hip  PARADOX_ARCH=gfx1030 BUILD_DIR=build/dev/hip-gfx1030 all primitives
make fuzz         # Host ASan/UBSan parser regression + 250k libFuzzer soak
make ui           # Optional pure-CPU Rust paradox-ui release binary
```

## CI & Kernel Invariants

- **Zero Spills Across All 10 Arches:** Every shipped CUDA kernel must report `STACK:0` in
  `cuobjdump --dump-resource-usage` and `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`
  in `logs/*.ptxas` (`tools/ci/audit_cuda_spills.py`). Every shipped HIP kernel must report
  `.wavefront_size: 32`, `.private_segment_fixed_size: 0`, `.vgpr_spill_count: 0`,
  `.sgpr_spill_count: 0`, and zero `scratch_load`/`scratch_store` instructions (`tools/ci/audit_hip_spills.py`).
- **Post-Volta Warp Masks:** Non-`sm_61` CUDA PTX must contain zero unmasked `shfl.*`/`vote.*`
  instructions (require `.sync.`).
- **Host, Schema & Fuzz Gates:** Run `make check-host` for fast CPU-only validation (`check_manifests.py`
  JSON Schema validation, `check_provenance.py --self-test`, `tests/v93/`, `tests/v94/`, `FUZZ_RUNS=0`
  ASan/UBSan regressions, and `paradox-ui` Rust tests). Run `bash tests/fuzz/run_fuzz.sh`,
  `bash tests/fuzz/run_image_fuzz.sh`, and `bash tests/fuzz/run_retrieval_fuzz.sh` when modifying
  HTTP/JSON/tokenizer/tool-call/media/retrieval parsers.
- **Local Ubuntu 24.04 CI Parity (`tools/ci/run_local_ci.sh`):** Validate against `.github/workflows/ci.yml`'s
  exact compilers (`g++-14`, Clang 18, ROCm 7.2.4, CUDA 12.9) inside offline
  `paradox-ci-noble:{host,rocm724,cuda129}` containers before pushing:
  - Host, manifest, server, fuzz, or UI edit: `tools/ci/run_local_ci.sh --fast` (or `--host --fuzz` for 250k soak).
  - CUDA kernel, runtime, header, or `Makefile` edit: `tools/ci/run_local_ci.sh --cuda all`.
  - HIP kernel, runtime, header, or `Makefile` edit: `tools/ci/run_local_ci.sh --rocm all`.
  - Release or cross-cutting PR handoff: `tools/ci/run_local_ci.sh --all` (`--build-images all` builds images).
  - Keep `paradox-release-jammy:*` (`tools/release/`) exclusively for Ubuntu 22.04 (`GLIBC_2.34`) release tarballs.
- **Binary Digest Integrity:** Always rebuild before hardware qualification and verify `runner_sha256`
  in receipts matches the exact built `paradox-run` binary.

## Active vs Frozen Directories

Default `rg` searches skip generated tables, vendored headers, JSON receipts, and frozen historical
docs via `.rgignore` (pass `rg --no-ignore` only when auditing historical releases):

- **Active public surface:** `csrc/` (kernels, runtime, HTTP/SSE server), `ui/` (`paradox-ui`),
  `profiles/`, `manifests/`, `tests/v94/`, `tests/v93/`, `tests/fuzz/`, `tests/primitives/`,
  `tools/ci/`, `tools/release/`, `tools/paradox-probe`, `tools/paradox-retrieve`, `docs/v0.9.4/`,
  `docs/architecture.md`, `docs/benchmarks.md`, `docs/provenance.md`, `docs/harnesses.md`,
  `docs/hardware-qualification.md`, `docs/power-tuning.md`, `docs/quality-evaluation.md`.
- **Frozen historical archive:** `docs/v0.[5-8]*/`, `docs/v0.9/`, `docs/v0.9.[1-3]/`, and sealed
  `docs/**/receipts/*.json`. Do not modify historical release receipts.

## Loopback Wire Contract

- `paradox-run --serve` binds loopback `127.0.0.1` only (`SECURITY.md`). Client labels cross
  `/v1/paradox/state` and `/v1/paradox/events` solely through the `ClientTag` allowlist in
  `csrc/server/paradox_tap.h` (including `pdxh` for `paradox-harness`); see `docs/harnesses.md`
  for `X-Paradox-Client`, context limits, opt-in `retrieval`, and HTTP `429`/`503` backoff.
