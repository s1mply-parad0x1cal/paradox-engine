# Paradox Inference `v0.5.1` — Consolidated Gate Results (`V5.1-P1..P3`)

> [!NOTE]
> **Historical Pre-Publication Gate Snapshot (`v0.5.1`):** This document records the pre-release `Gate V5.1-P3` qualification checkpoint captured *before* splitting the private development repository from the clean squashed public repository (`s1mply-parad0x1cal/paradox-engine`) and flipping the public GitHub and Hugging Face `.pdx v2` repositories to `PUBLIC`. For the live public-repository hygiene and binary scrub audit (`0` historical or tracked leaks), see [`docs/public-audit.json`](../public-audit.json); for full compression-fidelity and downstream quality benchmarks, see [`docs/quality-evaluation.md`](../quality-evaluation.md).

**Status:** `Gate V5.1-P1`, `Gate V5.1-P2`, and `Gate V5.1-P3` **PASS** (recorded at `Gate V5.1-P3` prior to public repository export).

---

## Step 0: `v0.5.0` Tag & Private Release Finalization

- Merged `codex/v0.5-qwen4-moe` (`2402464`) into `main`, created annotated tag `v0.5.0`, and pushed `main` + `v0.5.0` to private `origin`.
- Verified `gh repo view` reports `isPrivate: true`, `visibility: "PRIVATE"`.

---

## Phase `V5.1-P1` (`Gate V5.1-P1`): Lossless `.pdx v2` Unification, `.pdx v1` Retirement & Production Cutover

- **Lossless `v1 -> v2` Transcoding (`compiler/v5/transcode_v1_to_v2.py`):**
  - `Qwen3.5-9B-idp-v2-v0.5.1.pdx`: `3,702,685,696` bytes, SHA-256 `effb8ac224083f5ec8b6b809819232eaba09cc15f99c792af3c16b55619bc541`, `581` entries, `0` re-quantization / `0` unpack mismatches.
  - `Qwen3.5-27B-idp-v2-v0.5.1.pdx`: `10,765,615,104` bytes, SHA-256 `f90c94ca25e07c62b734837fa7988c28959db4858f423d2744274283c1502e0a`, `1,133` entries, `0` re-quantization / `0` unpack mismatches.
- **10-Target Compile Matrix & Parity (`docs/v0.5.1/receipts/p1/compile-matrix.json`, `transcode-parity.json`):**
  - `10 / 10` GPU targets (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120`, `gfx1030`, `gfx1031`, `gfx1100`, `gfx1101`, `gfx1201`) built with `0` spills and `0` unmasked CUDA warp collectives.
  - `.pdx v1` support retired across `csrc/` and `tools/paradox-probe` (`v0.2.1`); legacy `v1` inputs fail fast with `unsupported_pdx_version (expected pdx_format_version == 2)`. `--render-chat` accepts `<auto|qwen35|qwen4>`.
  - Bit-exact `32 / 32` greedy `K=0 == Hot K=6 == v1` sequences and `27 / 27` forced rollbacks (`alloc=1, free=1`, `0 B` H2D, `40 B/step` D2H) on `9B` (`sm_61` + `gfx1030`) and `27B` (`gfx1030`, `65536` wrap), plus `Qwen4-35B-A3B` non-regression (`8 / 8` + `9 / 9` wrap rollback).
- **Cold Archival & Live `llama-swap` Cutover (`docs/v0.5.1/receipts/p1/cutover-postflight.json`):**
  - Retired `v1` `.pdx` images archived to HDD cold storage with strict `SHA256SUMS` verification and removed from active NVMe storage.
  - Installed `v0.5.1` side-by-side (`v0.3.0` and `v0.4.1` preserved) and cut over live `llama-swap` routes: `Qwen3.5-9B-pdx` (`291.54 tok/s`, `94.31 ms` evict), `Qwen3.5-27B-pdx` (`118.09 tok/s`, `186.81 ms` evict), `Qwen4-35B-A3B-pdx` (`171.97 tok/s` thinking / `241.6 tok/s` non-thinking, `206.22 ms` evict), and `Bonsai` (`HTTP 200 OK`, `120.45 ms` evict); post-unload VRAM = `0 B`, GTT = `0 B`.

---

## Phase `V5.1-P2` (`Gate V5.1-P2`): CUDA Loaded-Idle Power Qualification (`GTX 1070 FE` / `sm_61`)

- **Part A — 9-Stage Attribution (`docs/v0.5.1/receipts/p2/stage-attribution.json`):**
  - Tested on `GTX 1070 FE` (`sm_61`, driver `580.196.07`, kernel `7.3.7-2-cachyos`) across `Stages 1..9` x `2` repeats (`120 s` per stage). All stages settled natively at `P8` (`4.75–4.85 W`, `139 MHz` graphics / `405 MHz` memory).
- **Part B & C — Environment A/B Matrix, Observer-Effect Check & Cold-Wake Torture (`docs/v0.5.1/receipts/p2/env-ab-results.json`):**
  - `Case_A` (default environment: `CUDA_DISABLE_PERF_BOOST` unset, `CUDA_DROP_TO_IDLE` unset) settled natively to `P8` in `23.07 s` (`4.843 W` polled tail-`30 s`; `4.894 W` unpolled `180 s` energy counter vs `4.848 W` baseline Stage 1 no-CUDA idle — confirming `0` NVML observer effect and resolving earlier `1 s` post-unload readings as a transient tail).
  - `25 / 25` cold-wake cycles from `P8` vs `25 / 25` warm `P2` reference: `0` divergences, `alloc=1, free=1` (`malloc_calls=1` across all `26` requests/pass), `45.995 ms` matched PLL ramp `delta_TTFT` median (`383.569 ms` vs `343.192 ms`).
  - Sustained `4096` decode benchmark (`Case_A`): `pp512 = 649.3 tok/s`, `pp2048 = 658.42 tok/s`, `K=0 = 31.32 tok/s`, `Hot K=6 = 89.52 tok/s`, `1.528542 J/tok`, `27 / 27` rollbacks (`Case_D` env controls reduced throughput by `-1.472%` / `-1.625%` / `-0.424%` with no idle benefit over native `P8`).
- **Outcome:** No `csrc/` runtime flags or driver overrides added; power behavior and annual `\$0.22315/kWh` cost analysis documented in [`docs/power-tuning.md`](../../docs/power-tuning.md) (annual `P8` idle `42.87 kWh` / `\$9.57` vs `P2` saving `348.31 kWh` / `\$77.72`).

---

## Phase `V5.1-P3` (`Gate V5.1-P3`): Private HF `.pdx v2` Replacement, History Audit & Clean-Room Rehearsal

- **Hugging Face Private Staging & Manifest Pinning:**
  - All three HF repositories squashed to single clean commits (`commits = 1`, `private = true`) serving `.pdx v2` bundles exclusively (zero retired `.pdx v1` blobs), with exact 40-char revisions pinned in `manifests/models.json`:
    - `s1mply-parad0x1cal/Qwen3.5-9B-IDP-PDX`: `0d208c91fd51a05ac06dc4c4c645ec336639ca80`
    - `s1mply-parad0x1cal/Qwen3.5-27B-IDP-PDX`: `d01fb38263af603e90b649e99532de48f3550521`
    - `s1mply-parad0x1cal/Qwen4-35B-A3B-IDP-PDX`: `33c2773bd136976171b7583238f4aa1abaed5357`
- **License, Privacy & Full Git-History Audit (`docs/v0.5.1/public-readiness-audit.json`):**
  - Root `LICENSE` (`Apache-2.0`) and `NOTICE` (upstream Qwen attributions) verified.
  - Active `v0.5.1` release documentation (`README.md`, `LICENSE`, `NOTICE`, `docs/power-tuning.md`, `docs/v0.5.1/**`) contains `0` local path, username, hostname, GPU UUID, or credential hits (`new_v051_docs_hits = []`).
  - Full `git log --all -p` scan (`55` commits) confirmed **`0` credential/token/RFC1918 URL leaks** (`hf_token = 0`, `gh_token = 0`, `api_secret_prefix = 0`, `aws_key = 0`, `private_rfc1918_url = 0`), while identifying `229` added local home paths, `230` username strings, `31` hostnames, and `30` GPU UUID strings in **historical** pre-`v0.5.1` commits (`docs/p0..v0.5/`, `eval/`, `compiler/v5/`). No unilateral git history rewrite was performed; recommended exporting a clean squashed public mirror/initial commit excluding historical logs if publishing the git repository publicly.
- **Clean-Room Rehearsal (`paradox-probe v0.2.1`):**
  - `SHA256SUMS` strict verification passed (`4` files), `cuda_s3` (`sm_61`) and `hip_s3` (`gfx1030`) smoke runs passed (`probe_version: 0.2.1`), legacy `.pdx v1` input cleanly rejected, `10` probe ZIP bundles scanned (`0` privacy leaks), and `/tmp` staging delta kept at `136,646` non-symlink bytes (`< 50 MiB`).

See [`docs/v0.5.1/p1-results.md`](p1-results.md), [`docs/v0.5.1/p2-results.md`](p2-results.md), [`docs/public-audit.json`](../public-audit.json), and [`docs/v0.5.1/receipts/p3/gate.json`](receipts/p3/gate.json) for full verification receipts.
