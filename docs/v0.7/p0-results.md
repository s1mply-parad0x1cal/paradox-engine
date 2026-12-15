# `paradox-inference v0.7.0` — Phase `V7-P0` (`Gate V7-P0`) Results

**Branch:** `feat/v0.7.0-paradox-wayland-ui`\
**Gate Verdict:** **`GATE_V7_P0_PASS`** (`5/5` checks passed; `0 B` steady-state `RssAnon`/VRAM/GTT growth; `20/20` bit-exact `kill -9` observer torture; `10/10` zero-spill targets)\
**Receipt:** [`docs/v0.7/receipts/p0/gate.json`](receipts/p0/gate.json)

---

## 1. Non-Perturbing Engine Tap, Detached Turn API & Discovery Beacons

- **Discovery Beacons (`csrc/server/paradox_tap.h`):** Atomically publishes `<runtime_dir>/instances/<pid>.json` (`PARADOX_RUNTIME_DIR` -> `$XDG_RUNTIME_DIR/paradox` -> `/tmp/paradox-<uid>`, dir mode `0700`, file mode `0600`) after static arena initialization (`arena_bytes`, `weight_bytes`, `state_bytes`, `scratch_bytes`, `vram_total_bytes`, `engram_bytes`, `device_pseudonym`, `max_ctx`, `spec_k`), and unlinks cleanly on `SIGINT`/`SIGTERM`/exit.
- **Pre-Allocated `ParadoxEventRing` & Non-Blocking Observer Multiplexer (`csrc/server/server.cpp`):**
  - Pre-allocates `4,096` fixed `1,024`-byte event slots (`eventfd`-notified), `32` turn receipts, and `16` non-blocking `MSG_NOSIGNAL` observer slots (`0` per-observer threads, `0` per-turn heap allocations, `mallopt(M_ARENA_MAX, 1)`).
  - Pure passive Linux hwmon sysfs power reader (`0` `dlopen(libnvidia-ml.so.1)`, eliminating NVML per-call host-heap growth and preserving native Pascal `P8` residency).
  - Preserves `/v1/chat/completions` (`JSON` & `SSE`, `< 10 ms` disconnect abort) 100% intact while publishing live `turn_start`, `prefill_chunk`, `decode_step` (with live `Hot K` drafted + committed tokens when observed, `0` extra D2H when unobserved), `turn_receipt`, and `idle_state` events.
  - Exposes `GET /v1/paradox/state`, `GET /v1/paradox/events?since=<seq>`, detached `POST /v1/paradox/turns` (`202 Accepted` / `409 Conflict`), and `POST /v1/paradox/abort` (`< 10 ms`).
- **Air-Gapped `paradox-probe v0.2.5` Live NDJSON Journal (`tools/paradox-probe`):** Zero sockets (`100%` network-free); atomically appends PII-scrubbed `probe_start`, `stage_start`, `subtest`, `microbench_point` (`size_bytes`, `gbps`), `stage_result`, and `probe_complete` lines to `<runtime_dir>/probes/<run_id>.ndjson`.

---

## 2. Gate Check Matrix (`docs/v0.7/receipts/p0/`)

| Check | Requirement | Measured | Receipt |
| --- | --- | --- | --- |
| **10-Target Zero-Spill Matrix** | `10/10` targets `0` spills, `0 STACK`, `0` unmasked warps, `0` forbidden `DT_NEEDED` | **`10/10` PASS** (`sm_61..sm_120`: `283` kernels, `0 STACK`; `gfx1030..gfx1201`: `455` Wave32 kernels, `0` scratch/spills) | [`compile-matrix.json`](receipts/p0/compile-matrix.json) |
| **50-Turn Tap & Steady-State Memory** | `alloc=1, free=1`, `0 B` VRAM/GTT/`RssAnon` growth, beacon lifecycle | `sm_61`: **`50/50`**, **`dRSS=0 B`**, **`dVRAM=0 B`**, `beacon_rm=true`, **`PDX_EXIT_TRAFFIC 1 1842987008 1`**; `gfx1030`: **`dVRAM=0 B`**, **`dGTT=0 B`**, `alloc=1, free=1` | [`tap-memory-50.json`](receipts/p0/tap-memory-50.json) |
| **20-Cycle `kill -9` Observer Torture** | `0` dropped/divergent tokens, `0` `SIGPIPE`, `< 10 ms` explicit & disconnect abort | **`20/20` bit-exact** (`10` `/v1/chat/completions` + `10` detached `/v1/paradox/turns`), `409` busy verified, **`explicit_abort = 3.22 ms`**, **`disconnect_abort = 3.56 ms`** | [`observer-torture.json`](receipts/p0/observer-torture.json) |
| **`paradox-probe v0.2.5` Journal** | Air-gapped NDJSON journal with subtests + cache-cliff points, `0` PII leaks | `22` events (`7` primitive subtests + `7` `microbench_point` records), **`0` PII leaks** | [`probe-journal.json`](receipts/p0/probe-journal.json) |
| **Live `llama-swap.service` Postflight** | Service healthy and `0 B` GPU VRAM | `active`, `0` compute processes | [`gate.json`](receipts/p0/gate.json) |
