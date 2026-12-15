# Paradox Inference v0.7.0 — Wayland UI and EmbeddingGemma 2

The unified tree supports Qwen generation and text or code retrieval in separate workers. The Rust HUD and workbench follow both through local beacons. Use `paradox-ui --both` to watch a chat worker and an encoder together. The encoder shows vectors/s, dimension, p95 and estimated J/vector. Its receipts omit input text and vectors.

## Encoder qualification

| Gate | Result | Evidence |
|---|---|---|
| V7E-P0 | Frozen teacher, sealed panel and 8,192-token arena | [Baseline](embeddinggemma2/p0-results.md) |
| V7E-P1R | 30/30 checks after the calibration scrub, 78.9204 on MTEB(Code, v1) | [Quality](embeddinggemma2/p1-results.md) |
| V7E-P2 | 11/11 checks, all 16,384 native vectors identical across GPUs | [Native results](embeddinggemma2/p2-results.md) |
| V7E-P3 | 63/63 checks, all 162 Qwen rollbacks matched | [Serving](embeddinggemma2/results.md) · [Gate](embeddinggemma2/receipts/p3/gate.json) |

The 360,681,472-byte arena serves up to 32 items and 8,192 packed tokens. Both boards passed 50 direct and 50 instrumented requests with zero growth in anonymous RSS and VRAM. Radeon process GTT was flat. NVML does not expose that counter on Pascal. Each board returned 172/172 HTTP vectors identical to direct execution. The loaded GTX 1070 FE averaged 4.833 W at P8 and passed 10/10 wakes.

The [manifest](../../manifests/models.json) pins the [single-commit model bundle](https://huggingface.co/s1mply-parad0x1cal/EmbeddingGemma-2-270M-IDP-PDX/tree/8cf9de60e0b9ea06ced1496ff3aa9de70c14e6ef). See the [model card](embeddinggemma2/bundle/README.md) for download and verification. Use probe v0.2.6 for encoder tests. The following historical UI qualification used v0.2.5 and measured the decoder paths separately.

## Wayland qualification

**Phase Verdicts:** `GATE_V7_P0_PASS` (5/5) · `GATE_V7_P1_PASS` (4/4) · `GATE_V7_P2_PASS` (7/7)
**Machine Receipts:** `docs/v0.7/receipts/{p0,p1,p2}/gate.json`

---

## 1. Executive Summary

`paradox-inference v0.7.0` introduces a zero-perturbation engine telemetry tap, a detached turn API (`/v1/paradox/{state,events,turns,abort}`), air-gapped `paradox-probe v0.2.5` live NDJSON journaling, and an optional standalone Rust Wayland client (`ui/` -> `paradox-ui`) built strictly on CPU `wl_shm` (`smithay-client-toolkit` + `calloop` + `tiny-skia` + `cosmic-text`).

- **Zero GPU footprint (`paradox-ui`):** `0` `/dev/dri/*`, `/dev/kfd`, or `/dev/nvidia*` descriptors, `0` GPU/Vulkan/EGL/GL/DRM/CUDA/HIP libraries linked or mapped, `3.3 MiB` release binary (`libxkbcommon.so.0`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` only), `3.80–11.46 MiB` active `RssAnon` (`<= 64 MiB` budget), `0` forbidden `DT_NEEDED`, and `0` embedded host-path strings.
- **Zero-perturbation engine & dual-GPU co-observation:** Single-DMA coalesced draft capture (`session.inc`), single-lock step publish (`paradox_tap.h`), `0 B` steady-state `RssAnon`/VRAM/GTT growth over 50 turns, `alloc=1, free=1`, and counterbalanced `ABBA` simultaneous dual-GPU decode deltas of **`+0.30%`** on `CUDA 0` (`GTX 1070 FE`, `sm_61`: `139.00 -> 138.58 tok/s`) and **`+0.30%`** on `HIP 0` (`RX 6900 XT`, `gfx1030`: `356.59 -> 355.50 tok/s`) while `paradox-ui --both` actively renders both live streams.
- **Zero idle commits & native Pascal `P8` preservation:** `0` `wl_surface::commit` calls across a `5.0 s` quiescent window; `GTX 1070 FE` (`sm_61`) remains at native **`P8` (`5.11–5.40 W`, `139/405 MHz`)** while `Qwen3.5-2B` (`64K` arena) is resident and `paradox-ui --hud` is attached.
- **Resilient detach/re-attach continuity:** `SIGKILL` (`kill -9`) of `paradox-ui --both` mid-generation never perturbs `paradox-run`; detached 128-token turn completes bit-exact (`128/128` tokens, `0` drops, `0` `SIGPIPE`) and relaunched `paradox-ui --both` auto-discovers the beacon, replays SSE events, renders updates, and returns to `0` idle commits.

---

## 2. Phase Gate Matrix

| Phase | Gate & Key Metrics | Receipt |
| :--- | :--- | :--- |
| **`V7-P0`** | 10/10 zero-spill (`0` `STACK` CUDA + Wave32 `0`-spill HIP) compile matrix; 50-turn `0 B` `RssAnon`/VRAM/GTT growth (`alloc=1, free=1`); 20/20 bit-exact `kill -9` observer torture; `3.22 ms` explicit abort & `3.56 ms` disconnect abort; `paradox-probe v0.2.5` air-gapped NDJSON journal (`22` events, `0` PII). | [`p0/gate.json`](receipts/p0/gate.json) · [`p0-results.md`](p0-results.md) |
| **`V7-P1`** | Headless `wayland-server` mock compositor test (`zwlr_layer_shell_v1` + `wl_shm`, `0` idle commits over `5.0 s`, `ctl ping`/`quit`); active HUD `0` GPU FDs, `0` GPU libs, `3.80 MiB` `RssAnon`, `0` embedded host paths; `GTX 1070 FE` `P8` (`5.11–5.40 W`) resident with HUD attached. | [`p1/gate.json`](receipts/p1/gate.json) · [`p1-results.md`](p1-results.md) |
| **`V7-P2`** | Golden `tiny-skia` raster invariants (`1920x32` HUD `1.48–1.75 ms`, `1920x1080` Workbench `1.55–1.60 ms < 4.0 ms`, `Ctrl+I` `+207,582` bone-inversion pixels, Speculative `Hot K` Amber Afterimage -> Bone-Ink Snap); interactive `wl_seat`/`wl_pointer` + `WindowDecorations::RequestServer` + header `xdg_toplevel::move` + `100 ms` `frame_pending` unblock verified in `ui/tests/wayland_mock.rs`; detach/re-attach `kill -9` continuity (`128/128` tokens, `38` re-attach commits, `0` idle commits); dual-GPU simultaneous co-observation (`+0.30%` `sm_61`, `+0.30%` `gfx1030`, `534` commits, `11.46 MiB` `RssAnon`); live `paradox-probe v0.2.5` Interferometer (`22` events, `7` cache-cliff points, `14` UI commits, `0` idle commits); `4/4` ELF unit tests & `250,000`-run ASan/UBSan fuzz PASS. | [`p2/gate.json`](receipts/p2/gate.json) · [`p2/dual-gpu-coobs.json`](receipts/p2/dual-gpu-coobs.json) · [`p2/detach-reattach.json`](receipts/p2/detach-reattach.json) · [`p2/probe-interferometer.json`](receipts/p2/probe-interferometer.json) |

---

## 3. Dual-GPU Simultaneous Co-Observation Details (`ABBA` Counterbalanced)

Both `CUDA 0` (`GTX 1070 FE`, `sm_61`) and `HIP 0` (`RX 6900 XT`, `gfx1030`) simultaneously served `Qwen3.5-2B-idp-v2-v0.6.pdx` (`64K` arena, `--spec-k 4`, `--coexist`) under the same isolated `PARADOX_RUNTIME_DIR` using counterbalanced `BASE -> OBS -> OBS -> BASE` (`ABBA`) continuous 256-token bursts to cancel GPU thermal boost-clock drift:

| GPU / Backend | Baseline Median (`tok/s`) | With `paradox-ui --both` (`tok/s`) | Slowdown Delta | `PDX_EXIT_TRAFFIC` |
| :--- | ---: | ---: | ---: | :--- |
| `CUDA 0` (`GTX 1070 FE`, `sm_61`) | `139.00` | `138.58` | **`+0.30%`** (`< 1.0%`) | `alloc=1, bytes=1,842,987,008, free=1` |
| `HIP 0` (`RX 6900 XT`, `gfx1030`) | `356.59` | `355.50` | **`+0.30%`** (`< 1.0%`) | `alloc=1, bytes=1,842,987,008, free=1` |

During active dual-GPU co-observation, `paradox-ui --both` rendered **`534`** `wl_shm` buffers across HUD + Workbench while holding **`0` GPU FDs**, **`0` GPU libraries**, and **`11.46 MiB` `RssAnon`**.

## Local cutover

The unlisted `EmbeddingGemma-2-270M-pdx` route serves `/v1/embeddings` independently of Qwen3.5-2B. The [GTX 1070 pair](embeddinggemma2/receipts/release/live-gtx.json) occupied 2,304 MiB together and settled at P8. A [dual-GPU smoke test](embeddinggemma2/receipts/release/live-dual.json) used a temporary, paced Radeon 2B route for one four-token chat request. Both tests returned HTTP 200, published both beacons in the desktop runtime directory and kept both workers resident until unload. Service memory returned to zero on both GPUs, including Radeon GTT. The permanent configuration was restored byte for byte with 2B on the GTX.

The [bundle verification](embeddinggemma2/receipts/release/hf-stage.json) and [pinned GTX kit replay](embeddinggemma2/receipts/release/pinned-kit-gtx.json) supplement the original two-GPU P3 receipts. The [clean source build](embeddinggemma2/receipts/release/public-build.json) passed 10 Rust and 6 Python tests. All five local binaries passed the dependency and build-path checks. Their host ABI requirements exceed the Ubuntu 22.04 ceiling, so this export covers source only.
