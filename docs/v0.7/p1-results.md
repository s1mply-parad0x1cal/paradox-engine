# Paradox Inference v0.7.0 — Phase V7-P1 Results (`paradox-ui` Pure-CPU Wayland Shell & Aperture HUD)

**Gate Verdict:** `GATE_V7_P1_PASS` (4/4 checks green)
**Machine Receipts:** `docs/v0.7/receipts/p1/{gate,zero-gpu-audit,p8-non-perturbation}.json`

## 1. Architectural Isolation & Zero-VRAM Guarantee

`ui/` contains a standalone, optional Rust Wayland client (`paradox-ui`, `3.3 MiB` stripped release binary) built via `make ui` with `--remap-path-prefix` path sanitization. `paradox-run` never links or requires Rust/Cargo.

- **Pure `wl_shm` software rasterizer:** `smithay-client-toolkit` + `calloop` + `tiny-skia` + `cosmic-text` (`ARGB8888` CPU buffers).
- **Dynamic ELF dependencies (`DT_NEEDED`):** `libxkbcommon.so.0`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` (`0` forbidden `DT_NEEDED`, `0` host build paths, `0` embedded home-directory strings).
- **Zero GPU footprint while actively receiving live telemetry (`paradox-ui --hud` attached to `paradox-run`):**
  - Open `/dev/dri/*`, `/dev/kfd`, or `/dev/nvidia*` descriptors: **`0`**
  - Mapped GPU/DRM/Vulkan/GL/CUDA/HIP libraries in `/proc/<pid>/maps`: **`0`**
  - Active resident anonymous memory (`RssAnon`): **`3.80 MiB`** (`<= 64 MiB` cap)

## 2. Quiescent Zero-Commit Discipline & Pascal `P8` Non-Perturbation

Tested via an in-process headless `wayland-server` mock compositor (`ui/tests/wayland_mock.rs` and `ui/examples/mock_compositor.rs`) implementing `zwlr_layer_shell_v1` + `xdg_wm_base` + `wl_shm` without disturbing the live desktop compositor:

- **HUD layer-surface configure & live telemetry commits:** `46` `wl_shm` buffer commits during 2 live inference turns on `GTX 1070 FE` (`Qwen3.5-2B-idp-v2-v0.6`, `64K` arena).
- **Quiescent `5.0 s` window commit count:** **`0`** `wl_surface::commit` calls (`idle_5s_delta = 0`).
- **Live `GTX 1070 FE` (`sm_61`) `P8` non-perturbation with `Qwen3.5-2B` (`64K`) resident AND `paradox-ui --hud` attached:**
  - Three consecutive settled samples: **`P8`, `5.40 W` / `5.11 W` / `5.11 W`** (`<= 6.5 W` ceiling), **`139 MHz` graphics / `405 MHz` memory**, `1,858.0 MiB` static arena resident.
- **Control socket (`<runtime_dir>/ui.sock`):** `paradox-ui ctl ping` -> `pong`, `paradox-ui ctl quit` -> clean `rc=0` exit; `paradox-run` `SIGTERM` exited cleanly with `PDX_EXIT_TRAFFIC: alloc=1, bytes=1,842,987,008, free=1`.

## 3. Verification Summary

| Check | Result |
| :--- | :--- |
| Headless `wayland-server` unit test (`cargo test --release --test wayland_mock`) | **PASS** (`0` idle commits over `5.0 s`, `0` GPU FDs/libs, `ctl` round-trip) |
| Active HUD zero-GPU-FD, zero-GPU-lib, `RssAnon <= 64 MiB`, ELF & zero-host-path audit | **PASS** (`0` FDs, `0` libs, `3.80 MiB`, `0` host strings) |
| Live `GTX 1070 FE` `Qwen3.5-2B` (`64K`) `P8` non-perturbation + `0` idle commits | **PASS** (`P8`, `5.11–5.40 W`, `idle_5s_delta=0`) |
| `llama-swap.service` postflight health & `0 B` service GPU idle check | **PASS** |
