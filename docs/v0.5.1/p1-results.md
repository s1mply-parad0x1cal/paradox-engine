# Gate `V5.1-P1` Results: Lossless `.pdx v1 -> .pdx v2` Upgrade, `.pdx v1` Retirement & Live `llama-swap` Cutover

**Status:** **PASS** (Branch `codex/v0.5.1-pdx-v2-unify-power`)

---

## 1. Lossless `.pdx v1 -> .pdx v2` Container Transcoding
Using [`compiler/v5/transcode_v1_to_v2.py`](../../compiler/v5/transcode_v1_to_v2.py), both `Qwen3.5-9B` and `Qwen3.5-27B` images were upgraded to `.pdx v2` (`pdx_format_version: 2`, `4096`-byte aligned slabs, finalized `STD_RESIDUAL_1S` / `GDN_2_1` / `GDN_3_1` / `GQA_4_1` / `GQA_6_1` / `FFN_DENSE_SWIGLU` / `MTP_DENSE_1L` opcodes in [`docs/v0.5/pdx-v2-spec.md`](../v0.5/pdx-v2-spec.md), explicit `hybrid_state_slices` / `scratchpad_slices`, `chat_template_family: "qwen35"`, `tokenizer_normalizer: "NFC"`, `engram_mode: "NONE"`) with **zero re-quantization and zero weight/scale bit changes**:

| Model | Output Image (`pdx_format_version: 2`) | File Bytes | Arena Bytes | Entries | Mismatches |
|---|---|---:|---:|---:|---:|
| `Qwen3.5-9B` | `Qwen3.5-9B-idp-v2-v0.5.1.pdx` | `3,702,685,696` | `5,169,451,008` | `581` (`213` quant GPU-unpacked) | `0` |
| `Qwen3.5-27B` | `Qwen3.5-27B-idp-v2-v0.5.1.pdx` | `10,765,615,104` | `13,705,961,472` | `1,133` (`413` quant GPU-unpacked) | `0` |

- `Qwen3.5-9B-idp-v2-v0.5.1.pdx` SHA-256: `effb8ac224083f5ec8b6b809819232eaba09cc15f99c792af3c16b55619bc541`
- `Qwen3.5-27B-idp-v2-v0.5.1.pdx` SHA-256: `f90c94ca25e07c62b734837fa7988c28959db4858f423d2744274283c1502e0a`

## 2. `.pdx v1` Retirement & 10-Target Compile Matrix
- Retired all `.pdx v1` header/loader branches (`csrc/common/pdx_image.h`, `csrc/runtime/runner.cu`, `csrc/server/*`, `tools/paradox-probe` `v0.2.1`); passing a `v1` container fails fast with `unsupported_pdx_version (expected pdx_format_version == 2)` in both `paradox-run` and `paradox-probe v0.2.1`.
- Replaced `--render-chat <v1|v2>` with family/auto dispatch (`--render-chat <auto|qwen35|qwen4>`); legacy `v1`/`v2` mode flags are rejected (`rc=2`).
- Built all 10 targets under `build/v0.5.1/` (`sm_61, sm_75, sm_86, sm_89, sm_120` and `gfx1030, gfx1031, gfx1100, gfx1101, gfx1201`) with **`0` register/scratch/VGPR/SGPR spills**, `wave=32`, and **`0` unmasked CUDA warp collectives** ([`compile-matrix.json`](receipts/p1/compile-matrix.json)).

## 3. Dual-Backend Runtime Parity ([`transcode-parity.json`](receipts/p1/transcode-parity.json))
- **`GTX 1070 FE` (`cuda/sm_61`, `Qwen3.5-9B-idp-v2-v0.5.1.pdx`, `32K`):** `32/32` prompt bit-exact greedy (`K=0 == Hot K=6 == v1 reference`), `27/27` zero-diff rollbacks (`128, 1024, 4096`), `alloc=1, free=1`, `0 B` timed H2D / `40 B/step` D2H.
- **`RX 6900 XT` (`hip/gfx1030`, `Qwen3.5-9B-idp-v2-v0.5.1.pdx`, `32K`):** `32/32` prompt bit-exact greedy, `27/27` zero-diff rollbacks (`128, 1024, 4096`), `alloc=1, free=1`, `0 B` timed H2D / `40 B/step` D2H.
- **`RX 6900 XT` (`hip/gfx1030`, `Qwen3.5-27B-idp-v2-v0.5.1.pdx`, `64K`):** `32/32` prompt bit-exact greedy, `27/27` zero-diff rollbacks (`128, 1024, 65536` wrap), `alloc=1, free=1`, `0 B` timed H2D / `40 B/step` D2H.
- **`RX 6900 XT` (`Qwen4-35B-A3B-idp-v2-v0.5.pdx` + `.pdxe`):** Non-regression `8/8` greedy (`K=0 == Hot K=6`) + `9/9` `65536` wrap rollbacks (`PASS`).

## 4. Cold Archival & Live `llama-swap` Cutover ([`cutover-postflight.json`](receipts/p1/cutover-postflight.json))
- Archived retired `Qwen3.5-9B-idp-v1-v0.2.pdx` and `Qwen3.5-27B-idp-v1-v0.3.pdx` to HDD cold storage with strict `SHA256SUMS` verification (`OK`) and removed active NVMe `.pdx v1` copies.
- Installed `v0.5.1` unified binaries, profiles, `paradox-probe v0.2.1`, and `manifests/models.json` side-by-side (preserving `v0.3.0` and `v0.4.1` untouched) and switched `paradox-engine-current -> paradox-engine-v0.5.1`.
- Cut over `llama-swap.yaml` (`Qwen3.5-9B-pdx`, `Qwen3.5-27B-pdx`, and `Qwen4-35B-A3B-pdx` with `--coexist`; `bonsai-2.5-27b` untouched) after backing up `llama-swap.yaml.bak-pre-v0.5.1`.
- Live smoke verification:
  - `Qwen3.5-9B-pdx` (`T=0.6, top_p=0.95`): `HTTP 200`, `291.54 tok/s`, evict `94.31 ms`
  - `Qwen3.5-27B-pdx` (`T=0.6, top_p=0.95`): `HTTP 200`, `118.09 tok/s`, evict `186.81 ms`
  - `Qwen4-35B-A3B-pdx` (Thinking `T=1.0` & Non-Thinking `T=0.7`): `HTTP 200`, `171.97` / `241.6 tok/s`, evict `206.22 ms`
  - `bonsai-2.5-27b`: `HTTP 200` (`OK`), evict `120.45 ms`
  - Post-unload: `running: []`, `0 B` Radeon worker VRAM, `0 B` Radeon worker GTT.
