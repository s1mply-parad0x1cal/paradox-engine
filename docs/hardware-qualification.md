# Hardware Qualification Guide (`L1` Cross-Compiled -> `L6` Physically Qualified)

Paradox Engine compiles a unified zero-spill `.pdx v2` kernel tile union across **10 explicit GPU architectures** (`PARADOX_ARCH=native` is forbidden):

- **NVIDIA CUDA:** `sm_61` (`L6`), `sm_75` (`L1`), `sm_86` (`L1`), `sm_89` (`L1`), `sm_120` (`L1`)
- **AMD HIP (Wave32):** `gfx1030` (`L6`), `gfx1201` (`L2`), `gfx1031` (`L1`), `gfx1100` (`L1`), `gfx1101` (`L1`)

All 10 targets pass automated static ISA verification (`0` register/LDS/local-memory spills and `0` unmasked CUDA warp collectives), **but** an architecture is only promoted from `L1` (`Cross-Compiled`) to `L2` (`Silicon Bringup`), `L3`/`L4` (`Operator & Model Qualification`), or `L6` (`Reference Production Qualification`) in `profiles/<arch>.json` and `README.md` once on-silicon `paradox-probe` receipts are verified.

---

## Tier Definitions

| Tier | Requirements Verified by `paradox-probe` |
|---|---|
| **`L1` (`Cross-Compiled`)** | Compiles cleanly with `0` register/scratch/LDS spills and `0` unmasked CUDA warp collectives. |
| **`L2` (`Silicon Bringup`)** | Passes `paradox-probe --suite bringup` (`stage0_inventory`, `stage1_primitives`, `stage2_microbench`) on physical hardware with `7/7` primitive tests at `0`-bit/`0`-ULP parity and `0` post-capture graph allocations. |
| **`L3` (`Operator Rollback`)** | Passes `L2` plus `stage3_operators` (`27/27` bit-exact forced speculative rollbacks and `alloc=1, free=1`). |
| **`L4` (`Model Qualified`)** | Passes `L3` plus `stage4_qualify` on at least one `.pdx v2` release artifact (`0` greedy `K=0` vs `Hot K=6` divergences, `0 B` timed GTT spill, energy telemetry, and `alloc=1, free=1`). |
| **`L6` (`Production Reference`)** | Passes `L4` across all supported tier models at full `32K`/`64K` context plus 50-request `--serve --coexist` stress and loaded-idle power qualification. |

---

## Encoder qualification with probe v0.2.6

For EmbeddingGemma 2, stage 3 checks the projection digest and a single allocation and free. Stage 4 checks synthetic retrieval, cosine ≥0.99999 and unit-norm error ≤1e-5 at all four dimensions. The decoder rollback and generation checks in the table apply to Qwen workers. Only GTX 1070 FE and RX 6900 XT have [measured encoder qualification](v0.7/embeddinggemma2/results.md).

After [downloading and verifying the encoder](v0.7/embeddinggemma2/bundle/README.md), run from the source root. Choose `hip:0` on Radeon.

```sh
tools/paradox-probe --device cuda:0 --suite qualify --bin-dir build/v0.7 \
  --models-dir models/eg2 --models EmbeddingGemma-2-270M-idp-v2-v0.7 --out-dir build/eg2-probe
```

Use `make ui` and `ui/target/release/paradox-ui --both` in the same desktop session to inspect the worker and the probe journal. The UI uses CPU buffers.

## Decoder qualification on an `L1` GPU

1. **Use the matching prebuilt probe kit when available** from [GitHub Releases](https://github.com/s1mply-parad0x1cal/paradox-engine/releases/latest) (or build from source with `make -j8 PARADOX_BACKEND=<cuda|hip> PARADOX_ARCH=<arch> all primitives`):
   ```sh
   sha256sum --strict -c SHA256SUMS
   tar -xzf paradox-probe-*-linux-x86_64-<cuda|rocm>.tar.gz
   cd paradox-probe-*
   ```

2. **Step 1 — Zero-Model Hardware Bringup (`L1 -> L2`, `< 30 seconds`, `0` model downloads):**
   ```sh
   ./paradox-probe --device auto --suite bringup --out-dir ./probe-runs
   ```

3. **Step 2 — Full `.pdx v2` Silicon Qualification (`L2 -> L4+`, `Qwen3.5-2B` for `>= 4 GiB` VRAM, `Qwen3.5-9B` for `>= 8 GiB` VRAM, or `27B` / `35B-A3B` for `>= 16 GiB` VRAM):**
   ```sh
   # 4 GB+ GPU tier (1.72 GiB static 64K arena, 1.01 GB download):
   hf download s1mply-parad0x1cal/Qwen3.5-2B-IDP-PDX \
     --revision 43eb388f41e627e528e0ad8c5da73987a7e34e12 \
     --local-dir ./models
   (cd ./models && sha256sum --strict -c SHA256SUMS)

   ./paradox-probe --device auto --models-dir ./models \
     --stages stage0_inventory,stage1_primitives,stage2_microbench,stage3_operators,stage4_qualify \
     --out-dir ./probe-runs
   ```

   For `8 GiB+` / `16 GiB+` tiers, also download `s1mply-parad0x1cal/Qwen3.5-9B-IDP-PDX` (`rev 7d5059b02ea597195687676ec2ea9cc7ecbb7400`), `s1mply-parad0x1cal/Qwen3.5-27B-IDP-PDX` (`rev db4529ef0c3b2edaed62c5ceea9a9166bb10bc9c`), or `s1mply-parad0x1cal/Qwen4-35B-A3B-IDP-PDX` (`rev b9fd43d3709fe1297aeafcead72d035817dd2f2c`). `paradox-probe v0.2.6` checks the selected models that fit the target GPU's VRAM and marks larger models `unsupported_capacity`.

---

## Privacy & Redaction Guarantee

`paradox-probe` (`>= v0.2.1`) automatically strips local OS usernames, `$HOME` paths, hostnames, and raw GPU UUIDs/serial numbers before writing JSON receipts and `.zip` bundles, and runs an automated self-scan refusing to emit a bundle if any local identifier leaks. You can inspect the generated `.zip` contents directly with `unzip -l probe-qualify.zip` and `unzip -p probe-qualify.zip summary.json` before submitting via the **Hardware Qualification Receipt** GitHub Issue template.
