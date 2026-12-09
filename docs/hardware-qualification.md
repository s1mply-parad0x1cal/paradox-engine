# Hardware Qualification Guide (`L1` Cross-Compiled -> `L6` Physically Qualified)

Paradox Engine compiles a unified zero-spill `.pdx v2` kernel tile union across **10 explicit GPU architectures** (`PARADOX_ARCH=native` is forbidden):

- **NVIDIA CUDA:** `sm_61` (`L6`), `sm_75` (`L1`), `sm_86` (`L1`), `sm_89` (`L1`), `sm_120` (`L1`)
- **AMD HIP (Wave32):** `gfx1030` (`L6`), `gfx1031` (`L1`), `gfx1100` (`L1`), `gfx1101` (`L1`), `gfx1201` (`L1`)

All 10 targets pass automated static ISA verification (`0` register/LDS/local-memory spills and `0` unmasked CUDA warp collectives), **but** an architecture is only promoted from `L1` (`Cross-Compiled`) to `L3` (`Bringup & Operator Parity`) or `L6` (`End-to-End Silicon Qualified`) in `profiles/<arch>.json` and `README.md` once on-silicon `paradox-probe` receipts are verified.

---

## Tier Definitions

| Tier | Requirements Verified by `paradox-probe` |
|---|---|
| **`L1` (`Cross-Compiled`)** | Compiles cleanly with `0` register/scratch/LDS spills and `0` unmasked CUDA warp collectives. |
| **`L3` (`Bringup & Operators`)** | Passes `paradox-probe --suite bringup` (`stage0_inventory`, `stage1_primitives`, `stage2_microbench`) on physical hardware with `0` primitive mismatches and `alloc=1, free=1`. |
| **`L6` (`Physically Qualified`)** | Passes `L3` plus `stage3_operators` and `stage4_qualify` on at least one qualified `.pdx v2` release artifact (`0` greedy `K=0` vs `Hot K=6` divergences, `27/27` forced rollbacks, `0 B` post-init VRAM/GTT growth, and `alloc=1, free=1`). |

---

## Running `paradox-probe` on an `L1` GPU

1. **Download the matching prebuilt probe kit** from [GitHub Releases](https://github.com/s1mply-parad0x1cal/paradox-engine/releases/latest) (or build from source with `make -j8 PARADOX_BACKEND=<cuda|hip> PARADOX_ARCH=<arch> all primitives`):
   ```sh
   sha256sum --strict -c SHA256SUMS
   tar -xzf paradox-probe-*-linux-x86_64-<cuda|rocm>.tar.gz
   cd paradox-probe-*
   ```

2. **Step 1 — Zero-Model Hardware Bringup (`L1 -> L3`, `< 30 seconds`, `0` model downloads):**
   ```sh
   ./paradox-probe --device auto --suite bringup --out-dir ./probe-runs
   ```

3. **Step 2 — Full `.pdx v2` Silicon Qualification (`L3 -> L6`, requires `Qwen3.5-9B` for `>= 8 GiB` VRAM or `27B` / `35B-A3B` for `>= 16 GiB` VRAM):**
   ```sh
   hf download s1mply-parad0x1cal/Qwen3.5-9B-IDP-PDX \
     --revision 7d5059b02ea597195687676ec2ea9cc7ecbb7400 \
     --local-dir ./models
   (cd ./models && sha256sum --strict -c SHA256SUMS)

   ./paradox-probe --device auto --models-dir ./models \
     --stages stage0_inventory,stage1_primitives,stage2_microbench,stage3_operators,stage4_qualify \
     --out-dir ./probe-runs
   ```

---

## Privacy & Redaction Guarantee

`paradox-probe` (`>= v0.2.1`) automatically strips local OS usernames, `$HOME` paths, hostnames, and raw GPU UUIDs/serial numbers before writing JSON receipts and `.zip` bundles, and runs an automated self-scan refusing to emit a bundle if any local identifier leaks. You can inspect the generated `.zip` contents directly with `unzip -l probe-qualify.zip` and `unzip -p probe-qualify.zip summary.json` before submitting via the **Hardware Qualification Receipt** GitHub Issue template.
