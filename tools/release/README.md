# Ubuntu 22.04 release tarballs

Run from a checkout on a Linux x86-64 host with Docker access. The build uses
digest-pinned Ubuntu 22.04 images, a signed Ubuntu package snapshot, CUDA
12.9.2, and SHA-256-pinned ROCm Core SDK 10.2.0 wheels containing HIP 7.17.0.
The compiler containers run with networking disabled and the source mounted
read-only. They cross-compile the five CUDA and five HIP targets without GPUs.

## Scope Boundaries

1. **Clean-checkout runner build:** `make PARADOX_BACKEND=<cuda|hip> PARADOX_ARCH=<target> all primitives` compiles `paradox-run` and `paradox-primitives` with zero external evaluation panels or qualification scripts required.
2. **Release-kit packaging (`tools/release/build_release_tarballs.sh`):** Builds all 4 reproducible Ubuntu 22.04 LTS tarballs (engine + probe kit for CUDA and ROCm) using the 4 external evaluation panels verified by SHA-256 below.
3. **Internal qualification harnesses (`tools/v8/`):** Require local model artifacts, `.pdxv` sidecars, and physical GPUs; they are not required for building or packaging the engine binary.

## Four Verified External Evaluation Panels

All four panels are parameterized (positional arguments `[PANEL_QWEN4] [PANEL_MUSE] [PANEL_9B] [PANEL_27B]` or env vars `PANEL_QWEN4`, `PANEL_MUSE`, `PANEL_9B`, `PANEL_27B`) and verified by `sha256sum --strict --check` before any container launches:

| Panel | Default Checkout Path | SHA-256 |
|---|---|---|
| `panel_9b.bin` | `eval/panel_64x256.bin` | `078f57ec92b486c0718d3fa0a9d56fada080e7bf591d20cf7324a7655c9d18d0` |
| `panel_27b.bin` | `eval/v3_p0/panel_64x256.bin` | `e2540be1f5a005789801acf77c30e1755166dce6690ce646e83f6f38cdcb0b74` |
| `panel_qwen4.bin` | `.p0-cache/v0.5/panel_64x256.bin` | `06fa78217a1226b688f01ee7d90204d74a70e6303dcd8c851aab41463043cd45` |
| `panel_muse.bin` | `.p0-cache/v0.8/panel_64x256.bin` | `052033f078cd87206165cd4982208e86217ec4d130817d3cb31fb0770e1bdb8d` |

From a fresh checkout without untracked panels, extract all four from a published probe kit and pass them in:

```sh
gh release download v0.8.0 --repo s1mply-parad0x1cal/paradox-engine \
  --pattern paradox-probe-v0.2.7-v0.8.0-linux-x86_64-rocm.tar.gz
for p in panel_9b.bin panel_27b.bin panel_qwen4.bin panel_muse.bin; do
  tar -xOf paradox-probe-v0.2.7-v0.8.0-linux-x86_64-rocm.tar.gz \
    "paradox-probe-v0.2.7-rocm/panels/$p" > "$p"
done
RELEASE_JOBS=4 tools/release/build_release_tarballs.sh v0.8.1 build/lts-release \
  panel_qwen4.bin panel_muse.bin panel_9b.bin panel_27b.bin
(cd build/lts-release && sha256sum --strict -c SHA256SUMS)
```

To verify all 4 panel SHA-256 digests without invoking Docker:

```sh
VERIFY_PANELS_ONLY=1 tools/release/build_release_tarballs.sh v0.8.1 /tmp/unused \
  panel_qwen4.bin panel_muse.bin panel_9b.bin panel_27b.bin
```

The engine archives retain `bin/<backend>-<arch>/paradox-run`. Probe kits also
include `paradox-primitives`, the probe CLI and the four panels. Each staged
tree must pass the ELF audit before packaging. Its `elf-portability.json`
lists the dynamic dependencies and symbol versions for every ELF. Release mode
enforces `GLIBC_2.35` and `GLIBCXX_3.4.30`. The Radeon executables require a
compatible host-provided HIP runtime exposing `libamdhip64.so.7`.

CUDA compilation uses stable intermediate filenames and a stable seed per
object. Archive order, ownership and timestamps are normalized. `SOURCE_DATE_EPOCH`
defaults to the checkout's HEAD commit time. Use the same source tree, panels,
and epoch to reproduce an archive. The output includes per-archive
`.tar.gz.SHA256SUMS` files and a combined `SHA256SUMS`.

To inspect local builds while reporting ABI requirements above the release
ceiling, run the checker in report-only mode. Forbidden dependencies and
build-host search paths still fail audit.

```sh
python3 tools/check_elf_portability.py --report-only build/v0.8/
```
