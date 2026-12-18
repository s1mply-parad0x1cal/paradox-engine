# Ubuntu 22.04 release tarballs

Run from a checkout on a Linux x86-64 host with Docker access. The build uses
digest-pinned Ubuntu 22.04 images, a signed Ubuntu package snapshot, CUDA
12.9.2, and SHA-256-pinned ROCm Core SDK 10.2.0 wheels containing HIP 7.17.0.
The compiler containers run with networking disabled and the source mounted
read-only. They cross-compile the five CUDA and five HIP targets without GPUs.

```sh
RELEASE_JOBS=4 tools/release/build_release_tarballs.sh v0.5.3 build/lts-release
(cd build/lts-release && sha256sum --strict -c SHA256SUMS)
```

The Qwen4 panel defaults to `.p0-cache/v0.5/panel_64x256.bin` and the Muse-Glimmer-30B
panel defaults to `.p0-cache/v0.8/panel_64x256.bin`. A fresh checkout can extract
the same panels from the published probe kit and supply them as the third and
fourth arguments. The script checks both pinned SHA-256 digests before building.

```sh
gh release download v0.8.0 --repo s1mply-parad0x1cal/paradox-engine \
  --pattern paradox-probe-v0.2.7-v0.8.0-linux-x86_64-rocm.tar.gz
tar -xOf paradox-probe-v0.2.7-v0.8.0-linux-x86_64-rocm.tar.gz \
  paradox-probe-v0.2.7-rocm/panels/panel_qwen4.bin > panel_qwen4.bin
tar -xOf paradox-probe-v0.2.7-v0.8.0-linux-x86_64-rocm.tar.gz \
  paradox-probe-v0.2.7-rocm/panels/panel_muse.bin > panel_muse.bin
tools/release/build_release_tarballs.sh v0.8.0 build/lts-release panel_qwen4.bin panel_muse.bin
```

The engine archives retain `bin/<backend>-<arch>/paradox-run`. Probe kits also
include `paradox-primitives`, the probe CLI and the four panels. Each staged
tree must pass the ELF audit before packaging. Its `elf-portability.json`
lists the dynamic dependencies and symbol versions for every ELF. Release mode
enforces `GLIBC_2.35` and `GLIBCXX_3.4.30`. The Radeon executables require a
compatible host-provided HIP runtime exposing `libamdhip64.so.7`.

CUDA compilation uses stable intermediate filenames and a stable seed per
object. Archive order, ownership and timestamps are normalized. `SOURCE_DATE_EPOCH`
defaults to the checkout's HEAD commit time. Use the same source tree, panel,
and epoch to reproduce an archive. The output includes per-archive
`.tar.gz.SHA256SUMS` files and a combined `SHA256SUMS`.

To inspect local builds while reporting ABI requirements above the release
ceiling, run the checker in report-only mode. Forbidden dependencies and
build-host search paths still fail audit.

```sh
python3 tools/check_elf_portability.py --report-only build/v0.5.3-check/
```
