# Ubuntu 22.04 release tarballs

Run from a checkout on a Linux x86-64 host with Docker access. The build uses
digest-pinned Ubuntu 22.04 images, a signed Ubuntu package snapshot, CUDA
12.9.2, and SHA-256-pinned ROCm Core SDK 10.2.0 wheels containing HIP 7.17.0.
The compiler containers run with networking disabled and the source mounted
read-only. They cross-compile the five CUDA and five HIP targets without GPUs.

Extract the three panels from the published v0.5.3 probe kit. Pass the panel
directory as the third argument. The script checks all three pinned SHA-256
digests before building.

```sh
gh release download v0.5.3 --repo s1mply-parad0x1cal/paradox-engine \
  --pattern paradox-probe-v0.2.2-v0.5.3-linux-x86_64-rocm.tar.gz --pattern SHA256SUMS
sha256sum --ignore-missing --strict -c SHA256SUMS
mkdir -p release-inputs
tar -xzf paradox-probe-v0.2.2-v0.5.3-linux-x86_64-rocm.tar.gz \
  -C release-inputs --strip-components=2 \
  paradox-probe-v0.2.2-rocm/panels/panel_9b.bin \
  paradox-probe-v0.2.2-rocm/panels/panel_27b.bin \
  paradox-probe-v0.2.2-rocm/panels/panel_qwen4.bin
RELEASE_JOBS=4 tools/release/build_release_tarballs.sh v0.5.3 build/lts-release release-inputs
(cd build/lts-release && sha256sum --strict -c SHA256SUMS)
```

The engine archives retain `bin/<backend>-<arch>/paradox-run`. Probe kits also
include `paradox-primitives`, the probe CLI and the three panels. Each staged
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
python3 tools/check_elf_portability.py --report-only build/v0.5.3-check/
```
