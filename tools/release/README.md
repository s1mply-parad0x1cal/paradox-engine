# Ubuntu 22.04 release tarballs

Run from a checkout on a Linux x86-64 host with Docker access. The build uses
digest-pinned Ubuntu 22.04 images, a signed Ubuntu package snapshot, CUDA
12.9.2, and SHA-256-pinned ROCm Core SDK 10.2.0 wheels containing HIP 7.17.0.
The compiler containers run with networking disabled and the source mounted
read-only. They cross-compile the five CUDA and five HIP targets without GPUs.

The Wayland UI requires the official x86-64 Linux GNU Rust toolchain on the
build host. Use `rustup toolchain install 1.100.1 --profile minimal` and
`export RUSTUP_TOOLCHAIN=1.100.1` to match this release. Cargo vendors the
crates pinned by `ui/Cargo.lock` before the offline build. Docker must be able
to mount the toolchain returned by `rustc --print sysroot`. The UI links in a
Jammy container with a signed Ubuntu 20.04 snapshot supplying the older
`libm` link interface. This avoids Jammy's GLIBC 2.35 default for `hypotf`.
The kits use the destination system's math library and `libxkbcommon.so.0`.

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

For a release `<TAG>` (such as `v0.9.4`), extract all four panels from a published probe kit and pass them
to the build as external inputs.
Run these Bash commands from the repository root with the GitHub CLI installed.

```bash
set -euo pipefail
TAG=${TAG:-v0.9.4}
PANEL_TAG=${PANEL_TAG:-v0.9.4}
inputs=$(mktemp -d)
kit="paradox-probe-v0.2.8-${PANEL_TAG}-linux-x86_64-rocm.tar.gz"
gh release download "$PANEL_TAG" --repo s1mply-parad0x1cal/paradox-engine \
  --pattern "$kit" --dir "$inputs"
for p in panel_9b.bin panel_27b.bin panel_qwen4.bin panel_muse.bin; do
  tar -xOf "$inputs/$kit" "paradox-probe-v0.2.8-rocm/panels/$p" > "$inputs/$p"
done
panels=("$inputs/panel_qwen4.bin" "$inputs/panel_muse.bin" "$inputs/panel_9b.bin" "$inputs/panel_27b.bin")
VERIFY_PANELS_ONLY=1 tools/release/build_release_tarballs.sh "$TAG" "$inputs" "${panels[@]}"
```

The panel check runs without Docker. To compile, export a clean source tree.
Use the public build commit and epoch from the release evidence for an exact
repeat. For a new local build the defaults below use the current commit.
CUDA line information can include source timestamps, so the export and
packaging steps use the same epoch.

```bash
ref=${BUILD_REF:-HEAD}
epoch=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct "$ref")}
src=$(mktemp -d)
out=$(mktemp -d)
git archive --format=tar --mtime="@$epoch" "$ref" | tar -xf - -C "$src"
SOURCE_DATE_EPOCH="$epoch" RELEASE_JOBS=4 \
  "$src/tools/release/build_release_tarballs.sh" "${TAG:-v0.9.4}" "$out" "${panels[@]}"
(cd "$out" && sha256sum --strict --check SHA256SUMS)
printf 'Verified release archives in %s\n' "$out"
```

Each backend produces an engine and a probe kit for Linux x86-64 (`<TAG>`, e.g. `v0.9.4`).

| Backend | Engine | Probe kit |
|---|---|---|
| CUDA | `paradox-engine-<TAG>-linux-x86_64-cuda.tar.gz` | `paradox-probe-v0.2.8-<TAG>-linux-x86_64-cuda.tar.gz` |
| ROCm | `paradox-engine-<TAG>-linux-x86_64-rocm.tar.gz` | `paradox-probe-v0.2.8-<TAG>-linux-x86_64-rocm.tar.gz` |

The engine archives include `bin/<backend>-<arch>/paradox-run` and the
same CPU-only `bin/paradox-ui` executable. Probe kits also
include `paradox-primitives`, the probe CLI and the four panels. Each staged
tree must pass the ELF audit before packaging. Its `elf-portability.json`
lists the dynamic dependencies and symbol versions for every ELF. Release mode
enforces `GLIBC_2.34` and `GLIBCXX_3.4.30` ceilings. The Radeon executables require a
compatible host-provided HIP runtime exposing `libamdhip64.so.7`.

The host, CUDA and HIP compilers treat warnings as errors. CUDA disables the
legacy target deprecation warning to retain Pascal support. HIP linker occupancy
advisories are separate from compiler warnings and spill checks.
CUDA compilation uses stable intermediate filenames and a stable seed per
object. Archive order, ownership and timestamps are normalized. `SOURCE_DATE_EPOCH`
defaults to the checkout's HEAD commit time. Use the same source tree, panels,
and epoch to reproduce an archive. The output includes per-archive
`.tar.gz.SHA256SUMS` files and a combined `SHA256SUMS`.

To inspect local builds while reporting ABI requirements above the release
ceiling, run the checker in report-only mode. Forbidden dependencies and
build-host search paths still fail audit.

```sh
python3 tools/check_elf_portability.py --report-only build/v0.9/
```

## Telemetry assets for v1.0.0 and later

Publish new large raw telemetry, such as per-iteration traces and profiler
captures, as assets on the corresponding GitHub Release. Keep compact summary
receipts and the telemetry asset index in Git. Preserve the published v0.9.5 and
earlier receipts at their existing paths.

Review and sanitize the contents before packaging telemetry for publication.
Stage the final files outside the checkout and select each asset by basename.
Use names starting with an ASCII letter or digit, with letters, digits, dots,
hyphens and underscores thereafter. End names without a trailing dot.

Set `TELEMETRY_ASSET_DIR` to the directory containing the final files and run
from the checkout root. Substitute the release tag and filenames for your build.

```bash
tag=v1.0.0
index="docs/benchmarks/$tag-telemetry-assets.json"
python3 tools/release/telemetry_assets.py prepare \
  --tag "$tag" --assets-dir "$TELEMETRY_ASSET_DIR" \
  latency-trace.jsonl.gz profiler-capture.tar.gz > "$index"
python3 tools/release/telemetry_assets.py verify \
  --assets-dir "$TELEMETRY_ASSET_DIR" "$index"
```

Commit the generated index. It lists each selected basename, byte count,
SHA-256 digest and GitHub Release download URL in filename order. Upload the
verified files to the matching release with their indexed names. To check
published assets, place local copies in a directory and run `verify` against
the committed index. Both helper commands run offline.
