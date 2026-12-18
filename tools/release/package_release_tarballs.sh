#!/usr/bin/env bash
# Run inside the pinned toolchain container with /src, /work and /inputs mounted.
set -euo pipefail
export LC_ALL=C TZ=UTC
umask 022

backend=$1
version=$2
case "$backend" in
    cuda)
        vendor=cuda
        architectures=(sm_61 sm_75 sm_86 sm_89 sm_120)
        compiler=(CUDA_ROOT=/usr/local/cuda)
        ;;
    hip)
        vendor=rocm
        architectures=(gfx1030 gfx1031 gfx1100 gfx1101 gfx1201)
        sdk=/opt/rocm-sdk/_rocm_sdk_devel
        bitcode="$sdk/lib/llvm/amdgcn/bitcode"
        if [[ ! -d $bitcode && -d "$sdk/amdgcn/bitcode" ]]; then
            bitcode="$sdk/amdgcn/bitcode"
        fi
        export ROCM_PATH="$sdk" HIP_PATH="$sdk" HIP_CLANG_PATH="$sdk/lib/llvm/bin" HIP_DEVICE_LIB_PATH="$bitcode"
        export CPATH="$sdk/include${CPATH:+:$CPATH}"
        export LD_LIBRARY_PATH="/opt/rocm-sdk/_rocm_sdk_core/lib:/opt/rocm-sdk/_rocm_sdk_core/lib/llvm/lib"
        export HIPCC_COMPILE_FLAGS_APPEND="--rocm-path=$sdk --rocm-device-lib-path=$bitcode"
        export HIPCC_LINK_FLAGS_APPEND="--rocm-path=$sdk"
        "$sdk/bin/hipcc" --version | grep -F 'HIP version: 7.17.'
        compiler=("ROCM_ROOT=$sdk")
        ;;
    *) echo "Unknown release backend: $backend" >&2; exit 2 ;;
esac
test "$(getconf GNU_LIBC_VERSION)" = 'glibc 2.35'

probe_version=$(python3 tools/paradox-probe --version)
probe_version=${probe_version#paradox-probe }
engine="paradox-engine-$version-$vendor"
probe="paradox-probe-v$probe_version-$vendor"
stage=/work/stage
dist=/work/dist
mkdir -p "$stage" "$dist"

for arch in "${architectures[@]}"; do
    target="$backend-$arch"
    build="/work/build/$target"
    make -j"$RELEASE_JOBS" PARADOX_BACKEND="$backend" PARADOX_ARCH="$arch" \
        PARADOX_REPRODUCIBLE=1 BUILD_DIR="$build" CXX_HOST=/usr/bin/g++ "${compiler[@]}" all primitives
    install -Dm755 "$build/paradox-run" "$stage/$engine/bin/$target/paradox-run"
    install -Dm755 "$build/paradox-run" "$stage/$probe/bin/$target/paradox-run"
    install -Dm755 "$build/paradox-primitives" "$stage/$probe/bin/$target/paradox-primitives"
done

for tree in "$engine" "$probe"; do
    install -m644 LICENSE NOTICE README.md "$stage/$tree/"
    install -Dm644 manifests/models.json "$stage/$tree/manifests/models.json"
    mkdir -p "$stage/$tree/profiles"
    install -m644 profiles/*.json "$stage/$tree/profiles/"
done
install -Dm644 tools/llama_swap_pdx.py "$stage/$engine/tools/llama_swap_pdx.py"
install -Dm755 tools/cold_mirror.py "$stage/$engine/tools/cold_mirror.py"
install -Dm644 manifests/upstream_preservation.json "$stage/$engine/manifests/upstream_preservation.json"
install -Dm644 manifests/embeddinggemma-2-probe.json "$stage/$probe/manifests/embeddinggemma-2-probe.json"
install -Dm644 manifests/upstream_preservation.json "$stage/$probe/manifests/upstream_preservation.json"
install -Dm755 tools/paradox-probe "$stage/$probe/paradox-probe"
install -Dm644 eval/panel_64x256.bin "$stage/$probe/panels/panel_9b.bin"
install -Dm644 eval/v3_p0/panel_64x256.bin "$stage/$probe/panels/panel_27b.bin"
install -Dm644 /inputs/panel_qwen4.bin "$stage/$probe/panels/panel_qwen4.bin"
install -Dm644 /inputs/panel_muse.bin "$stage/$probe/panels/panel_muse.bin"

for tree in "$engine" "$probe"; do
    receipt="$stage/$tree/elf-portability.json"
    if ! python3 tools/check_elf_portability.py "$stage/$tree" \
        --max-glibc 2.35 --max-glibcxx 3.4.30 --json "$receipt"; then
        if [[ -f $receipt ]]; then cat "$receipt" >&2; fi
        exit 1
    fi
done

pack() {
    local tree=$1 name=$2
    tar --sort=name --format=gnu --mtime="@$SOURCE_DATE_EPOCH" \
        --owner=0 --group=0 --numeric-owner -C "$stage" -cf - "$tree" |
        gzip -n -9 > "$dist/$name"
    (cd "$dist" && sha256sum -- "$name" > "$name.SHA256SUMS")
}

pack "$engine" "paradox-engine-$version-linux-x86_64-$vendor.tar.gz"
pack "$probe" "paradox-probe-v$probe_version-$version-linux-x86_64-$vendor.tar.gz"
