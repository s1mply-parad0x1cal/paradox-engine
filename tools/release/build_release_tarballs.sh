#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    echo "Usage: $0 vMAJOR.MINOR.PATCH OUTPUT_DIR [PANEL_QWEN4] [PANEL_MUSE] [PANEL_9B] [PANEL_27B]" >&2
    echo "   Or: PANEL_9B=... PANEL_27B=... PANEL_QWEN4=... PANEL_MUSE=... $0 vMAJOR.MINOR.PATCH OUTPUT_DIR" >&2
    exit 2
}

if [[ $# -lt 2 || $# -gt 6 || ! ${1:-} =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    usage
fi
version=$1
out_dir=$2
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

panel_qwen4=$(realpath -e -- "${3:-${PANEL_QWEN4:-$repo/.p0-cache/v0.5/panel_64x256.bin}}")
panel_muse=$(realpath -e -- "${4:-${PANEL_MUSE:-$repo/.p0-cache/v0.8/panel_64x256.bin}}")
panel_9b=$(realpath -e -- "${5:-${PANEL_9B:-$repo/eval/panel_64x256.bin}}")
panel_27b=$(realpath -e -- "${6:-${PANEL_27B:-$repo/eval/v3_p0/panel_64x256.bin}}")

printf '%s  %s\n' \
    078f57ec92b486c0718d3fa0a9d56fada080e7bf591d20cf7324a7655c9d18d0 "$panel_9b" \
    e2540be1f5a005789801acf77c30e1755166dce6690ce646e83f6f38cdcb0b74 "$panel_27b" \
    06fa78217a1226b688f01ee7d90204d74a70e6303dcd8c851aab41463043cd45 "$panel_qwen4" \
    052033f078cd87206165cd4982208e86217ec4d130817d3cb31fb0770e1bdb8d "$panel_muse" |
    sha256sum --strict --check

if [[ "${VERIFY_PANELS_ONLY:-0}" == "1" ]]; then
    printf 'All 4 external evaluation panels verified.\n'
    exit 0
fi

epoch=${SOURCE_DATE_EPOCH:-$(git -C "$repo" log -1 --format=%ct)}
default_jobs=$(nproc 2>/dev/null || echo 4)
if (( default_jobs > 16 )); then default_jobs=16; fi
jobs=${RELEASE_JOBS:-$default_jobs}
parallel_backends=${PARALLEL_BACKENDS:-0}
repro=${PARADOX_REPRODUCIBLE:-1}
if [[ ! $epoch =~ ^[0-9]+$ || ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "SOURCE_DATE_EPOCH must be nonnegative and RELEASE_JOBS must be positive" >&2
    exit 2
fi
if [[ $parallel_backends != 0 && $parallel_backends != 1 ]]; then
    echo "PARALLEL_BACKENDS must be 0 or 1" >&2
    exit 2
fi

mkdir -p -- "$out_dir"
output=$(realpath -e -- "$out_dir")
work=$(mktemp -d "$output/.paradox-release.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

cuda_image=nvidia/cuda:12.9.2-devel-ubuntu22.04@sha256:ff8bc916e2028aaada10b3ba014b2bc507c46d848834414a758e2511641bb7c3
ubuntu_image=ubuntu:22.04@sha256:b682e31336cc8e0a73ed91ab32b7a95e32591c5ff09994490a20accf9b3600f9
docker_build=(docker build)
if ! docker buildx version >/dev/null 2>&1; then
    docker_build=(env DOCKER_BUILDKIT=0 docker build)
fi

# Resolve only checksummed crates before entering the offline build. Keep Cargo
# configuration, credentials and the working checkout out of the container.
rust_sysroot=$(rustc --print sysroot)
cargo vendor --manifest-path "$repo/ui/Cargo.toml" --locked --versioned-dirs "$work/vendor" >/dev/null

# Build pinned images and paradox-ui first so both engine tarballs can reuse the UI binary.
"${docker_build[@]}" --platform linux/amd64 --tag paradox-release-jammy:ui \
    --file "$repo/tools/release/Dockerfile.ui" "$repo/tools/release"
mkdir -p "$work/ui-build"
docker run --rm --platform linux/amd64 --network none --user "$(id -u):$(id -g)" \
    --env "SOURCE_DATE_EPOCH=$epoch" --env "RELEASE_JOBS=$jobs" --env NVIDIA_VISIBLE_DEVICES=void \
    --mount "type=bind,src=$repo,dst=/src,readonly" \
    --mount "type=bind,src=$rust_sysroot,dst=/opt/rust,readonly" \
    --mount "type=bind,src=$work/vendor,dst=/vendor,readonly" \
    --mount "type=bind,src=$work/ui-build,dst=/work" \
    --workdir /src --entrypoint /bin/bash paradox-release-jammy:ui tools/release/build_ui.sh

for backend in cuda hip; do
    base=$ubuntu_image
    if [[ $backend == cuda ]]; then base=$cuda_image; fi
    image="paradox-release-jammy:$backend"
    "${docker_build[@]}" --platform linux/amd64 --tag "$image" \
        --build-arg "CUDA_IMAGE=$cuda_image" --build-arg "BASE_IMAGE=$base" \
        --build-arg "RELEASE_BACKEND=$backend" \
        --file "$repo/tools/release/Dockerfile.ubuntu2204" "$repo/tools/release"
done

run_backend_container() {
    local backend=$1 bjobs=$2
    local image="paradox-release-jammy:$backend"
    docker run --rm --platform linux/amd64 --network none --user "$(id -u):$(id -g)" \
        --env "SOURCE_DATE_EPOCH=$epoch" --env "RELEASE_JOBS=$bjobs" \
        --env "PARADOX_REPRODUCIBLE=$repro" --env NVIDIA_VISIBLE_DEVICES=void \
        --mount "type=bind,src=$repo,dst=/src,readonly" \
        --mount "type=bind,src=$work,dst=/work" \
        --mount "type=bind,src=$panel_9b,dst=/inputs/panel_9b.bin,readonly" \
        --mount "type=bind,src=$panel_27b,dst=/inputs/panel_27b.bin,readonly" \
        --mount "type=bind,src=$panel_qwen4,dst=/inputs/panel_qwen4.bin,readonly" \
        --mount "type=bind,src=$panel_muse,dst=/inputs/panel_muse.bin,readonly" \
        --workdir /src --entrypoint /bin/bash "$image" tools/release/package_release_tarballs.sh "$backend" "$version"
}

if [[ $parallel_backends == 1 ]]; then
    per_backend_jobs=$(( (jobs + 1) / 2 ))
    run_backend_container cuda "$per_backend_jobs" &
    cuda_pid=$!
    run_backend_container hip "$per_backend_jobs" &
    hip_pid=$!
    rc=0
    wait "$cuda_pid" || rc=$?
    wait "$hip_pid" || rc=$?
    if (( rc != 0 )); then exit "$rc"; fi
else
    for backend in cuda hip; do
        run_backend_container "$backend" "$jobs"
    done
fi

(
    cd "$work/dist"
    sha256sum -- *.tar.gz > SHA256SUMS
    sha256sum --strict --check SHA256SUMS
)
mv -- "$work"/dist/* "$output/"
printf 'Verified release tarballs in %s\n' "$output"
