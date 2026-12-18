#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

if [[ $# -lt 2 || $# -gt 4 || ! ${1:-} =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Usage: $0 vMAJOR.MINOR.PATCH OUTPUT_DIR [PANEL_QWEN4] [PANEL_MUSE]" >&2
    exit 2
fi
version=$1
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
panel=$(realpath -e -- "${3:-$repo/.p0-cache/v0.5/panel_64x256.bin}")
panel_muse=$(realpath -e -- "${4:-$repo/.p0-cache/v0.8/panel_64x256.bin}")
printf '%s  %s\n' \
    06fa78217a1226b688f01ee7d90204d74a70e6303dcd8c851aab41463043cd45 "$panel" \
    052033f078cd87206165cd4982208e86217ec4d130817d3cb31fb0770e1bdb8d "$panel_muse" |
    sha256sum --strict --check

epoch=${SOURCE_DATE_EPOCH:-$(git -C "$repo" log -1 --format=%ct)}
jobs=${RELEASE_JOBS:-4}
if [[ ! $epoch =~ ^[0-9]+$ || ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "SOURCE_DATE_EPOCH must be nonnegative and RELEASE_JOBS must be positive" >&2
    exit 2
fi

mkdir -p -- "$2"
output=$(realpath -e -- "$2")
work=$(mktemp -d "$output/.paradox-release.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

cuda_image=nvidia/cuda:12.9.2-devel-ubuntu22.04@sha256:ff8bc916e2028aaada10b3ba014b2bc507c46d848834414a758e2511641bb7c3
ubuntu_image=ubuntu:22.04@sha256:b682e31336cc8e0a73ed91ab32b7a95e32591c5ff09994490a20accf9b3600f9
docker_build=(docker build)
if ! docker buildx version >/dev/null 2>&1; then
    docker_build=(env DOCKER_BUILDKIT=0 docker build)
fi

for backend in cuda hip; do
    base=$ubuntu_image
    if [[ $backend == cuda ]]; then base=$cuda_image; fi
    image="paradox-release-jammy:$backend"
    "${docker_build[@]}" --platform linux/amd64 --tag "$image" \
        --build-arg "CUDA_IMAGE=$cuda_image" --build-arg "BASE_IMAGE=$base" \
        --build-arg "RELEASE_BACKEND=$backend" \
        --file "$repo/tools/release/Dockerfile.ubuntu2204" "$repo/tools/release"

    docker run --rm --platform linux/amd64 --network none --user "$(id -u):$(id -g)" \
        --env "SOURCE_DATE_EPOCH=$epoch" --env "RELEASE_JOBS=$jobs" --env NVIDIA_VISIBLE_DEVICES=void \
        --mount "type=bind,src=$repo,dst=/src,readonly" \
        --mount "type=bind,src=$work,dst=/work" \
        --mount "type=bind,src=$panel,dst=/inputs/panel_qwen4.bin,readonly" \
        --mount "type=bind,src=$panel_muse,dst=/inputs/panel_muse.bin,readonly" \
        --workdir /src --entrypoint /bin/bash "$image" tools/release/package_release_tarballs.sh "$backend" "$version"
done

(
    cd "$work/dist"
    sha256sum -- *.tar.gz > SHA256SUMS
    sha256sum --strict --check SHA256SUMS
)
mv -- "$work"/dist/* "$output/"
printf 'Verified release tarballs in %s\n' "$output"
