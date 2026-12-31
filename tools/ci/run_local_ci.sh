#!/usr/bin/env bash
# Local GitHub Actions CI parity runner for paradox-engine.
# Uses pre-baked Ubuntu 24.04 (paradox-ci-noble:*) containers by default so
# compiler versions (Clang 18, g++-14, ROCm 7.2.4, CUDA 12.9) match ci.yml
# while mounting the repository read-only with networking disabled.
set -euo pipefail
export LC_ALL=C

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
ALL_CUDA_ARCHES="sm_61,sm_75,sm_86,sm_89,sm_120"
ALL_ROCM_ARCHES="gfx1030,gfx1031,gfx1100,gfx1101,gfx1201"

HOST_IMAGE="${PARADOX_CI_HOST_IMAGE:-paradox-ci-noble:host}"
ROCM_IMAGE="${PARADOX_CI_ROCM_IMAGE:-paradox-ci-noble:rocm724}"
CUDA_IMAGE="${PARADOX_CI_CUDA_IMAGE:-paradox-ci-noble:cuda129}"

usage() {
    cat <<'EOF'
Usage: tools/ci/run_local_ci.sh [OPTIONS]

Run GitHub Actions CI checks locally with Ubuntu 24.04 container parity.

Actions (combine as needed; default when none given: --host --fuzz):
  --build-images [TARGET]  Build local CI Docker images: host | rocm | cuda | all (default: all)
  --host                   Run manifest check, v93/v94 C++/Python checks, and Rust UI tests
  --fuzz                   Run all 3 ASan/UBSan + libFuzzer gates (run_fuzz, run_image_fuzz, run_retrieval_fuzz)
  --fast                   Shorthand for --host --fuzz --fuzz-runs 1000
  --cuda [ARCHES]          Build & audit CUDA arches (default: all -> sm_61,sm_75,sm_86,sm_89,sm_120)
  --rocm [ARCHES]          Build & audit ROCm arches (default: all -> gfx1030,gfx1031,gfx1100,gfx1101,gfx1201)
  --all                    Run --host --fuzz --cuda all --rocm all (full ci.yml mirror)

Options:
  --docker                 Run inside paradox-ci-noble:* Docker images (default)
  --native                 Run directly on host toolchain (faster, no Ubuntu 24.04 parity)
  --fuzz-runs N            Override FUZZ_RUNS for libFuzzer gates (default: 250000)
  --jobs N                 Parallel build jobs (default: nproc capped at 16)
  --memory SIZE            Memory cap with 0 swap for CUDA/ROCm builds (default: 32g)
  --work-dir DIR           Use a persistent scratch build directory instead of mktemp
  --keep-work              Preserve temporary scratch directory on exit
  -h, --help               Show this help

The CUDA and ROCm lanes honor PARADOX_QUALIFY and PARADOX_REPRODUCIBLE.
Use separate --work-dir paths for normal and reproducible builds.
EOF
}

default_jobs="$(nproc 2>/dev/null || echo 4)"
if (( default_jobs > 16 )); then default_jobs=16; fi

build_images=""
run_host=0
run_fuzz=0
cuda_arches=""
rocm_arches=""
use_docker=1
fuzz_runs="${FUZZ_RUNS:-250000}"
jobs="${CI_JOBS:-$default_jobs}"
mem_limit="${CI_MEMORY_LIMIT:-32g}"
work_dir=""
keep_work=0
any_action=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-images)
            any_action=1
            if [[ $# -ge 2 && "$2" != --* ]]; then
                build_images="$2"
                shift 2
            else
                build_images="all"
                shift
            fi
            ;;
        --host)
            any_action=1
            run_host=1
            shift
            ;;
        --fuzz)
            any_action=1
            run_fuzz=1
            shift
            ;;
        --fast)
            any_action=1
            run_host=1
            run_fuzz=1
            fuzz_runs=1000
            shift
            ;;
        --cuda)
            any_action=1
            if [[ $# -ge 2 && "$2" != --* ]]; then
                cuda_arches="$2"
                shift 2
            else
                cuda_arches="all"
                shift
            fi
            ;;
        --rocm)
            any_action=1
            if [[ $# -ge 2 && "$2" != --* ]]; then
                rocm_arches="$2"
                shift 2
            else
                rocm_arches="all"
                shift
            fi
            ;;
        --all)
            any_action=1
            run_host=1
            run_fuzz=1
            cuda_arches="all"
            rocm_arches="all"
            shift
            ;;
        --docker)
            use_docker=1
            shift
            ;;
        --native)
            use_docker=0
            shift
            ;;
        --fuzz-runs)
            fuzz_runs="${2:?missing value for --fuzz-runs}"
            shift 2
            ;;
        --jobs)
            jobs="${2:?missing value for --jobs}"
            shift 2
            ;;
        --memory)
            mem_limit="${2:?missing value for --memory}"
            shift 2
            ;;
        --work-dir)
            work_dir="${2:?missing value for --work-dir}"
            keep_work=1
            shift 2
            ;;
        --keep-work)
            keep_work=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "$fuzz_runs" =~ ^[0-9]+$ || ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --fuzz-runs must be a non-negative integer and --jobs must be positive" >&2
    exit 2
fi

if [[ ! "$mem_limit" =~ ^[1-9][0-9]*[mMgG]$ ]]; then
    echo "error: --memory must match <N>m or <N>g (e.g. 32g)" >&2
    exit 2
fi
mem_limit_systemd="${mem_limit^^}"

assert_workstation_idle() {
    if [[ "${CI_ALLOW_ACTIVE_INFERENCE:-0}" == "1" ]]; then
        return 0
    fi
    local url="${LLAMA_SWAP_URL-http://127.0.0.1:18080}"
    if [[ -z "$url" ]]; then
        return 0
    fi
    python3 - "$url" <<'PY'
import json, sys, urllib.error, urllib.request

url = sys.argv[1].rstrip("/") + "/running"
try:
    with urllib.request.urlopen(url, timeout=2) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
except urllib.error.HTTPError as exc:
    sys.exit(f"error: inference status probe failed ({url} -> HTTP {exc.code})")
except urllib.error.URLError as exc:
    if isinstance(exc.reason, ConnectionRefusedError):
        # No local llama-swap router listening on loopback.
        sys.exit(0)
    sys.exit(f"error: inference status probe failed ({url}: {exc.reason})")
except Exception as exc:
    sys.exit(f"error: failed to parse inference status from {url}: {exc}")

running = data.get("running") if isinstance(data, dict) else None
if running:
    sys.exit(
        f"error: active local inference detected at {url} ({running}); "
        "wait for idle or set CI_ALLOW_ACTIVE_INFERENCE=1 to override."
    )
PY
}

run_guarded_native() {
    if command -v systemd-run >/dev/null 2>&1 \
        && systemd-run --user --scope --quiet --property="MemoryMax=${mem_limit_systemd}" --property=MemorySwapMax=0 true 2>/dev/null; then
        systemd-run --user --scope --quiet \
            --property="MemoryMax=${mem_limit_systemd}" \
            --property=MemorySwapMax=0 \
            --property=KillMode=control-group \
            "$@"
    elif [[ "${CI_ALLOW_UNGUARDED_NATIVE:-0}" == "1" ]]; then
        "$@"
    else
        echo "error: unable to enforce MemoryMax=${mem_limit_systemd}/MemorySwapMax=0 via systemd-run --user --scope for --native CUDA/ROCm builds." >&2
        echo "Use --docker (enforces --memory=${mem_limit} --memory-swap=${mem_limit}) or set CI_ALLOW_UNGUARDED_NATIVE=1 to override." >&2
        exit 1
    fi
}

if [[ "$any_action" -eq 0 ]]; then
    run_host=1
    run_fuzz=1
fi

if [[ "$cuda_arches" == "all" ]]; then cuda_arches="$ALL_CUDA_ARCHES"; fi
if [[ "$rocm_arches" == "all" ]]; then rocm_arches="$ALL_ROCM_ARCHES"; fi

docker_build_cmd() {
    if docker buildx version >/dev/null 2>&1; then
        docker build --platform linux/amd64 "$@"
    else
        DOCKER_BUILDKIT=0 docker build --platform linux/amd64 "$@"
    fi
}

ensure_docker() {
    command -v docker >/dev/null 2>&1 || { echo "error: docker not found in PATH" >&2; exit 127; }
}

ensure_image() {
    local img="$1"
    if ! docker image inspect "$img" >/dev/null 2>&1; then
        echo "error: Docker image '$img' not found. Build it first with:" >&2
        echo "  tools/ci/run_local_ci.sh --build-images all" >&2
        exit 1
    fi
}

if [[ -n "$build_images" ]]; then
    ensure_docker
    case "$build_images" in
        host)
            docker_build_cmd -t "$HOST_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-host" "$REPO/tools/ci"
            ;;
        rocm)
            docker_build_cmd -t "$HOST_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-host" "$REPO/tools/ci"
            docker_build_cmd -t "$ROCM_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-rocm724" "$REPO/tools/ci"
            ;;
        cuda)
            docker_build_cmd -t "$HOST_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-host" "$REPO/tools/ci"
            docker_build_cmd -t "$CUDA_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-cuda129" "$REPO/tools/ci"
            ;;
        all)
            docker_build_cmd -t "$HOST_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-host" "$REPO/tools/ci"
            docker_build_cmd -t "$ROCM_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-rocm724" "$REPO/tools/ci"
            docker_build_cmd -t "$CUDA_IMAGE" -f "$REPO/tools/ci/Dockerfile.noble-cuda129" "$REPO/tools/ci"
            ;;
        *)
            echo "error: invalid --build-images target '$build_images' (expected host|rocm|cuda|all)" >&2
            exit 2
            ;;
    esac
fi

if [[ "$run_host" -eq 0 && "$run_fuzz" -eq 0 && -z "$cuda_arches" && -z "$rocm_arches" ]]; then
    exit 0
fi

created_work=0
if [[ -n "$work_dir" ]]; then
    mkdir -p "$work_dir"
    work="$(realpath -e -- "$work_dir")"
else
    work="$(mktemp -d "${TMPDIR:-/tmp}/paradox-local-ci.XXXXXXXX")"
    created_work=1
fi

cleanup() {
    if [[ "$created_work" -eq 1 && "$keep_work" -eq 0 ]]; then
        rm -rf -- "$work"
    elif [[ "$keep_work" -eq 1 ]]; then
        echo "Preserved local CI work directory: $work"
    fi
}
trap cleanup EXIT

run_host_steps_docker() {
    ensure_docker
    ensure_image "$HOST_IMAGE"

    local extra_mounts=()
    if [[ "$run_host" -eq 1 ]]; then
        command -v rustc >/dev/null 2>&1 || { echo "error: rustc required on host to mount sysroot for UI tests" >&2; exit 127; }
        command -v cargo >/dev/null 2>&1 || { echo "error: cargo required on host to vendor UI crates" >&2; exit 127; }
        local rust_sysroot
        rust_sysroot="$(rustc --print sysroot)"
        mkdir -p "$work/vendor"
        if ! cargo vendor --manifest-path "$REPO/ui/Cargo.toml" --frozen --versioned-dirs "$work/vendor" >/dev/null; then
            echo "error: offline cargo vendor failed; warm the local Cargo cache first with:" >&2
            echo "  cargo fetch --locked --manifest-path ui/Cargo.toml" >&2
            exit 1
        fi
        extra_mounts+=(
            --mount "type=bind,src=$rust_sysroot,dst=/opt/rust,readonly"
            --mount "type=bind,src=$work/vendor,dst=/vendor,readonly"
        )
    fi

    echo "=== [docker:$HOST_IMAGE] Host / Fuzz / UI Gate (run_host=$run_host run_fuzz=$run_fuzz fuzz_runs=$fuzz_runs) ==="
    docker run --rm --platform linux/amd64 --network none \
        --user "$(id -u):$(id -g)" \
        --env "RUN_HOST=$run_host" \
        --env "RUN_FUZZ=$run_fuzz" \
        --env "FUZZ_RUNS=$fuzz_runs" \
        --env "CI_JOBS=$jobs" \
        --env "TMPDIR=/work/tmp" \
        --mount "type=bind,src=$REPO,dst=/src,readonly" \
        --mount "type=bind,src=$work,dst=/work" \
        "${extra_mounts[@]}" \
        --workdir /src \
        "$HOST_IMAGE" \
        /bin/bash -euo pipefail -c '
            mkdir -p /work/tmp /work/bin /work/fuzz /work/fuzz-img
            if [[ "$RUN_HOST" -eq 1 ]]; then
                echo "--- [1] Manifest, schema & provenance validation ---"
                python3 /src/tools/ci/check_manifests.py --repo-root /src
                python3 /src/tools/ci/check_provenance.py --self-test

                echo "--- [2] v93/v94 C++ & Python checks ---"
                CXX_BIN="$(command -v g++ || command -v g++-14)"
                "$CXX_BIN" -std=c++20 -Wall -Wextra -Werror -O2 -I/src/csrc/server -isystem /src/csrc/common \
                    /src/tests/v93/client_tag.cpp -o /work/bin/check-client-tag
                /work/bin/check-client-tag
                "$CXX_BIN" -std=c++20 -Wall -Wextra -Werror -O2 -isystem /src/csrc/common \
                    /src/tests/v93/profile.cpp -o /work/bin/check-profile
                (cd /src && /work/bin/check-profile)
                "$CXX_BIN" -std=c++20 -Wall -Wextra -Werror -O2 \
                    /src/tests/v94/canonical_prefill.cpp -o /work/bin/check-prefill
                /work/bin/check-prefill
                "$CXX_BIN" -std=c++20 -Wall -Wextra -Werror -O2 -I/src/csrc/server -isystem /src/csrc/common \
                    /src/tests/v94/retrieval_replay.cpp -o /work/bin/check-retrieval-replay
                python3 - /work/bin/check-retrieval-replay <<PY
import json, subprocess, sys
payload = json.dumps({"source": "KEY A = 7", "retrieval": {"mode": "copy", "ids": ["A"]}, "candidates": ["KEY A = 7"]}) + "\n"
meta = json.loads(subprocess.check_output([sys.argv[1]], input=payload, text=True))
assert meta["verified"] == 1
PY
                "$CXX_BIN" -std=c++20 -Wall -Wextra -Werror -O2 -I/src/csrc/server -isystem /src/csrc/common \
                    /src/tests/v94/host.cpp /src/csrc/server/server.cpp /src/csrc/server/http/*.cpp /src/csrc/server/embeddings.cpp \
                    -pthread -lpcre2-8 -lz -ldl -o /work/bin/check-v94-host
                PDX_TEST_HOST=/work/bin/check-v94-host python3 /src/tests/v94/test_retrieval.py
                PDX_TEST_HOST=/work/bin/check-v94-host python3 /src/tests/v94/test_server_routes.py
                python3 /src/tests/v94/test_provenance.py
                python3 /src/tests/v94/test_pdxh_provenance.py
                python3 /src/tests/v94/test_telemetry_assets.py
                python3 /src/tests/v94/test_qualification_build.py
                if [ -f /src/tests/v93/test_qualification_drivers.py ]; then
                    python3 /src/tests/v93/test_qualification_drivers.py
                fi
                python3 /src/tests/v93/test_probe.py

                echo "--- [3] Rust paradox-ui release tests ---"
                export PATH="/opt/rust/bin:$PATH"
                export CARGO_HOME=/work/cargo
                export CARGO_TARGET_DIR=/work/ui-target
                export HOME=/work/home
                mkdir -p "$CARGO_HOME" "$HOME"
                cat > "$CARGO_HOME/config.toml" <<CARGO
[source.crates-io]
replace-with = "vendored-sources"
[source.vendored-sources]
directory = "/vendor"
CARGO
                (cd /src/ui && cargo test --frozen --release --jobs "$CI_JOBS")
            fi
            if [[ "$RUN_FUZZ" -eq 1 ]]; then
                echo "--- [4] ASan/UBSan + libFuzzer gates (FUZZ_RUNS=$FUZZ_RUNS) ---"
                BUILD_FUZZ_DIR=/work/fuzz FUZZ_RUNS="$FUZZ_RUNS" bash /src/tests/fuzz/run_fuzz.sh
                BUILD_IMG_FUZZ_DIR=/work/fuzz-img FUZZ_RUNS="$FUZZ_RUNS" bash /src/tests/fuzz/run_image_fuzz.sh
                BUILD_FUZZ_DIR=/work/fuzz FUZZ_RUNS="$FUZZ_RUNS" bash /src/tests/fuzz/run_retrieval_fuzz.sh
            fi
        '
}

run_host_steps_native() {
    mkdir -p "$work/tmp" "$work/bin" "$work/fuzz" "$work/fuzz-img"
    if [[ "$run_host" -eq 1 ]]; then
        echo "=== [native] Host & UI Gate ==="
        python3 "$REPO/tools/ci/check_manifests.py" --repo-root "$REPO"
        python3 "$REPO/tools/ci/check_provenance.py" --self-test
        g++ -std=c++20 -Wall -Wextra -Werror -O2 -I"$REPO/csrc/server" -isystem "$REPO/csrc/common" \
            "$REPO/tests/v93/client_tag.cpp" -o "$work/bin/check-client-tag"
        "$work/bin/check-client-tag"
        g++ -std=c++20 -Wall -Wextra -Werror -O2 -isystem "$REPO/csrc/common" \
            "$REPO/tests/v93/profile.cpp" -o "$work/bin/check-profile"
        (cd "$REPO" && "$work/bin/check-profile")
        g++ -std=c++20 -Wall -Wextra -Werror -O2 \
            "$REPO/tests/v94/canonical_prefill.cpp" -o "$work/bin/check-prefill"
        "$work/bin/check-prefill"
        g++ -std=c++20 -Wall -Wextra -Werror -O2 -I"$REPO/csrc/server" -isystem "$REPO/csrc/common" \
            "$REPO/tests/v94/retrieval_replay.cpp" -o "$work/bin/check-retrieval-replay"
        python3 - "$work/bin/check-retrieval-replay" <<'PY'
import json, subprocess, sys
payload = json.dumps({"source": "KEY A = 7", "retrieval": {"mode": "copy", "ids": ["A"]}, "candidates": ["KEY A = 7"]}) + "\n"
meta = json.loads(subprocess.check_output([sys.argv[1]], input=payload, text=True))
assert meta["verified"] == 1
PY
        g++ -std=c++20 -Wall -Wextra -Werror -O2 -I"$REPO/csrc/server" -isystem "$REPO/csrc/common" \
            "$REPO/tests/v94/host.cpp" "$REPO/csrc/server/server.cpp" "$REPO"/csrc/server/http/*.cpp "$REPO/csrc/server/embeddings.cpp" \
            -pthread -lpcre2-8 -lz -ldl -o "$work/bin/check-v94-host"
        PDX_TEST_HOST="$work/bin/check-v94-host" python3 "$REPO/tests/v94/test_retrieval.py"
        PDX_TEST_HOST="$work/bin/check-v94-host" python3 "$REPO/tests/v94/test_server_routes.py"
        python3 "$REPO/tests/v94/test_provenance.py"
        python3 "$REPO/tests/v94/test_pdxh_provenance.py"
        python3 "$REPO/tests/v94/test_telemetry_assets.py"
        python3 "$REPO/tests/v94/test_qualification_build.py"
        if [[ -f "$REPO/tests/v93/test_qualification_drivers.py" ]]; then
            python3 "$REPO/tests/v93/test_qualification_drivers.py"
        fi
        python3 "$REPO/tests/v93/test_probe.py"
        (cd "$REPO/ui" && CARGO_TARGET_DIR="$work/ui-target" cargo test --frozen --release --jobs "$jobs")
    fi
    if [[ "$run_fuzz" -eq 1 ]]; then
        echo "=== [native] ASan/UBSan + libFuzzer Gates (FUZZ_RUNS=$fuzz_runs) ==="
        BUILD_FUZZ_DIR="$work/fuzz" FUZZ_RUNS="$fuzz_runs" bash "$REPO/tests/fuzz/run_fuzz.sh"
        BUILD_IMG_FUZZ_DIR="$work/fuzz-img" FUZZ_RUNS="$fuzz_runs" bash "$REPO/tests/fuzz/run_image_fuzz.sh"
        BUILD_FUZZ_DIR="$work/fuzz" FUZZ_RUNS="$fuzz_runs" bash "$REPO/tests/fuzz/run_retrieval_fuzz.sh"
    fi
}

run_cuda_matrix() {
    local arches="$1"
    assert_workstation_idle
    if [[ "$use_docker" -eq 1 ]]; then
        ensure_docker
        ensure_image "$CUDA_IMAGE"
        echo "=== [docker:$CUDA_IMAGE] CUDA Zero-Spill & Warp-Mask Matrix ($arches, mem=$mem_limit, swap=0) ==="
        docker run --rm --platform linux/amd64 --network none \
            --user "$(id -u):$(id -g)" \
            --memory="$mem_limit" --memory-swap="$mem_limit" \
            --env "ARCHES=$arches" \
            --env PARADOX_QUALIFY --env PARADOX_REPRODUCIBLE \
            --env "CI_JOBS=$jobs" \
            --env NVIDIA_VISIBLE_DEVICES=void \
            --mount "type=bind,src=$REPO,dst=/src,readonly" \
            --mount "type=bind,src=$work,dst=/work" \
            --workdir /src \
            "$CUDA_IMAGE" \
            /bin/bash -euo pipefail -c '
                CUDA_DIR="/usr/local/cuda-12.9"
                "${CUDA_DIR}/bin/nvcc" --version
                IFS="," read -r -a arch_list <<< "$ARCHES"
                for arch in "${arch_list[@]}"; do
                    echo "--- Building & Auditing CUDA ${arch} ---"
                    make -j"$CI_JOBS" CUDA_ROOT="${CUDA_DIR}" CXX_HOST=/usr/bin/g++-14 \
                        PARADOX_BACKEND=cuda PARADOX_ARCH="${arch}" \
                        BUILD_DIR="/work/cuda-${arch}" HOST_OBJ_DIR="/work/host-obj-cuda" \
                        all primitives
                    python3 /src/tools/ci/audit_cuda_spills.py \
                        --cuobjdump "${CUDA_DIR}/bin/cuobjdump" \
                        --arch "${arch}" \
                        --build-dir "/work/cuda-${arch}"
                done
            '
    else
        echo "=== [native] CUDA Zero-Spill & Warp-Mask Matrix ($arches, mem=$mem_limit_systemd, swap=0) ==="
        local cuda_dir="${CUDA_ROOT:-/opt/cuda}"
        [[ -x "$cuda_dir/bin/nvcc" ]] || cuda_dir="/usr/local/cuda"
        IFS="," read -r -a arch_list <<< "$arches"
        for arch in "${arch_list[@]}"; do
            echo "--- Building & Auditing CUDA ${arch} ---"
            run_guarded_native make -C "$REPO" -j"$jobs" CUDA_ROOT="$cuda_dir" \
                PARADOX_BACKEND=cuda PARADOX_ARCH="$arch" \
                BUILD_DIR="$work/cuda-${arch}" HOST_OBJ_DIR="$work/host-obj-cuda" \
                all primitives
            python3 "$REPO/tools/ci/audit_cuda_spills.py" \
                --cuobjdump "$cuda_dir/bin/cuobjdump" \
                --arch "$arch" \
                --build-dir "$work/cuda-${arch}"
        done
    fi
}

run_rocm_matrix() {
    local arches="$1"
    assert_workstation_idle
    if [[ "$use_docker" -eq 1 ]]; then
        ensure_docker
        ensure_image "$ROCM_IMAGE"
        echo "=== [docker:$ROCM_IMAGE] ROCm 7.2.4 Wave32 Zero-Spill Matrix ($arches, mem=$mem_limit, swap=0) ==="
        docker run --rm --platform linux/amd64 --network none \
            --user "$(id -u):$(id -g)" \
            --memory="$mem_limit" --memory-swap="$mem_limit" \
            --env "ARCHES=$arches" \
            --env PARADOX_QUALIFY --env PARADOX_REPRODUCIBLE \
            --env "CI_JOBS=$jobs" \
            --mount "type=bind,src=$REPO,dst=/src,readonly" \
            --mount "type=bind,src=$work,dst=/work" \
            --workdir /src \
            "$ROCM_IMAGE" \
            /bin/bash -euo pipefail -c '
                if [ -x /opt/rocm/bin/hipcc ]; then
                    ROCM_DIR="/opt/rocm"
                else
                    ROCM_DIR="$(dirname "$(dirname "$(ls /opt/rocm-*/bin/hipcc | head -n 1)")")"
                fi
                "${ROCM_DIR}/bin/hipcc" --version
                if [ -d "${ROCM_DIR}/llvm/bin" ]; then
                    LLVM_BIN="${ROCM_DIR}/llvm/bin"
                else
                    LLVM_BIN="${ROCM_DIR}/lib/llvm/bin"
                fi
                IFS="," read -r -a arch_list <<< "$ARCHES"
                for arch in "${arch_list[@]}"; do
                    echo "--- Building & Auditing HIP ${arch} ---"
                    make -j"$CI_JOBS" ROCM_ROOT="${ROCM_DIR}" CXX_HOST=/usr/bin/g++-14 \
                        PARADOX_BACKEND=hip PARADOX_ARCH="${arch}" \
                        BUILD_DIR="/work/hip-${arch}" HOST_OBJ_DIR="/work/host-obj-hip" \
                        all primitives
                    python3 /src/tools/ci/audit_hip_spills.py \
                        --llvm-bin "${LLVM_BIN}" \
                        --arch "${arch}" \
                        --build-dir "/work/hip-${arch}"
                done
            '
    else
        echo "=== [native] ROCm Wave32 Zero-Spill Matrix ($arches, mem=$mem_limit_systemd, swap=0) ==="
        local rocm_dir="${ROCM_ROOT:-/opt/rocm}"
        local llvm_bin="$rocm_dir/lib/llvm/bin"
        [[ -d "$llvm_bin" ]] || llvm_bin="$rocm_dir/llvm/bin"
        IFS="," read -r -a arch_list <<< "$arches"
        for arch in "${arch_list[@]}"; do
            echo "--- Building & Auditing HIP ${arch} ---"
            run_guarded_native make -C "$REPO" -j"$jobs" ROCM_ROOT="$rocm_dir" \
                PARADOX_BACKEND=hip PARADOX_ARCH="$arch" \
                BUILD_DIR="$work/hip-${arch}" HOST_OBJ_DIR="$work/host-obj-hip" \
                all primitives
            python3 "$REPO/tools/ci/audit_hip_spills.py" \
                --llvm-bin "$llvm_bin" \
                --arch "$arch" \
                --build-dir "$work/hip-${arch}"
        done
    fi
}

if [[ "$run_host" -eq 1 || "$run_fuzz" -eq 1 ]]; then
    if [[ "$use_docker" -eq 1 ]]; then
        run_host_steps_docker
    else
        run_host_steps_native
    fi
fi

if [[ -n "$cuda_arches" ]]; then
    run_cuda_matrix "$cuda_arches"
fi

if [[ -n "$rocm_arches" ]]; then
    run_rocm_matrix "$rocm_arches"
fi

echo "=== Local CI completed cleanly ==="
