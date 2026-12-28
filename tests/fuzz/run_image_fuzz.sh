#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${BUILD_IMG_FUZZ_DIR:-${ROOT}/build/v0.8/fuzz_img}"
CXX_FUZZ="${CXX_FUZZ:-clang++}"
FUZZ_RUNS="${FUZZ_RUNS:-250000}"

mkdir -p "${OUT_DIR}/corpus"

if [[ ! -f "${OUT_DIR}/corpus/seed_mm_embed.json" ]]; then
  python3 - "${OUT_DIR}/corpus" <<'PY'
import base64, json, pathlib, sys
from PIL import Image

cdir = pathlib.Path(sys.argv[1])
img = Image.new("RGB", (64, 48))
px = img.load()
for y in range(48):
    for x in range(64):
        px[x, y] = ((x * 4) % 256, (y * 5) % 256, ((x + y) * 3) % 256)

img.save(cdir / "seed.png", format="PNG")
img.save(cdir / "seed.jpg", format="JPEG", quality=90)
img.save(cdir / "seed_vp8l.webp", format="WEBP", lossless=True)
img.save(cdir / "seed_vp8.webp", format="WEBP", lossless=False, quality=85)
uri = "data:image/png;base64," + base64.b64encode((cdir / "seed.png").read_bytes()).decode()
(cdir / "seed_data_uri.txt").write_text(uri)
(cdir / "seed_mm_chat.json").write_text(json.dumps({
    "model": "Muse-Glimmer-30B-idp-v2-v0.8",
    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "Describe"}]}],
}))
(cdir / "seed_mm_embed.json").write_text(json.dumps({
    "model": "EmbeddingGemma-2-270M-idp-v2-v0.7",
    "input": [{"content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "chart"}]}],
}))
PY
fi

needs_rebuild() {
  local bin="$1"
  [[ ! -x "${bin}" ]] && return 0
  [[ "${ROOT}/tests/fuzz/fuzz_image_io.cpp" -nt "${bin}" ]] && return 0
  local hdr
  for hdr in "${ROOT}"/csrc/common/*.h "${ROOT}"/csrc/common/third_party/*.h "${ROOT}"/csrc/server/*.h; do
    [[ -e "${hdr}" && "${hdr}" -nt "${bin}" ]] && return 0
  done
  return 1
}

echo "[1/2] Running ASan+UBSan image_io regression suite..."
if needs_rebuild "${OUT_DIR}/regression_image_io"; then
  "${CXX_FUZZ}" -O2 -g -std=c++20 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -DPDX_REGRESSION_MAIN \
    -I"${ROOT}/csrc/common" -I"${ROOT}/csrc/server" \
    "${ROOT}/tests/fuzz/fuzz_image_io.cpp" \
    -lz -o "${OUT_DIR}/regression_image_io"
fi
"${OUT_DIR}/regression_image_io" "${OUT_DIR}/corpus"

if [[ "${FUZZ_RUNS}" == "0" ]]; then
  echo "[2/2] Skipping image_io libFuzzer random iterations (FUZZ_RUNS=0)."
  exit 0
fi

echo "[2/2] Building and running image_io libFuzzer+ASan+UBSan soak (${FUZZ_RUNS} runs)..."
if needs_rebuild "${OUT_DIR}/fuzz_image_io"; then
  "${CXX_FUZZ}" -O2 -g -std=c++20 -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer \
    -DPDX_LIBFUZZER -DPDX_FUZZ_MAX_IMAGE_PIXELS=16384 \
    -I"${ROOT}/csrc/common" -I"${ROOT}/csrc/server" \
    "${ROOT}/tests/fuzz/fuzz_image_io.cpp" \
    -lz -o "${OUT_DIR}/fuzz_image_io"
fi

"${OUT_DIR}/fuzz_image_io" "${OUT_DIR}/corpus" \
  -runs="${FUZZ_RUNS}" -max_len=65536 -timeout=5 -print_final_stats=1
