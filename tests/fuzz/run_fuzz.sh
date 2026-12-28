#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${BUILD_FUZZ_DIR:-${ROOT}/build/v0.5.3/fuzz}"
CXX_FUZZ="${CXX_FUZZ:-clang++}"
FUZZ_RUNS="${FUZZ_RUNS:-250000}"

mkdir -p "${OUT_DIR}/corpus"

if [[ ! -f "${OUT_DIR}/corpus/seed_unicode.bin" ]]; then
  cat > "${OUT_DIR}/corpus/seed_http.txt" <<'EOF'
POST /v1/chat/completions HTTP/1.1
Host: 127.0.0.1:18080
Content-Type: application/json
Content-Length: 92

{"model":"test","messages":[{"role":"user","content":"Hello café!"}],"reasoning_effort":"low"}
EOF

  cat > "${OUT_DIR}/corpus/seed_tools.json" <<'EOF'
{"messages":[{"role":"developer","content":"Be concise."},{"role":"user","content":"Run ls"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"cmd\":\"ls -la\"}"}}]},{"role":"tool","content":"ok"}],"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}],"reasoning_effort":"medium","preserve_thinking":true}
EOF

  cat > "${OUT_DIR}/corpus/seed_tool_parts.json" <<'EOF'
{"messages":[{"role":"user","content":"Check"},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"OK"},{"type":"text","text":"!"}]}]}
EOF
  cat > "${OUT_DIR}/corpus/seed_responses.json" <<'EOF'
{"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Check"}]},{"type":"function_call","call_id":"c1","name":"bash","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"OK"}]}],"tools":[{"type":"function","name":"bash","parameters":{"type":"object","additionalProperties":false}}],"stream":true,"store":false}
EOF
  printf '%s' '{"previous_response_id":"resp_test","input":"Again"}' > "${OUT_DIR}/corpus/seed_chain.json"
  printf '%s' '{"previous_response_id":"resp_gone","input":"Again"}' > "${OUT_DIR}/corpus/seed_evicted.json"
  printf 'POST /v1/responses HTTP/1.1\r\nContent-Length: 15\r\nX-Paradox-Client: codex\r\n\r\n{"input":"abc"}' > "${OUT_DIR}/corpus/seed_response_http.txt"
  printf 'DELETE /v1/responses/resp_test HTTP/1.1\r\nHost: localhost\r\n\r\n' > "${OUT_DIR}/corpus/seed_delete_http.txt"

  cat > "${OUT_DIR}/corpus/seed_tool_xml.txt" <<'EOF'
<function=bash>
<parameter=command>
echo "héllo"
</parameter>
<parameter=timeout>
30
</parameter>
</function>
EOF

  printf 'e\xcc\x95\xcc\x96\xcc\x80\xe1\xba\xbf<|im_start|>user\n<tts_text_bos_single>test<|im_end|>' > "${OUT_DIR}/corpus/seed_unicode.bin"
fi

needs_rebuild() {
  local bin="$1"
  [[ ! -x "${bin}" ]] && return 0
  [[ "${ROOT}/tests/fuzz/fuzz_server_surface.cpp" -nt "${bin}" ]] && return 0
  local hdr
  for hdr in "${ROOT}"/csrc/common/*.h "${ROOT}"/csrc/server/*.h "${ROOT}"/csrc/server/*.inc; do
    [[ -e "${hdr}" && "${hdr}" -nt "${bin}" ]] && return 0
  done
  return 1
}

echo "[1/2] Running ASan+UBSan deterministic parser/tokenizer regression suite..."
if needs_rebuild "${OUT_DIR}/regression_server_surface"; then
  "${CXX_FUZZ}" -O2 -g -std=c++20 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -DPDX_REGRESSION_MAIN \
    -I"${ROOT}/csrc/common" -I"${ROOT}/csrc/server" \
    "${ROOT}/tests/fuzz/fuzz_server_surface.cpp" \
    -lpcre2-8 -o "${OUT_DIR}/regression_server_surface"
fi
"${OUT_DIR}/regression_server_surface"

if [[ "${FUZZ_RUNS}" == "0" ]]; then
  echo "[2/2] Skipping libFuzzer random iterations (FUZZ_RUNS=0)."
  exit 0
fi

echo "[2/2] Building and running libFuzzer+ASan+UBSan soak (${FUZZ_RUNS} runs)..."
if needs_rebuild "${OUT_DIR}/fuzz_server_surface"; then
  "${CXX_FUZZ}" -O2 -g -std=c++20 -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer \
    -DPDX_LIBFUZZER \
    -I"${ROOT}/csrc/common" -I"${ROOT}/csrc/server" \
    "${ROOT}/tests/fuzz/fuzz_server_surface.cpp" \
    -lpcre2-8 -o "${OUT_DIR}/fuzz_server_surface"
fi

"${OUT_DIR}/fuzz_server_surface" "${OUT_DIR}/corpus" \
  -runs="${FUZZ_RUNS}" -max_len=16384 -timeout=5 -print_final_stats=1
