#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${BUILD_FUZZ_DIR:-$root/build/v0.9.4/fuzz}/retrieval"
mkdir -p "$out"
"${CXX_FUZZ:-clang++}" -O2 -g -std=c++20 -Wall -Wextra -Werror \
  -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -I"$root/csrc/common" -I"$root/csrc/server" \
  "$root/tests/fuzz/retrieval_fuzz.cpp" -o "$out/retrieval_fuzz"
cd "$out"
corpus="$(mktemp -d corpus.XXXXXXXX)"
printf '\0%s\0%s' '{"retrieval":{"ids":["ALPHA"],"field":"result.station","mode":"lookup"}}' \
  '{"id":"ALPHA","result":{"station":"BAY"}}' >"$corpus/policy"
printf '\0%s' '{"retrieval":{"mode":"copy","ids":["ALPHA","BETA"],"pad_to_tokens":122880}}' >"$corpus/copy"
printf '\1%s\n%s' 'KEY ALPHA = 111111111111' 'KEY ALPHA = 111111111112' >"$corpus/ambiguous"
printf '\1%s' '{"id":"ALPHA","result":{"station":"A","station":"B"}}' >"$corpus/duplicate"
printf '\2%s\0%s' 'src/ALPHA.py | def read_alpha(value: str) -> str:' \
  'src/ALPHA.py | def read_alpha(value: str) -> str:' >"$corpus/signature"
printf '\3%s' 'KEY ALPHA = 012345abcdef' >"$corpus/key"
printf '\4%s' '"\u0041\u00e9"' >"$corpus/escape"
printf '\4%s' '{"x":[null,false,42]}' >"$corpus/nested"
printf '\1KEY ALPHA = %02048d' 0 >"$corpus/max_value"
printf '\1%8192s' 'KEY ALPHA = blue' >"$corpus/max_record"
ASAN_OPTIONS="detect_leaks=1:halt_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  ./retrieval_fuzz "$corpus" -seed=904 -runs="${FUZZ_RUNS:-250000}" \
  -artifact_prefix="$corpus/" -max_len=16384 -timeout=5 -print_final_stats=1
