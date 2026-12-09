#!/usr/bin/env bash
set -eu
out=${PDX_COMPILER_OUT:-.p0-cache/p1b}
mkdir -p "$out"
case "${1:?expected hip or sm}" in
  hip)
    flags=(--offload-arch=gfx1030 -std=c++20 -O3 -ffp-contract=off -fPIC -shared)
    HIP_VISIBLE_DEVICES="" hipcc "${flags[@]}" csrc/compiler/viterbi_idp.hip -o "$out/viterbi-hip.so"
    HIP_VISIBLE_DEVICES="" hipcc "${flags[@]}" csrc/compiler/q6_fit.hip -o "$out/q6-hip.so" ;;
  sm) CUDA_VISIBLE_DEVICES="" nvcc -std=c++20 -arch=sm_61 -ccbin=/usr/bin/g++-14 -O3 --fmad=false -Xcompiler=-fPIC --shared csrc/compiler/viterbi_idp.cu -o "$out/viterbi-sm.so" ;;
  *) exit 2 ;;
esac
