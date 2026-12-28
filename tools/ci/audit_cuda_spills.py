#!/usr/bin/env python3
"""Audit a compiled CUDA paradox-run binary and ptxas logs for zero spills and warp masks."""

import argparse
import glob
import pathlib
import re
import subprocess
import sys


def audit_cuda(cuobjdump: str, arch: str, build_dir: pathlib.Path) -> None:
    bin_p = build_dir / "paradox-run"
    if not bin_p.is_file():
        sys.exit(f"Missing CUDA binary: {bin_p}")

    ru = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(bin_p)], text=True)
    kernels = 0
    for line in ru.splitlines():
        m = re.search(r"REG:(\d+)\s+STACK:(\d+)", line)
        if m:
            kernels += 1
            if int(m.group(2)) != 0:
                sys.exit(f"CUDA STACK SPILL on {arch}: {line}")
    if kernels <= 0:
        sys.exit(f"No CUDA kernels found in {bin_p}")

    ptxas_logs = sorted(glob.glob(str(build_dir / "logs/*.ptxas")))
    if not ptxas_logs:
        sys.exit(f"No ptxas logs found under {build_dir / 'logs'}")
    for log in ptxas_logs:
        if log.endswith("primitive_suite.ptxas"):
            continue
        txt = pathlib.Path(log).read_text(errors="replace")
        for m in re.finditer(
            r"(\d+) bytes stack frame,\s+(\d+) bytes spill stores,\s+(\d+) bytes spill loads",
            txt,
        ):
            if any(int(v) != 0 for v in m.groups()):
                sys.exit(f"PTXAS SPILL in {log}: {m.group(0)}")

    ptx = subprocess.check_output([cuobjdump, "--dump-ptx", str(bin_p)], text=True)
    if arch != "sm_61":
        for raw in ptx.splitlines():
            s = raw.strip()
            if not s or s.startswith("//"):
                continue
            if re.match(r"^(?:@\S+\s+)?(?:shfl|vote)\.", s) and ".sync." not in s:
                sys.exit(f"UNMASKED POST-VOLTA WARP OP on {arch}: {s}")

    print(f"CUDA {arch}: {kernels} kernels, 0 spills, warp-mask clean.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CUDA binary for spills and warp masks.")
    parser.add_argument("--cuobjdump", required=True, help="Path to cuobjdump binary")
    parser.add_argument("--arch", required=True, help="Target SM architecture (e.g. sm_61)")
    parser.add_argument("--build-dir", required=True, type=pathlib.Path, help="Build directory containing paradox-run and logs/")
    args = parser.parse_args()
    audit_cuda(args.cuobjdump, args.arch, args.build_dir)


if __name__ == "__main__":
    main()
