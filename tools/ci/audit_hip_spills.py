#!/usr/bin/env python3
"""Audit a compiled HIP paradox-run binary for Wave32 and zero VGPR/SGPR/scratch spills."""

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import yaml


def audit_hip(llvm_bin: pathlib.Path, arch: str, build_dir: pathlib.Path) -> None:
    bin_p = build_dir / "paradox-run"
    if not bin_p.is_file():
        sys.exit(f"Missing HIP binary: {bin_p}")

    data = bin_p.read_bytes()
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    pos = 0
    objs: list[bytes] = []
    while True:
        pos = data.find(magic, pos)
        if pos < 0:
            break
        n = int.from_bytes(data[pos + 24 : pos + 32], "little")
        cur = pos + 32
        for _ in range(n):
            off = int.from_bytes(data[cur : cur + 8], "little")
            sz = int.from_bytes(data[cur + 8 : cur + 16], "little")
            idsz = int.from_bytes(data[cur + 16 : cur + 24], "little")
            cur += 24
            tid = data[cur : cur + idsz].decode("utf-8", errors="replace")
            cur += idsz
            if tid.startswith("hip"):
                if not tid.endswith(f"--{arch}"):
                    sys.exit(f"Unexpected HIP offload target {tid} (expected --{arch})")
                objs.append(data[pos + off : pos + off + sz])
        pos += len(magic)
    if not objs:
        sys.exit(f"No uncompressed HIP code objects extracted for {arch} from {bin_p}")

    kernels = 0
    with tempfile.TemporaryDirectory() as td:
        for idx, blob in enumerate(objs):
            ep = pathlib.Path(td) / f"co-{idx}.elf"
            ep.write_bytes(blob)
            notes = subprocess.check_output([str(llvm_bin / "llvm-readelf"), "-n", str(ep)], text=True)
            if "---\n" not in notes:
                sys.exit(f"Missing AMDHSA YAML metadata in HIP code object {idx} for {arch}")
            meta = yaml.safe_load(notes.split("---\n", 1)[1].split("...", 1)[0])
            dis = subprocess.check_output([str(llvm_bin / "llvm-objdump"), "-d", str(ep)], text=True)
            if re.search(r"(?m)^\s*scratch_(?:load|store)\w*", dis):
                sys.exit(f"HIP SCRATCH INSTRUCTION on {arch} in bundle {idx}")
            for k in meta.get("amdhsa.kernels", []):
                kernels += 1
                if (
                    int(k[".wavefront_size"]) != 32
                    or int(k[".private_segment_fixed_size"]) != 0
                    or int(k[".vgpr_spill_count"]) != 0
                    or int(k[".sgpr_spill_count"]) != 0
                ):
                    sys.exit(f"HIP ISA VIOLATION on {arch}: {k['.name']} -> {k}")
    if kernels <= 0:
        sys.exit(f"No AMDGPU kernels audited for {arch}")
    print(f"HIP {arch}: {kernels} Wave32 kernels, 0 VGPR/SGPR/scratch spills.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit HIP binary for Wave32 and zero spills.")
    parser.add_argument("--llvm-bin", required=True, type=pathlib.Path, help="Path to ROCm LLVM bin directory")
    parser.add_argument("--arch", required=True, help="Target AMDGPU architecture (e.g. gfx1030)")
    parser.add_argument("--build-dir", required=True, type=pathlib.Path, help="Build directory containing paradox-run")
    args = parser.parse_args()
    audit_hip(args.llvm_bin, args.arch, args.build_dir)


if __name__ == "__main__":
    main()
