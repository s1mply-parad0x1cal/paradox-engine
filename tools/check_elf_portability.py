#!/usr/bin/env python3
"""Audit the dynamic dependencies and required symbol versions of Linux ELFs."""

import argparse
from collections.abc import Iterable
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys


ELF_MAGIC = b"\x7fELF"
DYNAMIC_TAG = re.compile(r"\((NEEDED|RPATH|RUNPATH)\)\s+[^\n]*\[([^\n]*)\]\s*$")
VERSION_SECTION = re.compile(r"^Version (symbols|definition|needs) section ")
VERSION_NAME = re.compile(r"\bName:\s+(GLIBC|GLIBCXX)_(\d+\.\d+(?:\.\d+)?)\b")
FORBIDDEN_NEEDED = ("libcrypto.so", "libssl.so", "librocprofiler-sdk-roctx.so", "libroctx64.so")


def version_key(version: str) -> tuple[int, int, int]:
    major, minor, *patch = version.split(".")
    return int(major), int(minor), int(patch[0]) if patch else 0


def max_version(versions: Iterable[str | None]) -> str | None:
    return max((v for v in versions if v is not None), key=version_key, default=None)


def version_arg(raw: str) -> str:
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", raw):
        raise argparse.ArgumentTypeError(f"expected a numeric symbol version, got {raw!r}")
    return raw


def parse_dynamic(output: str) -> dict[str, list[str]]:
    tags = {"needed": [], "rpath": [], "runpath": []}
    for line in output.splitlines():
        match = DYNAMIC_TAG.search(line)
        if match:
            tag, value = match.groups()
            tags[tag.lower()].append(value)
    return tags


def parse_required_versions(output: str) -> dict[str, str | None]:
    required: dict[str, list[str]] = {"GLIBC": [], "GLIBCXX": []}
    in_needs = False
    for line in output.splitlines():
        section = VERSION_SECTION.match(line)
        if section:
            in_needs = section[1] == "needs"
        elif in_needs:
            for family, version in VERSION_NAME.findall(line):
                required[family].append(version)
    return {family: max_version(versions) for family, versions in required.items()}


def audit_output(dynamic: str, versions: str, ceilings: dict[str, str]) -> dict:
    tags = parse_dynamic(dynamic)
    required = parse_required_versions(versions)
    forbidden = [
        name for name in tags["needed"] if posixpath.basename(name).startswith(FORBIDDEN_NEEDED)
    ]
    host_paths = []
    for tag in ("rpath", "runpath"):
        for value in tags[tag]:
            for directory in value.split(":"):
                if directory.startswith("/"):
                    normalized = posixpath.normpath("/" + directory.lstrip("/"))
                    if normalized.split("/")[1] in ("home", "tmp"):
                        host_paths.append({"tag": tag.upper(), "path": directory})
    excess = {
        family: {"required": version, "ceiling": ceilings[family]}
        for family, version in required.items()
        if version is not None and version_key(version) > version_key(ceilings[family])
    }
    return {"dynamic": tags, "required_versions": required,
            "forbidden_needed": forbidden, "build_host_paths": host_paths, "abi_violations": excess}


def readelf(option: str, path: Path) -> str:
    result = subprocess.run(
        ["readelf", "--wide", option, "--", str(path)],
        check=True, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"},
    )
    return result.stdout


def audit(root: Path, ceilings: dict[str, str], report_only: bool) -> dict:
    if not root.exists():
        raise ValueError(f"path does not exist: {root}")
    paths = sorted(root.rglob("*")) if root.is_dir() else [root]
    files = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            if stream.read(len(ELF_MAGIC)) != ELF_MAGIC:
                continue
        name = path.relative_to(root).as_posix() if root.is_dir() else path.name
        files.append({"path": name, **audit_output(readelf("-d", path), readelf("-V", path), ceilings)})
    if not files:
        raise ValueError(f"no ELF files found in {root}")

    forbidden = sum(len(item["forbidden_needed"]) for item in files)
    host_paths = sum(len(item["build_host_paths"]) for item in files)
    abi_violations = sum(bool(item["abi_violations"]) for item in files)
    failed = forbidden or host_paths or (abi_violations and not report_only)
    return {
        "schema_version": 1,
        "status": "FAIL" if failed else "PASS",
        "report_only": report_only,
        "ceilings": ceilings,
        "max_required": {
            family: max_version(item["required_versions"][family] for item in files)
            for family in ceilings
        },
        "elf_count": len(files),
        "forbidden_needed_count": forbidden,
        "build_host_path_count": host_paths,
        "files_over_abi_ceiling": abi_violations,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="ELF file or directory to scan recursively")
    parser.add_argument("--max-glibc", type=version_arg, default="2.35")
    parser.add_argument("--max-glibcxx", type=version_arg, default="3.4.30")
    parser.add_argument("--report-only", action="store_true", help="Report ABI ceiling violations without failing")
    parser.add_argument("--json", type=Path, help="Write the JSON receipt to a file instead of stdout")
    args = parser.parse_args()
    ceilings = {"GLIBC": args.max_glibc, "GLIBCXX": args.max_glibcxx}
    try:
        receipt = audit(args.path, ceilings, args.report_only)
        encoded = json.dumps(receipt, indent=2) + "\n"
        if args.json:
            args.json.write_text(encoded, encoding="utf-8")
        else:
            sys.stdout.write(encoded)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        parser.exit(2, f"ELF audit error: {detail or exc}\n")
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
