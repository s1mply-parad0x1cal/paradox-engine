#!/usr/bin/env python3
"""Prepare and verify offline indexes for v1.0.0+ release telemetry assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path

SCHEMA = "paradox.telemetry-assets.v1"
DOWNLOADS = "https://github.com/s1mply-parad0x1cal/paradox-engine/releases/download"
TAG_PATTERN = re.compile(r"v[1-9][0-9]*\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
NAME_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def validate_tag(tag: object) -> None:
    if not isinstance(tag, str) or not TAG_PATTERN.fullmatch(tag):
        raise ValueError("expected a stable vMAJOR.MINOR.PATCH tag at v1.0.0 or later")


def validate_name(name: object) -> None:
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"invalid asset basename: {name!r}")


def asset_metadata(directory: Path, name: str) -> tuple[int, str]:
    # Reject symlinks atomically and open FIFOs without waiting for a writer.
    fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    digest = hashlib.sha256()
    size = 0
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"asset is not a regular file: {name}")
        with os.fdopen(fd, "rb", closefd=False) as asset:
            while chunk := asset.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if (
        size != before.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise ValueError(f"asset changed while hashing: {name}")
    return size, digest.hexdigest()


def prepare(tag: str, directory: Path, names: list[str]) -> dict:
    validate_tag(tag)
    if not names:
        raise ValueError("select at least one asset")
    for name in names:
        validate_name(name)
    if len(names) != len(set(names)):
        raise ValueError("duplicate asset basename")

    assets = []
    for name in sorted(names):
        size, sha256 = asset_metadata(directory, name)
        assets.append({"name": name, "bytes": size, "sha256": sha256, "url": f"{DOWNLOADS}/{tag}/{name}"})
    return {"schema": SCHEMA, "tag": tag, "assets": assets}


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field in telemetry index")
    return fields


def verify(index_path: Path, directory: Path) -> int:
    with index_path.open(encoding="utf-8") as index:
        payload = json.load(index, object_pairs_hook=unique_fields)
    if (
        not isinstance(payload, dict)
        or payload.keys() != {"schema", "tag", "assets"}
        or payload["schema"] != SCHEMA
    ):
        raise ValueError(f"expected a {SCHEMA} index")
    tag = payload["tag"]
    validate_tag(tag)
    assets = payload["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("index must contain at least one asset")

    names = set()
    for asset in assets:
        if not isinstance(asset, dict) or asset.keys() != {"name", "bytes", "sha256", "url"}:
            raise ValueError("invalid asset record")
        name = asset["name"]
        validate_name(name)
        if name in names:
            raise ValueError(f"duplicate asset basename: {name}")
        names.add(name)
        size = asset["bytes"]
        sha256 = asset["sha256"]
        if type(size) is not int or size < 0:
            raise ValueError(f"invalid byte count for {name}")
        if not isinstance(sha256, str) or not SHA256_PATTERN.fullmatch(sha256):
            raise ValueError(f"invalid SHA-256 for {name}")
        if asset["url"] != f"{DOWNLOADS}/{tag}/{name}":
            raise ValueError(f"invalid GitHub Release URL for {name}")
        actual_size, actual_sha256 = asset_metadata(directory, name)
        if actual_size != size:
            raise ValueError(f"byte count mismatch for {name}: expected {size}, found {actual_size}")
        if actual_sha256 != sha256:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return len(assets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="emit a JSON index for reviewed, sanitized files")
    prepare_parser.add_argument("--tag", required=True, help="stable release tag at v1.0.0 or later")
    prepare_parser.add_argument("--assets-dir", required=True, type=Path)
    prepare_parser.add_argument("names", metavar="BASENAME", nargs="+")
    verify_parser = commands.add_parser("verify", help="check an index against local asset files")
    verify_parser.add_argument("--assets-dir", required=True, type=Path)
    verify_parser.add_argument("index", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            payload = prepare(args.tag, args.assets_dir, args.names)
            print(json.dumps(payload, separators=(",", ":")))
        else:
            count = verify(args.index, args.assets_dir)
            print(f"Verified {count} telemetry asset(s)")
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
