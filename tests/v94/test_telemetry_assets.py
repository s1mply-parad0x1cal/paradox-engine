#!/usr/bin/env python3
"""Offline tests for the release telemetry asset index CLI."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/release/telemetry_assets.py"


class TelemetryAssetsTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "assets"
        self.directory.mkdir()
        self.index = self.root / "index.json"
        self.asset = self.directory / "trace.jsonl.gz"
        self.data = b"reviewed telemetry\x00\xff"
        self.asset.write_bytes(self.data)

    def run_cli(self, command: str, *args: str) -> sp.CompletedProcess[str]:
        return sp.run(
            [sys.executable, str(SCRIPT), command, "--assets-dir", str(self.directory), *args],
            capture_output=True,
            text=True,
            timeout=5,
        )

    def assert_rejected(self, result: sp.CompletedProcess[str], message: str = "error:") -> None:
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(message, result.stderr)

    def write_index(self) -> dict:
        result = self.run_cli("prepare", "--tag", "v1.0.0", self.asset.name)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.index.write_text(result.stdout, encoding="utf-8")
        return json.loads(result.stdout)

    def test_index_is_deterministic_and_verifies_from_another_directory(self) -> None:
        other = self.directory / "power.csv"
        other.write_bytes(b"")
        (self.directory / "unselected.log").write_bytes(b"not selected")
        tag = "v2.12.3"
        result = self.run_cli("prepare", "--tag", tag, self.asset.name, other.name)
        reversed_result = self.run_cli("prepare", "--tag", tag, other.name, self.asset.name)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(reversed_result.returncode, 0, reversed_result.stderr)
        self.assertEqual(result.stdout, reversed_result.stdout)
        downloads = f"https://github.com/s1mply-parad0x1cal/paradox-engine/releases/download/{tag}"
        self.assertEqual(json.loads(result.stdout), {
            "schema": "paradox.telemetry-assets.v1",
            "tag": tag,
            "assets": [
                {
                    "name": other.name,
                    "bytes": 0,
                    "sha256": hashlib.sha256(b"").hexdigest(),
                    "url": f"{downloads}/{other.name}",
                },
                {
                    "name": self.asset.name,
                    "bytes": len(self.data),
                    "sha256": hashlib.sha256(self.data).hexdigest(),
                    "url": f"{downloads}/{self.asset.name}",
                },
            ],
        })
        self.assertEqual(len(result.stdout.splitlines()), 1)
        self.index.write_text(result.stdout, encoding="utf-8")
        relocated = self.root / "downloaded"
        self.directory.rename(relocated)
        self.directory = relocated
        verified = self.run_cli("verify", str(self.index))
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertIn("Verified 2 telemetry asset(s)", verified.stdout)

    def test_only_stable_v1_and_later_release_tags_are_allowed(self) -> None:
        for tag in ("v0.9.5", "v0.99.0", "v01.0.0", "v1.00.0", "1.0.0", "v1.0", "v1.0.0-rc.1", "v1.0.0/other"):
            with self.subTest(tag=tag):
                result = self.run_cli("prepare", "--tag", tag, self.asset.name)
                self.assert_rejected(result, "stable vMAJOR.MINOR.PATCH tag")
        payload = self.write_index()
        payload["tag"] = "v0.9.5"
        self.index.write_text(json.dumps(payload), encoding="utf-8")
        self.assert_rejected(self.run_cli("verify", str(self.index)), "stable vMAJOR.MINOR.PATCH tag")

    def test_prepare_rejects_unsafe_and_duplicate_names(self) -> None:
        for name in (
            "../trace.jsonl.gz",
            "nested/trace.jsonl.gz",
            str(self.asset),
            r"..\trace.jsonl.gz",
            "a%2Fb",
            ".hidden",
            "name.",
        ):
            with self.subTest(name=name):
                result = self.run_cli("prepare", "--tag", "v1.0.0", name)
                self.assert_rejected(result, "invalid asset basename")
        result = self.run_cli("prepare", "--tag", "v1.0.0", self.asset.name, self.asset.name)
        self.assert_rejected(result, "duplicate asset basename")

    def test_prepare_rejects_nonregular_assets(self) -> None:
        (self.directory / "subdir").mkdir()
        os.mkfifo(self.directory / "pipe")
        outside = self.root / "outside.log"
        outside.write_bytes(b"outside")
        (self.directory / "link").symlink_to(outside)
        for name in ("subdir", "pipe"):
            with self.subTest(name=name):
                result = self.run_cli("prepare", "--tag", "v1.0.0", name)
                self.assert_rejected(result, f"asset is not a regular file: {name}")
        result = self.run_cli("prepare", "--tag", "v1.0.0", "link")
        self.assert_rejected(result, "link")

    def test_verify_rejects_missing_size_changed_and_digest_changed_assets(self) -> None:
        self.write_index()
        self.asset.write_bytes(self.data + b"extra")
        self.assert_rejected(self.run_cli("verify", str(self.index)), "byte count mismatch")
        self.asset.write_bytes(self.data[::-1])
        self.assert_rejected(self.run_cli("verify", str(self.index)), "SHA-256 mismatch")
        self.asset.unlink()
        self.assert_rejected(self.run_cli("verify", str(self.index)), self.asset.name)
        outside = self.root / "outside.log"
        outside.write_bytes(self.data)
        self.asset.symlink_to(outside)
        self.assert_rejected(self.run_cli("verify", str(self.index)), self.asset.name)

    def test_verify_rejects_invalid_records(self) -> None:
        payload = self.write_index()
        for field, value, message in (
            ("name", "../outside.txt", "invalid asset basename"),
            ("bytes", True, "invalid byte count"),
            ("bytes", -1, "invalid byte count"),
            ("sha256", "abc", "invalid SHA-256"),
            ("url", "https://example.org/trace.jsonl.gz", "invalid GitHub Release URL"),
        ):
            with self.subTest(field=field, value=value):
                asset = {**payload["assets"][0], field: value}
                self.index.write_text(json.dumps({**payload, "assets": [asset]}), encoding="utf-8")
                self.assert_rejected(self.run_cli("verify", str(self.index)), message)
        payload["assets"] *= 2
        self.index.write_text(json.dumps(payload), encoding="utf-8")
        self.assert_rejected(self.run_cli("verify", str(self.index)), "duplicate asset basename")

    def test_verify_rejects_malformed_indexes(self) -> None:
        for data, message in (
            ("{", "error:"),
            ('{"tag":"v1.0.0","tag":"v1.0.1"}', "duplicate JSON field"),
            ('{"schema":"unexpected","tag":"v1.0.0","assets":[]}', "expected a paradox.telemetry-assets.v1 index"),
            ('{"schema":"paradox.telemetry-assets.v1","tag":"v1.0.0","assets":[]}', "at least one asset"),
        ):
            with self.subTest(data=data):
                self.index.write_text(data, encoding="utf-8")
                self.assert_rejected(self.run_cli("verify", str(self.index)), message)


if __name__ == "__main__":
    unittest.main()
