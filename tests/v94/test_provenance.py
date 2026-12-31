#!/usr/bin/env python3
"""Unit tests for tools/ci/check_provenance.py Hybrid AI-Only commit trailer and test-delta enforcement."""
from __future__ import annotations

import pathlib
import subprocess as sp
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/ci/check_provenance.py"
sys.path.insert(0, str(ROOT / "tools/ci"))
import check_provenance as cp  # noqa: E402


VALID_TRAILERS = (
    "Agent-Harness: antigravity\n"
    "Agent-Model: google/gemini-3-pro\n"
    "Human-Spec-Author: @s1mply-parad0x1cal\n"
    "Verification-Receipt: make check-host\n"
    "Signed-off-by: Paradox Maintainer <maintainer@example.org>\n"
)


def _git(cwd: pathlib.Path, *args: str) -> str:
    return sp.check_output(["git", *args], cwd=cwd, text=True).strip()


def _commit_files(cwd: pathlib.Path, files: dict[str, str], msg: str) -> str:
    for rel, content in files.items():
        p = cwd / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(cwd, "add", ".")
    _git(cwd, "commit", "-q", "-m", msg)
    return _git(cwd, "rev-parse", "HEAD")


class ProvenanceValidatorTests(unittest.TestCase):
    def test_cli_self_test(self) -> None:
        res = sp.run([sys.executable, str(SCRIPT), "--self-test"], capture_output=True, text=True, check=True)
        self.assertIn("self-test passed", res.stdout)

    def test_other_approved_harnesses_accepted(self) -> None:
        for harness in ("antigravity", "codex-cli", "pi", "hermes", "opencode"):
            msg = f"Update docs\n\n" + VALID_TRAILERS.replace("antigravity", harness)
            self.assertEqual(cp.validate_commit("sha", msg, ["README.md"]), [], harness)

    def test_git_range_enforces_trailers_test_delta_and_skips_merges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td)
            _git(repo, "init", "-q", "-b", "main")
            _git(repo, "config", "commit.gpgsign", "false")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.org")

            base = _commit_files(repo, {"README.md": "init\n"}, "Initial legacy commit without trailers")

            _git(repo, "checkout", "-q", "-b", "feat")
            c1 = _commit_files(
                repo,
                {"csrc/server/x.h": "// x\n", "tests/v94/test_x.py": "# test\n"},
                f"Add server helper with unit test\n\n{VALID_TRAILERS}",
            )
            c2 = _commit_files(
                repo,
                {"ui/src/lib.rs": "// ui\n"},
                f"Adjust UI comment [no-test-delta: non-functional comment alignment]\n\n{VALID_TRAILERS}",
            )
            _git(repo, "checkout", "-q", "main")
            _commit_files(repo, {"docs/notes.md": "note\n"}, f"Add docs note\n\n{VALID_TRAILERS}")
            _git(repo, "merge", "-q", "--no-ff", "feat", "-m", "Merge branch 'feat'")
            head = _git(repo, "rev-parse", "HEAD")

            count, errors = cp.validate_git_range(repo, base, head)
            self.assertEqual(count, 3)
            self.assertEqual(errors, [])
            self.assertNotEqual(c1, c2)

            res = sp.run(
                [sys.executable, str(SCRIPT), "--repo", str(repo), "--base", base, "--head", head],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

            bad_head = _commit_files(
                repo,
                {"compiler/x.py": "X = 1\n"},
                f"Modify compiler without test delta\n\n{VALID_TRAILERS}",
            )
            res_bad = sp.run(
                [sys.executable, str(SCRIPT), "--repo", str(repo), "--base", head, "--head", bad_head],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("without tests/** delta", res_bad.stderr)


if __name__ == "__main__":
    unittest.main()
