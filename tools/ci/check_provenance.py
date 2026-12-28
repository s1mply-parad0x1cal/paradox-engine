#!/usr/bin/env python3
"""Validate Hybrid AI-Only provenance trailers and test-delta policy across git commit ranges."""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess as sp
import sys

APPROVED_HARNESSES = frozenset({"pdxh", "antigravity", "codex-cli", "pi", "hermes", "opencode"})
REQUIRED_TRAILERS = (
    "Agent-Harness",
    "Agent-Model",
    "Human-Spec-Author",
    "Verification-Receipt",
    "Signed-off-by",
)
CODE_PREFIXES = ("csrc/", "ui/src/", "compiler/")
TEST_PREFIXES = ("tests/", "ui/tests/")
DCO_RE = re.compile(r"^[^<>]+\s+<[^<>\s@]+@[^<>\s@]+\.[^<>\s@]+>$")
NO_TEST_DELTA_RE = re.compile(r"\[no-test-delta:\s*([^\]]+?)\s*\]")
TRAILER_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9-]*):\s*(.+?)\s*$")


def parse_trailers(message: str) -> dict[str, list[str]]:
    lines = message.rstrip().splitlines()
    idx = len(lines) - 1
    trailer_lines: list[tuple[str, str]] = []
    while idx >= 0:
        raw = lines[idx].strip()
        if not raw:
            if trailer_lines:
                break
            idx -= 1
            continue
        m = TRAILER_LINE_RE.match(raw)
        if not m:
            break
        trailer_lines.append((m.group(1), m.group(2)))
        idx -= 1
    trailers: dict[str, list[str]] = {}
    for key, val in reversed(trailer_lines):
        trailers.setdefault(key, []).append(val)
    return trailers


def _is_placeholder(val: str) -> bool:
    stripped = val.strip()
    return not stripped or (stripped.startswith("<") and stripped.endswith(">")) or stripped.upper() in ("TODO", "TBD")


def validate_commit(commit_id: str, message: str, changed_paths: list[str]) -> list[str]:
    errors: list[str] = []
    trailers = parse_trailers(message)
    for key in REQUIRED_TRAILERS:
        vals = trailers.get(key, [])
        if not vals:
            errors.append(f"{commit_id}: missing required trailer '{key}:'")
            continue
        if any(_is_placeholder(v) for v in vals):
            errors.append(f"{commit_id}: placeholder or empty value in trailer '{key}:'")

    for harness in trailers.get("Agent-Harness", ()):
        if harness not in APPROVED_HARNESSES:
            errors.append(
                f"{commit_id}: unapproved Agent-Harness {harness!r} (expected one of {sorted(APPROVED_HARNESSES)})"
            )

    for dco in trailers.get("Signed-off-by", ()):
        if not DCO_RE.fullmatch(dco):
            errors.append(f"{commit_id}: invalid DCO Signed-off-by format {dco!r} (expected 'Name <email@domain>')")

    touched_code = [p for p in changed_paths if p.startswith(CODE_PREFIXES)]
    if touched_code:
        has_test_delta = any(p.startswith(TEST_PREFIXES) or p.endswith("_test.rs") for p in changed_paths)
        exemption = NO_TEST_DELTA_RE.search(message)
        valid_exemption = bool(exemption and not _is_placeholder(exemption.group(1)) and len(exemption.group(1).strip()) >= 3)
        if not has_test_delta and not valid_exemption:
            errors.append(
                f"{commit_id}: modified code ({touched_code[0]}) without tests/** delta or '[no-test-delta: <reason>]'"
            )
    return errors


def validate_git_range(repo: pathlib.Path, base: str, head: str) -> tuple[int, list[str]]:
    revs = sp.check_output(
        ["git", "--no-optional-locks", "rev-list", "--no-merges", f"{base}..{head}"],
        cwd=repo,
        text=True,
    ).splitlines()
    all_errors: list[str] = []
    for sha in revs:
        msg = sp.check_output(
            ["git", "--no-optional-locks", "log", "-1", "--format=%B", sha],
            cwd=repo,
            text=True,
        )
        files = sp.check_output(
            ["git", "--no-optional-locks", "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", sha],
            cwd=repo,
            text=True,
        ).splitlines()
        all_errors.extend(validate_commit(sha[:12], msg, files))
    return len(revs), all_errors


def run_self_test() -> None:
    valid_msg = (
        "Tighten canonical prefill boundary check\n\n"
        "Agent-Harness: pdxh\n"
        "Agent-Model: qwen/Qwen4-35B-A3B\n"
        "Human-Spec-Author: @s1mply-parad0x1cal\n"
        "Verification-Receipt: make check-host\n"
        "Signed-off-by: Example Maintainer <maintainer@example.org>\n"
    )
    assert validate_commit("c1", valid_msg, ["csrc/server/server.cpp", "tests/v94/test_retrieval.py"]) == []
    assert validate_commit("c2", valid_msg, ["docs/architecture.md"]) == []

    no_test_err = validate_commit("c3", valid_msg, ["csrc/runtime/runner.cu"])
    assert len(no_test_err) == 1 and "without tests/** delta" in no_test_err[0]

    exempt_msg = "Refactor header include order [no-test-delta: pure include reorder]\n\n" + valid_msg.split("\n\n", 1)[1]
    assert validate_commit("c4", exempt_msg, ["ui/src/main.rs"]) == []

    bad_exempt = "Touch kernel [no-test-delta: <reason>]\n\n" + valid_msg.split("\n\n", 1)[1]
    assert validate_commit("c5", bad_exempt, ["compiler/p1b.py"]) != []

    bad_harness = valid_msg.replace("Agent-Harness: pdxh", "Agent-Harness: unknown-bot")
    assert any("unapproved Agent-Harness" in e for e in validate_commit("c6", bad_harness, ["README.md"]))

    bad_dco = valid_msg.replace("Signed-off-by: Example Maintainer <maintainer@example.org>", "Signed-off-by: no-email")
    assert any("invalid DCO" in e for e in validate_commit("c7", bad_dco, ["README.md"]))

    missing = "Doc update without trailers\n"
    assert len(validate_commit("c8", missing, ["README.md"])) == len(REQUIRED_TRAILERS)


def main(argv: list[str] | None = None) -> int:
    repo_default = pathlib.Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=pathlib.Path, default=repo_default, help="Git repository path")
    parser.add_argument("--base", help="Base commit/ref (exclusive)")
    parser.add_argument("--head", default="HEAD", help="Head commit/ref (inclusive, default: HEAD)")
    parser.add_argument("--self-test", action="store_true", help="Run built-in provenance validator self-tests")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        print("Provenance validator self-test passed.")
        if not args.base:
            return 0

    if not args.base:
        parser.error("either --self-test or --base <sha> [--head <sha>] is required")

    checked, errors = validate_git_range(args.repo.resolve(), args.base, args.head)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Provenance check passed ({checked} non-merge commit(s) in {args.base[:12]}..{args.head[:12]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
