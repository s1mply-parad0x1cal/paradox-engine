#!/usr/bin/env python3
"""Validate Hybrid AI-Only provenance trailers and test-delta policy across git commit ranges."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess as sp
import tempfile
import sys

APPROVED_HARNESSES = frozenset({"pdxh", "antigravity", "codex-cli", "pi", "hermes", "opencode"})
REQUIRED_TRAILERS = (
    "Agent-Harness",
    "Agent-Model",
    "Human-Spec-Author",
    "Verification-Receipt",
    "Signed-off-by",
)
# Pin the released Linux x86-64 verifier, never a binary from the change under review.
PDXH_SHA256 = "7d01882e486c02a5fe91a6b5ec93c22fccf7459ec1d1ff1cc104532b5cc8cac5"
DEFAULT_CHECK = "make check-host"
DIGEST_RE = re.compile(r"b3-[0-9a-f]{64}")
TRAILER_NAMES = {k.lower(): k for k in (*REQUIRED_TRAILERS, "Attestation-Digest", "External-Spec")}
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
        trailers.setdefault(TRAILER_NAMES.get(key.lower(), key), []).append(val)
    return trailers


def _is_placeholder(val: str) -> bool:
    stripped = val.strip()
    return not stripped or (stripped.startswith("<") and stripped.endswith(">")) or stripped.upper() in ("TODO", "TBD")


def _is_pdxh(trailers: dict[str, list[str]]) -> bool:
    return any(h.partition("/")[0] == "pdxh" for h in trailers.get("Agent-Harness", ()))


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

    harnesses = trailers.get("Agent-Harness", [])
    if len(harnesses) > 1:
        errors.append(f"{commit_id}: expected exactly one Agent-Harness")
    for harness in harnesses:
        name, sep, version = harness.partition("/")
        if name not in APPROVED_HARNESSES or (sep and not re.fullmatch(r"[A-Za-z0-9._+-]+", version)):
            errors.append(
                f"{commit_id}: unapproved Agent-Harness {harness!r} (expected one of {sorted(APPROVED_HARNESSES)})"
            )

    issues = trailers.get("External-Spec", [])
    if issues and (len(issues) != 1 or not re.fullmatch(r"#[1-9][0-9]*", issues[0])):
        errors.append(f"{commit_id}: expected one External-Spec: #<issue>")
    digests = trailers.get("Attestation-Digest", [])
    if _is_pdxh(trailers):
        if len(digests) != 1 or not DIGEST_RE.fullmatch(digests[0]):
            errors.append(f"{commit_id}: expected one Attestation-Digest: b3-<64 lowercase hex digits>")
    elif digests:
        errors.append(f"{commit_id}: Attestation-Digest requires Agent-Harness: pdxh")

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


def _git(repo: pathlib.Path, *args: str) -> bytes:
    return sp.check_output(["git", "--no-optional-locks", "--no-replace-objects", *args], cwd=repo)


def resolve_commit(repo: pathlib.Path, ref: str) -> str:
    return _git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()


def _verify_pdxh(repo: pathlib.Path, base: str, sha: str, digest: str, checks: tuple[str, ...],
                 require_events: bool) -> None:
    path = f"attestations/{digest}.json"
    entry = _git(repo, "ls-tree", sha, "--", path)
    if not entry.startswith(b"100644 blob "):
        raise ValueError("expected one regular non-executable manifest")
    obj = f"{sha}:{path}"
    if not 0 < int(_git(repo, "cat-file", "-s", obj)) <= 4 << 20:
        raise ValueError("invalid manifest size")
    raw = _git(repo, "cat-file", "blob", obj)
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get("schema") != "pdxh.attest.v2" or manifest.get("attestation_blake3") != digest:
        raise ValueError("wrong attestation schema or digest")
    if require_events and not DIGEST_RE.fullmatch(str(manifest.get("events_blake3", ""))):
        raise ValueError("external intake requires an NDJSON digest")
    binary = os.environ.get("PDXH_BIN") or shutil.which("pdxh")
    if not binary or hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest() != PDXH_SHA256:
        raise ValueError("install the pinned pdxh v1.1.1 verifier or set PDXH_BIN")
    with tempfile.NamedTemporaryFile(suffix=".json") as proof:
        proof.write(raw)
        proof.flush()
        args = [str(pathlib.Path(binary).resolve()), "attest-pr", "--verify", proof.name,
                "--base", base, "--head", sha]
        for command in dict.fromkeys([DEFAULT_CHECK, *checks]):
            args.extend(["--require-check", command])
        result = sp.run(args, cwd=repo, capture_output=True, timeout=120)
    if result.returncode or result.stdout.rstrip(b"\n") != f"Attestation-Digest: {digest}".encode():
        raise ValueError("pdxh rejected the Git range, manifest or required check")


def validate_git_range(repo: pathlib.Path, base: str, head: str, *,
                       checks: tuple[str, ...] = (), require_events: bool = False) -> tuple[int, list[str]]:
    base, head = resolve_commit(repo, base), resolve_commit(repo, head)
    revs = _git(repo, "rev-list", "--no-merges", f"{base}..{head}", "--").decode().splitlines()
    errors: list[str] = []
    attested = False
    for merge in _git(repo, "rev-list", "--merges", f"{base}..{head}", "--").decode().splitlines():
        trailers = parse_trailers(_git(repo, "log", "-1", "--format=%B", merge).decode())
        if _is_pdxh(trailers) or "Attestation-Digest" in trailers:
            errors.append(f"{merge[:12]}: pdxh evidence belongs on the original non-merge commit")
    for sha in revs:
        msg = _git(repo, "log", "-1", "--format=%B", sha).decode()
        files = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "--no-renames", "-z",
                     "-r", "--root", sha).decode().split("\0")[:-1]
        problems = validate_commit(sha[:12], msg, files)
        errors.extend(problems)
        trailers = parse_trailers(msg)
        if not _is_pdxh(trailers):
            if any(f == "attestations" or f.startswith("attestations/") for f in files):
                errors.append(f"{sha[:12]}: reserved attestation change without pdxh provenance")
            continue
        if problems:
            continue
        attested = True
        digest = trailers["Attestation-Digest"][0]
        expected = f"attestations/{digest}.json"
        # Accept GitHub's merge wrapper only if it preserves the attested tree and both parents.
        if len(revs) != 1 or _git(repo, "show", "-s", "--format=%P", sha).decode().strip() != base:
            errors.append(f"{sha[:12]}: submit one pdxh commit directly on the current base")
        elif head != sha and (_git(repo, "show", "-s", "--format=%P", head).decode().strip() != f"{base} {sha}"
                              or _git(repo, "rev-parse", f"{head}^{{tree}}") != _git(repo, "rev-parse", f"{sha}^{{tree}}")):
            errors.append(f"{sha[:12]}: merge did not preserve the attested tree and parents")
        elif _git(repo, "diff", "--no-renames", "--name-status", "-z", base, sha, "--",
                  "attestations") != f"A\0{expected}\0".encode():
            errors.append(f"{sha[:12]}: expected only the new {expected}")
        else:
            try:
                _verify_pdxh(repo, base, sha, digest, checks, require_events or "External-Spec" in trailers)
            except (OSError, ValueError, RecursionError, sp.SubprocessError) as exc:
                errors.append(f"{sha[:12]}: attestation failed: {exc}")
    if not attested and _git(repo, "diff", "--name-only", f"{base}...{head}", "--", "attestations"):
        errors.append("orphan attestation changes in proposed tree")
    if (require_events or checks) and not attested:
        errors.append("requested verification requires an attested pdxh commit")
    return len(revs), errors


def run_self_test() -> None:
    valid_msg = (
        "Tighten canonical prefill boundary check\n\n"
        "Agent-Harness: pdxh\n"
        f"Attestation-Digest: b3-{'a'*64}\n"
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
    parser.add_argument("--require-check", action="append", default=[], help="Additional exact pdxh receipt (repeatable)")
    parser.add_argument("--require-events", action="store_true", help="Require pdxh and a bound NDJSON stream")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        print("Provenance validator self-test passed.")
        if not args.base:
            return 0

    if not args.base:
        parser.error("either --self-test or --base <sha> [--head <sha>] is required")

    try:
        checked, errors = validate_git_range(args.repo.resolve(), args.base, args.head,
                                             checks=tuple(args.require_check), require_events=args.require_events)
    except (OSError, ValueError, sp.SubprocessError) as exc:
        parser.error(f"cannot inspect Git range: {exc}")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Provenance check passed ({checked} non-merge commit(s) in {args.base[:12]}..{args.head[:12]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
