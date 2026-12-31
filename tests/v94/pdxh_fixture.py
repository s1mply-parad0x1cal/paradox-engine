r"""Recreate a synthetic Git range for the unmodified pdxh 1.1.1 export.

The exporter ran with --base HEAD --events .pdxh/events.ndjson --require-check
'make check-host' before the second commit. Session 'synthetic', turn 1 had
one committed README.md fs_edit and shell_exec 'check' (output 'exit: 0\n')
bound to that edit. The only event was a compact JSON line (LF terminated)
with event=session_start, session_id=synthetic and zone0_blake3 set to the
b3-prefixed digest of 'synthetic'. The check ran against this toy Makefile only.
"""
from __future__ import annotations

import json
import os
import subprocess as sp
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "fixtures/pdxh.json"
DIGEST = json.loads(MANIFEST.read_bytes())["attestation_blake3"]
SIDECAR = f"attestations/{DIGEST}.json"
MESSAGE = (
    "Update synthetic README\n\n"
    "Agent-Harness: pdxh/1.1.1\n"
    "Agent-Model: example/test\n"
    "Human-Spec-Author: @example\n"
    "Verification-Receipt: make check-host\n"
    f"Attestation-Digest: {DIGEST}\n"
    "Signed-off-by: Example <example@example.org>\n"
)


def git(repo: Path, *args: str) -> str:
    # Ignore ambient Git configuration and repository overrides. A fixed
    # identity and timestamp reproduce the exact base object in the export.
    env = {
        "PATH": os.environ["PATH"],
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_DATE": "2001-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2001-01-01T00:00:00Z",
    }
    return sp.check_output(["git", *args], cwd=repo, env=env, text=True).strip()


def create_repo(repo: Path, *, sidecar: bool = True) -> tuple[str, str]:
    """Create an isolated test repository and return its base and head IDs."""
    repo.mkdir(exist_ok=True)
    if any(repo.iterdir()):
        raise ValueError("fixture requires an empty directory")
    git(repo, "init", "-q", "-b", "main", "--object-format=sha1", "--template=")
    git(repo, "config", "user.name", "Example")
    git(repo, "config", "user.email", "example@example.org")
    (repo / "Makefile").write_bytes(b"check-host:\n\t@grep -qx updated README.md\n")
    readme = repo / "README.md"
    readme.write_bytes(b"initial\n")
    git(repo, "add", "README.md", "Makefile")
    git(repo, "commit", "-qm", "Synthetic base")
    base = git(repo, "rev-parse", "HEAD")

    readme.write_bytes(b"updated\n")
    git(repo, "add", "README.md")
    if sidecar:
        path = repo / SIDECAR
        path.parent.mkdir()
        path.write_bytes(MANIFEST.read_bytes())
        git(repo, "add", SIDECAR)
    git(repo, "commit", "-qm", MESSAGE)
    return base, git(repo, "rev-parse", "HEAD")
