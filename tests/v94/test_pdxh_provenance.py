"""Offline pdxh policy and pinned verifier integration against synthetic Git history."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ci"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_provenance as cp
from pdxh_fixture import create_repo, DIGEST, git, MANIFEST, MESSAGE, SIDECAR


class PdxhPolicy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.base, self.head = create_repo(self.repo)

    def amend(self, msg=MESSAGE):
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "--amend", "-m", msg)
        self.head = git(self.repo, "rev-parse", "HEAD")

    def errors(self, **kwargs):
        return cp.validate_git_range(self.repo, self.base, self.head, **kwargs)[1]

    def test_trailers(self):
        for name in ("pdxh", "pdxh/1.1.1"):
            self.assertFalse(cp.validate_commit("a", MESSAGE.replace("pdxh/1.1.1", name), ["README.md"]))
        for msg in (MESSAGE + "External-Spec: bad\n", MESSAGE + "External-Spec: #1\nExternal-Spec: #2\n",
                    MESSAGE.replace(f"Attestation-Digest: {DIGEST}\n", ""),
                    MESSAGE.replace(DIGEST, "b3-xyz"), MESSAGE + f"attestation-digest: {DIGEST}\n",
                    MESSAGE + "agent-harness: pi\n", MESSAGE.replace("pdxh/1.1.1", "pdxh/")):
            self.assertTrue(cp.validate_commit("a", msg, ["README.md"]), msg)

    def test_fail_closed_without_verifier(self):
        with patch.dict(os.environ, PDXH_BIN=str(MANIFEST)):
            self.assertIn("pinned", str(self.errors()))

    def test_committed_manifest_only(self):
        path = self.repo / SIDECAR
        path.unlink()
        self.amend()
        path.write_bytes(MANIFEST.read_bytes())
        self.assertIn("expected only", str(self.errors()))
        self.amend()
        path.chmod(0o755)
        self.amend()
        self.assertIn("regular non-executable", str(self.errors()))

    def test_intake_requires_events(self):
        path = self.repo / SIDECAR
        manifest = json.loads(path.read_bytes())
        del manifest["events_blake3"]
        path.write_text(json.dumps(manifest))
        self.amend(MESSAGE + "External-Spec: #17\n")
        self.assertIn("NDJSON", str(self.errors()))
        self.amend()
        self.assertIn("NDJSON", str(self.errors(require_events=True)))

    def test_bad_schema_digest_and_json(self):
        for raw in (b"[]", b"{", MANIFEST.read_bytes().replace(b".v2", b".v1"),
                    MANIFEST.read_bytes().replace(DIGEST.encode(), b"wrong")):
            (self.repo / SIDECAR).write_bytes(raw)
            self.amend()
            self.assertIn("attestation failed", str(self.errors()))

    def test_orphan_sidecar_and_extra_sidecar(self):
        other = MESSAGE.replace("pdxh/1.1.1", "pi").replace(f"Attestation-Digest: {DIGEST}\n", "")
        self.amend(other)
        self.assertIn("orphan", str(self.errors()))
        (self.repo / "attestations/extra").write_text("no")
        self.amend()
        self.assertIn("expected only", str(self.errors()))

    def test_intervening_commit(self):
        git(self.repo, "commit", "-q", "--allow-empty", "-m", MESSAGE)
        self.head = git(self.repo, "rev-parse", "HEAD")
        self.assertIn("directly on the current base", str(self.errors()))

    @unittest.skipUnless(os.getenv("PDXH_BIN"), "set PDXH_BIN to the pinned release for sandboxed Git verification")
    def test_real_verifier(self):
        (self.repo / SIDECAR).write_bytes(b"working copy is irrelevant")
        self.assertEqual(self.errors(require_events=True), [])
        self.assertIn("pdxh rejected", str(self.errors(checks=("false",))))
        git(self.repo, "restore", SIDECAR)
        (self.repo / "README.md").write_text("new change\n")
        self.amend()
        self.assertIn("pdxh rejected", str(self.errors()))
        (self.repo / "README.md").write_text("updated\n")
        self.amend()
        git(self.repo, "switch", "-q", "-c", "wrapper", self.base)
        git(self.repo, "merge", "--quiet", "--no-ff", self.head, "-m", "Merge release")
        self.head = git(self.repo, "rev-parse", "HEAD")
        self.assertFalse(self.errors())
        self.amend(MESSAGE)
        self.assertIn("original non-merge", str(self.errors()))
        (self.repo / "README.md").write_text("changed during merge\n")
        self.amend("Merge release")
        self.assertIn("preserve the attested tree", str(self.errors()))


if __name__ == "__main__":
    unittest.main()
