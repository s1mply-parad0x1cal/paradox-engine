"""Air-gapped encoder probes fail closed on bad tensors, exits and unsupported traffic."""

import base64
import importlib.util
import json
import math
import os
import struct
import sys
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/models.json"
loader = SourceFileLoader("paradox_probe", str(ROOT / "tools/paradox-probe"))
probe = importlib.util.module_from_spec(
    importlib.util.spec_from_loader(loader.name, loader)
)
sys.modules[loader.name] = probe
loader.exec_module(probe)


class TestEncoderProbe(unittest.TestCase):
    def setUp(self):
        self.entry = next(
            x
            for x in json.loads(MANIFEST.read_text())["models"]
            if x.get("task") == "embedding"
        )
        fixture = json.loads(
            MANIFEST.with_name("embeddinggemma-2-probe.json").read_text()
        )
        ref = base64.b64decode(fixture["reference_fp32"])
        self.output = bytearray()
        for d in (768, 512, 256, 128):
            for i in range(3):
                row = struct.unpack_from(f"<{d}f", ref, 4 * 768 * i)
                length = math.sqrt(sum(x * x for x in row))
                self.output += struct.pack(f"<{d}f", *(x / length for x in row))

    def run_probe(self, output, released=1, operators=False):
        child = {
            "timed_out": False,
            "returncode": 0,
            "stdout": output,
            "stderr": f"PDX_EXIT_TRAFFIC 1 360681472 {released}",
        }
        with patch.object(probe, "run_child_timed", return_value=child):
            return probe.encoder_fixture(
                SimpleNamespace(backend="hip", ordinal=0),
                "unused",
                [],
                Path(self.entry["pdx_filename"]),
                self.entry,
                MANIFEST,
                ROOT,
                5,
                False,
                operators,
            )

    def test_cosine_norm_and_allocator(self):
        good = self.run_probe(self.output)
        self.assertEqual(good["status"], "PASS")
        self.assertEqual(set(good["mrl"]), {"768", "512", "256", "128"})
        self.assertEqual(self.run_probe(self.output, released=0)["status"], "FAIL")
        self.assertEqual(self.run_probe(self.output[:-4])["status"], "FAIL")
        self.assertEqual(self.run_probe(self.output, operators=True)["status"], "FAIL")
        for val in (float("nan"), 1.0):
            corrupt = self.output[:]
            struct.pack_into("<f", corrupt, len(corrupt) - 4, val)
            self.assertEqual(self.run_probe(corrupt)["status"], "FAIL")
        self.output[:3072] = self.output[3072:6144]
        self.assertEqual(self.run_probe(self.output)["status"], "FAIL")

    def test_binary_and_text_transport(self):
        def run(script, payload=None):
            return probe.run_child_timed(
                [sys.executable, "-c", script],
                ROOT,
                os.environ.copy(),
                3,
                candidates_checked=["test"],
                input_bytes=payload,
            )

        self.assertEqual(run("print('ok')")["stdout"], "ok\n")
        raw = bytes(range(256))
        self.assertEqual(
            run("import sys;sys.stdout.buffer.write(sys.stdin.buffer.read())", raw)[
                "stdout"
            ],
            raw,
        )
        with self.assertRaises(probe.StageEnvironmentError):
            run(
                "import sys;sys.stderr.write('undefined symbol: test');sys.exit(1)", raw
            )

    def test_verify_pdxv_sidecar_integrity(self):
        import hashlib, tempfile, zlib

        def _make_pdxv(path: Path, magic: bytes, parent_sha: str, dir_sha_override: bytes | None = None) -> tuple[int, int, str]:
            zdir = zlib.compress(json.dumps({
                "pdxv_format_version": 1,
                "parent_pdx_sha256": parent_sha,
                "vision_operator": "GEMMA4_BIDIR_VIT",
                "vision_arena_bytes": 4096 * 16,
            }).encode("utf-8"))
            file_bytes = 65536
            arena_bytes = 4096 * 16
            dsha = dir_sha_override if dir_sha_override is not None else hashlib.sha256(zdir).digest()
            hdr = struct.pack("<8sIIQQ32s", magic, 1, len(zdir), file_bytes, arena_bytes, dsha)
            buf = bytearray(file_bytes)
            buf[:64] = hdr
            buf[4096:4096 + len(zdir)] = zdir
            path.write_bytes(bytes(buf))
            return file_bytes, arena_bytes, hashlib.sha256(bytes(buf)).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_ok = tdp / "ok.pdxv"
            fb, ab, fsha = _make_pdxv(p_ok, b"PDXVIS1\x00", self.entry["sha256"])
            fake_entry = {
                "sha256": self.entry["sha256"],
                "vision_sidecar": {
                    "pdxv_filename": "ok.pdxv",
                    "byte_size": fb,
                    "vision_arena_bytes": ab,
                    "sha256": fsha,
                },
            }
            ok, _p, _m, _d = probe.verify_pdxv_sidecar(fake_entry, tdp)
            self.assertTrue(ok)

            # Tampered parent_pdx_sha256 fails closed
            p_bad_parent = tdp / "bad_parent.pdxv"
            fb2, ab2, fsha2 = _make_pdxv(p_bad_parent, b"PDXVIS1\x00", "0" * 64)
            bad_e = dict(fake_entry, vision_sidecar={"pdxv_filename": "bad_parent.pdxv", "byte_size": fb2, "vision_arena_bytes": ab2, "sha256": fsha2})
            self.assertFalse(probe.verify_pdxv_sidecar(bad_e, tdp)[0])

            # Bad magic fails closed
            p_bad_magic = tdp / "bad_magic.pdxv"
            fb3, ab3, fsha3 = _make_pdxv(p_bad_magic, b"BADMAG1\x00", self.entry["sha256"])
            bad_m = dict(fake_entry, vision_sidecar={"pdxv_filename": "bad_magic.pdxv", "byte_size": fb3, "vision_arena_bytes": ab3, "sha256": fsha3})
            self.assertFalse(probe.verify_pdxv_sidecar(bad_m, tdp)[0])

            # Bad directory_sha256 fails closed
            p_bad_dsha = tdp / "bad_dsha.pdxv"
            fb4, ab4, fsha4 = _make_pdxv(p_bad_dsha, b"PDXVIS1\x00", self.entry["sha256"], dir_sha_override=b"\xff" * 32)
            bad_d = dict(fake_entry, vision_sidecar={"pdxv_filename": "bad_dsha.pdxv", "byte_size": fb4, "vision_arena_bytes": ab4, "sha256": fsha4})
            self.assertFalse(probe.verify_pdxv_sidecar(bad_d, tdp)[0])


if __name__ == "__main__":
    unittest.main()
