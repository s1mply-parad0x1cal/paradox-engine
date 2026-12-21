"""Air-gapped Gemma probe controls. Mock all GPU calls and all network I/O."""

import base64
import importlib.util
import json
import struct
import sys
import tempfile
import time
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import zlib

ROOT = Path(__file__).resolve().parents[1]
loader = SourceFileLoader("gemma_probe", str(ROOT / "tools/paradox-probe"))
probe = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
sys.modules[loader.name] = probe
loader.exec_module(probe)
MODEL = "Gemma-4-12B-it-idp-v2-v0.9"


def generated(k, n):
    return dict(pos=4096, k=k, hot=0, steps=n, timed_h2d=0, timed_d2h=n * 40,
                tokens=list(range(n)), seconds=1, unix_us=10)


def child(rows, released=1):
    return dict(timed_out=False, returncode=0, stdout="".join(json.dumps(x) + "\n" for x in rows),
                stderr=f"Gemma fences intact\nPDX_EXIT_TRAFFIC 1 8192 {released}\n")


class TestGemmaProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dev = SimpleNamespace(backend="hip", arch="gfx1030", ordinal=0, drm_card="", vram_total_bytes=2**34)
        self.entry = dict(model_id=MODEL, sha256="a"*64, byte_size=4096, arena_bytes=8192,
                          chat_template_family="gemma4_unified", pdx_filename="gemma.pdx",
                          pdx_format_version=2)

    def run_probe(self, responses, operators=False, **kwargs):
        with patch.object(probe, "run_child_timed", side_effect=responses), patch.object(probe, "EnergyMonitor") as monitor:
            monitor.return_value.__enter__.return_value.integrate_window.return_value = {"energy_joules": 12}
            return probe.gemma_fixture(self.dev, "mock", [], self.entry, self.root / "gemma.pdx",
                                       "profile", 0, 5, False, operators=operators, **kwargs)

    def test_model_tag_and_stage_dispatch(self):
        self.assertEqual(probe.PROBE_VERSION, "0.2.8")
        self.assertEqual(probe.model_tag_from_id(MODEL), "gemma4")
        self.assertEqual(probe.model_tag_from_id("EmbeddingGemma-2"), "encoder")
        self.assertEqual(probe.model_tag_from_id("Qwen3.5-2B"), "2b")
        manifest = self.root / "models.json"
        manifest.write_text(json.dumps({"models": [self.entry]}))
        with patch.object(probe, "stage_executable", return_value=("mock", [])), \
             patch.object(probe, "verify_model_artifact", return_value=(True, self.root/"model", None, "")), \
             patch.object(probe, "gemma_fixture", return_value={"status": "PASS"}) as fixture:
            for stage in (probe.run_stage3_operators, probe.run_stage4_qualify):
                res = stage(self.dev, self.root, self.root, manifest, self.root, None, None, None,
                            0, self.root, 5, False)
                self.assertEqual(res["status"], "PASS")
                self.assertEqual(fixture.call_args.kwargs["operators"], stage is probe.run_stage3_operators)

    def test_operators_complete_and_exact(self):
        rows = [dict(pos=p, rollback=i) for p in (31, 1020, 2046) for i in range(1, 10)]
        rows += [dict(termination=w, cache_hit=int(w < 100)) for w in (1, 16, 17, 129, 1024)]
        rows += [generated(8, 32) for _ in range(6)]
        self.assertEqual(self.run_probe([child(rows)], True)["status"], "PASS")
        for broken in (rows[1:], rows[:-1], [rows[1]] + rows[1:]):
            self.assertEqual(self.run_probe([child(broken)], True)["status"], "FAIL")
        rows[-1]["tokens"][0] += 1
        self.assertEqual(self.run_probe([child(rows)], True)["status"], "FAIL")

    def test_greedy_parity_traffic_canaries_and_teardown(self):
        a, b = generated(0, 64), generated(4, 64)
        result = self.run_probe([child([a]), child([b])])
        self.assertEqual(result["status"], "PASS")
        self.assertNotIn("tokens", json.dumps(result))
        for bad in (child([dict(b, tokens=[0]*64)]), child([dict(b, pos=64)]), child([dict(b, timed_h2d=1)]),
                    child([dict(b, timed_d2h=0)]), child([b], released=0), child([]),
                    dict(child([b]), stderr="PDX_EXIT_TRAFFIC 1 8192 1")):
            self.assertEqual(self.run_probe([child([a]), bad])["status"], "FAIL")
        self.assertEqual(self.run_probe([{"timed_out": True}])["status"], "TIMEOUT")

    def test_sidecar_and_tokenizer_admission(self):
        self.entry["vision_sidecar"] = dict(pdxv_filename="missing.pdxv", vision_arena_bytes=65536, sha256="b"*64)
        self.assertEqual(self.run_probe([], with_vision=True)["status"], "FAIL")
        meta = dict(vision_arena_bytes=65536, vision_operator="GEMMA4_UNIFIED_MM")
        with patch.object(probe, "verify_pdxv_sidecar", return_value=(True, "unused", meta, "b"*64)):
            (self.root/"tokenizer.json").write_text("{}")
            self.entry["tokenizer_sha256"] = "c"*64
            self.assertIn("tokenizer", self.run_probe([], with_vision=True)["error"])
        self.dev.vram_total_bytes = 16384
        self.assertEqual(self.run_probe([], with_vision=True)["status"], "unsupported_capacity")

    def test_synthetic_wav_and_png(self):
        waves = []
        for floating in (False, True):
            image, _, audio = probe.gemma_pattern(floating)["messages"][0]["content"]
            url = image["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/png;base64,"))
            png = base64.b64decode(url.split(",")[1], validate=True)
            self.assertEqual(struct.unpack_from(">II", png, 16), (96, 96))
            self.assertEqual(len(zlib.decompress(png[41:])), 96 * (1 + 96*3))
            wav = base64.b64decode(audio["input_audio"]["data"], validate=True)
            self.assertEqual(struct.unpack_from("<HHI", wav, 20), (3 if floating else 1, 1, 16000))
            self.assertEqual(struct.unpack_from("<I", wav, 4)[0], len(wav) - 8)
            waves.append(struct.unpack("<1281f" if floating else "<1281h", wav[44:]))
        self.assertEqual(tuple(x/32768 for x in waves[0]), waves[1])

    def test_observer_confirms_both_formats_and_rejects_stale_or_divergent_replies(self):
        tr = dict(visual_token_budget=70, visual_tokens=64, audio_frames=3, audio_ms=80.0625,
                  audio_embed_ms=.15, spec_k=4, aborted=False, prompt_tokens=96, completion_tokens=4)
        state = dict(pid=42, model_id=MODEL, vision_operator="GEMMA4_UNIFIED_MM", vision_local_arena=True,
                     device_bdf="same", vision_device_bdf="same", vision_offload=False, busy=False, turns=[tr])
        data = dict(choices=[{"message": {"role": "assistant", "content": "red and blue"}}],
                    usage=dict(prompt_tokens=96, completion_tokens=4))
        def exchange(last, reply=data):
            with patch.object(probe, "gemma_http", side_effect=[data, state, reply, last]):
                return probe.gemma_exchange(1, 42, 9, self.entry)
        both = dict(state, turns=[tr, tr])
        self.assertEqual(len(exchange(both)), 2)
        for bad in (state, dict(both, vision_offload=True), dict(both, pid=99),
                    dict(both, turns=[tr, dict(tr, audio_frames=2)]), dict(both, turns=[tr, dict(tr, aborted=True)])):
            with self.assertRaises(ValueError):
                exchange(bad)
        with self.assertRaises(ValueError):
            exchange(both, dict(data, choices=[{"message": {"role": "assistant", "content": "other"}}]))

    def test_loopback_only_no_redirect(self):
        with patch.object(probe.http.client, "HTTPConnection") as conn:
            conn.return_value.getresponse.return_value.status = 302
            with self.assertRaises(ValueError):
                probe.gemma_http(1234, time.monotonic()+1, "/v1/paradox/state")
            self.assertEqual(conn.call_args.args, ("127.0.0.1", 1234))
            self.assertEqual(conn.return_value.request.call_count, 1)
            conn.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
