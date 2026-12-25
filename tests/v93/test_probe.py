"""Air-gapped L4 fixture checks. Mock all GPU, file verification and energy calls."""
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
loader = SourceFileLoader("probe_93", str(ROOT / "tools/paradox-probe"))
probe = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
sys.modules[loader.name] = probe
loader.exec_module(probe)
MANIFEST = ROOT / "manifests/models.json"
MODELS = json.loads(MANIFEST.read_bytes())["models"]
QWEN, = [m for m in MODELS if m["base_model"] == "Qwen/Qwen3.5-9B"]


class FixtureTest(unittest.TestCase):
    def test_scope(self):
        for entry in MODELS:
            expected = ["--ctx-size", "32768"] if entry == QWEN else []
            self.assertEqual(probe.fixture_context_args(entry), expected)

    def fixture(self, stage, text_arena, vram=8192):
        dev = SimpleNamespace(backend="hip", arch="gfx1030", ordinal=0, drm_card="", vram_total_bytes=vram << 20)
        vision = QWEN["vision_sidecar"]["vision_arena_bytes"]
        meta = dict(vision_arena_bytes=vision, special_tokens={"image_token_id": 90})
        calls = []

        def child(cmd, *args, **kwargs):
            self.assertEqual(cmd.count("--ctx-size"), 1)
            self.assertEqual(cmd[cmd.index("--ctx-size")+1], "32768")
            alloc, size = 1, text_arena
            if "rollback" in cmd:
                calls.append("rollback")
                rows = [dict(ring_diff_u32=0, state_diff_u32=0, conv_diff_u32=0, hidden_diff_u32=0)] * 9
            elif "bench" in cmd:
                calls.append("bench")
                self.assertEqual(cmd[-1], "4096")
                rows = [dict(k=k, tokens=[1], hot=int(k>0), steps=1, timed_h2d=0, timed_d2h=40,
                             seconds=1) for k in (0, 6)] * 24
            else:
                alloc, size = 2, 5169451008 + vision
                if "vit-dump" in cmd:
                    calls.append("vit-dump")
                    Path(cmd[-1]).write_bytes(struct.pack("<4iH", 1, 1, 1, 1, 1))
                    rows = []
                else:
                    self.assertIn("mm-generate", cmd)
                    calls.append("mm-generate")
                    rows = [{"tokens": list(range(16))}]
            return dict(returncode=0, timed_out=False, elapsed_sec=1., drm_samples=[],
                        stdout="\n".join(map(json.dumps, rows)), stderr=f"PDX_EXIT_TRAFFIC {alloc} {size} {alloc}")

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(probe, "stage_executable", return_value=("mock", [])), \
             patch.object(probe, "verify_model_artifact", return_value=(True, "mock.pdx", None, "")), \
             patch.object(probe, "verify_pdxv_sidecar", return_value=(True, "mock.pdxv", meta, "")), \
             patch.object(probe, "EnergyMonitor"), patch.object(probe, "run_child_timed", side_effect=child):
            root = Path(tmp)
            options = dict(with_vision=True) if stage == probe.run_stage4_qualify else {}
            result = stage(dev, root, root, MANIFEST, root, root, root, root, 768, root, 5, False,
                           model_filter={QWEN["model_id"]}, **options)
        return result["status"], calls

    def test_9b_admission_and_traffic(self):
        self.assertEqual(probe.model_capacity_bytes(QWEN), 5169451008)
        for stage, calls in [(probe.run_stage3_operators, ["rollback"] * 3),
                             (probe.run_stage4_qualify, ["bench", "vit-dump", "vit-dump", "mm-generate"])]:
            self.assertEqual(self.fixture(stage, 5169451008), ("PASS", calls))
            self.assertEqual(self.fixture(stage, 5875675136)[0], "FAIL")
            self.assertEqual(self.fixture(stage, 5169451008, 4096), ("SKIPPED_CAPACITY", []))


if __name__ == "__main__":
    unittest.main()
