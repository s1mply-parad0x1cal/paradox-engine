#!/usr/bin/env python3
"""Unit tests for tools/cold_mirror.py and manifests/upstream_preservation.json."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import cold_mirror as cm  # noqa: E402


class ColdMirrorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest_path = ROOT / "manifests" / "upstream_preservation.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def test_manifest_completeness_and_shas(self) -> None:
        repos = {e["repo"]: e for e in self.manifest["repos"]}
        expected = {
            "meta-models/Muse-Glimmer-30B",
            "meta-models/Muse-Glimmer-30B-assistant",
            "Qwen/Qwen3.5-2B",
            "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.5-27B",
            "Qwen/Qwen4-35B-A3B",
            "google/embeddinggemma-2",
            "google/gemma-4-12B",
            "google/gemma-4-31B",
            "thinkingmachines/Inkling-2-Mini",
            "JetBrains/Mellum2.1-12B-A2.5B-Thinking",
            "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            "LiquidAI/LFM2.5-24B-A2B",
        }
        self.assertTrue(expected.issubset(repos.keys()))
        for repo, e in repos.items():
            self.assertEqual(len(e["hf_revision"]), 40, f"Bad SHA for {repo}")
            if "LFM2.5" in repo:
                self.assertFalse(e["apache_2_0"])
            else:
                self.assertTrue(e["apache_2_0"])

    def test_selective_vision_shard_mapping(self) -> None:
        repos = {e["repo"]: e for e in self.manifest["repos"]}

        def fake_tree_9b():
            return [
                {"path": "config.json", "size": 1024, "sha256": "a" * 64, "is_lfs": False},
                {"path": "model.safetensors.index.json", "size": 2048, "sha256": "b" * 64, "is_lfs": False},
                {"path": "model.safetensors-00001-of-00004.safetensors", "size": 5 << 30, "sha256": "1" * 64, "is_lfs": True},
                {"path": "model.safetensors-00004-of-00004.safetensors", "size": 3 << 30, "sha256": "4" * 64, "is_lfs": True},
            ]

        def fake_idx(repo, rev, path):
            if repo == "Qwen/Qwen3.5-9B":
                return {
                    "weight_map": {
                        "model.language_model.layers.0.mlp.weight": "model.safetensors-00001-of-00004.safetensors",
                        "model.visual.blocks.0.attn.qkv.weight": "model.safetensors-00004-of-00004.safetensors",
                    }
                }
            raise AssertionError(repo)

        sel, notes = cm.select_files_for_entry(
            repos["Qwen/Qwen3.5-9B"], fake_tree_9b(), metadata_only=False, subcomponent="vision", index_loader=fake_idx
        )
        paths = [f["path"] for f in sel]
        self.assertIn("model.safetensors-00004-of-00004.safetensors", paths)
        self.assertNotIn("model.safetensors-00001-of-00004.safetensors", paths)
        self.assertIn("1/2 shards", notes[0])

        # Also test Qwen3.5-27B (1/11) and Qwen4-35B-A3B (4/33)
        tree_35b = [
            {"path": "config.json", "size": 100, "sha256": "a" * 64, "is_lfs": False},
            {"path": "model.safetensors.index.json", "size": 200, "sha256": "b" * 64, "is_lfs": False},
            *[
                {"path": f"model-{i:05d}-of-00033.safetensors", "size": 3 << 30, "sha256": f"{i:064x}", "is_lfs": True}
                for i in range(1, 34)
            ],
        ]
        idx_35b = {
            "weight_map": {
                "model.language_model.layers.0.mlp.gate.weight": "model-00001-of-00033.safetensors",
                "model.visual.blocks.0.norm1.weight": "model-00033-of-00033.safetensors",
                "model.visual.blocks.0.attn.qkv.weight": "model-00032-of-00033.safetensors",
                "model.visual.blocks.0.attn.proj.weight": "model-00031-of-00033.safetensors",
                "model.visual.pos_embed.weight": "model-00011-of-00033.safetensors",
            }
        }
        sel_35b, notes_35b = cm.select_files_for_entry(
            repos["Qwen/Qwen4-35B-A3B"],
            tree_35b,
            metadata_only=False,
            subcomponent="vision",
            index_loader=lambda *a: idx_35b,
        )
        paths_35b = [f["path"] for f in sel_35b]
        for wanted in ("00011", "00031", "00032", "00033"):
            self.assertIn(f"model-{wanted}-of-00033.safetensors", paths_35b)
        self.assertNotIn("model-00001-of-00033.safetensors", paths_35b)
        self.assertIn("4/5 shards", notes_35b[0])

    def test_plan_dry_run_and_disk_budget_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "mirror"

            def fake_tree(repo, rev):
                return [
                    {"path": "config.json", "size": 500, "sha256": "0" * 64, "is_lfs": False},
                    {"path": "model-00001.safetensors", "size": 40 << 30, "sha256": "f" * 64, "is_lfs": True},
                ]

            res = cm.run_mirror(
                manifest_path=self.manifest_path,
                models={"Qwen3.5-2B"},
                apache_only=True,
                metadata_only=True,
                subcomponent="all",
                pull=False,
                dest=dest,
                reserve_gib=1.0,
                max_metadata_mib=200.0,
                simulate_free_mib=4096,
                tree_loader=fake_tree,
            )
            self.assertEqual(res["mode"], "plan")
            self.assertEqual(res["total_selected_bytes"], 500)
            self.assertFalse(dest.exists())

            with self.assertRaises(cm.DiskBudgetError) as ctx:
                cm.run_mirror(
                    manifest_path=self.manifest_path,
                    models={"Qwen3.5-2B"},
                    apache_only=True,
                    metadata_only=False,
                    subcomponent="all",
                    pull=True,
                    dest=dest,
                    reserve_gib=32.0,
                    max_metadata_mib=200.0,
                    simulate_free_mib=1024,
                    tree_loader=fake_tree,
                    downloader=lambda *a: self.fail("downloader should not run when disk budget fails"),
                )
            self.assertEqual(ctx.exception.payload["status"], "INSUFFICIENT_DISK_BUDGET")
            self.assertFalse(dest.exists())

    def test_pull_atomic_and_sha_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "meta"
            payload = b'{"hidden_size": 6656}'
            dig = hashlib.sha256(payload).hexdigest()

            def fake_tree(repo, rev):
                return [
                    {"path": "config.json", "size": len(payload), "sha256": dig, "is_lfs": False},
                    {"path": "model-00001.safetensors", "size": 1 << 30, "sha256": "a" * 64, "is_lfs": True},
                ]

            def fake_dl(repo, rev, rel_path, dst, exp_sz, exp_sha):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(payload)
                return {"path": rel_path, "bytes": len(payload), "sha256": dig, "cached": False}

            res = cm.run_mirror(
                manifest_path=self.manifest_path,
                models={"Muse-Glimmer-30B"},
                apache_only=True,
                metadata_only=True,
                subcomponent="all",
                pull=True,
                dest=dest,
                reserve_gib=1.0,
                max_metadata_mib=200.0,
                simulate_free_mib=4096,
                tree_loader=fake_tree,
                downloader=fake_dl,
            )
            self.assertEqual(res["mode"], "pull")
            slug_dir = dest / "meta-models__Muse-Glimmer-30B@1297fd7dfeac"
            self.assertTrue((slug_dir / "config.json").is_file())
            self.assertTrue((slug_dir / "REMOTE_SHARDS.SHA256SUMS").is_file())
            self.assertIn("a" * 64, (slug_dir / "REMOTE_SHARDS.SHA256SUMS").read_text())


if __name__ == "__main__":
    unittest.main()
