#!/usr/bin/env python3
"""Disk-guarded, SHA-pinning Hugging Face open-weight preservation & selective shard mirror.

Safety defaults:
- Dry-run (--plan) by default; requires explicit --pull --dest <dir> to write files.
- Queries pinned 40-char HF commit trees via API without fetching weight blobs.
- Enforces hard df reserve margin BEFORE downloading any shard or metadata bundle.
- Supports --metadata-only (< 200 MiB roster check) and --subcomponent {vision,drafter,all}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "manifests" / "upstream_preservation.json"
USER_AGENT = "paradox-cold-mirror/0.8"

WEIGHT_EXTS = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".pte", ".onnx", ".ckpt", ".msgpack")
MEDIA_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".wav", ".mp3", ".flac")
LARGE_TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer.model",
    "tiktoken.model",
    "vocab.json",
    "merges.txt",
}
METADATA_EXACT = {
    "config.json",
    "configuration.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "tiktoken.model",
    "chat_template.jinja",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "modules.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
    "USAGE_POLICY.md",
    "README.md",
    "README-tokenizer.md",
}


class DiskBudgetError(RuntimeError):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("error", "Insufficient disk budget"))
        self.payload = payload


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def hf_fetch_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def hf_fetch_tree(repo: str, rev: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&blobs=true"
    entries = hf_fetch_json(url)
    if not isinstance(entries, list):
        raise RuntimeError(f"Unexpected HF tree payload for {repo}@{rev}")
    out: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
        sha = lfs.get("oid") or item.get("oid") or ""
        out.append(
            {
                "path": str(item.get("path", "")),
                "size": int(lfs.get("size") or item.get("size") or 0),
                "sha256": str(sha),
                "is_lfs": bool(lfs),
            }
        )
    return sorted(out, key=lambda x: x["path"])


def _is_metadata_file(path: str, *, include_large_toks: bool = False) -> bool:
    low = path.lower()
    if low.endswith(WEIGHT_EXTS) or low.endswith(MEDIA_EXTS):
        return False
    if path.startswith("tokenizer-compat/"):
        return include_large_toks and (path in METADATA_EXACT or path.startswith("tokenizer-compat/"))
    if path in LARGE_TOKENIZER_FILES and not include_large_toks:
        return False
    if path in METADATA_EXACT:
        return True
    if path.endswith((".py", ".jinja")) and "/" not in path:
        return True
    if path.endswith(".json") and not path.startswith(".") and "/" not in path:
        return True
    return False


def select_files_for_entry(
    entry: dict[str, Any],
    tree: list[dict[str, Any]],
    *,
    metadata_only: bool,
    subcomponent: str,
    include_all_tokenizers: bool = False,
    index_loader=None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select exact files needed for metadata_only or selective subcomponent (vision/drafter/all)."""
    repo = entry["repo"]
    rev = entry["hf_revision"]
    by_path = {f["path"]: f for f in tree}
    notes: list[str] = []

    if metadata_only:
        is_active_v8 = entry.get("role") in ("v0.8_target", "drafter", "v0.8_vision_sidecar")
        inc_tok = include_all_tokenizers or is_active_v8
        picked = [f for f in tree if _is_metadata_file(f["path"], include_large_toks=inc_tok)]
        if not inc_tok:
            notes.append("Preservation metadata-only: large tokenizer vocab blobs pinned via REMOTE_SHARDS.SHA256SUMS")
        return picked, notes

    if subcomponent == "all":
        picked = [f for f in tree if not f["path"].startswith(".")]
        return picked, notes

    prefixes = (entry.get("subcomponent_prefixes") or {}).get(subcomponent) or []
    meta_files = [f for f in tree if _is_metadata_file(f["path"], include_large_toks=True)]

    if not prefixes:
        # Standalone drafter/encoder repo or repo without prefix mapping: include weights if role matches
        if entry.get("role") == subcomponent:
            return meta_files + [f for f in tree if f["path"].endswith(".safetensors")], notes
        notes.append(f"No '{subcomponent}' prefix mapping for {repo}; selecting metadata files only.")
        return meta_files, notes

    idx_entry = by_path.get("model.safetensors.index.json")
    if idx_entry is not None:
        if index_loader is not None:
            idx_obj = index_loader(repo, rev, "model.safetensors.index.json")
        else:
            idx_obj = hf_fetch_json(f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json")
        weight_map = idx_obj.get("weight_map") or {}
        needed_shards = sorted(
            {
                shard
                for tensor_name, shard in weight_map.items()
                if any(tensor_name.startswith(pref) for pref in prefixes)
            }
        )
        notes.append(
            f"Selective index mapping ({subcomponent}): {len(needed_shards)}/{len(set(weight_map.values()))} shards"
        )
        shard_files = [by_path[sh] for sh in needed_shards if sh in by_path]
        return meta_files + shard_files, notes

    # Single-file safetensors repo
    st_files = [f for f in tree if f["path"] == "model.safetensors"]
    if not st_files:
        st_files = [f for f in tree if f["path"].endswith(".safetensors")]
    return meta_files + st_files, notes


def existing_dest_root(dest: Path) -> Path:
    cur = dest.resolve()
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def sanitize_path_label(p: Path) -> str:
    s = p.as_posix()
    home = Path.home().as_posix()
    if home and home != "/" and s.startswith(home):
        return "<HOME>" + s[len(home):]
    return s


def check_disk_budget(
    dest: Path,
    needed_bytes: int,
    *,
    reserve_gib: float,
    simulate_free_mib: int | None = None,
) -> dict[str, Any]:
    probe_root = existing_dest_root(dest)
    usage = shutil.disk_usage(probe_root)
    free_bytes = int(simulate_free_mib) * 1024 * 1024 if simulate_free_mib is not None else int(usage.free)
    reserve_bytes = int(reserve_gib * (1024 ** 3))
    ok = (needed_bytes + reserve_bytes) <= free_bytes
    info = {
        "dest_probe_root": sanitize_path_label(probe_root),
        "free_bytes": free_bytes,
        "free_gib": round(free_bytes / (1024 ** 3), 3),
        "needed_bytes": needed_bytes,
        "needed_mib": round(needed_bytes / (1024 ** 2), 3),
        "reserve_bytes": reserve_bytes,
        "reserve_gib": round(reserve_gib, 3),
        "ok": ok,
    }
    if not ok:
        raise DiskBudgetError(
            {
                "status": "INSUFFICIENT_DISK_BUDGET",
                "error": (
                    f"Required {info['needed_mib']} MiB + {info['reserve_gib']} GiB reserve "
                    f"exceeds free {info['free_gib']} GiB"
                ),
                **info,
            }
        )
    return info


def download_and_verify(
    repo: str,
    rev: str,
    rel_path: str,
    dest_file: Path,
    expected_size: int,
    expected_sha256: str,
) -> dict[str, Any]:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    if dest_file.is_file() and dest_file.stat().st_size == expected_size:
        h = hashlib.sha256()
        with dest_file.open("rb") as f:
            while chunk := f.read(4 << 20):
                h.update(chunk)
        cur_sha = h.hexdigest()
        if not (len(expected_sha256) == 64 and all(c in "0123456789abcdef" for c in expected_sha256.lower())) or cur_sha == expected_sha256.lower():
            return {"path": rel_path, "bytes": expected_size, "sha256": cur_sha, "cached": True}

    url = f"https://huggingface.co/{repo}/resolve/{rev}/{rel_path}"
    tmp_file = dest_file.with_name(dest_file.name + ".part")
    h = hashlib.sha256()
    total = 0
    try:
        req = urllib.request.Request(url, headers=_hf_headers())
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_file.open("wb") as out:
            while chunk := resp.read(4 << 20):
                out.write(chunk)
                h.update(chunk)
                total += len(chunk)
        actual_sha = h.hexdigest()
        if expected_size > 0 and total != expected_size:
            raise RuntimeError(f"Size mismatch for {repo}/{rel_path}: got {total}, expected {expected_size}")
        if len(expected_sha256) == 64 and all(c in "0123456789abcdef" for c in expected_sha256.lower()):
            if actual_sha != expected_sha256.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch for {repo}/{rel_path}: got {actual_sha}, expected {expected_sha256}"
                )
        os.replace(tmp_file, dest_file)
    except Exception:
        tmp_file.unlink(missing_ok=True)
        raise
    return {"path": rel_path, "bytes": total, "sha256": actual_sha, "cached": False}


def run_mirror(
    *,
    manifest_path: Path,
    models: set[str] | None,
    apache_only: bool,
    metadata_only: bool,
    subcomponent: str,
    pull: bool,
    dest: Path | None,
    reserve_gib: float,
    max_metadata_mib: float,
    simulate_free_mib: int | None,
    include_all_tokenizers: bool = False,
    tree_loader=None,
    index_loader=None,
    downloader=None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(manifest.get("repos", []))
    if apache_only:
        entries = [e for e in entries if e.get("apache_2_0")]
    if models:
        entries = [e for e in entries if e["model_id"] in models or e["repo"] in models]
    if not entries:
        raise ValueError("No manifest entries matched selection filters")

    # Include companion drafter repo automatically when --subcomponent drafter is asked for a paired repo
    by_repo = {e["repo"]: e for e in manifest.get("repos", [])}
    expanded: list[dict[str, Any]] = []
    seen_repos: set[str] = set()
    for e in entries:
        if e["repo"] not in seen_repos:
            expanded.append(e)
            seen_repos.add(e["repo"])
        if subcomponent == "drafter" and e.get("drafter_repo") and e["drafter_repo"] in by_repo:
            d_entry = by_repo[e["drafter_repo"]]
            if d_entry["repo"] not in seen_repos:
                expanded.append(d_entry)
                seen_repos.add(d_entry["repo"])

    fetch_tree_fn = tree_loader or hf_fetch_tree
    dl_fn = downloader or download_and_verify

    plan_entries: list[dict[str, Any]] = []
    total_needed_bytes = 0
    for e in expanded:
        repo = e["repo"]
        rev = e["hf_revision"]
        tree = fetch_tree_fn(repo, rev)
        selected, notes = select_files_for_entry(
            e,
            tree,
            metadata_only=metadata_only,
            subcomponent=subcomponent,
            include_all_tokenizers=include_all_tokenizers,
            index_loader=index_loader,
        )
        entry_bytes = sum(f["size"] for f in selected)
        total_needed_bytes += entry_bytes
        plan_entries.append(
            {
                "model_id": e["model_id"],
                "repo": repo,
                "hf_revision": rev,
                "license": e["license"],
                "apache_2_0": bool(e.get("apache_2_0")),
                "selected_count": len(selected),
                "selected_bytes": entry_bytes,
                "selected_files": selected,
                "remote_all_bytes": sum(f["size"] for f in tree),
                "remote_lfs_shards": [
                    {"path": f["path"], "size": f["size"], "sha256": f["sha256"]}
                    for f in tree
                    if f["is_lfs"]
                ],
                "notes": notes,
            }
        )

    if metadata_only:
        cap_bytes = int(max_metadata_mib * 1024 * 1024)
        if total_needed_bytes > cap_bytes:
            raise DiskBudgetError(
                {
                    "status": "METADATA_BUDGET_EXCEEDED",
                    "error": f"Metadata download {total_needed_bytes} B exceeds cap {cap_bytes} B",
                    "needed_bytes": total_needed_bytes,
                    "cap_bytes": cap_bytes,
                }
            )

    target_dest = dest if dest is not None else Path(".")
    budget = check_disk_budget(
        target_dest,
        total_needed_bytes,
        reserve_gib=reserve_gib,
        simulate_free_mib=simulate_free_mib,
    )

    if not pull:
        return {
            "schema_version": 1,
            "mode": "plan",
            "metadata_only": metadata_only,
            "subcomponent": subcomponent,
            "apache_only": apache_only,
            "disk_budget": budget,
            "total_selected_bytes": total_needed_bytes,
            "total_selected_mib": round(total_needed_bytes / (1024 ** 2), 3),
            "entries": plan_entries,
        }

    if dest is None:
        raise ValueError("--dest is required with --pull")
    dest.mkdir(parents=True, exist_ok=True)

    pulled_entries: list[dict[str, Any]] = []
    for pe in plan_entries:
        slug = f"{pe['repo'].replace('/', '__')}@{pe['hf_revision'][:12]}"
        repo_dir = dest / slug
        repo_dir.mkdir(parents=True, exist_ok=True)
        local_sums: list[str] = []
        downloaded: list[dict[str, Any]] = []
        for f in pe["selected_files"]:
            res = dl_fn(
                pe["repo"],
                pe["hf_revision"],
                f["path"],
                repo_dir / f["path"],
                f["size"],
                f["sha256"],
            )
            downloaded.append(res)
            local_sums.append(f"{res['sha256']}  {f['path']}")
        (repo_dir / "SHA256SUMS").write_text("\n".join(local_sums) + "\n", encoding="utf-8")

        remote_lines = [f"{sh['sha256']}  {sh['path']}" for sh in pe["remote_lfs_shards"]]
        (repo_dir / "REMOTE_SHARDS.SHA256SUMS").write_text(
            ("\n".join(remote_lines) + "\n") if remote_lines else "", encoding="utf-8"
        )
        receipt = {
            "schema_version": 1,
            "model_id": pe["model_id"],
            "repo": pe["repo"],
            "hf_revision": pe["hf_revision"],
            "license": pe["license"],
            "apache_2_0": pe["apache_2_0"],
            "metadata_only": metadata_only,
            "subcomponent": subcomponent,
            "downloaded_files": len(downloaded),
            "downloaded_bytes": sum(d["bytes"] for d in downloaded),
            "remote_lfs_shard_count": len(pe["remote_lfs_shards"]),
            "remote_all_bytes": pe["remote_all_bytes"],
            "notes": pe["notes"],
        }
        (repo_dir / "MIRROR_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        pulled_entries.append({**receipt, "slug": slug})

    return {
        "schema_version": 1,
        "mode": "pull",
        "metadata_only": metadata_only,
        "subcomponent": subcomponent,
        "apache_only": apache_only,
        "disk_budget": budget,
        "total_downloaded_bytes": sum(x["downloaded_bytes"] for x in pulled_entries),
        "total_downloaded_mib": round(sum(x["downloaded_bytes"] for x in pulled_entries) / (1024 ** 2), 3),
        "entries": pulled_entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paradox Inference disk-guarded open-weight preservation utility")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to upstream preservation JSON manifest")
    parser.add_argument("--models", default=None, help="Comma-separated model_id or repo filter")
    parser.add_argument("--apache-only", action="store_true", help="Restrict selection to Apache-2.0 licensed entries")
    parser.add_argument("--metadata-only", action="store_true", help="Pull/plan configs, indexes, tokenizers & SHA manifests only")
    parser.add_argument("--subcomponent", choices=["vision", "drafter", "all"], default="all", help="Subcomponent selection")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Dry-run plan only (default)")
    mode.add_argument("--pull", action="store_true", help="Download and SHA-256 verify selected files into --dest")
    parser.add_argument("--dest", type=Path, default=None, help="Destination root directory for --pull or budget check")
    parser.add_argument("--reserve-gib", type=float, default=32.0, help="Mandatory free disk reserve in GiB")
    parser.add_argument("--max-metadata-mib", type=float, default=200.0, help="Hard byte ceiling for --metadata-only in MiB")
    parser.add_argument("--simulate-free-mib", type=int, default=None, help="Test hook: override detected free space (MiB)")
    parser.add_argument("--include-all-tokenizers", action="store_true", help="Under --metadata-only, also pull large tokenizer blobs for preservation-only repos")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args(argv)

    models = {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None
    try:
        res = run_mirror(
            manifest_path=args.manifest,
            models=models,
            apache_only=args.apache_only,
            metadata_only=args.metadata_only,
            subcomponent=args.subcomponent,
            pull=args.pull,
            dest=args.dest,
            reserve_gib=args.reserve_gib,
            max_metadata_mib=args.max_metadata_mib,
            simulate_free_mib=args.simulate_free_mib,
            include_all_tokenizers=args.include_all_tokenizers,
        )
    except DiskBudgetError as exc:
        print(json.dumps(exc.payload, indent=2), file=sys.stderr)
        return 2
    except urllib.error.HTTPError as exc:
        print(json.dumps({"status": "HTTP_ERROR", "code": exc.code, "reason": str(exc.reason)}), file=sys.stderr)
        return 3

    out_text = json.dumps(res, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(out_text, encoding="utf-8")
    print(out_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
