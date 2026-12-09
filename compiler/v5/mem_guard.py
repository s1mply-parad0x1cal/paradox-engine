"""Process memory guard separating anonymous RSS (RssAnon/VmHWM) from page cache (RssFile)."""

from __future__ import annotations

import atexit
import datetime as dt
import json
import os
import resource
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ANON_CAP_BYTES = 32 * (1 << 30)  # 32.0 GiB
DEFAULT_LOG_PATH = ROOT / "docs/v0.5/receipts/p0/mem-telemetry.jsonl"
_INSTALLED_STAGES: set[str] = set()
_PEAK_ANON_BYTES = 0


def read_proc_status_bytes(pid: int | str = "self") -> dict[str, int]:
    fields = {"VmHWM": 0, "VmRSS": 0, "RssAnon": 0, "RssFile": 0, "RssShmem": 0}
    try:
        txt = Path(f"/proc/{pid}/status").read_text(errors="replace")
    except OSError:
        return fields
    for line in txt.splitlines():
        for k in fields:
            if line.startswith(k + ":"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    fields[k] = int(parts[1]) * 1024
                break
    return fields


def sample_memory(stage: str = "", cap_anon_bytes: int = ANON_CAP_BYTES) -> dict[str, Any]:
    global _PEAK_ANON_BYTES
    st = read_proc_status_bytes("self")
    _PEAK_ANON_BYTES = max(_PEAK_ANON_BYTES, st["RssAnon"])
    ru_maxrss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    over_cap = _PEAK_ANON_BYTES > cap_anon_bytes or st["RssAnon"] > cap_anon_bytes
    rec: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage": stage,
        "pid": os.getpid(),
        "vm_hwm_bytes": st["VmHWM"],
        "vm_rss_bytes": st["VmRSS"],
        "rss_anon_bytes": st["RssAnon"],
        "peak_observed_rss_anon_bytes": _PEAK_ANON_BYTES,
        "rss_file_pagecache_bytes": st["RssFile"],
        "rss_shmem_bytes": st["RssShmem"],
        "ru_maxrss_bytes": ru_maxrss_bytes,
        "anon_cap_bytes": cap_anon_bytes,
        "within_anon_cap": not over_cap,
    }
    return rec


def check_anon_cap(stage: str = "", cap_anon_bytes: int = ANON_CAP_BYTES) -> dict[str, Any]:
    rec = sample_memory(stage=stage, cap_anon_bytes=cap_anon_bytes)
    if not rec["within_anon_cap"]:
        raise MemoryError(
            f"Stage {stage!r} exceeded 32.0 GiB RssAnon cap: "
            f"anon={rec['rss_anon_bytes']} peak_anon={rec['peak_observed_rss_anon_bytes']} "
            f"file_cache={rec['rss_file_pagecache_bytes']}"
        )
    return rec


def install_mem_guard(
    stage: str,
    log_path: Path | None = DEFAULT_LOG_PATH,
    cap_anon_bytes: int = ANON_CAP_BYTES,
) -> None:
    if stage in _INSTALLED_STAGES:
        return
    _INSTALLED_STAGES.add(stage)

    def _on_exit() -> None:
        rec = sample_memory(stage=stage, cap_anon_bytes=cap_anon_bytes)
        if log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        print(f"MEM_GUARD {json.dumps(rec)}", flush=True)

    atexit.register(_on_exit)
