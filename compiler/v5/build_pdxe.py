"""Stream Qwen4-35B-A3B Layer-1 PLE shards into canonical PDXE_HOST_Q6 or PDXE_HOST_Q4 sidecars."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .mem_guard import ROOT, check_anon_cap, install_mem_guard, sample_memory

CACHE = ROOT / ".p0-cache/v0.5"
BF16_DIR = CACHE / "bf16"

MAGIC = b"PDXENG2\x00"
VERSION = 2
MODE_PDXE_HOST_Q6 = 1
MODE_PDXE_HOST_Q4 = 2
NUM_ROWS = 160_003_584
HEAD_DIM = 128
GROUP_SIZE = 32
DATA_OFFSET = 4096
MODEL_UUID = uuid.uuid5(
    uuid.NAMESPACE_URL,
    "Qwen/Qwen4-35B-A3B:c93e56b88723044caa5fb44d752795e41f7a0cc8",
).bytes


def pack_q6_chunk(x_bf16: torch.Tensor) -> np.ndarray:
    """Quantize [N, 128] BF16 on GPU to packed 104-B/row uint8 CPU array."""
    n, d = x_bf16.shape
    assert d == HEAD_DIM
    g = x_bf16.float().reshape(n, 4, GROUP_SIZE)
    scale = (g.abs().amax(dim=-1, keepdim=True) / 31.0).clamp(min=1e-8).to(torch.float16)
    sf = scale.float()
    q = torch.round(g / sf).clamp(-31.0, 31.0).to(torch.int32)
    u = (q + 32).reshape(n * 4, GROUP_SIZE).to(torch.int64)

    words = torch.zeros((n * 4, 6), dtype=torch.int64, device=x_bf16.device)
    for j in range(GROUP_SIZE):
        bit = 6 * j
        wi = bit >> 5
        sh = bit & 31
        vj = u[:, j]
        words[:, wi] |= vj << sh
        if sh > 26:
            words[:, wi + 1] |= vj >> (32 - sh)

    out = torch.empty((n, 104), dtype=torch.uint8, device=x_bf16.device)
    out[:, :8] = scale.reshape(n, 4).view(torch.uint8)
    out[:, 8:] = words.to(torch.uint32).reshape(n, 24).view(torch.uint8)
    return out.cpu().numpy()


def pack_q4_chunk(x_bf16: torch.Tensor) -> np.ndarray:
    """Quantize [N, 128] BF16 on GPU to packed 72-B/row uint8 CPU array (group-32 sym FP16 scale + 4-bit nibbles)."""
    n, d = x_bf16.shape
    assert d == HEAD_DIM
    g = x_bf16.float().reshape(n, 4, GROUP_SIZE)
    scale = (g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8).to(torch.float16)
    sf = scale.float()
    q = torch.round(g / sf).clamp(-7.0, 7.0).to(torch.int32)
    u = (q + 8).reshape(n * 4, 4, 8).to(torch.int64)

    words = torch.zeros((n * 4, 4), dtype=torch.int64, device=x_bf16.device)
    for k in range(8):
        words |= u[:, :, k] << (4 * k)

    out = torch.empty((n, 72), dtype=torch.uint8, device=x_bf16.device)
    out[:, :8] = scale.reshape(n, 4).view(torch.uint8)
    out[:, 8:] = words.to(torch.uint32).reshape(n, 16).view(torch.uint8)
    return out.cpu().numpy()


def make_header(mode_id: int, mode_name: str, row_bytes: int, data_bytes: int, data_sha256: bytes) -> bytes:
    hdr = struct.pack(
        "<8sIIQIIIIQQ32s16s",
        MAGIC,
        VERSION,
        mode_id,
        NUM_ROWS,
        HEAD_DIM,
        GROUP_SIZE,
        row_bytes,
        0,
        DATA_OFFSET,
        data_bytes,
        data_sha256,
        MODEL_UUID,
    )
    assert len(hdr) == 104
    meta = json.dumps(
        {
            "format": "PDXE-v2",
            "mode": mode_name,
            "num_rows": NUM_ROWS,
            "head_dim": HEAD_DIM,
            "group_size": GROUP_SIZE,
            "row_bytes": row_bytes,
            "source_revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        },
        separators=(",", ":"),
    ).encode()
    page = bytearray(DATA_OFFSET)
    page[: len(hdr)] = hdr
    assert 128 + len(meta) + 1 <= DATA_OFFSET
    page[128 : 128 + len(meta)] = meta
    return bytes(page)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Qwen4-35B-A3B .pdxe Engram sidecar (Q6 or Q4)")
    parser.add_argument("--mode", choices=["q6", "q4"], default="q6", help="Quantization mode: q6 (104 B/row) or q4 (72 B/row)")
    parser.add_argument("--out", default=None, help="Output .pdxe path")
    parser.add_argument("--receipt", default=None, help="Output build JSON receipt path")
    parser.add_argument("--mem-log", default=None, help="Memory telemetry JSONL path")
    args = parser.parse_args(argv)

    if args.mode == "q6":
        mode_id = MODE_PDXE_HOST_Q6
        mode_name = "PDXE_HOST_Q6"
        row_bytes = 104
        pack_fn = pack_q6_chunk
        default_out = ROOT / "artifacts/Qwen4-35B-A3B-engram-q6-v0.5.pdxe"
        default_receipt = ROOT / "docs/v0.5/receipts/p1/pdxe-build.json"
        default_mem = ROOT / "docs/v0.5/receipts/p1/mem-telemetry.jsonl"
    else:
        mode_id = MODE_PDXE_HOST_Q4
        mode_name = "PDXE_HOST_Q4"
        row_bytes = 72
        pack_fn = pack_q4_chunk
        default_out = ROOT / "artifacts/Qwen4-35B-A3B-engram-q4-v0.5.3.pdxe"
        default_receipt = ROOT / "docs/v0.5.3/receipts/pdxe-q4-build.json"
        default_mem = ROOT / "docs/v0.5.3/receipts/pdxe-q4-mem-telemetry.jsonl"

    out_pdxe = Path(args.out).resolve() if args.out else default_out
    receipt_path = Path(args.receipt).resolve() if args.receipt else default_receipt
    mem_log = Path(args.mem_log).resolve() if args.mem_log else default_mem
    data_bytes = NUM_ROWS * row_bytes

    install_mem_guard(f"build_pdxe_{args.mode}", log_path=mem_log)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out_pdxe.parent.mkdir(parents=True, exist_ok=True)

    idx = json.loads((BF16_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    gpu = torch.device("cuda")
    t0 = time.perf_counter()

    part = out_pdxe.with_suffix(".pdxe.partial")
    data_hasher = hashlib.sha256()
    total_rows = 0
    zero_hdr = bytes(DATA_OFFSET)

    with part.open("w+b", buffering=0) as out_f:
        os.posix_fallocate(out_f.fileno(), 0, DATA_OFFSET + data_bytes)
        out_f.seek(0)
        out_f.write(zero_hdr)

        for si in range(128):
            key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
            shard_path = BF16_DIR / idx[key]
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                t_cpu = sf.get_tensor(key)
            n_rows = int(t_cpu.shape[0])
            assert t_cpu.shape == (n_rows, HEAD_DIM) and t_cpu.dtype == torch.bfloat16
            for r0 in range(0, n_rows, 262_144):
                r1 = min(n_rows, r0 + 262_144)
                chunk_u8 = pack_fn(t_cpu[r0:r1].to(gpu))
                buf = memoryview(chunk_u8)
                data_hasher.update(buf)
                out_f.write(buf)
                del chunk_u8
            del t_cpu
            total_rows += n_rows
            if hasattr(os, "posix_fadvise"):
                sfd = os.open(shard_path, os.O_RDONLY)
                try:
                    os.posix_fadvise(sfd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(sfd)
                if si % 8 == 7:
                    os.posix_fadvise(out_f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if si % 16 == 15 or si == 127:
                mem = check_anon_cap(f"build_pdxe_{args.mode}:shard_{si}")
                print(
                    f"[build_pdxe:{args.mode}] shard={si+1}/128 rows={total_rows}/{NUM_ROWS} "
                    f"anon={mem['rss_anon_bytes']/(1<<30):.2f}GiB elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        assert total_rows == NUM_ROWS
        data_sha = data_hasher.digest()
        hdr_bytes = make_header(mode_id, mode_name, row_bytes, data_bytes, data_sha)
        out_f.seek(0)
        out_f.write(hdr_bytes)
        os.fsync(out_f.fileno())
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(out_f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    part.replace(out_pdxe)
    assert out_pdxe.stat().st_size == DATA_OFFSET + data_bytes

    fh = hashlib.sha256()
    with out_pdxe.open("rb") as f:
        n_read = 0
        while True:
            blk = f.read(8 << 20)
            if not blk:
                break
            fh.update(blk)
            n_read += len(blk)
            if hasattr(os, "posix_fadvise") and (n_read % (256 << 20) == 0):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    file_sha_hex = fh.hexdigest()

    mem = sample_memory()
    rel_out = str(out_pdxe.relative_to(ROOT)) if out_pdxe.is_relative_to(ROOT) else out_pdxe.name
    receipt = {
        "path": rel_out,
        "mode": mode_name,
        "num_rows": NUM_ROWS,
        "head_dim": HEAD_DIM,
        "group_size": GROUP_SIZE,
        "row_bytes": row_bytes,
        "data_offset": DATA_OFFSET,
        "data_bytes": data_bytes,
        "file_bytes": DATA_OFFSET + data_bytes,
        "model_uuid": uuid.UUID(bytes=MODEL_UUID).hex,
        "data_sha256": data_sha.hex(),
        "file_sha256": file_sha_hex,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_rss_anon_bytes": mem["peak_observed_rss_anon_bytes"],
        "vm_hwm_bytes": mem["vm_hwm_bytes"],
        "end_rss_anon_bytes": mem["rss_anon_bytes"],
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
