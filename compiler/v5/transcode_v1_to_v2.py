#!/usr/bin/env python3
"""Losslessly transcode legacy .pdx v1 (Qwen3.5-9B / Qwen3.5-27B) containers into .pdx v2.

Copies [min_entry_offset .. file_bytes) verbatim with zero re-quantization and
zero weight/scale bit changes while upgrading the 64-byte DiskHeader and
writing a complete .pdx v2 JSON directory (opcodes, dense/hybrid shape,
4096-byte aligned slabs, hybrid_state_slices, scratchpad_slices, template
family, and tokenizer normalizer metadata).
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import resource
import struct
import zlib
from pathlib import Path
from typing import Any

MAGIC = b"PDXIDP1\x00"
HEADER_STRUCT = struct.Struct("<8sIIQQ32s")
DIRECTORY_OFFSET = 4096
CHUNK_BYTES = 16 * 1024 * 1024


def _log_rss() -> None:
    try:
        vm_hwm = None
        rss_anon = None
        for line in Path("/proc/self/status").read_text(errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                vm_hwm = line.split(":", 1)[1].strip()
            elif line.startswith("RssAnon:"):
                rss_anon = line.split(":", 1)[1].strip()
        ru = resource.getrusage(resource.RUSAGE_SELF)
        print(f"[mem_guard] exit VmHWM={vm_hwm} RssAnon={rss_anon} ru_maxrss_kib={ru.ru_maxrss}")
    except OSError:
        pass


atexit.register(_log_rss)


SPECS: dict[str, dict[str, Any]] = {
    "9b": {
        "expected_file_bytes": 3702685696,
        "expected_arena_bytes": 5169451008,
        "model_id": "Qwen3.5-9B-idp-v2-v0.5.1",
        "source_model": "Qwen/Qwen3.5-9B",
        "chat_template_family": "qwen35",
        "tokenizer_normalizer": "NFC",
        "engram_mode": "NONE",
        "execution_plan": {"topology": "dense_gqa", "use_replay": False},
        "model_descriptor": {
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 32,
            "mtp_num_hidden_layers": 1,
            "context": 32768,
            "vocab_size": 248320,
            "hc_count": 1,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rotary_dim": 64,
            "attn_output_gate": True,
            "rms_norm_eps": 1e-6,
            "layer_types": [("full_attention" if (i % 4) == 3 else "linear_attention") for i in range(32)],
        },
        "hybrid_state_slices": [
            {"offset": 3702685696, "bytes": 641728512},
            {"offset": 4344414208, "bytes": 226492416},
            {"offset": 4570906624, "bytes": 10616832},
            {"offset": 4581523456, "bytes": 16384},
        ],
        "scratchpad_slices": [
            {"offset": 4581539840, "bytes": 16777216},
            {"offset": 4598317056, "bytes": 42074112},
            {"offset": 4640391168, "bytes": 75497472},
            {"offset": 4715888640, "bytes": 7864320},
            {"offset": 4723752960, "bytes": 50331648},
            {"offset": 4774084608, "bytes": 201326592},
            {"offset": 4975411200, "bytes": 100663296},
            {"offset": 5076074496, "bytes": 67108864},
            {"offset": 5143183360, "bytes": 17879040},
            {"offset": 5161062400, "bytes": 8388608},
        ],
    },
    "27b": {
        "expected_file_bytes": 10765615104,
        "expected_arena_bytes": 13705961472,
        "model_id": "Qwen3.5-27B-idp-v2-v0.5.1",
        "source_model": "Qwen/Qwen3.5-27B",
        "chat_template_family": "qwen35",
        "tokenizer_normalizer": "NFC",
        "engram_mode": "NONE",
        "execution_plan": {"topology": "dense_gqa", "use_replay": True},
        "hybrid_state_slices": [
            {"offset": 10765615104, "bytes": 2424307712},
            {"offset": 13189922816, "bytes": 75497472},
            {"offset": 13265420288, "bytes": 2949120},
            {"offset": 13268369408, "bytes": 332928},
            {"offset": 13268705280, "bytes": 1048576},
        ],
        "scratchpad_slices": [
            {"offset": 13269753856, "bytes": 78446592},
            {"offset": 13348200448, "bytes": 993280},
            {"offset": 13349195776, "bytes": 17860608},
            {"offset": 13367058432, "bytes": 8847360},
            {"offset": 13375905792, "bytes": 31457280},
            {"offset": 13407363072, "bytes": 9191424},
            {"offset": 13416554496, "bytes": 41943040},
            {"offset": 13458497536, "bytes": 247463936},
        ],
    },
}


def read_pdx_header_and_dir(path: Path) -> tuple[int, int, int, bytes, dict[str, Any]]:
    with path.open("rb") as f:
        hdr = f.read(HEADER_STRUCT.size)
        magic, ver, dir_bytes, file_bytes, arena_bytes, dir_sha = HEADER_STRUCT.unpack(hdr)
        if magic != MAGIC:
            raise ValueError(f"Bad PDX magic in {path}: {magic!r}")
        if file_bytes != path.stat().st_size:
            raise ValueError(f"File size mismatch in {path}: header={file_bytes} disk={path.stat().st_size}")
        f.seek(DIRECTORY_OFFSET)
        zbytes = f.read(dir_bytes)
        if hashlib.sha256(zbytes).digest() != dir_sha:
            raise ValueError(f"Directory SHA mismatch in {path}")
        meta = json.loads(zlib.decompress(zbytes))
    return ver, file_bytes, arena_bytes, dir_sha, meta


def build_layers_table(spec_key: str, model_desc: dict[str, Any]) -> list[dict[str, Any]]:
    layer_types: list[str] = list(model_desc["layer_types"])
    hidden = int(model_desc["hidden_size"])
    inter = int(model_desc["intermediate_size"])
    std_res = {
        "opcode": "STD_RESIDUAL_1S",
        "params": {"hc": 1, "hidden": hidden, "zero_centered": True, "eps": 1e-6},
    }
    ffn_op = {
        "opcode": "FFN_DENSE_SWIGLU",
        "params": {"inter_dim": inter, "fwht": 128},
    }
    gdn_opcode = "GDN_2_1" if spec_key == "9b" else "GDN_3_1"
    gdn_params = {
        "nk": int(model_desc["linear_num_key_heads"]),
        "nv": int(model_desc["linear_num_value_heads"]),
        "kd": int(model_desc["linear_key_head_dim"]),
        "vd": int(model_desc["linear_value_head_dim"]),
        "conv_kernel": int(model_desc["linear_conv_kernel_dim"]),
        "output_gate": "silu",
    }
    gqa_opcode = "GQA_4_1" if spec_key == "9b" else "GQA_6_1"
    gqa_params = {
        "nq": int(model_desc["num_attention_heads"]),
        "nkv": int(model_desc["num_key_value_heads"]),
        "head_dim": int(model_desc["head_dim"]),
        "rotary_dim": int(model_desc["rotary_dim"]),
        "attn_output_gate": True,
    }
    layers: list[dict[str, Any]] = []
    for i, lt in enumerate(layer_types):
        if lt == "linear_attention":
            attn_op = {"opcode": gdn_opcode, "params": gdn_params}
        else:
            attn_op = {"opcode": gqa_opcode, "params": gqa_params}
        layers.append({"layer": i, "layer_type": lt, "ops": [std_res, attn_op, ffn_op]})

    mtp_layer = len(layer_types)
    layers.append(
        {
            "layer": mtp_layer,
            "layer_type": "mtp",
            "ops": [
                {
                    "opcode": "MTP_DENSE_1L",
                    "params": {"nextn_layers": 1, "ops": [gqa_opcode, "FFN_DENSE_SWIGLU"]},
                },
                std_res,
                {"opcode": gqa_opcode, "params": gqa_params},
                ffn_op,
            ],
        }
    )
    return layers


def build_v2_metadata(spec_key: str, v1_meta: dict[str, Any], file_bytes: int, arena_bytes: int) -> tuple[dict[str, Any], int]:
    spec = SPECS[spec_key]
    if file_bytes != spec["expected_file_bytes"] or arena_bytes != spec["expected_arena_bytes"]:
        raise ValueError(
            f"Unexpected geometry for {spec_key}: file={file_bytes} (expected {spec['expected_file_bytes']}), "
            f"arena={arena_bytes} (expected {spec['expected_arena_bytes']})"
        )
    entries = v1_meta["entries"]
    min_entry_offset = min(int(e["offset"]) for e in entries)
    if min_entry_offset <= DIRECTORY_OFFSET or (min_entry_offset % 4096) != 0:
        raise ValueError(f"Invalid min_entry_offset={min_entry_offset}")
    dir_cap = min_entry_offset - DIRECTORY_OFFSET

    base_desc = dict(v1_meta["model_descriptor"]) if "model_descriptor" in v1_meta else dict(spec["model_descriptor"])
    base_desc["hc_count"] = 1
    base_desc["layers"] = build_layers_table(spec_key, base_desc)

    v1_slabs = {s["slab"]: s for s in v1_meta["slabs"]}
    spine_end = int(v1_slabs["SPINE"]["offset"]) + int(v1_slabs["SPINE"]["bytes"])
    trellis_off = int(v1_slabs["TRELLIS_TRUNK"]["offset"])
    trellis_bytes = int(v1_slabs["TRELLIS_TRUNK"]["bytes"])
    head_off = int(v1_slabs["BANDED_HEAD"]["offset"])
    head_bytes = int(v1_slabs["BANDED_HEAD"]["bytes"])
    hs_off = file_bytes
    hs_end = spec["scratchpad_slices"][0]["offset"]
    hs_bytes = hs_end - hs_off
    sc_off = hs_end
    sc_bytes = arena_bytes - sc_off

    slabs = [
        {"slab": "SPINE", "offset": min_entry_offset, "bytes": spine_end - min_entry_offset},
        {"slab": "TRELLIS_TRUNK", "offset": trellis_off, "bytes": trellis_bytes},
        {"slab": "BANDED_HEAD", "offset": head_off, "bytes": head_bytes},
        {"slab": "ENGRAM", "offset": file_bytes, "bytes": 0},
        {"slab": "HYBRID_STATE", "offset": hs_off, "bytes": hs_bytes},
        {"slab": "SCRATCHPAD", "offset": sc_off, "bytes": sc_bytes},
    ]
    for s in slabs:
        if (s["offset"] % 4096) != 0 or (s["bytes"] % 4096) != 0:
            raise ValueError(f"Unaligned slab in v2 directory: {s}")

    v2_meta: dict[str, Any] = {
        "pdx_format_version": 2,
        "format": "IDP-Trellis-v2",
        "layout_version": "2.1",
        "model_id": spec["model_id"],
        "source_model": spec["source_model"],
        "source_checkpoint": v1_meta.get("checkpoint", ""),
        "chat_template_family": spec["chat_template_family"],
        "tokenizer_normalizer": spec["tokenizer_normalizer"],
        "engram_mode": spec["engram_mode"],
        "execution_plan": spec["execution_plan"],
        "directory_capacity": dir_cap,
        "file_bytes": file_bytes,
        "arena_bytes": arena_bytes,
        "model_descriptor": base_desc,
        "slabs": slabs,
        "hybrid_state_slices": spec["hybrid_state_slices"],
        "scratchpad_slices": spec["scratchpad_slices"],
        "entries": entries,
    }
    return v2_meta, min_entry_offset


def _hash_range(f: Any, offset: int, length: int) -> str:
    h = hashlib.sha256()
    f.seek(offset)
    rem = length
    while rem > 0:
        chunk = f.read(min(CHUNK_BYTES, rem))
        if not chunk:
            raise EOFError(f"Short read at offset={offset}, remaining={rem}")
        h.update(chunk)
        rem -= len(chunk)
    return h.hexdigest()


def transcode_and_verify(spec_key: str, src: Path, dst: Path) -> dict[str, Any]:
    ver, file_bytes, arena_bytes, _, v1_meta = read_pdx_header_and_dir(src)
    if ver != 1:
        raise ValueError(f"Expected PDX v1 source for {src}, got version={ver}")

    v2_meta, min_entry_offset = build_v2_metadata(spec_key, v1_meta, file_bytes, arena_bytes)
    payload = zlib.compress(json.dumps(v2_meta, sort_keys=True, separators=(",", ":")).encode("utf-8"), 9)
    dir_cap = int(v2_meta["directory_capacity"])
    if len(payload) > dir_cap:
        raise ValueError(f"Compressed v2 directory too large: {len(payload)} > {dir_cap}")
    dir_sha = hashlib.sha256(payload).digest()

    tmp_dst = dst.with_suffix(".pdx.tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as f_in, tmp_dst.open("wb") as f_out:
        # [0..4096) DiskHeader + zero pad
        f_out.write(
            HEADER_STRUCT.pack(
                MAGIC,
                2,
                len(payload),
                file_bytes,
                arena_bytes,
                dir_sha,
            )
        )
        f_out.write(b"\x00" * (DIRECTORY_OFFSET - HEADER_STRUCT.size))
        # [4096..min_entry_offset) zlib directory + zero pad
        f_out.write(payload)
        f_out.write(b"\x00" * (min_entry_offset - DIRECTORY_OFFSET - len(payload)))
        # [min_entry_offset..file_bytes) verbatim copy with 0 bit changes
        f_in.seek(min_entry_offset)
        rem = file_bytes - min_entry_offset
        while rem > 0:
            buf = f_in.read(min(CHUNK_BYTES, rem))
            if not buf:
                raise EOFError(f"Unexpected EOF copying {src}")
            f_out.write(buf)
            rem -= len(buf)
        f_out.flush()
        os.fsync(f_out.fileno())
    os.replace(tmp_dst, dst)

    # Full verification: header, directory, byte-range equality, entry-by-entry SHA comparison, full file SHA-256
    ver2, fb2, ab2, _, meta2 = read_pdx_header_and_dir(dst)
    if ver2 != 2 or meta2.get("pdx_format_version") != 2 or fb2 != file_bytes or ab2 != arena_bytes:
        raise AssertionError(f"Header/metadata verification failed for {dst}")

    entry_mismatches = 0
    with src.open("rb") as f1, dst.open("rb") as f2:
        # Compare entire weight/scale payload region [min_entry_offset .. file_bytes)
        if _hash_range(f1, min_entry_offset, file_bytes - min_entry_offset) != _hash_range(
            f2, min_entry_offset, file_bytes - min_entry_offset
        ):
            raise AssertionError(f"Payload slab SHA mismatch between {src} and {dst}")
        # Explicitly verify every individual tensor & scale entry metadata + byte hash
        for e1, e2 in zip(v1_meta["entries"], meta2["entries"]):
            if e1 != e2:
                entry_mismatches += 1
                continue
            off = int(e1["offset"])
            ln = int(e1["length"])
            if _hash_range(f1, off, ln) != _hash_range(f2, off, ln):
                entry_mismatches += 1
            sc_off = int(e1.get("scale_offset", 0))
            if sc_off:
                sc_len = off + ln - sc_off
                if _hash_range(f1, sc_off, sc_len) != _hash_range(f2, sc_off, sc_len):
                    entry_mismatches += 1

    if entry_mismatches != 0:
        raise AssertionError(f"{entry_mismatches} entry mismatches found in {dst}")

    with dst.open("rb") as f2:
        v2_file_sha = _hash_range(f2, 0, file_bytes)
    with src.open("rb") as f1:
        v1_file_sha = _hash_range(f1, 0, file_bytes)

    return {
        "spec": spec_key,
        "model_id": v2_meta["model_id"],
        "src_path": str(src),
        "src_sha256": v1_file_sha,
        "dst_path": str(dst),
        "dst_sha256": v2_file_sha,
        "file_bytes": file_bytes,
        "arena_bytes": arena_bytes,
        "dir_bytes": len(payload),
        "dir_capacity": dir_cap,
        "min_entry_offset": min_entry_offset,
        "entries_verified": len(meta2["entries"]),
        "entry_mismatches": entry_mismatches,
        "payload_slab_bit_identical": True,
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["9b", "27b", "both"], default="both")
    parser.add_argument("--src-9b", default="artifacts/Qwen3.5-9B-idp-v1-v0.2.pdx")
    parser.add_argument("--dst-9b", default="artifacts/Qwen3.5-9B-idp-v2-v0.5.1.pdx")
    parser.add_argument("--src-27b", default="artifacts/Qwen3.5-27B-idp-v1-v0.3.pdx")
    parser.add_argument("--dst-27b", default="artifacts/Qwen3.5-27B-idp-v2-v0.5.1.pdx")
    parser.add_argument("--receipt-out", default="")
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if args.model in ("9b", "both"):
        results["9b"] = transcode_and_verify("9b", Path(args.src_9b), Path(args.dst_9b))
        print(json.dumps(results["9b"], indent=2), flush=True)
    if args.model in ("27b", "both"):
        results["27b"] = transcode_and_verify("27b", Path(args.src_27b), Path(args.dst_27b))
        print(json.dumps(results["27b"], indent=2), flush=True)

    if args.receipt_out:
        out_p = Path(args.receipt_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
