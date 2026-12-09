"""Exact 4096-byte page-aligned .pdx v2 layout allocator and ledger generator for Qwen4-35B-A3B."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from safetensors import safe_open

from .mem_guard import ROOT

CACHE = ROOT / ".p0-cache/v0.5"
BF16_DIR = CACHE / "bf16"
PDXE_RECEIPT = ROOT / "docs/v0.5/receipts/p1/pdxe-build.json"
OUT_LEDGER = ROOT / "docs/v0.5/receipts/p1/ledger.json"

PAGE = 4096
ARENA_CAP_BYTES = 13_705_961_472  # 12.765 GiB RX 6900 XT desktop-safe cap
DIRECTORY_RESERVED = 2 * 1024 * 1024  # [0..4096) DiskHeader, [4096..2MiB) zlib JSON directory

HOT_VOCAB_ROWS = 32768
VOCAB_SIZE = 248320
HIDDEN_SIZE = 2048

# Higher rate on boundary/PLE/MTP layers {0, 1, 39, 40 (MTP)}
HIGH_RATE_EXPERT_LAYERS = {0, 1, 39, 40}


def align_up(n: int, a: int = PAGE) -> int:
    return ((n + a - 1) // a) * a


def trellis_bytes(rows: int, cols: int, rate: int) -> int:
    """Exact byte size of packed P1B/Q6 record: words[k/128, n/32, rate, 32] u32 + scales[k/128, n/32, 32] f16."""
    assert rows % 32 == 0 and cols % 128 == 0
    return (cols // 128) * (rows // 32) * (rate * 128 + 64)


def q8_planar_bytes(rows: int, cols: int) -> tuple[int, int]:
    """Exact planar Q8_0 byte size: int8[rows, cols] + float16[rows, cols // 32]."""
    assert cols % 32 == 0
    w_bytes = rows * cols
    s_bytes = rows * (cols // 32) * 2
    return w_bytes, s_bytes


def transform_bytes(channels: int) -> int:
    """float32[channels] + uint8[channels // 8]."""
    assert channels % 8 == 0
    return channels * 4 + channels // 8


def collect_shapes() -> tuple[dict[str, tuple[str, list[int]]], dict[str, Any]]:
    cfg = json.loads((BF16_DIR / "config.json").read_text())["text_config"]
    idx = json.loads((BF16_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, sh in idx.items():
        if ".ngram_embedding.shard_" in k or k.startswith("model.visual."):
            continue
        by_shard.setdefault(sh, []).append(k)
    shapes: dict[str, tuple[str, list[int]]] = {}
    for sh, names in by_shard.items():
        with safe_open(BF16_DIR / sh, framework="pt") as f:
            for k in names:
                sl = f.get_slice(k)
                shapes[k] = (str(sl.get_dtype()), list(sl.get_shape()))
    return shapes, cfg


def classify_tensor(name: str, dtype: str) -> str:
    if dtype == "I64":
        return "meta_i64"
    if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        return "banded_head"
    if ".mlp.experts." in name:
        return "routed_expert"
    if (
        "norm" in name
        or name.endswith(
            (
                ".A_log",
                ".dt_bias",
                ".conv1d.weight",
                ".shared_expert_gate.weight",
                ".mlp.gate.weight",
                ".block_inject_weight.weight",
                ".indexer.index_qk_proj.weight",
                ".in_proj_a.weight",
                ".in_proj_b.weight",
            )
        )
    ):
        return "spine_bf16"
    if "hyper_connection" in name:
        return "spine_q8"
    return "trellis_trunk"


def build_ledger() -> dict[str, Any]:
    shapes, cfg = collect_shapes()
    pdxe_meta = json.loads(PDXE_RECEIPT.read_text())
    n_layers = int(cfg["num_hidden_layers"])  # 40
    layer_types = list(cfg["layer_types"])

    cursor = DIRECTORY_RESERVED
    spine_sections: list[dict[str, Any]] = []
    trunk_entries: list[dict[str, Any]] = []
    head_sections: list[dict[str, Any]] = []
    expert_entries: list[dict[str, Any]] = []

    def alloc_16(size: int) -> int:
        nonlocal cursor
        cursor = align_up(cursor, 16)
        off = cursor
        cursor += size
        return off

    def alloc_page(size: int) -> int:
        nonlocal cursor
        cursor = align_up(cursor, PAGE)
        off = cursor
        cursor += size
        return off

    # --- Slab 1: SPINE ---
    spine_start = DIRECTORY_RESERVED
    for name in sorted(shapes):
        dtype, sp = shapes[name]
        role = classify_tensor(name, dtype)
        if role == "spine_bf16":
            nbytes = math.prod(sp) * 2
            off = alloc_16(nbytes)
            spine_sections.append(
                dict(name=name, kind="BF16", dtype="BF16", shape=sp, slab="SPINE", offset=off, length=nbytes)
            )
        elif role == "spine_q8":
            n, k = sp
            w_bytes, s_bytes = q8_planar_bytes(n, k)
            total = align_up(w_bytes + s_bytes, 16)
            off = alloc_16(total)
            spine_sections.append(
                dict(
                    name=name,
                    kind="Q8_0",
                    dtype="Q8_0",
                    shape=sp,
                    slab="SPINE",
                    offset=off,
                    scale_offset=off + w_bytes,
                    length=w_bytes + s_bytes,
                )
            )

    # @transform/ diagonals
    transforms: list[tuple[str, int]] = [("head", HIDDEN_SIZE), ("mtp-emb", HIDDEN_SIZE), ("mtp-hid", HIDDEN_SIZE)]
    for i in range(n_layers + 1):
        transforms.append((f"l{i}.attn_in", HIDDEN_SIZE))
        transforms.append((f"l{i}.attn_out", 4096))
        if i == 1:
            transforms.append(("l1.ple_in", HIDDEN_SIZE))
        transforms.append((f"l{i}.ffn_in", HIDDEN_SIZE))
        transforms.append((f"l{i}.shared_down", 512))
        transforms.append((f"l{i}.moe_down", 512))

    for tname, ch in transforms:
        nb = transform_bytes(ch)
        off = alloc_16(nb)
        spine_sections.append(
            dict(name="@transform/" + tname, kind="transform", shape=[ch], slab="SPINE", offset=off, length=nb)
        )

    spine_end = align_up(cursor, PAGE)
    cursor = spine_end

    # --- Slab 2: BANDED_HEAD ---
    head_start = cursor
    cold_rows = VOCAB_SIZE - HOT_VOCAB_ROWS
    for vname, group_key in (("model.language_model.embed_tokens.weight", "head"), ("lm_head.weight", "head")):
        map_bytes = VOCAB_SIZE * 4
        map_off = alloc_page(map_bytes)
        head_sections.append(
            dict(name="@map/" + vname, kind="map", shape=[VOCAB_SIZE], slab="BANDED_HEAD", offset=map_off, length=map_bytes)
        )
        for band, r_start, n_rows, rate in (
            ("hot_q6", 0, HOT_VOCAB_ROWS, 24),
            ("cold", HOT_VOCAB_ROWS, cold_rows, 10),
        ):
            rec_bytes = trellis_bytes(n_rows, HIDDEN_SIZE, rate)
            off = alloc_page(rec_bytes)
            word_bytes = (HIDDEN_SIZE // 128) * (n_rows // 32) * rate * 128
            head_sections.append(
                dict(
                    name=f"{vname}/{band}",
                    kind="quant",
                    group=group_key,
                    matrix=vname,
                    row_start=r_start,
                    shape=[n_rows, HIDDEN_SIZE],
                    rate=rate,
                    slab="BANDED_HEAD",
                    offset=off,
                    scale_offset=off + word_bytes,
                    length=rec_bytes,
                )
            )
    head_end = align_up(cursor, PAGE)
    cursor = head_end

    # --- Slab 3: TRELLIS_TRUNK ---
    trunk_start = cursor

    def trunk_group_and_rate(name: str) -> tuple[str, int]:
        if name in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
            return ("mtp-emb" if "embedding" in name else "mtp-hid"), 14
        if name.startswith("mtp.layers.0."):
            li = n_layers
            sub = name[len("mtp.layers.0.") :]
        else:
            li = int(name.split(".layers.", 1)[1].split(".", 1)[0])
            sub = name.split(f".layers.{li}.", 1)[1]
        if sub.startswith("ple."):
            return "l1.ple_in", 14
        if sub in ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
            return f"l{li}.attn_in", 13
        if sub in ("linear_attn.out_proj.weight", "self_attn.o_proj.weight"):
            return f"l{li}.attn_out", 13
        if sub in ("mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"):
            return f"l{li}.ffn_in", 14
        if sub == "mlp.shared_expert.down_proj.weight":
            return f"l{li}.shared_down", 14
        raise ValueError(f"Unclassified trunk weight: {name}")

    for name in sorted(shapes):
        dtype, sp = shapes[name]
        if classify_tensor(name, dtype) != "trellis_trunk":
            continue
        grp, rate = trunk_group_and_rate(name)
        n, k = sp
        rec_bytes = trellis_bytes(n, k, rate)
        off = alloc_page(rec_bytes)
        word_bytes = (k // 128) * (n // 32) * rate * 128
        trunk_entries.append(
            dict(
                name=name,
                kind="quant",
                group=grp,
                matrix=name,
                row_start=0,
                shape=[n, k],
                rate=rate,
                slab="TRELLIS_TRUNK",
                offset=off,
                scale_offset=off + word_bytes,
                length=rec_bytes,
            )
        )
    trunk_end = align_up(cursor, PAGE)
    cursor = trunk_end

    # --- Slab 4: EXPERT_BANK (82 compact per-(layer, proj) entries covering 41 x 256 experts) ---
    expert_start = cursor
    for li in range(n_layers + 1):
        prefix = f"model.language_model.layers.{li}." if li < n_layers else "mtp.layers.0."
        rate = 11 if li in HIGH_RATE_EXPERT_LAYERS else 10
        for proj, grp, n, k in (
            ("mlp.experts.gate_up_proj", f"l{li}.ffn_in", 1024, 2048),
            ("mlp.experts.down_proj", f"l{li}.moe_down", 2048, 512),
        ):
            full_name = prefix + proj
            assert shapes[full_name][1] == [256, n, k]
            exp_bytes = trellis_bytes(n, k, rate)
            assert exp_bytes % PAGE == 0, f"Expert stride must be 4096-aligned: {exp_bytes}"
            exp_word_bytes = (k // 128) * (n // 32) * rate * 128
            total_bytes = 256 * exp_bytes
            off = alloc_page(total_bytes)
            expert_entries.append(
                dict(
                    name=full_name,
                    kind="expert_bank",
                    group=grp,
                    matrix=full_name,
                    layer=li,
                    num_experts=256,
                    shape=[256, n, k],
                    rate=rate,
                    expert_stride_bytes=exp_bytes,
                    expert_scale_offset=exp_word_bytes,
                    slab="EXPERT_BANK",
                    offset=off,
                    length=total_bytes,
                )
            )
    expert_end = align_up(cursor, PAGE)
    file_bytes = expert_end

    # --- Slabs 5 & 6: HYBRID_STATE & SCRATCHPAD (zero-filled on device after file_bytes) ---
    from .arena_v2 import hybrid_state_and_scratch

    st = hybrid_state_and_scratch(cfg, max_ctx=65536)
    hybrid_start = file_bytes
    hybrid_len = st["hybrid_state_total_bytes"]
    scratch_start = align_up(hybrid_start + hybrid_len, PAGE)
    scratch_len = st["scratchpad_bytes"]
    arena_bytes = align_up(scratch_start + scratch_len, PAGE)
    assert arena_bytes <= ARENA_CAP_BYTES, f"Arena {arena_bytes} exceeds cap {ARENA_CAP_BYTES}"

    # Build generic opcode layer table
    layers_desc: list[dict[str, Any]] = []
    for li in range(n_layers):
        ops = []
        if li == 1:
            ops.append(
                dict(
                    opcode="ENGRAM_8B_8T",
                    params=dict(
                        layer_id=1,
                        rows=160003584,
                        head_dim=128,
                        ngram=3,
                        heads_per=8,
                        multipliers=[363391, 9095377, 17914451],
                        eos_token_id=int(cfg["eos_token_id"]),
                        conv_kernel=int(cfg["ple_conv_kernel_size"]),
                        dilation=int(cfg["ngram_size"]),
                        residency_mode="PDXE_HOST_Q6",
                    ),
                )
            )
        ops.append(dict(opcode="HYPER_RESIDUAL_4x2048_R256", params=dict(stage="attn", hc=4, hidden=2048, lowrank=256)))
        if layer_types[li] == "linear_attention":
            ops.append(dict(opcode="GDN_2_1", params=dict(nk=16, nv=32, kd=128, vd=128, conv_kernel=4, output_gate="sigmoid")))
        else:
            ops.append(dict(opcode="QSA_8_1_IDX4", params=dict(nq=16, nkv=2, head_dim=256, rotary_dim=64, theta=1e7, idx_nq=4, idx_hd=128, compress_ratio=4, budget_tok=2048)))
        ops.append(dict(opcode="HYPER_RESIDUAL_4x2048_R256", params=dict(stage="mlp", hc=4, hidden=2048, lowrank=256)))
        ops.append(dict(opcode="MOE_256_8_1", params=dict(n_experts=256, topk=8, norm_topk=True, inter_dim=512, shared_inter_dim=512, fwht=128)))
        layers_desc.append(dict(layer=li, layer_type=layer_types[li], ops=ops))
    layers_desc.append(
        dict(
            layer=n_layers,
            layer_type="mtp_full_attention",
            ops=[
                dict(opcode="MTP_GRAFT_1L", params=dict(nextn_layers=1)),
                dict(opcode="QSA_8_1_IDX4", params=dict(nq=16, nkv=2, head_dim=256, rotary_dim=64, theta=1e7, idx_nq=4, idx_hd=128, compress_ratio=4, budget_tok=2048)),
                dict(opcode="MOE_256_8_1", params=dict(n_experts=256, topk=8, norm_topk=True, inter_dim=512, shared_inter_dim=512, fwht=128)),
            ],
        )
    )

    slabs = [
        dict(slab="SPINE", offset=spine_start, bytes=spine_end - spine_start),
        dict(slab="BANDED_HEAD", offset=head_start, bytes=head_end - head_start),
        dict(slab="TRELLIS_TRUNK", offset=trunk_start, bytes=trunk_end - trunk_start),
        dict(slab="EXPERT_BANK", offset=expert_start, bytes=expert_end - expert_start),
        dict(slab="ENGRAM", offset=expert_end, bytes=0),
        dict(slab="HYBRID_STATE", offset=hybrid_start, bytes=hybrid_len),
        dict(slab="SCRATCHPAD", offset=scratch_start, bytes=scratch_len),
    ]

    entries = spine_sections + head_sections + trunk_entries + expert_entries
    # Verify non-overlapping strictly ascending extents inside [0, file_bytes)
    checked = sorted((e["offset"], e["offset"] + e["length"], e["name"]) for e in entries)
    prev_end = 4096
    for s_off, e_off, ename in checked:
        assert s_off >= prev_end, f"Overlap at {ename}: {s_off} < {prev_end}"
        assert e_off <= file_bytes, f"Past EOF at {ename}: {e_off} > {file_bytes}"
        prev_end = e_off

    ledger = dict(
        pdx_format_version=2,
        format="IDP-Trellis-v2",
        layout_version="2.0",
        source_model="Qwen/Qwen4-35B-A3B",
        source_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        directory_capacity=DIRECTORY_RESERVED - PAGE,
        file_bytes=file_bytes,
        arena_bytes=arena_bytes,
        arena_cap_bytes=ARENA_CAP_BYTES,
        headroom_bytes=ARENA_CAP_BYTES - arena_bytes,
        engram_sidecar=dict(
            path="Qwen4-35B-A3B-engram-q6-v0.5.pdxe",
            residency_mode="PDXE_HOST_Q6",
            num_rows=pdxe_meta["num_rows"],
            head_dim=pdxe_meta["head_dim"],
            row_bytes=pdxe_meta["row_bytes"],
            file_bytes=pdxe_meta["file_bytes"],
            data_sha256=pdxe_meta["data_sha256"],
            file_sha256=pdxe_meta["file_sha256"],
            model_uuid=pdxe_meta["model_uuid"],
            h2d_payload_bytes_per_token=4096,
            pinned_staging_bytes=2 * 1024 * 1024,
        ),
        model_descriptor=dict(
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["moe_intermediate_size"]),
            vocab_size=int(cfg["vocab_size"]),
            num_hidden_layers=n_layers,
            mtp_num_hidden_layers=1,
            context=65536,
            hc_count=int(cfg["hc_count"]),
            layer_types=layer_types,
            layers=layers_desc,
        ),
        state_64k=st,
        slabs=slabs,
        entries=entries,
    )
    return ledger


def main() -> int:
    OUT_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    ledger = build_ledger()
    OUT_LEDGER.write_text(json.dumps(ledger, indent=2) + "\n")
    summary = {
        "file_bytes": ledger["file_bytes"],
        "file_gib": round(ledger["file_bytes"] / (1 << 30), 4),
        "arena_bytes": ledger["arena_bytes"],
        "arena_gib": round(ledger["arena_bytes"] / (1 << 30), 4),
        "headroom_mib": round(ledger["headroom_bytes"] / (1 << 20), 2),
        "num_entries": len(ledger["entries"]),
        "slabs": {s["slab"]: round(s["bytes"] / (1 << 20), 2) for s in ledger["slabs"]},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
