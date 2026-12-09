"""Exact 4096-byte page-aligned 64K .pdx v2 static arena solver for Candidate A (VRAM Engram) & Candidate B (Pinned-DDR4 .pdxe)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .mem_guard import ROOT

CACHE = ROOT / ".p0-cache/v0.5"
BF16_DIR = CACHE / "bf16"
RECEIPTS = ROOT / "docs/v0.5/receipts/p0"

ARENA_CAP_BYTES = 13_705_961_472  # 12.765 GiB proven RX 6900 XT desktop-safe cap
PAGE = 4096


def align_up(n: int, a: int = PAGE) -> int:
    return ((n + a - 1) // a) * a


def inventory_parameters() -> dict[str, int]:
    idx = json.loads((BF16_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open

    shapes: dict[str, tuple[str, list[int]]] = {}
    by_shard: dict[str, list[str]] = {}
    for k, sh in idx.items():
        if ".ngram_embedding.shard_" in k:
            continue
        by_shard.setdefault(sh, []).append(k)
    for sh, names in by_shard.items():
        with safe_open(BF16_DIR / sh, framework="pt") as f:
            for k in names:
                sl = f.get_slice(k)
                shapes[k] = (str(sl.get_dtype()), list(sl.get_shape()))

    counts = {
        "spine_scalars_norms": 0, # 1D norms, A_log, dt_bias, conv1d, shared_expert_gate -> BF16/FP16
        "spine_matrices": 0,      # 2D hyper_connection_mixer/down/up/inject & 256-expert router gates -> BF16 or Q8_0
        "banded_head": 0,         # embed_tokens + lm_head (Hot-32K Q6 + cold trellis)
        "trunk_gdn_qsa": 0,       # 30 GDN + 10 QSA + PLE key/value linear weights + 1 MTP QSA linear weights
        "shared_experts": 0,      # 40 trunk + 1 MTP shared_expert (gate/up/down)
        "routed_experts": 0,      # 40 trunk + 1 MTP x 256 routed experts (gate_up + down)
        "mtp_extra": 0,           # mtp.fc_embedding, mtp.fc_hidden
    }
    for k, (dt, sp) in shapes.items():
        if k.startswith("model.visual.") or dt == "I64" or ".ngram_embedding." in k:
            continue
        n = math.prod(sp)
        if k in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
            counts["banded_head"] += n
        elif ".mlp.experts." in k:
            counts["routed_experts"] += n
        elif ".mlp.shared_expert." in k:
            counts["shared_experts"] += n
        elif k in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
            counts["mtp_extra"] += n
        elif (
            "norm" in k
            or k.endswith((".A_log", ".dt_bias", ".conv1d.weight", ".shared_expert_gate.weight"))
        ):
            counts["spine_scalars_norms"] += n
        elif "hyper_connection" in k or k.endswith(".mlp.gate.weight"):
            counts["spine_matrices"] += n
        else:
            counts["trunk_gdn_qsa"] += n
    counts["spine"] = counts["spine_scalars_norms"] + counts["spine_matrices"]
    return counts


def hybrid_state_and_scratch(cfg: dict[str, Any], max_ctx: int = 65536) -> dict[str, int]:
    # 10 trunk QSA + 1 MTP QSA = 11 sparse-attention layers with Q8_0 KV rings
    n_qsa = 11
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    # Q8_0 block-32: 34 bytes per 32 dims -> 272 B per [n_kv_heads=2 -> 544 B] per layer per token for K and 544 B for V
    q8_bytes_per_head_vec = (head_dim // 32) * 34
    kv_ring = align_up(n_qsa * max_ctx * 2 * n_kv_heads * q8_bytes_per_head_vec)

    # QSA indexer raw keys (max_ctx * 128 * 1B Q8 + pooled keys (max_ctx/4) * 128 * 2B FP16) x 11 layers
    qsa_idx_cache = align_up(n_qsa * (max_ctx * 128 + (max_ctx // 4) * 128 * 2))

    # 30 GDN FP32 recurrent states [32, 128, 128] (4 B) + 4-tap conv [3, 8192] (4 B) x 2 (incl. rollback slot)
    n_gdn = 30
    gdn_state = align_up(n_gdn * 2 * (32 * 128 * 128 * 4 + 3 * 8192 * 4))

    # PLE conv1d 9-step dilated ring [9, 8192] FP32 x 2 + 4-stream turn checkpoint buffer (32 checkpoints x 4 x 2048 BF16)
    ple_conv = align_up(2 * 9 * 8192 * 4)
    turn_ckpt = align_up(32 * 4 * 2048 * 2)

    # Scratchpad: M<=9 / prefill 512 workspace (activations, QSA top-512 bitset/scores, MoE sort/compaction buffers, MTP draft state)
    scratchpad = align_up(192 * 1024 * 1024)
    total = kv_ring + qsa_idx_cache + gdn_state + ple_conv + turn_ckpt
    return {
        "qsa_kv_ring_q8_bytes": kv_ring,
        "qsa_indexer_cache_bytes": qsa_idx_cache,
        "gdn_recurrent_and_conv_bytes": gdn_state,
        "ple_conv_and_turn_ckpt_bytes": ple_conv + turn_ckpt,
        "hybrid_state_total_bytes": total,
        "scratchpad_bytes": scratchpad,
    }


def solve_candidate(
    name: str,
    counts: dict[str, int],
    state: dict[str, int],
    engram_vram_bytes: int,
    engram_host_bytes: int,
    q8_spine_matrices: bool = False,
    head_hot_bpw: float = 6.5,
    head_cold_bpw: float = 2.75,
    trunk_bpw: float = 3.25,
    shared_bpw: float = 3.25,
) -> dict[str, Any]:
    mat_bytes = int(math.ceil(counts["spine_matrices"] * 8.5 / 8.0)) if q8_spine_matrices else counts["spine_matrices"] * 2
    spine_bytes = align_up(counts["spine_scalars_norms"] * 2 + mat_bytes)
    hot_frac = 32768 / 248320
    eff_head_bpw = hot_frac * head_hot_bpw + (1.0 - hot_frac) * head_cold_bpw
    banded_head_bytes = align_up(int(math.ceil(counts["banded_head"] * eff_head_bpw / 8.0)))
    trellis_trunk_bytes = align_up(
        int(math.ceil((counts["trunk_gdn_qsa"] + counts["mtp_extra"]) * trunk_bpw / 8.0))
        + int(math.ceil(counts["shared_experts"] * shared_bpw / 8.0))
    )
    engram_slab_bytes = align_up(engram_vram_bytes)
    non_expert = (
        spine_bytes
        + banded_head_bytes
        + trellis_trunk_bytes
        + engram_slab_bytes
        + state["hybrid_state_total_bytes"]
        + state["scratchpad_bytes"]
    )
    expert_budget = ARENA_CAP_BYTES - non_expert
    # Subtract MTP routed-expert layer share symmetrically and reserve 16-byte page alignment slack
    max_expert_bpw = (expert_budget * 8.0) / counts["routed_experts"]
    # Snap down to achievable trellis/LUT rate (e.g. nearest 0.05 bpw <= max_expert_bpw)
    target_expert_bpw = math.floor(max_expert_bpw * 20.0) / 20.0
    expert_bank_bytes = align_up(int(math.ceil(counts["routed_experts"] * target_expert_bpw / 8.0)))
    total_arena_bytes = non_expert + expert_bank_bytes
    return {
        "candidate": name,
        "total_arena_bytes": total_arena_bytes,
        "total_arena_gib": round(total_arena_bytes / (1 << 30), 4),
        "headroom_bytes": ARENA_CAP_BYTES - total_arena_bytes,
        "fits_rx6900xt_cap": total_arena_bytes <= ARENA_CAP_BYTES,
        "host_pinned_ddr4_bytes": engram_host_bytes,
        "host_pinned_ddr4_gib": round(engram_host_bytes / (1 << 30), 3),
        "slabs": {
            "SPINE": spine_bytes,
            "BANDED_HEAD": banded_head_bytes,
            "TRELLIS_TRUNK": trellis_trunk_bytes,
            "EXPERT_BANK": expert_bank_bytes,
            "ENGRAM": engram_slab_bytes,
            "HYBRID_STATE": state["hybrid_state_total_bytes"],
            "SCRATCHPAD": state["scratchpad_bytes"],
        },
        "rates_bpw": {
            "banded_head_eff": round(eff_head_bpw, 3),
            "trellis_trunk": trunk_bpw,
            "shared_experts": shared_bpw,
            "max_routed_experts_bpw": round(max_expert_bpw, 4),
            "target_routed_experts_bpw": round(target_expert_bpw, 3),
        },
    }


def main() -> int:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((BF16_DIR / "config.json").read_text())["text_config"]
    counts = inventory_parameters()
    state = hybrid_state_and_scratch(cfg, max_ctx=65536)

    n_engram = 160_003_584
    cb_bytes = 16 * 8 * 256 * 16 * 2  # <= 1 MiB codebooks
    candidates = {
        "A_VRAM_8B_BF16Spine": solve_candidate("A_VRAM_8B_BF16Spine", counts, state, engram_vram_bytes=n_engram * 8 + cb_bytes, engram_host_bytes=0, q8_spine_matrices=False),
        "A_VRAM_8B_Q8Spine": solve_candidate("A_VRAM_8B_Q8Spine", counts, state, engram_vram_bytes=n_engram * 8 + cb_bytes, engram_host_bytes=0, q8_spine_matrices=True),
        "A_VRAM_10B_Q8Spine": solve_candidate("A_VRAM_10B_Q8Spine", counts, state, engram_vram_bytes=n_engram * 10 + cb_bytes, engram_host_bytes=0, q8_spine_matrices=True),
        "B_PDXE_Q4_BF16Spine": solve_candidate("B_PDXE_Q4_BF16Spine", counts, state, engram_vram_bytes=0, engram_host_bytes=n_engram * 72, q8_spine_matrices=False),
        "B_PDXE_Q4_Q8Spine": solve_candidate("B_PDXE_Q4_Q8Spine", counts, state, engram_vram_bytes=0, engram_host_bytes=n_engram * 72, q8_spine_matrices=True),
        "B_PDXE_Q6_Q8Spine": solve_candidate("B_PDXE_Q6_Q8Spine", counts, state, engram_vram_bytes=0, engram_host_bytes=n_engram * 104, q8_spine_matrices=True),
    }
    report = {
        "arena_cap_bytes": ARENA_CAP_BYTES,
        "arena_cap_gib": round(ARENA_CAP_BYTES / (1 << 30), 4),
        "parameter_counts": counts,
        "total_non_engram_params": sum(v for k, v in counts.items() if k != "spine"),
        "state_64k": state,
        "candidates": candidates,
    }
    (RECEIPTS / "arena-v2-candidates.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
