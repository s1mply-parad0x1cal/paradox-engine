"""Exact BF16 PyTorch reference implementation for Qwen/Qwen4-35B-A3B."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


class ShardReader:
    """Lazy tensor reader over local .safetensors shards without holding mmaps or inflating page cache."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]

    @staticmethod
    def _drop_cache(path: Path) -> None:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def tensor(self, name: str, device: torch.device | str = "cpu", dtype: torch.dtype | None = None) -> torch.Tensor:
        shard = self.weight_map[name]
        with safe_open(self.model_dir / shard, framework="pt", device="cpu") as h:
            t = h.get_tensor(name)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        if str(device) != "cpu":
            t = t.to(device=device)
        return t

    def layer_weights(self, layer_idx: int, device: torch.device | str) -> dict[str, torch.Tensor]:
        prefix = f"model.language_model.layers.{layer_idx}."
        by_shard: dict[str, list[str]] = {}
        for name, shard in self.weight_map.items():
            if name.startswith(prefix) and ".ngram_embedding.shard_" not in name:
                by_shard.setdefault(shard, []).append(name)
        out: dict[str, torch.Tensor] = {}
        for shard, names in by_shard.items():
            path = self.model_dir / shard
            with safe_open(path, framework="pt", device="cpu") as h:
                for name in names:
                    t = h.get_tensor(name)
                    out[name[len(prefix) :]] = t if str(device) == "cpu" else t.to(device=device)
            self._drop_cache(path)
        return out

    def mtp_weights(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = {}
        for name, shard in self.weight_map.items():
            if name.startswith("mtp."):
                by_shard.setdefault(shard, []).append(name)
        out: dict[str, torch.Tensor] = {}
        for shard, names in by_shard.items():
            path = self.model_dir / shard
            with safe_open(path, framework="pt", device="cpu") as h:
                for name in names:
                    key = name.removeprefix("mtp.layers.0.") if name.startswith("mtp.layers.0.") else name
                    t = h.get_tensor(name)
                    out[key] = t if str(device) == "cpu" else t.to(device=device)
            self._drop_cache(path)
        return out

    def gather_ple_embeddings(self, rows_needed: torch.Tensor) -> torch.Tensor:
        """Read only requested 128-D BF16 rows across shard_0..shard_127 via exact byte offsets.

        rows_needed: int64 tensor of shape [N]
        returns: bfloat16 tensor of shape [N, 128]
        """
        import struct

        n_parts = int(self.cfg["split_ngram_parts"])
        dim = 128
        row_bytes = dim * 2  # BF16
        rows_np = rows_needed.to(dtype=torch.int64, device="cpu").numpy()
        out = torch.empty((len(rows_np), dim), dtype=torch.bfloat16, device="cpu")
        out_u16 = out.view(torch.uint16).numpy()

        by_shard: dict[str, list[tuple[int, str]]] = {}
        row_base = 0
        for part in range(n_parts):
            name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{part}.weight"
            shard = self.weight_map[name]
            by_shard.setdefault(shard, []).append((part, name))

        shard_hdrs: dict[str, tuple[int, dict[str, Any]]] = {}
        for shard in by_shard:
            path = self.model_dir / shard
            with path.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
            shard_hdrs[shard] = (8 + hdr_len, hdr)

        part_meta: list[tuple[int, str, int, int, int]] = []  # (row_base, shard, data_offset, n_rows)
        row_base = 0
        for part in range(n_parts):
            name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{part}.weight"
            shard = self.weight_map[name]
            data_base, hdr = shard_hdrs[shard]
            info = hdr[name]
            n_rows, d = info["shape"]
            assert d == dim and info["dtype"] == "BF16"
            off0, off1 = info["data_offsets"]
            assert off1 - off0 == n_rows * row_bytes
            part_meta.append((row_base, shard, data_base + off0, n_rows))
            row_base += n_rows

        for shard in dict.fromkeys(s for _, s, _, _ in part_meta):
            path = self.model_dir / shard
            with path.open("rb") as f:
                for base, sh, byte_off, n_rows in part_meta:
                    if sh != shard:
                        continue
                    mask = (rows_np >= base) & (rows_np < base + n_rows)
                    idxs = np.flatnonzero(mask)
                    for idx in idxs:
                        local_row = int(rows_np[idx]) - base
                        f.seek(byte_off + local_row * row_bytes)
                        out_u16[idx] = np.frombuffer(f.read(row_bytes), dtype="<u2")
            self._drop_cache(path)
        return out


def compute_engram_rows(
    token_ids: list[int],
    eos_token_id: int,
    ngram_size: int,
    heads_per_ngram: int,
    multipliers: list[int],
    head_offsets: list[int],
    head_vocab_sizes: list[int],
) -> torch.Tensor:
    """Exact uint64 hash matching qwen4exp.cpp:llm_graph_input_qwen4exp_ple."""
    n_heads = (ngram_size - 1) * heads_per_ngram
    m64 = [int(x) & 0xFFFFFFFFFFFFFFFF for x in multipliers]
    t_len = len(token_ids)
    out = torch.empty((t_len, n_heads), dtype=torch.int64)
    for i in range(t_len):
        ctx = [0] * ngram_size
        ctx[0] = int(token_ids[i])
        cut = False
        for s in range(1, ngram_size):
            t = -1 if (cut or i - s < 0) else int(token_ids[i - s])
            cut = cut or (t < 0) or (t == eos_token_id)
            ctx[s] = eos_token_id if cut else t
        for n in range(2, ngram_size + 1):
            mixed = ((ctx[0] & 0xFFFFFFFFFFFFFFFF) * m64[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= ((ctx[j] & 0xFFFFFFFFFFFFFFFF) * m64[j]) & 0xFFFFFFFFFFFFFFFF
            base = (n - 2) * heads_per_ngram
            for g in range(heads_per_ngram):
                hi = base + g
                out[i, hi] = (mixed % int(head_vocab_sizes[hi])) + int(head_offsets[hi])
    return out


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, zero_centered: bool = False) -> torch.Tensor:
    xf = x.float()
    wf = w.float() + 1.0 if zero_centered else w.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * wf).to(x.dtype)


def apply_interleaved_rope(x: torch.Tensor, pos: torch.Tensor, rotary_dim: int = 64, theta: float = 1e7) -> torch.Tensor:
    """Apply NeoX half-split partial RoPE matching GGML_ROPE_TYPE_IMROPE on 1D text positions.

    x: [..., n_heads, head_dim]
    pos: [...] int/float positions broadcastable to leading dims of x
    """
    half = rotary_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim))
    angles = pos.float().unsqueeze(-1) * freqs  # [..., half]
    cos = torch.cos(angles).unsqueeze(-2)  # [..., 1, half]
    sin = torch.sin(angles).unsqueeze(-2)
    xr = x[..., :rotary_dim].float()
    x0 = xr[..., :half]
    x1 = xr[..., half:]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    rot = torch.cat((out0, out1), dim=-1).to(x.dtype)
    if rotary_dim == x.shape[-1]:
        return rot
    return torch.cat((rot, x[..., rotary_dim:]), dim=-1)


@torch.jit.script
def _gdn_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    t_len, nv, kd = q.shape
    vd = v.shape[-1]
    state = torch.zeros((nv, kd, vd), dtype=torch.float32, device=q.device)
    outs = torch.empty((t_len, nv, vd), dtype=torch.float32, device=q.device)
    for t in range(t_len):
        state = state * decay[t].view(nv, 1, 1)
        kt = k[t].unsqueeze(-1)  # [nv, kd, 1]
        kv_mem = (state * kt).sum(dim=1)  # [nv, vd]
        delta = (v[t] - kv_mem) * beta[t].view(nv, 1)
        state = state + kt * delta.unsqueeze(1)
        outs[t] = (state * q[t].unsqueeze(-1)).sum(dim=1)
    return outs


def hc_mix(
    res_hc: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """HyperConnection pre-norm, low-rank gate, stream collapse, and scatter weights.

    res_hc: [T, hc, D] (D=2048)
    w_norm: [hc * D]
    """
    T, H, D = res_hc.shape
    assert H == hc
    xf = res_hc.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (w_norm.float() + 1.0).view(hc, D)
    xn = (xf * inv_rms * wf).reshape(T, hc * D)
    lo = F.silu((F.linear(xn, w_down.float())) * (1.0 / hc))
    gate = F.linear(lo, w_up.float())
    mixed = (xn * torch.sigmoid(gate)).view(T, hc, D).mean(dim=1).to(res_hc.dtype)
    inject = None
    if w_inject is not None:
        inject = (F.linear(xn, w_inject.float())) * (1.0 / hc)
    return mixed, inject


def hc_combine(res_hc: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
    w = (2.0 * torch.sigmoid(inject.float())).unsqueeze(-1)  # [T, hc, 1]
    return (res_hc.float() + block_out.float().unsqueeze(1) * w).to(res_hc.dtype)


def ple_forward(
    emb_rows: torch.Tensor,
    res_hc: torch.Tensor,
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> torch.Tensor:
    """Exact Layer-1 (1-based Layer 2) PLE / Engram block."""
    T, hc, D = res_hc.shape
    eps = float(cfg["rms_norm_eps"])
    ngram_size = int(cfg["ngram_size"])
    kern = int(cfg["ple_conv_kernel_size"])

    emb_flat = emb_rows.reshape(T, -1).to(res_hc.dtype)  # [T, 2048]
    key = F.linear(emb_flat, w["ple.key_proj.weight"]).view(T, hc, D)
    key = rms_norm(key, w["ple.norm_key.weight"].view(hc, D), eps=eps, zero_centered=True)
    query = rms_norm(res_hc, w["ple.norm_query.weight"].view(hc, D), eps=eps, zero_centered=True)

    s = (key.float() * query.float()).sum(dim=-1) / math.sqrt(float(D))
    gate = torch.sigmoid(torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6))).unsqueeze(-1)  # [T, hc, 1]

    val = F.linear(emb_flat, w["ple.value_proj.weight"]).float().unsqueeze(1)  # [T, 1, D]
    gated = val * gate  # [T, hc, D]

    normed = rms_norm(gated, w["ple.norm_conv.weight"].view(hc, D), eps=eps, zero_centered=True).reshape(T, hc * D)
    conv_w = w["ple.conv1d.weight"].float().reshape(hc * D, kern)
    x_pad = F.pad(normed.float(), (0, 0, (kern - 1) * ngram_size, 0))
    conv_acc = torch.zeros((T, hc * D), dtype=torch.float32, device=res_hc.device)
    for k_tap in range(kern):
        off = k_tap * ngram_size
        conv_acc = conv_acc + x_pad[off : off + T] * conv_w[:, k_tap]
    conv_out = F.silu(conv_acc).view(T, hc, D)
    return (res_hc.float() + gated + conv_out).to(res_hc.dtype)


def gdn_forward(x: torch.Tensor, w: dict[str, torch.Tensor], cfg: dict[str, Any]) -> torch.Tensor:
    """Exact Qwen4 GDN layer (sigmoid output gate, grouped V-head ordering)."""
    T, _ = x.shape
    eps = float(cfg["rms_norm_eps"])
    nk = int(cfg["linear_num_key_heads"])
    nv = int(cfg["linear_num_value_heads"])
    kd = int(cfg["linear_key_head_dim"])
    vd = int(cfg["linear_value_head_dim"])
    k_dim = nk * kd
    v_dim = nv * vd
    kern = int(cfg["linear_conv_kernel_dim"])
    v_per_k = nv // nk

    qkv = F.linear(x, w["linear_attn.in_proj_qkv.weight"])  # [T, 2*k_dim + v_dim]
    z = F.linear(x, w["linear_attn.in_proj_z.weight"])  # [T, v_dim]
    a = F.linear(x, w["linear_attn.in_proj_a.weight"]).float()  # [T, nv]
    b = F.linear(x, w["linear_attn.in_proj_b.weight"]).float()  # [T, nv]

    conv_w = w["linear_attn.conv1d.weight"].float().reshape(-1, kern)
    x_pad = F.pad(qkv.float(), (0, 0, kern - 1, 0))
    conv_acc = torch.zeros_like(qkv, dtype=torch.float32)
    for k_tap in range(kern):
        conv_acc = conv_acc + x_pad[k_tap : k_tap + T] * conv_w[:, k_tap]
    conv_out = F.silu(conv_acc)

    q = conv_out[:, :k_dim].view(T, nk, kd)
    k = conv_out[:, k_dim : 2 * k_dim].view(T, nk, kd)
    v = conv_out[:, 2 * k_dim :].view(T, nv, vd)

    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps) * (1.0 / math.sqrt(float(kd)))
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
    q = q.repeat_interleave(v_per_k, dim=1)  # [T, nv, kd]
    k = k.repeat_interleave(v_per_k, dim=1)

    beta = torch.sigmoid(b)  # [T, nv]
    g = -torch.exp(w["linear_attn.A_log"].float()) * F.softplus(a + w["linear_attn.dt_bias"].float())
    decay = torch.exp(g)  # [T, nv]

    state_dtype_outs = _gdn_scan(q, k, v, decay, beta)
    outs = state_dtype_outs

    norm_w = w["linear_attn.norm.weight"].float()
    inv_rms = torch.rsqrt(outs.pow(2).mean(dim=-1, keepdim=True) + eps)
    gated = (outs * inv_rms * norm_w) * torch.sigmoid(z.float().view(T, nv, vd))
    return F.linear(gated.reshape(T, v_dim).to(x.dtype), w["linear_attn.out_proj.weight"])


def qsa_forward(x: torch.Tensor, w: dict[str, torch.Tensor], cfg: dict[str, Any]) -> torch.Tensor:
    """Exact QSA two-stage sparse attention layer matching qwen4exp.cpp."""
    T, _ = x.shape
    eps = float(cfg["rms_norm_eps"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    rot_dim = int(round(hd * float(cfg["partial_rotary_factor"])))
    theta = float(cfg["rope_parameters"]["rope_theta"])
    idx_nq = int(cfg["indexer_n_heads"])
    idx_hd = int(cfg["indexer_head_dim"])
    kpool = int(cfg["indexer_compress_ratio"])
    budget_tok = int(cfg["indexer_budget"])
    top_pools_cap = budget_tok // kpool

    pos = torch.arange(T, device=x.device, dtype=torch.int64)

    # Indexer Q & pooled K
    qk_idx = F.linear(x, w["self_attn.indexer.index_qk_proj.weight"])
    n_idx_q = idx_nq * idx_hd
    q_idx = qk_idx[:, :n_idx_q].view(T, idx_nq, idx_hd)
    k_raw = qk_idx[:, n_idx_q:].view(T, idx_hd)

    q_idx = rms_norm(q_idx, w["self_attn.indexer.q_layernorm.weight"], eps=eps, zero_centered=True)
    q_idx = apply_interleaved_rope(q_idx, pos, rotary_dim=rot_dim, theta=theta).float()

    n_pool = T // kpool
    k_pool_scores: torch.Tensor | None = None
    if n_pool > 0:
        k_blk = k_raw[: n_pool * kpool].float().view(n_pool, kpool, idx_hd).mean(dim=1)  # [n_pool, idx_hd]
        k_blk = rms_norm(k_blk, w["self_attn.indexer.k_layernorm.weight"], eps=eps, zero_centered=True)
        pool_pos = torch.arange(0, n_pool * kpool, kpool, device=x.device, dtype=torch.int64)
        k_pool = apply_interleaved_rope(k_blk.unsqueeze(1), pool_pos, rotary_dim=rot_dim, theta=theta).squeeze(1).float()
        # [T, n_pool] rectified score over indexer heads
        raw_dots = torch.einsum("thd,pd->thp", q_idx, k_pool)
        k_pool_scores = F.relu(raw_dots).sum(dim=1) * (1.0 / math.sqrt(float(idx_hd)))

    # Main Q, K, V & output gate
    q_full = F.linear(x, w["self_attn.q_proj.weight"]).view(T, nq, 2, hd)
    q = q_full[:, :, 0, :]
    gate = q_full[:, :, 1, :].reshape(T, nq * hd)
    k = F.linear(x, w["self_attn.k_proj.weight"]).view(T, nkv, hd)
    v = F.linear(x, w["self_attn.v_proj.weight"]).view(T, nkv, hd)

    q = rms_norm(q, w["self_attn.q_norm.weight"], eps=eps, zero_centered=True)
    k = rms_norm(k, w["self_attn.k_norm.weight"], eps=eps, zero_centered=True)
    q = apply_interleaved_rope(q, pos, rotary_dim=rot_dim, theta=theta).float()
    k = apply_interleaved_rope(k, pos, rotary_dim=rot_dim, theta=theta).float()
    v = v.float()

    g = nq // nkv
    k_exp = k.repeat_interleave(g, dim=1)  # [T, nq, hd]
    v_exp = v.repeat_interleave(g, dim=1)

    # Full dense causal scores [nq, T, T], then apply exact QSA top-512 block + tail mask when needed
    attn_scores = torch.einsum("thd,shd->hts", q, k_exp) * (1.0 / math.sqrt(float(hd)))
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))
    if T > budget_tok + kpool - 1 and k_pool_scores is not None:
        sel_mask = torch.zeros((T, T), dtype=torch.bool, device=x.device)
        for t in range(T):
            nv = (t + 1) // kpool
            if nv <= top_pools_cap:
                sel_mask[t, : t + 1] = True
            else:
                top_p = torch.topk(k_pool_scores[t, :nv], k=top_pools_cap, largest=True, sorted=False).indices
                for b in top_p.tolist():
                    sel_mask[t, b * kpool : (b + 1) * kpool] = True
                sel_mask[t, nv * kpool : t + 1] = True
        mask = causal & sel_mask
    else:
        mask = causal

    attn_scores = attn_scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = F.softmax(attn_scores, dim=-1)
    ctx = torch.einsum("hts,shd->thd", probs, v_exp).reshape(T, nq * hd)
    ctx = ctx * torch.sigmoid(gate.float())
    return F.linear(ctx.to(x.dtype), w["self_attn.o_proj.weight"])


def moe_forward(x: torch.Tensor, w: dict[str, torch.Tensor], cfg: dict[str, Any]) -> torch.Tensor:
    """Exact 256-expert + shared-expert MoE forward with single GPU->CPU sync."""
    T, _ = x.shape
    topk = int(cfg["num_experts_per_tok"])
    router_logits = F.linear(x.float(), w["mlp.gate.weight"].float())
    router_probs = F.softmax(router_logits, dim=-1)
    weights, indices = torch.topk(router_probs, k=topk, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)

    gate_up_w = w["mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
    down_w = w["mlp.experts.down_proj"]  # [256, 2048, 512]
    n_exp = gate_up_w.shape[0]
    inter = down_w.shape[-1]

    flat_e = indices.reshape(-1)
    flat_w = weights.reshape(-1, 1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    tok_idx = torch.div(order, topk, rounding_mode="floor")
    rw_sorted = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=n_exp).cpu().tolist()

    x_sorted = x.index_select(0, tok_idx)
    moe_out = torch.zeros_like(x, dtype=torch.float32)
    off = 0
    for eid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        xi = x_sorted[off : off + cnt]
        gu = F.linear(xi, gate_up_w[eid])
        g_part = gu[:, :inter].float()
        u_part = gu[:, inter:].float()
        act = (F.silu(g_part) * u_part).to(down_w.dtype)
        yi = F.linear(act, down_w[eid]).float() * rw_sorted[off : off + cnt]
        moe_out.index_add_(0, tok_idx[off : off + cnt], yi)
        off += cnt

    sh_gate = F.linear(x, w["mlp.shared_expert.gate_proj.weight"]).float()
    sh_up = F.linear(x, w["mlp.shared_expert.up_proj.weight"]).float()
    sh_act = (F.silu(sh_gate) * sh_up).to(w["mlp.shared_expert.down_proj.weight"].dtype)
    sh_out = F.linear(sh_act, w["mlp.shared_expert.down_proj.weight"]).float()
    sh_scalar_gate = torch.sigmoid(F.linear(x.float(), w["mlp.shared_expert_gate.weight"].float()))
    return (moe_out + sh_out * sh_scalar_gate).to(x.dtype)


def decoder_attn_step(
    layer_idx: int,
    res_hc: torch.Tensor,
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    ple_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    hc = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    if layer_idx in [i - 1 for i in cfg.get("ple_layer_ids", [])]:
        assert ple_emb is not None
        res_hc = ple_forward(ple_emb, res_hc, w, cfg)

    attn_mixed, attn_inj = hc_mix(
        res_hc,
        w["attn_hyper_connection.hc_norm.weight"],
        w["attn_hyper_connection.input_mix_weight_down.weight"],
        w["attn_hyper_connection.input_mix_weight_up.weight"],
        w["attn_hyper_connection.block_inject_weight.weight"],
        hc=hc,
        eps=eps,
    )
    assert attn_inj is not None
    if cfg["layer_types"][layer_idx] == "linear_attention":
        attn_out = gdn_forward(attn_mixed, w, cfg)
    else:
        attn_out = qsa_forward(attn_mixed, w, cfg)
    return hc_combine(res_hc, attn_out, attn_inj)


def decoder_ffn_step(
    res_hc: torch.Tensor,
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> torch.Tensor:
    hc = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    ffn_mixed, ffn_inj = hc_mix(
        res_hc,
        w["mlp_hyper_connection.hc_norm.weight"],
        w["mlp_hyper_connection.input_mix_weight_down.weight"],
        w["mlp_hyper_connection.input_mix_weight_up.weight"],
        w["mlp_hyper_connection.block_inject_weight.weight"],
        hc=hc,
        eps=eps,
    )
    assert ffn_inj is not None
    ffn_out = moe_forward(ffn_mixed, w, cfg)
    return hc_combine(res_hc, ffn_out, ffn_inj)


def decoder_layer_forward(
    layer_idx: int,
    res_hc: torch.Tensor,
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    ple_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    res_hc = decoder_attn_step(layer_idx, res_hc, w, cfg, ple_emb=ple_emb)
    return decoder_ffn_step(res_hc, w, cfg)


def mtp_forward(
    trunk_res_hc: torch.Tensor,
    next_tok_emb: torch.Tensor,
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-layer Qwen4 MTP forward matching qwen4exp.cpp:graph_mtp.

    trunk_res_hc: [T, hc, D] trunk residual before hyper_connection_mixer
    next_tok_emb: [T, D] raw token embeddings for draft input tokens
    returns: (next_mtp_res_hc [T, hc, D], hidden_for_lm_head [T, D])
    """
    hc = int(cfg["hc_count"])
    D = int(cfg["hidden_size"])
    eps = float(cfg["rms_norm_eps"])

    h_norm = rms_norm(
        trunk_res_hc,
        w["mtp.pre_fc_norm_hidden.weight"].view(hc, D),
        eps=eps,
        zero_centered=True,
    )
    e_norm = rms_norm(
        next_tok_emb,
        w["mtp.pre_fc_norm_embedding.weight"],
        eps=eps,
        zero_centered=True,
    )
    res_hc = (
        F.linear(e_norm, w["mtp.fc_embedding.weight"]).unsqueeze(1)
        + F.linear(h_norm, w["mtp.fc_hidden.weight"])
    )

    attn_mixed, attn_inj = hc_mix(
        res_hc,
        w["attn_hyper_connection.hc_norm.weight"],
        w["attn_hyper_connection.input_mix_weight_down.weight"],
        w["attn_hyper_connection.input_mix_weight_up.weight"],
        w["attn_hyper_connection.block_inject_weight.weight"],
        hc=hc,
        eps=eps,
    )
    assert attn_inj is not None
    attn_out = qsa_forward(attn_mixed, w, cfg)
    res_hc = hc_combine(res_hc, attn_out, attn_inj)

    ffn_mixed, ffn_inj = hc_mix(
        res_hc,
        w["mlp_hyper_connection.hc_norm.weight"],
        w["mlp_hyper_connection.input_mix_weight_down.weight"],
        w["mlp_hyper_connection.input_mix_weight_up.weight"],
        w["mlp_hyper_connection.block_inject_weight.weight"],
        hc=hc,
        eps=eps,
    )
    assert ffn_inj is not None
    ffn_out = moe_forward(ffn_mixed, w, cfg)
    res_hc = hc_combine(res_hc, ffn_out, ffn_inj)

    out_mixed, _ = hc_mix(
        res_hc,
        w["mtp.hyper_connection_mixer.hc_norm.weight"],
        w["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
        w["mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
        None,
        hc=hc,
        eps=eps,
    )
    return res_hc, out_mixed
