"""Sequential causal .pdx v2 compiler (Stage 4A) with B2_PDXE_Q6 PLE & Empirical-Bayes MoE Hessians."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from compiler.idp_trellis_ref import build_codebook_1mad_i8, fwht128_ortho
from compiler.p1b import Encoder, fitted_scale, initial_scale, pack_paths
from compiler.q6 import pack_q6
from compiler.q6_gpu import fit_q6
from compiler.v3.feedback import factors


def fwht(x: torch.Tensor) -> torch.Tensor:
    original = x.shape
    for i in range(7):
        step = 1 << i
        z = x.reshape(*original[:-1], 128 // (2 * step), 2, step)
        a, b = z.unbind(-2)
        x = torch.stack((a + b, a - b), dim=-2)
    return x.reshape(original)


def rotate(x: torch.Tensor, diag: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    chunks = x.shape[-1] // 128
    return fwht128_ortho((x * diag).reshape(-1, chunks, 128), signs.reshape(chunks, 128)).reshape_as(x)


def scale_diagonal(x: torch.Tensor, members: list[tuple[str, torch.nn.Module]]) -> torch.Tensor:
    w2 = torch.zeros(x.size(-1), device="cuda", dtype=torch.float64)
    n = 0
    for _, m in members:
        for w in m.weight.split(256):
            w2 += w.float().square().sum(0, dtype=torch.float64)
        n += m.weight.size(0)
    xr = x.float().square().mean(0, dtype=torch.float64).clamp_min(1e-24).sqrt()
    wr = (w2 / n).clamp_min(1e-24).sqrt()
    logs = (0.55 * xr.log() - 0.45 * wr.log()).reshape(-1, 128)
    mid = logs.mean(1, keepdim=True)
    logs = (logs - mid).clamp(-math.log(8) / 2, math.log(8) / 2) + mid
    return (logs - logs.mean()).exp().float().flatten()

from .mem_guard import ROOT, check_anon_cap, install_mem_guard, sample_memory
from .pdx2_image import (
    NORM,
    EvalKernels,
    Pdx2Block,
    Pdx2ExpertBank,
    Pdx2Image,
    Pdx2Linear,
    TrainPdx2ExpertBank,
    TrainPdx2Linear,
    prologue_v2,
    write_v2_header,
)
from .qwen4_ref import (
    ShardReader,
    _gdn_scan,
    apply_interleaved_rope,
    hc_combine,
    hc_mix,
    rms_norm,
)

CACHE = ROOT / ".p0-cache/v0.5"
BF16_DIR = CACHE / "bf16"
CAL_JSON = CACHE / "cal_80.json"
TEACHER_DIR = CACHE / "teacher"
STUDENT_DIR = CACHE / "student"
STUDENT_PDX = CACHE / "student.pdx"
LEDGER_JSON = ROOT / "docs/v0.5/receipts/p1/ledger.json"
VITERBI_SO = ROOT / "build/v0.5/viterbi-hip.so"
RECEIPT = ROOT / "docs/v0.5/receipts/p1/encode.json"
MEM_LOG = ROOT / "docs/v0.5/receipts/p1/mem-telemetry.jsonl"


def write_exact(f: Any, offset: int, data: np.ndarray | bytes) -> None:
    f.seek(offset)
    f.write(memoryview(data) if isinstance(data, np.ndarray) else data)
    f.flush()


def drop_cache(path: Path) -> None:
    if hasattr(os, "posix_fadvise"):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def deterministic_signs(name: str, k: int) -> torch.Tensor:
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    return torch.from_numpy(rng.choice(np.array([-1.0, 1.0], dtype="f4"), k)).cuda()


def write_transform(f: Any, entries: dict[str, Any], key: str, su: torch.Tensor, sign: torch.Tensor) -> None:
    diag = (su.reciprocal() * NORM).cpu().numpy().astype("<f4")
    bits = np.packbits(sign.cpu().numpy() < 0, bitorder="little")
    e = entries["@transform/" + key]
    assert diag.nbytes + bits.nbytes == e["length"]
    write_exact(f, e["offset"], diag.tobytes() + bits.tobytes())


def quantize_q8_planar(w_cpu: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    n, k = w_cpu.shape
    w_f = w_cpu.cuda().float().reshape(n, k // 32, 32)
    sc = (w_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8).to(torch.float16)
    q = torch.round(w_f / sc.float()).clamp(-127.0, 127.0).to(torch.int8).reshape(n, k)
    return q.cpu().numpy(), sc.reshape(n, k // 32).cpu().numpy()


def compute_gram(kernels: EvalKernels | Pdx2Image, x: torch.Tensor, su: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    diagonal = su.reciprocal() * NORM * sign
    k = x.shape[-1]
    h = torch.zeros((k, k), dtype=torch.float64, device="cuda")
    for xs in x.split(512):
        q, dx = prologue_v2(kernels, xs.cuda(), diagonal)
        a = (q.float() * dx.T[:, :, None]).transpose(0, 1).reshape(len(xs), k).double()
        h.addmm_(a.T, a)
    del q, dx, a
    h.mul_(2.0 / len(x))
    return h


def gram_to_factors(h: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hc = h.clone()
    d = hc.diagonal()
    d.add_(d.mean().clamp(min=1e-12) * damp)
    return factors(hc)


class FastEncoder:
    """Bit-exact seam-304 Viterbi encoder caching device codebook and avoiding per-block CPU syncs."""

    def __init__(self, library: Path = VITERBI_SO) -> None:
        self._base = Encoder(library=library)
        self.grid = build_codebook_1mad_i8("cuda")
        self.fn = self._base.fn
        self.ring = self._base.ring
        self.stream = self._base.stream

    def close(self) -> None:
        self.fn = None
        self.ring = None
        self.grid = None
        self._base = None

    @torch.no_grad()
    def encode(self, weights: torch.Tensor, rate: int, mode: str = "seam-304", importance: torch.Tensor | None = None):
        w = weights.contiguous().float()
        if importance is not None:
            importance = importance.float().contiguous()
        scales = initial_scale(w)
        rows = len(w)
        seeds = torch.empty(rows, device=w.device, dtype=torch.int32)
        paths = torch.empty_like(w, dtype=torch.int16)
        imp_ptr = importance.data_ptr() if importance is not None else None
        cur_stream = torch.cuda.current_stream()
        for i in range(2):
            sc_f32 = scales.float().contiguous()
            rc = self.fn(
                1,
                rate,
                rows,
                w.data_ptr(),
                sc_f32.data_ptr(),
                imp_ptr,
                self.ring.data_ptr(),
                seeds.data_ptr(),
                paths.data_ptr(),
                cur_stream.cuda_stream,
            )
            if rc:
                raise RuntimeError(f"FastEncoder kernel launch failed ({rc})")
            cur_stream.synchronize()
            states = paths.long() & 65535
            codes = self.grid[states]
            if i == 0:
                scales = fitted_scale(w, codes, importance)
        words = pack_paths(states, rate)
        return words, scales, codes, seeds


def encode_quant_record(
    f: Any,
    offset: int,
    scale_offset: int,
    source: torch.Tensor,
    su: torch.Tensor,
    sign: torch.Tensor,
    encoder: FastEncoder,
    rate: int,
    metric: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    row_start: int = 0,
    shape: tuple[int, int] | None = None,
    permutation: np.ndarray | None = None,
) -> None:
    n, k = source.shape if shape is None else shape
    blocks = k // 128
    words_gpu = torch.empty((blocks, n // 32, rate, 32), dtype=torch.uint32, device="cuda")
    scales_gpu = torch.empty((blocks, n // 32, 32), dtype=torch.float16, device="cuda")
    closed_ok = torch.ones((), dtype=torch.bool, device="cuda")
    order = list(range(blocks)) if metric is None else metric[0].tolist()
    batch_rows = 4096 if n >= 4096 else n
    for start in range(0, n, batch_rows):
        stop = min(n, start + batch_rows)
        rows = slice(start + row_start, stop + row_start)
        ids = permutation[rows] if permutation is not None else rows
        w = rotate(source[ids].cuda().float(), su, sign).reshape(stop - start, blocks, 128)[:, order].reshape(stop - start, k).contiguous()
        for b, kb in enumerate(order):
            left, right = b * 128, (b + 1) * 128
            v = w[:, left:right].contiguous()
            if rate == 24:
                q, d = fit_q6(v)
                packed_t = torch.from_numpy(pack_q6(q.cpu().numpy().reshape(-1, 32, 128))).cuda()
            else:
                packed_t, d, q, seeds = encoder.encode(v, rate, "seam-304", None if metric is None else metric[2][kb])
                closed_ok &= ((packed_t[:, -1].reshape(-1).long() & 65535) == seeds.long()).all()
            words_gpu[kb, start // 32 : stop // 32] = packed_t
            scales_gpu[kb, start // 32 : stop // 32] = d.reshape(-1, 32)
            if metric is not None and right < k:
                err = v - d.float()[:, None] * q.float()
                w[:, right:] -= err @ metric[1][left:right, right:]
    if not bool(closed_ok.item()):
        raise ValueError("FastEncoder path did not close")
    write_exact(f, offset, words_gpu.cpu().numpy())
    write_exact(f, scale_offset, scales_gpu.cpu().numpy())


def encode_matrix_entries(
    f: Any,
    entries: list[dict[str, Any]],
    source: torch.Tensor,
    su: torch.Tensor,
    sign: torch.Tensor,
    encoder: Encoder,
    metric: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    permutation: np.ndarray | None = None,
) -> None:
    for e in entries:
        encode_quant_record(
            f,
            e["offset"],
            e["scale_offset"],
            source,
            su,
            sign,
            encoder,
            int(e["rate"]),
            metric=metric,
            row_start=int(e["row_start"]),
            shape=tuple(e["shape"]),
            permutation=permutation,
        )


def scale_diag_from_tensors(x_cpu: torch.Tensor, weights_gpu: list[torch.Tensor]) -> torch.Tensor:
    k = x_cpu.shape[-1]
    w2 = torch.zeros(k, device="cuda", dtype=torch.float64)
    n = 0
    for w in weights_gpu:
        for ch in w.split(512):
            w2 += ch.float().square().sum(0, dtype=torch.float64)
        n += w.shape[0]
    x2 = torch.zeros(k, device="cuda", dtype=torch.float64)
    for xs in x_cpu.split(8192):
        x2 += xs.cuda().float().square().sum(0, dtype=torch.float64)
    xr = (x2 / len(x_cpu)).clamp_min(1e-24).sqrt()
    wr = (w2 / n).clamp_min(1e-24).sqrt()
    logs = (0.55 * xr.log() - 0.45 * wr.log()).reshape(-1, 128)
    mid = logs.mean(1, keepdim=True)
    logs = (logs - mid).clamp(-math.log(8) / 2, math.log(8) / 2) + mid
    return (logs - logs.mean()).exp().float().flatten()


@torch.no_grad()
def capture_layer_activations(
    li: int,
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    inputs: list[torch.Tensor],
    ple_per_traj: list[torch.Tensor] | None,
    train_indices: list[int],
    mtp: bool = False,
) -> dict[str, Any]:
    """Run exact teacher op math on student hidden states to collect train activations for each transform group."""
    hc = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    is_qsa = mtp or (cfg["layer_types"][li] != "linear_attention")
    train_set = set(train_indices)

    acts_attn_in = []
    acts_attn_out = []
    acts_ple_in = []
    acts_ffn_in = []
    acts_shared_down = []
    acts_moe_raw = []  # [T_train, 2048] matched to sorted_e below

    for idx in train_indices:
        res_hc = inputs[idx].cuda()
        if (not mtp) and li == 1:
            assert ple_per_traj is not None
            pe = ple_per_traj[idx].to(res_hc.device)
            emb_flat = pe.reshape(res_hc.shape[0], -1).to(res_hc.dtype)
            acts_ple_in.append(emb_flat.cpu())
            # Exact PLE residual update before attn
            T, H, D = res_hc.shape
            ngram_size = int(cfg["ngram_size"])
            kern = int(cfg["ple_conv_kernel_size"])
            key = rms_norm(F.linear(emb_flat, w["ple.key_proj.weight"]).view(T, H, D), w["ple.norm_key.weight"].view(H, D), eps=eps, zero_centered=True)
            query = rms_norm(res_hc, w["ple.norm_query.weight"].view(H, D), eps=eps, zero_centered=True)
            s = (key.float() * query.float()).sum(dim=-1) / math.sqrt(float(D))
            gate = torch.sigmoid(torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6))).unsqueeze(-1)
            val = F.linear(emb_flat, w["ple.value_proj.weight"]).float().unsqueeze(1)
            gated = val * gate
            normed = rms_norm(gated, w["ple.norm_conv.weight"].view(H, D), eps=eps, zero_centered=True).reshape(T, H * D)
            cw = w["ple.conv1d.weight"].float().reshape(H * D, kern)
            xp = F.pad(normed.float(), (0, 0, (kern - 1) * ngram_size, 0))
            ca = torch.zeros((T, H * D), dtype=torch.float32, device=res_hc.device)
            for kt in range(kern):
                off = kt * ngram_size
                ca = ca + xp[off : off + T] * cw[:, kt]
            res_hc = (res_hc.float() + gated + F.silu(ca).view(T, H, D)).to(res_hc.dtype)

        attn_mixed, attn_inj = hc_mix(
            res_hc,
            w["attn_hyper_connection.hc_norm.weight"],
            w["attn_hyper_connection.input_mix_weight_down.weight"],
            w["attn_hyper_connection.input_mix_weight_up.weight"],
            w["attn_hyper_connection.block_inject_weight.weight"],
            hc=hc,
            eps=eps,
        )
        acts_attn_in.append(attn_mixed.cpu())

        T = attn_mixed.shape[0]
        if is_qsa:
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
            pos = torch.arange(T, device=res_hc.device, dtype=torch.int64)
            k_pool_scores = None
            if T > budget_tok + kpool - 1:
                qk_idx = F.linear(attn_mixed, w["self_attn.indexer.index_qk_proj.weight"])
                n_idx_q = idx_nq * idx_hd
                q_idx = apply_interleaved_rope(rms_norm(qk_idx[:, :n_idx_q].view(T, idx_nq, idx_hd), w["self_attn.indexer.q_layernorm.weight"], eps=eps, zero_centered=True), pos, rotary_dim=rot_dim, theta=theta).float()
                n_pool = T // kpool
                if n_pool > 0:
                    k_blk = rms_norm(qk_idx[:, n_idx_q:].view(T, idx_hd)[: n_pool * kpool].float().view(n_pool, kpool, idx_hd).mean(1), w["self_attn.indexer.k_layernorm.weight"], eps=eps, zero_centered=True)
                    k_pool = apply_interleaved_rope(k_blk.unsqueeze(1), torch.arange(0, n_pool * kpool, kpool, device=res_hc.device), rotary_dim=rot_dim, theta=theta).squeeze(1).float()
                    k_pool_scores = F.relu(torch.einsum("thd,pd->thp", q_idx, k_pool)).sum(1) * (1.0 / math.sqrt(float(idx_hd)))
            q_full = F.linear(attn_mixed, w["self_attn.q_proj.weight"]).view(T, nq, 2, hd)
            q = apply_interleaved_rope(rms_norm(q_full[:, :, 0, :], w["self_attn.q_norm.weight"], eps=eps, zero_centered=True), pos, rotary_dim=rot_dim, theta=theta).float()
            gate = q_full[:, :, 1, :].reshape(T, nq * hd)
            k = apply_interleaved_rope(rms_norm(F.linear(attn_mixed, w["self_attn.k_proj.weight"]).view(T, nkv, hd), w["self_attn.k_norm.weight"], eps=eps, zero_centered=True), pos, rotary_dim=rot_dim, theta=theta).float()
            v = F.linear(attn_mixed, w["self_attn.v_proj.weight"]).view(T, nkv, hd).float()
            g = nq // nkv
            attn_scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(g, dim=1)) * (1.0 / math.sqrt(float(hd)))
            causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=res_hc.device))
            if T > budget_tok + kpool - 1 and k_pool_scores is not None:
                sel_mask = torch.zeros((T, T), dtype=torch.bool, device=res_hc.device)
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
            probs = F.softmax(attn_scores.masked_fill(~mask.unsqueeze(0), float("-inf")), dim=-1)
            ctx = (torch.einsum("hts,shd->thd", probs, v.repeat_interleave(g, dim=1)).reshape(T, nq * hd) * torch.sigmoid(gate.float())).to(attn_mixed.dtype)
            acts_attn_out.append(ctx.cpu())
            attn_out = F.linear(ctx, w["self_attn.o_proj.weight"])
        else:
            nk = int(cfg["linear_num_key_heads"])
            nv = int(cfg["linear_num_value_heads"])
            kd = int(cfg["linear_key_head_dim"])
            vd = int(cfg["linear_value_head_dim"])
            k_dim, v_dim = nk * kd, nv * vd
            kern = int(cfg["linear_conv_kernel_dim"])
            v_per_k = nv // nk
            qkv = F.linear(attn_mixed, w["linear_attn.in_proj_qkv.weight"])
            z = F.linear(attn_mixed, w["linear_attn.in_proj_z.weight"])
            a = F.linear(attn_mixed, w["linear_attn.in_proj_a.weight"]).float()
            b = F.linear(attn_mixed, w["linear_attn.in_proj_b.weight"]).float()
            cw = w["linear_attn.conv1d.weight"].float().reshape(-1, kern)
            xp = F.pad(qkv.float(), (0, 0, kern - 1, 0))
            ca = torch.zeros_like(qkv, dtype=torch.float32)
            for kt in range(kern):
                ca = ca + xp[kt : kt + T] * cw[:, kt]
            co = F.silu(ca)
            q = co[:, :k_dim].view(T, nk, kd)
            k = co[:, k_dim : 2 * k_dim].view(T, nk, kd)
            v = co[:, 2 * k_dim :].view(T, nv, vd)
            q = (q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + eps) * (1.0 / math.sqrt(float(kd)))).repeat_interleave(v_per_k, dim=1)
            k = (k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + eps)).repeat_interleave(v_per_k, dim=1)
            outs = _gdn_scan(q, k, v, torch.exp(-torch.exp(w["linear_attn.A_log"].float()) * F.softplus(a + w["linear_attn.dt_bias"].float())), torch.sigmoid(b))
            inv_rms = torch.rsqrt(outs.pow(2).mean(-1, keepdim=True) + eps)
            gated = ((outs * inv_rms * w["linear_attn.norm.weight"].float()) * torch.sigmoid(z.float().view(T, nv, vd))).reshape(T, v_dim).to(attn_mixed.dtype)
            acts_attn_out.append(gated.cpu())
            attn_out = F.linear(gated, w["linear_attn.out_proj.weight"])

        res_hc = hc_combine(res_hc, attn_out, attn_inj)
        ffn_mixed, _ = hc_mix(
            res_hc,
            w["mlp_hyper_connection.hc_norm.weight"],
            w["mlp_hyper_connection.input_mix_weight_down.weight"],
            w["mlp_hyper_connection.input_mix_weight_up.weight"],
            w["mlp_hyper_connection.block_inject_weight.weight"],
            hc=hc,
            eps=eps,
        )
        acts_ffn_in.append(ffn_mixed.cpu())
        acts_moe_raw.append(ffn_mixed.cpu())

        sh_act = (F.silu(F.linear(ffn_mixed, w["mlp.shared_expert.gate_proj.weight"]).float()) * F.linear(ffn_mixed, w["mlp.shared_expert.up_proj.weight"]).float()).to(ffn_mixed.dtype)
        acts_shared_down.append(sh_act.cpu())

    # Batched MoE routing & post-SiLU capture across all train tokens
    ffn_all = torch.cat(acts_moe_raw, dim=0)
    del acts_moe_raw
    topk = int(cfg["num_experts_per_tok"])
    gate_w = w["mlp.gate.weight"].float()
    gu_w = w["mlp.experts.gate_up_proj"]
    inter = w["mlp.experts.down_proj"].shape[-1]

    idx_list = []
    wt_list = []
    for xs in ffn_all.split(8192):
        rl = F.linear(xs.cuda().float(), gate_w)
        wt, ix = torch.topk(F.softmax(rl, dim=-1), k=topk, dim=-1)
        wt = wt / wt.sum(-1, keepdim=True)
        idx_list.append(ix)
        wt_list.append(wt)
    flat_e = torch.cat(idx_list, dim=0).reshape(-1)
    flat_w = torch.cat(wt_list, dim=0).reshape(-1, 1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    tok_idx = torch.div(order, topk, rounding_mode="floor")
    rw_sorted = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=256).cpu().tolist()

    ffn_gpu = ffn_all.cuda()
    x_sorted = ffn_gpu.index_select(0, tok_idx)
    moe_down_acts = torch.empty((len(x_sorted), inter), dtype=ffn_all.dtype, device="cpu")
    off = 0
    for eid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        xi = x_sorted[off : off + cnt]
        gu = F.linear(xi, gu_w[eid])
        act = (F.silu(gu[:, :inter].float()) * gu[:, inter:].float()).to(ffn_all.dtype)
        moe_down_acts[off : off + cnt] = act.cpu()
        off += cnt
    del ffn_gpu, x_sorted, flat_e, flat_w, order, sorted_e

    return {
        "attn_in": torch.cat(acts_attn_in, dim=0),
        "attn_out": torch.cat(acts_attn_out, dim=0),
        "ple_in": torch.cat(acts_ple_in, dim=0) if acts_ple_in else None,
        "ffn_in": ffn_all,
        "shared_down": torch.cat(acts_shared_down, dim=0),
        "moe_down": moe_down_acts,
        "tok_idx_cpu": tok_idx.cpu(),
        "rw_sorted_cpu": rw_sorted.squeeze(-1).cpu(),
        "counts": counts,
    }


def save_clamped_scales(image: Pdx2Image | dict[str, Any], f: Any, block: Pdx2Block) -> None:
    """Clamp updated scale ratios into exact FP16 [0.80, 1.25] bounds and flush scales + BF16 norms."""
    entries = image.entries if hasattr(image, "entries") else image
    for sub, holder in block.norms.items():
        key = sub.replace("__", ".")
        full_name = key if key.startswith("mtp.") else ((f"mtp.layers.0.{key}" if block.mtp else f"model.language_model.layers.{block.layer_idx}.{key}"))
        e = entries[full_name]
        write_exact(f, e["offset"], holder.weight.detach().cpu().contiguous().view(torch.uint8).numpy())

    for sub, mod in block.linears.items():
        if isinstance(mod, TrainPdx2Linear):
            vals = []
            for ratio, (_, base) in zip(mod.ratios, mod.linear.parts, strict=True):
                lo, hi = 0.80 * base.double(), 1.25 * base.double()
                low, high = lo.half(), hi.half()
                low = torch.where(low.double() < lo, torch.nextafter(low, torch.full_like(low, math.inf)), low)
                high = torch.where(high.double() > hi, torch.nextafter(high, torch.zeros_like(high)), high)
                val = (ratio.detach() * base.float()).half().clamp(low, high)
                ratio.data.copy_(val.float() / base.float())
                vals.append(val.cpu())
            sc = torch.cat(vals, 1)
            for e in mod.linear.sections:
                st = int(e["row_start"])
                write_exact(f, e["scale_offset"], sc[:, st : st + int(e["shape"][0])].contiguous().numpy())
        elif isinstance(mod, TrainPdx2ExpertBank):
            base = mod.bank.base_scales
            lo, hi = 0.80 * base.double(), 1.25 * base.double()
            low, high = lo.half(), hi.half()
            low = torch.where(low.double() < lo, torch.nextafter(low, torch.full_like(low, math.inf)), low)
            high = torch.where(high.double() > hi, torch.nextafter(high, torch.zeros_like(high)), high)
            val = (mod.ratios.detach() * base.float()).half().clamp(low, high)
            mod.ratios.data.copy_(val.float() / base.float())
            val_cpu = val.cpu().numpy()
            e = mod.bank.entry
            stride = int(e["expert_stride_bytes"])
            sc_off = int(e["expert_scale_offset"])
            base_off = int(e["offset"])
            for eid in range(256):
                write_exact(f, base_off + eid * stride + sc_off, np.ascontiguousarray(val_cpu[eid]))


def wrap_trainable_block(block: Pdx2Block) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], dict[str, torch.Tensor]]:
    """Wrap linears/experts/norms in differentiable Stage 4A wrappers and capture Viterbi base scales."""
    from compiler.close_tune import tune_norm

    ratios: list[torch.nn.Parameter] = []
    norms: list[torch.nn.Parameter] = []
    anchors: dict[str, torch.Tensor] = {}
    for sub, mod in list(block.linears.items()):
        if isinstance(mod, Pdx2Linear):
            anchors[sub] = torch.cat([s.cpu() for _, s in mod.parts], 1)
            tr = TrainPdx2Linear(mod)
            block.linears[sub] = tr
            ratios.extend(tr.ratios)
        elif isinstance(mod, Pdx2ExpertBank):
            anchors[sub] = mod.base_scales.cpu()
            tr = TrainPdx2ExpertBank(mod)
            block.linears[sub] = tr
            ratios.append(tr.ratios)
    for _, holder in block.norms.items():
        norms.append(tune_norm(holder))
    return ratios, norms, anchors


def weighted_rel_error(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tf = tgt.float()
    err = (pred.float() - tf).square().mean(dim=(-2, -1))
    rel = err / tf.square().mean(dim=(-2, -1)).clamp_min(1e-12)
    return (rel * mask).sum(), mask.sum()


def _write_layer_spine_from_bf16(
    f: Any,
    entries_by_name: dict[str, dict[str, Any]],
    w: dict[str, torch.Tensor],
    prefix: str,
    mtp: bool,
) -> None:
    """Re-write a layer's BF16 and Q8_0 spine weights cleanly from the BF16 shard dict."""
    for name, e in entries_by_name.items():
        if e["kind"] not in ("BF16", "Q8_0"):
            continue
        if name.startswith(prefix):
            sub = name[len(prefix) :]
        elif mtp and name.startswith("mtp."):
            sub = name
        else:
            continue
        t = w[sub].detach().cpu().to(torch.bfloat16).contiguous()
        if e["kind"] == "BF16":
            raw = t.view(torch.uint8).numpy()
            assert raw.nbytes == e["length"], f"Length mismatch for {name}: {raw.nbytes} vs {e['length']}"
            write_exact(f, e["offset"], raw)
        else:
            q_i8, sc_f16 = quantize_q8_planar(t)
            write_exact(f, e["offset"], q_i8)
            write_exact(f, e["scale_offset"], sc_f16)


@torch.no_grad()
def verify_layer_subprocess_worker(
    pdx_path: Path,
    student_dir: Path,
    li: int,
    pdxe_path: Path,
) -> int:
    """Load a brand-new Pdx2Image and verify forward_batch parity against saved hidden-{li}.pt[0..3]."""
    cal_data = json.loads(CAL_JSON.read_text())
    rows = cal_data["rows"]
    reader = ShardReader(BF16_DIR)
    cfg = reader.cfg
    n_layers = int(cfg["num_hidden_layers"])
    hc = int(cfg["hc_count"])
    mtp = li == n_layers

    with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img:
        grp = [0, 1, 2, 3]
        if li == 0:
            xs = [img.embedding(rows[i]["ids"]).unsqueeze(1).expand(-1, hc, -1).contiguous().cuda() for i in grp]
        else:
            prev_h = torch.load(student_dir / f"hidden-{li - 1}.pt", map_location="cpu", weights_only=True)
            xs = [(prev_h[i][:-1] if mtp else prev_h[i]).cuda() for i in grp]
            del prev_h

        pe = None
        if (not mtp) and li == 1:
            mults = reader.tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "cpu", torch.int64).tolist()
            offs = reader.tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", "cpu", torch.int64).tolist()
            vocs = reader.tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", "cpu", torch.int64).tolist()
            pe_cpu = img.gather_ple_from_pdxe([rows[i]["ids"] for i in grp], cfg, mults, offs, vocs)
            pe = [p.cuda() for p in pe_cpu]

        ne = [img.embedding(rows[i]["ids"][1:]).cuda() for i in grp] if mtp else None
        blk = img.block(cfg, li, mtp=mtp)
        preds = [y.cpu() for y in blk.forward_batch(xs, ple_list=pe, next_emb_list=ne)]
        del blk, xs, pe, ne
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    saved = torch.load(student_dir / f"hidden-{li}.pt", map_location="cpu", weights_only=True)
    rel_rms = []
    for k, idx in enumerate(grp):
        pf = preds[k].float()
        sf = saved[idx].float()
        denom = float(sf.square().mean().sqrt().clamp_min(1e-12))
        rel = float((pf - sf).square().mean().sqrt()) / denom
        rel_rms.append(rel)
    max_rel = max(rel_rms)
    print(json.dumps({"layer": li, "rel_rms": rel_rms, "max_rel_rms": max_rel}), flush=True)
    return 0 if max_rel <= 1e-5 else 1


def tune_layer(
    pdx_path: Path,
    pdxe_path: Path,
    student_dir: Path,
    entries_by_name: dict[str, dict[str, Any]],
    legacy_image: Pdx2Image | None,
    legacy_f: Any | None,
    cfg: dict[str, Any],
    li: int,
    inputs: list[torch.Tensor],
    targets: list[torch.Tensor],
    rows: list[dict[str, Any]],
    split: dict[str, Any],
    ple_per_traj: list[torch.Tensor] | None = None,
    next_embs: list[torch.Tensor] | None = None,
    prev_best_val: float | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    mtp = li == int(cfg["num_hidden_layers"])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if legacy_image is not None:
        block = legacy_image.block(cfg, li, mtp=mtp)
    else:
        with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_tune:
            block = img_tune.block(cfg, li, mtp=mtp)
    ratios, norms, anchors = wrap_trainable_block(block)
    torch.save(anchors, student_dir / f"viterbi-{li}.pt")
    del anchors

    with torch.no_grad():
        t_chk = min(32, len(inputs[0]) - int(mtp))
        xs_chk = inputs[0][:t_chk].cuda()
        if mtp:
            assert next_embs is not None
            hc = int(cfg["hc_count"])
            d_model = int(cfg["hidden_size"])
            eps = float(cfg["rms_norm_eps"])
            hn = rms_norm(xs_chk, block.norm_w("mtp.pre_fc_norm_hidden.weight").view(hc, d_model), eps=eps, zero_centered=True)
            en = rms_norm(next_embs[0][:t_chk].cuda(), block.norm_w("mtp.pre_fc_norm_embedding.weight"), eps=eps, zero_centered=True)
            xs_chk = block.lin("mtp.fc_embedding.weight")(en).unsqueeze(1) + block.lin("mtp.fc_hidden.weight")(hn)
        elif block.has_ple:
            assert ple_per_traj is not None
            xs_chk = block._run_ple(ple_per_traj[0][:t_chk].cuda(), xs_chk)
        attn_mixed_chk, _ = block._run_hc_mix(xs_chk, "attn_hyper_connection")
        ao_chk = block._run_qsa(attn_mixed_chk) if block.is_qsa else block._run_gdn(attn_mixed_chk)
        ao_max = float(ao_chk.float().abs().max().item())
        if not math.isfinite(ao_max) or ao_max <= 1e-4:
            raise RuntimeError(f"Layer {li} attention sanity check failed: absmax={ao_max}")
        del xs_chk, attn_mixed_chk, ao_chk

    masks: list[torch.Tensor] = []
    for r in rows:
        t_len = len(r["ids"]) - int(mtp)
        m = torch.full((t_len,), 0.25, device="cuda")
        pos = torch.tensor(r["positions"], device="cuda") - int(mtp)
        pos = pos[(pos >= 0) & (pos < t_len)]
        m[pos] = 1.0
        masks.append(m)

    def predict_batch(idxs: list[int]) -> list[torch.Tensor]:
        pe = [ple_per_traj[i].cuda() for i in idxs] if ((not mtp) and li == 1) else None
        ne = [next_embs[i].cuda() for i in idxs] if mtp else None
        xs = [inputs[i][:-1].cuda() if mtp else inputs[i].cuda() for i in idxs]
        return block.forward_batch(xs, ple_list=pe, next_emb_list=ne)

    @torch.no_grad()
    def eval_val() -> float:
        tot = torch.zeros(2, device="cuda", dtype=torch.float64)
        val_ids = split["validation"]
        for g0 in range(0, len(val_ids), 4):
            grp = val_ids[g0 : g0 + 4]
            preds = predict_batch(grp)
            for j, pred in zip(grp, preds, strict=True):
                num, den = weighted_rel_error(pred, targets[j].cuda(), masks[j])
                tot += torch.stack((num.double(), den.double()))
        return float(tot[0] / tot[1])

    def snapshot() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        return [p.detach().cpu().clone() for p in ratios], [p.detach().cpu().clone() for p in norms]

    def restore(snap: tuple[list[torch.Tensor], list[torch.Tensor]]) -> None:
        with torch.no_grad():
            for p, v in zip(ratios, snap[0], strict=True):
                p.copy_(v.cuda())
            for p, v in zip(norms, snap[1], strict=True):
                p.copy_(v.cuda())

    opt = torch.optim.Adam([{"params": ratios, "lr": 0.001}, {"params": norms, "lr": 0.00025}], eps=1e-10, foreach=False)
    v0 = eval_val()
    if not math.isfinite(v0) or v0 >= 2.0:
        raise RuntimeError(f"Layer {li} initial Stage 4A val_rel out of bounds: {v0}")
    history = [{"step": 0, "val": v0}]
    best_val = v0
    best_snap = snapshot()

    train_ids = split["train"]
    steps = 16
    batch = 8
    micro_batch = 4
    scale_count = sum(p.numel() for p in ratios)
    with torch.enable_grad():
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            batch_ids = [train_ids[((step - 1) * batch + b) % len(train_ids)] for b in range(batch)]
            batch_den = sum(masks[idx].sum() for idx in batch_ids)
            for m0 in range(0, len(batch_ids), micro_batch):
                mb_ids = batch_ids[m0 : m0 + micro_batch]
                preds = predict_batch(mb_ids)
                num_sum = torch.zeros((), device="cuda")
                for idx, pred in zip(mb_ids, preds, strict=True):
                    num, _ = weighted_rel_error(pred, targets[idx].cuda(), masks[idx])
                    num_sum = num_sum + num
                (num_sum / batch_den).backward()
                del preds
            if scale_count > 0:
                (0.001 * sum((p - 1.0).square().sum() for p in ratios) / scale_count).backward()
            opt.step()
            with torch.no_grad():
                for p in ratios:
                    p.clamp_(0.80, 1.25)
            if step in (8, 16):
                v = eval_val()
                history.append({"step": step, "val": v})
                if v < best_val:
                    best_val = v
                    best_snap = snapshot()

    restore(best_snap)
    if legacy_f is not None:
        save_clamped_scales(entries_by_name, legacy_f, block)
        legacy_f.flush()
        os.fsync(legacy_f.fileno())
        torch.cuda.synchronize()
        out_hidden: list[torch.Tensor] = [torch.empty(0)] * len(rows)
        with torch.no_grad():
            for g0 in range(0, len(rows), 4):
                grp = list(range(g0, min(len(rows), g0 + 4)))
                for idx, pred in zip(grp, predict_batch(grp), strict=True):
                    out_hidden[idx] = pred.cpu()
        del block, ratios, norms, best_snap, opt
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return {"initial_val": v0, "best_val": best_val, "history": history}, out_hidden

    with pdx_path.open("r+b", buffering=0) as f_sc:
        save_clamped_scales(entries_by_name, f_sc, block)
        f_sc.flush()
        os.fsync(f_sc.fileno())
    del block, ratios, norms, best_snap, opt
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    out_hidden = [torch.empty(0)] * len(rows)
    with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_exp:
        blk_exp = img_exp.block(cfg, li, mtp=mtp)
        with torch.no_grad():
            for g0 in range(0, len(rows), 4):
                grp = list(range(g0, min(len(rows), g0 + 4)))
                pe = [ple_per_traj[i].cuda() for i in grp] if ((not mtp) and li == 1) else None
                ne = [next_embs[i].cuda() for i in grp] if mtp else None
                xs = [inputs[i][:-1].cuda() if mtp else inputs[i].cuda() for i in grp]
                for idx, pred in zip(grp, blk_exp.forward_batch(xs, ple_list=pe, next_emb_list=ne), strict=True):
                    out_hidden[idx] = pred.cpu()
        del blk_exp
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return {"initial_val": v0, "best_val": best_val, "history": history}, out_hidden


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 4A .pdx v2 causal compiler")
    ap.add_argument("--pdx-path", type=Path, default=STUDENT_PDX)
    ap.add_argument("--student-dir", type=Path, default=STUDENT_DIR)
    ap.add_argument("--end-layer", type=int, default=None, help="Stop cleanly before this layer index (exclusive)")
    ap.add_argument("--max-layers-per-proc", type=int, default=0, help="Recycle worker process every K layers (0 = single process)")
    ap.add_argument("--legacy-lifecycle", action="store_true", help="Keep persistent Pdx2Image/FastEncoder across writes (isolation diagnostic only)")
    ap.add_argument("--skip-verify-subproc", action="store_true", help="Skip mandatory per-layer fresh-subprocess parity gate")
    ap.add_argument("--verify-layer", type=int, default=None, help="Internal mode: verify hidden-{li}.pt against fresh Pdx2Image")
    ap.add_argument("--_inner", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def _run_subprocess_parity_gate(pdx_path: Path, student_dir: Path, li: int) -> float:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "compiler.v5.encode_v5",
        "--pdx-path",
        str(pdx_path),
        "--student-dir",
        str(student_dir),
        "--verify-layer",
        str(li),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    info: dict[str, Any] = {}
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            info = json.loads(ln)
            break
    if res.returncode != 0 or not info or float(info.get("max_rel_rms", 1.0)) > 1e-5:
        raise RuntimeError(
            f"Layer {li} fresh-subprocess parity gate failed (rc={res.returncode}): "
            f"stdout={res.stdout!r} stderr={res.stderr!r}"
        )
    return float(info["max_rel_rms"])


@torch.no_grad()
def _run_encode_worker(args: argparse.Namespace) -> int:
    pdx_path: Path = args.pdx_path
    student_dir: Path = args.student_dir
    install_mem_guard("encode_v5", log_path=MEM_LOG)
    student_dir.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cal_data = json.loads(CAL_JSON.read_text())
    rows, split = cal_data["rows"], cal_data["split"]
    ledger = json.loads(LEDGER_JSON.read_text())
    pdxe_path = ROOT / "artifacts" / ledger["engram_sidecar"]["path"]
    reader = ShardReader(BF16_DIR)
    cfg = reader.cfg
    n_layers = int(cfg["num_hidden_layers"])
    hc = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])

    identity = {
        "ledger_sha256": hashlib.sha256(LEDGER_JSON.read_bytes()).hexdigest(),
        "cal_sha256": cal_data["rows_sha256"],
        "pdxe_data_sha256": ledger["engram_sidecar"]["data_sha256"],
    }
    journal_path = student_dir / "progress.json"
    by_name: dict[str, dict[str, Any]] = {e["name"]: e for e in ledger["entries"]}
    matrices: dict[str, list[dict[str, Any]]] = {}
    expert_banks: dict[str, dict[str, Any]] = {}
    for e in ledger["entries"]:
        if e["kind"] == "quant":
            matrices.setdefault(e["matrix"], []).append(e)
        elif e["kind"] == "expert_bank":
            expert_banks[e["matrix"]] = e

    if journal_path.is_file():
        progress = json.loads(journal_path.read_text())
        if progress["identity"] != identity:
            raise ValueError("Student progress journal identity mismatch")
    else:
        counts = torch.bincount(torch.tensor([t for i in split["train"] for t in rows[i]["ids"]]), minlength=int(cfg["vocab_size"]))
        head_mass = torch.load(TEACHER_DIR / "head-mass.pt", map_location="cpu", weights_only=True)
        perm_emb = np.argsort(-counts.numpy(), kind="stable").astype("<i4")
        perm_head = np.argsort(-head_mass.numpy(), kind="stable").astype("<i4")
        with pdx_path.open("w+b", buffering=0) as f:
            os.posix_fallocate(f.fileno(), 0, int(ledger["file_bytes"]))
            write_v2_header(f, ledger)
            for e in ledger["entries"]:
                if e["kind"] == "BF16":
                    raw = reader.tensor(e["name"], "cpu", torch.bfloat16).contiguous().view(torch.uint8).numpy()
                    assert raw.nbytes == e["length"]
                    write_exact(f, e["offset"], raw)
                elif e["kind"] == "Q8_0":
                    w_raw = reader.tensor(e["name"], "cpu", torch.bfloat16)
                    q_i8, sc_f16 = quantize_q8_planar(w_raw)
                    write_exact(f, e["offset"], q_i8)
                    write_exact(f, e["scale_offset"], sc_f16)
            write_exact(f, by_name["@map/model.language_model.embed_tokens.weight"]["offset"], np.argsort(perm_emb).astype("<i4").tobytes())
            write_exact(f, by_name["@map/lm_head.weight"]["offset"], perm_head.tobytes())
            k_hid = int(cfg["hidden_size"])
            write_transform(f, by_name, "head", torch.ones(k_hid, device="cuda"), deterministic_signs("head", k_hid))
            f.flush()
            os.fsync(f.fileno())
        drop_cache(pdx_path)
        progress = {"identity": identity, "embedding": False, "blocks": [], "head": False}
        atomic_json(journal_path, progress)

    legacy_image: Pdx2Image | None = Pdx2Image(pdx_path, pdxe_path=pdxe_path) if args.legacy_lifecycle else None
    legacy_encoder: FastEncoder | None = FastEncoder(library=VITERBI_SO) if args.legacy_lifecycle else None
    legacy_f = pdx_path.open("r+b", buffering=0) if args.legacy_lifecycle else None
    kernels = EvalKernels()

    try:
        if not progress["embedding"]:
            with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_e:
                emap = img_e.emap.copy()
            w_emb = reader.tensor("model.language_model.embed_tokens.weight", "cpu", torch.bfloat16)
            perm_emb = np.argsort(emap).astype("<i4")
            head_s = torch.ones(int(cfg["hidden_size"]), device="cuda")
            head_sign = deterministic_signs("head", int(cfg["hidden_size"]))
            enc_emb = legacy_encoder if legacy_encoder is not None else FastEncoder(library=VITERBI_SO)
            f_emb = legacy_f if legacy_f is not None else pdx_path.open("r+b", buffering=0)
            try:
                encode_matrix_entries(f_emb, matrices["model.language_model.embed_tokens.weight"], w_emb, head_s, head_sign, enc_emb, permutation=perm_emb)
                f_emb.flush()
                os.fsync(f_emb.fileno())
            finally:
                if legacy_f is None:
                    f_emb.close()
                if legacy_encoder is None:
                    enc_emb.close()
            del w_emb
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            drop_cache(pdx_path)
            progress["embedding"] = True
            atomic_json(journal_path, progress)
            print("[encode_v5] embed_tokens encoded", flush=True)

        start_layer = len(progress["blocks"])
        end_bound = min(n_layers + 1, args.end_layer) if args.end_layer is not None else (n_layers + 1)
        if args._inner and args.max_layers_per_proc > 0:
            layer_limit = min(end_bound, start_layer + args.max_layers_per_proc)
        else:
            layer_limit = end_bound

        if start_layer < layer_limit:
            if start_layer == 0:
                with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_h0:
                    hidden = [img_h0.embedding(r["ids"]).unsqueeze(1).expand(-1, hc, -1).contiguous() for r in rows]
            else:
                hidden = torch.load(student_dir / f"hidden-{start_layer - 1}.pt", map_location="cpu", weights_only=True)

            ple_per_traj: list[torch.Tensor] | None = None
            if start_layer <= 1 and layer_limit > 1:
                mults = reader.tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "cpu", torch.int64).tolist()
                offs = reader.tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", "cpu", torch.int64).tolist()
                vocs = reader.tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", "cpu", torch.int64).tolist()
                with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_ple:
                    ple_per_traj = img_ple.gather_ple_from_pdxe([r["ids"] for r in rows], cfg, mults, offs, vocs)
                print(f"[encode_v5] gathered exact B2_PDXE_Q6 PLE for {len(rows)} chats", flush=True)

            for li in range(start_layer, layer_limit):
                t_layer = time.perf_counter()
                mtp = li == n_layers
                prefix = "mtp.layers.0." if mtp else f"model.language_model.layers.{li}."
                w = reader.mtp_weights("cuda") if mtp else reader.layer_weights(li, "cuda")
                prev_best_val = float(progress["blocks"][-1]["tuning"]["best_val"]) if progress["blocks"] else None

                encoder = legacy_encoder if legacy_encoder is not None else FastEncoder(library=VITERBI_SO)
                f_wr = legacy_f if legacy_f is not None else pdx_path.open("r+b", buffering=0)
                try:
                    # Idempotently reset layer BF16/Q8_0 spine before encoding/tuning
                    _write_layer_spine_from_bf16(f_wr, by_name, w, prefix, mtp)

                    next_embs: list[torch.Tensor] | None = None
                    if mtp:
                        with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_m0:
                            en_w = img_m0.tensor("mtp.pre_fc_norm_embedding.weight")
                            hn_w = img_m0.tensor("mtp.pre_fc_norm_hidden.weight").view(hc, int(cfg["hidden_size"]))
                            next_embs = [img_m0.embedding(r["ids"][1:]) for r in rows]
                        emb_acts = []
                        hid_acts = []
                        for idx in split["train"]:
                            emb_acts.append(rms_norm(next_embs[idx].cuda(), en_w, eps=eps, zero_centered=True).cpu())
                            hid_acts.append(rms_norm(hidden[idx][:-1].cuda(), hn_w, eps=eps, zero_centered=True).reshape(-1, int(cfg["hidden_size"])).cpu())
                        x_emb = torch.cat(emb_acts, dim=0)
                        x_hid = torch.cat(hid_acts, dim=0)
                        del emb_acts, hid_acts
                        for grp, mname, x_g in (
                            ("mtp-emb", "mtp.fc_embedding.weight", x_emb),
                            ("mtp-hid", "mtp.fc_hidden.weight", x_hid),
                        ):
                            mw = w[mname]
                            su = scale_diag_from_tensors(x_g, [mw])
                            sign = deterministic_signs(grp, len(su))
                            write_transform(f_wr, by_name, grp, su, sign)
                            metric = gram_to_factors(compute_gram(kernels, x_g, su, sign))
                            encode_matrix_entries(f_wr, matrices[mname], mw, su, sign, encoder, metric=metric)
                            del metric
                        del x_emb, x_hid
                        f_wr.flush()
                        os.fsync(f_wr.fileno())
                        torch.cuda.synchronize()
                        with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_m1:
                            fc_e_q = img_m1.linear("mtp.fc_embedding.weight")
                            fc_h_q = img_m1.linear("mtp.fc_hidden.weight")
                            mtp_inputs = []
                            for idx in range(len(rows)):
                                e_n = rms_norm(next_embs[idx].cuda(), en_w, eps=eps, zero_centered=True)
                                h_n = rms_norm(hidden[idx][:-1].cuda(), hn_w, eps=eps, zero_centered=True)
                                mtp_inputs.append((fc_e_q(e_n).unsqueeze(1) + fc_h_q(h_n)).cpu())
                            del fc_e_q, fc_h_q
                        del en_w, hn_w
                        torch.cuda.empty_cache()
                        cap = capture_layer_activations(li, w, cfg, mtp_inputs, None, split["train"], mtp=True)
                        del mtp_inputs
                    else:
                        cap = capture_layer_activations(li, w, cfg, hidden, ple_per_traj, split["train"], mtp=False)

                    t_cap = time.perf_counter()
                    is_qsa = mtp or (cfg["layer_types"][li] != "linear_attention")

                    # 1. Encode dense trunk groups
                    dense_groups: list[tuple[str, list[str], torch.Tensor]] = []
                    if (not mtp) and li == 1 and cap["ple_in"] is not None:
                        dense_groups.append((f"l{li}.ple_in", ["ple.key_proj.weight", "ple.value_proj.weight"], cap.pop("ple_in")))
                    if is_qsa:
                        dense_groups.append((f"l{li}.attn_in", ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"], cap.pop("attn_in")))
                        dense_groups.append((f"l{li}.attn_out", ["self_attn.o_proj.weight"], cap.pop("attn_out")))
                    else:
                        dense_groups.append((f"l{li}.attn_in", ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"], cap.pop("attn_in")))
                        dense_groups.append((f"l{li}.attn_out", ["linear_attn.out_proj.weight"], cap.pop("attn_out")))
                    dense_groups.append((f"l{li}.shared_down", ["mlp.shared_expert.down_proj.weight"], cap.pop("shared_down")))

                    for grp, subnames, x_g in dense_groups:
                        ws = [w[s] for s in subnames]
                        su = scale_diag_from_tensors(x_g, ws)
                        sign = deterministic_signs(grp, len(su))
                        write_transform(f_wr, by_name, grp, su, sign)
                        metric = gram_to_factors(compute_gram(kernels, x_g, su, sign))
                        for s in subnames:
                            encode_matrix_entries(f_wr, matrices[prefix + s], w[s], su, sign, encoder, metric=metric)
                        del metric, x_g
                    del dense_groups

                    t_dense = time.perf_counter()

                    # 2. Encode @transform/l{i}.ffn_in -> shared_expert.{gate,up} + 256 routed gate_up_proj
                    x_ffn = cap.pop("ffn_in")
                    ffn_grp = f"l{li}.ffn_in"
                    gu_bank_w = w["mlp.experts.gate_up_proj"]
                    ffn_ws = [w["mlp.shared_expert.gate_proj.weight"], w["mlp.shared_expert.up_proj.weight"]]
                    k_in = x_ffn.shape[-1]
                    w2_sum = torch.zeros(k_in, device="cuda", dtype=torch.float64)
                    n_sum = 0
                    for tw in ffn_ws:
                        w2_sum += tw.float().square().sum(0, dtype=torch.float64)
                        n_sum += tw.shape[0]
                    for eid in range(256):
                        w2_sum += gu_bank_w[eid].float().square().sum(0, dtype=torch.float64)
                        n_sum += gu_bank_w.shape[1]
                    x2_sum = torch.zeros(k_in, device="cuda", dtype=torch.float64)
                    for xs in x_ffn.split(8192):
                        x2_sum += xs.cuda().float().square().sum(0, dtype=torch.float64)
                    xr = (x2_sum / len(x_ffn)).clamp_min(1e-24).sqrt()
                    wr = (w2_sum / n_sum).clamp_min(1e-24).sqrt()
                    logs = (0.55 * xr.log() - 0.45 * wr.log()).reshape(-1, 128)
                    mid = logs.mean(1, keepdim=True)
                    logs = (logs - mid).clamp(-math.log(8) / 2, math.log(8) / 2) + mid
                    su_ffn = (logs - logs.mean()).exp().float().flatten()
                    sign_ffn = deterministic_signs(ffn_grp, k_in)
                    write_transform(f_wr, by_name, ffn_grp, su_ffn, sign_ffn)

                    diag_in = su_ffn.reciprocal() * NORM * sign_ffn
                    q_in, dx_in = prologue_v2(kernels, x_ffn.cuda(), diag_in)
                    a_in = (q_in.float() * dx_in.T[:, :, None]).transpose(0, 1).reshape(len(x_ffn), k_in)
                    del q_in, dx_in, x_ffn
                    h_layer_in = torch.zeros((k_in, k_in), dtype=torch.float64, device="cuda")
                    for ac in a_in.split(8192):
                        h_layer_in.addmm_(ac.double().T, ac.double())
                    h_layer_in.mul_(2.0 / len(a_in))

                    m_sh = gram_to_factors(h_layer_in)
                    for s in ("mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"):
                        encode_matrix_entries(f_wr, matrices[prefix + s], w[s], su_ffn, sign_ffn, encoder, metric=m_sh)
                    del m_sh

                    eb_gu = expert_banks[prefix + "mlp.experts.gate_up_proj"]
                    tok_idx_g = cap.pop("tok_idx_cpu").cuda()
                    rw_g = cap.pop("rw_sorted_cpu").cuda()
                    counts = cap["counts"]
                    lam = 16.0
                    off = 0
                    for eid, cnt in enumerate(counts):
                        if cnt > 0:
                            te = tok_idx_g[off : off + cnt]
                            we = rw_g[off : off + cnt].unsqueeze(-1)
                            wa = a_in[te] * we
                            se = torch.matmul(wa.double().T, wa.double()) * 2.0
                            we2 = float((we * we).sum())
                            he = (se + lam * h_layer_in) / (we2 + lam)
                            off += cnt
                        else:
                            he = h_layer_in
                        m_e = gram_to_factors(he)
                        e_off = int(eb_gu["offset"]) + eid * int(eb_gu["expert_stride_bytes"])
                        encode_quant_record(
                            f_wr,
                            e_off,
                            e_off + int(eb_gu["expert_scale_offset"]),
                            gu_bank_w[eid],
                            su_ffn,
                            sign_ffn,
                            encoder,
                            int(eb_gu["rate"]),
                            metric=m_e,
                        )
                        del m_e, he
                    del a_in, h_layer_in, tok_idx_g, rw_g

                    # 3. Encode @transform/l{i}.moe_down + 256 routed down_proj experts
                    x_dn = cap.pop("moe_down")
                    dn_grp = f"l{li}.moe_down"
                    dn_bank_w = w["mlp.experts.down_proj"]
                    k_dn = x_dn.shape[-1]
                    w2_dn = torch.zeros(k_dn, device="cuda", dtype=torch.float64)
                    n_dn = 0
                    for eid in range(256):
                        w2_dn += dn_bank_w[eid].float().square().sum(0, dtype=torch.float64)
                        n_dn += dn_bank_w.shape[1]
                    x2_dn = torch.zeros(k_dn, device="cuda", dtype=torch.float64)
                    for xs in x_dn.split(16384):
                        x2_dn += xs.cuda().float().square().sum(0, dtype=torch.float64)
                    xr_d = (x2_dn / len(x_dn)).clamp_min(1e-24).sqrt()
                    wr_d = (w2_dn / n_dn).clamp_min(1e-24).sqrt()
                    logs_d = (0.55 * xr_d.log() - 0.45 * wr_d.log()).reshape(-1, 128)
                    mid_d = logs_d.mean(1, keepdim=True)
                    logs_d = (logs_d - mid_d).clamp(-math.log(8) / 2, math.log(8) / 2) + mid_d
                    su_dn = (logs_d - logs_d.mean()).exp().float().flatten()
                    sign_dn = deterministic_signs(dn_grp, k_dn)
                    write_transform(f_wr, by_name, dn_grp, su_dn, sign_dn)

                    diag_dn = su_dn.reciprocal() * NORM * sign_dn
                    h_layer_dn = torch.zeros((k_dn, k_dn), dtype=torch.float64, device="cuda")
                    a_dn_chunks = []
                    for xs in x_dn.split(32768):
                        qd, dxd = prologue_v2(kernels, xs.cuda(), diag_dn)
                        ad = (qd.float() * dxd.T[:, :, None]).transpose(0, 1).reshape(len(xs), k_dn)
                        h_layer_dn.addmm_(ad.double().T, ad.double())
                        a_dn_chunks.append(ad.half())
                    a_dn_all = torch.cat(a_dn_chunks, dim=0)
                    del a_dn_chunks, x_dn
                    h_layer_dn.mul_(2.0 / len(a_dn_all))

                    eb_dn = expert_banks[prefix + "mlp.experts.down_proj"]
                    off = 0
                    for eid, cnt in enumerate(counts):
                        if cnt > 0:
                            ad_e = a_dn_all[off : off + cnt].double()
                            se = torch.matmul(ad_e.T, ad_e) * 2.0
                            he = (se + lam * h_layer_dn) / (cnt + lam)
                            off += cnt
                        else:
                            he = h_layer_dn
                        m_e = gram_to_factors(he)
                        e_off = int(eb_dn["offset"]) + eid * int(eb_dn["expert_stride_bytes"])
                        encode_quant_record(
                            f_wr,
                            e_off,
                            e_off + int(eb_dn["expert_scale_offset"]),
                            dn_bank_w[eid],
                            su_dn,
                            sign_dn,
                            encoder,
                            int(eb_dn["rate"]),
                            metric=m_e,
                        )
                        del m_e, he
                    del a_dn_all, h_layer_dn, w
                    f_wr.flush()
                    os.fsync(f_wr.fileno())
                finally:
                    if legacy_f is None:
                        f_wr.close()
                    if legacy_encoder is None:
                        encoder.close()
                        del encoder

                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if legacy_image is not None:
                    legacy_image.transforms.clear()

                t_experts = time.perf_counter()

                # 4. Stage 4A single-layer alignment against exact BF16 teacher hidden-{li}.pt
                targets = torch.load(TEACHER_DIR / f"hidden-{li}.pt", map_location="cpu", weights_only=True)
                receipt, hidden = tune_layer(
                    pdx_path,
                    pdxe_path,
                    student_dir,
                    by_name,
                    legacy_image,
                    legacy_f,
                    cfg,
                    li,
                    hidden,
                    targets,
                    rows,
                    split,
                    ple_per_traj=ple_per_traj,
                    next_embs=next_embs,
                    prev_best_val=prev_best_val,
                )
                del targets, next_embs
                if (not mtp) and li == 1 and ple_per_traj is not None:
                    ple_per_traj.clear()

                t_tune = time.perf_counter()
                h_path = student_dir / f"hidden-{li}.pt"
                h_tmp = h_path.with_suffix(".partial")
                torch.save(hidden, h_tmp)
                h_tmp.replace(h_path)
                drop_cache(pdx_path)
                drop_cache(h_path)

                parity_rel_rms: float | None = None
                if not args.skip_verify_subproc:
                    parity_rel_rms = _run_subprocess_parity_gate(pdx_path, student_dir, li)

                mem = check_anon_cap(f"encode_v5:layer_{li}")
                blk_rec = {
                    "layer": li,
                    "tuning": receipt,
                    "parity_rel_rms": parity_rel_rms,
                    "cap_s": round(t_cap - t_layer, 2),
                    "dense_s": round(t_dense - t_cap, 2),
                    "experts_s": round(t_experts - t_dense, 2),
                    "tune_s": round(t_tune - t_experts, 2),
                    "rss_anon_bytes": mem["rss_anon_bytes"],
                }
                progress["blocks"].append(blk_rec)
                atomic_json(journal_path, progress)
                parity_msg = f" parity={parity_rel_rms:.2e}" if parity_rel_rms is not None else ""
                print(
                    f"[encode_v5] layer={li+1}/{n_layers+1} val={receipt['initial_val']:.5f}->{receipt['best_val']:.5f}{parity_msg} "
                    f"(cap={blk_rec['cap_s']}s dense={blk_rec['dense_s']}s exp={blk_rec['experts_s']}s tune={blk_rec['tune_s']}s) "
                    f"anon={mem['rss_anon_bytes']/(1<<30):.2f}GiB",
                    flush=True,
                )

        if args.end_layer is not None or len(progress["blocks"]) < n_layers + 1:
            return 0

        if not progress["head"]:
            final_h = torch.load(student_dir / f"hidden-{n_layers - 1}.pt", map_location="cpu", weights_only=True)
            with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_hd:
                w_hn = img_hd.tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
                w_hd = img_hd.q8_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
                w_hu = img_hd.q8_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
                omap_copy = img_hd.omap.copy()
            sel = []
            for idx in split["train"]:
                mixed, _ = hc_mix(final_h[idx].cuda(), w_hn, w_hd, w_hu, None, hc=hc, eps=eps)
                sel.append(mixed[torch.tensor(rows[idx]["positions"], device="cuda") - 1].cpu())
            selected = torch.cat(sel, dim=0)
            head_s = torch.ones(int(cfg["hidden_size"]), device="cuda")
            head_sign = deterministic_signs("head", int(cfg["hidden_size"]))
            metric = gram_to_factors(compute_gram(kernels, selected, head_s, head_sign))
            w_head = reader.tensor("lm_head.weight", "cpu", torch.bfloat16)
            enc_hd = legacy_encoder if legacy_encoder is not None else FastEncoder(library=VITERBI_SO)
            f_hd = legacy_f if legacy_f is not None else pdx_path.open("r+b", buffering=0)
            try:
                encode_matrix_entries(
                    f_hd,
                    matrices["lm_head.weight"],
                    w_head,
                    head_s,
                    head_sign,
                    enc_hd,
                    metric=metric,
                    permutation=omap_copy,
                )
                f_hd.flush()
                os.fsync(f_hd.fileno())
            finally:
                if legacy_f is None:
                    f_hd.close()
                if legacy_encoder is None:
                    enc_hd.close()
            del w_head, final_h, w_hn, w_hd, w_hu, metric, selected, omap_copy
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            drop_cache(pdx_path)
            progress["head"] = True
            atomic_json(journal_path, progress)

        # Measure pre-distillation Stage 4A val KL
        from compiler.distill import sparse_kl

        targets = torch.load(TEACHER_DIR / "labels.pt", map_location="cpu", weights_only=True)
        final_h = torch.load(student_dir / f"hidden-{n_layers - 1}.pt", map_location="cpu", weights_only=True)
        with Pdx2Image(pdx_path, pdxe_path=pdxe_path) as img_val:
            w_hn = img_val.tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
            w_hd = img_val.q8_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
            w_hu = img_val.q8_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
            head_lin = img_val.linear("lm_head.weight")
            kl_tot = 0.0
            flips = 0
            pos_cnt = 0
            for idx in split["validation"]:
                mixed, _ = hc_mix(final_h[idx].cuda(), w_hn, w_hd, w_hu, None, hc=hc, eps=eps)
                sel_h = mixed[torch.tensor(rows[idx]["positions"], device="cuda") - 1]
                logits = head_lin(sel_h)
                t_ids = targets["ids"][idx].cuda()
                t_logp = targets["logp"][idx].cuda()
                t_tail = targets["tail"][idx].cuda()
                kl_tot += float(sparse_kl(logits, t_ids, t_logp, t_tail).sum())
                flips += int((logits.argmax(-1).cpu() != targets["top1"][idx]).sum())
                pos_cnt += len(t_ids)
            del head_lin, w_hn, w_hd, w_hu
        del final_h

        mem = sample_memory("encode_v5")
        st_sha = hashlib.file_digest(pdx_path.open("rb"), "sha256").hexdigest()
        drop_cache(pdx_path)
        rec = {
            "stage4a_sha256": st_sha,
            "file_bytes": pdx_path.stat().st_size,
            "pre_distill_val_kl_nats": kl_tot / pos_cnt,
            "pre_distill_val_flips": flips,
            "pre_distill_val_positions": pos_cnt,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "peak_rss_anon_bytes": mem["peak_observed_rss_anon_bytes"],
            "vm_hwm_bytes": mem["vm_hwm_bytes"],
            "blocks": progress["blocks"],
        }
        atomic_json(RECEIPT, rec)
        print(f"[encode_v5] COMPLETE pre_distill_val_kl={rec['pre_distill_val_kl_nats']:.5f} flips={flips}/{pos_cnt}", flush=True)
        return 0
    finally:
        if legacy_f is not None:
            legacy_f.close()
        if legacy_encoder is not None:
            legacy_encoder.close()
        if legacy_image is not None:
            legacy_image.close()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.verify_layer is not None:
        ledger = json.loads(LEDGER_JSON.read_text())
        pdxe_path = ROOT / "artifacts" / ledger["engram_sidecar"]["path"]
        return verify_layer_subprocess_worker(args.pdx_path, args.student_dir, args.verify_layer, pdxe_path)

    if args.max_layers_per_proc > 0 and not args._inner:
        t0 = time.perf_counter()
        cfg = json.loads((BF16_DIR / "config.json").read_text())["text_config"]
        n_layers = int(cfg["num_hidden_layers"])
        end_bound = min(n_layers + 1, args.end_layer) if args.end_layer is not None else (n_layers + 1)
        journal_path = args.student_dir / "progress.json"
        while True:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "compiler.v5.encode_v5",
                "--_inner",
                "--pdx-path",
                str(args.pdx_path),
                "--student-dir",
                str(args.student_dir),
                "--max-layers-per-proc",
                str(args.max_layers_per_proc),
            ]
            if args.end_layer is not None:
                cmd.extend(["--end-layer", str(args.end_layer)])
            if args.legacy_lifecycle:
                cmd.append("--legacy-lifecycle")
            if args.skip_verify_subproc:
                cmd.append("--skip-verify-subproc")
            rc = subprocess.run(cmd, check=False).returncode
            if rc != 0:
                return rc
            prog = json.loads(journal_path.read_text())
            done_layers = len(prog["blocks"])
            if done_layers >= end_bound and (args.end_layer is not None or prog["head"]):
                if args.end_layer is None and RECEIPT.is_file():
                    rec = json.loads(RECEIPT.read_text())
                    rec["total_wall_s"] = round(time.perf_counter() - t0, 2)
                    atomic_json(RECEIPT, rec)
                return 0
            print(f"[encode_v5] recycling worker at layer={done_layers}/{end_bound}", flush=True)

    return _run_encode_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
