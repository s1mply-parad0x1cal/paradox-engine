"""PDX v2 container I/O, GPU unpacker/Q8 operators, B2_PDXE_Q6 reader, and trainable layer views."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from .mem_guard import ROOT
from .qwen4_ref import (
    apply_interleaved_rope,
    compute_engram_rows,
    hc_combine,
    hc_mix,
    rms_norm,
)

MAGIC = b"PDXIDP1\x00"
HEADER_STRUCT = struct.Struct("<8sIIQQ32s")
DIRECTORY_OFFSET = 4096
DEFAULT_DIR_CAP = 2 * 1024 * 1024 - 4096

NORM = np.float32(1.0 / np.sqrt(128.0))
EVAL_SO = ROOT / "build/v0.5/eval.so"
UNPACK_SO = ROOT / "build/v0.5/unpack.so"
PDXE_SO = ROOT / "build/v0.5/pdxe_gather.so"


def align_up(size: int, alignment: int = 4096) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def trellis_bytes(rows: int, cols: int, rate: int) -> int:
    return (cols // 128) * (rows // 32) * (rate * 128 + 64)


def write_v2_header(f: Any, meta: dict[str, Any]) -> str:
    payload = zlib.compress(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode(), 9)
    cap = int(meta.get("directory_capacity", DEFAULT_DIR_CAP))
    if len(payload) > cap:
        raise ValueError(f"PDX v2 directory overflow: {len(payload)} > {cap}")
    digest = hashlib.sha256(payload).digest()
    f.seek(0)
    f.write(
        HEADER_STRUCT.pack(
            MAGIC,
            2,
            len(payload),
            int(meta["file_bytes"]),
            int(meta["arena_bytes"]),
            digest,
        )
    )
    f.seek(DIRECTORY_OFFSET)
    f.write(payload)
    return digest.hex()


def read_v2_header(f: Any) -> dict[str, Any]:
    f.seek(0)
    magic, version, n, size, arena, digest = HEADER_STRUCT.unpack(f.read(HEADER_STRUCT.size))
    if magic != MAGIC or version != 2 or n <= 0 or size > arena:
        raise ValueError(f"Unsupported PDX v2 header (magic={magic!r}, version={version})")
    if os.fstat(f.fileno()).st_size != size:
        raise ValueError(f"Wrong PDX v2 file length: actual={os.fstat(f.fileno()).st_size} expected={size}")
    f.seek(DIRECTORY_OFFSET)
    directory = f.read(n)
    if hashlib.sha256(directory).digest() != digest:
        raise ValueError("Invalid PDX v2 directory SHA-256")
    meta = json.loads(zlib.decompress(directory))
    cap = int(meta["directory_capacity"])
    if meta.get("pdx_format_version") != 2 or n > cap:
        raise ValueError("Invalid PDX v2 metadata")
    return meta


def _gdn_chunk_batched(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_cnt, c_len, nv, kd = q.shape
    state = state0
    outs = []
    for t in range(c_len):
        state = state * decay[:, t].view(b_cnt, nv, 1, 1)
        kt = k[:, t].unsqueeze(-1)
        kv_mem = (state * kt).sum(dim=2)
        delta = (v[:, t] - kv_mem) * beta[:, t].view(b_cnt, nv, 1)
        state = state + kt * delta.unsqueeze(2)
        outs.append((state * q[:, t].unsqueeze(-1)).sum(dim=2))
    return torch.stack(outs, dim=1), state


def _gdn_scan_batched(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    chunk: int = 64,
) -> torch.Tensor:
    b_cnt, t_max, nv, kd = q.shape
    vd = v.shape[-1]
    if not torch.is_grad_enabled():
        state = torch.zeros((b_cnt, nv, kd, vd), dtype=torch.float32, device=q.device)
        chunks = []
        for t0 in range(0, t_max, chunk):
            t1 = min(t_max, t0 + chunk)
            y, state = _gdn_chunk_batched(q[:, t0:t1], k[:, t0:t1], v[:, t0:t1], decay[:, t0:t1], beta[:, t0:t1], state)
            chunks.append(y)
        return torch.cat(chunks, dim=1)
    state = torch.zeros((b_cnt, nv, kd, vd), dtype=torch.float32, device=q.device)
    chunks = []
    for t0 in range(0, t_max, chunk):
        t1 = min(t_max, t0 + chunk)
        y, state = checkpoint(
            _gdn_chunk_batched,
            q[:, t0:t1],
            k[:, t0:t1],
            v[:, t0:t1],
            decay[:, t0:t1],
            beta[:, t0:t1],
            state,
            use_reentrant=False,
        )
        chunks.append(y)
    return torch.cat(chunks, dim=1)


def fwht(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    for i in range(7):
        step = 1 << i
        z = x.reshape(*orig[:-1], 128 // (2 * step), 2, step)
        a, b = z.unbind(-2)
        x = torch.stack((a + b, a - b), dim=-2)
    return x.reshape(orig)


def _pread_exact(fd: int, offset: int, nbytes: int) -> bytes:
    chunks: list[bytes] = []
    pos = int(offset)
    rem = int(nbytes)
    while rem > 0:
        chunk = os.pread(fd, rem, pos)
        if not chunk:
            raise EOFError(f"Short pread at offset={pos}, remaining={rem}")
        chunks.append(chunk)
        got = len(chunk)
        pos += got
        rem -= got
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def pread_array(fd_or_path: int | Path, offset: int, dtype: str | np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    dt = np.dtype(dtype)
    count = 1
    for dim in shape:
        count *= int(dim)
    nbytes = count * dt.itemsize
    if isinstance(fd_or_path, int):
        buf = _pread_exact(fd_or_path, offset, nbytes)
    else:
        fd = os.open(fd_or_path, os.O_RDONLY)
        try:
            buf = _pread_exact(fd, offset, nbytes)
        finally:
            os.close(fd)
    return np.frombuffer(buf, dtype=dt).reshape(shape).copy()


class EvalKernels:
    """Stateless wrapper holding explicit ctypes ABIs for eval.so and unpack.so."""

    def __init__(self) -> None:
        ev = ctypes.CDLL(str(EVAL_SO))
        self.reduce = ev.pdx_eval_sum
        self.reduce.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.reduce.restype = ctypes.c_int

        self.quantize = ev.pdx_eval_q8
        self.quantize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.quantize.restype = ctypes.c_int

        up = ctypes.CDLL(str(UNPACK_SO))
        self.unpack = up.pdx_train_unpack
        self.unpack.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.unpack.restype = ctypes.c_int


def entry_arrays(fd_or_path: int | Path, e: dict[str, Any], eid: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if e["kind"] == "expert_bank":
        _, n, k = e["shape"]
        r = int(e["rate"])
        shape = (k // 128, n // 32)
        base = int(e["offset"]) + eid * int(e["expert_stride_bytes"])
        sc_off = base + int(e["expert_scale_offset"])
    else:
        n, k = e["shape"]
        r = int(e["rate"])
        shape = (k // 128, n // 32)
        base = int(e["offset"])
        sc_off = int(e["scale_offset"])
    words = pread_array(fd_or_path, base, "<u4", (*shape, r, 32))
    scales = pread_array(fd_or_path, sc_off, "<f2", (*shape, 32))
    return words, scales


def prologue_v2(image: "EvalKernels | Pdx2Image", x: torch.Tensor, diagonal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run HIP FWHT-128 + Q8 quantization on [T, K] in bounded chunks."""
    x_flat = x.reshape(-1, x.shape[-1]).float().contiguous()
    diag_c = diagonal.float().contiguous()
    t, k = x_flat.shape
    blocks = k // 128
    if t == 0:
        return (
            torch.empty((blocks, 0, 128), dtype=torch.int8, device=x.device),
            torch.empty((0, blocks), dtype=torch.float32, device=x.device),
        )
    cur_stream = torch.cuda.current_stream()
    if t <= 16384:
        packed = torch.empty((blocks, t, 32), dtype=torch.int32, device=x.device)
        dx = torch.empty((t, blocks), dtype=torch.float32, device=x.device)
        rc = image.quantize(
            x_flat.data_ptr(),
            diag_c.data_ptr(),
            packed.data_ptr(),
            dx.data_ptr(),
            blocks,
            t,
            cur_stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"HIP Q8 prologue failed with rc={rc}")
        cur_stream.synchronize()
        return packed.view(torch.int8), dx

    q_chunks = []
    dx_chunks = []
    for xs in x_flat.split(16384):
        xs_c = xs.contiguous()
        n = xs_c.shape[0]
        packed = torch.empty((blocks, n, 32), dtype=torch.int32, device=x.device)
        dx_c = torch.empty((n, blocks), dtype=torch.float32, device=x.device)
        rc = image.quantize(
            xs_c.data_ptr(),
            diag_c.data_ptr(),
            packed.data_ptr(),
            dx_c.data_ptr(),
            blocks,
            n,
            cur_stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"HIP Q8 prologue failed with rc={rc}")
        cur_stream.synchronize()
        q_chunks.append(packed.view(torch.int8))
        dx_chunks.append(dx_c)
    return torch.cat(q_chunks, dim=1), torch.cat(dx_chunks, dim=0)


class _QuantizedProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, master: torch.Tensor, codes: torch.Tensor, diagonal: torch.Tensor, image: "Pdx2Image") -> torch.Tensor:
        full = x.reshape(-1, x.shape[-1])
        q, dx = prologue_v2(image, full, diagonal)
        scales = master.half().contiguous()
        blocks, _, rows = codes.shape
        out = torch.empty((len(full), rows), dtype=torch.float32, device=x.device)
        cur_stream = torch.cuda.current_stream()
        for start in range(0, len(full), 256):
            sl = slice(start, start + 256)
            dot_c = torch.bmm(q[:, sl].float(), codes).contiguous()
            dx_c = dx[sl].contiguous()
            out_c = out[sl]
            rc = image.reduce(
                dot_c.data_ptr(),
                scales.data_ptr(),
                dx_c.data_ptr(),
                out_c.data_ptr(),
                blocks,
                dot_c.shape[1],
                rows,
                cur_stream.cuda_stream,
            )
            if rc:
                raise RuntimeError(f"HIP epilogue failed ({rc})")
            cur_stream.synchronize()
        ctx.save_for_backward(q, dx, scales, codes, diagonal)
        return out.to(x.dtype).reshape(*x.shape[:-1], rows)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):
        q, dx, scales, codes, diagonal = ctx.saved_tensors
        rows = codes.shape[2]
        gy = grad.reshape(-1, rows).float()
        scale_grad = torch.zeros_like(scales, dtype=torch.float32)
        for start in range(0, len(gy), 256):
            sl = slice(start, start + 256)
            dot = torch.bmm(q[:, sl].float(), codes)
            dot.mul_(gy[sl][None, :, :]).mul_(dx[sl].T[:, :, None])
            scale_grad += dot.sum(1)
        gx = None
        if ctx.needs_input_grad[0]:
            dense = (codes * scales.float()[:, None, :]).reshape(-1, rows)
            grot = (gy @ dense.T).reshape(len(gy), -1, 128)
            gx = (fwht(grot).reshape(len(gy), -1) * diagonal).to(grad.dtype).reshape(*grad.shape[:-1], -1)
        return gx, scale_grad, None, None, None


class _QuantizedExpertGroup(torch.autograd.Function):
    """Exact Q8-act x trellis-code forward/STE-backward across all active experts in one layer."""

    @staticmethod
    def forward(
        ctx: Any,
        x_sorted: torch.Tensor,
        master_scales: torch.Tensor,  # [256, blocks, N] fp32
        codes_i8: torch.Tensor,  # [256, blocks, 128, N] int8
        counts: list[int],
        diagonal: torch.Tensor,
        image: "Pdx2Image",
    ) -> torch.Tensor:
        q_all, dx_all = prologue_v2(image, x_sorted, diagonal)
        scales_h = master_scales.half().contiguous()
        _, blocks, _, n_out = codes_i8.shape
        out = torch.empty((len(x_sorted), n_out), dtype=x_sorted.dtype, device=x_sorted.device)
        cur_stream = torch.cuda.current_stream()
        off = 0
        for eid, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sl = slice(off, off + cnt)
            dot_c = torch.bmm(q_all[:, sl].float(), codes_i8[eid].float()).contiguous()
            sc_e = scales_h[eid].contiguous()
            dx_e = dx_all[sl].contiguous()
            out_e = torch.empty((cnt, n_out), dtype=torch.float32, device=x_sorted.device)
            rc = image.reduce(dot_c.data_ptr(), sc_e.data_ptr(), dx_e.data_ptr(), out_e.data_ptr(), blocks, cnt, n_out, cur_stream.cuda_stream)
            if rc:
                raise RuntimeError(f"HIP expert reduce failed ({rc})")
            cur_stream.synchronize()
            out[sl] = out_e.to(x_sorted.dtype)
            off += cnt
        ctx.counts = counts
        ctx.save_for_backward(q_all, dx_all, scales_h, codes_i8, diagonal)
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):
        q_all, dx_all, scales_h, codes_i8, diagonal = ctx.saved_tensors
        counts = ctx.counts
        n_out = codes_i8.shape[3]
        gy = grad.reshape(-1, n_out).float()
        scale_grad = torch.zeros_like(scales_h, dtype=torch.float32)
        need_x = ctx.needs_input_grad[0]
        grot_all = torch.empty((len(gy), diagonal.numel()), dtype=torch.float32, device=grad.device) if need_x else None
        off = 0
        for eid, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sl = slice(off, off + cnt)
            q_e = q_all[:, sl].float()
            w_e = codes_i8[eid].float()
            dot = torch.bmm(q_e, w_e)
            gy_e = gy[sl]
            dot.mul_(gy_e[None, :, :]).mul_(dx_all[sl].T[:, :, None])
            scale_grad[eid] = dot.sum(1)
            if need_x:
                dense = (w_e * scales_h[eid].float()[:, None, :]).reshape(-1, n_out)
                grot_all[sl] = gy_e @ dense.T
            off += cnt
        gx = None
        if need_x:
            k_dim = diagonal.numel()
            gx = torch.empty((len(gy), k_dim), dtype=grad.dtype, device=grad.device)
            for s0 in range(0, len(gy), 4096):
                s1 = min(len(gy), s0 + 4096)
                gx[s0:s1] = (fwht(grot_all[s0:s1].reshape(s1 - s0, -1, 128)).reshape(s1 - s0, k_dim) * diagonal).to(grad.dtype)
            del grot_all
        return gx, scale_grad, None, None, None, None


class Pdx2Linear(nn.Module):
    def __init__(self, image: "Pdx2Image", sections: list[dict[str, Any]], unpack_on_gpu: bool = True) -> None:
        super().__init__()
        self.image = image
        sections = sorted(sections, key=lambda e: e["row_start"])
        self.sections = sections
        self.diag = image.transform(sections[0]["group"])
        self.n = sum(e["shape"][0] for e in sections)
        self.k = len(self.diag)
        self.head = sections[0]["matrix"] == "lm_head.weight"
        if self.head:
            self.order = torch.from_numpy(np.argsort(image.omap).copy()).cuda()
        self.parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        blocks = self.k // 128
        src: int | Path = image._fd if image._fd >= 0 else image.path
        for e in sections:
            words, scales = entry_arrays(src, e)
            rate = int(e["rate"])
            for row in range(0, e["shape"][0], 4096):
                end = min(row + 4096, e["shape"][0])
                lo, hi = row // 32, end // 32
                w_codes = image.unpack_tiles(words[:, lo:hi], rate).reshape(blocks, end - row, 128)
                mat = w_codes.transpose(1, 2).float().contiguous()
                sc = torch.from_numpy(scales[:, lo:hi].reshape(blocks, end - row).copy()).cuda()
                self.parts.append((mat, sc))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = x.reshape(-1, self.k)
        result = []
        cur_stream = torch.cuda.current_stream()
        for chunk in full.split(256):
            q, dx = prologue_v2(self.image, chunk, self.diag)
            dx_c = dx.contiguous()
            qf = q.float()
            cols = []
            for mat, sc in self.parts:
                dot_c = torch.bmm(qf, mat).contiguous()
                sc_c = sc.contiguous()
                kb, t, n = dot_c.shape
                out = torch.empty((t, n), dtype=torch.float32, device=x.device)
                rc = self.image.reduce(dot_c.data_ptr(), sc_c.data_ptr(), dx_c.data_ptr(), out.data_ptr(), kb, t, n, cur_stream.cuda_stream)
                if rc:
                    raise RuntimeError(f"HIP reduce failed ({rc})")
                cur_stream.synchronize()
                cols.append(out)
            val = torch.cat(cols, 1) if len(cols) > 1 else cols[0]
            result.append(val[:, self.order] if self.head else val.to(x.dtype))
        return torch.cat(result, 0).reshape(*x.shape[:-1], self.n)


class TrainPdx2Linear(nn.Module):
    def __init__(self, linear: Pdx2Linear) -> None:
        super().__init__()
        self.linear = linear
        self.ratios = nn.ParameterList(nn.Parameter(torch.ones_like(s, dtype=torch.float32)) for _, s in linear.parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [
            _QuantizedProduct.apply(x, ratio * s.float(), codes, self.linear.diag, self.linear.image)
            for ratio, (codes, s) in zip(self.ratios, self.linear.parts, strict=True)
        ]
        return torch.cat(parts, -1) if len(parts) > 1 else parts[0]


class Pdx2ExpertBank(nn.Module):
    def __init__(self, image: "Pdx2Image", entry: dict[str, Any]) -> None:
        super().__init__()
        self.image = image
        self.entry = entry
        _, self.n, self.k = entry["shape"]
        self.blocks = self.k // 128
        self.rate = int(entry["rate"])
        self.diag = image.transform(entry["group"])

        stride = int(entry["expert_stride_bytes"])
        sc_off = int(entry["expert_scale_offset"])
        src: int | Path = image._fd if image._fd >= 0 else image.path
        raw = pread_array(src, int(entry["offset"]), "u1", (256, stride))
        raw_gpu = torch.from_numpy(raw).cuda()
        tiles_per_exp = self.blocks * (self.n // 32)
        codes_i8 = torch.empty((256, self.blocks, 128, self.n), dtype=torch.int8, device="cuda")
        scales_f16 = torch.empty((256, self.blocks, self.n), dtype=torch.float16, device="cuda")
        cur_stream = torch.cuda.current_stream()
        tmp_out = torch.empty((tiles_per_exp, 32, 128), dtype=torch.int8, device="cuda")
        for eid in range(256):
            raw_e = raw_gpu[eid].contiguous()
            rc = image.unpack(self.rate, tiles_per_exp, raw_e.data_ptr(), tmp_out.data_ptr(), cur_stream.cuda_stream)
            if rc:
                raise RuntimeError(f"Expert bank unpack failed at eid={eid}: {rc}")
            cur_stream.synchronize()
            codes_i8[eid] = tmp_out.reshape(self.blocks, self.n, 128).transpose(1, 2).contiguous()
            sc_bytes = raw_e[sc_off : sc_off + self.blocks * self.n * 2].view(torch.float16)
            scales_f16[eid] = sc_bytes.reshape(self.blocks, self.n)
        cur_stream.synchronize()
        del tmp_out, raw_gpu
        self.codes_i8 = codes_i8
        self.base_scales = scales_f16

    def forward_grouped(self, x_sorted: torch.Tensor, counts: list[int]) -> torch.Tensor:
        q_all, dx_all = prologue_v2(self.image, x_sorted, self.diag)
        out = torch.empty((len(x_sorted), self.n), dtype=x_sorted.dtype, device=x_sorted.device)
        cur_stream = torch.cuda.current_stream()
        off = 0
        for eid, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sl = slice(off, off + cnt)
            dot_c = torch.bmm(q_all[:, sl].float(), self.codes_i8[eid].float()).contiguous()
            sc_e = self.base_scales[eid].contiguous()
            dx_e = dx_all[sl].contiguous()
            out_e = torch.empty((cnt, self.n), dtype=torch.float32, device=x_sorted.device)
            rc = self.image.reduce(
                dot_c.data_ptr(),
                sc_e.data_ptr(),
                dx_e.data_ptr(),
                out_e.data_ptr(),
                self.blocks,
                cnt,
                self.n,
                cur_stream.cuda_stream,
            )
            if rc:
                raise RuntimeError(f"HIP expert reduce failed ({rc})")
            cur_stream.synchronize()
            out[sl] = out_e.to(x_sorted.dtype)
            off += cnt
        return out


class TrainPdx2ExpertBank(nn.Module):
    def __init__(self, bank: Pdx2ExpertBank) -> None:
        super().__init__()
        self.bank = bank
        self.ratios = nn.Parameter(torch.ones_like(bank.base_scales, dtype=torch.float32))

    def forward_grouped(self, x_sorted: torch.Tensor, counts: list[int]) -> torch.Tensor:
        return _QuantizedExpertGroup.apply(
            x_sorted,
            self.ratios * self.bank.base_scales.float(),
            self.bank.codes_i8,
            counts,
            self.bank.diag,
            self.bank.image,
        )


class Pdx2Block(nn.Module):
    """Differentiable/inference Qwen4 decoder layer (or MTP layer) backed by a .pdx v2 image."""

    def __init__(self, image: "Pdx2Image", cfg: dict[str, Any], layer_idx: int, mtp: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.mtp = mtp
        prefix = "mtp.layers.0." if mtp else f"model.language_model.layers.{layer_idx}."
        self.is_qsa = mtp or (cfg["layer_types"][layer_idx] != "linear_attention")
        self.has_ple = (not mtp) and (layer_idx == 1)

        # Register trainable BF16 norms (with exact +1 vs plain semantics at forward time) and fixed Q8/BF16 spine tensors
        self.bf16_params: dict[str, torch.Tensor] = {}
        self.norms = nn.ModuleDict()
        self.linears = nn.ModuleDict()

        # Find all entries belonging to this layer prefix
        layer_entries = [e for e in image.meta["entries"] if e["name"].startswith(prefix)]
        for e in layer_entries:
            sub = e["name"][len(prefix) :]
            if e["kind"] == "BF16":
                t = image.tensor(e["name"])
                if "norm" in sub:
                    holder = nn.Module()
                    holder.weight = nn.Parameter(t, requires_grad=False)
                    self.norms[sub.replace(".", "__")] = holder
                else:
                    self.bf16_params[sub] = t
            elif e["kind"] == "Q8_0":
                self.bf16_params[sub] = image.q8_tensor(e["name"])
            elif e["kind"] == "quant":
                self.linears[sub.replace(".", "__")] = image.linear(e["name"])
            elif e["kind"] == "expert_bank":
                self.linears[sub.replace(".", "__")] = Pdx2ExpertBank(image, e)

        if mtp:
            for extra in (
                "mtp.fc_embedding.weight",
                "mtp.fc_hidden.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.hyper_connection_mixer.hc_norm.weight",
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            ):
                e = image.entries[extra]
                if e["kind"] == "BF16":
                    holder = nn.Module()
                    holder.weight = nn.Parameter(image.tensor(extra), requires_grad=False)
                    self.norms[extra.replace(".", "__")] = holder
                elif e["kind"] == "Q8_0":
                    self.bf16_params[extra] = image.q8_tensor(extra)
                elif e["kind"] == "quant":
                    self.linears[extra.replace(".", "__")] = image.linear(extra)

    def norm_w(self, sub: str) -> torch.Tensor:
        return self.norms[sub.replace(".", "__")].weight

    def lin(self, sub: str) -> nn.Module:
        return self.linears[sub.replace(".", "__")]

    def _run_hc_mix(self, res_hc: torch.Tensor, base: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        hc = int(self.cfg["hc_count"])
        eps = float(self.cfg["rms_norm_eps"])
        inj_key = base + ".block_inject_weight.weight"
        return hc_mix(
            res_hc,
            self.norm_w(base + ".hc_norm.weight"),
            self.bf16_params[base + ".input_mix_weight_down.weight"],
            self.bf16_params[base + ".input_mix_weight_up.weight"],
            self.bf16_params.get(inj_key),
            hc=hc,
            eps=eps,
        )

    def _run_ple(self, emb_rows: torch.Tensor, res_hc: torch.Tensor) -> torch.Tensor:
        T, hc, D = res_hc.shape
        eps = float(self.cfg["rms_norm_eps"])
        ngram_size = int(self.cfg["ngram_size"])
        kern = int(self.cfg["ple_conv_kernel_size"])
        emb_flat = emb_rows.reshape(T, -1).to(res_hc.dtype)
        key = self.lin("ple.key_proj.weight")(emb_flat).view(T, hc, D)
        key = rms_norm(key, self.norm_w("ple.norm_key.weight").view(hc, D), eps=eps, zero_centered=True)
        query = rms_norm(res_hc, self.norm_w("ple.norm_query.weight").view(hc, D), eps=eps, zero_centered=True)
        s = (key.float() * query.float()).sum(dim=-1) / np.sqrt(float(D))
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6))).unsqueeze(-1)
        val = self.lin("ple.value_proj.weight")(emb_flat).float().unsqueeze(1)
        gated = val * gate
        normed = rms_norm(gated, self.norm_w("ple.norm_conv.weight").view(hc, D), eps=eps, zero_centered=True).reshape(T, hc * D)
        conv_w = self.bf16_params["ple.conv1d.weight"].float().reshape(hc * D, kern)
        x_pad = F.pad(normed.float(), (0, 0, (kern - 1) * ngram_size, 0))
        conv_acc = torch.zeros((T, hc * D), dtype=torch.float32, device=res_hc.device)
        for k_tap in range(kern):
            off = k_tap * ngram_size
            conv_acc = conv_acc + x_pad[off : off + T] * conv_w[:, k_tap]
        conv_out = F.silu(conv_acc).view(T, hc, D)
        return (res_hc.float() + gated + conv_out).to(res_hc.dtype)

    def _run_gdn(self, x: torch.Tensor) -> torch.Tensor:
        from .qwen4_ref import _gdn_scan

        T, _ = x.shape
        eps = float(self.cfg["rms_norm_eps"])
        nk = int(self.cfg["linear_num_key_heads"])
        nv = int(self.cfg["linear_num_value_heads"])
        kd = int(self.cfg["linear_key_head_dim"])
        vd = int(self.cfg["linear_value_head_dim"])
        k_dim = nk * kd
        v_dim = nv * vd
        kern = int(self.cfg["linear_conv_kernel_dim"])
        v_per_k = nv // nk

        qkv = self.lin("linear_attn.in_proj_qkv.weight")(x)
        z = self.lin("linear_attn.in_proj_z.weight")(x)
        a = F.linear(x, self.bf16_params["linear_attn.in_proj_a.weight"]).float()
        b = F.linear(x, self.bf16_params["linear_attn.in_proj_b.weight"]).float()

        conv_w = self.bf16_params["linear_attn.conv1d.weight"].float().reshape(-1, kern)
        x_pad = F.pad(qkv.float(), (0, 0, kern - 1, 0))
        conv_acc = torch.zeros_like(qkv, dtype=torch.float32)
        for k_tap in range(kern):
            conv_acc = conv_acc + x_pad[k_tap : k_tap + T] * conv_w[:, k_tap]
        conv_out = F.silu(conv_acc)

        q = conv_out[:, :k_dim].view(T, nk, kd)
        k = conv_out[:, k_dim : 2 * k_dim].view(T, nk, kd)
        v = conv_out[:, 2 * k_dim :].view(T, nv, vd)
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps) * (1.0 / np.sqrt(float(kd)))
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
        q = q.repeat_interleave(v_per_k, dim=1)
        k = k.repeat_interleave(v_per_k, dim=1)

        beta = torch.sigmoid(b)
        g = -torch.exp(self.bf16_params["linear_attn.A_log"].float()) * F.softplus(a + self.bf16_params["linear_attn.dt_bias"].float())
        outs = _gdn_scan_batched(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), torch.exp(g).unsqueeze(0), beta.unsqueeze(0))[0]
        norm_w = self.norm_w("linear_attn.norm.weight").float()
        inv_rms = torch.rsqrt(outs.pow(2).mean(dim=-1, keepdim=True) + eps)
        gated = (outs * inv_rms * norm_w) * torch.sigmoid(z.float().view(T, nv, vd))
        return self.lin("linear_attn.out_proj.weight")(gated.reshape(T, v_dim).to(x.dtype))

    def _run_qsa(self, x: torch.Tensor) -> torch.Tensor:
        T, _ = x.shape
        eps = float(self.cfg["rms_norm_eps"])
        nq = int(self.cfg["num_attention_heads"])
        nkv = int(self.cfg["num_key_value_heads"])
        hd = int(self.cfg["head_dim"])
        rot_dim = int(round(hd * float(self.cfg["partial_rotary_factor"])))
        theta = float(self.cfg["rope_parameters"]["rope_theta"])
        idx_nq = int(self.cfg["indexer_n_heads"])
        idx_hd = int(self.cfg["indexer_head_dim"])
        kpool = int(self.cfg["indexer_compress_ratio"])
        budget_tok = int(self.cfg["indexer_budget"])
        top_pools_cap = budget_tok // kpool
        pos = torch.arange(T, device=x.device, dtype=torch.int64)

        k_pool_scores: torch.Tensor | None = None
        if T > budget_tok + kpool - 1:
            qk_idx = F.linear(x, self.bf16_params["self_attn.indexer.index_qk_proj.weight"])
            n_idx_q = idx_nq * idx_hd
            q_idx = rms_norm(qk_idx[:, :n_idx_q].view(T, idx_nq, idx_hd), self.norm_w("self_attn.indexer.q_layernorm.weight"), eps=eps, zero_centered=True)
            q_idx = apply_interleaved_rope(q_idx, pos, rotary_dim=rot_dim, theta=theta).float()
            n_pool = T // kpool
            if n_pool > 0:
                k_blk = qk_idx[:, n_idx_q:].view(T, idx_hd)[: n_pool * kpool].float().view(n_pool, kpool, idx_hd).mean(dim=1)
                k_blk = rms_norm(k_blk, self.norm_w("self_attn.indexer.k_layernorm.weight"), eps=eps, zero_centered=True)
                pool_pos = torch.arange(0, n_pool * kpool, kpool, device=x.device, dtype=torch.int64)
                k_pool = apply_interleaved_rope(k_blk.unsqueeze(1), pool_pos, rotary_dim=rot_dim, theta=theta).squeeze(1).float()
                k_pool_scores = F.relu(torch.einsum("thd,pd->thp", q_idx, k_pool)).sum(dim=1) * (1.0 / np.sqrt(float(idx_hd)))

        q_full = self.lin("self_attn.q_proj.weight")(x).view(T, nq, 2, hd)
        q = q_full[:, :, 0, :]
        gate = q_full[:, :, 1, :].reshape(T, nq * hd)
        k = self.lin("self_attn.k_proj.weight")(x).view(T, nkv, hd)
        v = self.lin("self_attn.v_proj.weight")(x).view(T, nkv, hd)
        q = apply_interleaved_rope(rms_norm(q, self.norm_w("self_attn.q_norm.weight"), eps=eps, zero_centered=True), pos, rotary_dim=rot_dim, theta=theta).float()
        k = apply_interleaved_rope(rms_norm(k, self.norm_w("self_attn.k_norm.weight"), eps=eps, zero_centered=True), pos, rotary_dim=rot_dim, theta=theta).float()
        g = nq // nkv
        k_exp = k.repeat_interleave(g, dim=1)
        v_exp = v.float().repeat_interleave(g, dim=1)
        attn_scores = torch.einsum("thd,shd->hts", q, k_exp) * (1.0 / np.sqrt(float(hd)))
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
        return self.lin("self_attn.o_proj.weight")(ctx.to(x.dtype))

    def _run_moe(self, x: torch.Tensor) -> torch.Tensor:
        T, _ = x.shape
        topk = int(self.cfg["num_experts_per_tok"])
        router_logits = F.linear(x.float(), self.bf16_params["mlp.gate.weight"].float())
        weights, indices = torch.topk(F.softmax(router_logits, dim=-1), k=topk, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        flat_e = indices.reshape(-1)
        flat_w = weights.reshape(-1, 1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        tok_idx = torch.div(order, topk, rounding_mode="floor")
        rw_sorted = flat_w[order]
        counts = torch.bincount(sorted_e, minlength=256).cpu().tolist()
        x_sorted = x.index_select(0, tok_idx)

        gu = self.lin("mlp.experts.gate_up_proj").forward_grouped(x_sorted, counts)
        inter = gu.shape[-1] // 2
        act = (F.silu(gu[:, :inter].float()) * gu[:, inter:].float()).to(x.dtype)
        dn = self.lin("mlp.experts.down_proj").forward_grouped(act, counts).float() * rw_sorted
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(len(order), device=order.device, dtype=order.dtype)
        moe_out = dn.index_select(0, inv_order).view(T, topk, -1).sum(dim=1)

        sh_g = self.lin("mlp.shared_expert.gate_proj.weight")(x).float()
        sh_u = self.lin("mlp.shared_expert.up_proj.weight")(x).float()
        sh_act = (F.silu(sh_g) * sh_u).to(x.dtype)
        sh_out = self.lin("mlp.shared_expert.down_proj.weight")(sh_act).float()
        sh_gate = torch.sigmoid(F.linear(x.float(), self.bf16_params["mlp.shared_expert_gate.weight"].float()))
        return (moe_out + sh_out * sh_gate).to(x.dtype)

    def _run_gdn_batched(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        lens = [int(x.shape[0]) for x in xs]
        cat_x = torch.cat(xs, dim=0)
        eps = float(self.cfg["rms_norm_eps"])
        nk = int(self.cfg["linear_num_key_heads"])
        nv = int(self.cfg["linear_num_value_heads"])
        kd = int(self.cfg["linear_key_head_dim"])
        vd = int(self.cfg["linear_value_head_dim"])
        k_dim, v_dim = nk * kd, nv * vd
        kern = int(self.cfg["linear_conv_kernel_dim"])
        v_per_k = nv // nk

        qkv_cat = self.lin("linear_attn.in_proj_qkv.weight")(cat_x)
        z_cat = self.lin("linear_attn.in_proj_z.weight")(cat_x)
        a_cat = F.linear(cat_x, self.bf16_params["linear_attn.in_proj_a.weight"]).float()
        b_cat = F.linear(cat_x, self.bf16_params["linear_attn.in_proj_b.weight"]).float()

        cw = self.bf16_params["linear_attn.conv1d.weight"].float().reshape(-1, kern)
        a_log = self.bf16_params["linear_attn.A_log"].float()
        dt_bias = self.bf16_params["linear_attn.dt_bias"].float()

        b_cnt = len(xs)
        t_max = max(lens)
        q_pad = torch.zeros((b_cnt, t_max, nv, kd), dtype=torch.float32, device=cat_x.device)
        k_pad = torch.zeros((b_cnt, t_max, nv, kd), dtype=torch.float32, device=cat_x.device)
        v_pad = torch.zeros((b_cnt, t_max, nv, vd), dtype=torch.float32, device=cat_x.device)
        dec_pad = torch.ones((b_cnt, t_max, nv), dtype=torch.float32, device=cat_x.device)
        beta_pad = torch.zeros((b_cnt, t_max, nv), dtype=torch.float32, device=cat_x.device)

        off = 0
        for bi, T in enumerate(lens):
            qkv = qkv_cat[off : off + T]
            xp = F.pad(qkv.float(), (0, 0, kern - 1, 0))
            ca = xp[:T] * cw[:, 0]
            for kt in range(1, kern):
                ca = ca + xp[kt : kt + T] * cw[:, kt]
            co = F.silu(ca)
            qb = co[:, :k_dim].view(T, nk, kd)
            kb = co[:, k_dim : 2 * k_dim].view(T, nk, kd)
            vb = co[:, 2 * k_dim :].view(T, nv, vd)
            qb = (qb * torch.rsqrt(qb.pow(2).sum(-1, keepdim=True) + eps) * (1.0 / np.sqrt(float(kd)))).repeat_interleave(v_per_k, dim=1)
            kb = (kb * torch.rsqrt(kb.pow(2).sum(-1, keepdim=True) + eps)).repeat_interleave(v_per_k, dim=1)
            q_pad[bi, :T] = qb
            k_pad[bi, :T] = kb
            v_pad[bi, :T] = vb
            dec_pad[bi, :T] = torch.exp(-torch.exp(a_log) * F.softplus(a_cat[off : off + T] + dt_bias))
            beta_pad[bi, :T] = torch.sigmoid(b_cat[off : off + T])
            off += T

        outs_pad = _gdn_scan_batched(q_pad, k_pad, v_pad, dec_pad, beta_pad)

        outs_cat = torch.cat([outs_pad[bi, :T] for bi, T in enumerate(lens)], dim=0)
        norm_w = self.norm_w("linear_attn.norm.weight").float()
        inv_rms = torch.rsqrt(outs_cat.pow(2).mean(dim=-1, keepdim=True) + eps)
        gated = (outs_cat * inv_rms * norm_w) * torch.sigmoid(z_cat.float().view(-1, nv, vd))
        out_cat = self.lin("linear_attn.out_proj.weight")(gated.reshape(-1, v_dim).to(cat_x.dtype))
        return list(torch.split(out_cat, lens, dim=0))

    def forward(self, res_hc: torch.Tensor, ple_emb: torch.Tensor | None = None, next_tok_emb: torch.Tensor | None = None) -> torch.Tensor:
        if self.mtp:
            assert next_tok_emb is not None
            hc = int(self.cfg["hc_count"])
            D = int(self.cfg["hidden_size"])
            eps = float(self.cfg["rms_norm_eps"])
            h_norm = rms_norm(res_hc, self.norm_w("mtp.pre_fc_norm_hidden.weight").view(hc, D), eps=eps, zero_centered=True)
            e_norm = rms_norm(next_tok_emb, self.norm_w("mtp.pre_fc_norm_embedding.weight"), eps=eps, zero_centered=True)
            res_hc = self.lin("mtp.fc_embedding.weight")(e_norm).unsqueeze(1) + self.lin("mtp.fc_hidden.weight")(h_norm)

        if self.has_ple:
            assert ple_emb is not None
            res_hc = self._run_ple(ple_emb, res_hc)

        attn_mixed, attn_inj = self._run_hc_mix(res_hc, "attn_hyper_connection")
        attn_out = self._run_qsa(attn_mixed) if self.is_qsa else self._run_gdn(attn_mixed)
        res_hc = hc_combine(res_hc, attn_out, attn_inj)

        ffn_mixed, ffn_inj = self._run_hc_mix(res_hc, "mlp_hyper_connection")
        ffn_out = self._run_moe(ffn_mixed)
        return hc_combine(res_hc, ffn_out, ffn_inj)

    def forward_batch(
        self,
        res_list: list[torch.Tensor],
        ple_list: list[torch.Tensor] | None = None,
        next_emb_list: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        lens = [int(r.shape[0]) for r in res_list]
        if self.mtp:
            assert next_emb_list is not None
            hc = int(self.cfg["hc_count"])
            D = int(self.cfg["hidden_size"])
            eps = float(self.cfg["rms_norm_eps"])
            cat_r = torch.cat(res_list, dim=0)
            cat_e = torch.cat(next_emb_list, dim=0)
            h_norm = rms_norm(cat_r, self.norm_w("mtp.pre_fc_norm_hidden.weight").view(hc, D), eps=eps, zero_centered=True)
            e_norm = rms_norm(cat_e, self.norm_w("mtp.pre_fc_norm_embedding.weight"), eps=eps, zero_centered=True)
            cat_rh = self.lin("mtp.fc_embedding.weight")(e_norm).unsqueeze(1) + self.lin("mtp.fc_hidden.weight")(h_norm)
        elif self.has_ple:
            assert ple_list is not None
            cat_rh = torch.cat([self._run_ple(pe, rh) for pe, rh in zip(ple_list, res_list, strict=True)], dim=0)
        else:
            cat_rh = torch.cat(res_list, dim=0)

        attn_mixed, attn_inj = self._run_hc_mix(cat_rh, "attn_hyper_connection")
        am_seqs = list(torch.split(attn_mixed, lens, dim=0))
        if self.is_qsa:
            cat_ao = torch.cat([self._run_qsa(am) for am in am_seqs], dim=0)
        else:
            cat_ao = torch.cat(self._run_gdn_batched(am_seqs), dim=0)
        res_hc = hc_combine(cat_rh, cat_ao, attn_inj)

        ffn_mixed, ffn_inj = self._run_hc_mix(res_hc, "mlp_hyper_connection")
        ffn_out = self._run_moe(ffn_mixed)
        out_cat = hc_combine(res_hc, ffn_out, ffn_inj)
        return list(torch.split(out_cat, lens, dim=0))


class Pdx2Image:
    """In-memory directory & on-demand GPU operator wrapper over a .pdx v2 file + optional .pdxe sidecar."""

    def __init__(self, path: Path, pdxe_path: Path | None = None) -> None:
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        try:
            with self.path.open("rb") as f:
                self.meta = read_v2_header(f)
            self.entries: dict[str, dict[str, Any]] = {e["name"]: e for e in self.meta["entries"]}
            self.matrices: dict[str, list[dict[str, Any]]] = {}
            self.expert_banks: dict[str, dict[str, Any]] = {}
            for e in self.meta["entries"]:
                if e["kind"] == "quant":
                    self.matrices.setdefault(e["matrix"], []).append(e)
                elif e["kind"] == "expert_bank":
                    self.expert_banks[e["matrix"]] = e
            self.emap = self.raw("@map/model.language_model.embed_tokens.weight", "<i4")
            self.omap = self.raw("@map/lm_head.weight", "<i4")
            self.transforms: dict[str, torch.Tensor] = {}

            self._kernels = EvalKernels()
            self.reduce = self._kernels.reduce
            self.quantize = self._kernels.quantize
            self.unpack = self._kernels.unpack

            self._pdxe_lib = None
            self._pdxe_handle = None
            if pdxe_path is None and "engram_sidecar" in self.meta:
                cand = self.path.parent / self.meta["engram_sidecar"]["path"]
                if not cand.is_file():
                    cand = ROOT / "artifacts" / self.meta["engram_sidecar"]["path"]
                pdxe_path = cand
            if pdxe_path is not None and Path(pdxe_path).is_file():
                plib = ctypes.CDLL(str(PDXE_SO))
                plib.pdxe_open.argtypes = [ctypes.c_char_p]
                plib.pdxe_open.restype = ctypes.c_void_p
                plib.pdxe_close.argtypes = [ctypes.c_void_p]
                plib.pdxe_close.restype = None
                plib.pdxe_gather_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
                plib.pdxe_gather_bf16.restype = ctypes.c_int
                plib.pdxe_verify_data_sha256.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                plib.pdxe_verify_data_sha256.restype = ctypes.c_int
                h = plib.pdxe_open(str(pdxe_path).encode())
                if not h:
                    raise RuntimeError(f"Failed to open .pdxe sidecar at {pdxe_path}")
                self._pdxe_lib = plib
                self._pdxe_handle = h
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

    def __enter__(self) -> "Pdx2Image":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_pdxe_handle", None) is not None and getattr(self, "_pdxe_lib", None) is not None:
            self._pdxe_lib.pdxe_close(self._pdxe_handle)
            self._pdxe_handle = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1
        if hasattr(self, "transforms"):
            self.transforms.clear()

    def _src(self) -> int | Path:
        return self._fd if self._fd >= 0 else self.path

    def raw(self, name: str, dtype: str) -> np.ndarray:
        e = self.entries[name]
        return pread_array(self._src(), int(e["offset"]), dtype, tuple(e["shape"]))

    def tensor(self, name: str) -> torch.Tensor:
        e = self.entries[name]
        if e["kind"] == "F32":
            return torch.from_numpy(self.raw(name, "<f4")).cuda()
        if e["kind"] == "BF16":
            return torch.from_numpy(self.raw(name, "<u2")).view(torch.bfloat16).cuda()
        if e["kind"] == "Q8_0":
            return self.q8_tensor(name)
        raise ValueError(f"Unsupported tensor kind {e['kind']} for {name}")

    def q8_tensor(self, name: str) -> torch.Tensor:
        e = self.entries[name]
        n, k = e["shape"]
        src = self._src()
        w_i8 = pread_array(src, int(e["offset"]), np.int8, (n, k))
        s_f16 = pread_array(src, int(e["scale_offset"]), "<f2", (n, k // 32))
        w_gpu = torch.from_numpy(w_i8).cuda().reshape(n, k // 32, 32).float()
        s_gpu = torch.from_numpy(s_f16).cuda().unsqueeze(-1).float()
        return (w_gpu * s_gpu).reshape(n, k).to(torch.bfloat16)

    def transform(self, group: str) -> torch.Tensor:
        if group not in self.transforms:
            e = self.entries["@transform/" + group]
            k = e["shape"][0]
            src = self._src()
            inv = pread_array(src, int(e["offset"]), "<f4", (k,))
            bits = pread_array(src, int(e["offset"]) + k * 4, "u1", (k // 8,))
            signed = inv * (1.0 - 2.0 * np.unpackbits(bits, bitorder="little").astype("f4"))
            self.transforms[group] = torch.from_numpy(signed).cuda()
        return self.transforms[group]

    def unpack_tiles(self, words: np.ndarray, rate: int) -> torch.Tensor:
        w = torch.as_tensor(np.array(words, dtype="<u4", order="C", copy=True)).cuda().contiguous()
        shape = w.shape[:-2]
        out = torch.empty((*shape, 32, 128), device="cuda", dtype=torch.int8)
        cur_stream = torch.cuda.current_stream()
        rc = self.unpack(rate, out.numel() // 4096, w.data_ptr(), out.data_ptr(), cur_stream.cuda_stream)
        if rc:
            raise RuntimeError(f"PDX unpack failed (rate={rate}, rc={rc})")
        cur_stream.synchronize()
        return out

    def embedding(self, ids: list[int] | np.ndarray) -> torch.Tensor:
        ids_arr = np.asarray(ids, dtype=np.int64)
        distinct, inverse = np.unique(ids_arr, return_inverse=True)
        physical = self.emap[distinct]
        k = int(self.meta["model_descriptor"]["hidden_size"])
        result = torch.empty((len(distinct), k), dtype=torch.bfloat16)
        diag = self.transform("head")
        src = self._src()
        for e in self.matrices["model.language_model.embed_tokens.weight"]:
            selected = np.flatnonzero((physical >= e["row_start"]) & (physical < e["row_start"] + e["shape"][0]))
            if len(selected) == 0:
                continue
            words, scales = entry_arrays(src, e)
            for start in range(0, len(selected), 128):
                at = selected[start : start + 128]
                rows = physical[at] - e["row_start"]
                tiles, t_inv = np.unique(rows // 32, return_inverse=True)
                q = self.unpack_tiles(words[:, tiles], int(e["rate"]))[:, t_inv, rows % 32].transpose(0, 1).float()
                d = torch.from_numpy(scales[:, tiles].copy()).cuda()[:, t_inv, rows % 32].T.float()
                result[at] = (fwht(q * d[:, :, None]).reshape(-1, k) * diag).bfloat16().cpu()
        return result[inverse.reshape(-1)].reshape(*ids_arr.shape, k)

    def gather_ple_from_pdxe(self, trajectories: list[list[int]], cfg: dict[str, Any], mults: list[int], offs: list[int], vocs: list[int]) -> list[torch.Tensor]:
        assert self._pdxe_handle is not None and self._pdxe_lib is not None
        eos = int(cfg["eos_token_id"])
        ngram_size = int(cfg["ngram_size"])
        heads_per = int(cfg["heads_per_ngram"])
        all_rows = [compute_engram_rows(ids, eos, ngram_size, heads_per, mults, offs, vocs) for ids in trajectories]
        flat = np.ascontiguousarray(torch.cat(all_rows, dim=0).reshape(-1).to(torch.int64).numpy())
        out_u16 = np.empty((len(flat), 128), dtype=np.uint16)
        rc = self._pdxe_lib.pdxe_gather_bf16(self._pdxe_handle, flat.ctypes.data, ctypes.c_int64(len(flat)), out_u16.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"pdxe_gather_bf16 failed ({rc})")
        emb_flat = torch.from_numpy(out_u16).view(torch.bfloat16).view(-1, (ngram_size - 1) * heads_per * 128)
        per_traj: list[torch.Tensor] = []
        cur = 0
        for r in all_rows:
            n = r.shape[0]
            per_traj.append(emb_flat[cur : cur + n].clone())
            cur += n
        return per_traj

    def linear(self, name: str) -> Pdx2Linear:
        return Pdx2Linear(self, self.matrices[name])

    def block(self, cfg: dict[str, Any], layer_idx: int, mtp: bool = False) -> Pdx2Block:
        return Pdx2Block(self, cfg, layer_idx, mtp=mtp).eval()

    def final_mixer_mix(self, res_hc: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        prefix = "mtp.hyper_connection_mixer." if False else "model.language_model.hyper_connection_mixer."
        mixed, _ = hc_mix(
            res_hc,
            self.tensor(prefix + "hc_norm.weight"),
            self.q8_tensor(prefix + "input_mix_weight_down.weight"),
            self.q8_tensor(prefix + "input_mix_weight_up.weight"),
            None,
            hc=int(cfg["hc_count"]),
            eps=float(cfg["rms_norm_eps"]),
        )
        return mixed
