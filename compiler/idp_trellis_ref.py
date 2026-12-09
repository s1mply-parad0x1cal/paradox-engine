from __future__ import annotations
from functools import lru_cache

import numpy as np
import torch

A_MUL: int = 0x9E3779B9
C_ADD: int = 0x7F4A7C15
SIGMA_Q: float = 36.95041722813605  # Frozen scale initializer. Enumerated grid std is 36.948143004403015.

QUAD_SHIFTS: dict[int, tuple[int, int, int, int]] = {
    8:  (2, 2, 2, 2),
    9:  (3, 2, 2, 2),
    10: (3, 2, 3, 2),
    11: (3, 3, 3, 2),
    12: (3, 3, 3, 3),
    13: (4, 3, 3, 3),
    14: (4, 3, 4, 3),
    15: (4, 4, 4, 3),
    16: (4, 4, 4, 4),
}


@lru_cache(maxsize=4)
def build_codebook_1mad_i8(device: torch.device | str = "cpu") -> torch.Tensor:
    """Returns exact int8 codebook tensor of shape [65536] in [-128, +127]."""
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * A_MUL + C_ADD) & 0xFFFFFFFF
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int64, device=device)
    u8 = (x.unsqueeze(-1) >> shifts) & 0xFF
    i8 = (u8 ^ 0x80) - 0x80  # Exact two's-complement signed byte [-128, +127]
    z = (i8.sum(dim=-1) + 2).to(torch.int32)
    return torch.bitwise_right_shift(z, 2).to(torch.int8)


def fwht128_ortho(x: torch.Tensor, signs_pm1: torch.Tensor) -> torch.Tensor:
    """Exact normalized FWHT-128 along last dim (x: [..., 128], signs_pm1: [128] in {-1,+1})."""
    h = x.to(torch.float32) * signs_pm1.to(torch.float32)
    shape_prefix = h.shape[:-1]
    for stage in range(7):
        step = 1 << stage
        h = h.reshape(*shape_prefix, 128 // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2)
    return h.reshape(*shape_prefix, 128) * np.float32(0.08838834764831845)


def unpack_super_tile_i8_ref(
    swizzled_words: np.ndarray,  # uint32[B_QUADS, 32]
    b_quads: int,
) -> np.ndarray:
    """Bit-exact reference unpacker matching GPU direct bit-window addressing.
    Returns int8[32, 128] for 32 output rows x 128 reduction columns.
    """
    assert swizzled_words.dtype == np.uint32 and swizzled_words.shape[-2:] == (b_quads, 32)
    cb = build_codebook_1mad_i8("cpu").numpy()  # int8[65536]
    betas = QUAD_SHIFTS[b_quads]
    out = np.empty((*swizzled_words.shape[:-2], 32, 128), dtype=np.int8)

    p_bits = 0
    for q_idx in range(32):
        for m in range(4):
            p_bits += betas[m]
            word_idx = p_bits >> 5
            rem = p_bits & 31
            if rem == 0:
                s = swizzled_words[..., word_idx - 1, :] & np.uint32(0xFFFF)
            else:
                prev_w = swizzled_words[..., b_quads - 1 if word_idx == 0 else word_idx - 1, :]
                curr_w = swizzled_words[..., word_idx, :]
                s = ((prev_w << np.uint32(rem)) | (curr_w >> np.uint32(32 - rem))) & np.uint32(0xFFFF)
            out[..., q_idx * 4 + m] = cb[s]
    return out


def _path(target, scale, schedule, seed=None, wrap=False, importance=None, *, local_seam=False):
    """Viterbi costs for 65,536 states, sharing predecessor reductions across siblings."""
    rows = target.shape[0]
    device = target.device
    reconstruction = scale.float()[:, None] * build_codebook_1mad_i8(device).float()
    cost = torch.zeros_like(reconstruction)
    if seed is not None:
        cost.fill_(float("inf")).scatter_(1, seed[:, None], 0)
    if local_seam and not wrap:
        raise ValueError("A local seam is only defined for the unconstrained seed search")
    start = 116 if local_seam else 0
    steps = 140 if local_seam else (144 if wrap else 128)
    history = []
    for t in range(start, steps):
        b = schedule[t % 4]
        radix = 1 << b
        # For a fixed s >> b, all radix successors share the same best predecessor.
        best, top = cost.view(rows, radix, -1).min(1)
        if not wrap or t >= 128:
            history.append(top.to(torch.uint8))
        err = target[:, t % 128, None] - reconstruction
        emission = err.square()
        if importance is not None:
            emission = emission * importance[t % 128]
        cost = (best.unsqueeze(-1) + emission.view(rows, -1, radix)).view_as(cost)
    state = cost.argmin(1) if wrap else seed.clone()
    chosen = []
    for offset, top in enumerate(reversed(history)):
        b = schedule[(steps - 1 - offset) % 4]
        if not wrap:
            chosen.append(state)
        base = state >> b
        high = top.gather(1, base[:, None]).squeeze(1).long()
        state = base | (high << (16 - b))
    if wrap:
        return state
    if not torch.equal(state, seed):
        raise ValueError("Viterbi traceback failed to close")
    return torch.stack(chosen[::-1], 1)


def pack_symbols(symbols, b_quads):
    """MSB-first bit packing with uint32 words striped across output rows."""
    schedule = QUAD_SHIFTS[b_quads]
    words = np.zeros((b_quads, symbols.shape[0]), dtype="<u4")
    offset = 0
    for k in range(128):
        width = schedule[k % 4]
        symbol = symbols[:, k].astype(np.uint32) & ((1 << width) - 1)
        for bit in reversed(range(width)):
            words[offset // 32] |= ((symbol >> bit) & 1) << (31 - offset % 32)
            offset += 1
    return words


@torch.no_grad()
def encode_path(w_rot_32x128, b_quads, n_scale_iters=2, importance=None):
    if w_rot_32x128.shape != (32, 128) or n_scale_iters < 1:
        raise ValueError("Expected 32 x 128 weights and at least one scale iteration")
    w = w_rot_32x128.float()
    schedule = QUAD_SHIFTS[b_quads]
    scales = (w.square().mean(1).sqrt() / SIGMA_Q).clamp_min(1e-7).half()
    grid = build_codebook_1mad_i8(w.device)
    for it in range(n_scale_iters):
        seed = _path(w, scales, schedule, wrap=True, importance=importance)
        path = _path(w, scales, schedule, seed=seed, importance=importance)
        codes = grid[path]
        if it + 1 < n_scale_iters:
            q = codes.float()
            if importance is None:
                scales = ((w * q).sum(1) / q.square().sum(1).clamp_min(1)).clamp_min(1e-7).half()
            else:
                denom = (q.square()*importance).sum(1).clamp_min(torch.finfo(q.dtype).tiny)
                scales = ((w*q*importance).sum(1)/denom).clamp_min(1e-7).half()
    words = pack_symbols(path.cpu().numpy(), b_quads)
    seed = seed.cpu().numpy().astype(np.uint32)
    if not np.array_equal(words[-1] & 65535, seed):
        raise ValueError("Packed final word disagrees with clamped seed")
    return words, scales.cpu().numpy().view(np.uint16), seed, codes.cpu().numpy()


def viterbi_encode_super_tile(w_rot_32x128, b_quads, n_scale_iters=2):
    words, scales, _, _ = encode_path(w_rot_32x128, b_quads, n_scale_iters)
    return words, scales
