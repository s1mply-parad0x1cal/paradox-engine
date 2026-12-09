"""Signed scalar Q6 in the same (K block, output warp, word, lane) layout as IDP."""
import numpy as np


def unpack_q6(words):
    words = np.asarray(words, dtype="<u4")
    if words.shape[-2:] != (24, 32):
        raise ValueError("A Q6 super-tile has 24 words per output lane")
    lanes = np.ascontiguousarray(words.swapaxes(-1, -2).astype(">u4"))
    bits = np.unpackbits(lanes.view(np.uint8), axis=-1).reshape(*lanes.shape[:-1], 128, 6)
    unsigned = bits @ np.array([32, 16, 8, 4, 2, 1], dtype=np.uint8)
    return ((unsigned ^ 32) - 32).view(np.int8)


def pack_q6(codes):
    if codes.shape[-2:] != (32, 128) or codes.min() < -32 or codes.max() > 31:
        raise ValueError("Expected signed six-bit weights in 32 x 128 super-tiles")
    values = codes.astype(np.uint8)[..., None]
    bits = (values >> np.arange(5, -1, -1, dtype=np.uint8)) & 1
    packed = np.packbits(bits.reshape(*codes.shape[:-1], -1), axis=-1)
    return np.ascontiguousarray(packed.view(">u4").astype("<u4").swapaxes(-1,-2))


def optimal_row(values):
    """Minimize SSE over positive finite binary16 scales including saturation.

    Within each quantization interval SSE is C - 2*d*A + d*d*B. As d
    increases each coefficient changes magnitude by one at |w|/(j-0.5).
    The two half values around each interval's bounded minimizer suffice.
    """
    w = np.asarray(values, dtype=np.float64)
    if not np.isfinite(w).all():
        raise ValueError("nonfinite Q6 input")
    if not w.any():
        return np.zeros_like(w, dtype=np.int8), np.float16(0)
    mag = np.abs(w)
    lim = np.where(w < 0, 32, 31) * (w != 0)
    row, j = np.nonzero(np.arange(32)[None, :] < lim[:, None])
    level = j + 1
    boundary = mag[row] / (level - 0.5)
    order = np.argsort(boundary, kind="stable")
    edges = np.r_[0., boundary[order], np.inf]
    a = np.r_[mag @ lim, mag @ lim - np.cumsum(mag[row[order]])]
    b = np.r_[lim @ lim, lim @ lim - np.cumsum(2*level[order] - 1)]
    lower = np.nextafter(np.float16(0), np.float16(1))
    upper = np.finfo(np.float16).max
    root = np.clip(a / np.maximum(b, 1), edges[:-1], edges[1:])
    middle = np.clip(root, lower, upper).astype(np.float16)
    with np.errstate(over="ignore"):
        neighbors = (np.nextafter(middle, np.float16(0)), middle,
                     np.nextafter(middle, np.float16(np.inf)))
    best_loss, best_scale = np.inf, None
    for half in neighbors:
        d = half.astype(np.float64)
        valid = (d >= lower) & (d <= upper) & (edges[:-1] <= d) & (d <= edges[1:])
        loss = np.full_like(d, np.inf)
        loss[valid] = d[valid] * (d[valid] * b[valid] - 2*a[valid])
        idx = loss.argmin()
        if loss[idx] < best_loss:
            best_loss, best_scale = loss[idx], half[idx]
    q = np.rint(w / float(best_scale)).clip(-32, 31).astype(np.int8)
    return q, best_scale
