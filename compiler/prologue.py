"""FP32 runtime oracle. The stored inverse diagonal already includes 1/sqrt(128)."""
import numpy as np


def runtime_fwht_q8(x, signed_inv_su):
    """Return signed Q8 values and one FP32 scale per 128-column input block."""
    values = np.asarray(x, dtype=np.float32) * np.asarray(signed_inv_su, dtype=np.float32)
    if values.shape[-1] != 128:
        raise ValueError("Expected complete 128-column input blocks")
    for stage in range(7):
        stride = 1 << stage
        groups = values.reshape(*values.shape[:-1], -1, 2, stride)
        low = groups[..., 0, :].copy()
        high = groups[..., 1, :].copy()
        groups[..., 0, :] = low + high
        groups[..., 1, :] = low - high
    amax = np.max(np.abs(values), axis=-1)
    scales = amax * np.float32(1.0 / 127.0)
    inv = np.divide(np.float32(127), amax, out=np.zeros_like(amax), where=amax > 0)
    return np.rint(values * inv[..., None]).astype(np.int8), scales
