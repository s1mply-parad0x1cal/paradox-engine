"""Fit the frozen signed Q6 grid directly on the Radeon."""
import ctypes
from functools import lru_cache

import torch

from .p1b import CACHE


@lru_cache(maxsize=1)
def _kernel():
    function = ctypes.CDLL(str(CACHE / "q6-hip.so")).pdx_q6_fit
    pointer = ctypes.c_void_p
    function.argtypes = [pointer, ctypes.c_int, pointer, pointer, pointer]
    function.restype = ctypes.c_int
    return function


def fit_q6(weights):
    if not weights.is_cuda or weights.ndim != 2 or weights.shape[1] != 128 or weights.dtype != torch.float32:
        raise ValueError("Expected FP32 device rows of 128 weights")
    weights = weights.contiguous()
    codes = torch.empty_like(weights, dtype=torch.int8)
    scales = torch.empty(len(weights), device=weights.device, dtype=torch.float16)
    stream = torch.cuda.current_stream(weights.device)
    error = _kernel()(weights.data_ptr(), len(weights), codes.data_ptr(), scales.data_ptr(), stream.cuda_stream)
    if error:
        raise RuntimeError(f"Q6 kernel launch failed ({error})")
    return codes, scales
