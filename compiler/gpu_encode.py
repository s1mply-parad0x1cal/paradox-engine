"""Native full-state Radeon Viterbi encoder, two passes for each of two scales."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .idp_trellis_ref import QUAD_SHIFTS, SIGMA_Q, build_codebook_1mad_i8


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parents[1]/".p0-cache/p1/viterbi.so"
    lib = ctypes.CDLL(str(path))
    lib.pdx_viterbi.argtypes = [ctypes.c_int,ctypes.c_int] + [ctypes.c_void_p]*6
    lib.pdx_viterbi.restype = ctypes.c_int
    return lib


@torch.no_grad()
def encode(weights, rate):
    """Rows in physical output order, in batches divisible by 32."""
    w = weights.contiguous().float()
    rows, k = w.shape
    if w.device.type != "cuda" or rows%32 or k!=128 or rate not in QUAD_SHIFTS:
        raise ValueError("Expected contiguous Radeon row blocks")
    shifts = QUAD_SHIFTS[rate]
    codebook = build_codebook_1mad_i8(w.device)
    scale = (w.square().mean(1).sqrt()/SIGMA_Q).clamp_min(1e-7).half()
    work = torch.empty((rows,128,65536>>min(shifts)),dtype=torch.uint8,device=w.device)
    seeds = torch.empty(rows,dtype=torch.int32,device=w.device)
    path = torch.empty_like(w,dtype=torch.int16)
    stream = torch.cuda.current_stream(w.device).cuda_stream
    for iteration in range(2):
        scale32 = scale.float()
        error = library().pdx_viterbi(rate,rows,w.data_ptr(),scale32.data_ptr(),work.data_ptr(),
                                      seeds.data_ptr(),path.data_ptr(),stream)
        if error:
            raise RuntimeError(f"HIP Viterbi launch failed with status {error}")
        values = path.long() & 65535
        codes = codebook[values]
        if iteration==0:
            q = codes.float()
            scale = ((w*q).sum(1)/q.square().sum(1).clamp_min(1)).clamp_min(1e-7).half()
    words = torch.zeros((rows,rate),dtype=torch.int64,device=w.device)
    # Pack four symbols into a quad, then place 32 quads across the word boundaries.
    quad = torch.zeros((rows,32),dtype=torch.int64,device=w.device)
    for i,b in enumerate(shifts):
        quad = (quad<<b) | (values[:,i::4]&((1<<b)-1))
    for i in range(32):
        word, rem = divmod(i*rate,32)
        rest = 32-rem-rate
        if rest>=0:
            words[:,word] |= quad[:,i]<<rest
        else:
            words[:,word] |= quad[:,i]>>-rest
            words[:,word+1] |= (quad[:,i]&((1<<-rest)-1)) << (32+rest)
    if not torch.equal((words[:,-1]&65535).int(),seeds):
        raise ValueError("Radeon packed state does not close")
    swizzled=words.reshape(-1,32,rate).transpose(1,2).contiguous().to(torch.uint32)
    return swizzled, scale, codes
