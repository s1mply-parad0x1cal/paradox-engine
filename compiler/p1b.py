"""Device-resident P1B paths and coalesced PDX words for one group of row blocks."""
import ctypes
from pathlib import Path

import torch

from .idp_trellis_ref import QUAD_SHIFTS, SIGMA_Q, build_codebook_1mad_i8

CACHE = Path(__file__).resolve().parents[1] / ".p0-cache/p1b"
MODES = {"p1-bitexact": 0, "fast": 1}
RING_BYTES = 96 * 2**20


def entrypoint(backend, library=None):
    lib = ctypes.CDLL(str(library or CACHE / f"viterbi-{backend}.so"))
    fn = lib.pdx_viterbi_paths
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7
    fn.restype = ctypes.c_int
    return fn


def initial_scale(weights):
    return (weights.square().mean(1).sqrt() / SIGMA_Q).clamp_min(1e-7).half()


def fitted_scale(weights, codes, importance=None):
    q = codes.float()
    if importance is None:
        num, den = (weights*q).sum(1), q.square().sum(1)
    else:
        num, den = (weights*q*importance).sum(1), (q.square()*importance).sum(1)
    return (num/den.clamp_min(1 if importance is None else torch.finfo(q.dtype).tiny)).clamp_min(1e-7).half()


def pack_paths(states, rate):
    rows = len(states)
    quad = torch.zeros((rows, 32), dtype=torch.int64, device=states.device)
    for i, bits in enumerate(QUAD_SHIFTS[rate]):
        quad = (quad << bits) | (states[:, i::4] & ((1 << bits)-1))
    # A word intersects at most five quads at the supported rates.
    words = torch.zeros((rows, rate), dtype=torch.int64, device=states.device)
    offset = torch.arange(rate, device=states.device)*32
    first = offset//rate
    for j in range((31+rate-1)//rate+1):
        index = first+j
        shift = 32+offset-(index+1)*rate
        piece = quad[:, index.clamp_max(31)]
        words |= torch.where(shift >= 0, piece << shift.clamp_min(0), piece >> (-shift).clamp_min(0)) * (index<32)
    return words.reshape(-1, 32, rate).transpose(1, 2).contiguous().to(torch.uint32)


class Encoder:
    """A single ordered stream reuses its fixed ring for every rate and both passes."""
    def __init__(self, device="cuda", library=None):
        self.stream = torch.cuda.current_stream(device)
        self.ring = torch.empty(RING_BYTES, device=device, dtype=torch.uint8)
        self.fn = entrypoint("hip" if torch.version.hip else "sm", library)

    def path(self, weights, rate, scales, mode, importance=None, *, seeds=None):
        if torch.cuda.current_stream(weights.device)!=self.stream:
            raise ValueError("A P1B ring belongs to its creating stream")
        rows=len(weights)
        kernel_mode=MODES[mode]
        if seeds is None:
            seeds=torch.empty(rows,device=weights.device,dtype=torch.int32)
        else:
            if (mode!="fast" or seeds.shape!=(rows,) or seeds.device!=weights.device
                    or seeds.dtype!=torch.int32 or not seeds.is_contiguous()):
                raise ValueError("Expected one contiguous circular seam seed per device row")
            if not torch.all((seeds>=0) & (seeds<65536)).item():
                raise ValueError("Cannot reuse a failed circular seed")
            kernel_mode=2
        paths=torch.empty_like(weights,dtype=torch.int16)
        rc=self.fn(kernel_mode,rate,rows,weights.data_ptr(),scales.data_ptr(),
                   importance.data_ptr() if importance is not None else None,self.ring.data_ptr(),
                   seeds.data_ptr(),paths.data_ptr(),self.stream.cuda_stream)
        if rc: raise RuntimeError(f"P1B kernel launch failed ({rc})")
        return seeds,paths

    @torch.no_grad()
    def encode(self, weights, rate, mode="p1-bitexact", importance=None):
        w=weights.contiguous().float()
        if w.ndim!=2 or w.shape[1]!=128 or w.shape[0]%32 or not w.is_cuda or rate not in QUAD_SHIFTS:
            raise ValueError("Expected complete 32 by 128 device tiles at a v1 trellis rate")
        if importance is not None:
            if importance.shape!=(128,) or importance.device!=w.device:
                raise ValueError("Weighted emissions require one 128-value diagonal on the encoder device")
            importance=importance.float().contiguous()
            if not torch.all(torch.isfinite(importance) & (importance>0)).item():
                raise ValueError("The Viterbi loss diagonal must be positive and finite")
        grid=build_codebook_1mad_i8(w.device)
        scales=initial_scale(w)
        if mode not in (*MODES,"seam-280","seam-304"):
            raise ValueError(f"Unknown Viterbi schedule {mode}")
        path_mode="fast" if mode.startswith("seam-") else mode
        seeds=None
        for i in range(1 if mode=="fast" else 2):
            seeds,paths=self.path(w,rate,scales.float(),path_mode,importance,
                                  seeds=seeds if mode=="seam-280" else None)
            states=paths.long() & 65535
            codes=grid[states]
            if i==0: scales=fitted_scale(w,codes,importance)
        words=pack_paths(states,rate)
        if not torch.equal(words[:,-1].reshape(-1).long() & 65535,seeds.long()):
            raise ValueError("P1B path does not close")
        return words,scales,codes
