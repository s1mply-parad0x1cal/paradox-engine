"""Forward GPTQ factors on gfx1030 without a K-column hipSOLVER potrs call."""
import torch


def inverse_from_lower(lower, panel=256):
    k=lower.size(0)
    inverse=torch.empty_like(lower)
    for left in range(0,k,panel):
        right=min(k,left+panel)
        rhs=torch.zeros((k,right-left),device=lower.device,dtype=lower.dtype)
        rhs[left:right].fill_diagonal_(1)
        # POTRS with n_rhs == K fails on Navi 21. These two TRSMs solve
        # the same SPD system one contiguous column panel at a time.
        y=torch.linalg.solve_triangular(lower,rhs,upper=False)
        inverse[:,left:right]=torch.linalg.solve_triangular(lower.T,y,upper=True)
    return inverse


def factors(h):
    k=len(h)
    order=h.diagonal().reshape(-1,128).sum(1).argsort(descending=True,stable=True)
    columns=(order[:,None]*128+torch.arange(128,device=h.device)).flatten()
    ordered=h[columns[:,None],columns[None,:]]
    lower=torch.linalg.cholesky(ordered,upper=False)
    del ordered
    inverse=inverse_from_lower(lower)
    del lower
    upper=torch.linalg.cholesky(inverse,upper=True)
    del inverse
    feedback=torch.zeros((k,k),dtype=torch.float32,device=h.device)
    for left in range(0,k-128,128):
        right=left+128
        feedback[left:right,right:]=torch.linalg.solve_triangular(upper[left:right,left:right],upper[left:right,right:],upper=True).float()
    precision=upper.diagonal().reciprocal().square().reshape(-1,128)
    importance=torch.empty_like(precision)
    importance[order]=precision/precision.mean(1,keepdim=True)
    return order,feedback,importance.float()
