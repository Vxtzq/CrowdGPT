"""The vocabulary projection, with its input gradient summed in slices on MPS."""

import torch
import torch.nn.functional as F


def _splitk_grad_x(g, w, k_step=16384, force=False):
    """``g @ w`` summed over K slices instead of one long reduction.

    The head's input gradient is (chunk x 151 669) @ (151 669 x 1536): a tiny
    output over a K of 151 669. Measured on an M1 Max, that single GEMM runs at
    0.78 TFLOPS while the same FLOPs in slices of at most 32k run at 6.1-6.5,
    worth ~2 s of a 6.8 s step. Splitting adds fp32 summation-order noise only
    (max |diff| 3e-2 on values of magnitude ~400). Other devices keep one GEMM.
    """
    if not force and (g.device.type != "mps" or w.shape[0] <= k_step):
        return g @ w
    acc = torch.zeros(*g.shape[:-1], w.shape[1], dtype=g.dtype, device=g.device)
    for k in range(0, w.shape[0], k_step):
        acc += g[..., k : k + k_step] @ w[k : k + k_step]
    return acc


class _SplitKLinear(torch.autograd.Function):
    """F.linear whose input gradient goes through ``_splitk_grad_x``."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = _splitk_grad_x(g, w) if ctx.needs_input_grad[0] else None
        gw = g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return gx, gw


def _head_linear(x, w):
    """The vocab projection: split-K on MPS, plain F.linear everywhere else."""
    return _SplitKLinear.apply(x, w) if x.device.type == "mps" else F.linear(x, w)
