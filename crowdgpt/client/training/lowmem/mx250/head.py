"""Streamed FP32 vocabulary projection and cross-entropy for the GeForce MX250. Weights stay on the CPU."""

import torch
from torch.nn import functional as F


class StreamedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, rows):
        x = hidden.reshape(-1, hidden.shape[-1])
        y = targets.reshape(-1).to(x.device)
        indices = torch.arange(len(y), device=x.device)
        log_z = torch.full((len(y),), -torch.inf, dtype=torch.float64, device=x.device)
        selected = x.new_zeros(len(y))
        for start in range(0, len(weight), rows):
            block = weight[start : start + rows].to(x.device)
            scores = F.linear(x, block)
            local = y - start
            in_block = (local >= 0) & (local < len(block))
            selected = torch.where(in_block, scores[indices, local.clamp(0, len(block) - 1)], selected)
            log_z = torch.logaddexp(log_z, torch.logsumexp(scores, dim=1).double())
            del block, scores
        ctx.rows = rows
        ctx.save_for_backward(hidden, weight, y, log_z.float())
        return (log_z - selected).mean().to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_loss):
        hidden, weight, y, log_z = ctx.saved_tensors
        x = hidden.reshape(-1, hidden.shape[-1])
        indices = torch.arange(len(y), device=x.device)
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        for start in range(0, len(weight), ctx.rows):
            block = weight[start : start + ctx.rows].to(x.device)
            ds = F.linear(x, block).sub_(log_z[:, None]).exp_()
            local = y - start
            valid = (local >= 0) & (local < len(block))
            ds[indices, local.clamp(0, len(block) - 1)] -= valid.to(x.dtype)
            ds.mul_(grad_loss / len(y))
            if dx is not None:
                dx.addmm_(ds, block)
            if dw is not None:
                dw[start : start + len(block)].copy_(ds.T @ x)
            del block, ds
        return dx.reshape_as(hidden) if dx is not None else None, dw, None, None


def verify(device):
    # Compare with stock dense CE including repeated input ids, partial final tile,
    # non-unit upstream derivative and accumulation over two micro-batches.
    rng = torch.Generator().manual_seed(17)
    init = torch.randn(137, 32, generator=rng) * 0.1
    w_ref = torch.nn.Parameter(init.to(device).clone())
    w_host = torch.nn.Parameter(init.clone())
    for i in range(2):
        ids = torch.tensor([[0, 3, 32, 63, 136], [136, 0, 56, 128, 128]])
        targets = ids.flip([1]).roll(i, 0).to(device)
        noise = torch.randn(2, 5, 32, generator=rng).to(device)
        dense = F.embedding(ids.to(device), w_ref) + noise
        streamed = F.embedding(ids, w_host, sparse=True).to(device) + noise
        dense.retain_grad()
        streamed.retain_grad()
        ref = F.cross_entropy(F.linear(dense, w_ref).flatten(0, 1), targets.flatten())
        actual = StreamedCrossEntropy.apply(streamed, w_host, targets, 32)
        torch.testing.assert_close(actual, ref, rtol=2e-5, atol=3e-6)
        (ref * 0.125).backward()
        (actual * 0.125).backward()
        torch.testing.assert_close(streamed.grad, dense.grad, rtol=4e-5, atol=2e-6)
        torch.testing.assert_close(w_host.grad, w_ref.grad.cpu(), rtol=4e-5, atol=2e-6)
