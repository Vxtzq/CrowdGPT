"""Causal FP32 attention in tiles of 64 query positions for the GeForce MX250 (2 GiB)."""
import math
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def attention_tile(query, keys, values, start):
    # start is the absolute position of the first query in this tile.
    positions = torch.arange(query.shape[-2], device=query.device) + start
    keys_at = torch.arange(keys.shape[-2], device=query.device)
    scores = (query @ keys.transpose(-2, -1)) * (query.shape[-1] ** -0.5)
    scores.masked_fill_(keys_at[None, :] > positions[:, None], -math.inf)
    return torch.softmax(scores, dim=-1) @ values

def tiled_attention(q, k, v):
    repetitions = q.size(1) // k.size(1)
    if repetitions > 1:
        k = k.repeat_interleave(repetitions, dim=1)
        v = v.repeat_interleave(repetitions, dim=1)
    parts = []
    for start in range(0, q.size(-2), 64):
        end = min(start + 64, q.size(-2))
        args = (q[:, :, start:end], k[:, :, :end], v[:, :, :end], start)
        if torch.is_grad_enabled():
            part = checkpoint(attention_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            part = attention_tile(*args)
        parts.append(part)
    return torch.cat(parts, dim=-2)


def verify(device):
    # Use a private CPU generator so the cohort's random sequence is unaffected.
    rng = torch.Generator().manual_seed(71)
    def sample(heads):
        return torch.randn(2, heads, 131, 96, generator=rng).to(device)
    q, k, v = [sample(h).requires_grad_() for h in (16, 4, 4)]
    upstream = sample(16)
    expected = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=1),
                                               v.repeat_interleave(4, dim=1), is_causal=True)
    actual = tiled_attention(q, k, v)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=6e-6)
    for a, b in zip(torch.autograd.grad(actual, (q, k, v), upstream),
                    torch.autograd.grad(expected, (q, k, v), upstream)):
        torch.testing.assert_close(a, b, rtol=4e-5, atol=8e-6)
