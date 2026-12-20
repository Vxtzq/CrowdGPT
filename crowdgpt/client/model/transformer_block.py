"""One pre-norm transformer block, and running a block whose weights are streamed from RAM."""

import torch
import torch.nn as nn

from crowdgpt.client.core import config
from crowdgpt.client.model import attention, swiglu


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.DIM)
        self.attn = attention.GroupedQueryAttention()
        self.ln_2 = nn.LayerNorm(config.DIM)
        self.mlp = swiglu.SwiGLU()

    def forward(self, x, cos, sin, use_chunked=True):
        x = x + self.attn(self.ln_1(x), cos, sin, use_chunked)
        return x + self.mlp(self.ln_2(x))


def _streamed_block_params(block, dev, dtype):
    if dtype is not None:
        return {n: (p.to(dev, dtype=dtype) if p.dim() > 1 else p.to(dev)) for n, p in block.named_parameters()}
    return {n: p.to(dev) for n, p in block.named_parameters()}


def _streamed_block(block, dev, dtype, x, cos, sin, use_chunked):
    params = _streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))


def _streamed_block_cached(block, params, dev, dtype, x, cos, sin, use_chunked):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
