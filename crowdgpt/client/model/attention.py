"""Grouped-query attention: 16 query heads over 4 key/value heads, rotary positions, causal."""

import torch.nn as nn

from crowdgpt.client.core import config
from crowdgpt.client.device import accel
from crowdgpt.client.model import rotary, kernels, kernel_select


class GroupedQueryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.nh = config.N_HEADS
        self.nkv = config.N_KV_HEADS
        self.nrep = config.N_HEADS // config.N_KV_HEADS
        self.wq = nn.Linear(config.DIM, config.N_HEADS * config.HEAD_DIM, bias=False)
        self.wk = nn.Linear(config.DIM, config.N_KV_HEADS * config.HEAD_DIM, bias=False)
        self.wv = nn.Linear(config.DIM, config.N_KV_HEADS * config.HEAD_DIM, bias=False)
        self.wo = nn.Linear(config.DIM, config.DIM, bias=False)

    def forward(self, x, cos, sin, use_chunked=True):
        B, T, C = x.size()
        q = self.wq(x).view(B, T, self.nh, config.HEAD_DIM).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, config.HEAD_DIM).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, config.HEAD_DIM).transpose(1, 2)
        ct, st = cos[:, :, :T, :], sin[:, :, :T, :]
        q = q * ct + rotary.rotate_half(q) * st
        k = k * ct + rotary.rotate_half(k) * st
        if q.dtype != v.dtype or k.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)
        name = kernel_select._attention_kernel(q.device)
        if kernels._torch_is_compiling():
            # Inside a compiled block: one straight-line call, no try/except to break the graph.
            o = kernels._ATTN_KERNELS[name](q, k, v)
        else:
            try:
                o = kernels._ATTN_KERNELS[name](q, k, v)
            except (TypeError, NotImplementedError, RuntimeError) as exc:
                if accel._is_oom(exc) or name == "legacy":
                    raise
                nxt = kernel_select._attn_demote(q.device, name, exc)
                if nxt is None:
                    raise
                o = kernels._ATTN_KERNELS[nxt](q, k, v)
        return self.wo(o.transpose(1, 2).contiguous().view(B, T, C))

    def _chunked_attn(self, q, k, v, T, cs=None):
        return kernels._attn_chunked(q, k, v, cs)
