"""Token embedding plus the engram term: the input of the first block."""

import torch
import torch.nn.functional as F

from crowdgpt.client.core import config
from crowdgpt.client.model import kernels


def embed(model, idx, head_w=None):
    """Token (+ engram) embedding. Split out so a paradigm can run the trunk in pieces."""
    dev = model.main_device
    wdev = model.wte.weight.device
    # Only reuse the on-device head copy when it carries the weight's own dtype.
    # In a bf16 cohort head_w is a bf16 cast of the tied weight, so embedding
    # from it rounds the ids and sends the embedding gradient back through a
    # bf16 cast, while a GPU-head peer embeds from the fp32 wte.weight. That
    # made pre-degraded (CPU-head) clients look like cross-check outliers.
    if head_w is not None and not model.head_on_gpu and head_w.device == dev and head_w.dtype == model.wte.weight.dtype:
        x = F.embedding(idx.to(dev), head_w)
        if x.dtype != torch.float32:
            x = x.float()
    else:
        sparse_input = (
            kernels._MX250_ATTN_DEVICE is not None
            and dev == kernels._MX250_ATTN_DEVICE
            and wdev.type == "cpu"
            and head_w is model.wte.weight
        )
        x = F.embedding(idx.to(wdev), model.wte.weight, sparse=sparse_input)
        if x.device != dev:
            x = x.to(dev)
    if config.ENGRAM_ACTIVE:
        eng = model.engram(idx)
        if eng.dtype != x.dtype:
            eng = eng.to(x.dtype)
        x = x + eng
    return x
