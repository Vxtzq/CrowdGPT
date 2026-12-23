"""Gradient clipping, finiteness check and rescaling of a partial accumulation window."""

import torch

from crowdgpt.client.core import envvars


def _clip_base_grads(model, max_norm=None):
    """Clip only dense base-model grads; engram rows are sparse and coalesce in SparseAdam.

    Returns the total norm before clipping (a 0-d tensor), which `_NonFiniteGuard` reads.
    """
    clip = envvars._env_float_client("CROWDGPT_CLIENT_GRAD_CLIP", 1.0) if max_norm is None else float(max_norm)
    return torch.nn.utils.clip_grad_norm_(
        [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not (n == "engram.table" or n.startswith("engram.table."))
        ],
        clip,
    )


def _engram_grads_finite(model):
    """True when all present engram gradients (sparse or dense) are finite."""
    eng = getattr(model, "engram", None)
    if eng is None:
        return True
    for p in getattr(eng, "table", eng).parameters():
        g = p.grad
        if g is None:
            continue
        vals = g._values() if g.is_sparse else g
        if getattr(model, "_mx250_stream_reported", False) and g.is_sparse and vals.device.type == "cpu":
            if any(not bool(torch.isfinite(block).all()) for block in vals.split(128, dim=0)):
                return False
            continue
        if vals.numel() > 0 and not bool(torch.isfinite(vals).all()):
            return False
    return True


@torch.no_grad()
def _rescale_partial_grads(model, accum_target, accum_count):
    """Rescale gradients accumulated with `loss_scale = 1/accum_target` when only
    `accum_count < accum_target` micro-steps ran, so gradient clipping sees the true mean."""
    if accum_count <= 0 or accum_count >= accum_target:
        return
    factor = float(accum_target) / float(accum_count)
    for p in model.parameters():
        g = p.grad
        if g is None:
            continue
        if g.is_sparse:
            g._values().mul_(factor)
        else:
            g.mul_(factor)
