"""Shared-mode projection of the embedding step."""
import datetime, os
import torch


# --- shared-mode projection ---------------------------------------------------------------
# Measured 2026-11-27 -> 2026-12-04: the wte delta is 90.8% rank-1 and ~80% a constant shift
# that every one of the 151 669 rows receives, which grew ||wte|| from 536 to 970 for 0.24 nat
# of held-out gain while the trunk tensors stayed high-rank. Adam has no restoring force on
# that one direction, so it accumulates. This keeps CROWDGPT_EMB_SHARED of each step's shared
# component and leaves the per-token part untouched: dW <- dW - (1-beta) * mean_rows(dW).
# It is a linear projector with ||P|| = 1 (beta on one direction, 1 elsewhere), applied to the
# step, never to the weights, so enabling it cannot move the model on its own.
_EMB_SHARED = 0.1
try:
    _EMB_SHARED = min(1.0, max(0.0, float(os.environ.get("CROWDGPT_EMB_SHARED", "0.1"))))
except (TypeError, ValueError):
    pass
# Grace period: the projection starts at EMB_SHARED_AT (UTC), about 6 h after the release, so
# the fleet can update first. The switch is keyed to the task's server-side `createdAt`, which
# every member of a pool receives identically; a local clock would let two members of one pool
# straddle the switch and submit one projected and one plain delta.
_EMB_SHARED_AT = os.environ.get("CROWDGPT_EMB_SHARED_AT", "2026-12-05T18:00:00Z")


def _emb_shared_beta(created_ms, override=None):
    """beta for this task, or 1.0 before the switch, when disabled, or when the task has no timestamp."""
    beta = _EMB_SHARED
    if override is not None and not os.environ.get("CROWDGPT_EMB_SHARED"):
        try:
            beta = min(1.0, max(0.0, float(override)))
        except (TypeError, ValueError):
            pass
    if beta >= 1.0:
        return 1.0
    try:
        t0 = datetime.datetime.fromisoformat(
            _EMB_SHARED_AT.replace("Z", "+00:00")).timestamp() * 1000.0
        if created_ms is None or float(created_ms) < t0:
            return 1.0
    except (TypeError, ValueError):
        return 1.0
    return beta


def _wte_row_mean(model, rows=8192):
    """Mean over the rows of wte.weight, chunked so no 0.9 GB temporary is built.

    Accumulated in fp64 where the device supports it: MPS has no float64, and a
    151 669-row sum in fp32 would lose the low bits the projection is meant to keep.
    """
    wte = getattr(model, "wte", None)
    if wte is None:
        return None
    w = wte.weight.detach()
    acc_dtype = torch.float32 if w.device.type == "mps" else torch.float64
    acc = torch.zeros(w.shape[1], dtype=acc_dtype, device=w.device)
    for i in range(0, w.shape[0], rows):
        acc += w[i:i + rows].float().sum(0).to(acc_dtype)
    return acc / w.shape[0]


def _wte_project_step(model, m0, beta):
    """Apply only `beta` of the step's shared component; the rest of the step is unchanged."""
    if m0 is None or beta >= 1.0:
        return
    wte = getattr(model, "wte", None)
    if wte is None:
        return
    w = wte.weight
    dm = (_wte_row_mean(model) - m0) * (1.0 - beta)
    w.data.sub_(dm.to(w.dtype))
