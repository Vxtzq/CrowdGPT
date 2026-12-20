"""Guarded optimizer step: never let NaN or Inf reach the weights or the upload."""

import logging

import torch

from crowdgpt.client.core import errors
from crowdgpt.client.training import gradients, projection, warmup

log = logging.getLogger("client")


NONFINITE_STEP_LIMIT = 3


class _NonFiniteGuard:
    """Never let NaN/Inf reach the weights, and never upload them.

    The coordinator answers a delta containing NaN or Inf by banning the whole sending subnet
    for 24 hours (`ban_subnet(..., "submitted NaN/Inf delta")`), so one overflow on one machine
    locks out everyone behind the same /24 or CGNAT. Before this guard a single non-finite
    micro-batch was clipped to NaN, stepped into every weight, trained on for the rest of the
    task and uploaded. The clipped norm is already computed, so checking it costs one sync per
    optimizer step: a non-finite step is skipped (grads dropped, Adam moments untouched), and
    after NONFINITE_STEP_LIMIT of them the task is abandoned instead of burning the rest of it.
    """

    def __init__(self, limit=NONFINITE_STEP_LIMIT, warmup_steps=0, base_lr=None, eng_lr=None):
        self.limit = int(limit)
        self.skipped = 0
        self.applied = 0
        self.warmup_steps = max(0, int(warmup_steps or 0))
        self.base_lr = float(base_lr) if base_lr is not None else None
        self.eng_lr = float(eng_lr) if eng_lr is not None else self.base_lr

    def step(self, model, ob, oe, emit=None, micro_step=0, emb_shared=None):
        """Clip and step both optimizers if the gradients are finite. False → abandon the task."""
        active = getattr(model, "_mx250_stream_reported", False)
        if active:
            from crowdgpt.client.training.lowmem.mx250 import budget

            def phase(label):
                torch.cuda.synchronize(model.main_device)
                log.info("MX250 Update %d: %s", micro_step, label)

            phase("memory planning")
            try:
                disk, chunk = budget.plan_update(ob, oe, model.main_device)
            except budget.BudgetError as exc:
                raise errors.CohortAbort(str(exc)) from exc
            phase("gradient norm")
        gn = gradients._clip_base_grads(model)
        if (gn is None or bool(torch.isfinite(gn))) and gradients._engram_grads_finite(model):
            if self.warmup_steps > 0 and self.base_lr is not None:
                scale = warmup._warmup_lr_scale(self.applied, self.warmup_steps)
                warmup._set_optimizers_lr(ob, oe, self.base_lr * scale, self.eng_lr * scale)
            beta = projection._EMB_SHARED if emb_shared is None else emb_shared
            if active:
                phase("gradients checked, row mean before update")
            _m0 = projection._wte_row_mean(model) if beta < 1.0 else None
            if active:
                for opt in ob.opts:
                    if budget.is_cpu_adam(opt):
                        phase("CPU AdamW")
                        budget.step_cpu(opt, disk, chunk)
                    else:
                        phase(type(opt).__name__ + " " + str(opt.param_groups[0]["params"][0].device))
                        opt.step()
                phase("base update done")
            else:
                ob.step()
            ob.zero_grad(set_to_none=True)
            if beta < 1.0:
                projection._wte_project_step(model, _m0, beta)
                wte = getattr(model, "wte", None)
                if wte is not None and hasattr(ob, "sync_param"):
                    ob.sync_param(wte.weight)
            if active:
                phase("Engram update")
            oe.step()
            oe.zero_grad(set_to_none=True)
            if active:
                phase("weight update complete")
            self.applied += 1
            return True
        self.skipped += 1
        ob.zero_grad(set_to_none=True)
        oe.zero_grad(set_to_none=True)
        if emit:
            emit(
                "log",
                f"⚠️ Non-finite gradients at micro-step {micro_step}: optimizer step skipped "
                f"({self.skipped}/{self.limit})",
            )
        return self.skipped < self.limit


def _weights_finite(model, chunk=1 << 24):
    """True when every parameter, engram table included, is finite. Chunked, so the CPU-resident
    engram table never needs a 350 MB boolean temporary."""
    for p in model.parameters():
        flat = p.detach().reshape(-1)
        for i in range(0, flat.numel(), chunk):
            if not bool(torch.isfinite(flat[i : i + chunk]).all()):
                return False
    return True
