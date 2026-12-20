"""One training step: backward with out-of-memory recovery, or the attached paradigm's step."""

from pathlib import Path

import torch

from crowdgpt.client.core import config, errors, profiler
from crowdgpt.client.device import accel
from crowdgpt.client.model import kernels
from crowdgpt.client.training import cross_entropy, mtp_hook


def _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    while True:
        try:
            with profiler.section("step.forward"):
                lo, cards = cross_entropy._fwl(
                    model, x, y, sl, ua, ad, ls, preview=preview, loss_chunk=ladder.loss_chunk
                )
                if not getattr(model, "_is_crowd_v17", False):
                    lo = mtp_hook._add_mtp(model, lo, x, y, loss_scale=ls)
            with profiler.section("step.backward"):
                lo.backward()
            if getattr(model, "_mx250_stream_reported", False) and not getattr(model, "_mx250_micro_reported", False):
                emit("log", "MX250 first micro-step OK: forward and backward completed.")
                model._mx250_micro_reported = True
            return lo, cards
        except RuntimeError as e:
            if not accel._is_oom(e):
                raise
            emit("log", f"💥 OOM detected: {str(e).splitlines()[0]}")
            accel._clear_accel_cache(model.accel_device)
            if kernels._MX250_ATTN_DEVICE is not None:
                import traceback

                for frame in traceback.extract_tb(e.__traceback__)[-8:]:
                    emit(
                        "log",
                        f"MX250 OOM location: {Path(frame.filename).name}:{frame.lineno} {frame.name}: {frame.line or ''}",
                    )
                raise errors.CohortAbort(
                    "MX250: CUDA memory exhausted; stopping this round before an incomplete update."
                ) from e
            # Checkpointing is the cheapest rung: restore it before giving up GPU
            # residency or lowering the batch size.
            if getattr(model, "_is_crowd_v17", False):
                eff = int(getattr(model, "effective_layers", 28))
                if int(getattr(model, "ckpt_blocks", eff)) < eff or not getattr(model, "use_loss_ckpt", True):
                    model.ckpt_blocks = eff
                    model.use_ckpt = True
                    model.use_loss_ckpt = True
                    for p in model.parameters():
                        p.grad = None
                    emit(
                        "log",
                        f"   re-enabled full CrowdV17 checkpointing ({eff}/{eff} blocks + loss); retrying same batch",
                    )
                    continue
            if not getattr(model, "use_ckpt", True) or not getattr(model, "use_loss_ckpt", True):
                model.use_ckpt = True
                model.use_loss_ckpt = True
                for p in model.parameters():
                    p.grad = None
                emit("log", "   re-enabled activation checkpointing; retrying same batch")
                continue
            # A backward that died mid-flight can leave partially written grads. Drop every
            # parameter's grad (including sparse engram rows) before retrying; optimizers keep
            # their Adam moments, so no rebuild is needed. This also discards grads accumulated
            # earlier in the window — correctness beats reusing a contaminated accumulator.
            for p in model.parameters():
                p.grad = None
            if not ladder.step_down(emit):
                emit("log", "💀 OOM even at CPU-only")
                raise
            emit("log", f"   retrying same batch at ladder stage {ladder.stage}")


def _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit):
    """One step through the attached paradigm, with the same OOM ladder as backprop.

    The paradigm owns credit assignment, so this is the seam where a foreign
    method plugs into the round loop: ``_fwl``'s single whole-trunk backward is
    only the backprop case.
    """
    par = getattr(model, "paradigm_obj", None)
    if par is None:
        return _train_step_safe(model, x, y, sl, ua, ad, ls, False, ladder, emit)
    chunk = getattr(ladder, "loss_chunk", config.LOSS_CHUNK)
    while True:
        try:
            if ua:
                with torch.autocast(device_type=model.main_device.type, dtype=ad):
                    loss = par.step(model, x, y, loss_scale=ls, loss_chunk=chunk)
            else:
                loss = par.step(model, x, y, loss_scale=ls, loss_chunk=chunk)
            return torch.tensor(float(loss)), []
        except RuntimeError as e:
            if not accel._is_oom(e):
                raise
            if emit:
                emit("log", f"💥 OOM in paradigm {par.name}; walking the degrade ladder")
            accel._clear_accel_cache(model.accel_device)
            for prm in model.parameters():
                prm.grad = None
            if not getattr(model, "use_ckpt", True):
                model.use_ckpt = True
                continue
            if not ladder.step_down(emit):
                raise


def _train_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    """Dispatch one step: paradigm-driven when one is attached, else backprop."""
    if getattr(model, "paradigm_obj", None) is not None:
        return _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit)
    return _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit)
