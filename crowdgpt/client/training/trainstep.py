"""One training step: backward with out-of-memory recovery, or the attached paradigm's step."""

from pathlib import Path

import torch

from crowdgpt.client.core import config, errors, profiler
from crowdgpt.client.device import accel
from crowdgpt.client.model import kernels
from crowdgpt.client.training import cross_entropy, mtp_hook


def _step_metrics(model, loss):
    """Read the scaled objective and optional unscaled next-token CE in one transfer."""
    ce = getattr(model, "last_next_token_ce", None)
    if ce is None or getattr(model, "paradigm_obj", None) is not None:
        return float(loss.item()), None
    raw_loss, next_token_ce = torch.stack((loss.detach(), ce)).tolist()
    return raw_loss, next_token_ce


def _serial_v17_backward(model, x, y, sl, ua, ad, ls, preview, loss_chunk):
    """Accumulate one cohort batch without keeping two rows' activations live."""
    # Training windows are full, equal-length uint16 rows. Both CE and MTP
    # therefore have equal denominators across rows. Never split the context.
    rows = x.shape[0]
    total = 0.0
    ce_total = 0.0
    for i in range(rows):
        with profiler.section("step.forward"):
            loss, cards = cross_entropy._fwl(
                model,
                x[i : i + 1],
                y[i : i + 1],
                sl,
                ua,
                ad,
                ls / rows,
                preview=preview and i == 0,
                loss_chunk=loss_chunk,
            )
        if i == 0:
            first_cards = cards
        with profiler.section("step.backward"):
            loss.backward()
        total = total + loss.detach()
        row_ce = getattr(model, "last_next_token_ce", None)
        if row_ce is not None:
            ce_total = ce_total + row_ce
        del loss
    if row_ce is not None:
        model.last_next_token_ce = ce_total / rows
    return total, first_cards


def _v17_step_up_checkpointing(model, emit):
    """Tighten CrowdV17 checkpointing in stages on OOM before degrading placement.

    Stage 1 turns on loss checkpointing (frees ~5-7 GiB of logits with low overhead).
    Stage 2 checkpoints half the effective blocks when at least a quarter remains.
    Stage 3 enables full checkpointing across all effective blocks.
    Returns True if checkpointing was tightened and the batch should be retried.
    """
    eff = int(getattr(model, "effective_layers", 28))
    cur_ckpt = int(getattr(model, "ckpt_blocks", eff))
    cur_loss_ckpt = bool(getattr(model, "use_loss_ckpt", True))
    if not cur_loss_ckpt:
        model.use_loss_ckpt = True
        for p in model.parameters():
            p.grad = None
        emit("log", f"   enabled CrowdV17 loss checkpointing ({cur_ckpt}/{eff} blocks + loss); retrying same batch")
        return True
    if getattr(model, "_allow_bf16_saved_acts", False) and not getattr(model, "bf16_saved_acts", False):
        model.bf16_saved_acts = True
        for p in model.parameters():
            p.grad = None
        emit("log", "   enabled CrowdV17 bf16 saved-activation compression; retrying same batch")
        return True
    if cur_ckpt < eff:
        half = eff // 2
        min_step = max(1, eff // 4)
        next_ckpt = half if (half - cur_ckpt) >= min_step else eff
        model.ckpt_blocks = next_ckpt
        model.use_ckpt = next_ckpt > 0
        model.use_loss_ckpt = True
        for p in model.parameters():
            p.grad = None
        if next_ckpt >= eff:
            emit("log", f"   re-enabled full CrowdV17 checkpointing ({eff}/{eff} blocks + loss); retrying same batch")
        else:
            emit("log", f"   increased CrowdV17 checkpointing ({next_ckpt}/{eff} blocks + loss); retrying same batch")
        return True
    return False


def _backward_batch(model, x, y, sl, ua, ad, ls, preview, loss_chunk):
    if getattr(model, "serial_cohort_rows", False) is True:
        return _serial_v17_backward(model, x, y, sl, ua, ad, ls, preview, loss_chunk)
    with profiler.section("step.forward"):
        lo, cards = cross_entropy._fwl(model, x, y, sl, ua, ad, ls, preview=preview, loss_chunk=loss_chunk)
        if not getattr(model, "_is_crowd_v17", False):
            lo = mtp_hook._add_mtp(model, lo, x, y, loss_scale=ls)
    with profiler.section("step.backward"):
        lo.backward()
    return lo, cards


def _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit, *, window=None):
    # One list per optimiser update and replica. Keep only the CPU token tensors
    # and scalars. No graph or copy of the accumulated gradients is needed.
    v17 = getattr(model, "_is_crowd_v17", False) is True
    if not v17:
        window = None
    missing_prefix = v17 and not window and any(p.grad is not None for p in model.parameters())
    retry = False
    while True:
        try:
            if retry and window:
                # The OOM handler cleared all gradients, including earlier
                # microbatches. Replay in order, without counting tokens,
                # reporting losses or emitting the same previews twice.
                for prev_x, prev_y, prev_sl, scale in window:
                    _backward_batch(model, prev_x, prev_y, prev_sl, ua, ad, scale, False, ladder.loss_chunk)
            lo, cards = _backward_batch(model, x, y, sl, ua, ad, ls, preview, ladder.loss_chunk)
            if window is not None:
                window.append((x, y, sl, ls))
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
            if missing_prefix:
                # A caller without the previous inputs cannot safely retry.
                model.zero_grad(set_to_none=True)
                raise errors.CohortMemoryAbort(
                    "Out of memory during gradient accumulation. Skipping incomplete update."
                ) from e
            retry = True
            # Checkpointing is the cheapest rung: restore it before giving up GPU
            # residency or lowering the batch size.
            if getattr(model, "_is_crowd_v17", False) and _v17_step_up_checkpointing(model, emit):
                continue
            if not getattr(model, "use_ckpt", True) or not getattr(model, "use_loss_ckpt", True):
                model.use_ckpt = True
                model.use_loss_ckpt = True
                for p in model.parameters():
                    p.grad = None
                emit("log", "   re-enabled activation checkpointing; retrying same batch")
                continue
            # A failed backward can leave partial gradients, including sparse
            # Engram rows. Drop all of them before restarting this window.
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


def _train_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit, *, window=None):
    """Dispatch one step: paradigm-driven when one is attached, else backprop."""
    if getattr(model, "paradigm_obj", None) is not None:
        return _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit)
    return _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit, window=window)
