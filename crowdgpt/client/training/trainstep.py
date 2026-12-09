"""One training step: backward with the out-of-memory degrade ladder, or the attached paradigm's step."""
from pathlib import Path
import torch

from ..core import errors, config
from ..device import hardware
from ..model import kernels
from . import cross_entropy, mtp_hook


def _oom_rung_changes_placement(stage):
    """Rungs 4/5 only shrink the loss chunk; rebuilding Adam would lose its moments."""
    return int(stage) not in (4, 5)

class DegradeLadder:
    def __init__(self, model, on_step_down=None, *, allow_cpu_fallback=True):
        self.allow_cpu_fallback = allow_cpu_fallback
        self.model = model; self.stage = 0
        base_chunk = getattr(model, 'loss_chunk_hint', config.LOSS_CHUNK)
        self.loss_chunk = min(base_chunk, 128) if model.backend_name == "ROCM" else base_chunk
        self.on_step_down = on_step_down
    def step_down(self, emit) -> bool:
        m = self.model
        while True:
            self.stage += 1; s = self.stage
            if s == 1:
                if not m.head_on_gpu: continue
                emit('log', "🔻 VRAM rung 1: head weights → system RAM"); m.force_head_cpu()
            elif s == 2:
                if m.gpu_layers <= 0: continue
                cur, nxt = m.gpu_layers, m.gpu_layers // 2
                emit('log', f"🔻 VRAM rung 2: resident blocks {cur} → {nxt}"); m.set_gpu_layers(nxt)
            elif s == 3:
                if m.gpu_layers <= 0: continue
                emit('log', "🔻 VRAM rung 3: all blocks streamed"); m.set_gpu_layers(0)
            elif s == 4:
                old, new = self.loss_chunk, max(32, self.loss_chunk // 2)
                if new == old: continue
                self.loss_chunk = new; emit('log', f"🔻 VRAM rung 4: LOSS_CHUNK {old} → {new}")
            elif s == 5:
                old, new = self.loss_chunk, max(16, self.loss_chunk // 2)
                if new == old: continue
                self.loss_chunk = new; emit('log', f"🔻 VRAM rung 5: LOSS_CHUNK {old} → {new}")
            elif s == 6:
                if m.main_device.type == 'cpu': return False
                if not self.allow_cpu_fallback:
                    raise errors.CohortAbort("GPU memory exhausted. This cohort cannot switch to CPU during a round.")
                emit('log', "🔻 VRAM rung 6: hard fallback — CPU-only"); m.to_cpu_only(); self.loss_chunk = 16
            else: return False
            break
        if self.on_step_down is not None:
            try: self.on_step_down(self)
            except errors.CohortAbort: raise
            except Exception: pass
        hardware._clear_accel_cache(m.accel_device); return True

def _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    while True:
        try:
            lo, cards = cross_entropy._fwl(model, x, y, sl, ua, ad, ls, preview=preview, loss_chunk=ladder.loss_chunk)
            lo = mtp_hook._add_mtp(model, lo, x, y, loss_scale=ls)
            lo.backward()
            if getattr(model, "_mx250_stream_reported", False) and not getattr(model, "_mx250_micro_reported", False):
                emit("log", "MX250 first micro-step OK: forward and backward completed.")
                model._mx250_micro_reported = True
            return lo, cards
        except RuntimeError as e:
            if not hardware._is_oom(e): raise
            emit('log', f"💥 OOM detected: {str(e).splitlines()[0]}"); hardware._clear_accel_cache(model.accel_device)
            if kernels._MX250_ATTN_DEVICE is not None:
                import traceback
                for frame in traceback.extract_tb(e.__traceback__)[-8:]:
                    emit('log', f"MX250 OOM location: {Path(frame.filename).name}:{frame.lineno} {frame.name}: {frame.line or ''}")
                raise errors.CohortAbort("MX250: CUDA memory exhausted; stopping this round before an incomplete update.") from e
            # Checkpointing is the cheapest rung: restore it before giving up GPU
            # residency or lowering the batch size.
            if not getattr(model, 'use_ckpt', True) or not getattr(model, 'use_loss_ckpt', True):
                model.use_ckpt = True
                model.use_loss_ckpt = True
                for p in model.parameters(): p.grad = None
                emit('log', "   re-enabled activation checkpointing; retrying same batch")
                continue
            # A backward that died mid-flight can leave partially written grads. Drop every
            # parameter's grad (including sparse engram rows) before retrying; optimizers keep
            # their Adam moments, so no rebuild is needed. This also discards grads accumulated
            # earlier in the window — correctness beats reusing a contaminated accumulator.
            for p in model.parameters(): p.grad = None
            if not ladder.step_down(emit): emit('log', "💀 OOM even at CPU-only"); raise
            emit('log', f"   retrying same batch at ladder stage {ladder.stage}")


def _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit):
    """One step through the attached paradigm, with the same OOM ladder as backprop.

    The paradigm owns credit assignment, so this is the seam where a foreign
    method plugs into the round loop: ``_fwl``'s single whole-trunk backward is
    only the backprop case.
    """
    par = getattr(model, "paradigm_obj", None)
    if par is None: return _train_step_safe(model, x, y, sl, ua, ad, ls, False, ladder, emit)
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
            if not hardware._is_oom(e): raise
            if emit: emit('log', f"💥 OOM in paradigm {par.name}; walking the degrade ladder")
            hardware._clear_accel_cache(model.accel_device)
            for prm in model.parameters(): prm.grad = None
            if not getattr(model, 'use_ckpt', True):
                model.use_ckpt = True; continue
            if not ladder.step_down(emit): raise


def _train_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    """Dispatch one step: paradigm-driven when one is attached, else backprop."""
    if getattr(model, "paradigm_obj", None) is not None:
        return _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit)
    return _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit)
