"""The out-of-memory ladder: the placements to fall back to, in order."""

from crowdgpt.client.core import config, errors
from crowdgpt.client.device import accel, offload_plan


def _oom_rung_changes_placement(stage):
    """Rungs 4/5 only shrink the loss chunk; rebuilding Adam would lose its moments."""
    return int(stage) not in (4, 5)


class DegradeLadder:
    def __init__(self, model, on_step_down=None, *, allow_cpu_fallback=True):
        self.allow_cpu_fallback = allow_cpu_fallback
        self.model = model
        self.stage = 0
        base_chunk = getattr(model, "loss_chunk_hint", config.LOSS_CHUNK)
        self.loss_chunk = min(base_chunk, 128) if model.backend_name == "ROCM" else base_chunk
        self.on_step_down = on_step_down

    def step_down(self, emit) -> bool:
        m = self.model
        while True:
            self.stage += 1
            s = self.stage
            if s == 1:
                if not m.head_on_gpu:
                    continue
                if not offload_plan._ladder_host_ram_ok(m, False, m.gpu_layers, emit):
                    emit("log", "   host-RAM guard: rung 1 would exceed the RAM reserve; skipping")
                    continue
                emit("log", "🔻 VRAM rung 1: head weights → system RAM")
                m.force_head_cpu()
            elif s == 2:
                if m.gpu_layers <= 0:
                    continue
                cur, nxt = m.gpu_layers, m.gpu_layers // 2
                n_total_blocks = len(getattr(m, "blocks", ())) or config.N_LAYERS
                if not offload_plan._ladder_host_ram_ok(m, bool(m.head_on_gpu) and nxt >= n_total_blocks, nxt, emit):
                    emit("log", "   host-RAM guard: rung 2 would exceed the RAM reserve; skipping")
                    continue
                emit("log", f"🔻 VRAM rung 2: resident blocks {cur} → {nxt}")
                m.set_gpu_layers(nxt)
            elif s == 3:
                if m.gpu_layers <= 0:
                    continue
                if not offload_plan._ladder_host_ram_ok(m, False, 0, emit):
                    emit("log", "   host-RAM guard: rung 3 would exceed the RAM reserve; skipping")
                    continue
                emit("log", "🔻 VRAM rung 3: all blocks streamed")
                m.set_gpu_layers(0)
            elif s == 4:
                old, new = self.loss_chunk, max(32, self.loss_chunk // 2)
                if new == old:
                    continue
                self.loss_chunk = new
                emit("log", f"🔻 VRAM rung 4: LOSS_CHUNK {old} → {new}")
            elif s == 5:
                old, new = self.loss_chunk, max(16, self.loss_chunk // 2)
                if new == old:
                    continue
                self.loss_chunk = new
                emit("log", f"🔻 VRAM rung 5: LOSS_CHUNK {old} → {new}")
            elif s == 6:
                if m.main_device.type == "cpu":
                    return False
                if not self.allow_cpu_fallback:
                    raise errors.CohortMemoryAbort(
                        "GPU memory exhausted. This cohort cannot switch to CPU during a round."
                    )
                if not offload_plan._ladder_host_ram_ok(m, False, 0, emit, engram_on_gpu=False):
                    emit("log", "   host-RAM guard: rung 6 (CPU-only) would exceed the RAM reserve; skipping")
                    continue
                emit("log", "🔻 VRAM rung 6: hard fallback — CPU-only")
                m.to_cpu_only()
                self.loss_chunk = 16
            else:
                return False
            break
        if self.on_step_down is not None:
            try:
                self.on_step_down(self)
            except errors.CohortAbort:
                raise
            except Exception:
                pass
        accel._clear_accel_cache(m.accel_device)
        return True
