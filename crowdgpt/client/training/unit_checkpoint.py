"""Opt-in mid-task checkpoint of model, optimizers and counters."""
import logging, os, re, time
import torch

from crowdgpt.client.core import storage
from crowdgpt.client.training import adamw

log = logging.getLogger("client")

# Resume files of other tasks older than this are dropped: a task cut off by the end of its round is
# not served again, and its file (a full state dict) would otherwise stay on disk for good.
STALE_AFTER_S = 12 * 3600


class UnitCheckpoint:
    """Opt-in mid-unit resume: model + optimizer + counters every N steps.

    Off by default because a full state dict is ~1.4 GB. Enable with
    CROWDGPT_UNIT_CHECKPOINT_EVERY=<steps>; a checkpoint is keyed by task id and
    removed once the delta is handed to the uploader.
    """
    def __init__(self, task_id, every):
        safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(task_id))[:120]
        self.path = storage._state_dir() / "unit_resume" / f"{safe}.pt"
        self.every = max(0, int(every))
        self._last = 0

    @classmethod
    def from_env(cls, task_id):
        try: every = int(os.environ.get("CROWDGPT_UNIT_CHECKPOINT_EVERY", "0") or 0)
        except ValueError: every = 0
        uck = cls(task_id, every)
        uck.prune_stale()
        return uck

    def prune_stale(self, max_age_s=STALE_AFTER_S):
        """Delete other tasks' resume files (and left-over .tmp files) not written for max_age_s."""
        try: entries = list(self.path.parent.iterdir())
        except OSError: return
        cutoff = time.time() - max_age_s
        for f in entries:
            if f == self.path or f.suffix not in (".pt", ".tmp"): continue
            try:
                if f.stat().st_mtime < cutoff: f.unlink()
            except OSError as e: log.warning(f"Could not delete old unit checkpoint {f}: {e}")

    @property
    def enabled(self): return self.every > 0

    def load(self, model, optimizers):
        if not self.enabled or not self.path.exists(): return None
        applied = False
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=False)
            model_state = state["model"]
            if isinstance(optimizers[0], adamw._MultiOpt): optimizers[0].check_state_dict(state["optim_base"])
            applied = True   # a failure from here on can leave a partial restore, so the round must stop
            model.load_state_dict(model_state, strict=False)
            for opt, key in zip(optimizers, ("optim_base", "optim_engram")):
                opt.load_state_dict(state[key])
            counters = state.get("counters") or {}
            # Count from the resumed step so the file we just loaded is not written again at once.
            self._last = int(counters.get("micro_step", 0))
            return counters
        except Exception as e:
            self.clear()
            if applied: raise RuntimeError(f"Unit checkpoint application failed: {e}") from e
            log.warning(f"Unit checkpoint load failed ({e}); starting the unit over")
            return None

    def maybe_save(self, model, optimizers, *, micro_step, tt, loss_sum, loss_sq, loss_count, opt_steps=0,
                   next_token_ce=None):
        if not self.enabled or micro_step - self._last < self.every: return
        self._last = micro_step
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            torch.save({"schema": "ng-unit-1", "model": model.state_dict(),
                        "optim_base": optimizers[0].state_dict(),
                        "optim_engram": optimizers[1].state_dict(),
                        "counters": {"micro_step": int(micro_step), "tokens": int(tt),
                                     "loss_sum": float(loss_sum), "loss_sq": float(loss_sq),
                                     "loss_count": int(loss_count), "opt_steps": int(opt_steps),
                                     **({"next_token_ce": next_token_ce} if next_token_ce else {})}},
                       tmp)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning(f"Unit checkpoint save failed: {e}")
            try: tmp.unlink()
            except OSError: pass

    def clear(self):
        try: self.path.unlink(missing_ok=True)
        except OSError as e: log.warning(f"Could not delete unit checkpoint {self.path}: {e}")
