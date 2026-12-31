"""Monotonic gradient-noise-scale batch-size controller for Crowd-v1.8 solo/canary tasks.

Estimates the McCandlish critical batch size ``B_simple = tr(Sigma) / ||G||^2`` from
per-microbatch vs. aggregated squared gradient norms using pooled exponential moving
averages, and ratchets gradient accumulation monotonically upward (``new_acc >= accum``)
so noisy spikes never shrink the batch size mid-task.

Never alters batch layout inside paired cross-checked cohorts (only active on solo or
non-cohort runs when ``modelConfig.batchCtrlMonotonic`` is explicitly enabled).
"""
from __future__ import annotations

import math


class MonotonicNoiseBatch:
    """Monotonic gradient-noise-scale accumulation controller with NaN/Inf guards."""

    def __init__(
        self,
        tok_micro: int,
        start: int,
        lo: int = 1,
        hi: int = 16,
        ema: float = 0.8,
        warm: int = 5,
        mult: float = 1.0,
        rate: float | None = 1.5,
        monotonic: bool = True,
    ):
        self.tok = max(1, int(tok_micro))
        self.lo = max(1, int(lo))
        self.hi = max(self.lo, int(hi))
        self.ema = float(ema)
        self.warm = max(1, int(warm))
        self.mult = float(mult)
        self.rate = float(rate) if rate is not None else None
        self.monotonic = bool(monotonic)
        self.accum = min(self.hi, max(self.lo, int(start)))
        self.n = 0
        self.S: float | None = None
        self.G: float | None = None
        self.b_tok: float | None = None

    def observe(self, small_sq: float, big_sq: float, k: int) -> int:
        """Update noise-scale estimate from ``k >= 2`` microbatches and return the next ``accum``.

        - ``small_sq``: mean of ``||g_i||^2`` across the ``k`` individual microbatch gradients.
        - ``big_sq``: ``||mean(g_i)||^2`` of the accumulated gradient.
        """
        if not (math.isfinite(small_sq) and math.isfinite(big_sq)) or int(k) < 2:
            return self.accum
        kf = float(k)
        s_val = self.tok * (small_sq - big_sq) * kf / (kf - 1.0)
        g_val = big_sq - (small_sq - big_sq) / (kf - 1.0)
        if not (math.isfinite(s_val) and math.isfinite(g_val)):
            return self.accum
        self.S = s_val if self.S is None else self.ema * self.S + (1.0 - self.ema) * s_val
        self.G = g_val if self.G is None else self.ema * self.G + (1.0 - self.ema) * g_val
        self.n += 1
        if self.n < self.warm:
            return self.accum
        if not (math.isfinite(self.S) and math.isfinite(self.G) and self.G > 0.0):
            return self.accum
        b_tok = self.S / self.G
        if not math.isfinite(b_tok):
            return self.accum
        self.b_tok = b_tok
        want = round(self.mult * self.b_tok / self.tok)
        if self.rate is not None and self.rate > 1.0:
            want = min(self.accum * self.rate, max(self.accum / self.rate, want))
        new_acc = int(min(self.hi, max(self.lo, round(want))))
        if self.monotonic:
            new_acc = min(self.hi, max(self.accum, new_acc))
        self.accum = new_acc
        return self.accum

    def state_dict(self) -> dict:
        return {
            "accum": int(self.accum),
            "n": int(self.n),
            "S": self.S,
            "G": self.G,
            "b_tok": self.b_tok,
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            return
        self.accum = min(self.hi, max(self.lo, int(state.get("accum", self.accum))))
        self.n = max(0, int(state.get("n", self.n)))
        self.S = state.get("S", self.S)
        self.G = state.get("G", self.G)
        self.b_tok = state.get("b_tok", self.b_tok)


class MicroNoiseProbe:
    """Bounded-VRAM microbatch gradient noise probe (samples up to ``max_params`` resident 2-D weights).

    Captures per-microbatch squared gradient norms ``small_sq`` and accumulated ``big_sq``
    using at most ``~4 * max_params`` bytes (~32 MiB at 8M params) instead of duplicating
    all 658M model gradients.
    """

    def __init__(self, model, max_params: int = 8_000_000):
        self._params = []
        total = 0
        for name, p in model.named_parameters():
            if not p.requires_grad or p.dim() != 2:
                continue
            if "embed_tokens" in name or "lm_head" in name or "engram.table" in name:
                continue
            if total > 0 and total + p.numel() > max_params:
                continue
            self._params.append(p)
            total += int(p.numel())
            if total >= max_params:
                break
        self._prev: list | None = None
        self._small_sum = 0.0
        self._count = 0
        self._invalidated = False

    def reset(self) -> None:
        self._prev = None
        self._small_sum = 0.0
        self._count = 0
        self._invalidated = False

    def invalidate(self) -> None:
        """Mark the current accumulation window invalid (e.g. after OOM step-down or replay)."""
        self._prev = None
        self._small_sum = 0.0
        self._count = 0
        self._invalidated = True

    def after_microbatch(self, loss_scale: float) -> None:
        """Record the unscaled squared norm of the microbatch just accumulated into ``p.grad``.

        Snapshots are kept on CPU so the probe uses zero GPU VRAM and survives OOM placement
        step-downs cleanly without device-mismatch errors.
        """
        if self._invalidated:
            return
        inv_s = 1.0 / max(float(loss_scale), 1e-12)
        inv_s2 = inv_s * inv_s
        if self._prev is None:
            sq = 0.0
            snap = []
            for p in self._params:
                g = p.grad
                if g is None:
                    snap.append(None)
                else:
                    gf = g.detach().float().cpu()
                    sq += float((gf * gf).sum().item())
                    snap.append(gf.clone())
            self._prev = snap
            self._small_sum += sq * inv_s2
            self._count += 1
            return

        sq = 0.0
        for idx, p in enumerate(self._params):
            g = p.grad
            if g is None:
                continue
            gf = g.detach().float().cpu()
            prev = self._prev[idx]
            if prev is None:
                diff = gf
                self._prev[idx] = gf.clone()
            else:
                diff = gf - prev
                prev.copy_(gf)
            sq += float((diff * diff).sum().item())
        self._small_sum += sq * inv_s2
        self._count += 1

    def parts(self, accum_count: int) -> tuple[float, float]:
        """Return ``(mean_small_sq, big_sq)`` for the completed accumulation window."""
        if self._invalidated or self._count < 2 or accum_count < 2 or self._prev is None:
            self.reset()
            return float("nan"), float("nan")
        small_mean = self._small_sum / float(self._count)
        big_sq = 0.0
        for p in self._params:
            if p.grad is not None:
                gf = p.grad.detach().float().cpu()
                big_sq += float((gf * gf).sum().item())
        self.reset()
        return small_mean, big_sq

