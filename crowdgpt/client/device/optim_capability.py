"""Whether 8-bit AdamW (bitsandbytes) works here, and which optimizer the client will use."""

import os

import torch

from crowdgpt.client.device import accel, device_state, hwprobe


def has_bitsandbytes():
    """`import bitsandbytes` loads native CUDA libs and holds the GIL for
    seconds; in GUI mode the child process already answered this."""
    d = hwprobe._HW_PROBE.get("data")
    if d is not None and isinstance(d.get("bnb"), bool):
        return bool(d["bnb"])
    if device_state._GUI_MODE:
        # No verdict yet: report the conservative answer instead of importing here, so the
        # header cannot claim 8bit in one environment and the probe deny it in another.
        return False
    try:
        import bitsandbytes  # noqa: F401 - availability probe

        return True
    except Exception:
        return False


_BNB_SELFTEST = None


def _bnb_optimizer_works():
    """Import is not enough on ROCm: AdamW8bit must actually update a tensor.
    The child process runs that self-test; only fall back inline without it."""
    global _BNB_SELFTEST
    if _BNB_SELFTEST is not None:
        return _BNB_SELFTEST
    if os.environ.get("CROWDGPT_DISABLE_BNB") == "1":
        _BNB_SELFTEST = False
        return False
    d = hwprobe._HW_PROBE.get("data")
    if d is not None and isinstance(d.get("bnb8"), bool):
        _BNB_SELFTEST = bool(d["bnb8"])
        return _BNB_SELFTEST
    if device_state._GUI_MODE:
        # The child probe owns this verdict; until it lands, do not run a CUDA self-test in
        # the window process and do not cache an answer that may contradict the probe.
        return False
    try:
        import bitsandbytes as bnb

        if not hasattr(bnb, "optim") or not hasattr(bnb.optim, "AdamW8bit"):
            _BNB_SELFTEST = False
            return False
        if not torch.cuda.is_available():
            _BNB_SELFTEST = False
            return False
        if getattr(torch.version, "hip", None):
            try:
                current = torch.cuda.current_device()
            except Exception:
                current = 0
            if not accel._check_arch_compat(current)[0]:
                _BNB_SELFTEST = False
                return False
        p = torch.nn.Parameter(torch.ones(8, device="cuda"))
        before = p.detach().clone()
        opt = bnb.optim.AdamW8bit([p], lr=0.1)
        p.grad = torch.ones_like(p)
        opt.step()
        _BNB_SELFTEST = not torch.allclose(before, p.detach())
    except Exception:
        _BNB_SELFTEST = False
    return bool(_BNB_SELFTEST)


_MPS_8BIT_SELFTEST = None


def _mps_optimizer_8bit_works():
    """True when the Metal blockwise 8-bit AdamW kernel is enabled and MPS is available."""
    global _MPS_8BIT_SELFTEST
    raw = (os.environ.get("CROWDGPT_MPS_ADAMW8BIT") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if _MPS_8BIT_SELFTEST is not None:
        return bool(_MPS_8BIT_SELFTEST)
    d = hwprobe._HW_PROBE.get("data")
    if d is not None and isinstance(d.get("available"), dict) and "mps" in d["available"]:
        ok = bool(d["available"]["mps"]) and hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader")
        _MPS_8BIT_SELFTEST = ok
        return ok
    if device_state._GUI_MODE:
        return False
    try:
        ok = bool(
            hasattr(torch, "mps")
            and hasattr(torch.mps, "compile_shader")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
    except Exception:
        ok = False
    _MPS_8BIT_SELFTEST = ok
    return ok


def _optimizer_8bit_available(backend):
    if backend == "MPS":
        return _mps_optimizer_8bit_works()
    if backend not in ("CUDA", "ROCM"):
        return False
    # Both backends go through the same verdict: an importable bitsandbytes whose AdamW8bit
    # actually updates a tensor. Import-only on CUDA is what let the header claim 8bit while
    # the probe (or the first real step) disagreed.
    return _bnb_optimizer_works()


def _predict_optim(backend, force_mode=None):
    """Returns the effective optimizer name. force_mode overrides native preference.
    - force_mode=None → native (8bit if available, else 32)
    - force_mode="adamw32" → fp32 always
    - force_mode="adamw8bit" → 8bit if available, else gracefully 32 (caller is expected to have already aborted)"""
    if force_mode == "adamw32":
        return "adamw32"
    if force_mode == "adamw8bit":
        return "adamw8bit" if _optimizer_8bit_available(backend) else "adamw32"
    # native
    return "adamw8bit" if _optimizer_8bit_available(backend) else "adamw32"


def _detect_optim_capability():
    """Returns (native, can_fp32, can_8bit). can_fp32 is always True (every backend supports fp32 AdamW).
    can_8bit is True only on CUDA/ROCm with a bitsandbytes that ships AdamW8bit."""
    native = _predict_optim(device_state.train_backend)
    can_8bit = native == "adamw8bit"
    return native, True, can_8bit
