"""BF16 saved-activation compression for FP32 training (e.g. Apple Silicon MPS).

On backends that train in FP32 (such as Apple Silicon M1 where BF16 matrix multiplies are
emulated at half speed), forward and backward compute stay in FP32 while large contiguous
activation tensors saved by un-checkpointed blocks are stored in ``bfloat16`` via
``torch.autograd.graph.saved_tensors_hooks``:

- Same 8-bit exponent range as FP32 (no overflow/NaN risk, no ``GradScaler`` needed).
- Cuts saved activation memory by ~32–50% (~12.8 GiB on Crowd-v1.7 661M at ``bs=2, sl=4096``),
  letting 20–64 GB Macs run with far fewer checkpointed blocks for a net speedup.
- Scoped strictly to un-checkpointed blocks so ``torch.utils.checkpoint(use_reentrant=False)``
  (which uses its own internal ``saved_tensors_hooks``) is never interfered with and never
  wastes bandwidth packing/unpacking short-lived recomputed activations.
- Keeps small / numerically sensitive tensors (< 4 MiB: RMSNorm stats, FlashAttention LSE,
  DeltaNet alpha/beta/decays) and non-contiguous views (preserving Inductor stride invariants)
  in exact FP32, and skips already-resident model parameters/buffers.
- Disabled automatically when autocast is active, when the model already fits uncheckpointed
  in FP32, or during strict ``fp32`` cross-check cohorts.

Control via ``CROWDGPT_BF16_SAVED_ACTS=auto|1|0`` (default ``auto``).
"""

import contextlib
import itertools
import os

import torch
from torch import nn

# Compress tensors >= 4 MiB in FP32 (1M float32 elements). This captures ~98-99% of saved
# transformer/MLP/DeltaNet activations while keeping small sensitive tensors (LSE, rstd,
# DeltaNet alpha/beta/decay, biases) in exact FP32 and avoiding small-kernel launch overhead.
MIN_NUMEL = 1 << 20  # 1,048,576 float32 elements = 4 MiB

_TRUE_VALS = ("1", "true", "yes", "on")
_FALSE_VALS = ("0", "false", "no", "off")


def env_mode():
    """Return ``'on'``, ``'off'``, or ``'auto'`` from ``CROWDGPT_BF16_SAVED_ACTS``."""
    raw = (os.environ.get("CROWDGPT_BF16_SAVED_ACTS") or "auto").strip().lower()
    if raw in _TRUE_VALS:
        return "on"
    if raw in _FALSE_VALS:
        return "off"
    return "auto"


def _has_hooks():
    return (
        hasattr(torch, "autograd")
        and hasattr(torch.autograd, "graph")
        and hasattr(torch.autograd.graph, "saved_tensors_hooks")
        and hasattr(torch, "bfloat16")
    )


def device_supports_bf16_storage(device):
    """True when ``device`` can store ``bfloat16`` tensors cleanly (not meta/DirectML)."""
    if device is None:
        return False
    dtype_str = getattr(device, "type", None)
    return dtype_str in ("mps", "cuda", "xpu", "cpu")


def should_allow(device, act_bytes, *, allow_bf16_saved_acts=True):
    """Whether ``bf16`` saved-activation compression is eligible for this build/round.

    Always returns ``False`` when ``allow_bf16_saved_acts`` is ``False`` (e.g. a strict
    ``fp32`` cross-check cohort), when autocast is already using 2-byte activations, or when
    explicitly disabled via ``CROWDGPT_BF16_SAVED_ACTS=0``. In ``auto`` mode it targets MPS.
    """
    if not allow_bf16_saved_acts or not _has_hooks():
        return False
    mode = env_mode()
    if mode == "off":
        return False
    if int(act_bytes or 4) <= 2:
        return False
    if not device_supports_bf16_storage(device):
        return False
    if mode == "on":
        return True
    return getattr(device, "type", None) == "mps"


def resident_storage_ptrs(model):
    """Data pointers of all resident parameters and buffers (never duplicated/compressed)."""
    ptrs = set()
    for t in itertools.chain(model.parameters(), model.buffers()):
        try:
            if t.device.type != "meta":
                ptrs.add(t.untyped_storage().data_ptr())
        except Exception:  # noqa: BLE001, S110 - skip tensors without accessible storage
            pass
    return ptrs


def context(model, ua=False, *, skip_ptrs=None, min_numel=MIN_NUMEL):
    """Context manager compressing eligible FP32 saved activations to ``bfloat16``."""
    if ua or not getattr(model, "bf16_saved_acts", False) or not _has_hooks():
        return contextlib.nullcontext()
    if env_mode() == "off":
        return contextlib.nullcontext()
    dev = getattr(model, "main_device", None)
    if not device_supports_bf16_storage(dev):
        return contextlib.nullcontext()
    dev_type = dev.type
    ptrs = resident_storage_ptrs(model) if skip_ptrs is None else skip_ptrs
    threshold = int(min_numel)

    def _pack(t):
        if (
            isinstance(t, nn.Parameter)
            or not t.is_floating_point()
            or t.dtype != torch.float32
            or t.device.type != dev_type
            or not t.is_contiguous()
            or t.numel() < threshold
            or t.untyped_storage().data_ptr() in ptrs
        ):
            return (False, t)
        return (True, t.to(torch.bfloat16))

    def _unpack(packed):
        is_bf16, t = packed
        return t.to(torch.float32) if is_bf16 else t

    return torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)
