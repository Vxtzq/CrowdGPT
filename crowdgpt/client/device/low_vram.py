"""Low-VRAM CUDA mode: when it turns on, its limits, and when a cohort OOM switches to it."""

import os
import torch

from crowdgpt.client.device import device_state
from crowdgpt.client.model import kernels


# Low-VRAM CUDA mode (the path first tested on the GeForce MX250): 64-query attention tiles, the tied
# vocabulary weight in RAM, chunked CPU AdamW and paged Engram moments (mx250_*.py modules).
LOW_VRAM_GB = 2.0  # the "VRAM <= 2 GB" choice turns the mode on
LOW_VRAM_AUTO_MAX_GB = 4.5  # a cohort OOM on a CUDA card up to this size switches to the mode
LOW_VRAM_RESERVE_GB = 0.75  # CUDA reserve in the mode (the stock reserve leaves too little on 2 GiB)
_LOW_VRAM_INDEX = None  # CUDA device index the mode was set up for


def _low_vram_env():
    v = os.environ.get("CROWDGPT_LOW_VRAM", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return None


def _low_vram_reason(vram_gb, device_name):
    """Why the low-VRAM mode should run on this CUDA device, or None. CROWDGPT_LOW_VRAM=0 always wins."""
    env = _low_vram_env()
    if env is False:
        return None
    if env:
        return "CROWDGPT_LOW_VRAM=1"
    if os.environ.get("CROWDGPT_MX250_ATTN64") == "1":
        return "CROWDGPT_MX250_ATTN64=1"
    try:
        gb = float(vram_gb or 0)
    except (TypeError, ValueError):
        gb = 0.0
    if 0 < gb <= LOW_VRAM_GB:
        return f"VRAM <= {LOW_VRAM_GB:g} GB selected"
    if "MX250" in str(device_name or "").upper():
        return "GeForce MX250 detected"
    return None


def _low_vram_fallback_ok():
    """True when a cohort OOM should switch this client to the low-VRAM mode for the next round:
    CUDA, mode not yet active, not disabled, and a card small enough that the OOM is not just another app."""
    if device_state.train_backend != "CUDA" or kernels._MX250_ATTN_DEVICE is not None or _low_vram_env() is False:
        return False
    try:
        idx = (
            device_state.train_device.index
            if device_state.train_device.index is not None
            else torch.cuda.current_device()
        )
        total = int(torch.cuda.get_device_properties(idx).total_memory)
    except Exception:
        return False
    return total <= LOW_VRAM_AUTO_MAX_GB * 1024**3
