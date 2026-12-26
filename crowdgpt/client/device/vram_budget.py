"""How much device memory the client may use: detection, shared-memory ceiling, hard cap, user override, and the budget of each further card in a multi-GPU run"""
import logging, math, os, subprocess
from contextlib import contextmanager
import torch

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, low_vram

log = logging.getLogger("client")


def install_hard_vram_cap(device, safety_gb=config.SAFETY_MARGIN_GB):
    if device is not None and device.type == "mps":
        # torch's default MPS limit is 1.7x Metal's recommended working set (above physical RAM on
        # most Macs), so an oversized batch swaps instead of raising the OOM that the degrade ladder catches.
        try:
            torch.mps.set_per_process_memory_fraction(1.0)
            return torch.mps.recommended_max_memory() / 1024**3
        except Exception as e:
            log.warning("MPS memory cap not set: %s", e); return None
    if device is None or device.type != "cuda": return None
    try:
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx); total = int(props.total_memory)
        mx250_trial = (low_vram._LOW_VRAM_INDEX == idx or (os.environ.get("CROWDGPT_MX250_RESERVE075") == "1"
                                                          and "MX250" in props.name.upper()))
        if mx250_trial:
            safety_gb = low_vram.LOW_VRAM_RESERVE_GB
        cap_bytes = max(int(config.MIN_HEADROOM_GB * 1024**3), total - int(safety_gb * 1024**3))
        frac = max(0.05, min(1.0, cap_bytes / total))
        torch.cuda.set_per_process_memory_fraction(frac, idx)
        if mx250_trial:
            log.info("MX250: CUDA limit %.0f MiB (768 MiB reserve)", cap_bytes / 1024**2)
        return cap_bytes / 1024**3
    except Exception: return None

UMA_VRAM_SHARE_DEFAULT = 0.75
MPS_AVAIL_SHARE_DEFAULT = 0.90


def _mps_available_gb():
    """Live unified RAM available to a new MPS round (free+inactive plus this process's own MPS pool)."""
    try:
        import psutil
        avail = float(psutil.virtual_memory().available)
    except Exception:
        return None
    own_mps = 0.0
    try:
        if hasattr(torch, "mps") and hasattr(torch.mps, "driver_allocated_memory"):
            own_mps = float(torch.mps.driver_allocated_memory())
    except Exception:
        pass
    return max(0.0, (avail + own_mps) / 1024**3)

def _uma_ram_ceiling_gb(idx, total_bytes):
    """System-RAM ceiling for a unified-memory GPU, or None for discrete cards.

    On an APU the VRAM pool *is* system RAM, so `mem_get_info` reports the whole
    machine as free VRAM. Measured on a 30.5 GB Strix Halo (gfx1150): the naive
    budget was 30.34 GB of 32 GB and `recommend_batch_size` picked 16, leaving
    nothing for the compositor. Cap the budget by a share of physical RAM.
    """
    integrated = False
    try: integrated = bool(getattr(torch.cuda.get_device_properties(idx), "is_integrated", False))
    except Exception: pass
    try:
        import psutil
        total_ram = float(psutil.virtual_memory().total)
    except Exception: return None
    if not integrated:
        # Only treat a card as unified-memory when torch says so, or it is a known gfx115x APU.
        # A size heuristic (VRAM >= 0.9 x RAM) wrongly capped discrete cards on low-RAM PCs.
        try: integrated = str(torch.cuda.get_device_properties(idx).gcnArchName or "").startswith("gfx115")
        except Exception: pass
    if not integrated: return None
    share = UMA_VRAM_SHARE_DEFAULT
    try: share = float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)
    except Exception: pass
    share = max(0.4, min(1.0, share))
    return total_ram * share / 1024**3

def _cuda_budget_gb(idx):
    """(GB a CUDA/ROCm card can give to training, whether that memory is shared with the system)."""
    fb, tb = torch.cuda.mem_get_info(idx)
    total_gb = tb / 1024**3; free_gb = fb / 1024**3
    usable = max(0.25, min(total_gb, free_gb) - config.SAFETY_MARGIN_GB - config.ALLOCATOR_RESERVE_GB)
    ceiling = _uma_ram_ceiling_gb(idx, tb)
    if ceiling is not None: usable = max(0.25, min(usable, ceiling - config.SAFETY_MARGIN_GB))
    return round(usable, 2), ceiling is not None

def _xpu_budget_gb(idx):
    total = int(torch.xpu.get_device_properties(idx).total_memory); free = total
    try: free, _t = torch.xpu.mem_get_info(idx)
    except Exception: pass
    total_gb, free_gb = total / 1024**3, int(free) / 1024**3
    return round(max(0.25, min(total_gb, free_gb) - config.SAFETY_MARGIN_GB - config.ALLOCATOR_RESERVE_GB), 2)

@contextmanager
def _card_budget(device):
    """Plan a model for another card of this computer with that card's own free VRAM (and the same VRAM limit).
    memory_config describes the first card; its budget is back when the block ends."""
    memory_config = device_state.memory_config
    first = memory_config.get("ram_gb")
    try:
        own = _xpu_budget_gb(device.index) if device.type == "xpu" else _cuda_budget_gb(device.index)[0]
        cap = float(memory_config.get("cap_gb") or 0.0)
        memory_config["ram_gb"] = min(own, cap) if cap > 0 else own
    except Exception as e: log.warning(f"[VRAM] could not read the memory of {device}: {e}; using the first card's budget")
    try: yield
    finally: memory_config["ram_gb"] = first

def auto_detect_vram_budget():
    if device_state.train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
        try:
            idx = device_state.train_device.index if device_state.train_device is not None and device_state.train_device.index is not None else 0
            usable, unified = _cuda_budget_gb(idx)
            device_state.memory_config.update({"ram_gb": usable, "is_auto_detected": True, "unified": unified}); return
        except Exception: pass
    if device_state.train_backend == "MPS":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()
            total_gb = int(out) / 1024**3
            share = UMA_VRAM_SHARE_DEFAULT
            try: share = max(0.4, min(1.0, float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)))
            except ValueError: pass
            ceiling_gb = total_gb * share
            # Metal's recommended working set is the most the GPU can hold without paging (~78% of RAM).
            try: ceiling_gb = min(ceiling_gb, torch.mps.recommended_max_memory() / 1024**3)
            except Exception as e: log.warning("MPS recommended_max_memory unavailable: %s", e)
            # Also bound by live available unified RAM so open desktop apps or other workloads
            # trigger more activation checkpointing instead of silently thrashing macOS swap.
            # CROWDGPT_MPS_AVAIL_SHARE=0 disables the live-available cap.
            avail_share = MPS_AVAIL_SHARE_DEFAULT
            try:
                raw_as = os.environ.get("CROWDGPT_MPS_AVAIL_SHARE", "").strip()
                if raw_as:
                    parsed_as = float(raw_as)
                    if math.isfinite(parsed_as):
                        avail_share = max(0.0, min(1.0, parsed_as))
            except ValueError:
                pass
            if avail_share > 0.0:
                avail_gb = _mps_available_gb()
                if avail_gb is not None:
                    ceiling_gb = min(ceiling_gb, min(total_gb, avail_gb) * avail_share)
            usable = max(0.5, ceiling_gb - config.SAFETY_MARGIN_GB)
            device_state.memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True}); return
        except Exception: pass
    if device_state.train_backend == "XPU":
        try:
            idx = device_state.train_device.index if device_state.train_device is not None and device_state.train_device.index is not None else 0
            device_state.memory_config.update({"ram_gb": _xpu_budget_gb(idx), "is_auto_detected": True}); return
        except Exception: pass
    if device_state.train_backend == "DIRECTML": device_state.memory_config.update({"ram_gb": 1.5, "is_auto_detected": True}); return
    try:
        import psutil
        usable = max(0.5, psutil.virtual_memory().available / 1024**3 - config.SAFETY_MARGIN_GB)
        device_state.memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True})
    except Exception: pass

def apply_vram_override(user_gb=0.0):
    if "auto_gb" not in device_state.memory_config: return
    auto = float(device_state.memory_config["auto_gb"]); cap, src = 0.0, ""
    try:
        if user_gb and float(user_gb) > 0: cap, src = float(user_gb), "UI"
        else:
            v = os.environ.get("CROWDGPT_VRAM_GB", "").strip()
            if v: src = "CROWDGPT_VRAM_GB"
            else:
                v = os.environ.get("CROWDBPT_VRAM_GB", "").strip()
                if v: src = "CROWDBPT_VRAM_GB (deprecated)"
            if v and float(v) > 0: cap = float(v)
    except ValueError: pass
    new = min(auto, cap) if cap > 0 else auto
    device_state.memory_config["ram_gb"] = round(new, 2); device_state.memory_config["cap_gb"] = cap
    if cap > 0: device_state.memory_config["is_auto_detected"] = False
