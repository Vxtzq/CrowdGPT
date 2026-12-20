"""Reads how much memory the training device and this process are using, for the profiler."""

import os

import torch


def _rss():
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def snapshot(device):
    """Bytes: `allocated` and `reserved` by this process on the device, `device_used` and
    `device_total` for the whole device, `rss` of the process. Keys the backend cannot give are left out."""
    out = {}
    try:
        kind = getattr(device, "type", "cpu")
        if kind == "cuda" and torch.cuda.is_available():
            idx = device.index if device.index is not None else torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(idx)
            out.update(
                allocated=int(torch.cuda.memory_allocated(idx)),
                reserved=int(torch.cuda.memory_reserved(idx)),
                device_used=int(total - free),
                device_total=int(total),
            )
        elif kind == "mps":
            out.update(
                allocated=int(torch.mps.current_allocated_memory()), reserved=int(torch.mps.driver_allocated_memory())
            )
        elif kind == "xpu":
            idx = device.index if device.index is not None else 0
            out.update(allocated=int(torch.xpu.memory_allocated(idx)), reserved=int(torch.xpu.memory_reserved(idx)))
            free, total = torch.xpu.mem_get_info(idx)
            out.update(device_used=int(total - free), device_total=int(total))
    except Exception:
        pass
    rss = _rss()
    if rss is not None:
        out["rss"] = rss
    return out


def sync(device):
    """Wait until the device has finished what was queued, so that a timer measures the work and not its submission."""
    kind = getattr(device, "type", "cpu")
    if kind == "cuda":
        torch.cuda.synchronize(device)
    elif kind == "mps":
        torch.mps.synchronize()
    elif kind == "xpu":
        torch.xpu.synchronize(device)
