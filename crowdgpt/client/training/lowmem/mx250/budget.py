"""Experimental memory planner for the MX250. All byte counts are local estimates."""

import ctypes
import logging
import os
import shutil
import tempfile
import weakref

import numpy as np
import psutil
import torch

MIB = 1024**2
log = logging.getLogger("mx250.memory")


class BudgetError(RuntimeError):
    pass


def host_available():
    available = int(psutil.virtual_memory().available)
    if os.name == "nt":
        # MEMORYSTATUSEX layout, including available allocation commit for this process.
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (n, ctypes.c_ulonglong)
                for n in ("phys", "free_phys", "commit", "free_commit", "virt", "free_virt", "ext")
            ]

        s = MemoryStatus()
        s.length = ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            available = min(available, s.free_commit)
    return available


def gpu_available(device):
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    return max(0, min(total - 768 * MIB - allocated, free + reserved - allocated))


def choose_rows(free, maximum, per_row):
    # Leave room for non-tiled tensors and allocator rounding.
    rows = maximum
    while rows > 1 and rows * per_row > max(0, free - 64 * MIB):
        rows //= 2
    if rows * per_row > free:
        raise BudgetError("CUDA headroom below one tile; stopping the round.")
    return rows


def is_cpu_adam(opt):
    return type(opt) is torch.optim.AdamW and all(
        p.device.type == "cpu" and p.dtype == torch.float32 and p.is_contiguous()
        for g in opt.param_groups
        for p in g["params"]
    )


def new_moments(p, on_disk):
    if not on_disk:
        return torch.zeros_like(p), torch.zeros_like(p)
    # A fresh extended file reads as zero. The OS owns eviction and removes the
    # temporary backing after the last mapping/file handle closes.
    f = tempfile.TemporaryFile()  # noqa: SIM115 - backs the memmap, closed by finalizer
    try:
        f.truncate(8 * p.numel())
        mapping = np.memmap(f, mode="r+", dtype=np.float32, shape=(2, *p.shape))
        weakref.finalize(mapping._mmap, f.close)
    except BaseException:
        f.close()
        raise
    return torch.from_numpy(mapping[0]), torch.from_numpy(mapping[1])


@torch.no_grad()
def step_cpu(opt, on_disk, chunk):
    # Use the installed PyTorch implementation on disjoint storage views.
    # The original optimizer owns the moments and the single step per parameter,
    # including when saved to or restored from a regular unit checkpoint.
    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse or not p.grad.is_contiguous():
                raise BudgetError("Expected contiguous dense CPU base gradients.")
            state = opt.state[p]
            new_state = not state
            if new_state:
                m, v = new_moments(p, on_disk)
                state.update(step=torch.tensor(0.0), exp_avg=m, exp_avg_sq=v)
            previous = state["step"]
            w, grad = p.view(-1), p.grad.view(-1)
            first, second = state["exp_avg"].view(-1), state["exp_avg_sq"].view(-1)
            for start in range(0, w.numel(), chunk):
                sl = slice(start, start + chunk)
                if new_state and on_disk:
                    first[sl].zero_()
                    second[sl].zero_()
                tile = w[sl].detach()
                tile.grad = grad[sl]
                local = torch.optim.AdamW(
                    [tile],
                    lr=group["lr"],
                    betas=group["betas"],
                    eps=group["eps"],
                    weight_decay=group["weight_decay"],
                    foreach=False,
                )
                local.state[tile].update(step=previous.clone(), exp_avg=first[sl], exp_avg_sq=second[sl])
                local.step()
            previous.add_(1)


def plan_update(base, engram, device):
    host, gpu = host_available(), gpu_available(device)
    new_cpu = new_gpu = 0
    for opt in base.opts:
        cpu = is_cpu_adam(opt)
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is None or opt.state.get(p):
                    continue
                if cpu:
                    new_cpu += 8 * p.numel()
                elif p.is_cuda:
                    # Conservative upper estimate: two FP32 moments.
                    new_gpu += 8 * p.numel()
    # Sparse gradient coalescing can allocate a second set of row values.
    # Allow for replacement of the compact Engram moment buffers as they grow.
    eng_cpu = eng_gpu = eng_file_growth = 0
    if not hasattr(engram, "slot_of_row"):
        raise BudgetError("MX250: memory cost of this Engram optimizer is unknown.")
    for p in engram.params:
        g = p.grad
        if g is None or not g.is_sparse:
            continue
        if (
            len(engram.params) == 1
            and p.device.type == "cpu"
            and p.dtype == torch.float32
            and g.sparse_dim() == 1
            and g.dense_dim() == 1
        ):
            from crowdgpt.client.training.lowmem.mx250.engram_pages import plan

            eng_cpu, eng_file_growth = plan(engram, p, g)
            engram._mx250_page_mode = True
            log.info(
                "MX250 Engram file plan: working budget %d MiB, file growth up to %d MiB, pages of 128 rows",
                (eng_cpu + MIB - 1) // MIB,
                (eng_file_growth + MIB - 1) // MIB,
            )
            continue
        rows = g._indices()[0].unique()
        slots = engram.slot_of_row
        fresh = len(rows) if slots is None else int((slots[rows] < 0).sum().item())
        old = 0 if engram.m is None else len(engram.m)
        needed = engram.n + fresh
        cap = min(len(p), max(needed, old * 2, 1024)) if needed > old else 0
        extra = 2 * g._values().numel() * 4 + 8 * cap * p.shape[1] + 8 * len(p)
        if p.is_cuda:
            eng_gpu += extra
        else:
            eng_cpu += extra
    disk = host < new_cpu + eng_cpu + 768 * MIB
    chunk = 65536 if host < eng_cpu + 1024 * MIB else 262144
    log.info(
        "MX250 update plan: free RAM/commit %d MiB, CUDA headroom %d MiB; new CPU moments %d MiB; Engram RAM budget %d MiB; CPU moments %s, block %d",
        host // MIB,
        gpu // MIB,
        new_cpu // MIB,
        eng_cpu // MIB,
        "file" if disk and new_cpu else ("RAM" if new_cpu else "existing"),
        chunk,
    )
    if host < eng_cpu + 256 * MIB or gpu < new_gpu + eng_gpu + 32 * MIB:
        raise BudgetError("MX250: estimated headroom too small for the update; stopped before the weight update.")
    pending_disk = eng_file_growth + (new_cpu if disk else 0)
    if pending_disk and shutil.disk_usage(tempfile.gettempdir()).free < pending_disk + 512 * MIB:
        raise BudgetError("MX250: not enough free disk space for temporary CPU moments.")
    return disk, chunk


def _verify_adam_tensor(name, expected, actual, *, step, disk, decay):
    label = f"{name}, step {step}, {'file' if disk else 'RAM'}, weight_decay={decay}"
    if not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
        raise AssertionError(f"{label}: non-finite value")
    # Adam's counter is discrete. Moment and weight kernels may round differently
    # for the vectorized part and tail of a tile.
    rtol, atol = (0.0, 0.0) if name == "step" else (5e-7, 1e-8)
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise AssertionError(f"{label}: {exc}") from exc


def verify():
    rng = torch.Generator().manual_seed(74)
    for disk in (False, True):
        for decay in (0.0, 0.01):
            x = torch.nn.Parameter(torch.randn(95, generator=rng))
            y = torch.nn.Parameter(x.detach().clone())
            kw = dict(lr=0.0001, betas=(0.9, 0.95), weight_decay=decay, foreach=False)
            a, b = torch.optim.AdamW([x], **kw), torch.optim.AdamW([y], **kw)
            for step in range(1, 4):
                x.grad = torch.randn(95, generator=rng)
                y.grad = x.grad.clone()
                a.step()
                step_cpu(b, disk, 17)
                for name in ("weight", "step", "exp_avg", "exp_avg_sq"):
                    ref = x if name == "weight" else a.state[x][name]
                    got = y if name == "weight" else b.state[y][name]
                    _verify_adam_tensor(name, ref, got, step=step, disk=disk, decay=decay)
