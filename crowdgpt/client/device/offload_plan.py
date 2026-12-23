"""Whether to keep optimizer state in host RAM, and how much host RAM is available for it."""

import os
import sys
from pathlib import Path

from crowdgpt.client.core import config, envvars
from crowdgpt.client.device import memory_estimate, optim_capability, placement


def _optim_offload_mode():
    v = (os.environ.get("CROWDGPT_OPTIM_OFFLOAD", "auto") or "auto").strip().lower()
    return v if v in ("auto", "0", "1") else "auto"


def _optim_offload_host_bytes():
    """Upper bound for the host RAM the offload optimizer allocates if every dense parameter
    ends up on the GPU: fp32 master copy + grad buffer + two Adam moments = 16 bytes/param."""
    return (config.VOCAB_SIZE * config.DIM + config.N_LAYERS * memory_estimate._bytes_per_block_params()) * 16


def _offload_placement_gain(device, backend_name, bs, sl, act_bytes):
    """(standard plan, offload plan) as (head_on_gpu, gpu_layers), or None if offload keeps
    nothing extra on the GPU. Both plans use fp32 AdamW (offload is only used with adamw32)."""
    budget = placement._placement_budget_gb()
    std = placement._plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes)[:2]
    off = placement._plan_placement(
        device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes, offload=True
    )[:2]
    if (off[0], off[1]) <= (std[0], std[1]):
        return None
    return std, off


def _cgroup_memory_headroom(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Find the tightest visible memory limit in the process's cgroup v2 hierarchy."""
    current = root
    try:
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                relative = Path(line[3:].lstrip("/"))
                if ".." not in relative.parts and (root / relative).is_dir():
                    current = root / relative
                break
    except OSError:
        pass

    available = None
    for group in (current, *current.parents):
        try:
            limit = int((group / "memory.max").read_text().strip())
            used = int((group / "memory.current").read_text().strip())
        except (OSError, ValueError):
            pass
        else:
            inactive = 0
            try:
                for line in (group / "memory.stat").read_text().splitlines():
                    if line.startswith("inactive_file "):
                        inactive = max(0, int(line.split()[1]))
                        break
            except (OSError, ValueError, IndexError):
                pass
            headroom = max(0, min(limit, limit - used + inactive))
            available = headroom if available is None else min(available, headroom)
        if group == root:
            break
    return available


def _available_training_ram():
    """Available host RAM, bounded by the cgroup's reclaimable headroom on Linux."""
    import psutil

    available = int(psutil.virtual_memory().available)
    if not sys.platform.startswith("linux"):
        return available
    headroom = _cgroup_memory_headroom()
    return available if headroom is None else min(available, headroom)


def _host_ram_reserve_bytes():
    try:
        gb = float(os.environ.get("CROWDGPT_HOST_RAM_RESERVE_GB", "") or config.HOST_RAM_RESERVE_GB)
    except ValueError:
        gb = config.HOST_RAM_RESERVE_GB
    return int(max(0.0, gb) * 1024**3)


def _host_ram_guard_enabled():
    return (os.environ.get("CROWDGPT_HOST_RAM_GUARD", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _dense_param_count():
    return config.VOCAB_SIZE * config.DIM + config.N_LAYERS * memory_estimate._bytes_per_block_params()


def _host_ram_footprint_bytes(
    head_on_gpu, gpu_layers, *, optim_offload=False, engram_on_gpu=False, engram_active=None, unified=False
):
    """Total live host RAM (bytes) once grads + optimizer moments exist, for a placement.

    Counts what the VRAM planner does not: fp32 weights/grads/Adam moments of every
    CPU-resident dense parameter (16 B/param; the CPU optimizer bucket is always fp32
    AdamW), the offload optimizer's pinned host copies for GPU-resident parameters
    (also 16 B/param), the bf16 flat weights held for the whole round, and the engram
    table + moments in the worst case (every row touched, 8 B/param). On unified-memory
    backends (MPS/DirectML) GPU-resident parameters live in the same RAM, so they are
    counted too. Approximate by design: a guardrail, not an accounting ledger.
    """
    if engram_active is None:
        engram_active = config.ENGRAM_ACTIVE
    per_block = memory_estimate._bytes_per_block_params()
    head_params = config.VOCAB_SIZE * config.DIM
    gpu_layers = max(0, min(config.N_LAYERS, int(gpu_layers)))
    resident = gpu_layers * per_block + (head_params if head_on_gpu else 0)
    cpu_params = _dense_param_count() - resident
    total = config.EXPECTED_MODEL_BYTES + cpu_params * 16
    if engram_active:
        total += config.EXPECTED_ENGRAM_BYTES
    if optim_offload or unified:
        total += resident * 16
    if engram_active and not engram_on_gpu:
        total += config.EXPECTED_ENGRAM_SIZE * (4 + 8)  # fp32 table + two fp32 moments (worst case)
    return total


def _host_ram_allocated_now_bytes(head_on_gpu, gpu_layers, *, engram_on_gpu=False, engram_active=None, unified=False):
    """Host bytes already live at model-build time: flat bf16 weights, CPU-resident
    fp32 weights, the CPU engram table (and, unified, the resident weights)."""
    if engram_active is None:
        engram_active = config.ENGRAM_ACTIVE
    per_block = memory_estimate._bytes_per_block_params()
    head_params = config.VOCAB_SIZE * config.DIM
    gpu_layers = max(0, min(config.N_LAYERS, int(gpu_layers)))
    resident = gpu_layers * per_block + (head_params if head_on_gpu else 0)
    total = config.EXPECTED_MODEL_BYTES + (_dense_param_count() - resident) * 4
    if engram_active:
        total += config.EXPECTED_ENGRAM_BYTES
        if not engram_on_gpu:
            total += config.EXPECTED_ENGRAM_SIZE * 4
    if unified:
        total += resident * 4
    return total


def _host_ram_fits(total_bytes, allocated_now=0, avail=None):
    """True when a total host footprint leaves the reserve free. `allocated_now` is the
    part of the footprint already taken out of `avail` (weights/flats built so far), so
    only the rest must still fit. Fail-open: an unmeasurable system keeps legacy behavior."""
    if not _host_ram_guard_enabled():
        return True
    try:
        if avail is None:
            avail = _available_training_ram()
    except Exception:
        return True
    return total_bytes - allocated_now <= avail - _host_ram_reserve_bytes()


def _model_on_unified_memory(model):
    dev_type = getattr(getattr(model, "main_device", None), "type", None)
    return getattr(model, "backend_name", None) in ("MPS", "DIRECTML") or dev_type in ("mps", "privateuseone")


def _model_host_ram_bytes(model, head_on_gpu=None, gpu_layers=None, engram_on_gpu=None):
    return _host_ram_footprint_bytes(
        model.head_on_gpu if head_on_gpu is None else head_on_gpu,
        model.gpu_layers if gpu_layers is None else gpu_layers,
        optim_offload=bool(getattr(model, "optim_offload", False)),
        engram_on_gpu=(bool(getattr(model, "engram_on_gpu", False)) if engram_on_gpu is None else engram_on_gpu),
        unified=_model_on_unified_memory(model),
    )


def _ladder_host_ram_ok(model, head_on_gpu, gpu_layers, emit, engram_on_gpu=None):
    """False when moving to this placement would need more host RAM than is available
    beyond the reserve. Fail-open on any measurement/shape error (legacy behavior)."""
    if not _host_ram_guard_enabled():
        return True
    try:
        delta = _model_host_ram_bytes(model, head_on_gpu, gpu_layers, engram_on_gpu) - _model_host_ram_bytes(model)
        return delta <= _available_training_ram() - _host_ram_reserve_bytes()
    except Exception:
        return True


def _optim_offload_ok(backend_name, device, optim_mode, emit=None):
    """Rung 0 is only used where it was validated: CUDA, fp32 AdamW, stock backprop."""
    if _optim_offload_mode() == "0":
        return False
    if backend_name != "CUDA" or device is None or device.type != "cuda":
        return False
    if optim_capability._predict_optim(backend_name, force_mode=optim_mode) != "adamw32":
        return False
    if envvars._paradigm_name() not in ("", "backprop"):
        return False
    try:
        avail = _available_training_ram()
    except Exception:
        avail = 0
    need = _optim_offload_host_bytes()
    if config.ENGRAM_ACTIVE:
        need += config.EXPECTED_ENGRAM_SIZE * 8  # worst-case engram moments (_EngramAdam)
    need += int(config.OFFLOAD_HOST_MARGIN_GB * 1024**3)
    if avail < need:
        if emit:
            emit(
                "log",
                f"[OFFLOAD] skipped: {avail / 1024**3:.1f} GB system RAM available, needs ~{need / 1024**3:.1f} GB",
            )
        return False
    return True


def decide(backend, device, optim_mode, bs, sl, act_bytes, emit):
    """Whether this round keeps the optimizer state in host RAM, saying what it gains."""
    offload = False
    if _optim_offload_ok(backend, device, optim_mode, emit):
        gain = _offload_placement_gain(device, backend, bs, sl, act_bytes)
        if _optim_offload_mode() == "1" or gain:
            offload = True
            if gain:
                (sh, sn), (oh, on) = gain
                emit(
                    "log",
                    f"[OFFLOAD] optimizer state → host RAM: {on}/{config.N_LAYERS} blocks{' + head' if oh else ''} on GPU "
                    f"instead of {sn}/{config.N_LAYERS}{' + head' if sh else ''}",
                )
    return offload
