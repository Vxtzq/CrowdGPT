"""Whether to keep optimizer state in host RAM, and how much host RAM is available for it."""
import os, sys
from pathlib import Path

from crowdgpt.client.core import config, envvars
from crowdgpt.client.device import optim_capability, memory_estimate, placement


def _optim_offload_mode():
    v = (os.environ.get("CROWDGPT_OPTIM_OFFLOAD", "auto") or "auto").strip().lower()
    return v if v in ("auto", "0", "1") else "auto"

def _is_v17_cfg(model_cfg):
    return memory_estimate._is_v17_cfg(model_cfg)

def _model_cfg_for(model):
    cfg = getattr(model, "model_cfg", None)
    if getattr(model, "_is_crowd_v17", False):
        return cfg if isinstance(cfg, dict) else {"architecture": "CrowdV17"}
    if isinstance(cfg, dict):
        ver = getattr(model, "model_version", None)
        if memory_estimate._is_v17_cfg(cfg, model_version=ver if isinstance(ver, str) else None):
            return cfg
    return None

def _host_ram_spec(model_cfg=None):
    """Parameter and flat-weight byte counts for host-RAM budgeting (v1.6 default or Crowd-v1.7)."""
    spec = memory_estimate.ModelSpec.from_config(model_cfg)
    return {
        "n_layers": spec.n_phys_layers,
        "head_params": spec.head_params,
        "per_block": spec.per_block_params,
        "extra_params": spec.extra_params,
        "dense_params": spec.dense_params,
        "model_flat_bytes": spec.model_flat_bytes,
        "engram_size": spec.engram_size,
        "engram_flat_bytes": spec.engram_flat_bytes,
    }

def _optim_offload_host_bytes(model_cfg=None):
    """Upper bound for the host RAM the offload optimizer allocates if every dense parameter
    ends up on the GPU: fp32 master copy + grad buffer + two Adam moments = 16 bytes/param."""
    return _dense_param_count(model_cfg) * 16

def _offload_placement_gain(device, backend_name, bs, sl, act_bytes, model_cfg=None):
    """(standard plan, offload plan) as (head_on_gpu, gpu_layers), or None if offload keeps
    nothing extra on the GPU. Both plans use fp32 AdamW (offload is only used with adamw32)."""
    budget = placement._placement_budget_gb()
    if _is_v17_cfg(model_cfg):
        std = placement._v17_plan_placement(
            model_cfg, device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes
        )[:2]
        off = placement._v17_plan_placement(
            model_cfg, device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes, offload=True
        )[:2]
    else:
        std = placement._plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes)[:2]
        off = placement._plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes, offload=True)[:2]
    if (off[0], off[1]) <= (std[0], std[1]): return None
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
    return int(max(0.0, gb) * 1024 ** 3)

def _host_ram_guard_enabled():
    return (os.environ.get("CROWDGPT_HOST_RAM_GUARD", "1") or "1").strip().lower() not in ("0", "false", "no", "off")

def _dense_param_count(model_cfg=None):
    return _host_ram_spec(model_cfg)["dense_params"]

def _host_ram_footprint_bytes(head_on_gpu, gpu_layers, *, optim_offload=False,
                              engram_on_gpu=False, engram_active=None, unified=False,
                              model_cfg=None):
    """Total live host RAM (bytes) once grads + optimizer moments exist, for a placement.

    Counts what the VRAM planner does not: fp32 weights/grads/Adam moments of every
    CPU-resident dense parameter (16 B/param; the CPU optimizer bucket is always fp32
    AdamW), the offload optimizer's pinned host copies for GPU-resident parameters
    (also 16 B/param), the bf16 flat weights held for the whole round, and the engram
    table + moments in the worst case (every row touched, 8 B/param). On unified-memory
    backends (MPS/DirectML) GPU-resident parameters live in the same RAM, so they are
    counted too. Approximate by design: a guardrail, not an accounting ledger.
    """
    if engram_active is None: engram_active = config.ENGRAM_ACTIVE
    spec = _host_ram_spec(model_cfg)
    n_layers = spec["n_layers"]
    gpu_layers = max(0, min(n_layers, int(gpu_layers)))
    resident = (gpu_layers * spec["per_block"]
                + (spec["head_params"] if head_on_gpu else 0)
                + (spec["extra_params"] if (gpu_layers > 0 or head_on_gpu) else 0))
    cpu_params = spec["dense_params"] - resident
    total = spec["model_flat_bytes"] + cpu_params * 16
    if engram_active: total += spec["engram_flat_bytes"]
    if optim_offload or unified: total += resident * 16
    if engram_active and not engram_on_gpu:
        total += spec["engram_size"] * (4 + 8)  # fp32 table + two fp32 moments (worst case)
    return total

def _host_ram_allocated_now_bytes(head_on_gpu, gpu_layers, *, engram_on_gpu=False,
                                  engram_active=None, unified=False, model_cfg=None):
    """Host bytes already live at model-build time: flat bf16 weights, CPU-resident
    fp32 weights, the CPU engram table (and, unified, the resident weights)."""
    if engram_active is None: engram_active = config.ENGRAM_ACTIVE
    spec = _host_ram_spec(model_cfg)
    n_layers = spec["n_layers"]
    gpu_layers = max(0, min(n_layers, int(gpu_layers)))
    resident = (gpu_layers * spec["per_block"]
                + (spec["head_params"] if head_on_gpu else 0)
                + (spec["extra_params"] if (gpu_layers > 0 or head_on_gpu) else 0))
    total = spec["model_flat_bytes"] + (spec["dense_params"] - resident) * 4
    if engram_active:
        total += spec["engram_flat_bytes"]
        if not engram_on_gpu: total += spec["engram_size"] * 4
    if unified: total += resident * 4
    return total

def _host_ram_fits(total_bytes, allocated_now=0, avail=None):
    """True when a total host footprint leaves the reserve free. `allocated_now` is the
    part of the footprint already taken out of `avail` (weights/flats built so far), so
    only the rest must still fit. Fail-open: an unmeasurable system keeps legacy behavior."""
    if not _host_ram_guard_enabled(): return True
    try:
        if avail is None: avail = _available_training_ram()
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
        engram_on_gpu=(bool(getattr(model, "engram_on_gpu", False))
                       if engram_on_gpu is None else engram_on_gpu),
        unified=_model_on_unified_memory(model),
        model_cfg=_model_cfg_for(model))

def _replica_host_ram_bytes(primary, built_replicas=0):
    """Host RAM still to be allocated when one more local GPU replica joins `primary`.

    Call it once the primary's optimizer exists: the weights, the flats and the offload
    optimizer's host copies are then already out of the available RAM, so only the grads and
    moments the first step creates count. A replica has no optimizer, so it adds fp32 weights
    and grads of its CPU-resident blocks and, off the GPU, its own engram table.
    `built_replicas` counts the ones already built, whose CPU grads are still to come.
    """
    spec = _host_ram_spec(_model_cfg_for(primary))
    gpu_layers = max(0, min(spec["n_layers"], int(primary.gpu_layers)))
    resident = (gpu_layers * spec["per_block"]
                + (spec["head_params"] if primary.head_on_gpu else 0)
                + (spec["extra_params"] if (gpu_layers > 0 or primary.head_on_gpu) else 0))
    cpu_params = spec["dense_params"] - resident
    total = cpu_params * 12                    # primary: grads + two moments
    if getattr(primary, "optim_offload", False):
        total += resident * 8                  # primary: two moments of the offloaded parameters
    total += cpu_params * (8 + 4 * int(built_replicas))
    if config.ENGRAM_ACTIVE and not getattr(primary, "engram_on_gpu", False):
        total += spec["engram_size"] * (8 + 4)  # primary's moments (worst case) + the replica's table
    return total

def _ladder_host_ram_ok(model, head_on_gpu, gpu_layers, emit, engram_on_gpu=None):
    """False when moving to this placement would need more host RAM than is available
    beyond the reserve. Fail-open on any measurement/shape error (legacy behavior)."""
    if not _host_ram_guard_enabled(): return True
    try:
        delta = (_model_host_ram_bytes(model, head_on_gpu, gpu_layers, engram_on_gpu)
                 - _model_host_ram_bytes(model))
        return delta <= _available_training_ram() - _host_ram_reserve_bytes()
    except Exception:
        return True


def _optim_offload_ok(backend_name, device, optim_mode, emit=None, model_cfg=None):
    """Rung 0 is only used where it was validated: CUDA, fp32 AdamW, stock backprop."""
    if _optim_offload_mode() == "0": return False
    if backend_name != "CUDA" or device is None or device.type != "cuda": return False
    if optim_capability._predict_optim(backend_name, force_mode=optim_mode) != "adamw32": return False
    if envvars._paradigm_name() not in ("", "backprop"): return False
    try:
        avail = _available_training_ram()
    except Exception:
        avail = 0
    spec = _host_ram_spec(model_cfg)
    need = spec["dense_params"] * 16
    if config.ENGRAM_ACTIVE: need += spec["engram_size"] * 8  # worst-case engram moments (_EngramAdam)
    need += int(config.OFFLOAD_HOST_MARGIN_GB * 1024 ** 3)
    if avail < need:
        if emit: emit('log', f"[OFFLOAD] skipped: {avail / 1024**3:.1f} GB system RAM available, needs ~{need / 1024**3:.1f} GB")
        return False
    return True


def decide(backend, device, optim_mode, bs, sl, act_bytes, emit, model_cfg=None):
    """Whether this round keeps the optimizer state in host RAM, saying what it gains."""
    offload = False
    if _optim_offload_ok(backend, device, optim_mode, emit, model_cfg=model_cfg):
        gain = _offload_placement_gain(device, backend, bs, sl, act_bytes, model_cfg=model_cfg)
        if _optim_offload_mode() == "1" or gain:
            offload = True
            if gain:
                (sh, sn), (oh, on) = gain
                n_layers = _host_ram_spec(model_cfg)["n_layers"]
                emit('log', f"[OFFLOAD] optimizer state → host RAM: {on}/{n_layers} blocks{' + head' if oh else ''} on GPU "
                            f"instead of {sn}/{n_layers}{' + head' if sh else ''}")
    return offload
