"""Whether to keep optimizer state in host RAM, and how much host RAM is available for it."""
import os, sys
from pathlib import Path

from crowdgpt.client.core import config, envvars
from crowdgpt.client.device import optim_capability, memory_estimate, placement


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


def _optim_offload_ok(backend_name, device, optim_mode, emit=None):
    """Rung 0 is only used where it was validated: CUDA, fp32 AdamW, stock backprop."""
    if _optim_offload_mode() == "0": return False
    if backend_name != "CUDA" or device is None or device.type != "cuda": return False
    if optim_capability._predict_optim(backend_name, force_mode=optim_mode) != "adamw32": return False
    if envvars._paradigm_name() not in ("", "backprop"): return False
    try:
        avail = _available_training_ram()
    except Exception:
        avail = 0
    need = _optim_offload_host_bytes() + int(config.OFFLOAD_HOST_MARGIN_GB * 1024 ** 3)
    if avail < need:
        if emit: emit('log', f"[OFFLOAD] skipped: {avail / 1024**3:.1f} GB system RAM available, needs ~{need / 1024**3:.1f} GB")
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
                emit('log', f"[OFFLOAD] optimizer state → host RAM: {on}/{config.N_LAYERS} blocks{' + head' if oh else ''} on GPU "
                            f"instead of {sn}/{config.N_LAYERS}{' + head' if sh else ''}")
    return offload
