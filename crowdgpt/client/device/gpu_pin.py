"""Pinning a worker to one GPU (--gpu) or to several (--gpus), the saved GPU choice, and the GPUs ticked in the window (they switch the `--gpus` engine on from the next round)"""
import hashlib, json, logging, re
import torch

from crowdgpt.client.core import storage, device_id
from crowdgpt.client.device import device_state, accel

log = logging.getLogger("client")


def _gpu_devices(backend=None):
    """[(index, name, uuid hex or "")] of the devices --gpu counts: CUDA/ROCm, or XPU with --backend xpu or no CUDA."""
    for ns in ((getattr(torch, "xpu", None),) if backend == "xpu" else (torch.cuda, getattr(torch, "xpu", None))):
        try:
            if ns is None or not ns.is_available(): continue
            n = int(ns.device_count())
        except Exception: continue
        out = []
        for i in range(n):
            try:
                p = ns.get_device_properties(i)
                out.append((i, str(p.name), re.sub(r"[^0-9a-f]", "", str(getattr(p, "uuid", "") or "").lower())))
            except Exception: out.append((i, f"device {i}", ""))
        return out
    return []


def _gpu_worker_id(base, key):
    """The install's id plus 8 hex of sha256(id|key): 25 characters for the usual 16-character id, never over the
    coordinator's 32-character [A-Za-z0-9_-] limit (a longer id is cut first, so the suffix always survives)."""
    return f"{base[:23]}-{hashlib.sha256(f'{base}|{key}'.encode()).hexdigest()[:8]}"


def _pin_gpu(idx, backend=None):
    """--gpu N / CROWDGPT_GPU=N: this process trains on device N only, as a device of its own. The coordinator keys a
    training client on account + X-Client-Device, so two GPUs running from one install were ONE client to it. Each
    worker's id is derived from the install's, keyed by the card's UUID when torch reports a usable one (the id
    follows the card, not its slot), else by the index. Raises RuntimeError naming the visible devices when N is
    not one of them."""
    devs = _gpu_devices(backend)
    by_idx = {i: (n, u) for i, n, u in devs}
    if idx in by_idx:
        name, u = by_idx[idx]
        uuids = [uu for _i, _n, uu in devs]
        key = f"uuid:{u}" if u.strip("0") and uuids.count(u) == 1 else f"index:{idx}"   # blank or shared UUIDs: index
    elif not devs and backend in ("v2-cuda", "v2-rocm", "v2-vulkan"):
        # Flash/Vulkan-only install without PyTorch GPU enumeration: pin by explicit numeric index.
        name, key = f"GPU {idx}", f"index:{idx}"
    else:
        seen = ", ".join(f"{i} = {n}" for i, n, _u in devs) or "none (no CUDA, ROCm or XPU device is visible)"
        raise RuntimeError(f"--gpu {idx}: there is no GPU {idx}. Available: {seen}")
    device_id.DEVICE_ID = _gpu_worker_id(device_id._load_or_create_device_id(), key)
    storage._GPU_PIN, storage._GPU_TAG = idx, device_id.DEVICE_ID.rsplit("-", 1)[1]
    storage._PART_SUFFIX = f".gpu-{storage._GPU_TAG}.part"
    storage._state_dir().mkdir(parents=True, exist_ok=True)
    log.info(f"[device] GPU {idx} ({name}): id={device_id.DEVICE_ID[:8]}…-{storage._GPU_TAG} (by {key.split(':')[0]}), files in {storage._state_dir().name}/")
    return device_id.DEVICE_ID


def _parse_gpus_spec(spec):
    """Parse --gpus / CROWDGPT_GPUS value ('all' or comma-separated non-negative ints)."""
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("--gpus requires 'all' or comma-separated GPU indices (e.g. '0,1')")
    if raw.lower() == "all":
        return "all"
    out = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            raise ValueError(f"--gpus {spec!r}: empty device index")
        try:
            idx = int(p)
        except ValueError as err:
            raise ValueError(f"--gpus {spec!r}: {p!r} is not a GPU index") from err
        if idx < 0:
            raise ValueError(f"--gpus {spec!r}: GPU indices must be 0 or more")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError("--gpus requires at least one GPU index")
    return out


def _pin_multi_gpus(spec, backend=None):
    """--gpus SPEC / CROWDGPT_GPUS: train across multiple local GPUs inside ONE client and ONE
    pool slot via micro-batch parallelism over TARGET_ACCUM_STEPS. Preserves the single base
    DEVICE_ID so the whole machine is cross-checked against an independent external peer."""
    parsed = _parse_gpus_spec(spec)
    devs = _gpu_devices(backend)
    avail = {i: (n, u) for i, n, u in devs}
    if not avail:
        raise RuntimeError(f"--gpus {spec}: no CUDA, ROCm or XPU device is visible")
    if parsed == "all":
        indices = [i for i, _n, _u in devs]
    else:
        missing = [i for i in parsed if i not in avail]
        if missing:
            seen = ", ".join(f"{i} = {n}" for i, n, _u in devs)
            raise RuntimeError(f"--gpus {spec}: GPU {missing[0]} not found. Available: {seen}")
        indices = list(parsed)
    storage._MULTI_GPU_INDICES = indices
    storage._GPU_PIN = indices[0]
    names = ", ".join(f"{i}={avail[i][0]}" for i in indices)
    log.info(f"[device] Multi-GPU single-slot mode ({len(indices)} GPU(s)): {names} (primary={indices[0]})")
    return list(indices)


def _multi_gpu_heterogeneous():
    """True when --gpus spans multiple CUDA compute capabilities (force fp32 for numeric alignment)."""
    if len(storage._MULTI_GPU_INDICES) < 2 or device_state.train_backend != "CUDA":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        caps = {torch.cuda.get_device_capability(i) for i in storage._MULTI_GPU_INDICES}
        return len(caps) > 1
    except Exception:
        return False


def _load_saved_gpu_idx():
    if storage._GPU_PIN is not None: return storage._GPU_PIN   # --gpu wins over the window's saved choice, for this process only
    try:
        if storage.GPU_SELECTION_FILE.exists():
            v = json.loads(storage.GPU_SELECTION_FILE.read_text()).get("index")
            if v is not None:
                return int(v)
    except Exception:
        pass
    return None


def _save_saved_gpu_idx(idx, indices=()):
    """`index` alone is what every client reads; `indices` is added when several GPUs are ticked."""
    try:
        data = {"index": int(idx)}
        if len(indices) > 1: data["indices"] = [int(i) for i in indices]
        storage.GPU_SELECTION_FILE.write_text(json.dumps(data))
    except Exception:
        pass


def _load_saved_gpus():
    """Every GPU to train on: the ones named by --gpu/--gpus, else the ones ticked in the window."""
    if storage._GPU_PIN is not None: return list(storage._MULTI_GPU_INDICES) or [storage._GPU_PIN]
    try:
        several = sorted({int(i) for i in json.loads(storage.GPU_SELECTION_FILE.read_text()).get("indices") or []})
        if len(several) > 1: return several
    except Exception: pass
    one = _load_saved_gpu_idx()
    return [] if one is None else [one]


def _gpus_event(gpus):
    """The page's 'gpus' event: the cards found, the ones ticked, and the first of those."""
    known = [g["idx"] for g in gpus]
    picked = [i for i in _load_saved_gpus() if i in known] or known[:1]
    return {'list': gpus, 'current': picked[0] if picked else 0, 'selected': picked}


def _use_ticked_gpus():
    """Several GPUs ticked in the window turn on the --gpus engine, with the card the model was set up on first.
    Cards that are gone or that this PyTorch build can't use are left out. --gpu and --gpus are not touched."""
    if storage._GPU_PIN is not None: return
    storage._MULTI_GPU_INDICES = []
    if device_state.train_backend not in ("CUDA", "ROCM"): return
    first = device_state.train_device.index or 0
    usable = [i for i in _load_saved_gpus() if i < torch.cuda.device_count() and accel._check_arch_compat(i)[0]]
    if first in usable and len(usable) > 1:
        storage._MULTI_GPU_INDICES = [first] + [i for i in usable if i != first]
