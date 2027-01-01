"""How much device memory the client may use: detection, shared-memory ceiling, hard cap, user override, and the budget of each further card in a multi-GPU run"""
import ctypes, glob, logging, math, os, subprocess, sys
from contextlib import contextmanager
import torch

from crowdgpt.client.core import config
from crowdgpt.client.device import accel, device_state, low_vram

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
        integrated = accel._rocm_gfx_name(idx).startswith("gfx115")
    if not integrated: return None
    share = UMA_VRAM_SHARE_DEFAULT
    try: share = float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)
    except Exception: pass
    share = max(0.4, min(1.0, share))
    return total_ram * share / 1024**3

_NVML_SUCCESS = 0
_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF
_NVML_LIB = False  # False = uninitialized, None = unavailable, else CDLL


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


_NVML_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)


def _is_plain_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _load_nvml():
    global _NVML_LIB
    if _NVML_LIB is not False:
        return _NVML_LIB
    candidates = []
    if sys.platform == "win32":
        candidates.append("nvml.dll")
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidates.append(os.path.join(sys_root, "System32", "nvml.dll"))
    elif sys.platform.startswith("linux"):
        candidates.append("libnvidia-ml.so.1")
    lib = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    _NVML_LIB = lib
    return lib


def _nvml_pci_bus_id_from_props(props):
    bus = getattr(props, "pci_bus_id", None)
    if isinstance(bus, str) and ":" in bus:
        return bus.strip()
    dev_id = getattr(props, "pci_device_id", None)
    if not (_is_plain_int(bus) and _is_plain_int(dev_id)):
        return None
    domain = getattr(props, "pci_domain_id", 0)
    if not _is_plain_int(domain):
        domain = 0
    return f"{domain:08x}:{bus:02x}:{dev_id:02x}.0"


def _nvml_uuid_from_props(props):
    raw = getattr(props, "uuid", None)
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            u = raw.decode("ascii").strip()
        except Exception:
            return None
    else:
        u = str(raw).strip()
    if not u:
        return None
    if not u.upper().startswith(("GPU-", "MIG-")):
        u = "GPU-" + u
    return u


def _set_nvml_sig(fn, argtypes, restype=ctypes.c_int):
    try:
        fn.argtypes = argtypes
        fn.restype = restype
    except Exception:
        pass


def _nvml_device_handle(lib, idx, props):
    dev = ctypes.c_void_p()
    if props is not None:
        uuid = _nvml_uuid_from_props(props)
        fn = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
        if uuid and fn is not None:
            try:
                _set_nvml_sig(fn, [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)])
                if fn(uuid.encode("ascii"), ctypes.byref(dev)) == _NVML_SUCCESS:
                    return dev
            except Exception:
                pass
        pci = _nvml_pci_bus_id_from_props(props)
        if pci:
            for name in ("nvmlDeviceGetHandleByPciBusId_v2", "nvmlDeviceGetHandleByPciBusId"):
                fn = getattr(lib, name, None)
                if fn is None:
                    continue
                try:
                    _set_nvml_sig(fn, [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)])
                    if fn(pci.encode("ascii"), ctypes.byref(dev)) == _NVML_SUCCESS:
                        return dev
                except Exception:
                    continue
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return None
    for name in ("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"):
        fn = getattr(lib, name, None)
        if fn is None:
            continue
        try:
            _set_nvml_sig(fn, [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)])
            if fn(ctypes.c_uint(int(idx)), ctypes.byref(dev)) == _NVML_SUCCESS:
                return dev
        except Exception:
            continue
    return None


def _nvml_total_matches(lib, dev, total_bytes):
    if total_bytes is None:
        return True
    if not _is_plain_int(total_bytes) or total_bytes <= 0:
        return False
    fn_v2 = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
    if fn_v2 is not None:
        try:
            _set_nvml_sig(fn_v2, [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)])
            m2 = _NvmlMemoryV2(version=_NVML_MEMORY_V2_VERSION)
            if fn_v2(dev, ctypes.byref(m2)) == _NVML_SUCCESS:
                nvml_total = int(m2.total)
                usable_total = nvml_total - int(m2.reserved)
                tol = max(64 * 1024**2, int(nvml_total * 0.02))
                return nvml_total > 0 and abs(usable_total - total_bytes) <= tol
        except Exception:
            pass
    fn_v1 = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
    if fn_v1 is not None:
        try:
            _set_nvml_sig(fn_v1, [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)])
            m1 = _NvmlMemory()
            if fn_v1(dev, ctypes.byref(m1)) == _NVML_SUCCESS:
                nvml_total = int(m1.total)
                tol = max(1024**3, int(nvml_total * 0.10))
                return nvml_total > 0 and total_bytes <= nvml_total and (nvml_total - total_bytes) <= tol
        except Exception:
            pass
    return False


def _nvml_query_process_vram(lib, dev, base_name, target_pid):
    fn = None
    struct_cls = None
    for suffix, cls in (("_v3", _NvmlProcessInfoV2), ("_v2", _NvmlProcessInfoV2), ("", _NvmlProcessInfoV1)):
        cand = getattr(lib, base_name + suffix, None)
        if cand is not None:
            fn = cand
            struct_cls = cls
            break
    if fn is None:
        return 0
    _set_nvml_sig(fn, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(struct_cls)])
    cnt = ctypes.c_uint(0)
    rc = fn(dev, ctypes.byref(cnt), None)
    if rc == _NVML_SUCCESS and cnt.value == 0:
        return 0
    if rc not in (_NVML_SUCCESS, _NVML_ERROR_INSUFFICIENT_SIZE):
        return 0
    cap = max(int(cnt.value) + 8, 16)
    for _ in range(3):
        arr = (struct_cls * cap)()
        n = ctypes.c_uint(cap)
        rc = fn(dev, ctypes.byref(n), arr)
        if rc == _NVML_SUCCESS:
            best = 0
            limit = min(int(n.value), cap)
            for i in range(limit):
                entry = arr[i]
                if int(entry.pid) == target_pid:
                    used = int(entry.usedGpuMemory)
                    if used != _NVML_VALUE_NOT_AVAILABLE and used > best:
                        best = used
            return best
        if rc == _NVML_ERROR_INSUFFICIENT_SIZE:
            cap = max(int(n.value) + 8, cap * 2)
            continue
        break
    return 0


def _nvml_own_vram_bytes(idx, total_bytes=None):
    lib = _load_nvml()
    if lib is None:
        return 0
    init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
    shutdown_fn = getattr(lib, "nvmlShutdown", None)
    if init_fn is None:
        return 0
    _set_nvml_sig(init_fn, [])
    if init_fn() != _NVML_SUCCESS:
        return 0
    try:
        try:
            props = torch.cuda.get_device_properties(idx)
        except Exception:
            props = None
        dev = _nvml_device_handle(lib, idx, props)
        if dev is None:
            return 0
        if not _nvml_total_matches(lib, dev, total_bytes):
            return 0
        pid = os.getpid()
        compute = _nvml_query_process_vram(lib, dev, "nvmlDeviceGetComputeRunningProcesses", pid)
        graphics = _nvml_query_process_vram(lib, dev, "nvmlDeviceGetGraphicsRunningProcesses", pid)
        # Deduplicate by PID: a process with both compute and graphics contexts can appear in both
        # lists; taking max avoids double-counting and never masks external VRAM usage.
        return max(compute, graphics)
    except Exception:
        return 0
    finally:
        if shutdown_fn is not None:
            try:
                _set_nvml_sig(shutdown_fn, [])
                shutdown_fn()
            except Exception:
                pass


def _parse_drm_memory_bytes(raw_val):
    parts = raw_val.strip().split()
    if not parts:
        return 0
    try:
        num = int(parts[0])
    except ValueError:
        return 0
    if num <= 0:
        return 0
    unit = parts[1].lower() if len(parts) > 1 else "b"
    if unit in ("kib", "kb"):
        return num * 1024
    if unit in ("mib", "mb"):
        return num * 1024**2
    if unit in ("gib", "gb"):
        return num * 1024**3
    return num


def _parse_rocm_fdinfo_dir(fdinfo_dir="/proc/self/fdinfo", target_pdev=None):
    by_client = {}
    target_norm = target_pdev.lower() if target_pdev else None
    for path in glob.glob(os.path.join(fdinfo_dir, "*")):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError:
            continue
        if "drm-memory-vram:" not in text:
            continue
        driver = None
        client_id = None
        pdev = None
        vram_bytes = 0
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if key == "drm-driver":
                driver = val.lower()
            elif key == "drm-client-id":
                client_id = val
            elif key == "drm-pdev":
                pdev = val
            elif key == "drm-memory-vram":
                vram_bytes = _parse_drm_memory_bytes(val)
        if driver is not None and driver != "amdgpu":
            continue
        if target_norm is not None and pdev is not None and pdev.lower() != target_norm:
            continue
        if client_id is None or vram_bytes <= 0:
            continue
        prev = by_client.get(client_id, 0)
        if vram_bytes > prev:
            by_client[client_id] = vram_bytes
    return sum(by_client.values())


def _rocm_fdinfo_own_vram_bytes(idx, total_bytes=None):
    if not sys.platform.startswith("linux"):
        return 0
    props = None
    try:
        props = torch.cuda.get_device_properties(idx)
    except Exception:
        pass
    if total_bytes is not None:
        props_total = getattr(props, "total_memory", None) if props is not None else None
        if not (_is_plain_int(total_bytes) and _is_plain_int(props_total) and props_total > 0 and props_total == total_bytes):
            return 0
    target_pdev = _nvml_pci_bus_id_from_props(props) if props is not None else None
    if target_pdev and len(target_pdev) == 16 and target_pdev.startswith("0000"):
        # Standard Linux DRM pdev uses 4-digit domain (e.g. 0000:03:00.0).
        target_pdev = target_pdev[4:]
    try:
        return _parse_rocm_fdinfo_dir("/proc/self/fdinfo", target_pdev=target_pdev)
    except Exception:
        return 0


def _cuda_own_vram_bytes(idx, total_bytes=None):
    """VRAM (bytes) currently held by this process on CUDA/ROCm device `idx`.

    Includes PyTorch's caching allocator (`memory_reserved`) plus per-process driver
    accounting so persistent CUDA/ROCm runtime context (cuBLAS, cuDNN, Triton, driver
    state) is not mistaken for lost VRAM after `empty_cache()`.
    Only queries live host NVML/fdinfo when CUDA is actually initialized and (if
    provided) driver total memory matches `total_bytes`, keeping unit tests isolated.
    """
    try:
        is_init = getattr(torch.cuda, "is_initialized", None) is not None and torch.cuda.is_initialized() is True
    except Exception:
        is_init = False
    if not is_init:
        return 0
    own = 0
    try:
        reserved = torch.cuda.memory_reserved(idx)
        if _is_plain_int(reserved) and reserved > 0:
            own = reserved
    except Exception:
        pass
    hip = getattr(getattr(torch, "version", None), "hip", None)
    if hip is None:
        driver_own = _nvml_own_vram_bytes(idx, total_bytes=total_bytes)
    elif sys.platform.startswith("linux"):
        driver_own = _rocm_fdinfo_own_vram_bytes(idx, total_bytes=total_bytes)
    else:
        driver_own = 0
    if _is_plain_int(driver_own) and driver_own > own:
        own = driver_own
    return own


def _cuda_budget_gb(idx):
    """(GB a CUDA/ROCm card can give to training, whether that memory is shared with the system)."""
    fb, tb = torch.cuda.mem_get_info(idx)
    own = _cuda_own_vram_bytes(idx, total_bytes=tb)
    eff_free = min(tb, fb + max(0, int(own)))
    total_gb = tb / 1024**3; free_gb = eff_free / 1024**3
    usable = max(0.25, min(total_gb, free_gb) - config.SAFETY_MARGIN_GB - config.CARD_EXTRA_RESERVE_GB)
    ceiling = _uma_ram_ceiling_gb(idx, tb)
    if ceiling is not None: usable = max(0.25, min(usable, ceiling - config.SAFETY_MARGIN_GB))
    return round(usable, 2), ceiling is not None

def _xpu_budget_gb(idx):
    total = int(torch.xpu.get_device_properties(idx).total_memory); free = total
    try: free, _t = torch.xpu.mem_get_info(idx)
    except Exception: pass
    total_gb, free_gb = total / 1024**3, int(free) / 1024**3
    return round(max(0.25, min(total_gb, free_gb) - config.SAFETY_MARGIN_GB - config.CARD_EXTRA_RESERVE_GB), 2)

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
