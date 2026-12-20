"""Choosing the training device: per-backend picks and architecture warnings."""

import logging
import torch

from crowdgpt.client.core import storage
from crowdgpt.client.device import device_state, accel, gpu_pin, hwprobe

log = logging.getLogger("client")


def _pick_rocm_device(preferred_idx=None):
    candidates, lacking = [], []
    for idx in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(idx)
            if not accel._check_arch_compat(idx)[0]:
                lacking.append(idx)
                continue  # ROCm can segfault on it: never select it
            candidates.append((idx, str(props.name), int(props.total_memory)))
        except Exception:
            pass
    if not candidates:
        raise RuntimeError(hwprobe._rocm_skip_note() or "ROCm reports no usable GPU")
    if preferred_idx in lacking:
        log.warning(f"[ROCM-FIX] cuda:{preferred_idx} is not in this PyTorch build; using another GPU")
    if preferred_idx is not None:
        for idx, name, total in candidates:
            if idx == preferred_idx:
                torch.cuda.set_device(idx)
                log.info(f"[ROCM-FIX] Selected cuda:{idx} (user choice): {name} ({total / 1024**3:.1f} GB VRAM)")
                return torch.device(f"cuda:{idx}")
    preferred = [g for g in candidates if "radeon rx" in g[1].lower()]
    idx, name, total = max(preferred or candidates, key=lambda g: g[2])
    torch.cuda.set_device(idx)
    log.info(f"[ROCM-FIX] Selected cuda:{idx}: {name} ({total / 1024**3:.1f} GB VRAM)")
    return torch.device(f"cuda:{idx}")


def _pick_cuda_device(preferred_idx=None):
    try:
        n = torch.cuda.device_count()
    except Exception:
        n = 0
    if n == 0:
        raise RuntimeError("CUDA reports no devices")
    idx = preferred_idx if (preferred_idx is not None and 0 <= preferred_idx < n) else 0
    try:
        torch.cuda.set_device(idx)
        name = torch.cuda.get_device_name(idx)
        log.info(f"[CUDA] Selected cuda:{idx}: {name}")
    except Exception:
        log.info(f"[CUDA] Selected cuda:{idx}")
    return torch.device(f"cuda:{idx}")


_arch_warned = set()


def _check_arch_and_warn(emit, device_idx):
    """Returns True if compatible. Logs a once-per-session warning with the fix if not."""
    compat, needed, have = accel._check_arch_compat(device_idx)
    if compat:
        return True
    if device_idx not in _arch_warned:
        _arch_warned.add(device_idx)
        try:
            name = torch.cuda.get_device_name(device_idx)
        except Exception:
            name = f"cuda:{device_idx}"
        have_s = ", ".join(have) if have else "(none)"
        if getattr(torch.version, "hip", None):
            emit(
                "log",
                f"❌ GPU {device_idx} ({name}) is {needed}, which installed PyTorch has no code for. It has: {have_s}",
            )
            emit(
                "log",
                "   ROCm can crash on such a chip. HSA_OVERRIDE_GFX_VERSION can map it to a chip the build has "
                "(docs/ROCM_TUNING.md); otherwise pick another GPU, or the CPU (slow).",
            )
            return False
        emit("log", f"❌ GPU {device_idx} ({name}) requires {needed} but installed PyTorch only has: {have_s}")
        emit("log", f"   This is the classic RTX 50-series / Blackwell issue — PyTorch wheel was built for older GPUs.")
        emit(
            "log",
            f'   Windows fix (cmd): "%LOCALAPPDATA%\\CrowdGPT\\.venv\\Scripts\\pip.exe" install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130',
        )
        emit(
            "log",
            f"   Linux fix: pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130",
        )
        emit("log", f"   Or: pick a different GPU from the selector, or switch backend to CPU (slow).")
    return False


_DIRECTML_DEVICE_NAME = ""  # marketing name of the picked DirectML device, for _accel_name()


def _pick_directml_device(dml):
    global _DIRECTML_DEVICE_NAME
    _DIRECTML_DEVICE_NAME = ""  # never keep a previous pick's name if this one fails
    try:
        devices = [(i, str(dml.device_name(i))) for i in range(dml.device_count())]
        if devices:
            preferred = [gpu for gpu in devices if "radeon rx" in gpu[1].lower()]
            idx, name = (preferred or devices)[0]
            _DIRECTML_DEVICE_NAME = name
            log.info(f"[AMD-AUTO] DirectML device {idx}: {name}")
            return dml.device(idx)
    except Exception:
        pass
    return dml.device(0)


def _pick_xpu_device():
    if storage._GPU_PIN is None:
        return torch.device("xpu")  # unpinned: the current device, as before
    torch.xpu.set_device(storage._GPU_PIN)
    return torch.device(f"xpu:{storage._GPU_PIN}")


def detect_training_backend(force=None):
    saved_gpu = gpu_pin._load_saved_gpu_idx()
    if force and force != "auto":
        n = force.lower()
        if n == "cpu":
            return torch.device("cpu"), "CPU"
        if n == "cuda" and torch.cuda.is_available() and not getattr(torch.version, "hip", None):
            return _pick_cuda_device(saved_gpu), "CUDA"
        if n == "rocm" and hasattr(torch.version, "hip") and torch.version.hip and torch.cuda.is_available():
            return _pick_rocm_device(saved_gpu), "ROCM"
        if n == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "MPS"
        if n == "xpu" and accel._xpu_available():
            return _pick_xpu_device(), "XPU"
        if n == "directml":
            try:
                import torch_directml

                if torch_directml.is_available():
                    return _pick_directml_device(torch_directml), "DIRECTML"
            except ImportError:
                pass
    if torch.cuda.is_available() and not (hasattr(torch.version, "hip") and torch.version.hip):
        return _pick_cuda_device(saved_gpu), "CUDA"
    if hasattr(torch.version, "hip") and torch.version.hip and torch.cuda.is_available():
        note = hwprobe._rocm_skip_note()
        if note is None:
            return _pick_rocm_device(saved_gpu), "ROCM"
        log.warning(note)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "MPS"
    if accel._xpu_available():
        return _pick_xpu_device(), "XPU"
    try:
        import torch_directml

        if torch_directml.is_available():
            return _pick_directml_device(torch_directml), "DIRECTML"
    except ImportError:
        pass
    return torch.device("cpu"), "CPU"


def _accel_name():
    """Name of the device this client trains on (the X-Client-Gpu-Name value)."""
    gpu = "UNKNOWN"
    try:
        if device_state.train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            dev_idx = (
                device_state.train_device.index
                if (device_state.train_device is not None and device_state.train_device.index is not None)
                else 0
            )
            gpu = torch.cuda.get_device_name(dev_idx)
        elif device_state.train_backend == "XPU" and hasattr(torch, "xpu"):
            dev_idx = (
                device_state.train_device.index
                if (device_state.train_device is not None and device_state.train_device.index is not None)
                else 0
            )
            gpu = torch.xpu.get_device_name(dev_idx)
        elif device_state.train_backend == "DIRECTML":
            # The real card name, not "DIRECTML": the server buckets the public
            # network page's hardware rows by the reported name's family.
            gpu = _DIRECTML_DEVICE_NAME or "DIRECTML"
        elif device_state.train_backend:
            gpu = str(device_state.train_backend)
    except Exception:
        pass
    return gpu
