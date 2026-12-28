"""Persisted opt-in training optimizations (attention kernel, R9700 FLA profile, custom CUDA kernels)."""
import json
import logging
import os
import re
import threading

from crowdgpt.client.core import gpu_extras, launcher, storage

log = logging.getLogger("client")

ATTN_MODES = ("auto", "cudnn", "fastest")
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")
_R9700_MIN_VRAM_GB = 29.5
_R9700_MIN_BUDGET_GB = 28.8
_LOCK = threading.Lock()
_UNSET = object()
_SAVED_CUDA_KERNELS = False


def _parse_bool_env(name):
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return None
    return raw in ("1", "true", "yes", "on")


def opts_file():
    return storage.CHECKPOINT_DIR / "training_options.json"


def normalize_attn(value):
    s = str(value or "auto").strip().lower()
    return s if s in ATTN_MODES else "auto"


def load():
    """Saved opt-in training options; defaults when missing or unreadable."""
    global _SAVED_CUDA_KERNELS
    try:
        raw = json.loads(opts_file().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            _SAVED_CUDA_KERNELS = False
            return {"attn": "auto", "r9700_fla": False, "cuda_kernels": False}
        cuda_k = bool(raw.get("cuda_kernels", False))
        _SAVED_CUDA_KERNELS = cuda_k
        return {
            "attn": normalize_attn(raw.get("attn")),
            "r9700_fla": bool(raw.get("r9700_fla", False)),
            "cuda_kernels": cuda_k,
            **({"async_peer": True} if raw.get("async_peer") is True else {}),
            **({"auto_fla": raw["auto_fla"] is True} if "auto_fla" in raw else {}),
        }
    except Exception:
        _SAVED_CUDA_KERNELS = False
        return {"attn": "auto", "r9700_fla": False, "cuda_kernels": False}


def save(*, attn=_UNSET, r9700_fla=_UNSET, cuda_kernels=_UNSET, async_peer=_UNSET, auto_fla=_UNSET):
    """Persist one or more training options atomically and return the saved dict."""
    global _SAVED_CUDA_KERNELS
    with _LOCK:
        cur = load()
        if attn is not _UNSET:
            cur["attn"] = normalize_attn(attn)
        if r9700_fla is not _UNSET:
            cur["r9700_fla"] = bool(r9700_fla)
        if cuda_kernels is not _UNSET:
            cur["cuda_kernels"] = bool(cuda_kernels)
        if async_peer is True:
            cur["async_peer"] = True
        elif async_peer is not _UNSET:
            cur.pop("async_peer", None)
        if type(auto_fla) is bool:
            cur["auto_fla"] = auto_fla
        _SAVED_CUDA_KERNELS = bool(cur["cuda_kernels"])
        try:
            storage._write_private(opts_file(), json.dumps(cur))
        except OSError as exc:
            log.warning("[settings] could not save training options: %s", exc)
        return cur


def env_overrides():
    """Active environment overrides, or None for each option not forced by env."""
    raw_attn = (os.environ.get("CROWDGPT_ATTN") or "").strip().lower()
    raw_r9700 = (os.environ.get("CROWDGPT_R9700_FLA") or "").strip()
    return {
        "attn": raw_attn or None,
        "r9700_fla": (raw_r9700 == "1") if raw_r9700 else None,
        "cuda_kernels": _parse_bool_env("CROWDGPT_CUDA_KERNELS"),
    }


def effective_async_peer(saved=None):
    env = _parse_bool_env("CROWDGPT_ASYNC_PEER")
    if env is not None:
        return env
    return (load() if saved is None else saved).get("async_peer") is True


def effective_attn(saved=None):
    """Attention policy for model setup: CROWDGPT_ATTN env beats saved UI choice."""
    env = (os.environ.get("CROWDGPT_ATTN") or "").strip().lower()
    if env:
        return env
    opts = load() if saved is None else saved
    return normalize_attn(opts.get("attn"))


def effective_r9700_fla(saved=None):
    """Whether the R9700 FLA profile is enabled: CROWDGPT_R9700_FLA env beats UI choice."""
    raw = (os.environ.get("CROWDGPT_R9700_FLA") or "").strip()
    if raw:
        return raw == "1"
    opts = load() if saved is None else saved
    return bool(opts.get("r9700_fla", False))


def effective_cuda_kernels(saved=None):
    """Whether experimental custom CUDA/PTX kernels are enabled: CROWDGPT_CUDA_KERNELS env beats UI choice."""
    env = _parse_bool_env("CROWDGPT_CUDA_KERNELS")
    if env is not None:
        return env
    opts = load() if saved is None else saved
    return bool(opts.get("cuda_kernels", False))


def _r9700_gpu_compat(gpus, selected_gpus=None):
    if len(storage._MULTI_GPU_INDICES) > 1 or (selected_gpus and len(selected_gpus) > 1):
        return False, "Requires single-GPU training on a 32 GB Radeon AI PRO R9700 (disabled in multi-GPU mode)."
    gpu_list = list(gpus or ())
    if selected_gpus:
        picked = [g for g in gpu_list if g.get("idx") in selected_gpus]
        if picked:
            gpu_list = picked
    for g in gpu_list:
        name = str(g.get("name") or "")
        try:
            vram = float(g.get("vram_gb") or 0.0)
        except (TypeError, ValueError):
            vram = 0.0
        if re.search(r"\bR9700\b", name, re.I) and vram >= _R9700_MIN_VRAM_GB and g.get("arch_ok", True):
            return True, ""
    return False, "Requires a single 32 GB Radeon AI PRO R9700 on ROCm."


def auto_fla_status():
    """Explain startup setup availability without initializing a GPU on the UI thread."""
    base = storage.CHECKPOINT_DIR.parent
    if launcher._updates_turned_off(base):
        return False, "Updates are disabled."
    if _parse_bool_env("CROWD_V1_7_DISABLE_FLA"):
        return False, "FLA is disabled by CROWD_V1_7_DISABLE_FLA."
    if gpu_extras.custom_index():
        return False, "Automatic setup requires the default PyPI index."
    if _parse_bool_env("CROWDGPT_AUTO_FLA") is not None:
        return gpu_extras.setup_choice(base), "Controlled by CROWDGPT_AUTO_FLA."
    if gpu_extras._target(base) is None:
        return False, "Requires an installer-managed full Windows or Linux installation."
    default = launcher._early_update_policy(base) in ("c", "auto", "yes", "1")
    return gpu_extras.setup_choice(base, default), ""


def event_payload(*, available=None, selected_backend="auto", gpus=None,
                  selected_gpus=None, vram_gb=0.0, probing=False, is_native=None):
    """State and hardware-compatibility payload emitted to client.html."""
    saved = load()
    env = env_overrides()
    eff_attn = effective_attn(saved)
    eff_r9700 = effective_r9700_fla(saved)
    eff_cuda_kernels = effective_cuda_kernels(saved)

    avail = dict(available or {})
    sel = str(selected_backend or "auto").strip().lower()
    native = sel.startswith(("burn-", "rs-")) if is_native is None else bool(is_native)
    if native:
        eff_be = sel
    elif sel in ("", "auto"):
        eff_be = next((b for b in _HW_ORDER if avail.get(b)), "cpu")
    else:
        eff_be = sel

    if probing:
        attn_supported = False
        attn_reason = "Detecting hardware…"
        cudnn_supported = False
        cudnn_reason = "Detecting hardware…"
        r9700_supported = False
        r9700_reason = "Detecting hardware…"
        cuda_kernels_supported = False
        cuda_kernels_reason = "Detecting hardware…"
    elif native:
        attn_supported = False
        attn_reason = "Not used by the Burn/Rust backend (PyTorch only)."
        cudnn_supported = False
        cudnn_reason = "Not used by the Burn/Rust backend (PyTorch only)."
        r9700_supported = False
        r9700_reason = "Not used by the Burn/Rust backend (PyTorch ROCm only)."
        cuda_kernels_supported = False
        cuda_kernels_reason = "Not used by the Burn/Rust backend (PyTorch CUDA only)."
    else:
        attn_supported = True
        attn_reason = ""
        cudnn_supported = eff_be == "cuda" and bool(avail.get("cuda"))
        cudnn_reason = "" if cudnn_supported else "cuDNN requires NVIDIA CUDA (BF16/FP16) with the PyTorch backend."
        cuda_kernels_supported = eff_be == "cuda" and bool(avail.get("cuda"))
        cuda_kernels_reason = (
            "" if cuda_kernels_supported
            else "Requires NVIDIA CUDA (compute capability 6.0+) with the PyTorch backend."
        )
        if os.getenv("CROWDGPT_DISABLE_BNB") == "1":
            r9700_supported = False
            r9700_reason = "Disabled because CROWDGPT_DISABLE_BNB=1 is set."
        elif eff_be != "rocm" or not avail.get("rocm"):
            r9700_supported = False
            r9700_reason = "Requires a single 32 GB Radeon AI PRO R9700 on ROCm."
        else:
            r9700_supported, r9700_reason = _r9700_gpu_compat(gpus, selected_gpus)

    try:
        cap = float(vram_gb or 0.0)
    except (TypeError, ValueError):
        cap = 0.0
    r9700_vram_warning = bool(r9700_supported and 0.0 < cap < _R9700_MIN_BUDGET_GB)

    auto_fla, reason = auto_fla_status() if not probing and not native and eff_be in ("cuda", "rocm") else (
        False, "Detecting hardware…" if probing else "Requires PyTorch on CUDA or ROCm.")
    return {
        "auto_fla": auto_fla,
        "auto_fla_reason": reason,
        "async_peer": effective_async_peer(saved),
        "async_peer_env": _parse_bool_env("CROWDGPT_ASYNC_PEER"),
        "async_peer_supported": not native and not probing,
        "attn": eff_attn,
        "saved_attn": saved["attn"],
        "attn_env": env["attn"],
        "attn_supported": attn_supported,
        "attn_reason": attn_reason,
        "cudnn_supported": cudnn_supported,
        "cudnn_reason": cudnn_reason,
        "r9700_fla": eff_r9700,
        "saved_r9700_fla": saved["r9700_fla"],
        "r9700_env": env["r9700_fla"],
        "r9700_supported": r9700_supported,
        "r9700_reason": r9700_reason,
        "r9700_vram_warning": r9700_vram_warning,
        "cuda_kernels": eff_cuda_kernels,
        "saved_cuda_kernels": saved["cuda_kernels"],
        "cuda_kernels_env": env["cuda_kernels"],
        "cuda_kernels_supported": cuda_kernels_supported,
        "cuda_kernels_reason": cuda_kernels_reason,
        "probing": bool(probing),
    }
