"""Persisted opt-in training optimizations (attention kernel, R9700 FLA profile, custom CUDA kernels, CrowdGPT v2 Rust engine)."""
import json
import logging
import os
import platform
import re
import threading
from contextlib import contextmanager

from crowdgpt.client.core import storage

log = logging.getLogger("client")

ATTN_MODES = ("auto", "cudnn", "fastest")
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")
_R9700_MIN_VRAM_GB = 29.5
_R9700_MIN_BUDGET_GB = 28.8
_LOCK = threading.Lock()
_UNSET = object()
_SAVED_CUDA_KERNELS = False     # read by the kernels on every call
_ROUND_HOLD = False


def _use_cuda_kernels(value):
    global _SAVED_CUDA_KERNELS
    if not _ROUND_HOLD:
        _SAVED_CUDA_KERNELS = bool(value)


@contextmanager
def held_for_round():
    """Keep the custom CUDA kernels as they are until the round ends, whatever is saved meanwhile.

    A change between a forward pass and its checkpoint recomputation would mix two kernels and fail the round.
    """
    global _ROUND_HOLD
    load()
    _ROUND_HOLD = True
    try:
        yield
    finally:
        _ROUND_HOLD = False
        load()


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
    try:
        raw = json.loads(opts_file().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            _use_cuda_kernels(False)
            return {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False}
        cuda_k = bool(raw.get("cuda_kernels", False))
        _use_cuda_kernels(cuda_k)
        return {
            "attn": normalize_attn(raw.get("attn")),
            "r9700_fla": bool(raw.get("r9700_fla", False)),
            "cuda_kernels": cuda_k,
            "v2_engine": bool(raw.get("v2_engine", False)),
        }
    except Exception:
        _use_cuda_kernels(False)
        return {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False}


def save(*, attn=_UNSET, r9700_fla=_UNSET, cuda_kernels=_UNSET, v2_engine=_UNSET):
    """Persist one or more training options atomically and return the saved dict."""
    with _LOCK:
        cur = load()
        if attn is not _UNSET:
            cur["attn"] = normalize_attn(attn)
        if r9700_fla is not _UNSET:
            cur["r9700_fla"] = bool(r9700_fla)
        if cuda_kernels is not _UNSET:
            cur["cuda_kernels"] = bool(cuda_kernels)
        if v2_engine is not _UNSET:
            cur["v2_engine"] = bool(v2_engine)
        _use_cuda_kernels(cur["cuda_kernels"])
        try:
            storage._write_private(opts_file(), json.dumps(cur))
        except OSError as exc:
            log.warning("[settings] could not save training options: %s", exc)
        return cur


def env_overrides():
    """Active environment overrides, or None for each option not forced by env."""
    raw_attn = (os.environ.get("CROWDGPT_ATTN") or "").strip().lower()
    return {
        "attn": raw_attn or None,
        "r9700_fla": _parse_bool_env("CROWDGPT_R9700_FLA"),
        "cuda_kernels": _parse_bool_env("CROWDGPT_CUDA_KERNELS"),
        "v2_engine": _parse_bool_env("CROWDGPT_V2_ENGINE"),
    }


def effective_attn(saved=None):
    """Attention policy for model setup: CROWDGPT_ATTN env beats saved UI choice."""
    env = (os.environ.get("CROWDGPT_ATTN") or "").strip().lower()
    if env:
        return env
    opts = load() if saved is None else saved
    return normalize_attn(opts.get("attn"))


def effective_r9700_fla(saved=None):
    """Whether the R9700 FLA profile is enabled: CROWDGPT_R9700_FLA env beats UI choice."""
    env = _parse_bool_env("CROWDGPT_R9700_FLA")
    if env is not None:
        return env
    opts = load() if saved is None else saved
    return bool(opts.get("r9700_fla", False))


def effective_cuda_kernels(saved=None):
    """Whether experimental custom CUDA/PTX kernels are enabled: CROWDGPT_CUDA_KERNELS env beats UI choice."""
    env = _parse_bool_env("CROWDGPT_CUDA_KERNELS")
    if env is not None:
        return env
    opts = load() if saved is None else saved
    return bool(opts.get("cuda_kernels", False))


def effective_v2_engine(saved=None):
    """Whether the opt-in CrowdGPT v2 pure-Rust engine is enabled: CROWDGPT_V2_ENGINE env beats UI choice."""
    env = _parse_bool_env("CROWDGPT_V2_ENGINE")
    if env is not None:
        return env
    opts = load() if saved is None else saved
    return bool(opts.get("v2_engine", False))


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


def _v2_platform_supported():
    if any(
        os.environ.get(v)
        for v in (
            "CROWDGPT_V2_BIN",
            "CROWDGPT_V2_CUDA_BIN",
            "CROWDGPT_V2_VULKAN_BIN",
            "CROWDGPT_V2_ROCM_BIN",
            "CROWDGPT_V2_METAL_BIN",
        )
    ):
        return True
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name in ("windows", "linux") and mach in ("amd64", "x86_64"):
        return True
    if sys_name == "darwin" and mach in ("arm64", "aarch64"):
        return True
    return False


def event_payload(*, available=None, selected_backend="auto", gpus=None,
                  selected_gpus=None, vram_gb=0.0, probing=False, is_native=None,
                  v2_status=None):
    """State and hardware-compatibility payload emitted to client.html."""
    saved = load()
    env = env_overrides()
    eff_attn = effective_attn(saved)
    eff_r9700 = effective_r9700_fla(saved)
    eff_cuda_kernels = effective_cuda_kernels(saved)
    eff_v2 = effective_v2_engine(saved)

    avail = dict(available or {})
    sel = str(selected_backend or "auto").strip().lower()
    native = sel.startswith(("burn-", "rs-", "v2-")) if is_native is None else bool(is_native)
    if native:
        eff_be = sel
    elif sel in ("", "auto"):
        eff_be = next((b for b in _HW_ORDER if avail.get(b)), "cpu")
    else:
        eff_be = sel

    v2_supported = _v2_platform_supported()
    v2_reason = "" if v2_supported else "Prebuilt CrowdGPT v2 Rust binaries are available for Windows x86_64, Linux x86_64, and macOS Apple Silicon (or set CROWDGPT_V2_BIN)."
    v2_st = dict(v2_status or {})
    v2_ready_keys = [k for k in ("v2-cuda", "v2-rocm", "v2-vulkan", "v2-metal") if avail.get(k)]
    if probing:
        v2_state = "probing"
        v2_detail = "Detecting hardware…"
    elif not eff_v2:
        v2_state = "off"
        v2_detail = ""
    elif v2_st.get("state") in ("downloading", "checking"):
        v2_state = v2_st["state"]
        v2_detail = v2_st.get("detail") or ""
    elif v2_ready_keys:
        v2_state = "ready"
        v2_detail = "Unlocked in Compute backend: " + ", ".join(v2_ready_keys) + "."
    elif v2_st.get("state") == "error":
        v2_state = "error"
        v2_detail = v2_st.get("detail") or "Setup failed."
    else:
        v2_state = "not_installed"
        v2_detail = "Opt-in enabled; toggle off and on (or set CROWDGPT_V2_BIN) to install the verified binary."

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

    return {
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
        "v2_engine": eff_v2,
        "saved_v2_engine": saved["v2_engine"],
        "v2_engine_env": env["v2_engine"],
        "v2_engine_supported": bool(v2_supported and not probing),
        "v2_engine_reason": "Detecting hardware…" if probing else v2_reason,
        "v2_engine_status": v2_state,
        "v2_engine_detail": v2_detail,
        "probing": bool(probing),
    }
