"""Persisted opt-in training optimizations (attention kernel, R9700 FLA profile, custom CUDA kernels, CrowdGPT v2 Rust engine)."""
import json
import logging
import os
import platform
import re
import threading

from crowdgpt.client.core import storage

log = logging.getLogger("client")

ATTN_MODES = ("auto", "cudnn", "fastest")
KERNEL_MODES = ("pytorch", "cuda_kernels", "r9700_fla", "v2_rust", "rs_rust", "burn_rust")
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")
_V2_PREFERRED_ORDER = ("v2-cuda", "v2-rocm", "v2-metal", "v2-vulkan")
_RS_PREFERRED_ORDER = ("rs-cuda", "rs-rocm", "rs-metal")
_BURN_PREFERRED_ORDER = ("burn-cuda", "burn-rocm", "burn-metal", "burn-vulkan")
_R9700_MIN_VRAM_GB = 29.5
_R9700_MIN_BUDGET_GB = 28.8
_LOCK = threading.Lock()
_UNSET = object()
_SAVED_CUDA_KERNELS = False
_KERNEL_ENV_SPECS = (
    ("v2_engine", "CROWDGPT_V2_ENGINE", "v2_rust"),
    ("cuda_kernels", "CROWDGPT_CUDA_KERNELS", "cuda_kernels"),
    ("r9700_fla", "CROWDGPT_R9700_FLA", "r9700_fla"),
)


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


def normalize_kernel_mode(value):
    s = str(value or "pytorch").strip().lower()
    return s if s in KERNEL_MODES else "pytorch"


def _v2_env_bins_set():
    return any(
        os.environ.get(v)
        for v in (
            "CROWDGPT_V2_BIN",
            "CROWDGPT_V2_CUDA_BIN",
            "CROWDGPT_V2_VULKAN_BIN",
            "CROWDGPT_V2_ROCM_BIN",
            "CROWDGPT_V2_METAL_BIN",
        )
    )


def _enforce_mutual_exclusion(cur, *, preferred=None):
    """Ensure at most one opt-in kernel/engine flag is active at a time."""
    if preferred == "v2_engine" and cur.get("v2_engine"):
        cur["cuda_kernels"] = False
        cur["r9700_fla"] = False
    elif preferred == "cuda_kernels" and cur.get("cuda_kernels"):
        cur["v2_engine"] = False
        cur["r9700_fla"] = False
    elif preferred == "r9700_fla" and cur.get("r9700_fla"):
        cur["v2_engine"] = False
        cur["cuda_kernels"] = False
    else:
        # Fallback priority if multiple flags were enabled in a single call or legacy file.
        if cur.get("v2_engine"):
            cur["cuda_kernels"] = False
            cur["r9700_fla"] = False
        elif cur.get("cuda_kernels"):
            cur["r9700_fla"] = False
    return cur


def load():
    """Saved opt-in training options; defaults when missing or unreadable."""
    global _SAVED_CUDA_KERNELS
    try:
        raw = json.loads(opts_file().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            _SAVED_CUDA_KERNELS = False
            return {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False}
        out = {
            "attn": normalize_attn(raw.get("attn")),
            "r9700_fla": bool(raw.get("r9700_fla", False)),
            "cuda_kernels": bool(raw.get("cuda_kernels", False)),
            "v2_engine": bool(raw.get("v2_engine", False)),
        }
        _SAVED_CUDA_KERNELS = bool(out["cuda_kernels"])
        return out
    except Exception:
        _SAVED_CUDA_KERNELS = False
        return {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False}


def save(*, attn=_UNSET, r9700_fla=_UNSET, cuda_kernels=_UNSET, v2_engine=_UNSET):
    """Persist one or more training options atomically and return the saved dict.

    Enforces mutual exclusion among kernel/engine modes (``cuda_kernels``,
    ``r9700_fla``, and ``v2_engine``) so conflicting engines cannot stay active
    together.
    """
    global _SAVED_CUDA_KERNELS
    with _LOCK:
        cur = load()
        preferred = None
        if attn is not _UNSET:
            cur["attn"] = normalize_attn(attn)
        if r9700_fla is not _UNSET:
            cur["r9700_fla"] = bool(r9700_fla)
            if cur["r9700_fla"]:
                preferred = "r9700_fla"
        if cuda_kernels is not _UNSET:
            cur["cuda_kernels"] = bool(cuda_kernels)
            if cur["cuda_kernels"]:
                preferred = "cuda_kernels"
        if v2_engine is not _UNSET:
            cur["v2_engine"] = bool(v2_engine)
            if cur["v2_engine"]:
                preferred = "v2_engine"
        _enforce_mutual_exclusion(cur, preferred=preferred)
        _SAVED_CUDA_KERNELS = bool(cur["cuda_kernels"])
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


def kernel_mode_env_blocker(mode, env=None):
    """Return ``VAR=0/1`` when an env override forces a different mode than ``mode``, else ``None``."""
    picked = normalize_kernel_mode(mode)
    overrides = env_overrides() if env is None else env
    for key, var, target_mode in _KERNEL_ENV_SPECS:
        val = overrides.get(key)
        if val is None:
            continue
        if bool(val) != (picked == target_mode):
            return f"{var}={'1' if val else '0'}"
    return None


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
    if _v2_env_bins_set():
        return True
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name in ("windows", "linux") and mach in ("amd64", "x86_64"):
        return True
    if sys_name == "darwin" and mach in ("arm64", "aarch64"):
        return True
    return False


def preferred_v2_backend(available=None):
    avail = dict(available or {})
    return next((k for k in _V2_PREFERRED_ORDER if avail.get(k)), None)


def preferred_rs_backend(available=None):
    avail = dict(available or {})
    return next((k for k in _RS_PREFERRED_ORDER if avail.get(k)), None)


def preferred_burn_backend(available=None):
    avail = dict(available or {})
    return next((k for k in _BURN_PREFERRED_ORDER if avail.get(k)), None)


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

    v2_platform_ok = _v2_platform_supported()
    has_gpu_for_v2 = bool(
        any(avail.get(k) for k in ("cuda", "rocm", "mps", "xpu", "directml", *_V2_PREFERRED_ORDER))
        or (gpus and len(gpus) > 0)
        or _v2_env_bins_set()
    )
    v2_supported = bool(v2_platform_ok and has_gpu_for_v2 and sel != "cpu")
    if not v2_platform_ok:
        v2_reason = "Prebuilt CrowdGPT v2 Rust binaries are available for Windows x86_64, Linux x86_64, and macOS Apple Silicon (or set CROWDGPT_V2_BIN)."
    elif not has_gpu_for_v2:
        v2_reason = "Requires a supported GPU (CUDA, ROCm, Metal, or Vulkan); CrowdGPT v2 does not run on CPU-only hosts."
    elif sel == "cpu":
        v2_reason = "CrowdGPT v2 requires a GPU backend (not available when CPU backend is selected)."
    else:
        v2_reason = ""

    v2_st = dict(v2_status or {})
    v2_ready_keys = [k for k in _V2_PREFERRED_ORDER if avail.get(k)]
    if probing:
        v2_state = "probing"
        v2_detail = "Detecting hardware…"
    elif not eff_v2 and not sel.startswith("v2-"):
        v2_state = "off"
        v2_detail = ""
    elif v2_st.get("state") in ("downloading", "checking"):
        v2_state = v2_st["state"]
        v2_detail = v2_st.get("detail") or ""
    elif v2_ready_keys:
        v2_state = "ready"
        active_v2 = sel if sel.startswith("v2-") else v2_ready_keys[0]
        v2_detail = f"Ready ({active_v2})."
    elif v2_st.get("state") == "error":
        v2_state = "error"
        v2_detail = v2_st.get("detail") or "Setup failed."
    else:
        v2_state = "not_installed"
        v2_detail = "Select CrowdGPT v2 Rust engine (or set CROWDGPT_V2_BIN) to install the verified binary."

    has_torch_backend = any(avail.get(k) for k in _HW_ORDER)
    cuda_hw_ok = bool(avail.get("cuda")) and sel not in ("cpu", "rocm", "mps", "xpu", "directml")
    rocm_hw_ok = bool(avail.get("rocm")) and sel not in ("cpu", "cuda", "mps", "xpu", "directml")
    if os.getenv("CROWDGPT_DISABLE_BNB") == "1":
        r9700_hw_ok, r9700_hw_reason = False, "Disabled because CROWDGPT_DISABLE_BNB=1 is set."
    elif not rocm_hw_ok:
        r9700_hw_ok, r9700_hw_reason = False, "Requires a single 32 GB Radeon AI PRO R9700 on ROCm."
    else:
        r9700_hw_ok, r9700_hw_reason = _r9700_gpu_compat(gpus, selected_gpus)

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
        r9700_supported = r9700_hw_ok
        r9700_reason = r9700_hw_reason

    # Resolve a single active kernel mode so Rust and custom CUDA kernels can never both be selected.
    env_active_flags = []
    if env["v2_engine"] is True:
        env_active_flags.append("CROWDGPT_V2_ENGINE=1")
    if env["cuda_kernels"] is True:
        env_active_flags.append("CROWDGPT_CUDA_KERNELS=1")
    if env["r9700_fla"] is True:
        env_active_flags.append("CROWDGPT_R9700_FLA=1")
    kernel_env_conflict = (
        f"Conflicting environment variables set ({', '.join(env_active_flags)}). Unset all but one."
        if len(env_active_flags) > 1 else ""
    )

    if sel.startswith("v2-"):
        kernel_mode = "v2_rust"
    elif sel.startswith("rs-"):
        kernel_mode = "rs_rust"
    elif sel.startswith("burn-"):
        kernel_mode = "burn_rust"
    elif eff_v2 and (v2_ready_keys or v2_state in ("downloading", "checking") or env["v2_engine"] is True):
        kernel_mode = "v2_rust"
    elif eff_cuda_kernels and (cuda_hw_ok or env["cuda_kernels"] is True):
        kernel_mode = "cuda_kernels"
    elif eff_r9700 and (r9700_hw_ok or env["r9700_fla"] is True):
        kernel_mode = "r9700_fla"
    elif eff_v2 and v2_supported:
        kernel_mode = "v2_rust"
    else:
        kernel_mode = "pytorch"

    # Surface consistent effective flags (never report both Rust and custom CUDA active together).
    if kernel_mode in ("v2_rust", "rs_rust", "burn_rust"):
        eff_cuda_report = False if env["cuda_kernels"] is None else eff_cuda_kernels
        eff_r9700_report = False if env["r9700_fla"] is None else eff_r9700
        eff_v2_report = (kernel_mode == "v2_rust") if env["v2_engine"] is None else eff_v2
    elif kernel_mode == "cuda_kernels":
        eff_cuda_report = True
        eff_r9700_report = False if env["r9700_fla"] is None else eff_r9700
        eff_v2_report = False if env["v2_engine"] is None else eff_v2
    elif kernel_mode == "r9700_fla":
        eff_cuda_report = False if env["cuda_kernels"] is None else eff_cuda_kernels
        eff_r9700_report = True
        eff_v2_report = False if env["v2_engine"] is None else eff_v2
    else:
        eff_cuda_report = False if env["cuda_kernels"] is None else eff_cuda_kernels
        eff_r9700_report = False if env["r9700_fla"] is None else eff_r9700
        eff_v2_report = False if env["v2_engine"] is None else eff_v2

    # Build the hardware-filtered kernel dropdown options (ONLY relevant kernels for this host).
    kernel_options = []
    if has_torch_backend or not native:
        pt_label = (
            "Standard PyTorch + Metal kernels (default)"
            if eff_be == "mps" or (bool(avail.get("mps")) and not bool(avail.get("cuda")) and not bool(avail.get("rocm")))
            else "Standard PyTorch (default)"
        )
        kernel_options.append({"value": "pytorch", "label": pt_label, "experimental": False})
    if not probing and (cuda_hw_ok or kernel_mode == "cuda_kernels"):
        kernel_options.append({
            "value": "cuda_kernels",
            "label": "Custom CUDA/PTX kernels (experimental)",
            "experimental": True,
        })
    if not probing and (r9700_hw_ok or kernel_mode == "r9700_fla"):
        kernel_options.append({
            "value": "r9700_fla",
            "label": "R9700 BF16/FLA profile (experimental)",
            "experimental": True,
        })
    if not probing and (v2_supported or kernel_mode == "v2_rust"):
        kernel_options.append({
            "value": "v2_rust",
            "label": "CrowdGPT v2 Rust engine (experimental)",
            "experimental": True,
        })
    if not probing and (preferred_rs_backend(avail) or kernel_mode == "rs_rust"):
        kernel_options.append({
            "value": "rs_rust",
            "label": "crowdgpt-rs Rust engine",
            "experimental": False,
        })
    if not probing and (preferred_burn_backend(avail) or kernel_mode == "burn_rust"):
        kernel_options.append({
            "value": "burn_rust",
            "label": "Burn Rust engine",
            "experimental": False,
        })
    if not kernel_options:
        kernel_options.append({"value": "pytorch", "label": "Standard PyTorch (default)", "experimental": False})

    # Annotate per-option env blocks and only lock the whole dropdown when env forces a single mode
    # or leaves no alternative option selectable.
    for opt in kernel_options:
        blocker = kernel_mode_env_blocker(opt["value"], env)
        if blocker:
            opt["disabled"] = True
            opt["env"] = blocker
        else:
            opt["disabled"] = False

    forced_on = [f"{var}=1" for key, var, _mode in _KERNEL_ENV_SPECS if env.get(key) is True]
    other_selectable = [o for o in kernel_options if o["value"] != kernel_mode and not o.get("disabled")]
    if forced_on:
        kernel_env = ", ".join(forced_on)
    elif len(kernel_options) > 1 and not other_selectable:
        blocked_vars = []
        for o in kernel_options:
            ev_str = o.get("env")
            if ev_str and ev_str not in blocked_vars:
                blocked_vars.append(ev_str)
        kernel_env = ", ".join(blocked_vars) if blocked_vars else None
    else:
        kernel_env = None

    # Hardware-filtered PyTorch attention kernel options (omit cuDNN on non-CUDA unless active).
    attn_options = [{"value": "auto", "label": "Auto (default)"}]
    if cudnn_supported or eff_attn == "cudnn":
        attn_options.append({
            "value": "cudnn",
            "label": "cuDNN (NVIDIA — experimental)" if cudnn_supported else "cuDNN (NVIDIA CUDA only)",
        })
    attn_options.append({"value": "fastest", "label": "Fastest (benchmark)"})
    if env["attn"] and not any(o["value"] == env["attn"] for o in attn_options):
        attn_options.append({"value": env["attn"], "label": f"{env['attn']} (env)"})

    try:
        cap = float(vram_gb or 0.0)
    except (TypeError, ValueError):
        cap = 0.0
    r9700_vram_warning = bool(r9700_hw_ok and 0.0 < cap < _R9700_MIN_BUDGET_GB)

    return {
        "attn": eff_attn,
        "saved_attn": saved["attn"],
        "attn_env": env["attn"],
        "attn_supported": attn_supported,
        "attn_reason": attn_reason,
        "attn_options": attn_options,
        "cudnn_supported": cudnn_supported,
        "cudnn_reason": cudnn_reason,
        "kernel_mode": kernel_mode,
        "kernel_options": kernel_options,
        "kernel_env": kernel_env,
        "kernel_env_conflict": kernel_env_conflict,
        "show_v2_deps": bool(kernel_mode == "v2_rust"),
        "r9700_fla": eff_r9700_report,
        "saved_r9700_fla": saved["r9700_fla"],
        "r9700_env": env["r9700_fla"],
        "r9700_supported": r9700_supported,
        "r9700_reason": r9700_reason,
        "r9700_vram_warning": r9700_vram_warning,
        "cuda_kernels": eff_cuda_report,
        "saved_cuda_kernels": saved["cuda_kernels"],
        "cuda_kernels_env": env["cuda_kernels"],
        "cuda_kernels_supported": cuda_kernels_supported,
        "cuda_kernels_reason": cuda_kernels_reason,
        "v2_engine": eff_v2_report,
        "saved_v2_engine": saved["v2_engine"],
        "v2_engine_env": env["v2_engine"],
        "v2_engine_supported": bool(v2_supported and not probing),
        "v2_engine_reason": "Detecting hardware…" if probing else v2_reason,
        "v2_engine_status": v2_state,
        "v2_engine_detail": v2_detail,
        "probing": bool(probing),
    }
