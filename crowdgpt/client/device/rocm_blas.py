"""Which BLAS library ROCm uses for GEMMs: rocBLAS where hipBLASLt regresses."""

import os
import torch

from crowdgpt.client.device import device_state


_ROCM_BLAS_APPLIED = False


def _rocm_prefer_rocblas(gfx):
    """Whether a ROCm GPU should prefer rocBLAS over PyTorch's default hipBLASLt.

    Measured on Radeon PRO W7800 (gfx1100, ROCm 7.2.4, torch 2.10.0): hipBLASLt
    falls back to ~2 TFLOPS on fp32 GEMMs (4096x1536x2560: 15.50 ms vs 1.78 ms
    with rocBLAS, 8.7x; live fp32 training 530 vs 2,232 tok/s, 4.2x) and is also
    slower in bf16 (live 4,925 vs 5,397 tok/s, +9.6%).
    """
    base = str(gfx or "").split(":", 1)[0].strip().lower()
    return base == "gfx1100"


def _rocm_blas_setter():
    cuda_be = getattr(getattr(torch, "backends", None), "cuda", None)
    setter = getattr(cuda_be, "preferred_blas_library", None)
    return setter if callable(setter) else None


def _reset_rocm_blas():
    global _ROCM_BLAS_APPLIED
    if not _ROCM_BLAS_APPLIED:
        return
    setter = _rocm_blas_setter()
    if setter is not None:
        try:
            setter("default")
        except Exception:
            return
    _ROCM_BLAS_APPLIED = False


def _configure_rocm_blas(device=None, emit=None):
    """Select rocBLAS on ROCm targets where hipBLASLt regresses, unless overridden.

    Honours an explicit ``CROWDGPT_ROCM_BLAS`` (``default``, ``rocblas``, ``hipblaslt``)
    or ``TORCH_BLAS_PREFER_HIPBLASLT`` env var, and resets any earlier override when
    switching away from a matching ROCm device. Returns the applied library name
    (``"cublas"`` or ``"cublaslt"``), or ``None`` when leaving PyTorch's default.
    """
    global _ROCM_BLAS_APPLIED
    if device_state.train_backend != "ROCM":
        _reset_rocm_blas()
        return None
    override = (os.environ.get("CROWDGPT_ROCM_BLAS") or "").strip().lower()
    target = None
    forced = False
    if override in ("default", "0", "off", "false", "no"):
        _reset_rocm_blas()
        return None
    elif override in ("rocblas", "cublas", "1", "on", "true", "yes"):
        target = "cublas"
        forced = True
    elif override in ("hipblaslt", "cublaslt"):
        target = "cublaslt"
        forced = True
    elif override:
        if emit:
            emit(
                "log",
                f"ROCm BLAS: ignoring unknown CROWDGPT_ROCM_BLAS={override!r} "
                "(expected default, rocblas, or hipblaslt)",
            )
        override = ""
    if not forced and (os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") or "").strip() != "":
        _reset_rocm_blas()
        return None
    idx = getattr(device, "index", None) if device is not None else None
    if idx is None:
        try:
            idx = torch.cuda.current_device()
        except Exception:
            idx = 0
    try:
        gfx = str(getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "") or "")
    except Exception:
        if not forced:
            _reset_rocm_blas()
            return None
        gfx = ""
    if not forced:
        if not _rocm_prefer_rocblas(gfx):
            _reset_rocm_blas()
            return None
        target = "cublas"
    setter = _rocm_blas_setter()
    if setter is None:
        return None
    try:
        setter(target)
    except Exception:
        return None
    _ROCM_BLAS_APPLIED = True
    if emit:
        arch = gfx.split(":", 1)[0].strip() or "ROCm"
        label = "rocBLAS" if target == "cublas" else "hipBLASLt"
        if forced:
            emit("log", f"ROCm BLAS: preferring {label} on {arch} (forced via CROWDGPT_ROCM_BLAS)")
        else:
            emit(
                "log",
                f"ROCm BLAS: preferring {label} on {arch} "
                "(set CROWDGPT_ROCM_BLAS=default or TORCH_BLAS_PREFER_HIPBLASLT=1 to override)",
            )
    return target
