"""Accelerator helpers: out-of-memory detection, cache release, DirectML checks, autocast choice."""
import gc, os
import torch

from crowdgpt.client.device import device_state


def _xpu_available():
    """Intel Arc / DC GPU. Modern PyTorch (>=2.4) supports XPU natively via
    torch.xpu; IPEX (`intel_extension_for_pytorch`) is deprecated and NOT
    installed by the current XPU wheel. The old import-gate silently disabled
    XPU on every modern Arc install."""
    try:
        return hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    except Exception:
        return False

def _parse_rocm_gfx(raw):
    """Normalise a ROCm gcnArchName or arch-list entry (e.g. 'gfx1030:xnack-' -> 'gfx1030')."""
    return str(raw or "").split(":", 1)[0].strip().lower()

def _rocm_arch_supported(gfx, archs):
    """Whether a ROCm build of PyTorch has code for the chip whose gcnArchName is `gfx`
    (e.g. "gfx90c:xnack-"); `archs` is torch.cuda.get_arch_list(). Feature suffixes are
    ignored. An unknown chip or list, or a list with generic targets (gfx9-generic and
    the like, which cover several chips), does not block."""
    want = _parse_rocm_gfx(gfx)
    have = [_parse_rocm_gfx(a) for a in (archs or []) if str(a).strip()]
    if not want or not have or any(a.endswith("-generic") for a in have):
        return True
    return want in have


def _parse_cuda_arch_tag(tag, prefix):
    """Parse 'sm_89' or 'compute_120' into (major, minor), or None.

    CUDA architecture tags encode `<major><single-digit-minor>` (e.g. `sm_89` -> (8, 9),
    `sm_120` -> (12, 0)). Architecture-accelerated suffixes like `sm_90a` return None because
    they only match the exact (major, minor) capability.
    """
    if not isinstance(tag, str) or not tag.startswith(prefix):
        return None
    digits = tag[len(prefix):]
    if len(digits) < 2 or not digits.isdigit():
        return None
    return int(digits[:-1]), int(digits[-1])


def _cuda_arch_supported(major, minor, arch_have):
    """Whether a CUDA wheel's `get_arch_list()` can run on compute capability (major, minor).

    1. Exact `sm_XY` or `sm_XYa` match -> runs natively.
    2. Same-major `sm_X<w_minor>` with `w_minor <= minor` -> binary SASS forward-compatible.
    3. Same-major `compute_X<w_minor>` with `w_minor <= minor` -> PTX JIT-compatible.
    """
    if not arch_have:
        return True
    arch_needed = f"sm_{major}{minor}"
    if arch_needed in arch_have or f"{arch_needed}a" in arch_have:
        return True
    for tag in arch_have:
        parsed = _parse_cuda_arch_tag(tag, "sm_") or _parse_cuda_arch_tag(tag, "compute_")
        if parsed is not None and parsed[0] == major and parsed[1] <= minor:
            return True
    return False


def _check_arch_compat(device_idx):
    """Returns (compatible, arch_needed, arch_have).

    ROCm: the gfx target against the build's list (_rocm_arch_supported). A chip the build
    lacks can segfault on its first tensor instead of raising, so it has to be caught here.

    CUDA compatibility rules:
      1. Exact sm_XY / sm_XYa match → runs natively.
      2. Same-major sm_X<w_minor> with w_minor <= minor → runs natively (SASS is forward-
         compatible within the same major architecture, never backward: sm_89 runs sm_80/86,
         whereas sm_80 cannot run sm_86/89).
      3. Same-major compute_X<w_minor> with w_minor <= minor → runs via PTX JIT.
      4. Otherwise: no path from this wheel → incompatible (e.g. RTX 50-series sm_120 on a
         wheel that only carries sm_75..sm_90 and no compute_12X PTX)."""
    if getattr(torch.version, "hip", None):
        try:
            gfx = str(getattr(torch.cuda.get_device_properties(device_idx), "gcnArchName", "") or "")
        except Exception:
            return True, "rocm", []
        try:
            arch_have = [str(a) for a in torch.cuda.get_arch_list()]
        except Exception:
            arch_have = []
        return _rocm_arch_supported(gfx, arch_have), (gfx.split(":")[0] or "rocm"), arch_have
    try:
        major, minor = torch.cuda.get_device_capability(device_idx)
    except Exception:
        return True, "?", []
    arch_needed = f"sm_{major}{minor}"
    try:
        arch_have = list(torch.cuda.get_arch_list())
    except Exception:
        arch_have = []
    if not arch_have:
        # Cannot determine — fail open (don't block training on older torch builds
        # that don't expose get_arch_list). Worst case: user sees the runtime
        # cudaErrorNoKernelImageForDevice instead of a pre-flight message.
        return True, arch_needed, []

    return _cuda_arch_supported(major, minor, arch_have), arch_needed, arch_have
def _is_directml(t):
    try: return t.device.type == 'privateuseone'
    except Exception: return False
def _is_directml_device(d):
    try: return d.type == 'privateuseone'
    except Exception: return False

def _is_accel_error(msg):
    m = msg.lower()
    return any(k in m for k in ("privateuse1", "unbox expects", "not implemented for", "not supported", "unsupported data type", "bfloat16", "internal assert", "dml", "scatter", "compilegraph", "out of memory", "allocation", "device_type", "not implemented for unique"))

_OOM_MARKERS = ("out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
                "cublas_status_not_initialized", "cusolver_status_alloc_failed")

def _is_oom(e):
    """Allocation failures count as OOM, including cuBLAS/cuDNN handle creation: when the GPU is full they fail
    with CUBLAS_STATUS_ALLOC_FAILED instead of 'out of memory' and used to skip the VRAM ladder entirely."""
    if isinstance(e, torch.cuda.OutOfMemoryError): return True
    if isinstance(e, RuntimeError):
        m = str(e).lower()
        return any(k in m for k in _OOM_MARKERS)
    return False

def _clear_accel_cache(device):
    try:
        if device is not None and device.type == 'cuda': torch.cuda.empty_cache()
        elif device is not None and device.type == 'xpu': torch.xpu.empty_cache()
        elif device is not None and device.type == 'mps': torch.mps.empty_cache()
    except Exception: pass
    gc.collect()

def _cuda_device_index(device=None):
    """Index of the active CUDA/ROCm training device, falling back to current_device() then 0."""
    dev = device if device is not None else device_state.train_device
    if isinstance(dev, int) and not isinstance(dev, bool):
        return dev
    if dev is not None and getattr(dev, "type", "cuda") == "cuda":
        idx = getattr(dev, "index", None)
        if isinstance(idx, int) and not isinstance(idx, bool):
            return idx
    try:
        cur = torch.cuda.current_device()
        if isinstance(cur, int) and not isinstance(cur, bool):
            return cur
    except Exception:
        pass
    return 0

def _rocm_gfx_name(device=None):
    """Normalised ROCm gcnArchName (bare, lower-case, e.g. 'gfx1030') for `device`, or ''."""
    if device is not None and not isinstance(device, (int, bool)) and getattr(device, "type", "cuda") != "cuda":
        return ""
    try:
        dev_cls = getattr(torch, "device", None)
        target = device if (isinstance(dev_cls, type) and isinstance(device, dev_cls)) else _cuda_device_index(device)
        return _parse_rocm_gfx(getattr(torch.cuda.get_device_properties(target), "gcnArchName", ""))
    except Exception:
        return ""

def _bf16_emulated_rocm(device=None):
    """True on ROCm GPUs where bf16 is software-emulated rather than native: RDNA1/RDNA2
    (gfx10xx — gfx1010..gfx1036) has no bf16 arithmetic in the ISA, so rocBLAS emulates the
    GEMMs and every bf16 elementwise op pays convert overhead. Measured on gfx1030 (PRO V620,
    ROCm 6.4, bs=2 sl=2048 full-model fwd+bwd+adamw32): emulated-bf16 autocast runs 332 tok/s
    vs 1596 tok/s for fp32 — 4.8x slower; raw GEMM 9.6-11.0 TFLOPS bf16 vs 15.8-19.3 fp32.
    The family-wide claim is inferred from the ISA (no RDNA1/2 part has native bf16; RDNA3 is
    gfx11xx and CDNA2+ is gfx90a/gfx94x, both native), not measured on every variant. fp32 is
    the faster, equally-valid path on gfx10xx, so autocast-bf16 is skipped there by default.
    CROWDGPT_AUTOCAST=bf16 forces bf16 anyway; CROWDGPT_AUTOCAST=fp32 forces fp32 everywhere."""
    return _rocm_gfx_name(device).startswith("gfx10")

def _bf16_emulated_cuda(device=None):
    """True on pre-Ampere NVIDIA CUDA GPUs (compute capability < 8.0: Maxwell/Pascal/Volta/Turing)
    where PyTorch 2.4+ reports ``torch.cuda.is_bf16_supported() == True`` via software emulation.
    Measured on GTX 1080 Ti (sm_61, PyTorch 2.5.1+cu124): neither Flash nor Mem-Efficient SDPA
    supports bf16 below sm_80, so SDPA falls back to ``math`` attention (1-2 GiB 4096x4096 matrix
    -> OOM even at bs=1, ckpt=28/28), Inductor skips bf16 below sm_80, and emulated-bf16 DeltaNet
    is 42% slower than fp32 (124.5 ms vs 87.9 ms/layer). Prefer fp32 unless
    ``CROWDGPT_AUTOCAST=bf16`` explicitly forces bf16."""
    try:
        idx = _cuda_device_index(device)
        cap = torch.cuda.get_device_capability(idx)
        if (isinstance(cap, tuple) and len(cap) >= 1
                and isinstance(cap[0], int) and not isinstance(cap[0], bool)):
            return cap[0] < 8
    except Exception:
        pass
    return False

def _pick_autocast(backend):
    if backend in ("DIRECTML", "CPU"): return False, None
    force = (os.environ.get("CROWDGPT_AUTOCAST") or "auto").strip().lower()
    if force == "fp32": return False, None
    try:
        if backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            # ROCm gfx10xx (RDNA1/2) and pre-Ampere CUDA (sm < 8.0): bf16 "works" via
            # software emulation, but lacks native Tensor/MFMA and fused SDPA support;
            # prefer fp32 unless bf16 is explicitly forced via CROWDGPT_AUTOCAST.
            skip = force != "bf16" and (
                (backend == "ROCM" and _bf16_emulated_rocm())
                or (backend == "CUDA" and _bf16_emulated_cuda())
            )
            if not skip and torch.cuda.is_bf16_supported(): return True, torch.bfloat16
        if backend == "XPU" and hasattr(torch, "xpu") and torch.xpu.is_bf16_supported(): return True, torch.bfloat16
    except Exception: pass
    return False, None
