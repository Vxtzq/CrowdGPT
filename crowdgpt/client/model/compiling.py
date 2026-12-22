"""torch.compile of the blocks that live on the device, with warm-up and fallback to eager."""
import logging, os, time
import torch
import torch.nn as nn

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, accel
from crowdgpt.client.model import kernel_select

log = logging.getLogger("client")


# ---------------------------------------------------------------------------
# Default-on torch.compile of the resident transformer blocks.
#
# Resident blocks on the training device are compiled automatically on supported
# backends (CUDA/ROCm/MPS/CPU); DirectML and older PyTorch fall back to eager.
# Streamed blocks (weights copied in from RAM per step) stay eager: functional_call
# swaps their parameters each call, which a compiled graph would have to re-guard.
# The head, loss and engram are not compiled. CROWDGPT_COMPILE_BACKEND picks the
# backend (default inductor; aot_eager checks the plumbing without generating
# kernels). nn.Module.compile keeps parameter names, so checkpoints and delta
# layout are unchanged.
# ---------------------------------------------------------------------------

_COMPILE_RUNTIME_OK = None   # None = untested, True = compiled ok, False = eager fallback

def _compile_requested(device=None):
    """Block compilation is always on, on every supported device (no opt-in flag).

    Measured +17% tokens/s on an M1 Max (bs 2, seq 2048, MPS, inductor). A failure
    at the warm-up leaves the blocks eager, so a device that cannot compile still
    trains.
    """
    return True

def _predict_compiled(device=None):
    """Whether this client is expected to run compiled blocks (for X-Client-Compiled)."""
    dev = device_state.train_device if device is None else device
    if _COMPILE_RUNTIME_OK is False:
        return False
    if not _compile_requested(dev):
        return False
    if dev is not None and accel._is_directml_device(dev):
        return False
    if dev is not None and _inductor_skip_reason(dev):
        return False
    nn_mod = getattr(nn, "Module", None)
    if nn_mod is None or not hasattr(nn_mod, "compile"):
        return False
    return True

def _compile_backend():
    return (os.environ.get("CROWDGPT_COMPILE_BACKEND") or "inductor").strip()

def _inductor_skip_reason(dev, autocast=(False, None)):
    """Why inductor would leave the blocks eager on this CUDA device, or None.

    Triton needs compute capability 7.0+. Below 8.0, inductor skips bf16 graphs with only a
    warning, so a warm-up under bf16 autocast passes and the blocks still run eager (dynamo then
    keeps that code eager for the rest of the process, fp32 calls included).
    """
    if getattr(dev, "type", None) != "cuda" or getattr(torch.version, "hip", None) or _compile_backend() != "inductor":
        return None
    try: major, minor = torch.cuda.get_device_capability(dev)
    except Exception: return None
    if major < 7:
        return f"Triton needs CUDA compute capability 7.0+, this GPU is {major}.{minor}"
    if autocast and autocast[0] and autocast[1] is torch.bfloat16 and major < 8:
        return f"inductor does not compile bf16 below compute capability 8.0, this GPU is {major}.{minor}"
    return None

def _set_block_compiled(block, on, backend="inductor"):
    if on: block.compile(backend=backend, dynamic=False)
    else: block._compiled_call_impl = None

def _resident_block_ids(model):
    if model.main_device is None or model.main_device.type == "cpu": return list(range(len(model.blocks)))
    return sorted(i for i in model.gpu_layer_set if i < len(model.blocks))

def _apply_block_compile(model, bs, sl, autocast=(False, None), emit=None):
    """Compile the resident blocks and warm one up so a failure shows now, not mid-round.

    Returns True when the blocks run compiled. Any failure leaves them eager.
    """
    global _COMPILE_RUNTIME_OK
    say = (lambda m: emit('log', m)) if emit else log.info
    model._compiled_blocks = set(); model._compile_status = "off"
    dev = model.main_device if model.main_device is not None else torch.device("cpu")
    if not _compile_requested(dev):
        _COMPILE_RUNTIME_OK = False; return False
    if accel._is_directml_device(dev):
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "unsupported (DirectML)"; say("⚙️ torch.compile skipped: DirectML is not supported"); return False
    if not hasattr(nn.Module, "compile"):
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "unsupported (torch too old)"; say(f"⚙️ torch.compile skipped: torch {torch.__version__} has no nn.Module.compile"); return False
    reason = _inductor_skip_reason(dev, autocast)
    if reason:
        _COMPILE_RUNTIME_OK = False
        model._compile_status = f"unsupported ({reason})"; say(f"⚙️ torch.compile skipped: {reason}; the blocks run eager"); return False
    ids = _resident_block_ids(model)
    if not ids:
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "no resident blocks"; say("⚙️ torch.compile skipped: every block is streamed from RAM"); return False
    backend = _compile_backend()
    if (
        getattr(model, "_is_crowd_v17", False)
        and backend == "inductor"
        and getattr(dev, "type", None) == "cuda"
        and getattr(torch.version, "hip", None)
        and os.environ.get("CROWDGPT_V17_ROCM_COMPILE", "0").strip().lower() not in ("1", "true", "yes")
    ):
        # On ROCm (verified on gfx1201 / torch 2.9.1+rocm7.2), inductor codegen for fused
        # CrowdV17 blocks stalls for >10 min in LLVM/Triton compilation while eager + fla-core
        # already runs at full speed (~45 ms/block). Leave _COMPILE_RUNTIME_OK untouched so all
        # ROCm peers stay aligned in matchmaking; v1.6 SotaGPT is unaffected.
        model._compile_status = "off (CrowdV17 ROCm eager)"
        say("⚙️ torch.compile skipped for CrowdV17 on ROCm (running eager; set CROWDGPT_V17_ROCM_COMPILE=1 to force)")
        return False
    if backend == "inductor" and dev.type == "cuda":
        # Inductor on CUDA/ROCm generates Triton kernels; without Triton the warm-up
        # below runs codegen subprocesses and allocates heavily before failing. Probe
        # cheaply and stay eager instead (CPU/MPS inductor does not need Triton).
        try:
            import triton  # noqa: F401
        except ImportError:
            _COMPILE_RUNTIME_OK = False
            model._compile_status = "off (no triton)"
            say("⚙️ torch.compile skipped: no working Triton installation; running eager"); return False
    try:
        for i in ids: _set_block_compiled(model.blocks[i], True, backend)
        model._compiled_blocks = set(ids)
        t0 = time.perf_counter()
        if getattr(model, "_is_crowd_v17", False):
            # Warm both a Full-GQA block and (if resident) a Gated DeltaNet block so
            # any compile failure on either block type surfaces before step 0.
            warm_ids = []
            for want_dn in (False, True):
                for bi in ids:
                    if bool(getattr(model.blocks[bi], "use_deltanet", False)) == want_dn:
                        warm_ids.append(bi)
                        break
            warm_ids = warm_ids or [ids[0]]
            for idx, bi in enumerate(warm_ids, 1):
                kind = "DeltaNet" if getattr(model.blocks[bi], "use_deltanet", False) else "attention"
                say(f"Compiling Crowd-v1.7 {kind} kernels ({idx}/{len(warm_ids)}). "
                    "The first run can take several minutes.")
                _warm_compiled_block(model, bi, bs, sl, autocast)
        else:
            _warm_compiled_block(model, ids[0], bs, sl, autocast)
        _COMPILE_RUNTIME_OK = True
        model._compile_status = f"on ({backend})"
        say(f"⚙️ torch.compile ({backend}): {len(ids)}/{len(model.blocks)} blocks compiled, "
            f"first compile took {time.perf_counter() - t0:.1f} s")
        return True
    except Exception as exc:
        if accel._is_oom(exc):
            accel._clear_accel_cache(dev)
            _COMPILE_RUNTIME_OK = True
            model._compile_status = f"on ({backend}, warm-up skipped)"
            say(f"⚙️ torch.compile ({backend}): warm-up ran out of memory; compiling on the first step instead")
            return True
        for i in ids: _set_block_compiled(model.blocks[i], False)
        _COMPILE_RUNTIME_OK = False
        model._compiled_blocks = set(); model._compile_status = f"failed ({type(exc).__name__})"
        say(f"⚠️ torch.compile ({backend}) failed, running eager: {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}")
        return False

def _warm_compiled_block(model, i, bs, sl, autocast):
    """One forward+backward through block ``i`` without touching any .grad."""
    block = model.blocks[i]; dev = model.main_device
    if dev.type == 'cpu': cos, sin = model.freqs_cos_cpu, model.freqs_sin_cpu
    else: cos, sin = model.freqs_cos_main, model.freqs_sin_main
    g = torch.Generator().manual_seed(1234)    # leave the global RNG (cohort seeds) untouched
    dim = int(getattr(model, "hidden_size", config.DIM))
    x = torch.randn(int(bs), int(sl), dim, generator=g).to(dev).requires_grad_(True)
    params = [p for p in block.parameters() if p.requires_grad]
    use_ac = bool(autocast and autocast[0] and autocast[1] is not None)
    if getattr(model, "_is_crowd_v17", False):
        lp = 0 if getattr(block, "is_core", False) else -1
        if use_ac:
            with torch.autocast(device_type=dev.type, dtype=autocast[1]):
                out, _ = block(x, cos, sin, lp, None, False)
        else:
            out, _ = block(x, cos, sin, lp, None, False)
    elif use_ac:
        with torch.autocast(device_type=dev.type, dtype=autocast[1]): out = block(x, cos, sin, True)
    else: out = block(x, cos, sin, True)
    torch.autograd.grad(out.float().sum(), [x] + params)
    kernel_select._device_sync(dev)
