"""Choosing an attention kernel per device, by probing, and demoting one that fails."""
import logging, math, subprocess, sys, time
import torch

from crowdgpt.client.core import config, envvars, training_opts
from crowdgpt.client.device import accel, device_state
from crowdgpt.client.model import kernels

log = logging.getLogger("client")


_ATTN_CHOICE = {}    # (device.type, device.index) -> kernel name
_ATTN_REPORT = {}    # same key -> what _select_attention measured, for logs and the bench

def _attn_key(device):
    # The model selects on torch.device("mps"), but its tensors report mps:0.
    index = device.index if device.index is not None or device.type == "cpu" else 0
    return (device.type, index)

_APPLE_CHIP = None

def _apple_chip_name():
    """The Mac's chip, e.g. "Apple M1 Max"; "" when unknown. Asked once."""
    global _APPLE_CHIP
    if _APPLE_CHIP is not None: return _APPLE_CHIP
    _APPLE_CHIP = ""
    if sys.platform != "darwin": return _APPLE_CHIP
    try:
        _APPLE_CHIP = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                     timeout=5).stdout.strip()
    except Exception:
        pass
    return _APPLE_CHIP

def _attn_shape(shape=None):
    """(query heads, KV heads, head dim) the model attends with. Defaults to the v1.6 config."""
    if shape is None: return (config.N_HEADS, config.N_KV_HEADS, config.HEAD_DIM)
    return tuple(int(x) for x in shape)

def _attn_default_order(device, head_dim=None):
    """The kernels auto tries on ``device``, best first.

    These are per-device defaults, so two auto clients can run different kernels.
    MX250 and DirectML have one kernel each. ROCm follows the arch of ``device``.
    MPS puts flash_metal first when the head dim is 96, and mlx_metal ahead of it
    on Max and Ultra chips. Everything else gets SDPA. `_select_attention` also
    times sdpa against sdpa_chunkbwd on NVIDIA FP32 and keeps the faster.
    ``head_dim`` defaults to the v1.6 config.
    """
    if head_dim is None: head_dim = config.HEAD_DIM
    if device_state.low_vram_device is not None and device == device_state.low_vram_device: return ["mx250"]
    if accel._is_directml_device(device): return ["sdpa_host"]
    if device.type == 'cuda' and getattr(torch.version, 'hip', None):
        if envvars.env_flag('CROWDGPT_ROCM_SDPA', kernels._rocm_sdpa_default(device) != '0'): return ["sdpa", "chunked"]
        # Chunked-preferred, SDPA kept as a fallback: the win is measured on gfx1030,
        # so a part that fails the setup check drops to SDPA instead of erroring.
        # Default on gfx1030 only (the measured part); the other RDNA2 dies reach
        # this line through CROWDGPT_ROCM_SDPA=0. gfx115x is chunked-only.
        if kernels._rocm_gfx(device).startswith("gfx103"): return ["chunked", "sdpa"]
        return ["chunked"]
    # MPS: SDPA's own backward is 77 ms of 84 per block; same forward, chunked backward.
    # flash_metal goes first where its shader compiles: +3.7% over sdpa_chunkbwd end to end
    # (M1 Max, production shape). The setup check still verifies it before training uses it.
    if device.type == 'mps':
        order = ["sdpa_chunkbwd", "sdpa", "sdpa_expanded"] if kernels._SDPA_GQA else ["sdpa", "sdpa_expanded"]
        if kernels._FLASH_METAL_OK and head_dim == 96: order = ["flash_metal"] + order
        # mlx_metal ahead of it on Max/Ultra GPUs: +11.5% over flash_metal end to end (M1 Max, production shape,
        # 4 rounds). Its GEMM tiles are MLX's pick for that class; other chips can opt in (CROWDGPT_ATTN=mlx_metal
        # or fastest) until they're measured.
        if kernels._MLX_METAL_OK and head_dim in kernels._MX_TILE and _apple_chip_name().endswith(("Max", "Ultra")):
            order = ["mlx_metal"] + order
        return order
    return ["sdpa", "sdpa_expanded"]

def _attention_kernel(device):
    """The kernel name for ``device``; the default order's first entry until selected."""
    key = _attn_key(device)
    name = _ATTN_CHOICE.get(key)
    if name is None:
        name = _ATTN_CHOICE[key] = _attn_default_order(device)[0]
    return name

def _attn_demote(device, failed, exc):
    """A kernel raised at a shape the setup check did not cover: move down the order."""
    order = _ATTN_REPORT.get(_attn_key(device), {}).get("order") or _attn_default_order(device)
    rest = order[order.index(failed) + 1:] if failed in order else [n for n in order if n != failed]
    if not rest: return None
    _ATTN_CHOICE[_attn_key(device)] = rest[0]
    log.warning(f"[ATTN] {failed} failed on {device} ({type(exc).__name__}: {exc}); using {rest[0]} from now on")
    return rest[0]

def _device_sync(device):
    try:
        if device.type == "cuda": torch.cuda.synchronize(device)
        elif device.type == "mps": torch.mps.synchronize()
        elif device.type == "xpu": torch.xpu.synchronize(device)
    except Exception: pass

def _attn_probe(name, device, sl, dtype, timed=False, reps=3, shape=None):
    """Run ``name`` forward+backward on one sequence; check it against an fp32 CPU reference.

    Returns seconds per fwd+bwd when ``timed`` else 0.0. Raises when the kernel
    fails or its output disagrees with the reference. ``shape`` is (query heads,
    KV heads, head dim) and defaults to the v1.6 config.
    """
    nh, nkv, hd = _attn_shape(shape)
    fn = kernels._ATTN_KERNELS[name]
    g = torch.Generator().manual_seed(1234)
    tc = min(int(sl), 256)                    # correctness on a short sequence
    q0 = torch.randn(1, nh, tc, hd, generator=g)
    k0 = torch.randn(1, nkv, tc, hd, generator=g)
    v0 = torch.randn(1, nkv, tc, hd, generator=g)
    ref = kernels._attn_sdpa_expanded(q0, k0, v0)
    q, k, v = (t.to(device, dtype=dtype) for t in (q0, k0, v0))
    out = fn(q, k, v).float().cpu()
    tol = 2e-3 if dtype == torch.float32 else 6e-2
    err = (out - ref).abs().max().item()
    if not math.isfinite(err) or err > tol:
        raise ValueError(f"max |diff| {err:.3g} vs the fp32 reference (tolerance {tol:g})")
    # Gradients too, past one backward block (blocked backwards fail across blocks).
    # Two full _MX_BLOCK rows (1024) satisfy mlx_metal's T % _MX_BLOCK == 0 gate so its
    # own blocked backward is checked instead of silently falling back to flash_metal.
    tg = min(int(sl), 2 * kernels._MX_BLOCK)
    qkv0 = [torch.randn(1, h, tg, hd, generator=g) for h in (nh, nkv, nkv)]
    go = torch.randn(1, nh, tg, hd, generator=g)
    ref_in = [t.clone().requires_grad_(True) for t in qkv0]
    ref_g = torch.autograd.grad(kernels._attn_sdpa_expanded(*ref_in), ref_in, go)
    dev_in = [t.to(device, dtype=dtype).requires_grad_(True) for t in qkv0]
    dev_g = torch.autograd.grad(fn(*dev_in), dev_in, go.to(device, dtype=dtype))
    gtol = 1e-3 if dtype == torch.float32 else 3e-2
    for gname, a, b in zip(("dq", "dk", "dv"), dev_g, ref_g):
        rel = ((a.float().cpu() - b).norm() / b.norm()).item()
        if not math.isfinite(rel) or rel > gtol:
            raise ValueError(f"{gname} gradient off by {rel:.3g} (relative) vs the fp32 reference at {tg} tokens (tolerance {gtol:g})")
    # Then the training length, forward and backward, which is where kernels fail.
    # Inputs come from a private CPU generator: the global RNG (cohort seeds) is untouched.
    full = [torch.randn(1, h, sl, hd, generator=g).to(device, dtype=dtype) for h in (nh, nkv, nkv)]
    def once():
        qf, kf, vf = (t.detach().requires_grad_(True) for t in full)
        o = fn(qf, kf, vf)
        # A build can expose the selector yet silently dispatch another SDPA backend.
        if name == "cudnn" and "cudnn" not in type(o.grad_fn).__name__.lower():
            raise RuntimeError("Training-length attention did not dispatch to cuDNN")
        torch.autograd.grad(o.float().sum(), (qf, kf, vf))
    once(); _device_sync(device)
    if not timed: return 0.0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); once(); _device_sync(device); times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]

def _select_attention(device, sl=config.MAX_SEQ_LEN, autocast=(False, None), emit=None, shape=None):
    """Pick the attention kernel for ``device``. Probe again if a new cohort needs it.

    ``shape`` is (query heads, KV heads, head dim) and defaults to the v1.6 config.
    A cached pick that was checked at another length, dtype or shape is checked
    again at the new one. The pick is kept if it still passes.
    """
    if device is None: device = torch.device("cpu")
    key = _attn_key(device)
    say = (lambda m: emit('log', m)) if emit else log.info
    mode = training_opts.effective_attn()
    shape = _attn_shape(shape)
    order = _attn_default_order(device, shape[2])
    dtype = autocast[1] if autocast and autocast[0] and autocast[1] is not None else torch.float32
    if mode == "cudnn" and (device.type != "cuda" or getattr(torch.version, "hip", None)
                            or dtype not in (torch.float16, torch.bfloat16)):
        say("CROWDGPT_ATTN=cudnn requires NVIDIA CUDA with BF16 or FP16. Using auto.")
        mode = "auto"
    # On gfx1201 the FP32 math SDPA path materialises the 4096 x 4096
    # attention scores. BF16 still benefits from fused SDPA.
    if (mode == "auto" and sl >= 4096 and dtype == torch.float32
            and device.type == "cuda" and getattr(torch.version, "hip", None)
            and envvars.env_flag("CROWDGPT_ROCM_SDPA") is None
            and accel._rocm_gfx_name(device) == "gfx1201"):
        order = ["chunked", "sdpa"]
    # NVIDIA FP32 has no flash kernel, and the backward of the memory-efficient kernel SDPA
    # runs instead is slow on some cards: 158 ms for one 4,096-token row on the card it was
    # measured on, against 48 ms for sdpa_chunkbwd with the same forward. Time both, keep the faster.
    nvidia_fp32 = (mode == "auto" and dtype == torch.float32 and device.type == "cuda"
                   and not getattr(torch.version, "hip", None) and order == ["sdpa", "sdpa_expanded"])
    if nvidia_fp32:
        order = ["sdpa", "sdpa_chunkbwd", "sdpa_expanded"]
    previous = _ATTN_REPORT.get(key)
    single = mode == "legacy" or order[0] in ("mx250", "sdpa_host")
    if previous and previous.get("order") == order and previous.get("policy") == mode:
        same = (previous.get("dtype") == str(dtype) and previous.get("sl") == sl
                and previous.get("shape") == shape)
        if same or single: return _ATTN_CHOICE[key]
        # The pick was checked at another length, dtype or shape. cudnn and fastest select
        # again as before. Any other policy keeps its pick if the pick still passes there.
        name = _ATTN_CHOICE.get(key)
        if mode not in ("cudnn", "fastest") and name is not None:
            try:
                _attn_probe(name, device, sl, dtype, shape=shape)
            except Exception as exc:
                say(f"⚠️ Attention kernel {name} failed its check at {sl} tokens, {dtype} "
                    f"({type(exc).__name__}: {str(exc)[:160]}). Selecting again.")
                accel._clear_accel_cache(device)
            else:
                previous.update(dtype=str(dtype), sl=sl, shape=shape)
                return name
    report = {"policy": mode, "device": str(device), "dtype": str(dtype), "tried": {}, "order": order,
              "sl": sl, "shape": shape}
    if single:
        # MX250 runs its own self-test at setup; DirectML has a single path.
        name = "legacy" if mode == "legacy" else order[0]
        _ATTN_CHOICE[key] = name; report["kernel"] = name; _ATTN_REPORT[key] = report
        say(f"⚡ Attention kernel: {name} ({mode})")
        return name
    if mode == "fastest": candidates = list(dict.fromkeys(order + list(kernels._ATTN_FORCEABLE)))
    elif mode in kernels._ATTN_FORCEABLE or mode in kernels._ATTN_EXPLICIT: candidates = list(dict.fromkeys([mode] + order))
    else:
        if mode != "auto": say(f"⚠️ CROWDGPT_ATTN={mode!r} is not a known policy; using auto")
        mode = report["policy"] = "auto"; candidates = order
    timed = mode == "fastest" or nvidia_fp32; passed = {}
    for name in candidates:
        try:
            passed[name] = _attn_probe(name, device, sl, dtype, timed=timed, shape=shape)
            report["tried"][name] = round(passed[name], 5) if timed else "ok"
            if not timed: break
        except Exception as exc:
            report["tried"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
            accel._clear_accel_cache(device)
    if passed:
        name = min(passed, key=passed.get) if timed else next(iter(passed))
    else:
        name = order[0]    # nothing passed the check: keep the old behaviour and its runtime fallback
        say(f"⚠️ No attention kernel passed the setup check on {device}; keeping {name}")
    _ATTN_CHOICE[key] = name; report["kernel"] = name; _ATTN_REPORT[key] = report
    if timed:
        cells = ", ".join(f"{n} {t * 1000:.1f} ms" if isinstance(t, float) else f"{n} failed"
                          for n, t in report["tried"].items())
        say(f"⚡ Attention kernel: {name} (fastest of {cells}; fwd+bwd, 1 x {sl} tokens)")
    else:
        say(f"⚡ Attention kernel: {name} ({mode})")
    return name

def _reset_attention_choice():
    _ATTN_CHOICE.clear(); _ATTN_REPORT.clear(); kernels._ROCM_BY_INDEX.clear()
