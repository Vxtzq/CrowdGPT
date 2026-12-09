"""Rotary positions, attention kernels with per-device selection, and grouped-query attention."""
import logging, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import config
from ..device import hardware

log = logging.getLogger("client")


def precompute_freqs(dim, sl, dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    f = torch.einsum("i,j->ij", torch.arange(sl, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos()[None, None, :, :].to(dev), e.sin()[None, None, :, :].to(dev)

def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)

def _sdpa_supports_gqa():
    """torch>=2.5 exposes enable_gqa on SDPA; older builds reject the kwarg."""
    try: return "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")
    except Exception: return False

_SDPA_GQA = _sdpa_supports_gqa()
_MX250_ATTN_DEVICE = None

# ---------------------------------------------------------------------------
# Attention kernels, picked once per device instead of on every forward.
#
# The old forward re-decided the kernel on every call (MX250? DirectML? ROCm and
# which env flag? try SDPA, fall back on error). That is cheap in eager mode,
# but the try/except, env reads and lazy imports split a torch.compile graph
# into pieces. Now the decision happens at model build (`_select_attention`),
# the forward looks up one kernel and calls it, and the kernel that ran is
# logged.
#
# CROWDGPT_ATTN picks the policy:
#   auto     (default) the same order the old inline dispatch tried, checked
#            once on a small batch; the fleet keeps its numerics
#   fastest  time every candidate that passes the check and keep the quickest
#   legacy   the old inline dispatch, verbatim
#   sdpa | sdpa_expanded | chunked   force one kernel (checked, then auto order)
# ---------------------------------------------------------------------------

def _expand_kv_heads(t, nh):
    """[B, nkv, T, D] -> [B, nh, T, D] by repeating each KV head nh/nkv times."""
    B, nkv, T, D = t.shape
    if nkv == nh: return t
    return t.unsqueeze(2).expand(B, nkv, nh // nkv, T, D).reshape(B, nh, T, D)

def _attn_sdpa(q, k, v):
    # SDPA can broadcast grouped KV heads, so keep K/V unexpanded on torch>=2.5.
    if _SDPA_GQA and k.size(1) != q.size(1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    nh = q.size(1)
    return F.scaled_dot_product_attention(q, _expand_kv_heads(k, nh), _expand_kv_heads(v, nh), is_causal=True)

def _attn_sdpa_expanded(q, k, v):
    nh = q.size(1)
    return F.scaled_dot_product_attention(q, _expand_kv_heads(k, nh), _expand_kv_heads(v, nh), is_causal=True)

def _attn_chunked(q, k, v, cs=64):
    """Causal attention in 64-row query chunks with an fp32 softmax."""
    nh = q.size(1); k = _expand_kv_heads(k, nh); v = _expand_kv_heads(v, nh)
    T = q.size(2); chunks = []
    for i in range(0, T, cs):
        e = min(i + cs, T)
        aw = (q[:, :, i:e, :] @ k[:, :, :e, :].transpose(-2, -1)) * (1.0 / math.sqrt(config.HEAD_DIM))
        ri = torch.arange(i, e, device=q.device).unsqueeze(1); ci = torch.arange(e, device=q.device).unsqueeze(0)
        aw = aw.masked_fill(~(ci <= ri).unsqueeze(0).unsqueeze(0), float('-inf'))
        chunks.append(F.softmax(aw, dim=-1, dtype=torch.float32).to(q.dtype) @ v[:, :, :e, :])
    return torch.cat(chunks, dim=2)

def _attn_sdpa_host(q, k, v):
    """DirectML: run SDPA on the CPU and bring the result back."""
    return _attn_sdpa(q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu()).to(q.device)

def _attn_mx250(q, k, v):
    """MX250 64-row tiled kernel (verified at setup); fp32 only, SDPA otherwise."""
    if q.dtype == torch.float32:
        if not _SDPA_GQA: k, v = _expand_kv_heads(k, q.size(1)), _expand_kv_heads(v, q.size(1))
        from ..training.lowmem.mx250.tiled import tiled_attention
        return tiled_attention(q, k, v)
    return _attn_sdpa(q, k, v)

def _attn_legacy(q, k, v):
    """The pre-selection inline dispatch, kept verbatim for CROWDGPT_ATTN=legacy."""
    nh = q.size(1); gqa = _SDPA_GQA and k.size(1) != nh
    if not gqa: k, v = _expand_kv_heads(k, nh), _expand_kv_heads(v, nh)
    gk = {"enable_gqa": True} if gqa else {}
    if _MX250_ATTN_DEVICE == q.device and q.dtype == torch.float32:
        from ..training.lowmem.mx250.tiled import tiled_attention
        return tiled_attention(q, k, v)
    if hardware._is_directml(q):
        return F.scaled_dot_product_attention(q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu(), is_causal=True, **gk).to(q.device)
    if q.device.type == 'cuda' and getattr(torch.version, 'hip', None):
        if os.environ.get('CROWDGPT_ROCM_SDPA', _rocm_sdpa_default()) != '0':
            try: return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, **gk)
            except RuntimeError as exc:
                if hardware._is_oom(exc): raise
        return _attn_chunked(q, k, v)
    try: return F.scaled_dot_product_attention(q, k, v, is_causal=True, **gk)
    except (TypeError, NotImplementedError, RuntimeError) as exc:
        if not gqa or hardware._is_oom(exc): raise
        return _attn_sdpa_expanded(q, k, v)

_ATTN_KERNELS = {
    "sdpa": _attn_sdpa, "sdpa_expanded": _attn_sdpa_expanded, "chunked": _attn_chunked,
    "sdpa_host": _attn_sdpa_host, "mx250": _attn_mx250, "legacy": _attn_legacy,
}
_ATTN_FORCEABLE = ("sdpa", "sdpa_expanded", "chunked")
_ATTN_CHOICE = {}    # (device.type, device.index) -> kernel name
_ATTN_REPORT = {}    # same key -> what _select_attention measured, for logs and the bench

try: _torch_is_compiling = torch.compiler.is_compiling
except AttributeError:            # torch < 2.3: nothing can be compiling
    def _torch_is_compiling(): return False

def _attn_key(device):
    return (device.type, device.index)

def _attn_default_order(device):
    """The kernels the old inline dispatch tried on ``device``, in its order."""
    if _MX250_ATTN_DEVICE is not None and device == _MX250_ATTN_DEVICE: return ["mx250"]
    if hardware._is_directml_device(device): return ["sdpa_host"]
    if device.type == 'cuda' and getattr(torch.version, 'hip', None):
        if os.environ.get('CROWDGPT_ROCM_SDPA', _rocm_sdpa_default()) != '0': return ["sdpa", "chunked"]
        return ["chunked"]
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
    order = _attn_default_order(device)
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

def _attn_probe(name, device, sl, dtype, timed=False, reps=3):
    """Run ``name`` forward+backward on one sequence; check it against an fp32 CPU reference.

    Returns seconds per fwd+bwd when ``timed`` else 0.0. Raises when the kernel
    fails or its output disagrees with the reference.
    """
    fn = _ATTN_KERNELS[name]
    g = torch.Generator().manual_seed(1234)
    tc = min(int(sl), 256)                    # correctness on a short sequence
    q0 = torch.randn(1, config.N_HEADS, tc, config.HEAD_DIM, generator=g)
    k0 = torch.randn(1, config.N_KV_HEADS, tc, config.HEAD_DIM, generator=g)
    v0 = torch.randn(1, config.N_KV_HEADS, tc, config.HEAD_DIM, generator=g)
    ref = _attn_sdpa_expanded(q0, k0, v0)
    q, k, v = (t.to(device, dtype=dtype) for t in (q0, k0, v0))
    out = fn(q, k, v).float().cpu()
    tol = 2e-3 if dtype == torch.float32 else 6e-2
    err = (out - ref).abs().max().item()
    if not math.isfinite(err) or err > tol:
        raise ValueError(f"max |diff| {err:.3g} vs the fp32 reference (tolerance {tol:g})")
    # Then the training length, forward and backward, which is where kernels fail.
    # Inputs come from a private CPU generator: the global RNG (cohort seeds) is untouched.
    full = [torch.randn(1, h, sl, config.HEAD_DIM, generator=g).to(device, dtype=dtype) for h in (config.N_HEADS, config.N_KV_HEADS, config.N_KV_HEADS)]
    def once():
        qf, kf, vf = (t.detach().requires_grad_(True) for t in full)
        o = fn(qf, kf, vf)
        torch.autograd.grad(o.float().sum(), (qf, kf, vf))
    once(); _device_sync(device)
    if not timed: return 0.0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); once(); _device_sync(device); times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]

def _select_attention(device, sl=config.MAX_SEQ_LEN, autocast=(False, None), emit=None):
    """Pick the attention kernel for ``device`` once, before training. Returns its name."""
    if device is None: device = torch.device("cpu")
    key = _attn_key(device)
    if key in _ATTN_REPORT: return _ATTN_CHOICE[key]
    say = (lambda m: emit('log', m)) if emit else log.info
    mode = (os.environ.get("CROWDGPT_ATTN") or "auto").strip().lower()
    order = _attn_default_order(device)
    dtype = autocast[1] if autocast and autocast[0] and autocast[1] is not None else torch.float32
    report = {"policy": mode, "device": str(device), "dtype": str(dtype), "tried": {}}
    if mode == "legacy" or order[0] in ("mx250", "sdpa_host"):
        # MX250 runs its own self-test at setup; DirectML has a single path.
        name = "legacy" if mode == "legacy" else order[0]
        _ATTN_CHOICE[key] = name; report["kernel"] = name; _ATTN_REPORT[key] = report
        say(f"⚡ Attention kernel: {name} ({mode})")
        return name
    if mode == "fastest": candidates = list(dict.fromkeys(order + list(_ATTN_FORCEABLE)))
    elif mode in _ATTN_FORCEABLE: candidates = list(dict.fromkeys([mode] + order))
    else:
        if mode != "auto": say(f"⚠️ CROWDGPT_ATTN={mode!r} is not a known policy; using auto")
        mode = report["policy"] = "auto"; candidates = order
    timed = mode == "fastest"; passed = {}
    for name in candidates:
        try:
            passed[name] = _attn_probe(name, device, sl, dtype, timed=timed)
            report["tried"][name] = round(passed[name], 5) if timed else "ok"
            if not timed: break
        except Exception as exc:
            report["tried"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
            hardware._clear_accel_cache(device)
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
    _ATTN_CHOICE.clear(); _ATTN_REPORT.clear()

class GroupedQueryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.nh = config.N_HEADS; self.nkv = config.N_KV_HEADS; self.nrep = config.N_HEADS // config.N_KV_HEADS
        self.wq = nn.Linear(config.DIM, config.N_HEADS * config.HEAD_DIM, bias=False)
        self.wk = nn.Linear(config.DIM, config.N_KV_HEADS * config.HEAD_DIM, bias=False)
        self.wv = nn.Linear(config.DIM, config.N_KV_HEADS * config.HEAD_DIM, bias=False)
        self.wo = nn.Linear(config.DIM, config.DIM, bias=False)

    def forward(self, x, cos, sin, use_chunked=True):
        B, T, C = x.size()
        q = self.wq(x).view(B, T, self.nh, config.HEAD_DIM).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, config.HEAD_DIM).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, config.HEAD_DIM).transpose(1, 2)
        ct, st = cos[:, :, :T, :], sin[:, :, :T, :]
        q = q * ct + rotate_half(q) * st
        k = k * ct + rotate_half(k) * st
        if q.dtype != v.dtype or k.dtype != v.dtype: q, k = q.to(v.dtype), k.to(v.dtype)
        name = _attention_kernel(q.device)
        if _torch_is_compiling():
            # Inside a compiled block: one straight-line call, no try/except to break the graph.
            o = _ATTN_KERNELS[name](q, k, v)
        else:
            try: o = _ATTN_KERNELS[name](q, k, v)
            except (TypeError, NotImplementedError, RuntimeError) as exc:
                if hardware._is_oom(exc) or name == "legacy": raise
                nxt = _attn_demote(q.device, name, exc)
                if nxt is None: raise
                o = _ATTN_KERNELS[nxt](q, k, v)
        return self.wo(o.transpose(1, 2).contiguous().view(B, T, C))

    def _chunked_attn(self, q, k, v, T, cs=64):
        return _attn_chunked(q, k, v, cs)

_ROCM_SDPA_DEFAULT = None

def _rocm_sdpa_default():
    """Whether to try SDPA before the manual chunked attention on ROCm.

    gfx115x (Strix Halo / RDNA3.5 APUs) has no enabled AOTriton flash or
    memory-efficient backend, so SDPA falls back to the math kernel. Measured on
    a Radeon 890M (gfx1150), bs4 sl512: 4.79 s/step with SDPA vs 4.09 s/step with
    the chunked kernel, and 16.8 ms vs 6.3 ms for the attention op alone. Other
    ROCm parts keep SDPA. `CROWDGPT_ROCM_SDPA` overrides either way.
    """
    global _ROCM_SDPA_DEFAULT
    if _ROCM_SDPA_DEFAULT is not None: return _ROCM_SDPA_DEFAULT
    val = "1"
    try:
        gfx = str(torch.cuda.get_device_properties(0).gcnArchName or "")
        if gfx.startswith("gfx115"): val = "0"
    except Exception: pass
    _ROCM_SDPA_DEFAULT = val
    return val
