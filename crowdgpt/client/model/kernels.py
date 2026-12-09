"""The attention kernels: SDPA, expanded, chunked, host, tiled."""
import math, os
import torch
import torch.nn.functional as F

from crowdgpt.client.core import config
from crowdgpt.client.device import accel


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
        from crowdgpt.client.training.lowmem.mx250.tiled import tiled_attention
        return tiled_attention(q, k, v)
    return _attn_sdpa(q, k, v)

def _attn_legacy(q, k, v):
    """The pre-selection inline dispatch, kept verbatim for CROWDGPT_ATTN=legacy."""
    nh = q.size(1); gqa = _SDPA_GQA and k.size(1) != nh
    if not gqa: k, v = _expand_kv_heads(k, nh), _expand_kv_heads(v, nh)
    gk = {"enable_gqa": True} if gqa else {}
    if _MX250_ATTN_DEVICE == q.device and q.dtype == torch.float32:
        from crowdgpt.client.training.lowmem.mx250.tiled import tiled_attention
        return tiled_attention(q, k, v)
    if accel._is_directml(q):
        return F.scaled_dot_product_attention(q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu(), is_causal=True, **gk).to(q.device)
    if q.device.type == 'cuda' and getattr(torch.version, 'hip', None):
        if os.environ.get('CROWDGPT_ROCM_SDPA', _rocm_sdpa_default()) != '0':
            try: return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, **gk)
            except RuntimeError as exc:
                if accel._is_oom(exc): raise
        return _attn_chunked(q, k, v)
    try: return F.scaled_dot_product_attention(q, k, v, is_causal=True, **gk)
    except (TypeError, NotImplementedError, RuntimeError) as exc:
        if not gqa or accel._is_oom(exc): raise
        return _attn_sdpa_expanded(q, k, v)

_ATTN_KERNELS = {
    "sdpa": _attn_sdpa, "sdpa_expanded": _attn_sdpa_expanded, "chunked": _attn_chunked,
    "sdpa_host": _attn_sdpa_host, "mx250": _attn_mx250, "legacy": _attn_legacy,
}
_ATTN_FORCEABLE = ("sdpa", "sdpa_expanded", "chunked")

try: _torch_is_compiling = torch.compiler.is_compiling
except AttributeError:            # torch < 2.3: nothing can be compiling
    def _torch_is_compiling(): return False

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
