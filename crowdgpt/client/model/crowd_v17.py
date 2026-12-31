"""Dormant Crowd-v1.7 runtime: CrowdV17 model, tokenizer/architecture helpers and FLA/DeltaNet selection.

Activated only when the coordinator serves a v1.7 ``modelConfig``; v1.6 clients stay on SotaGPT.
"""
import logging, os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from crowdgpt.client.core import config, envvars, errors
from crowdgpt.client.device import device_state, accel, memory_estimate, placement, optim_capability
from crowdgpt.client.model import compiling, cuda_rtc, deltanet_cuda, deltanet_metal, engram_cuda, kernel_select, kernels, linear_cuda, param_layout, qk_norm_rope_cuda, rmsnorm_cuda, swiglu_cuda, swiglu_metal, transformer_block, vocab_head_cuda, vocab_head_metal
from crowdgpt.client.training import head_projection, saved_act_compress

log = logging.getLogger("client")
GB = 1024 ** 3

SUPPORTED_MODEL_VERSIONS = ("v1.6", "v1.7", "v1.8")

_HAS_FLA_DELTANET = False
_FLA_DELTANET_FAILED = False
_FLA_IMPORT_REASON = "fla-core import failed"
_FLA_FAILURE_REASON = "FLA kernel failed earlier in this process"
# Refusals that depend on one GPU, keyed by CUDA device index.
# They never turn FLA off for the other GPUs of the process.
_FLA_DEVICE_REASONS = {}
_fla_chunk_gated_delta_rule = None
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gated_delta_rule  # type: ignore
    _HAS_FLA_DELTANET = callable(_fla_chunk_gated_delta_rule)
except ModuleNotFoundError as exc:
    # Never include paths or arbitrary exception text in the activity stream.
    _FLA_IMPORT_REASON = {"triton": "Triton missing", "fla": "fla-core missing",
                          "einops": "einops missing", "packaging": "packaging missing"}.get(
                              exc.name, "fla-core dependency missing")
except Exception:
    _HAS_FLA_DELTANET = False


def _fla_diagnostic():
    """Local explanation for a Torch advertisement. Never sent to the server."""
    if envvars.env_flag("CROWD_V1_7_DISABLE_FLA", False):
        return "FLA disabled by CROWD_V1_7_DISABLE_FLA"
    if getattr(device_state.train_device, "type", None) != "cuda":
        return "FLA requires a CUDA or ROCm device"
    if not _HAS_FLA_DELTANET:
        return _FLA_IMPORT_REASON
    if _FLA_DELTANET_FAILED:
        return _FLA_FAILURE_REASON
    reason = _FLA_DEVICE_REASONS.get(_v17_cuda_index(device_state.train_device))
    if reason:
        return reason
    return "FLA unavailable for this device"


def _v17_cuda_index(dev):
    """CUDA index of ``dev``. A bare 'cuda' device means the current one."""
    idx = getattr(dev, "index", None)
    if idx is not None:
        return int(idx)
    try:
        return int(torch.cuda.current_device())
    except Exception:
        return 0


def _v17_parse_version_tuple(ver):
    parts = []
    # Strip PEP 440 local version suffix (e.g. "+rocm7.2.4", "+cu128.1") so dotted
    # build tags never leak into the numeric version tuple.
    base = str(ver or "").split("+", 1)[0]
    for tok in base.split("."):
        num = ""
        for ch in tok:
            if ch.isdigit():
                num += ch
            else:
                break
        if num:
            parts.append(int(num))
    return tuple(parts)


def _v17_version_at_least(ver, minimum):
    parsed = _v17_parse_version_tuple(ver)
    n = max(len(parsed), len(minimum))
    return (parsed + (0,) * (n - len(parsed))) >= (minimum + (0,) * (n - len(minimum)))


def _v17_fla_compatible_for_device(device=None):
    """True when fused fla-core Triton Gated DeltaNet is safe on ``device``.

    Requires Triton >= 3.3.0 (fla-core's supported minimum; older builds such as
    triton-windows 3.2.0 warn and can fail). On NVIDIA Blackwell (sm_100+ / sm_120+),
    Triton < 3.7.1 raises illegal memory access inside ``chunk_gated_delta_rule``;
    those setups automatically stay on pure-PyTorch.
    """
    global _FLA_DELTANET_FAILED, _FLA_FAILURE_REASON
    dev = device_state.train_device if device is None else device
    if not _HAS_FLA_DELTANET or _FLA_DELTANET_FAILED or dev is None or getattr(dev, "type", None) != "cuda":
        return False
    if envvars.env_flag("CROWD_V1_7_DISABLE_FLA", False):
        return False
    try:
        import triton  # type: ignore
        triton_ver = getattr(triton, "__version__", "0.0.0")
        if not _v17_version_at_least(triton_ver, (3, 3, 0)):
            _FLA_FAILURE_REASON = "FLA requires Triton 3.3.0 or newer"
            _FLA_DELTANET_FAILED = True
            return False
        if getattr(torch.version, "hip", None) is None:
            cc_major, _ = torch.cuda.get_device_capability(dev)
            if cc_major >= 10 and not _v17_version_at_least(triton_ver, (3, 7, 1)):
                # This refusal belongs to this GPU only. Other GPUs keep FLA.
                _FLA_DEVICE_REASONS[_v17_cuda_index(dev)] = "Blackwell requires Triton 3.7.1 or newer"
                return False
    except Exception:
        _FLA_FAILURE_REASON = "Triton or GPU capability check failed"
        _FLA_DELTANET_FAILED = True
        return False
    return True


def _detect_deltanet_kernel(device=None):
    """Advertised as X-Client-DeltaNet-Kernel so v1.7 matchmaking pairs identical kernels."""
    return "fla" if _v17_fla_compatible_for_device(device) else "torch"


def _is_v17_model_cfg(cfg):
    return memory_estimate._is_v17_cfg(cfg)


def _v17_attn_shape(cfg):
    """(query heads, KV heads, head dim) CrowdV17 builds from ``cfg``, with the same defaults."""
    cfg = cfg if isinstance(cfg, dict) else {}
    return (int(cfg.get("nHeads", 16)), int(cfg.get("nKvHeads", 4)), int(cfg.get("headDim", 96)))


# ===========================================================================
# Dormant Crowd-v1.7 Model Implementation (6 + 8x2 + 6, d_ff=4352, 65k vocab)
#
# Activated ONLY when the coordinator serves `modelVersion == "v1.7"` (or
# `modelConfig.architecture == "CrowdV17"`). Completely dormant on v1.6.
#
# Preserves 100% exact HF CrowdV17ForCausalLM parameter order (285 core tensors,
# 661,049,233 core params + 683,593 x 512 Engram table) and deterministic math,
# with four pure-systems speed optimizations:
#   1. Exact pure-matmul block triangular inversion + combined [w, u] RHS matmul
#      + cached causal masks in pure-PyTorch DeltaNet (torch.compile-safe)
#   2. Fused QKV+G / alpha+beta / Full-GQA QKV / SwiGLU gate+up GEMMs (exact HF
#      parameter names & flat offsets preserved)
#   3. Budget-aware DeltaNet-first selective activation checkpointing (N of 28 effective blocks)
#   4. Single-pass fused chunked CE + Z-loss + MTP head sharing one weight-grad accumulator
# ===========================================================================

_V17_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")

try:
    _v17_dynamo_disable = torch._dynamo.disable
except Exception:
    def _v17_dynamo_disable(fn):
        return fn


@_v17_dynamo_disable
def _v17_run_fla_gated_delta_rule(q, k, v, g, beta):
    """Fused fla-core Triton chunk_gated_delta_rule with automatic safe fallback."""
    global _FLA_DELTANET_FAILED
    if not _v17_fla_compatible_for_device(q.device):
        return None
    try:
        out, _ = _fla_chunk_gated_delta_rule(
            q, k, v, g, beta,
            scale=1.0,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
        )
        return out
    except Exception as exc:
        # Memory pressure is recoverable without changing the cohort's kernel.
        if accel._is_oom(exc):
            raise
        _FLA_DELTANET_FAILED = True
        return None


class _v17_RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x, scale_mod=None, *, out_bf16=False):
        if rmsnorm_cuda.can_use(x, self.weight, scale_mod):
            return rmsnorm_cuda.forward(x, self.weight, scale_mod, self.eps, out_bf16=out_bf16)
        w = self.weight if scale_mod is None else (self.weight * (1.0 + scale_mod.reshape(-1)))
        if _V17_HAS_FUSED_RMS_NORM and x.device.type != "privateuseone":
            return F.rms_norm(x, (x.shape[-1],), w.to(x.dtype), self.eps)
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * w.to(x.dtype)


def _v17_build_rope_tables(max_seq, head_dim, base=50000.0, device=None):
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, int(head_dim), 2, dtype=torch.float32, device=device) / float(head_dim)))
    t = torch.arange(int(max_seq), dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def _v17_apply_rope(x, cos, sin, pos_offset=0):
    t = x.shape[2]
    c = cos[:, :, pos_offset:pos_offset + t, :].to(x.dtype)
    s = sin[:, :, pos_offset:pos_offset + t, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def _v17_invert_unit_lower_tri(a_mat):
    """Exact recursive block inversion for power-of-2 unit lower-triangular matrices.

    For ``L = [[L11, 0], [L21, L22]]``, ``L^{-1} = [[L11^{-1}, 0], [-L22^{-1} L21 L11^{-1}, L22^{-1}]]``.
    6 pure batched matmuls for cs=64 with zero ``solve_triangular`` graph breaks and
    float32 parity (~6e-8 max diff vs ``torch.linalg.solve_triangular``).
    """
    cs = a_mat.shape[-1]
    if cs <= 1:
        return a_mat
    if (cs & (cs - 1)) != 0:
        eye = torch.eye(cs, device=a_mat.device, dtype=a_mat.dtype)
        return torch.linalg.solve_triangular(a_mat, eye.expand_as(a_mat), upper=False, unitriangular=True)
    orig_shape = a_mat.shape
    a_flat = a_mat.reshape(-1, cs, cs)
    n_batch = a_flat.shape[0]
    n2 = cs // 2
    # Zero-copy diagonal block extraction (no multi-axis integer indexing: DirectML/MPS/XPU-safe)
    blocks = a_flat.view(n_batch, n2, 2, n2, 2).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
    # 2x2 unit lower-triangular inverse: [[1, 0], [c, 1]]^{-1} = [[1, 0], [-c, 1]]
    inv_2 = blocks.clone()
    inv_2[..., 1, 0] = -blocks[..., 1, 0]
    inv = inv_2
    bsz = 2
    while bsz < cs:
        nb = cs // (2 * bsz)
        d0 = inv[:, 0::2]
        d1 = inv[:, 1::2]
        a_view = a_flat.view(n_batch, nb, 2, bsz, nb, 2, bsz)
        l21 = a_view[:, :, 1, :, :, 0, :].diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
        off = -torch.matmul(torch.matmul(d1, l21), d0)
        z = torch.zeros_like(d0)
        top = torch.cat((d0, z), dim=-1)
        bot = torch.cat((off, d1), dim=-1)
        inv = torch.cat((top, bot), dim=-2)
        bsz *= 2
    return inv.squeeze(1).reshape(orig_shape)


class _v17_StreamedCrossEntropyZ(torch.autograd.Function):
    """Streamed CPU-weight FP32 Cross-Entropy + Z-loss for 2 GiB low-VRAM GPUs (MX250).

    Streams ``rows`` vocab rows from CPU RAM to GPU per block (~3 MiB peak VRAM) while
    computing exact CE + Z-loss and exact input/weight gradients.
    """
    @staticmethod
    def forward(ctx, hidden, weight, targets, z_weight, rows):
        x = hidden.reshape(-1, hidden.shape[-1])
        y = targets.reshape(-1).to(x.device)
        n = len(y)
        valid = (y != -100)
        valid_f = valid.to(torch.float32)
        valid_count = int(valid.sum().item())
        indices = torch.arange(n, device=x.device)
        acc_dtype = torch.float32 if x.device.type in ("mps", "privateuseone") else torch.float64
        log_z = torch.full((n,), -torch.inf, dtype=acc_dtype, device=x.device)
        selected = torch.zeros(n, dtype=torch.float32, device=x.device)
        for start in range(0, len(weight), rows):
            block = weight[start:start + rows].to(device=x.device, dtype=x.dtype)
            scores = F.linear(x, block).float()
            local = y - start
            in_block = valid & (local >= 0) & (local < len(block))
            selected = torch.where(in_block, scores[indices, local.clamp(0, len(block) - 1)], selected)
            log_z = torch.logaddexp(log_z, torch.logsumexp(scores, dim=1).to(acc_dtype))
            del block, scores
        log_z_f = log_z.float()
        ctx.rows = int(rows)
        ctx.z_weight = float(z_weight)
        ctx.valid_count = valid_count
        ctx.save_for_backward(hidden, weight, y, log_z_f)
        if valid_count <= 0:
            ce = torch.zeros((), dtype=torch.float32, device=x.device)
            ctx.mark_non_differentiable(ce)
            return torch.zeros_like(ce), ce
        ce_sum = ((log_z_f - selected) * valid_f).sum()
        ce = ce_sum / float(valid_count)
        ctx.mark_non_differentiable(ce)
        if z_weight > 0.0:
            ce_sum = ce_sum + float(z_weight) * (log_z_f.pow(2) * valid_f).sum()
        return ce_sum / float(valid_count), ce

    @staticmethod
    def backward(ctx, grad_loss, _grad_ce):
        hidden, weight, y, log_z = ctx.saved_tensors
        x = hidden.reshape(-1, hidden.shape[-1])
        n = len(y)
        valid = (y != -100)
        valid_f = valid.to(torch.float32)
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        if ctx.valid_count <= 0:
            return (dx.reshape_as(hidden) if dx is not None else None), dw, None, None, None
        indices = torch.arange(n, device=x.device)
        scale = (grad_loss.float() / float(ctx.valid_count)) * valid_f
        p_mult = 1.0 + 2.0 * ctx.z_weight * log_z if ctx.z_weight > 0.0 else None
        for start in range(0, len(weight), ctx.rows):
            block = weight[start:start + ctx.rows].to(device=x.device, dtype=x.dtype)
            ds = F.linear(x, block).float().sub_(log_z[:, None]).exp_()
            if p_mult is not None:
                ds.mul_(p_mult[:, None])
            local = y - start
            in_block = valid & (local >= 0) & (local < len(block))
            ds[indices, local.clamp(0, len(block) - 1)] -= in_block.to(torch.float32)
            ds.mul_(scale[:, None])
            ds_cast = ds.to(x.dtype)
            if dx is not None:
                dx.addmm_(ds_cast, block)
            if dw is not None:
                dw[start:start + len(block)].copy_((ds_cast.T @ x).to(weight.device, dtype=weight.dtype))
            del block, ds, ds_cast
        return (dx.reshape_as(hidden) if dx is not None else None), dw, None, None, None


def _v17_stream_rows(xe):
    """Vocab rows per streamed block that fit in the VRAM left next to the activations."""
    from crowdgpt.client.training.lowmem.mx250.budget import choose_rows, gpu_available, BudgetError
    try:
        return choose_rows(gpu_available(xe.device), 512, 16 * (xe.numel() // xe.size(-1) + xe.size(-1)))
    except BudgetError as exc:
        raise errors.CohortMemoryAbort(str(exc)) from exc


def _v17_ce_z_chunk(h_chunk, weight, t_chunk, z_weight):
    logits = head_projection._head_linear(h_chunk.to(weight.dtype), weight)
    logits_f = logits.float()
    loss = F.cross_entropy(logits_f, t_chunk, ignore_index=-100, reduction="sum")
    ce = loss.detach()
    if z_weight > 0.0:
        valid = (t_chunk != -100).to(torch.float32)
        z = logits_f.logsumexp(dim=-1).pow(2)
        loss = loss + z_weight * (z * valid).sum()
    return loss, ce


def _v17_chunked_cross_entropy(h, weight, targets, z_weight=0.0, chunk_tokens=1024,
                               use_checkpoint=True, *, report_ce=False):
    """Chunked CE + optional z-loss, optionally returning detached CE alongside the loss."""
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)
    step = max(32, int(chunk_tokens))
    total = torch.zeros((), device=h.device, dtype=torch.float32)
    ce_total = torch.zeros_like(total) if report_ce else None
    for start in range(0, n_tok, step):
        end = min(start + step, n_tok)
        hc = h_flat[start:end]
        tc = t_flat[start:end]
        if use_checkpoint and h.requires_grad:
            c_loss, c_ce = checkpoint(_v17_ce_z_chunk, hc, weight, tc, float(z_weight), use_reentrant=False, preserve_rng_state=False)
        else:
            c_loss, c_ce = _v17_ce_z_chunk(hc, weight, tc, float(z_weight))
        total = total + c_loss.float()
        # Accumulate outside checkpoint recomputation, without syncing each chunk to the host.
        if report_ce:
            ce_total.add_(c_ce)
    loss = torch.where(valid_count > 0, total / denom, torch.zeros_like(total))
    return (loss, ce_total / denom) if report_ce else loss


def _v17_fused_ce_z_pass(h, w, y, z_weight, chunk_tokens, need_h, need_w, *,
                         loss_scale=1.0, gw_acc=None):
    """Single-pass chunked CE + optional z-loss over ``h`` and ``w``.

    Computes loss and exact gradients per chunk while keeping only one chunk of
    fp32 logits live at a time. Uses the exact identity ``lse = max(s) - log_softmax(s)[argmax]``
    to obtain z-loss without a second logsumexp reduction or retaining raw logits.
    """
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = y.reshape(-1)
    n_tok = h_flat.shape[0]
    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)
    inv_denom = 1.0 / denom
    ce_sum = torch.zeros((), dtype=torch.float32, device=h.device)
    z_sum = torch.zeros((), dtype=torch.float32, device=h.device) if z_weight > 0.0 else None
    gh = torch.empty_like(h_flat) if need_h else None
    gw = gw_acc if (gw_acc is not None) else (torch.zeros_like(w) if need_w else None)
    step = max(32, int(chunk_tokens))

    try:
        ac = h.device.type in ("cuda", "cpu", "xpu", "mps") and torch.is_autocast_enabled(h.device.type)
        gemm_dtype = torch.get_autocast_dtype(h.device.type) if ac else w.dtype
    except Exception:
        gemm_dtype = w.dtype
    w_gemm = w if w.dtype == gemm_dtype else w.to(gemm_dtype)
    # On MPS, V <= 65536 splits faster at k_step=4096 than v1.6's 16384 (32.1 vs 36.3 ms/chunk on M1 Max).
    k_step = 4096 if w_gemm.shape[0] <= 65536 else 16384
    grad_scale = float(loss_scale) * inv_denom

    for start in range(0, n_tok, step):
        end = min(start + step, n_tok)
        x2 = h_flat[start:end].to(gemm_dtype)
        y2 = t_flat[start:end]
        vf = (y2 != -100).to(torch.float32)
        tgt = y2.clamp_min(0).unsqueeze(1)

        logits = F.linear(x2, w_gemm).float()
        if z_weight > 0.0:
            # Exact identity with full fp32 stability: lse = max_j(s_j) - log_softmax(s)[argmax]
            s_max, arg_idx = logits.max(dim=-1, keepdim=True)
            logp = torch.log_softmax(logits, dim=-1)
            del logits
            lse = (s_max - logp.gather(1, arg_idx)).squeeze(1)
            ce_sum = ce_sum - (logp.gather(1, tgt).squeeze(1) * vf).sum()
            z_sum = z_sum + (lse.pow(2) * vf).sum()
            if not (need_h or need_w):
                del logp, lse, s_max, arg_idx
                continue
            grad = logp.exp_()
            del logp
            grad.mul_((1.0 + (2.0 * z_weight) * lse).unsqueeze(1))
            del lse, s_max, arg_idx
        else:
            logp = torch.log_softmax(logits, dim=-1)
            del logits
            ce_sum = ce_sum - (logp.gather(1, tgt).squeeze(1) * vf).sum()
            if not (need_h or need_w):
                del logp
                continue
            grad = logp.exp_()
            del logp

        grad.scatter_add_(1, tgt, -vf.unsqueeze(1))
        grad.mul_((vf * grad_scale).unsqueeze(1))
        grad_w = grad.to(gemm_dtype)
        del grad
        if need_h:
            gx = head_projection._splitk_grad_x(grad_w, w_gemm, k_step=k_step)
            gh[start:end] = gx.to(h.dtype)
        if need_w:
            if gw.dtype == grad_w.dtype:
                gw.addmm_(grad_w.t(), x2)
            else:
                gw.add_((grad_w.t() @ x2).to(gw.dtype))
        del grad_w

    ce = torch.where(valid_count > 0, ce_sum / denom, torch.zeros_like(ce_sum)).detach()
    if z_weight > 0.0:
        loss = torch.where(valid_count > 0, (ce_sum + z_weight * z_sum) / denom, torch.zeros_like(ce_sum))
    else:
        loss = ce.clone()
    return loss, ce, (gh.reshape_as(h) if gh is not None else None), gw


class _v17_FusedHeadBoth(torch.autograd.Function):
    """Fused single-pass v1.7 head (Main CE + Z-loss + optional MTP CE) sharing one weight grad."""

    @staticmethod
    def forward(ctx, xe, mtp_h, w, y_main, y_mtp, z_weight, mtp_weight, chunk_tokens):
        need_xe = ctx.needs_input_grad[0]
        need_mtp = (mtp_h is not None) and ctx.needs_input_grad[1]
        need_w = ctx.needs_input_grad[2]
        lo_m, ce_m, g_xe, gw = _v17_fused_ce_z_pass(
            xe, w, y_main, z_weight, chunk_tokens, need_xe, need_w,
            loss_scale=1.0, gw_acc=None,
        )
        g_mtp = None
        lo = lo_m
        if mtp_h is not None and mtp_weight > 0.0:
            lo_p, _, g_mtp, gw = _v17_fused_ce_z_pass(
                mtp_h, w, y_mtp, 0.0, chunk_tokens, need_mtp, need_w,
                loss_scale=mtp_weight, gw_acc=gw,
            )
            lo = lo_m + mtp_weight * lo_p
        ctx.g_xe, ctx.g_mtp, ctx.gw = g_xe, g_mtp, gw
        ctx.mark_non_differentiable(ce_m)
        return lo, ce_m

    @staticmethod
    def backward(ctx, grad_lo, _grad_ce):
        g_xe, g_mtp, gw = ctx.g_xe, ctx.g_mtp, ctx.gw
        ctx.g_xe = ctx.g_mtp = ctx.gw = None
        if g_xe is not None:
            g_xe.mul_(grad_lo.to(g_xe.dtype))
        if g_mtp is not None:
            g_mtp.mul_(grad_lo.to(g_mtp.dtype))
        if gw is not None:
            gw.mul_(grad_lo.to(gw.dtype))
        return g_xe, g_mtp, gw, None, None, None, None, None


def _v17_fused_head_loss(xe, mtp_h, w, y_main, y_mtp, z_weight=0.0, mtp_weight=0.0, chunk_tokens=1024):
    """Single-pass v1.7 head loss; with autograd on, gradients are computed in forward."""
    use_mtp = mtp_h is not None and mtp_weight > 0.0
    need_grad = torch.is_grad_enabled() and (
        xe.requires_grad or w.requires_grad or (use_mtp and mtp_h.requires_grad)
    )
    if need_grad:
        return _v17_FusedHeadBoth.apply(
            xe, mtp_h if use_mtp else None, w, y_main, y_mtp if use_mtp else None,
            float(z_weight), float(mtp_weight if use_mtp else 0.0), int(chunk_tokens),
        )
    lo, ce, _, _ = _v17_fused_ce_z_pass(xe, w, y_main, float(z_weight), int(chunk_tokens), False, False)
    if use_mtp:
        lo_p, _, _, _ = _v17_fused_ce_z_pass(mtp_h, w, y_mtp, 0.0, int(chunk_tokens), False, False)
        lo = lo + float(mtp_weight) * lo_p
    return lo, ce


class _v17_LoopConditioner(nn.Module):
    def __init__(self, max_loops, hidden_size, eps=1e-6):
        super().__init__()
        self.loop_emb = nn.Parameter(torch.zeros(int(max_loops), 1, 1, int(hidden_size)))
        self.loop_norm = _v17_RMSNorm(hidden_size, eps=eps)
        self.loop_alpha = nn.Parameter(torch.full((int(max_loops),), 0.8))


class _v17_ExitMTPHead(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.norm_h = _v17_RMSNorm(hidden_size, eps=eps)
        self.norm_e = _v17_RMSNorm(hidden_size, eps=eps)
        self.proj = nn.Linear(2 * int(hidden_size), int(hidden_size), bias=False)
        self.out_norm = _v17_RMSNorm(hidden_size, eps=eps)

    def forward(self, h, next_emb):
        fused = torch.cat((self.norm_h(h), self.norm_e(next_emb)), dim=-1)
        return self.out_norm(h + self.proj(fused))


class _v17_CompactEngramTable(nn.Module):
    """Causal 2/3-gram Engram table (sparse CPU-offloadable table + GPU norm/proj/gate)."""

    def __init__(self, buckets, engram_dim, hidden_size, eps=1e-6, device=None, table_device=None):
        super().__init__()
        self.buckets = int(buckets)
        self.engram_dim = int(engram_dim)
        self.hidden_size = int(hidden_size)
        self.device = device or torch.device("cpu")
        self.table_device = torch.device(table_device or "cpu")
        rows = self.buckets if (config.ENGRAM_ACTIVE and self.buckets > 0) else 1
        self.table = nn.Embedding(rows, self.engram_dim, sparse=True)
        if self.table.weight.device != self.table_device and self.table.weight.device.type != "meta":
            self.table = self.table.to(self.table_device)
        self.norm = _v17_RMSNorm(self.engram_dim, eps=eps)
        self.proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            nn.init.normal_(self.table.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.gate)

    def forward(self, input_ids, target_dtype):
        if self.table.num_embeddings <= 1 or self.buckets <= 0:
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], self.hidden_size,
                               device=self.device, dtype=target_dtype)
        if (not kernels._torch_is_compiling()
                and engram_cuda.can_use(self.device, self.table.weight, self.engram_dim, target_dtype)):
            e = engram_cuda.lookup(input_ids, self.table, self.buckets, self.device, target_dtype)
            return torch.tanh(self.gate).to(target_dtype) * self.proj(self.norm(e))
        tdev = self.table.weight.device
        ids_i64 = input_ids.detach().to(device=tdev, dtype=torch.int64)
        bsz, seqlen = ids_i64.shape
        prefix = torch.zeros((bsz, 2), dtype=torch.int64, device=tdev)
        full = torch.cat((prefix, ids_i64), dim=1)
        prev1 = full[:, 1:-1]
        prev2 = full[:, :-2]
        h2 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761)) % self.buckets
        h3 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) % self.buckets
        both = torch.cat((h2.reshape(-1), h3.reshape(-1)), dim=0)
        uq, inv = torch.unique(both, return_inverse=True)
        cr = self.table(uq)
        n = bsz * seqlen
        # Same values as cr[inv], whose CPU backward adds repeated rows across threads in
        # arbitrary order; F.embedding accumulates in a fixed deterministic order (see #367).
        gathered = F.embedding(inv, cr)
        e = 0.5 * (gathered[:n] + gathered[n:]).view(bsz, seqlen, self.engram_dim)
        e = e.to(device=self.device, dtype=target_dtype)
        return torch.tanh(self.gate).to(target_dtype) * self.proj(self.norm(e))


class _v17_GatedDeltaNetAttention(nn.Module):
    """Exact Chunkwise-Parallel Gated DeltaNet with fused GEMMs and pure-matmul block inverse."""

    def __init__(self, cfg, deltanet_kernel="auto"):
        super().__init__()
        d = int(cfg["dim"])
        self.num_heads = int(cfg["nHeads"])
        self.head_dim = int(cfg["headDim"])
        self.inner_dim = self.num_heads * self.head_dim
        self.chunk_size = max(16, int(cfg.get("deltanetChunkSize", 64)))
        self.deltanet_kernel = str(deltanet_kernel or "auto").strip().lower()

        self.q_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(d, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(d, self.num_heads, bias=True)
        self.o_norm = _v17_RMSNorm(self.head_dim, eps=float(cfg.get("rmsNormEps", 1e-6)))
        self.proj = nn.Linear(self.inner_dim, d, bias=False)

        with torch.no_grad():
            nn.init.constant_(self.alpha_proj.bias, 2.8)
            nn.init.constant_(self.beta_proj.bias, -1.6)
        self._mask_cache = {}

    def _get_masks(self, cs, device):
        key = (int(cs), device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        # Float 0/1 masks instead of bool torch.where: faster and universally safe on DirectML/MPS/XPU
        strict_lower = torch.tril(torch.ones((cs, cs), dtype=torch.float32, device=device), diagonal=-1)
        causal_mask = torch.tril(torch.ones((cs, cs), dtype=torch.float32, device=device), diagonal=0)
        eye = torch.eye(cs, device=device, dtype=torch.float32)
        res = (strict_lower, causal_mask, eye)
        if not kernels._torch_is_compiling():
            self._mask_cache[key] = res
        return res

    def forward(self, h):
        b, t, _ = h.shape
        nh, hd = self.num_heads, self.head_dim
        orig_dtype = h.dtype

        # Fused QKV+G and alpha+beta GEMMs (skip temp weight concat on DirectML / 2 GiB low-VRAM)
        strict_fla = (self.deltanet_kernel == "fla")
        low_mem = (h.device.type == "privateuseone") or (device_state.low_vram_device is not None and h.device == device_state.low_vram_device)
        qkvg = ab = None
        if low_mem:
            q_raw, k_raw, v_raw, g_raw = self.q_proj(h), self.k_proj(h), self.v_proj(h), self.g_proj(h)
            a_raw, b_raw = self.alpha_proj(h), self.beta_proj(h)
        else:
            if linear_cuda.can_use_bf16(h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight):
                qkvg = linear_cuda.linear_cat4_bf16(
                    h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight,
                )
            else:
                qkvg_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight), dim=0)
                qkvg = F.linear(h, qkvg_w)
            ab_w = torch.cat((self.alpha_proj.weight, self.beta_proj.weight), dim=0)
            ab_b = torch.cat((self.alpha_proj.bias, self.beta_proj.bias), dim=0)
            ab = F.linear(h, ab_w, ab_b)
            if (not strict_fla
                    and deltanet_metal.can_use(h, self.chunk_size, hd, self.o_norm.eps, self.o_norm.weight)):
                return self.proj(deltanet_metal.forward(qkvg, ab, self.o_norm.weight, self.chunk_size, nh, hd))
            q_raw, k_raw, v_raw, g_raw = qkvg.split(self.inner_dim, dim=-1)
            a_raw, b_raw = ab.split(nh, dim=-1)

        # Zero-dependency CUDA/PTX chunkwise WY recurrence:
        # - On Ampere+ (sm_80+) BF16, v3 BF16-TC is 1.53x faster per layer and saves ~1.8 GiB
        #   VRAM vs fla-core with 0.9474 600-step SPK3 cross-check parity against fla-core
        #   (closer than fla-core vs pure-PyTorch at 0.9473), so prefer it over fla-core on
        #   NVIDIA CUDA when custom CUDA kernels are opted in (including inside 'fla' cohorts).
        # - On sm_60..75 / FP32, v2 FP32 runs whenever not in a strict 'fla' cohort.
        fla_dtype = (
            torch.get_autocast_dtype("cuda")
            if (h.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else orig_dtype
        )
        can_cuda_gdn = (
            qkvg is not None
            and deltanet_cuda.can_use(h, self.chunk_size, hd, self.o_norm.eps, self.o_norm.weight)
        )
        if can_cuda_gdn and (
            not strict_fla
            or (fla_dtype == torch.bfloat16 and deltanet_cuda._can_use_bf16_tc(h.device))
        ):
            out_dn = deltanet_cuda.forward(
                qkvg, ab, self.o_norm.weight, self.chunk_size, nh, hd, out_dtype=orig_dtype,
            )
            if linear_cuda.can_use_bf16(out_dn, self.proj.weight):
                return linear_cuda.linear1_bf16(out_dn, self.proj.weight)
            return self.proj(out_dn)

        # Optional fused fla-core Triton path:
        # - deltanet_kernel == "fla" (explicit cohort target): STRICT — never silently fall back
        #   to pure-PyTorch mid-round (would diverge from fla cohort peers on cross-check).
        # - deltanet_kernel == "auto" (non-cohort / solo): try fla, fall back to pure-PyTorch.
        # - deltanet_kernel == "torch": always run deterministic pure-PyTorch.
        want_fla = (self.deltanet_kernel in ("fla", "auto"))
        if want_fla and fla_dtype in (torch.bfloat16, torch.float16) and _v17_fla_compatible_for_device(h.device):
            q_f = F.normalize(q_raw.view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            k_f = F.normalize(k_raw.view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            v_f = v_raw.view(b, t, nh, hd).to(fla_dtype).contiguous()
            g_f = F.logsigmoid(a_raw.float()).clamp_min(-8.0).contiguous()
            beta_f = torch.sigmoid(b_raw.float()).to(fla_dtype).contiguous()
            o_fla = _v17_run_fla_gated_delta_rule(q_f, k_f, v_f, g_f, beta_f)
            if o_fla is not None:
                # Preserve exact FP32 o_norm * silu(g) parity with ROCm/pre-PR fla cohort peers
                # even when rmsnorm_cuda outputs BF16 h into deltanet.
                fla_norm_dtype = torch.float32 if h.device.type == "cuda" else orig_dtype
                g_out_f = F.silu(g_raw.view(b, t, nh, hd))
                out_f = self.o_norm(o_fla.to(fla_norm_dtype)) * g_out_f.to(fla_norm_dtype)
                return self.proj(out_f.reshape(b, t, self.inner_dim))
            if strict_fla:
                raise errors.CohortKernelAbort("fla-core DeltaNet kernel failed inside a 'fla' cohort; aborting round to preserve cross-check parity (rejoining next round as 'torch').")
        elif strict_fla:
            if fla_dtype in (torch.bfloat16, torch.float16):
                global _FLA_DELTANET_FAILED
                _FLA_DELTANET_FAILED = True
            raise errors.CohortKernelAbort(f"Cohort requires 'fla' DeltaNet kernel, but fla is unavailable/incompatible for dtype={fla_dtype} on {h.device}; rejoining next round as 'torch'.")

        # Universal deterministic pure-PyTorch chunkwise WY recurrence (FP32 internal state)
        q = F.normalize(q_raw.view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = v_raw.view(b, t, nh, hd).transpose(1, 2).float()
        g_out = F.silu(g_raw.view(b, t, nh, hd).transpose(1, 2))
        log_alpha = F.logsigmoid(a_raw.transpose(1, 2).float()).clamp_min(-8.0)
        beta = torch.sigmoid(b_raw.transpose(1, 2).float())

        cs = min(self.chunk_size, t)
        pad = (cs - (t % cs)) % cs
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            beta = F.pad(beta, (0, pad))

        t_pad = q.shape[2]
        n_chunks = t_pad // cs
        q = q.view(b, nh, n_chunks, cs, hd)
        k = k.view(b, nh, n_chunks, cs, hd)
        v = v.view(b, nh, n_chunks, cs, hd)
        la = log_alpha.view(b, nh, n_chunks, cs)
        bt = beta.view(b, nh, n_chunks, cs)

        g_cum = la.cumsum(dim=-1)
        g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(-20.0, 20.0)
        strict_lower, causal_mask, eye = self._get_masks(cs, h.device)
        g_diff_exp = g_diff.exp()
        decay_strict = g_diff_exp * strict_lower
        decay_causal = g_diff_exp * causal_mask

        kk = torch.matmul(k, k.transpose(-1, -2))
        a_mat = eye + bt.unsqueeze(-1) * decay_strict * kk

        # Exact pure-matmul block inverse + single combined [w, u] batched GEMM
        a_inv = _v17_invert_unit_lower_tri(a_mat)
        rhs_w = (bt * g_cum.exp()).unsqueeze(-1) * k
        rhs_u = bt.unsqueeze(-1) * v
        wu = torch.matmul(a_inv, torch.cat((rhs_w, rhs_u), dim=-1))
        w_all, u_all = wu.split(hd, dim=-1)

        qk_causal = torch.matmul(q, k.transpose(-1, -2)) * decay_causal
        q_scaled = q * g_cum.exp().unsqueeze(-1)
        g_end = g_cum[..., -1:]
        k_decay_end = k * (g_end - g_cum).clamp(-20.0, 20.0).exp().unsqueeze(-1)
        chunk_decay = g_end.squeeze(-1).exp()

        state = torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
        outs = []
        # Unbind once. Indexing the full history in every iteration makes
        # autograd allocate a full-sized slice gradient for each chunk.
        chunks = zip(u_all.unbind(2), w_all.unbind(2), q_scaled.unbind(2),
                     qk_causal.unbind(2), chunk_decay.unbind(2), k_decay_end.unbind(2))
        for u_i, w_i, q_i, qk_i, decay_i, k_i in chunks:
            u_adj = u_i - torch.matmul(w_i, state)
            o_chunk = torch.matmul(q_i, state) + torch.matmul(qk_i, u_adj)
            outs.append(o_chunk)
            state = state * decay_i[..., None, None] + torch.matmul(k_i.transpose(-1, -2), u_adj)

        out = torch.cat(outs, dim=2)[:, :, :t, :]
        py_norm_dtype = torch.float32 if (h.device.type == "cuda" and orig_dtype == torch.bfloat16) else orig_dtype
        out = self.o_norm(out.to(py_norm_dtype)) * g_out.to(py_norm_dtype)
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, self.inner_dim))


class _v17_Block(nn.Module):
    """Hybrid Crowd-v1.7 block (Full GQA + Value Residual OR Gated DeltaNet) with fused GEMMs."""

    def __init__(self, cfg, is_core=False, accept_value_residual=False, use_deltanet=False, deltanet_kernel="auto"):
        super().__init__()
        d = int(cfg["dim"])
        h_mlp = int(cfg.get("mlpHidden", 4352))
        eps = float(cfg.get("rmsNormEps", 1e-6))
        self.is_core = bool(is_core)
        self.use_deltanet = bool(use_deltanet)
        self.num_heads = int(cfg["nHeads"])
        self.num_kv_heads = int(cfg["nKvHeads"])
        self.head_dim = int(cfg["headDim"])
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.mlp_hidden = h_mlp
        self.accept_value_residual = bool(accept_value_residual and cfg.get("useValueResidual", True) and not self.use_deltanet)

        # Register parameters/submodules in exact HF CrowdV17Block order!
        self.norm1 = _v17_RMSNorm(d, eps=eps)
        self.norm2 = _v17_RMSNorm(d, eps=eps)

        if self.is_core and cfg.get("useLoopFilm", True):
            max_loops = int(cfg.get("maxLoops", 3))
            self.loop_film_attn = nn.Parameter(torch.zeros(max_loops, 1, 1, d))
            self.loop_film_mlp = nn.Parameter(torch.zeros(max_loops, 1, 1, d))
        else:
            self.loop_film_attn = None
            self.loop_film_mlp = None

        if self.use_deltanet:
            self.deltanet = _v17_GatedDeltaNetAttention(cfg, deltanet_kernel=deltanet_kernel)
            self.q_proj = self.k_proj = self.v_proj = self.o_proj = None
            self.q_norm = self.k_norm = None
            self.v_res_alpha = None
        else:
            self.deltanet = None
            self.q_proj = nn.Linear(d, self.q_dim, bias=False)
            self.k_proj = nn.Linear(d, self.kv_dim, bias=False)
            self.v_proj = nn.Linear(d, self.kv_dim, bias=False)
            self.o_proj = nn.Linear(self.q_dim, d, bias=False)
            self.q_norm = _v17_RMSNorm(self.head_dim, eps=eps) if cfg.get("qkNorm", True) else None
            self.k_norm = _v17_RMSNorm(self.head_dim, eps=eps) if cfg.get("qkNorm", True) else None
            self.v_res_alpha = nn.Parameter(torch.tensor(0.5)) if self.accept_value_residual else None

        self.gate_proj = nn.Linear(d, h_mlp, bias=False)
        self.up_proj = nn.Linear(d, h_mlp, bias=False)
        self.down_proj = nn.Linear(h_mlp, d, bias=False)

    def forward(self, x, cos, sin, loop_idx=-1, v0=None, return_v=False):
        want_bf16 = (
            x.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        s1 = self.loop_film_attn[loop_idx] if (self.loop_film_attn is not None and loop_idx >= 0) else None
        h = self.norm1(x, scale_mod=s1, out_bf16=want_bf16)
        v_raw = None

        if self.use_deltanet:
            sub_out = self.deltanet(h)
        else:
            b, t, _ = h.shape
            low_mem = (h.device.type == "privateuseone") or (device_state.low_vram_device is not None and h.device == device_state.low_vram_device)
            qkv = None
            if low_mem:
                q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
            elif linear_cuda.can_use_bf16(h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight):
                qkv = linear_cuda.linear_cat3_bf16(h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            else:
                qkv_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
                qkv = F.linear(h, qkv_w)
            want_vres = (not return_v) and (self.v_res_alpha is not None) and (v0 is not None)
            vres_fused = False
            if (qkv is not None
                    and qk_norm_rope_cuda.can_use(
                        qkv, self.q_norm, self.k_norm, self.num_heads, self.num_kv_heads, self.head_dim,
                        cos=cos, sin=sin,
                        v0=v0 if want_vres else None,
                        v_res_alpha=self.v_res_alpha if want_vres else None,
                    )):
                q, k, v = qk_norm_rope_cuda.forward(
                    qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                    self.num_heads, self.num_kv_heads, self.head_dim, self.q_norm.eps,
                    v0=v0 if want_vres else None,
                    v_res_alpha=self.v_res_alpha if want_vres else None,
                )
                vres_fused = want_vres
            else:
                if qkv is not None:
                    q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
                q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
                k = k.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
                if self.q_norm is not None:
                    q = self.q_norm(q)
                    k = self.k_norm(k)
                q = _v17_apply_rope(q, cos, sin, pos_offset=0)
                k = _v17_apply_rope(k, cos, sin, pos_offset=0)
            if return_v:
                v_raw = v
            if (not vres_fused) and self.v_res_alpha is not None and v0 is not None:
                lam = torch.sigmoid(self.v_res_alpha).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            if q.dtype != v.dtype or k.dtype != v.dtype:
                q, k = q.to(v.dtype), k.to(v.dtype)
            # Reuse CrowdGPT's tuned attention dispatcher (Flash/SDPA/MLX Metal/ROCm/DirectML)
            name = kernel_select._attention_kernel(q.device)
            if kernels._torch_is_compiling():
                attn = kernels._ATTN_KERNELS[name](q, k, v)
            else:
                try:
                    attn = kernels._ATTN_KERNELS[name](q, k, v)
                except (TypeError, NotImplementedError, RuntimeError) as exc:
                    if accel._is_oom(exc) or name == "legacy":
                        raise
                    nxt = kernel_select._attn_demote(q.device, name, exc)
                    if nxt is None:
                        raise
                    attn = kernels._ATTN_KERNELS[nxt](q, k, v)
            attn_flat = attn.transpose(1, 2).contiguous().view(b, t, self.q_dim)
            if linear_cuda.can_use_bf16(attn_flat, self.o_proj.weight):
                sub_out = linear_cuda.linear1_bf16(attn_flat, self.o_proj.weight)
            else:
                sub_out = self.o_proj(attn_flat)

        s2 = self.loop_film_mlp[loop_idx] if (self.loop_film_mlp is not None and loop_idx >= 0) else None
        if rmsnorm_cuda.can_use_residual(x, sub_out, self.norm2.weight, s2):
            x, h2 = rmsnorm_cuda.forward_residual(x, sub_out, self.norm2.weight, s2, self.norm2.eps, out_bf16=want_bf16)
        else:
            x = x + sub_out
            h2 = self.norm2(x, scale_mod=s2, out_bf16=want_bf16)
        low_mem = (h2.device.type == "privateuseone") or (device_state.low_vram_device is not None and h2.device == device_state.low_vram_device)
        if swiglu_metal.can_use(h2, self.down_proj):
            x = x + swiglu_metal.forward(self.gate_proj(h2), self.up_proj(h2), self.down_proj.weight)
        elif low_mem:
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        elif swiglu_cuda.can_use_mlp_bf16(h2, self.gate_proj, self.up_proj, self.down_proj):
            x = x + swiglu_cuda.forward_mlp(h2, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight)
        elif swiglu_cuda.can_use(h2, self.down_proj):
            gu_w = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            x = x + swiglu_cuda.forward_cat(F.linear(h2, gu_w), self.down_proj.weight)
        else:
            # Fused SwiGLU gate+up GEMM (1 matmul instead of 2)
            gu_w = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            gate, up = F.linear(h2, gu_w).split(self.mlp_hidden, dim=-1)
            x = x + self.down_proj(F.silu(gate) * up)
        return x, v_raw


def _v17_streamed_block(block, dev, dtype, x, cos, sin, loop_idx, v0, return_v):
    params = transformer_block._streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))
    return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))


def _v17_streamed_block_cached(block, params, dev, dtype, x, cos, sin, loop_idx, v0, return_v):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))
    return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))


def _v17_plan_placement(cfg, device, backend_name, budget_gb, bs=1, sl=4096,
                        u8=False, loss_chunk=1024, act_bytes=None, offload=False):
    """VRAM placement planner for Crowd-v1.7 (20 physical blocks + 65k tied embedding)."""
    return placement._v17_plan_placement(
        cfg, device, backend_name, budget_gb, bs=bs, sl=sl,
        u8=u8, loss_chunk=loss_chunk, act_bytes=act_bytes, offload=offload,
    )


def _v17_count_eff_blocks(cfg, n_eff):
    """Count (n_deltanet, n_attn) effective blocks for a CrowdV17 config."""
    if not bool(cfg.get("useDeltanet", True)):
        return 0, n_eff
    n_core = int(cfg.get("numCoreLayers", 8))
    n_loops = max(1, min(int(cfg.get("numLoops", 2)), int(cfg.get("maxLoops", 3))))
    dn_every = max(1, int(cfg.get("deltanetFullEvery", 4)))
    dn_per_core = sum(1 for i in range(n_core) if (i + 1) % dn_every != 0)
    n_dn = min(n_eff, dn_per_core * n_loops)
    return n_dn, max(0, n_eff - n_dn)


def _v17_initial_ckpt_plan(cfg, is_cpu, gpu_layers, n_phys, n_eff, head_on_gpu, engram_on_gpu,
                           bs, sl, u8, act_bytes, offload, budget_gb, deltanet_kernel=None,
                           *, is_mps=False, bf16_saved_acts=False,
                           metal_gdn=False, lean_swiglu=False,
                           is_cuda=False, cuda_gdn=False, cuda_gdn_bf16=False, cuda_lean_swiglu=False):
    """Budget-aware DeltaNet-first selective activation checkpointing plan for CrowdV17.

    Returns ``(ckpt_blocks, use_loss_ckpt)`` where ``ckpt_blocks`` in ``[0, n_eff]`` is how
    many effective blocks use activation checkpointing (DeltaNet blocks first, then Attention).
    ``use_loss_ckpt`` is always ``True`` so the single-pass fused head (``_v17_fused_head_loss``)
    is used: it computes exact Main CE + Z-loss + MTP CE gradients in one pass per chunk (~0.5 GiB
    peak vs ~6.0 GiB unfused) and is faster than both unfused and recomputed chunked CE.

    On MPS (``is_mps=True``) and NVIDIA CUDA (``is_cuda=True``), Attention and DeltaNet blocks
    are budgeted separately from hardware measurements (removing the ~7 GiB unfused-logit
    reservation). On ROCm/XPU, the conservative block-count formula is preserved unchanged.
    """
    if is_cpu or int(gpu_layers) < n_phys or not head_on_gpu or engram_on_gpu:
        return n_eff, True
    try:
        GB = 1024 ** 3
        d = int(cfg["dim"]); vocab = int(cfg["vocabSize"])
        is_v18 = (
            str(cfg.get("architecture") or "").strip() == "CrowdV18"
            or str(cfg.get("innerOptimizer") or "").strip().lower() == "normuon"
        )
        default_h = 6528 if str(cfg.get("mlpAct") or "").strip().lower() == "relu2" else 4352
        h_mlp = int(cfg.get("mlpHidden", default_h))
        if is_v18:
            core_ws = cfg.get("mlpCoreWidths")
            if isinstance(core_ws, (list, tuple)) and core_ws:
                h_mlp = max(h_mlp, max(int(w) for w in core_ws))
            opt_b = 3.5 if offload else (4.0 if u8 else 5.0)
            v18_extra_base = (
                (18 * bs * sl * d * 2 if bool(cfg.get("muddBoundaries", False)) else 0)
                + (450 * 1024 * 1024 if str(cfg.get("innerOptimizer") or "").strip().lower() == "normuon" else 0)
            )
        else:
            opt_b = 0 if offload else (2 if u8 else 8)
            v18_extra_base = 0
        total_core = 661_049_233 if (d == 1536 and vocab == 65536) else (
            vocab * d + n_phys * (d * h_mlp * (2 if str(cfg.get("mlpAct") or "").strip().lower() == "relu2" else 3) + d * d * 4) + d * d * 2
        )

        if is_mps:
            attn_cd = int(act_bytes or 4)
            n_dn, n_attn = _v17_count_eff_blocks(cfg, n_eff)
            hybrid = n_dn > 0
            fused_dn = (attn_cd == 2 and deltanet_kernel == "fla")
            use_metal_gdn = bool(metal_gdn and hybrid and not fused_dn and attn_cd == 4)
            use_lean_swiglu = bool(lean_swiglu and attn_cd == 4)
            dn_cd = attn_cd if (not hybrid or fused_dn) else max(attn_cd, 4)
            res_cd = max(attn_cd, dn_cd) if hybrid else attn_cd

            attn_block_bytes = bs * sl * (10 * d + 2 * h_mlp) * attn_cd
            dn_block_bytes = bs * sl * (10 * d + 2 * h_mlp) * dn_cd
            # Measured on M1 Max 661M fp32 (bs=2, sl=4096, block_bytes=0.734 GiB):
            # - Pure-PyTorch compiled Attention saves ~0.786 GiB/blk (1.07x -> 1.50x),
            #   compiled torch DeltaNet ~1.634 GiB/blk (2.23x -> 3.20x).
            # - Activation-lean Metal SwiGLU (swiglu_metal) omits silu(g)*u (-0.133 GiB/blk
            #   compiled, -0.266 GiB eager -> -0.25x credit on both block types: 1.25x Attn).
            # - Custom Metal Gated DeltaNet (deltanet_metal) cuts saved DeltaNet tensors by
            #   ~0.52 GiB/blk (~1.11 GiB std SwiGLU -> 2.15x; ~0.98 GiB w/ lean SwiGLU -> 1.90x),
            #   preserving ~1.41-1.44x headroom above measured peak in every configuration.
            swiglu_credit = 0.25 if use_lean_swiglu else 0.0
            per_attn_block = int((1.5 - swiglu_credit) * attn_block_bytes)
            if fused_dn:
                per_dn_block = int(2.5 * dn_block_bytes)
            else:
                per_dn_block = int(((2.15 if use_metal_gdn else 3.2) - swiglu_credit) * dn_block_bytes)
            if bf16_saved_acts and attn_cd == 4:
                # Measured on M1 Max 661M fp32 (bs=2, sl=4096) with BF16 saved-activation
                # compression on un-checkpointed blocks: Attention compresses to ~0.55-0.56x
                # (0.60x budgeted), pure-PyTorch DeltaNet to 0.68x (0.72x budgeted), and
                # deltanet_metal to 0.50x (contiguous >=4 MiB saved tensors -> 0.60x budgeted).
                # Residual chain & FP32 workspace stay unchanged.
                per_attn_block = int(per_attn_block * 0.60)
                if not fused_dn:
                    per_dn_block = int(per_dn_block * (0.60 if use_metal_gdn else 0.72))
            ce_chunk = min(bs * sl, max(32, int(cfg.get("chunkedCeTokens", 1024) or 1024)))
            head_bytes = 2 * ce_chunk * vocab * 4 + vocab * d * attn_cd
            base_bytes = (
                int(total_core * (4 + 4 + opt_b))
                + n_eff * bs * sl * d * res_cd
                + head_bytes
                + v18_extra_base
                + int(config.ALLOCATOR_RESERVE_GB * GB)
            )
            spare = int(max(0.0, float(budget_gb)) * GB) - base_bytes
            ws_block_bytes = dn_block_bytes if hybrid else attn_block_bytes
            spare -= 2 * int((3.0 if (not hybrid or fused_dn or use_metal_gdn) else 4.0) * ws_block_bytes)
            if spare <= 0:
                return n_eff, True

            unckpt_attn = min(n_attn, int(spare // max(1, per_attn_block)))
            spare -= unckpt_attn * per_attn_block
            unckpt_dn = min(n_dn, int(spare // max(1, per_dn_block))) if hybrid else 0
            ckpt_blocks = max(0, n_eff - (unckpt_attn + unckpt_dn))
            return ckpt_blocks, True

        if is_cuda:
            attn_cd = int(act_bytes or 2)
            n_dn, n_attn = _v17_count_eff_blocks(cfg, n_eff)
            hybrid = n_dn > 0
            # The caller sets cuda_gdn only when deltanet_cuda runs ahead of fla.
            # An 'auto' model plans as 'fla' but still runs deltanet_cuda first.
            # So budget fla only when deltanet_cuda will not run.
            fused_dn = (attn_cd == 2 and deltanet_kernel == "fla" and not (cuda_gdn and hybrid))
            use_cuda_gdn_bf16 = bool(cuda_gdn and hybrid and cuda_gdn_bf16 and attn_cd == 2)
            use_cuda_gdn = bool(cuda_gdn and hybrid and (not fused_dn or use_cuda_gdn_bf16))
            use_cuda_swiglu = bool(cuda_lean_swiglu)

            # Measured on RTX 5060 Ti 16 GB (Crowd-v1.7 661M, bs=2, sl=4096, bf16 autocast,
            # AdamW8bit, attn_block_bytes=0.367 GiB):
            # - Base + workspace at ckpt=28/28: 8.09 GiB reserved (v2 kernels + detached saved
            #   custom-op outputs; 8.79 GiB in Round 1, 9.23 GiB pure-PyTorch baseline).
            # - Uncheckpointed Attention block with swiglu_cuda v2 + qk_norm_rope_cuda v2 +
            #   rmsnorm_cuda v2: 0.255 GiB/blk (0.69x -> budgeted at 0.85x = 0.312 GiB/blk;
            #   without lean SwiGLU: ~0.55 GiB/blk -> budgeted at 1.45x = 0.532 GiB/blk so
            #   disabling custom kernels on 24 GB doesn't over-uncheckpoint and OOM).
            # - Uncheckpointed DeltaNet block:
            #   * v3 BF16 Tensor-Core (sm_80+, halved saved acts): 0.538 GiB/blk (1.47x ->
            #     budgeted at 1.80x = 0.661 GiB/blk; fits 0/28 on 24 GB and 10/28 on 16 GB Linux).
            #   * v2 FP32 (sm_60..75 / FP32 mode): 0.75-0.85 GiB/blk (budgeted at 2.65x = 0.973 GiB).
            #   * pure-PyTorch torch DeltaNet: ~1.17-1.60 GiB/blk (budgeted at 3.20x FP32).
            attn_block_bytes = bs * sl * (10 * d + 2 * h_mlp) * attn_cd
            swiglu_credit = 0.60 if use_cuda_swiglu else 0.0
            per_attn_block = int((1.45 - swiglu_credit) * attn_block_bytes)
            if use_cuda_gdn_bf16:
                per_dn_block = int((2.40 - swiglu_credit) * attn_block_bytes)
            elif fused_dn:
                # Measured on RTX 4090 24 GB (accum=8): fla saves ~150 MiB/blk more than
                # deltanet_cuda v3 plus Triton's runtime context, so budget 2.10x with lean SwiGLU
                # (2.70x without) rather than undercutting deltanet_cuda v3.
                per_dn_block = int((2.70 - swiglu_credit) * attn_block_bytes)
            elif use_cuda_gdn:
                per_dn_block = int((3.25 - swiglu_credit) * attn_block_bytes)
            else:
                dn_block_bytes = bs * sl * (10 * d + 2 * h_mlp) * max(attn_cd, 4)
                per_dn_block = int((3.20 - (0.25 if use_cuda_swiglu else 0.0)) * dn_block_bytes)

            ce_chunk = min(bs * sl, max(32, int(cfg.get("chunkedCeTokens", 1024) or 1024)))
            head_bytes = 2 * ce_chunk * vocab * attn_cd + vocab * d * attn_cd
            base_bytes = (
                int(total_core * (4 + 4 + opt_b))
                + n_eff * bs * sl * d * 4  # residual stream stays fp32 in CrowdV17
                + head_bytes
                + v18_extra_base
                + int(config.ALLOCATOR_RESERVE_GB * GB)
            )
            spare = int(max(0.0, float(budget_gb)) * GB) - base_bytes
            if not hybrid or fused_dn or use_cuda_gdn_bf16:
                ws_bytes = int(1.8 * attn_block_bytes)
            elif use_cuda_gdn:
                ws_bytes = int(2.2 * attn_block_bytes)
            else:
                ws_bytes = int(4.0 * bs * sl * (10 * d + 2 * h_mlp) * max(attn_cd, 4))
            spare -= ws_bytes
            if spare <= 0:
                return n_eff, True

            unckpt_attn = min(n_attn, int(spare // max(1, per_attn_block)))
            spare -= unckpt_attn * per_attn_block
            unckpt_dn = min(n_dn, int(spare // max(1, per_dn_block))) if hybrid else 0
            ckpt_blocks = max(0, n_eff - (unckpt_attn + unckpt_dn))
            return ckpt_blocks, True

        # Non-MPS / non-CUDA (ROCm/XPU): keep the existing conservative block-count formula intact while
        # enabling the single-pass fused head (use_loss_ckpt=True) and DeltaNet-first ordering.
        cd = int(act_bytes or 2)
        hybrid = bool(cfg.get("useDeltanet"))
        fused = cd == 2 and deltanet_kernel == "fla"
        if hybrid and not fused:
            cd = max(cd, 4)
        block_bytes = bs * sl * (10 * d + 2 * h_mlp) * cd
        per_eff_block = int(2.5 * block_bytes)
        base_bytes = (
            int(total_core * (4 + 4 + opt_b))
            + n_eff * bs * sl * d * cd
            + v18_extra_base
            + int(config.ALLOCATOR_RESERVE_GB * GB)
        )
        spare = int(max(0.0, float(budget_gb)) * GB) - base_bytes
        if hybrid:
            spare -= 2 * int((2.5 if fused else 3.2) * block_bytes)
        if spare <= 0:
            return n_eff, True
        ce_mult = 1.5
        if float(cfg.get("zLossWeight", 1e-4) or 0.0) > 0.0:
            ce_mult += 1.0
        if float(cfg.get("mtpWeight", 0.2) or 0.0) > 0.0:
            ce_mult += 1.0
        ce_extra = int(ce_mult * bs * sl * vocab * 4)
        if spare > ce_extra:
            # use_loss_ckpt is always True, so crossing ce_extra must not drop spare below
            # the level already used below the threshold, while keeping the conservative
            # ce_extra headroom above 2 * ce_extra until non-MPS budgeting is measured.
            spare = max(ce_extra, spare - ce_extra)
        unckpt = max(0, min(n_eff, int(spare // max(1, per_eff_block))))
        ckpt_blocks = max(0, n_eff - unckpt)
        return ckpt_blocks, True
    except Exception:
        return n_eff, True


class CrowdV17(nn.Module):
    """Dormant Crowd-v1.7 model (6 + 8x2 + 6, d_ff=4352, Gated DeltaNet, 2/3-gram Engram on layer 2, MTP)."""

    _is_crowd_v17 = True

    def __init__(self, bn, device, model_cfg=None, gpu_layers=None, bs=1, sl=4096,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False,
                 optim_offload=False, deltanet_kernel=None, allow_bf16_saved_acts=True):
        super().__init__()
        cfg = dict(model_cfg or {})
        cfg.setdefault("vocabSize", 65536)
        cfg.setdefault("dim", 1536)
        cfg.setdefault("numEntryLayers", 6)
        cfg.setdefault("numCoreLayers", 8)
        cfg.setdefault("numExitLayers", 6)
        cfg.setdefault("numLoops", 2)
        cfg.setdefault("maxLoops", 3)
        cfg.setdefault("nHeads", 16)
        cfg.setdefault("nKvHeads", 4)
        cfg.setdefault("headDim", 96)
        cfg.setdefault("maxSeqLen", 4096)
        cfg.setdefault("mlpHidden", 4352)
        cfg.setdefault("ropeTheta", 50000.0)
        cfg.setdefault("rmsNormEps", 1e-6)
        cfg.setdefault("qkNorm", True)
        cfg.setdefault("useLoopFilm", True)
        cfg.setdefault("useValueResidual", True)
        cfg.setdefault("useDeltanet", True)
        cfg.setdefault("deltanetFullEvery", 4)
        cfg.setdefault("deltanetChunkSize", 64)
        cfg.setdefault("mtpWeight", 0.2)
        cfg.setdefault("zLossWeight", 1e-4)
        cfg.setdefault("chunkedCeTokens", 1024)
        cfg.setdefault("engramBuckets", 683593)
        cfg.setdefault("engramDim", 512)
        cfg.setdefault("engramLayer", 2)
        cfg.setdefault("weightTying", True)
        if not cfg.get("architecture") and not memory_estimate._is_v17_cfg(cfg):
            cfg["architecture"] = "CrowdV17"

        self.model_cfg = cfg
        if str(bn or "").upper() == "CUDA":
            cuda_rtc.refresh_opt_in()
        self.vocab_size = int(cfg["vocabSize"])
        self.hidden_size = int(cfg["dim"])
        self.num_entry_layers = int(cfg["numEntryLayers"])
        self.num_core_layers = int(cfg["numCoreLayers"])
        self.num_exit_layers = int(cfg["numExitLayers"])
        self.num_loops = max(1, min(int(cfg["numLoops"]), int(cfg["maxLoops"])))
        self.max_loops = int(cfg["maxLoops"])
        self.n_layers = self.num_entry_layers + self.num_core_layers + self.num_exit_layers
        self.effective_layers = self.num_entry_layers + self.num_core_layers * self.num_loops + self.num_exit_layers
        self.engram_layer = max(1, min(self.num_entry_layers, int(cfg.get("engramLayer", 2))))
        self.mtp_weight = float(cfg.get("mtpWeight", 0.2))
        self.z_loss_weight = float(cfg.get("zLossWeight", 1e-4))
        self.last_next_token_ce = None  # Detached display metric, local to this replica.
        self.chunked_ce_tokens = int(cfg.get("chunkedCeTokens", 1024))
        self.deltanet_kernel = str(deltanet_kernel or _detect_deltanet_kernel(device)).strip().lower()

        self.main_device = device
        self.accel_device = device
        self.cpu_device = torch.device("cpu")
        self.backend_name = bn
        is_cpu = (device is None) or (device.type == "cpu")

        _u8 = u8_override if u8_override is not None else (
            optim_capability._optimizer_8bit_available(bn) and device is not None and device.type in ("cuda", "mps"))
        if gpu_layers is None:
            head_gpu, gpu_layers, self.loss_chunk_hint = _v17_plan_placement(
                cfg, device, bn, placement._placement_budget_gb(), bs=bs, sl=sl,
                u8=_u8, act_bytes=act_bytes_override, offload=optim_offload,
            )
        else:
            head_gpu = int(gpu_layers) >= self.n_layers
            self.loss_chunk_hint = self.chunked_ce_tokens

        self.gpu_layers = 0 if is_cpu else max(0, min(self.n_layers, int(gpu_layers)))
        self.gpu_layer_set = set(range(self.gpu_layers))
        self.head_on_gpu = bool(head_gpu) and not is_cpu and not bool(force_head_cpu)
        # A forced CPU head means the pool batch exceeds this client's estimate.
        # Keep the full-batch placement above for backward headroom. Only the
        # number of rows live at once and the size of the logits tiles change.
        self.serial_cohort_rows = bool(
            bn == "CUDA" and not is_cpu and force_head_cpu and bs > 1
            and device_state.low_vram_device is None
        )
        if self.serial_cohort_rows:
            self.loss_chunk_hint = min(self.loss_chunk_hint, config.LOSS_CHUNK)
        self.optim_offload = bool(optim_offload) and not is_cpu
        self.cache_streamed_params = False
        _eng_u8 = u8_override if u8_override is not None else optim_capability._optimizer_8bit_available(bn)
        self.engram_on_gpu = (
            memory_estimate._engram_gpu_enabled(
                bn, device, bs, sl, _eng_u8, offload=self.optim_offload, model_cfg=self.model_cfg,
            )
            if config.ENGRAM_ACTIVE else False
        )
        self.engram_device = device if self.engram_on_gpu else self.cpu_device

        planned_act_bytes = act_bytes_override if act_bytes_override is not None else (
            2 if (device is not None and device.type in ("cuda", "xpu")) else 4
        )
        planned_dn = self.deltanet_kernel
        if planned_dn == "auto":
            planned_dn = "fla" if (planned_act_bytes == 2 and _v17_fla_compatible_for_device(device)) else "torch"
        is_mps = (device is not None and device.type == "mps")
        is_cuda = (device is not None and device.type == "cuda" and getattr(torch.version, "hip", None) is None)
        use_metal_gdn = (
            self.deltanet_kernel != "fla"
            and deltanet_metal.can_plan(cfg, sl, planned_act_bytes, is_mps=is_mps)
        )
        use_lean_swiglu = swiglu_metal.can_plan(cfg, planned_act_bytes, is_mps=is_mps)
        cuda_gdn_plan = deltanet_cuda.can_plan(cfg, sl, planned_act_bytes, is_cuda=is_cuda, device=device)
        cuda_gdn_bf16_plan = (
            cuda_gdn_plan
            and deltanet_cuda.can_plan_bf16_tc(cfg, sl, planned_act_bytes, is_cuda=is_cuda, device=device)
        )
        use_cuda_gdn = bool(cuda_gdn_plan and (self.deltanet_kernel != "fla" or cuda_gdn_bf16_plan))
        use_cuda_gdn_bf16 = bool(use_cuda_gdn and cuda_gdn_bf16_plan)
        use_cuda_swiglu = swiglu_cuda.can_plan(cfg, planned_act_bytes, is_cuda=is_cuda, device=device)
        self._allow_bf16_saved_acts = saved_act_compress.should_allow(
            device, planned_act_bytes, allow_bf16_saved_acts=allow_bf16_saved_acts,
        )
        fp32_ckpt, fp32_loss_ckpt = _v17_initial_ckpt_plan(
            cfg, is_cpu, self.gpu_layers, self.n_layers, self.effective_layers,
            self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8,
            planned_act_bytes,
            self.optim_offload, device_state.memory_config.get("ram_gb", 0.0),
            deltanet_kernel=planned_dn,
            is_mps=is_mps,
            bf16_saved_acts=False,
            metal_gdn=use_metal_gdn,
            lean_swiglu=use_lean_swiglu,
            is_cuda=is_cuda,
            cuda_gdn=use_cuda_gdn,
            cuda_gdn_bf16=use_cuda_gdn_bf16,
            cuda_lean_swiglu=use_cuda_swiglu,
        )
        if self._allow_bf16_saved_acts and (saved_act_compress.env_mode() == "on" or fp32_ckpt > 0):
            bf16_ckpt, bf16_loss_ckpt = _v17_initial_ckpt_plan(
                cfg, is_cpu, self.gpu_layers, self.n_layers, self.effective_layers,
                self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8,
                planned_act_bytes,
                self.optim_offload, device_state.memory_config.get("ram_gb", 0.0),
                deltanet_kernel=planned_dn,
                is_mps=is_mps,
                bf16_saved_acts=True,
                metal_gdn=use_metal_gdn,
                lean_swiglu=use_lean_swiglu,
                is_cuda=is_cuda,
                cuda_gdn=use_cuda_gdn,
                cuda_gdn_bf16=use_cuda_gdn_bf16,
                cuda_lean_swiglu=use_cuda_swiglu,
            )
            if saved_act_compress.env_mode() == "on" or bf16_ckpt < fp32_ckpt:
                self.bf16_saved_acts = True
                self.ckpt_blocks, self.use_loss_ckpt = bf16_ckpt, bf16_loss_ckpt
            else:
                self.bf16_saved_acts = False
                self.ckpt_blocks, self.use_loss_ckpt = fp32_ckpt, fp32_loss_ckpt
        else:
            self.bf16_saved_acts = False
            self.ckpt_blocks, self.use_loss_ckpt = fp32_ckpt, fp32_loss_ckpt
        self.use_ckpt = self.ckpt_blocks > 0
        if not is_cpu:
            bf16_note = ", bf16_acts=True" if self.bf16_saved_acts else ""
            log.info(f"[CrowdV17] {self.num_entry_layers}+{self.num_core_layers}x{self.num_loops}+{self.num_exit_layers} "
                     f"({self.n_layers} phys -> {self.effective_layers} eff), d_ff={cfg['mlpHidden']}, "
                     f"engram_layer={self.engram_layer}, deltanet={self.deltanet_kernel}, "
                     f"resident={self.gpu_layers}/{self.n_layers}, head_gpu={self.head_on_gpu}, "
                     f"ckpt={self.ckpt_blocks}/{self.effective_layers}, loss_ckpt={self.use_loss_ckpt}{bf16_note}")

        # Exact HF CrowdV17ForCausalLM module registration order (285 core tensors, 661,049,233 params):
        # 1. Leading tied token embedding (strictly index 0!)
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        # 2. Entry, 3:1 Hybrid Core, and Exit blocks
        dn_every = max(1, int(cfg.get("deltanetFullEvery", 4)))
        use_dn = bool(cfg.get("useDeltanet", True))
        self.entry_blocks = nn.ModuleList([
            _v17_Block(cfg, is_core=False, accept_value_residual=(i > 0), use_deltanet=False,
                       deltanet_kernel=self.deltanet_kernel)
            for i in range(self.num_entry_layers)
        ])
        self.core_blocks = nn.ModuleList([
            _v17_Block(cfg, is_core=True, accept_value_residual=True,
                       use_deltanet=(use_dn and ((i + 1) % dn_every != 0)),
                       deltanet_kernel=self.deltanet_kernel)
            for i in range(self.num_core_layers)
        ])
        self.exit_blocks = nn.ModuleList([
            _v17_Block(cfg, is_core=False, accept_value_residual=True, use_deltanet=False,
                       deltanet_kernel=self.deltanet_kernel)
            for _ in range(self.num_exit_layers)
        ])
        # 3. Loop conditioner
        eps = float(cfg.get("rmsNormEps", 1e-6))
        self.loop_cond = _v17_LoopConditioner(self.max_loops, self.hidden_size, eps=eps)
        # 4. Final RMSNorm, tied LM head, training-only MTP head
        self.norm = _v17_RMSNorm(self.hidden_size, eps=eps)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        if cfg.get("weightTying", True):
            self.lm_head.weight = self.embed_tokens.weight
        self.mtp_head = _v17_ExitMTPHead(self.hidden_size, eps=eps) if self.mtp_weight > 0.0 else None
        # 5. Active 2/3-gram Engram table (table CPU-offloadable; gate/norm/proj in core)
        eng_buckets = int(cfg.get("engramBuckets", 683593))
        eng_dim = int(cfg.get("engramDim", 512))
        self.engram = (
            _v17_CompactEngramTable(eng_buckets, eng_dim, self.hidden_size, eps=eps,
                                    device=device or self.cpu_device, table_device=self.engram_device)
            if eng_buckets > 0 else None
        )

        # RoPE tables (interleaved even/odd, base=50000)
        rope_max = max(int(sl), int(cfg.get("maxSeqLen", 4096)))
        rope_base = float(cfg.get("ropeTheta", 50000.0))
        hd = int(cfg["headDim"])
        cm_main, sm_main = _v17_build_rope_tables(rope_max, hd, base=rope_base, device=device or self.cpu_device)
        self.register_buffer("freqs_cos_main", cm_main, persistent=False)
        self.register_buffer("freqs_sin_main", sm_main, persistent=False)
        cm_cpu, sm_cpu = _v17_build_rope_tables(rope_max, hd, base=rope_base, device=self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu, persistent=False)
        self.register_buffer("freqs_sin_cpu", sm_cpu, persistent=False)

        self._ckpt_order = tuple(self._ckpt_eff_order())
        self._place_modules()

    def _ckpt_eff_order(self):
        """Effective block indices ordered by checkpointing priority: DeltaNet first, then Attention.

        DeltaNet blocks save ~2x the activation memory of full-attention blocks while costing less
        recomputation per GiB saved, so checkpointing DeltaNet before Attention recovers ~3x more
        speed per GiB of activation headroom.
        """
        dn, attn = [], []
        eff = 0
        for _ in self.entry_blocks:
            attn.append(eff)
            eff += 1
        for _ in range(self.num_loops):
            for blk in self.core_blocks:
                (dn if blk.use_deltanet else attn).append(eff)
                eff += 1
        for _ in self.exit_blocks:
            attn.append(eff)
            eff += 1
        return dn + attn

    @property
    def wte(self):
        """Alias for embed_tokens (non-module property) so _EMB_SHARED projection works without duplicating params."""
        return self.embed_tokens

    @property
    def blocks(self):
        """Flat view of all 20 physical blocks for residency, DegradeLadder, and torch.compile."""
        return list(self.entry_blocks) + list(self.core_blocks) + list(self.exit_blocks)

    def _place_modules(self):
        if self.main_device is not None and self.main_device.type == "meta":
            return
        dev = self.main_device or self.cpu_device
        for i, blk in enumerate(self.blocks):
            blk.to(dev if i in self.gpu_layer_set else self.cpu_device)
        self.loop_cond.to(dev)
        self.norm.to(dev)
        if self.mtp_head is not None:
            self.mtp_head.to(dev)
        if self.engram is not None:
            self.engram.device = dev
            self.engram.norm.to(dev)
            self.engram.proj.to(dev)
            self.engram.gate.data = self.engram.gate.data.to(dev)
            self.engram.table.to(self.engram_device)
        self._place_head()

    def _place_head(self):
        head_dev = (self.main_device or self.cpu_device) if self.head_on_gpu else self.cpu_device
        self.embed_tokens.to(head_dev)
        self.lm_head.to(head_dev)
        if self.model_cfg.get("weightTying", True):
            self.lm_head.weight = self.embed_tokens.weight

    def set_deltanet_kernel(self, kernel):
        k = str(kernel or "torch").strip().lower()
        self.deltanet_kernel = k
        for blk in self.core_blocks:
            if blk.deltanet is not None:
                blk.deltanet.deltanet_kernel = k

    def set_gpu_layers(self, n):
        n = max(0, min(self.n_layers, int(n)))
        if self.main_device is None or self.main_device.type == "cpu":
            n = 0
        self.gpu_layers = n
        self.gpu_layer_set = set(range(n))
        if n < self.n_layers:
            self.head_on_gpu = False
            self.ckpt_blocks = self.effective_layers
            self.use_ckpt = True
            self.use_loss_ckpt = True
        self._ckpt_order = tuple(self._ckpt_eff_order())
        self._place_modules()
        self._refresh_compiled_blocks()

    def _refresh_compiled_blocks(self, keep=None):
        comp = getattr(self, "_compiled_blocks", None)
        if not comp:
            return
        keep = set(compiling._resident_block_ids(self)) if keep is None else set(keep)
        blks = self.blocks
        for i in sorted(comp - keep):
            compiling._set_block_compiled(blks[i], False)
            comp.discard(i)

    def force_head_cpu(self):
        self.head_on_gpu = False
        self.ckpt_blocks = self.effective_layers
        self.use_ckpt = True
        self.use_loss_ckpt = True
        self._place_head()

    def to_cpu_only(self):
        self.gpu_layers = 0
        self.gpu_layer_set = set()
        self.head_on_gpu = False
        self.main_device = self.cpu_device
        self.ckpt_blocks = self.effective_layers
        self.use_ckpt = True
        self.use_loss_ckpt = True
        self._refresh_compiled_blocks(keep=())
        self.engram_on_gpu = False
        self.engram_device = self.cpu_device
        if self.engram is not None:
            self.engram.table_device = self.cpu_device
        self._ckpt_order = tuple(self._ckpt_eff_order())
        self._place_modules()

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        dev = self.main_device or self.cpu_device
        if w.device != dev:
            return w.to(dev, dtype=dtype) if dtype is not None else w.to(dev)
        if dtype is not None and w.dtype != dtype:
            return w.to(dtype)
        return w

    def embed_only(self, idx, head_w=None):
        dev = self.main_device or self.cpu_device
        wdev = self.embed_tokens.weight.device
        if (head_w is not None and not self.head_on_gpu and head_w.device == dev
                and head_w.dtype == self.embed_tokens.weight.dtype):
            x = F.embedding(idx.to(dev), head_w)
            if x.dtype != torch.float32:
                x = x.float()
            return x
        sparse_input = (device_state.low_vram_device is not None and dev == device_state.low_vram_device
                        and wdev.type == "cpu" and head_w is self.embed_tokens.weight)
        x = F.embedding(idx.to(wdev), self.embed_tokens.weight, sparse=sparse_input)
        return x.to(dev) if x.device != dev else x

    def _run_block(self, phys_idx, eff_idx, blk, x, cos, sin, loop_idx, v0, return_v,
                   ckpt_limit, stream_dtype, bf16_skip_ptrs=None):
        dev = self.main_device or self.cpu_device
        should_ckpt = (eff_idx in ckpt_limit) if isinstance(ckpt_limit, (set, frozenset)) else (eff_idx < ckpt_limit)
        want_ckpt = should_ckpt and self.training and (not return_v)
        if dev.type == "cpu" or phys_idx in self.gpu_layer_set:
            if return_v and self.training and should_ckpt:
                # The first block also returns the shared value residual.
                # Checkpoint both outputs together so it can be recomputed.
                def _first(inp):
                    return blk(inp, cos, sin, loop_idx, None, True)
                return checkpoint(_first, x, use_reentrant=False, preserve_rng_state=False)
            if want_ckpt:
                def _fn(inp, v0_in):
                    out, _ = blk(inp, cos, sin, loop_idx, v0_in, False)
                    return out
                if v0 is not None:
                    return checkpoint(_fn, x, v0, use_reentrant=False, preserve_rng_state=False), None
                def _fn0(inp):
                    out, _ = blk(inp, cos, sin, loop_idx, None, False)
                    return out
                return checkpoint(_fn0, x, use_reentrant=False, preserve_rng_state=False), None
            if bf16_skip_ptrs is not None and self.training:
                with saved_act_compress.context(self, ua=(stream_dtype is not None), skip_ptrs=bf16_skip_ptrs):
                    return blk(x, cos, sin, loop_idx, v0, return_v)
            return blk(x, cos, sin, loop_idx, v0, return_v)
        # Streamed block (from CPU RAM)
        if getattr(self, "cache_streamed_params", False):
            params = transformer_block._streamed_block_params(blk, dev, stream_dtype)
            if return_v:
                if self.training and should_ckpt:
                    def _sfirst(inp):
                        return _v17_streamed_block_cached(blk, params, dev, stream_dtype, inp, cos, sin, loop_idx, None, True)
                    return checkpoint(_sfirst, x, use_reentrant=False, preserve_rng_state=False)
                return _v17_streamed_block_cached(blk, params, dev, stream_dtype, x, cos, sin, loop_idx, v0, True)
            def _sfn(inp, v0_in):
                out, _ = _v17_streamed_block_cached(blk, params, dev, stream_dtype, inp, cos, sin, loop_idx, v0_in, False)
                return out
            if v0 is not None:
                return checkpoint(_sfn, x, v0, use_reentrant=False, preserve_rng_state=False), None
            def _sfn0(inp):
                out, _ = _v17_streamed_block_cached(blk, params, dev, stream_dtype, inp, cos, sin, loop_idx, None, False)
                return out
            return checkpoint(_sfn0, x, use_reentrant=False, preserve_rng_state=False), None
        if return_v:
            if self.training and should_ckpt:
                def _ufirst(inp):
                    return _v17_streamed_block(blk, dev, stream_dtype, inp, cos, sin, loop_idx, None, True)
                return checkpoint(_ufirst, x, use_reentrant=False, preserve_rng_state=False)
            return _v17_streamed_block(blk, dev, stream_dtype, x, cos, sin, loop_idx, v0, True)
        def _ufn(inp, v0_in):
            out, _ = _v17_streamed_block(blk, dev, stream_dtype, inp, cos, sin, loop_idx, v0_in, False)
            return out
        if v0 is not None:
            return checkpoint(_ufn, x, v0, use_reentrant=False, preserve_rng_state=False), None
        def _ufn0(inp):
            out, _ = _v17_streamed_block(blk, dev, stream_dtype, inp, cos, sin, loop_idx, None, False)
            return out
        return checkpoint(_ufn0, x, use_reentrant=False, preserve_rng_state=False), None

    def forward_features(self, idx, use_chunked=True, use_ckpt=None, stream_dtype=None, head_w=None):
        dev = self.main_device or self.cpu_device
        if dev.type == "cpu":
            cos, sin = self.freqs_cos_cpu, self.freqs_sin_cpu
        else:
            cos, sin = self.freqs_cos_main, self.freqs_sin_main
        if use_ckpt is False:
            ckpt_limit = 0
        elif use_ckpt is True:
            ckpt_limit = self.ckpt_blocks if self.ckpt_blocks > 0 else self.effective_layers
        else:
            ckpt_limit = self.ckpt_blocks
        ckpt_set = frozenset(self._ckpt_order[:ckpt_limit]) if ckpt_limit > 0 else frozenset()
        bf16_skip_ptrs = (
            saved_act_compress.resident_storage_ptrs(self)
            if (self.training and stream_dtype is None and getattr(self, "bf16_saved_acts", False))
            else None
        )

        x = self.embed_only(idx, head_w=head_w)
        v0 = None
        eff_idx = 0
        use_vres = bool(self.model_cfg.get("useValueResidual", True))
        engram_after_idx = self.engram_layer - 1  # strictly after 2nd entry block (idx == 1) when engramLayer == 2

        # 1. Entry blocks (6 Full-GQA blocks; Engram injected strictly after engram_layer)
        for i, blk in enumerate(self.entry_blocks):
            x, v_out = self._run_block(
                i, eff_idx, blk, x, cos, sin, -1, v0, (i == 0 and use_vres), ckpt_set, stream_dtype, bf16_skip_ptrs
            )
            eff_idx += 1
            if i == 0 and v_out is not None:
                v0 = v_out
            if i == engram_after_idx and self.engram is not None and config.ENGRAM_ACTIVE:
                x = x + self.engram(idx, x.dtype)

        # 2. Shared recursive 3:1 DeltaNet + GQA core (8 blocks x 2 loops = 16 eff layers)
        x_entry = x
        core_base = self.num_entry_layers
        for lp in range(self.num_loops):
            alpha = torch.sigmoid(self.loop_cond.loop_alpha[lp]).to(x.dtype)
            if lp > 0:
                x = self.loop_cond.loop_norm(alpha * x + (1.0 - alpha) * x_entry)
            x = x + self.loop_cond.loop_emb[lp].to(x.dtype)
            for ci, blk in enumerate(self.core_blocks):
                x, _ = self._run_block(
                    core_base + ci, eff_idx, blk, x, cos, sin, lp, v0, False, ckpt_set, stream_dtype, bf16_skip_ptrs
                )
                eff_idx += 1

        # 3. Exit blocks (6 Full-GQA blocks)
        exit_base = self.num_entry_layers + self.num_core_layers
        for ei, blk in enumerate(self.exit_blocks):
            x, _ = self._run_block(
                exit_base + ei, eff_idx, blk, x, cos, sin, -1, v0, False, ckpt_set, stream_dtype, bf16_skip_ptrs
            )
            eff_idx += 1

        return self.norm(x)

    def _streams_host_head(self, stream_dtype):
        """True when one-row-at-a-time CUDA training should stream the vocab head from RAM.

        Copying the tied FP32 head instead puts the weight and up to three gradients of
        the same size on the GPU (4 x 384 MiB for Crowd-v1.7), more than a 4 GB card
        has left next to the blocks.
        """
        w = self.lm_head.weight
        dev = self.main_device
        return bool(getattr(self, "serial_cohort_rows", False) is True and not self.head_on_gpu
                    and stream_dtype is None and dev is not None and dev.type == "cuda"
                    and w.device.type == "cpu" and w.dtype == torch.float32
                    and self.embed_tokens.weight is w)

    def _streamed_head_loss(self, x, y, xe, host_weight, z_w):
        """Main CE + Z-loss and the MTP loss with the head weight streamed from RAM."""
        rows = _v17_stream_rows(xe)
        lo, self.last_next_token_ce = _v17_StreamedCrossEntropyZ.apply(xe, host_weight, y, z_w, rows)
        if self.training and self.mtp_head is not None and self.mtp_weight > 0.0 and x.shape[1] > 1:
            h_mtp = xe[:, :-1, :]
            next_tok_emb = self.embed_only(x[:, 1:], head_w=host_weight).to(xe.dtype)
            mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
            mtp_lo, _ = _v17_StreamedCrossEntropyZ.apply(mtp_hidden, host_weight, y[:, 1:].contiguous(), 0.0, rows)
            lo = lo + self.mtp_weight * mtp_lo
        return lo, xe, host_weight

    def forward_loss(self, x, y, sl=None, stream_dtype=None, loss_chunk=None):
        """Full Crowd-v1.7 training forward: main CE + Z-loss + native ExitMTPHead (t+2) loss."""
        z_w = self.z_loss_weight if self.training else 0.0
        # 2 GiB low-VRAM CUDA (MX250) path: keep tied vocab weight in CPU RAM and stream rows
        host_weight = self.lm_head.weight if device_state.low_vram_device is not None else None
        if (host_weight is not None and self.main_device == device_state.low_vram_device
                and stream_dtype is None and host_weight.device.type == "cpu"
                and host_weight.dtype == torch.float32
                and self.embed_tokens.weight is host_weight):
            if not getattr(self, "_mx250_stream_reported", False):
                log.info("MX250 CrowdV17 vocabulary streaming active: up to 512 rows per block, %.0f MiB head weight in RAM",
                         host_weight.numel() * host_weight.element_size() / 1024**2)
                self._mx250_stream_reported = True
            xe = self.forward_features(x, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=host_weight)
            return self._streamed_head_loss(x, y, xe, host_weight, z_w)

        if self._streams_host_head(stream_dtype):
            host_weight = self.lm_head.weight
            if not getattr(self, "_host_head_reported", False):
                log.info("CrowdV17 low-VRAM rows: the %.0f MiB vocabulary head stays in RAM and is streamed per block",
                         host_weight.numel() * host_weight.element_size() / 1024**2)
                self._host_head_reported = True
            xe = self.forward_features(x, use_chunked=True, use_ckpt=None, stream_dtype=None, head_w=host_weight)
            return self._streamed_head_loss(x, y, xe, host_weight, z_w)

        w = self.head_weight(stream_dtype)
        xe = self.forward_features(x, use_chunked=True, use_ckpt=None, stream_dtype=stream_dtype, head_w=w)
        y_dev = y.to(xe.device)
        ce_chunk = int(loss_chunk or self.chunked_ce_tokens)
        if ce_chunk < 128:
            ce_chunk = max(32, ce_chunk)
        loss_ckpt = bool(getattr(self, "use_loss_ckpt", True))
        use_mtp = self.training and self.mtp_head is not None and self.mtp_weight > 0.0 and x.shape[1] > 1
        # Native training-only Multi-Token Prediction (t+2):
        # CrowdGPT passes (x=seq[:-1], y=seq[1:]) of length T; position i predicts y[:, i] (t+1),
        # so MTP at i in 0..T-2 pairs xe[:, :-1] with embed(x[:, 1:]) to predict y[:, 1:] (t+2).
        use_metal_head = vocab_head_metal.can_use(xe, w)
        use_cuda_head = (not use_metal_head) and vocab_head_cuda.can_use(xe, w)
        if use_metal_head or use_cuda_head or loss_ckpt:
            if use_mtp:
                h_mtp = xe[:, :-1, :]
                next_tok_emb = self.embed_only(x[:, 1:], head_w=w).to(xe.dtype)
                mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
                mtp_targets = y_dev[:, 1:].contiguous()
            else:
                mtp_hidden = None
                mtp_targets = None
            if use_metal_head:
                fused_fn = vocab_head_metal.fused_v17_head_loss
            elif use_cuda_head:
                fused_fn = vocab_head_cuda.fused_v17_head_loss
            else:
                fused_fn = _v17_fused_head_loss
            lo, self.last_next_token_ce = fused_fn(
                xe, mtp_hidden, w, y_dev, mtp_targets,
                z_weight=z_w, mtp_weight=(self.mtp_weight if use_mtp else 0.0), chunk_tokens=ce_chunk,
            )
            return lo, xe, w

        lo, self.last_next_token_ce = _v17_chunked_cross_entropy(
            xe, w, y_dev, z_weight=z_w, chunk_tokens=ce_chunk, use_checkpoint=False, report_ce=True
        )
        if use_mtp:
            h_mtp = xe[:, :-1, :]
            next_tok_emb = self.embed_only(x[:, 1:], head_w=w).to(xe.dtype)
            mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
            mtp_targets = y_dev[:, 1:].contiguous()
            mtp_lo = _v17_chunked_cross_entropy(
                mtp_hidden, w, mtp_targets, z_weight=0.0, chunk_tokens=ce_chunk, use_checkpoint=False
            )
            lo = lo + self.mtp_weight * mtp_lo
        return lo, xe, w

    def forward(self, idx, use_chunked=True, use_ckpt=None):
        return F.linear(self.forward_features(idx, use_chunked=use_chunked, use_ckpt=use_ckpt), self.head_weight())

    def core_named_parameters(self):
        seen = set()
        out = []
        for n, p in self.named_parameters():
            if n == "engram.table.weight" or id(p) in seen:
                continue
            seen.add(id(p))
            out.append((n, p))
        return out

    def load_base_weights(self, fw):
        ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw
        o = 0
        lora = param_layout._lora_layers(self)
        for n, p in self.named_parameters():
            if param_layout._is_server_param(n, lora):
                s = p.numel()
                src = ft[o:o + s].view(p.shape)
                if p.device.type == "privateuseone":
                    src = src.to(device="cpu", dtype=p.dtype).contiguous().to(device=p.device)
                elif p.device.type != "cpu":
                    src = src.to(device=p.device, dtype=p.dtype)
                p.data.copy_(src)
                o += s
        if o != ft.numel():
            raise RuntimeError(f"CrowdV17 weight size mismatch: loaded {o:,}, expected {ft.numel():,}")

