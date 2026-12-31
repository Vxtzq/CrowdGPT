"""Crowd-v1.8 Candidate #1 model implementation (dormant until served ``modelVersion == "v1.8"``).

Production geometry (``~657.9M`` core + ``350.0M`` sparse Engram = ``~1.01B`` total):
  - 6 entry + 8 looped core (x2) + 6 exit blocks (20 physical -> 28 effective blocks),
    ``d=1536``, 16 Q / 4 KV heads of ``96``, ``65,536`` vocab, ``4,096`` context.
  - Iso-parameter 2-matrix ``ReLU^2`` FFN with 128-aligned core-weighted width reallocation:
    ``entry=[6528,6528,4864,4864,4864,4864]``, ``core=8x8192``, ``exit=[4864,4864,4864,4864,6528,6528]``
    (exact 0-param match to v1.7's 20x3x4352 SwiGLU, +7.3% effective FFN capacity per token).
  - Decoupled ``v0_rmsnorm=True`` (``emb_scale=1.0``) on entry block 0's value residual anchor.
  - Loop-specialized core dynamics (per-loop GDN ``ab_bias``, per-loop GQA ``v_res_alpha``,
    per-channel ``loop_alpha_vec``, and scalar per-block per-loop core residual/x0 anchors).
  - Phase-boundary MUDD dynamic cross-layer mixing (at loop-1 boundary and post-core only,
    keeping intra-loop scalar anchors intact, zero-initialized for exact step-0 identity).
  - Upgraded Gated DeltaNet: Householder ``beta_scale=1.90`` (bias-matched), native per-loop
    low-rank initial state ``S_0`` (``rank=8, max_frob=2.2`` with exact zero-product step-0 init),
    causal depthwise short-conv ``k=4 + SiLU`` on ``(q, k, v)``, and causal chunk-momentum fast
    weights (``gdn_momentum``).
  - Qwen3 headwise gated GQA output (``Linear(d, H)``, bias ``+2.0``) on all Full-GQA blocks.
  - Context-gated pure 2-gram Engram (``engram_2only``) with offline Racine N1 ByteLevel key
    canonicalization from bundled ``v17_preview.txt`` (50% fewer lookups, 0 extra table params).
  - Training-only 1/4-strided cosine loop self-distillation (``loopDistillWeight=0.25``)
    replacing dense MTP (``mtpWeight=0.0``) at zero inference cost.

Registered via ``crowdgpt.client.model.registry`` so canonical v1.6 and v1.7 runs remain
completely untouched while Canary Server Mode can route ``v1.8`` candidate tracks seamlessly.
"""
from __future__ import annotations

import contextlib
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from crowdgpt.client.core import config
from crowdgpt.client.device import accel, device_state, memory_estimate, optim_capability, placement
from crowdgpt.client.model import (
    compiling,
    crowd_v17,
    cuda_rtc,
    engram_canon,
    kernel_select,
    kernels,
    linear_cuda,
    param_layout,
    qk_norm_rope_cuda,
    rmsnorm_cuda,
    swiglu_cuda,
    swiglu_metal,
    transformer_block,
    vocab_head_cuda,
    vocab_head_metal,
)
from crowdgpt.client.training import saved_act_compress

log = logging.getLogger("client")

DEFAULT_V18_ENTRY_WIDTHS = (6528, 6528, 4864, 4864, 4864, 4864)
DEFAULT_V18_CORE_WIDTHS = (8192,) * 8
DEFAULT_V18_EXIT_WIDTHS = (4864, 4864, 4864, 4864, 6528, 6528)


def _no_autocast(device: torch.device):
    """Disable caller BF16/FP16 autocast around FP32 numerical kernels (safe on DirectML)."""
    dev_type = device.type
    if dev_type in ("cuda", "cpu", "mps", "xpu"):
        return torch.amp.autocast(device_type=dev_type, enabled=False)
    return contextlib.nullcontext()


def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """FP32 RMSNorm honoring DirectML (privateuseone) and PyTorch < 2.4 fallback."""
    xf = x.float()
    if crowd_v17._V17_HAS_FUSED_RMS_NORM and xf.device.type != "privateuseone":
        wf = weight.float() if weight is not None else None
        return F.rms_norm(xf, (xf.shape[-1],), wf, eps)
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out * weight.float() if weight is not None else out


def beta_bias_for_scale(beta_scale: float, base_bias: float = -1.6) -> float:
    """Return ``b`` such that ``beta_scale * sigmoid(b) == sigmoid(base_bias)`` at step 0."""
    s = float(beta_scale)
    if s <= 0.0:
        raise ValueError(f"beta_scale must be > 0, got {beta_scale}")
    p_target = (1.0 / (1.0 + math.exp(-float(base_bias)))) / s
    p_target = min(max(p_target, 1e-6), 1.0 - 1e-6)
    return math.log(p_target / (1.0 - p_target))


def _resolve_widths(spec, n: int, default_width: int, default_tuple: tuple[int, ...], name: str) -> list[int]:
    if spec is None:
        if len(default_tuple) == n and default_width == 6528:
            return list(default_tuple)
        return [int(default_width)] * n
    if isinstance(spec, (int, float)):
        w = int(spec)
        if w <= 0:
            raise ValueError(f"{name} must be > 0, got {spec}")
        return [w] * n
    ws = [int(v) for v in spec]
    if len(ws) != n or any(w <= 0 for w in ws):
        raise ValueError(f"{name} must have length {n} of positive ints, got {spec!r}")
    return ws


class _v18_MuddMixGen(nn.Module):
    """Phase-boundary MUDD dynamic cross-layer mixing generator (zero-initialized -> exact step-0 identity)."""

    def __init__(self, d: int, j_count: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.j_count = int(j_count)
        self.k_hid = max(16, 2 * self.j_count)
        # Direct parameter first, then child modules (matches server _v18_param_layout).
        self.a = nn.Parameter(torch.zeros(self.j_count, dtype=torch.float32))
        self.norm = crowd_v17._v17_RMSNorm(self.d, eps=eps)
        self.w1 = nn.Linear(self.d, self.k_hid, bias=False)
        self.w2 = nn.Linear(self.k_hid, self.j_count, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w1.weight, 0.0, self.d ** -0.5)
            nn.init.zeros_(self.w2.weight)

    def forward(self, h_cur: torch.Tensor, outs_snap: tuple[torch.Tensor, ...]) -> torch.Tensor:
        want_bf16 = (
            h_cur.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        yn = self.norm(h_cur, out_bf16=want_bf16)
        w = self.w2(F.gelu(self.w1(yn))).float() + self.a.float()
        acc = w[..., 0:1] * outs_snap[0].float()
        for j in range(1, len(outs_snap)):
            acc = acc + w[..., j:j + 1] * outs_snap[j].float()
        return h_cur + acc.to(h_cur.dtype)


class _v18_LoopConditioner(nn.Module):
    """Loop conditioning + per-channel loop alpha + scalar core residual/x0 anchors."""

    def __init__(self, max_loops: int, hidden_size: int, num_core_layers: int, *,
                 loop_core: bool = True, loop_anchors: bool = True, eps: float = 1e-6):
        super().__init__()
        self.max_loops = int(max_loops)
        self.hidden_size = int(hidden_size)
        self.loop_core = bool(loop_core)
        self.loop_anchors = bool(loop_anchors and loop_core)
        # Direct parameters in exact server _v18_param_layout order:
        self.loop_emb = nn.Parameter(torch.zeros(self.max_loops, 1, 1, self.hidden_size))
        if self.loop_core and self.max_loops >= 2:
            self.loop_alpha_vec = nn.Parameter(torch.full((self.max_loops - 1, self.hidden_size), 0.8))
            self.loop_alpha = None
        else:
            self.loop_alpha_vec = None
            self.loop_alpha = nn.Parameter(torch.full((self.max_loops,), 0.8))
        if self.loop_anchors:
            self.core_resid_lambda = nn.Parameter(torch.ones(int(num_core_layers), self.max_loops))
            self.core_x0_lambda = nn.Parameter(torch.zeros(int(num_core_layers), self.max_loops))
        else:
            self.core_resid_lambda = None
            self.core_x0_lambda = None
        # Child module last:
        self.loop_norm = crowd_v17._v17_RMSNorm(self.hidden_size, eps=eps)


class _v18_ContextGatedEngram(nn.Module):
    """Context-gated pure 2-gram Engram with offline Racine N1 ByteLevel key canonicalization.

    Exposes ``.table``, ``.table_device``, and ``.device`` for full compatibility with
    ``_EngramAdam``, ``residency.py``, ``engram_delta``, and ``model_build.py``.
    """

    def __init__(
        self,
        buckets: int,
        engram_dim: int,
        hidden_size: int,
        *,
        vocab_size: int = 65536,
        gate_bias: float = -2.0,
        engram_mode: str = "2only",
        use_n1_canon: bool = True,
        eps: float = 1e-6,
        device=None,
        table_device=None,
    ):
        super().__init__()
        self.buckets = int(buckets)
        self.engram_dim = int(engram_dim)
        self.hidden_size = int(hidden_size)
        self.engram_mode = str(engram_mode or "2only").strip().lower()
        if self.engram_mode not in ("2only", "23avg"):
            raise ValueError(f"Unsupported v1.8 engramMode: {self.engram_mode!r}")
        self.use_n1_canon = bool(use_n1_canon)
        self.eps = float(eps)
        self.device = device or torch.device("cpu")
        self.table_device = torch.device(table_device or "cpu")

        # Direct parameters (exact server _v18_param_layout order):
        self.w_k = nn.Parameter(torch.ones(self.hidden_size))
        self.w_h = nn.Parameter(torch.ones(self.hidden_size))
        self.gate_bias = nn.Parameter(torch.tensor([float(gate_bias)], dtype=torch.float32))

        # Child modules (table excluded from server base vector; lives in engram_latest.bin):
        rows = self.buckets if (config.ENGRAM_ACTIVE and self.buckets > 0) else 1
        self.table = nn.Embedding(rows, self.engram_dim, sparse=True)
        if self.table.weight.device != self.table_device and self.table.weight.device.type != "meta":
            self.table = self.table.to(self.table_device)
        self.e_norm = crowd_v17._v17_RMSNorm(self.engram_dim, eps=eps)
        self.k_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)

        with torch.no_grad():
            nn.init.normal_(self.table.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.k_proj.weight, mean=0.0, std=self.engram_dim ** -0.5)
            nn.init.normal_(self.v_proj.weight, mean=0.0, std=0.01)

        if self.use_n1_canon:
            lut = engram_canon.build_engram_canon_lut(vocab_size)
            if self.table.weight.device.type == "meta":
                lut = torch.empty(lut.shape, dtype=lut.dtype, device="meta")
            elif lut.device != self.table_device:
                lut = lut.to(device=self.table_device)
            self.register_buffer("canon_lut", lut, persistent=False)
        else:
            self.register_buffer("canon_lut", None, persistent=False)

    def _lookup_rows(self, input_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        tdev = self.table.weight.device
        ids_i64 = input_ids.detach().to(device=tdev, dtype=torch.int64)
        if self.canon_lut is not None:
            lut = self.canon_lut if self.canon_lut.device == tdev else self.canon_lut.to(tdev)
            ids_i64 = lut[ids_i64]
        bsz, seqlen = ids_i64.shape
        if self.engram_mode == "2only":
            prev1 = torch.cat((torch.zeros((bsz, 1), dtype=torch.int64, device=tdev), ids_i64[:, :-1]), dim=1)
            h2 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761)) % self.buckets
            uq, inv = torch.unique(h2.reshape(-1), return_inverse=True)
            cr = self.table(uq)
            # Deterministic backward accumulation order across CPU threads (see #367).
            e = F.embedding(inv, cr).view(bsz, seqlen, self.engram_dim)
        else:
            prefix = torch.zeros((bsz, 2), dtype=torch.int64, device=tdev)
            full = torch.cat((prefix, ids_i64), dim=1)
            prev1, prev2 = full[:, 1:-1], full[:, :-2]
            h2 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761)) % self.buckets
            h3 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) % self.buckets
            both = torch.cat((h2.reshape(-1), h3.reshape(-1)), dim=0)
            uq, inv = torch.unique(both, return_inverse=True)
            cr = self.table(uq)
            n = bsz * seqlen
            gathered = F.embedding(inv, cr)
            e = 0.5 * (gathered[:n] + gathered[n:]).view(bsz, seqlen, self.engram_dim)
        return e.to(device=self.device, dtype=target_dtype)

    def forward(self, h: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.table.num_embeddings <= 1 or self.buckets <= 0:
            return h
        want_bf16 = (
            h.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        e_raw = self._lookup_rows(input_ids, h.dtype)
        e = self.e_norm(e_raw, out_bf16=want_bf16)
        if linear_cuda.can_use_bf16(e, self.k_proj.weight, self.v_proj.weight):
            k = linear_cuda.linear1_bf16(e, self.k_proj.weight)
            v = linear_cuda.linear1_bf16(e, self.v_proj.weight)
        else:
            k = self.k_proj(e)
            v = self.v_proj(e)
        k_hat = _rms_norm_f32(k, self.w_k, self.eps)
        h_hat = _rms_norm_f32(h, self.w_h, self.eps)
        z = (k_hat * h_hat).sum(dim=-1, keepdim=True) * (self.hidden_size ** -0.5) + self.gate_bias.float()
        gate_g = torch.sigmoid(z)
        return h + (gate_g * v.float()).to(h.dtype)


class _v18_GatedDeltaNetAttention(nn.Module):
    """Crowd-v1.8 Gated DeltaNet with Householder beta, low-rank S_0, causal conv k=4+SiLU, and chunk momentum."""

    def __init__(self, cfg: dict, *, max_loops: int = 2, per_loop_ab: bool = True):
        super().__init__()
        d = int(cfg["dim"])
        self.num_heads = int(cfg["nHeads"])
        self.head_dim = int(cfg["headDim"])
        self.inner_dim = self.num_heads * self.head_dim
        self.chunk_size = max(16, int(cfg.get("deltanetChunkSize", 64)))
        self.max_loops = max(1, int(max_loops))
        self.per_loop_ab = bool(per_loop_ab)
        self.beta_scale = float(cfg.get("deltanetBetaScale", 1.90))
        self.s0_rank = int(cfg.get("deltanetS0Rank", 8))
        self.s0_max_frob = float(cfg.get("deltanetS0MaxFrob", 2.2))
        self.gdn_conv = int(cfg.get("deltanetConv", 4))
        self.conv_silu = bool(cfg.get("deltanetConvSilu", True))
        self.gdn_momentum = bool(cfg.get("deltanetMomentum", True))
        if self.s0_rank != 0 and (self.s0_rank < 2 or (self.s0_rank % 2) != 0 or self.s0_rank > self.head_dim):
            raise ValueError(f"deltanetS0Rank must be 0 or an even integer in [2, {self.head_dim}], got {self.s0_rank}")
        if self.gdn_conv not in (0, 4):
            raise ValueError(f"deltanetConv must be 0 or 4, got {self.gdn_conv}")

        b_init = beta_bias_for_scale(self.beta_scale, -1.6)

        # Direct parameters first (exact server _v18_param_layout order):
        if self.per_loop_ab:
            ab_b = torch.empty(self.max_loops, 2 * self.num_heads, dtype=torch.float32)
            ab_b[:, :self.num_heads].fill_(2.8)
            ab_b[:, self.num_heads:].fill_(b_init)
            self.ab_bias = nn.Parameter(ab_b)
        else:
            self.ab_bias = None

        if self.s0_rank > 0:
            m = self.s0_rank // 2
            std = self.head_dim ** -0.5
            a_init = torch.zeros(self.max_loops, self.num_heads, self.s0_rank, self.head_dim, dtype=torch.float32)
            b_init_t = torch.zeros(self.max_loops, self.num_heads, self.s0_rank, self.head_dim, dtype=torch.float32)
            # Complementary half-zero init: s0_a^T @ s0_b == 0 identically at step 0, full-rank grads at step 1,
            # and contiguous slices compatible with streaming server initialization.
            a_init[:, :, :m, :].normal_(0.0, std)
            b_init_t[:, :, m:, :].normal_(0.0, std)
            self.s0_a = nn.Parameter(a_init)
            self.s0_b = nn.Parameter(b_init_t)
        else:
            self.s0_a = None
            self.s0_b = None

        if self.gdn_conv == 4:
            c_conv = 3 * self.inner_dim
            cw = torch.zeros(4, c_conv, dtype=torch.float32)
            cw[0].fill_(1.0)
            self.conv_w = nn.Parameter(cw)
            self.conv_b = nn.Parameter(torch.zeros(c_conv, dtype=torch.float32))
        else:
            self.conv_w = None
            self.conv_b = None

        if self.gdn_momentum:
            self.mom_p = nn.Parameter(torch.zeros(self.max_loops, 2, self.num_heads, dtype=torch.float32))
        else:
            self.mom_p = None

        # Child modules (exact server _v18_param_layout order):
        self.q_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(d, self.num_heads, bias=not self.per_loop_ab)
        self.beta_proj = nn.Linear(d, self.num_heads, bias=not self.per_loop_ab)
        if not self.per_loop_ab:
            with torch.no_grad():
                nn.init.constant_(self.alpha_proj.bias, 2.8)
                nn.init.constant_(self.beta_proj.bias, b_init)
        self.o_norm = crowd_v17._v17_RMSNorm(self.head_dim, eps=float(cfg.get("rmsNormEps", 1e-6)))
        self.proj = nn.Linear(self.inner_dim, d, bias=False)
        self._mask_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_masks(self, cs: int, device: torch.device):
        key = (int(cs), device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        strict_lower = torch.tril(torch.ones((cs, cs), dtype=torch.float32, device=device), diagonal=-1)
        causal_mask = torch.tril(torch.ones((cs, cs), dtype=torch.float32, device=device), diagonal=0)
        eye = torch.eye(cs, device=device, dtype=torch.float32)
        res = (strict_lower, causal_mask, eye)
        if not kernels._torch_is_compiling():
            self._mask_cache[key] = res
        return res

    def _select_s0(self, loop_idx: int):
        if self.s0_a is None or self.s0_b is None:
            return None
        idx = 0 if loop_idx < 0 else min(int(loop_idx), self.s0_a.shape[0] - 1)
        with _no_autocast(self.s0_a.device):
            raw = torch.matmul(self.s0_a[idx].float().transpose(-1, -2), self.s0_b[idx].float())
            if self.s0_max_frob > 0.0:
                n = raw.flatten(-2).pow(2).sum(dim=-1).add(1e-8).sqrt().unsqueeze(-1).unsqueeze(-1)
                raw = raw * (1.0 / (1.0 + n / self.s0_max_frob))
            return raw

    def _apply_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        if self.conv_w is None:
            return qkv
        qkv_f = qkv.float()
        acc = qkv_f * self.conv_w[0] + self.conv_b
        seqlen = qkv_f.shape[1]
        for lag in (1, 2, 3):
            if seqlen > lag:
                acc = acc + F.pad(qkv_f[:, :-lag] * self.conv_w[lag], (0, 0, lag, 0))
        if self.conv_silu:
            acc = F.silu(acc)
        return acc.to(qkv.dtype)

    def forward(self, h: torch.Tensor, loop_idx: int = -1) -> torch.Tensor:
        b, t, _ = h.shape
        nh, hd = self.num_heads, self.head_dim
        orig_dtype = h.dtype
        lp = 0 if loop_idx < 0 else min(int(loop_idx), self.max_loops - 1)

        low_mem = (h.device.type == "privateuseone") or (
            device_state.low_vram_device is not None and h.device == device_state.low_vram_device
        )
        if low_mem:
            q_raw, k_raw, v_raw, g_raw = self.q_proj(h), self.k_proj(h), self.v_proj(h), self.g_proj(h)
            qkv = self._apply_conv(torch.cat((q_raw, k_raw, v_raw), dim=-1))
            q_raw, k_raw, v_raw = qkv.split(self.inner_dim, dim=-1)
            if self.per_loop_ab:
                a_raw = F.linear(h, self.alpha_proj.weight, self.ab_bias[lp, :nh])
                b_raw = F.linear(h, self.beta_proj.weight, self.ab_bias[lp, nh:])
            else:
                a_raw, b_raw = self.alpha_proj(h), self.beta_proj(h)
        else:
            if linear_cuda.can_use_bf16(h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight):
                qkvg = linear_cuda.linear_cat4_bf16(
                    h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight,
                )
            else:
                qkvg_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight), dim=0)
                qkvg = F.linear(h, qkvg_w)
            c_conv = 3 * self.inner_dim
            qkv = self._apply_conv(qkvg[..., :c_conv])
            q_raw, k_raw, v_raw = qkv.split(self.inner_dim, dim=-1)
            g_raw = qkvg[..., c_conv:]
            ab_w = torch.cat((self.alpha_proj.weight, self.beta_proj.weight), dim=0)
            ab_b = self.ab_bias[lp] if self.per_loop_ab else torch.cat((self.alpha_proj.bias, self.beta_proj.bias), dim=0)
            ab = F.linear(h, ab_w, ab_b)
            a_raw, b_raw = ab.split(nh, dim=-1)

        # Universal deterministic chunkwise WY recurrence in strict FP32 (autocast disabled so
        # BF16 autocast never downcasts the Householder triangular inversion or state matmuls).
        g_out = F.silu(g_raw.view(b, t, nh, hd).transpose(1, 2))
        with _no_autocast(h.device):
            q = F.normalize(q_raw.view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
            k = F.normalize(k_raw.view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
            v = v_raw.view(b, t, nh, hd).transpose(1, 2).float()
            log_alpha = F.logsigmoid(a_raw.transpose(1, 2).float()).clamp_min(-8.0)
            beta = self.beta_scale * torch.sigmoid(b_raw.transpose(1, 2).float())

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

            a_inv = crowd_v17._v17_invert_unit_lower_tri(a_mat)
            rhs_w = (bt * g_cum.exp()).unsqueeze(-1) * k
            rhs_u = bt.unsqueeze(-1) * v
            wu = torch.matmul(a_inv, torch.cat((rhs_w, rhs_u), dim=-1))
            w_all, u_all = wu.split(hd, dim=-1)

            qk_causal = torch.matmul(q, k.transpose(-1, -2)) * decay_causal
            q_scaled = q * g_cum.exp().unsqueeze(-1)
            g_end = g_cum[..., -1:]
            k_decay_end = k * (g_end - g_cum).clamp(-20.0, 20.0).exp().unsqueeze(-1)
            chunk_decay = g_end.squeeze(-1).clamp(-20.0, 20.0).exp()

            s0 = self._select_s0(lp)
            if s0 is None:
                state = torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
            else:
                state = s0.unsqueeze(0).expand(b, nh, hd, hd).clone()

            if self.mom_p is not None:
                mp = self.mom_p[lp].float()
                eta = (0.85 * torch.sigmoid(mp[0])).view(1, nh, 1, 1)
                lam = (0.80 * torch.tanh(mp[1])).view(1, nh, 1, 1)
                m_vel = torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
            else:
                mp = eta = lam = m_vel = None

            outs = []
            chunks = zip(
                u_all.unbind(2), w_all.unbind(2), q_scaled.unbind(2),
                qk_causal.unbind(2), chunk_decay.unbind(2), k_decay_end.unbind(2),
            )
            for u_i, w_i, q_i, qk_i, decay_i, k_i in chunks:
                u_adj = u_i - torch.matmul(w_i, state)
                o_chunk = torch.matmul(q_i, state) + torch.matmul(qk_i, u_adj)
                outs.append(o_chunk)
                delta_s = torch.matmul(k_i.transpose(-1, -2), u_adj)
                if m_vel is not None:
                    state = state * decay_i[..., None, None] + delta_s + lam * m_vel
                    m_vel = eta * m_vel + (1.0 - eta) * delta_s
                else:
                    state = state * decay_i[..., None, None] + delta_s

            out = torch.cat(outs, dim=2)[:, :, :t, :]
            if mp is not None:
                out = out + 0.0 * mp.sum()
        py_norm_dtype = torch.float32 if (h.device.type == "cuda" and orig_dtype == torch.bfloat16) else orig_dtype
        out = self.o_norm(out.to(py_norm_dtype)) * g_out.to(py_norm_dtype)
        out_flat = out.transpose(1, 2).contiguous().view(b, t, self.inner_dim)
        if linear_cuda.can_use_bf16(out_flat, self.proj.weight):
            return linear_cuda.linear1_bf16(out_flat, self.proj.weight)
        return self.proj(out_flat)


class _v18_Block(nn.Module):
    """Hybrid Crowd-v1.8 block (Headwise-Gated GQA OR v1.8 GDN) + 2-matrix ReLU^2 (or SwiGLU) FFN."""

    def __init__(
        self,
        cfg: dict,
        *,
        mlp_hidden: int,
        is_core: bool = False,
        accept_value_residual: bool = False,
        use_deltanet: bool = False,
    ):
        super().__init__()
        d = int(cfg["dim"])
        eps = float(cfg.get("rmsNormEps", 1e-6))
        self.is_core = bool(is_core)
        self.use_deltanet = bool(use_deltanet)
        self.num_heads = int(cfg["nHeads"])
        self.num_kv_heads = int(cfg["nKvHeads"])
        self.head_dim = int(cfg["headDim"])
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.mlp_hidden = int(mlp_hidden)
        self.mlp_act = str(cfg.get("mlpAct", "relu2") or "relu2").strip().lower()
        if self.mlp_act not in ("relu2", "swiglu"):
            raise ValueError(f"CrowdV18 mlpAct must be 'relu2' or 'swiglu', got {self.mlp_act!r}")
        self.max_loops = int(cfg.get("maxLoops", 2))
        self.loop_core = bool(cfg.get("loopCore", True))
        self.attn_gate_headwise = bool(cfg.get("attnGateHeadwise", True))
        self.attn_gate_bias_init = float(cfg.get("attnGateBias", 2.0))
        self.accept_value_residual = bool(accept_value_residual and cfg.get("useValueResidual", True) and not self.use_deltanet)

        # Direct parameters in exact server _v18_param_layout order:
        if self.is_core and cfg.get("useLoopFilm", True):
            self.loop_film_attn = nn.Parameter(torch.zeros(self.max_loops, 1, 1, d))
            self.loop_film_mlp = nn.Parameter(torch.zeros(self.max_loops, 1, 1, d))
        else:
            self.loop_film_attn = None
            self.loop_film_mlp = None

        if self.accept_value_residual:
            if self.is_core and self.loop_core:
                self.v_res_alpha = nn.Parameter(torch.full((self.max_loops,), 0.5))
            else:
                self.v_res_alpha = nn.Parameter(torch.tensor(0.5))
        else:
            self.v_res_alpha = None

        if (not self.use_deltanet) and self.attn_gate_headwise:
            if self.is_core and self.loop_core:
                self.o_gate_bias = nn.Parameter(torch.full((self.max_loops, self.num_heads), self.attn_gate_bias_init))
            else:
                self.o_gate_bias = nn.Parameter(torch.full((self.num_heads,), self.attn_gate_bias_init))
        else:
            self.o_gate_bias = None

        # Child modules in exact server _v18_param_layout order:
        self.norm1 = crowd_v17._v17_RMSNorm(d, eps=eps)
        self.norm2 = crowd_v17._v17_RMSNorm(d, eps=eps)

        if self.use_deltanet:
            self.deltanet = _v18_GatedDeltaNetAttention(
                cfg, max_loops=self.max_loops, per_loop_ab=(self.is_core and self.loop_core),
            )
            self.q_proj = self.k_proj = self.v_proj = self.o_proj = None
            self.q_norm = self.k_norm = self.o_gate = None
        else:
            self.deltanet = None
            self.q_proj = nn.Linear(d, self.q_dim, bias=False)
            self.k_proj = nn.Linear(d, self.kv_dim, bias=False)
            self.v_proj = nn.Linear(d, self.kv_dim, bias=False)
            self.o_proj = nn.Linear(self.q_dim, d, bias=False)
            self.q_norm = crowd_v17._v17_RMSNorm(self.head_dim, eps=eps) if cfg.get("qkNorm", True) else None
            self.k_norm = crowd_v17._v17_RMSNorm(self.head_dim, eps=eps) if cfg.get("qkNorm", True) else None
            if self.attn_gate_headwise:
                self.o_gate = nn.Linear(d, self.num_heads, bias=False)
                with torch.no_grad():
                    nn.init.normal_(self.o_gate.weight, 0.0, 0.02)
            else:
                self.o_gate = None

        if self.mlp_act == "relu2":
            self.gate_proj = None
            self.up_proj = nn.Linear(d, self.mlp_hidden, bias=False)
            self.down_proj = nn.Linear(self.mlp_hidden, d, bias=False)
        else:
            self.gate_proj = nn.Linear(d, self.mlp_hidden, bias=False)
            self.up_proj = nn.Linear(d, self.mlp_hidden, bias=False)
            self.down_proj = nn.Linear(self.mlp_hidden, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int = -1,
        v0: torch.Tensor | None = None,
        return_v: bool = False,
        h_entry: torch.Tensor | None = None,
        resid_lambda: torch.Tensor | None = None,
        x0_lambda: torch.Tensor | None = None,
    ):
        if h_entry is not None and resid_lambda is not None and x0_lambda is not None:
            x = resid_lambda.to(x.dtype) * x + x0_lambda.to(x.dtype) * h_entry

        want_bf16 = (
            x.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        lp = 0 if loop_idx < 0 else min(int(loop_idx), self.max_loops - 1)
        s1 = self.loop_film_attn[lp] if (self.loop_film_attn is not None and loop_idx >= 0) else None
        h = self.norm1(x, scale_mod=s1, out_bf16=want_bf16)
        v_raw = None

        if self.use_deltanet:
            sub_out = self.deltanet(h, loop_idx=loop_idx)
        else:
            b, t, _ = h.shape
            low_mem = (h.device.type == "privateuseone") or (
                device_state.low_vram_device is not None and h.device == device_state.low_vram_device
            )
            qkv = None
            if low_mem:
                q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
            elif linear_cuda.can_use_bf16(h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight):
                qkv = linear_cuda.linear_cat3_bf16(h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            else:
                qkv_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
                qkv = F.linear(h, qkv_w)

            va = None
            if self.v_res_alpha is not None:
                va = self.v_res_alpha[lp] if self.v_res_alpha.ndim > 0 else self.v_res_alpha
            want_vres = (not return_v) and (va is not None) and (v0 is not None)
            vres_fused = False
            if (qkv is not None
                    and qk_norm_rope_cuda.can_use(
                        qkv, self.q_norm, self.k_norm, self.num_heads, self.num_kv_heads, self.head_dim,
                        cos=cos, sin=sin,
                        v0=v0 if want_vres else None,
                        v_res_alpha=va if want_vres else None,
                    )):
                q, k, v = qk_norm_rope_cuda.forward(
                    qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                    self.num_heads, self.num_kv_heads, self.head_dim, self.q_norm.eps,
                    v0=v0 if want_vres else None,
                    v_res_alpha=va if want_vres else None,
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
                q = crowd_v17._v17_apply_rope(q, cos, sin, pos_offset=0)
                k = crowd_v17._v17_apply_rope(k, cos, sin, pos_offset=0)
            if return_v:
                v_raw = v
            if (not vres_fused) and (va is not None) and (v0 is not None):
                lam = torch.sigmoid(va).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            if q.dtype != v.dtype or k.dtype != v.dtype:
                q, k = q.to(v.dtype), k.to(v.dtype)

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

            if self.o_gate is not None:
                g_out = (
                    linear_cuda.linear1_bf16(h, self.o_gate.weight)
                    if linear_cuda.can_use_bf16(h, self.o_gate.weight)
                    else self.o_gate(h)
                )
                ob = self.o_gate_bias[lp] if (self.o_gate_bias is not None and self.o_gate_bias.ndim == 2) else self.o_gate_bias
                g_f = g_out.float() + ob.float() if ob is not None else g_out.float()
                attn_flat = (attn.transpose(1, 2).float() * torch.sigmoid(g_f).unsqueeze(-1)).reshape(b, t, self.q_dim).to(attn.dtype)
            else:
                attn_flat = attn.transpose(1, 2).contiguous().view(b, t, self.q_dim)

            if linear_cuda.can_use_bf16(attn_flat, self.o_proj.weight):
                sub_out = linear_cuda.linear1_bf16(attn_flat, self.o_proj.weight)
            else:
                sub_out = self.o_proj(attn_flat)

        s2 = self.loop_film_mlp[lp] if (self.loop_film_mlp is not None and loop_idx >= 0) else None
        if rmsnorm_cuda.can_use_residual(x, sub_out, self.norm2.weight, s2):
            x, h2 = rmsnorm_cuda.forward_residual(x, sub_out, self.norm2.weight, s2, self.norm2.eps, out_bf16=want_bf16)
        else:
            x = x + sub_out
            h2 = self.norm2(x, scale_mod=s2, out_bf16=want_bf16)

        if self.mlp_act == "relu2":
            u = (
                linear_cuda.linear1_bf16(h2, self.up_proj.weight)
                if linear_cuda.can_use_bf16(h2, self.up_proj.weight)
                else self.up_proj(h2)
            )
            act = F.relu(u).square()
            if linear_cuda.can_use_bf16(act, self.down_proj.weight):
                x = x + linear_cuda.linear1_bf16(act, self.down_proj.weight)
            else:
                x = x + self.down_proj(act)
            return x, v_raw

        low_mem = (h2.device.type == "privateuseone") or (
            device_state.low_vram_device is not None and h2.device == device_state.low_vram_device
        )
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
            gu_w = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            gate, up = F.linear(h2, gu_w).split(self.mlp_hidden, dim=-1)
            x = x + self.down_proj(F.silu(gate) * up)
        return x, v_raw


def _v18_streamed_block(block, dev, dtype, x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl):
    params = transformer_block._streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl))
    return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl))


def _v18_streamed_block_cached(block, params, dev, dtype, x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl))
    return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl))


class CrowdV18(nn.Module):
    """Crowd-v1.8 Candidate #1 model (6 + 8x2 + 6, 128-aligned ReLU^2, MUDD boundaries, v1.8 GDN, Context Engram)."""

    _is_crowd_v17 = True
    _is_crowd_v18 = True

    def __init__(
        self,
        bn,
        device,
        model_cfg=None,
        gpu_layers=None,
        bs: int = 1,
        sl: int = 4096,
        u8_override=None,
        act_bytes_override=None,
        force_head_cpu: bool = False,
        optim_offload: bool = False,
        deltanet_kernel=None,
        allow_bf16_saved_acts: bool = True,
    ):
        super().__init__()
        cfg = dict(model_cfg or {})
        cfg.setdefault("modelVersion", "v1.8")
        cfg.setdefault("architecture", "CrowdV18")
        cfg.setdefault("vocabSize", 65536)
        cfg.setdefault("dim", 1536)
        cfg.setdefault("numEntryLayers", 6)
        cfg.setdefault("numCoreLayers", 8)
        cfg.setdefault("numExitLayers", 6)
        cfg.setdefault("numLoops", 2)
        cfg.setdefault("maxLoops", 2)
        cfg.setdefault("nHeads", 16)
        cfg.setdefault("nKvHeads", 4)
        cfg.setdefault("headDim", 96)
        cfg.setdefault("maxSeqLen", 4096)
        cfg.setdefault("mlpAct", "relu2")
        cfg.setdefault("mlpHidden", 6528)
        cfg.setdefault("ropeTheta", 50000.0)
        cfg.setdefault("rmsNormEps", 1e-6)
        cfg.setdefault("qkNorm", True)
        cfg.setdefault("useLoopFilm", True)
        cfg.setdefault("useValueResidual", True)
        cfg.setdefault("v0RmsNorm", True)
        cfg.setdefault("embScale", 1.0)
        cfg.setdefault("loopCore", True)
        cfg.setdefault("loopAnchors", True)
        cfg.setdefault("muddBoundaries", True)
        cfg.setdefault("attnGateHeadwise", True)
        cfg.setdefault("attnGateBias", 2.0)
        cfg.setdefault("useDeltanet", True)
        cfg.setdefault("deltanetFullEvery", 4)
        cfg.setdefault("deltanetChunkSize", 64)
        cfg.setdefault("deltanetBetaScale", 1.90)
        cfg.setdefault("deltanetS0Rank", 8)
        cfg.setdefault("deltanetS0MaxFrob", 2.2)
        cfg.setdefault("deltanetConv", 4)
        cfg.setdefault("deltanetConvSilu", True)
        cfg.setdefault("deltanetMomentum", True)
        cfg.setdefault("loopDistillWeight", 0.25)
        cfg.setdefault("mtpWeight", 0.0)
        cfg.setdefault("zLossWeight", 1e-4)
        cfg.setdefault("chunkedCeTokens", 1024)
        cfg.setdefault("engramBuckets", 683593)
        cfg.setdefault("engramDim", 512)
        cfg.setdefault("engramLayer", 2)
        cfg.setdefault("ctxEngram", True)
        cfg.setdefault("ctxEngramBias", -2.0)
        cfg.setdefault("engramMode", "2only")
        cfg.setdefault("engramN1Canon", True)
        cfg.setdefault("weightTying", True)

        self.model_cfg = cfg
        self.model_version = str(cfg.get("modelVersion") or "v1.8")
        if str(bn or "").upper() == "CUDA":
            cuda_rtc.refresh_opt_in()

        self.vocab_size = int(cfg["vocabSize"])
        self.hidden_size = int(cfg["dim"])
        self.num_entry_layers = int(cfg["numEntryLayers"])
        self.num_core_layers = int(cfg["numCoreLayers"])
        self.num_exit_layers = int(cfg["numExitLayers"])
        self.max_loops = max(1, int(cfg["maxLoops"]))
        self.num_loops = max(1, min(int(cfg["numLoops"]), self.max_loops))
        self.n_layers = self.num_entry_layers + self.num_core_layers + self.num_exit_layers
        self.effective_layers = self.num_entry_layers + self.num_core_layers * self.num_loops + self.num_exit_layers
        self.engram_layer = max(1, min(self.num_entry_layers, int(cfg.get("engramLayer", 2))))
        self.v0_rmsnorm = bool(cfg.get("v0RmsNorm", True))
        self.emb_scale = float(cfg.get("embScale", 1.0))
        self.loop_core = bool(cfg.get("loopCore", True))
        self.loop_anchors = bool(cfg.get("loopAnchors", True) and self.loop_core)
        self.mudd_boundaries = bool(cfg.get("muddBoundaries", True))
        self.loop_distill_weight = float(cfg.get("loopDistillWeight", 0.25))
        self.mtp_weight = float(cfg.get("mtpWeight", 0.0))
        self.z_loss_weight = float(cfg.get("zLossWeight", 1e-4))
        self.chunked_ce_tokens = int(cfg.get("chunkedCeTokens", 1024))
        self.last_next_token_ce = None
        self._last_loop_distill_loss = None
        # v1.8 GDN runs our deterministic chunkwise WY path (supporting beta_scale=1.90, S_0, conv4+SiLU, momentum).
        self.deltanet_kernel = "torch"

        default_h = int(cfg.get("mlpHidden", 6528))
        self.mlp_entry_widths = _resolve_widths(
            cfg.get("mlpEntryWidths"), self.num_entry_layers, default_h, DEFAULT_V18_ENTRY_WIDTHS, "mlpEntryWidths",
        )
        self.mlp_core_widths = _resolve_widths(
            cfg.get("mlpCoreWidths"), self.num_core_layers, default_h, DEFAULT_V18_CORE_WIDTHS, "mlpCoreWidths",
        )
        self.mlp_exit_widths = _resolve_widths(
            cfg.get("mlpExitWidths"), self.num_exit_layers, default_h, DEFAULT_V18_EXIT_WIDTHS, "mlpExitWidths",
        )

        self.main_device = device
        self.accel_device = device
        self.cpu_device = torch.device("cpu")
        self.backend_name = bn
        is_cpu = (device is None) or (device.type == "cpu")

        _u8 = u8_override if u8_override is not None else (
            optim_capability._optimizer_8bit_available(bn) and device is not None and device.type in ("cuda", "mps")
        )
        if gpu_layers is None:
            head_gpu, gpu_layers, self.loss_chunk_hint = placement._v17_plan_placement(
                cfg, device, bn, placement._placement_budget_gb(), bs=bs, sl=sl,
                u8=_u8, act_bytes=act_bytes_override, offload=optim_offload,
            )
        else:
            head_gpu = int(gpu_layers) >= self.n_layers
            self.loss_chunk_hint = self.chunked_ce_tokens

        self.gpu_layers = 0 if is_cpu else max(0, min(self.n_layers, int(gpu_layers)))
        self.gpu_layer_set = set(range(self.gpu_layers))
        self.head_on_gpu = bool(head_gpu) and not is_cpu and not bool(force_head_cpu)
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
        is_mps = (device is not None and device.type == "mps")
        is_cuda = (device is not None and device.type == "cuda" and getattr(torch.version, "hip", None) is None)
        self._allow_bf16_saved_acts = saved_act_compress.should_allow(
            device, planned_act_bytes, allow_bf16_saved_acts=allow_bf16_saved_acts,
        )
        fp32_ckpt, fp32_loss_ckpt = crowd_v17._v17_initial_ckpt_plan(
            cfg, is_cpu, self.gpu_layers, self.n_layers, self.effective_layers,
            self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8,
            planned_act_bytes, self.optim_offload, device_state.memory_config.get("ram_gb", 0.0),
            deltanet_kernel="torch", is_mps=is_mps, bf16_saved_acts=False,
            is_cuda=is_cuda, cuda_gdn=False, cuda_gdn_bf16=False, cuda_lean_swiglu=False,
        )
        if self._allow_bf16_saved_acts and (saved_act_compress.env_mode() == "on" or fp32_ckpt > 0):
            bf16_ckpt, bf16_loss_ckpt = crowd_v17._v17_initial_ckpt_plan(
                cfg, is_cpu, self.gpu_layers, self.n_layers, self.effective_layers,
                self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8,
                planned_act_bytes, self.optim_offload, device_state.memory_config.get("ram_gb", 0.0),
                deltanet_kernel="torch", is_mps=is_mps, bf16_saved_acts=True,
                is_cuda=is_cuda, cuda_gdn=False, cuda_gdn_bf16=False, cuda_lean_swiglu=False,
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

        # Exact module registration order (ZERO direct nn.Parameter attributes on CrowdV18 so
        # embed_tokens.weight is guaranteed to occupy flat offset 0, matching server _v18_param_layout!):
        # 1. Leading tied token embedding
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        # 2. Entry, 3:1 Hybrid Core, and Exit blocks
        dn_every = max(1, int(cfg.get("deltanetFullEvery", 4)))
        use_dn = bool(cfg.get("useDeltanet", True))
        self.entry_blocks = nn.ModuleList([
            _v18_Block(
                cfg, mlp_hidden=self.mlp_entry_widths[i], is_core=False,
                accept_value_residual=(i > 0), use_deltanet=False,
            )
            for i in range(self.num_entry_layers)
        ])
        self.core_blocks = nn.ModuleList([
            _v18_Block(
                cfg, mlp_hidden=self.mlp_core_widths[i], is_core=True,
                accept_value_residual=True, use_deltanet=(use_dn and ((i + 1) % dn_every != 0)),
            )
            for i in range(self.num_core_layers)
        ])
        self.exit_blocks = nn.ModuleList([
            _v18_Block(
                cfg, mlp_hidden=self.mlp_exit_widths[i], is_core=False,
                accept_value_residual=True, use_deltanet=False,
            )
            for i in range(self.num_exit_layers)
        ])
        # 3. Loop conditioner (+ per-channel loop_alpha_vec & scalar core anchors)
        eps = float(cfg.get("rmsNormEps", 1e-6))
        self.loop_cond = _v18_LoopConditioner(
            self.max_loops, self.hidden_size, self.num_core_layers,
            loop_core=self.loop_core, loop_anchors=self.loop_anchors, eps=eps,
        )
        # 4. Phase-boundary MUDD cross-layer mixing generators (L1..L{K-1} entry + PostCore)
        if self.mudd_boundaries:
            cur_j = 1
            self.mudd_loop_gens = nn.ModuleList()
            for lp in range(self.num_loops):
                if lp > 0:
                    cur_j += 1
                    self.mudd_loop_gens.append(_v18_MuddMixGen(self.hidden_size, cur_j, eps=eps))
                cur_j += self.num_core_layers
            self.mudd_post_core = _v18_MuddMixGen(self.hidden_size, cur_j, eps=eps)
        else:
            self.mudd_loop_gens = None
            self.mudd_post_core = None
        # 5. Final RMSNorm, tied LM head, optional MTP head
        self.norm = crowd_v17._v17_RMSNorm(self.hidden_size, eps=eps)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        if cfg.get("weightTying", True):
            self.lm_head.weight = self.embed_tokens.weight
        self.mtp_head = crowd_v17._v17_ExitMTPHead(self.hidden_size, eps=eps) if self.mtp_weight > 0.0 else None
        # 6. Context-gated pure 2-gram Engram with Racine N1 canonicalization
        eng_buckets = int(cfg.get("engramBuckets", 683593))
        eng_dim = int(cfg.get("engramDim", 512))
        if eng_buckets > 0:
            self.engram = _v18_ContextGatedEngram(
                eng_buckets,
                eng_dim,
                self.hidden_size,
                vocab_size=self.vocab_size,
                gate_bias=float(cfg.get("ctxEngramBias", -2.0)),
                engram_mode=str(cfg.get("engramMode", "2only")),
                use_n1_canon=bool(cfg.get("engramN1Canon", True)),
                eps=eps,
                device=device or self.cpu_device,
                table_device=self.engram_device,
            )
        else:
            self.engram = None

        rope_max = max(int(sl), int(cfg.get("maxSeqLen", 4096)))
        rope_base = float(cfg.get("ropeTheta", 50000.0))
        hd = int(cfg["headDim"])
        cm_main, sm_main = crowd_v17._v17_build_rope_tables(rope_max, hd, base=rope_base, device=device or self.cpu_device)
        self.register_buffer("freqs_cos_main", cm_main, persistent=False)
        self.register_buffer("freqs_sin_main", sm_main, persistent=False)
        cm_cpu, sm_cpu = crowd_v17._v17_build_rope_tables(rope_max, hd, base=rope_base, device=self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu, persistent=False)
        self.register_buffer("freqs_sin_cpu", sm_cpu, persistent=False)

        self._ckpt_order = tuple(self._ckpt_eff_order())
        self._place_modules()

        if not is_cpu:
            log.info(
                f"[CrowdV18] {self.num_entry_layers}+{self.num_core_layers}x{self.num_loops}+{self.num_exit_layers} "
                f"({self.n_layers} phys -> {self.effective_layers} eff), act={cfg['mlpAct']}, "
                f"engram={cfg['engramMode']}(n1={cfg['engramN1Canon']}), mudd_boundaries={self.mudd_boundaries}, "
                f"v0_rmsnorm={self.v0_rmsnorm}, resident={self.gpu_layers}/{self.n_layers}, "
                f"head_gpu={self.head_on_gpu}, ckpt={self.ckpt_blocks}/{self.effective_layers}"
            )

    def _ckpt_eff_order(self):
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
        return self.embed_tokens

    @property
    def blocks(self):
        return list(self.entry_blocks) + list(self.core_blocks) + list(self.exit_blocks)

    def non_muon_param_ids(self) -> set[int]:
        """2-D control/gate/generator/engram parameters routed to AdamW instead of NorMuon."""
        ids: set[int] = set()
        for blk in self.blocks:
            if getattr(blk, "o_gate", None) is not None:
                ids.add(id(blk.o_gate.weight))
            if getattr(blk, "deltanet", None) is not None:
                dn = blk.deltanet
                ids.add(id(dn.alpha_proj.weight))
                ids.add(id(dn.beta_proj.weight))
                if dn.conv_w is not None:
                    ids.add(id(dn.conv_w))
                if dn.ab_bias is not None:
                    ids.add(id(dn.ab_bias))
        if self.loop_cond.loop_alpha_vec is not None:
            ids.add(id(self.loop_cond.loop_alpha_vec))
        if self.loop_cond.core_resid_lambda is not None:
            ids.add(id(self.loop_cond.core_resid_lambda))
        if self.loop_cond.core_x0_lambda is not None:
            ids.add(id(self.loop_cond.core_x0_lambda))
        if self.mudd_loop_gens is not None:
            for g in self.mudd_loop_gens:
                ids.add(id(g.w1.weight))
                ids.add(id(g.w2.weight))
        if self.mudd_post_core is not None:
            ids.add(id(self.mudd_post_core.w1.weight))
            ids.add(id(self.mudd_post_core.w2.weight))
        if self.engram is not None:
            ids.add(id(self.engram.k_proj.weight))
            ids.add(id(self.engram.v_proj.weight))
        return ids

    def no_decay_param_ids(self) -> set[int]:
        """Parameters excluded from weight decay (norms, biases, gates, anchors, conv, momentum, loop scalars)."""
        ids: set[int] = set()
        for blk in self.blocks:
            if blk.loop_film_attn is not None:
                ids.add(id(blk.loop_film_attn))
            if blk.loop_film_mlp is not None:
                ids.add(id(blk.loop_film_mlp))
            if blk.v_res_alpha is not None:
                ids.add(id(blk.v_res_alpha))
            if blk.o_gate_bias is not None:
                ids.add(id(blk.o_gate_bias))
            if blk.deltanet is not None:
                dn = blk.deltanet
                if dn.ab_bias is not None:
                    ids.add(id(dn.ab_bias))
                if dn.conv_w is not None:
                    ids.add(id(dn.conv_w))
                if dn.conv_b is not None:
                    ids.add(id(dn.conv_b))
                if dn.mom_p is not None:
                    ids.add(id(dn.mom_p))
        ids.add(id(self.loop_cond.loop_emb))
        if self.loop_cond.loop_alpha_vec is not None:
            ids.add(id(self.loop_cond.loop_alpha_vec))
        if self.loop_cond.loop_alpha is not None:
            ids.add(id(self.loop_cond.loop_alpha))
        if self.loop_cond.core_resid_lambda is not None:
            ids.add(id(self.loop_cond.core_resid_lambda))
        if self.loop_cond.core_x0_lambda is not None:
            ids.add(id(self.loop_cond.core_x0_lambda))
        if self.mudd_loop_gens is not None:
            for g in self.mudd_loop_gens:
                ids.add(id(g.a))
        if self.mudd_post_core is not None:
            ids.add(id(self.mudd_post_core.a))
        if self.engram is not None:
            ids.add(id(self.engram.w_k))
            ids.add(id(self.engram.w_h))
            ids.add(id(self.engram.gate_bias))
        return ids

    def _place_modules(self):
        if (self.main_device is not None and self.main_device.type == "meta") or self.embed_tokens.weight.device.type == "meta":
            return
        dev = self.main_device or self.cpu_device
        for i, blk in enumerate(self.blocks):
            blk.to(dev if i in self.gpu_layer_set else self.cpu_device)
        self.loop_cond.to(dev)
        if self.mudd_loop_gens is not None:
            self.mudd_loop_gens.to(dev)
        if self.mudd_post_core is not None:
            self.mudd_post_core.to(dev)
        self.norm.to(dev)
        if self.mtp_head is not None:
            self.mtp_head.to(dev)
        if self.engram is not None:
            self.engram.device = dev
            self.engram.e_norm.to(dev)
            self.engram.k_proj.to(dev)
            self.engram.v_proj.to(dev)
            self.engram.w_k.data = self.engram.w_k.data.to(dev)
            self.engram.w_h.data = self.engram.w_h.data.to(dev)
            self.engram.gate_bias.data = self.engram.gate_bias.data.to(dev)
            self.engram.table.to(self.engram_device)
            if self.engram.canon_lut is not None and self.engram.canon_lut.device.type != "meta":
                self.engram.canon_lut = self.engram.canon_lut.to(self.engram_device)
        self._place_head()

    def _clear_deltanet_mask_caches(self, only_cpu: bool = False):
        for i, blk in enumerate(self.blocks):
            if getattr(blk, "use_deltanet", False) and getattr(blk, "deltanet", None) is not None:
                if (not only_cpu) or (i not in self.gpu_layer_set):
                    blk.deltanet._mask_cache.clear()

    def _place_head(self):
        head_dev = (self.main_device or self.cpu_device) if self.head_on_gpu else self.cpu_device
        self.embed_tokens.to(head_dev)
        self.lm_head.to(head_dev)
        if self.model_cfg.get("weightTying", True):
            self.lm_head.weight = self.embed_tokens.weight

    def set_deltanet_kernel(self, kernel):
        self.deltanet_kernel = "torch"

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
        self._clear_deltanet_mask_caches(only_cpu=True)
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
        self._clear_deltanet_mask_caches(only_cpu=False)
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
        sparse_input = (
            device_state.low_vram_device is not None and dev == device_state.low_vram_device
            and wdev.type == "cpu" and head_w is self.embed_tokens.weight
        )
        x = F.embedding(idx.to(wdev), self.embed_tokens.weight, sparse=sparse_input)
        return x.to(dev) if x.device != dev else x

    def _run_block(
        self, phys_idx, eff_idx, blk, x, cos, sin, loop_idx, v0, return_v,
        ckpt_limit, stream_dtype, bf16_skip_ptrs=None,
        h_entry=None, rl=None, xl=None,
    ):
        dev = self.main_device or self.cpu_device
        should_ckpt = (eff_idx in ckpt_limit) if isinstance(ckpt_limit, (set, frozenset)) else (eff_idx < ckpt_limit)
        want_ckpt = should_ckpt and self.training and (not return_v)
        has_anchor = (h_entry is not None and rl is not None and xl is not None)

        if dev.type == "cpu" or phys_idx in self.gpu_layer_set:
            if return_v and self.training and should_ckpt:
                def _first(inp):
                    return blk(inp, cos, sin, loop_idx, None, True)
                return checkpoint(_first, x, use_reentrant=False, preserve_rng_state=False)
            if want_ckpt:
                if has_anchor and v0 is not None:
                    def _fn_av(inp, v0_in, he_in, rl_in, xl_in):
                        out, _ = blk(inp, cos, sin, loop_idx, v0_in, False, he_in, rl_in, xl_in)
                        return out
                    return checkpoint(_fn_av, x, v0, h_entry, rl, xl, use_reentrant=False, preserve_rng_state=False), None
                if has_anchor:
                    def _fn_a(inp, he_in, rl_in, xl_in):
                        out, _ = blk(inp, cos, sin, loop_idx, None, False, he_in, rl_in, xl_in)
                        return out
                    return checkpoint(_fn_a, x, h_entry, rl, xl, use_reentrant=False, preserve_rng_state=False), None
                if v0 is not None:
                    def _fn_v(inp, v0_in):
                        out, _ = blk(inp, cos, sin, loop_idx, v0_in, False)
                        return out
                    return checkpoint(_fn_v, x, v0, use_reentrant=False, preserve_rng_state=False), None
                def _fn0(inp):
                    out, _ = blk(inp, cos, sin, loop_idx, None, False)
                    return out
                return checkpoint(_fn0, x, use_reentrant=False, preserve_rng_state=False), None
            if bf16_skip_ptrs is not None and self.training:
                with saved_act_compress.context(self, ua=(stream_dtype is not None), skip_ptrs=bf16_skip_ptrs):
                    return blk(x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl)
            return blk(x, cos, sin, loop_idx, v0, return_v, h_entry, rl, xl)

        # Streamed block (from CPU RAM)
        cached_params = transformer_block._streamed_block_params(blk, dev, stream_dtype) if getattr(self, "cache_streamed_params", False) else None
        call_fn = (
            (lambda inp, v0_in, rv, he, rli, xli: _v18_streamed_block_cached(blk, cached_params, dev, stream_dtype, inp, cos, sin, loop_idx, v0_in, rv, he, rli, xli))
            if cached_params is not None
            else (lambda inp, v0_in, rv, he, rli, xli: _v18_streamed_block(blk, dev, stream_dtype, inp, cos, sin, loop_idx, v0_in, rv, he, rli, xli))
        )
        if return_v:
            if self.training and should_ckpt:
                def _sfirst(inp):
                    return call_fn(inp, None, True, None, None, None)
                return checkpoint(_sfirst, x, use_reentrant=False, preserve_rng_state=False)
            return call_fn(x, v0, True, None, None, None)
        if has_anchor and v0 is not None:
            def _sfn_av(inp, v0_in, he_in, rl_in, xl_in):
                out, _ = call_fn(inp, v0_in, False, he_in, rl_in, xl_in)
                return out
            return checkpoint(_sfn_av, x, v0, h_entry, rl, xl, use_reentrant=False, preserve_rng_state=False), None
        if has_anchor:
            def _sfn_a(inp, he_in, rl_in, xl_in):
                out, _ = call_fn(inp, None, False, he_in, rl_in, xl_in)
                return out
            return checkpoint(_sfn_a, x, h_entry, rl, xl, use_reentrant=False, preserve_rng_state=False), None
        if v0 is not None:
            def _sfn_v(inp, v0_in):
                out, _ = call_fn(inp, v0_in, False, None, None, None)
                return out
            return checkpoint(_sfn_v, x, v0, use_reentrant=False, preserve_rng_state=False), None
        def _sfn0(inp):
            out, _ = call_fn(inp, None, False, None, None, None)
            return out
        return checkpoint(_sfn0, x, use_reentrant=False, preserve_rng_state=False), None

    def forward_features(self, idx, use_chunked=True, use_ckpt=None, stream_dtype=None, head_w=None,
                         *, capture_loop_distill: bool = False):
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
        if self.emb_scale != 1.0:
            x = x * self.emb_scale
        v0 = None
        eff_idx = 0
        use_vres = bool(self.model_cfg.get("useValueResidual", True))
        engram_after_idx = self.engram_layer - 1

        # 1. Entry blocks (6 Full-GQA blocks; v0_rmsnorm on block 0's value anchor; Context-Gated Engram after block 1)
        for i, blk in enumerate(self.entry_blocks):
            x, v_out = self._run_block(
                i, eff_idx, blk, x, cos, sin, -1, v0, (i == 0 and use_vres),
                ckpt_set, stream_dtype, bf16_skip_ptrs,
            )
            eff_idx += 1
            if i == 0 and v_out is not None:
                v0 = (
                    _rms_norm_f32(v_out, None, float(self.model_cfg.get("rmsNormEps", 1e-6))).to(v_out.dtype)
                    if self.v0_rmsnorm else v_out
                )
            if i == engram_after_idx and self.engram is not None and config.ENGRAM_ACTIVE:
                x = self.engram(x, idx)

        # 2. Shared recursive 3:1 GDN + Headwise-Gated GQA core (8 blocks x 2 loops = 16 eff layers)
        x_entry = x
        h_loop0 = None
        use_snap_bf16 = bool(
            self.mudd_boundaries
            and x.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        outs_snap: list[torch.Tensor] | None = [] if self.mudd_boundaries else None
        core_base = self.num_entry_layers

        for lp in range(self.num_loops):
            if lp > 0:
                if self.loop_cond.loop_alpha_vec is not None:
                    alpha = torch.sigmoid(self.loop_cond.loop_alpha_vec[lp - 1]).to(x.dtype)
                else:
                    alpha = torch.sigmoid(self.loop_cond.loop_alpha[lp]).to(x.dtype)
                x = self.loop_cond.loop_norm(alpha * x + (1.0 - alpha) * x_entry) + self.loop_cond.loop_emb[lp].to(x.dtype)
                if outs_snap is not None:
                    outs_snap.append(x.to(torch.bfloat16) if use_snap_bf16 else x)
                    x = self.mudd_loop_gens[lp - 1](x, tuple(outs_snap))
            else:
                x = x + self.loop_cond.loop_emb[lp].to(x.dtype)
                if outs_snap is not None:
                    outs_snap.append(x.to(torch.bfloat16) if use_snap_bf16 else x)

            for ci, blk in enumerate(self.core_blocks):
                rl = self.loop_cond.core_resid_lambda[ci, lp] if self.loop_cond.core_resid_lambda is not None else None
                xl = self.loop_cond.core_x0_lambda[ci, lp] if self.loop_cond.core_x0_lambda is not None else None
                x, _ = self._run_block(
                    core_base + ci, eff_idx, blk, x, cos, sin, lp, v0, False,
                    ckpt_set, stream_dtype, bf16_skip_ptrs,
                    h_entry=x_entry if rl is not None else None, rl=rl, xl=xl,
                )
                eff_idx += 1
                if outs_snap is not None:
                    outs_snap.append(x.to(torch.bfloat16) if use_snap_bf16 else x)

            if lp == 0:
                h_loop0 = x

        if outs_snap is not None and self.mudd_post_core is not None:
            x = self.mudd_post_core(x, tuple(outs_snap))

        self._last_loop_distill_loss = None
        if (capture_loop_distill and self.training and self.loop_distill_weight > 0.0
                and self.num_loops >= 2 and h_loop0 is not None):
            seq_t = x.shape[1]
            if seq_t >= 4:
                # Pure stateless per-row stride phase derived from token IDs: bit-identical across
                # serial_cohort_rows, OOM replays, multi-GPU replicas, flexibleMicrobatch, and resume.
                bsz = x.shape[0]
                off_b = (idx[:, 0].to(device=x.device, dtype=torch.long) ^ idx[:, -1].to(device=x.device, dtype=torch.long)) & 3
                n_pos = seq_t // 4
                base_pos = torch.arange(n_pos, device=x.device, dtype=torch.long).unsqueeze(0) * 4
                pos = base_pos + off_b.unsqueeze(1)
                row_idx = torch.arange(bsz, device=x.device, dtype=torch.long).unsqueeze(1).expand_as(pos)
                h0_n = F.normalize(h_loop0[row_idx, pos], dim=-1, eps=1e-5)
                h1_n = F.normalize(x[row_idx, pos].detach(), dim=-1, eps=1e-5)
                self._last_loop_distill_loss = self.loop_distill_weight * (1.0 - (h0_n * h1_n).sum(dim=-1)).float().mean()
            elif seq_t > 0:
                h0_n = F.normalize(h_loop0, dim=-1, eps=1e-5)
                h1_n = F.normalize(x.detach(), dim=-1, eps=1e-5)
                self._last_loop_distill_loss = self.loop_distill_weight * (1.0 - (h0_n * h1_n).sum(dim=-1)).float().mean()

        # 3. Exit blocks (6 Full-GQA blocks)
        exit_base = self.num_entry_layers + self.num_core_layers
        for ei, blk in enumerate(self.exit_blocks):
            x, _ = self._run_block(
                exit_base + ei, eff_idx, blk, x, cos, sin, -1, v0, False,
                ckpt_set, stream_dtype, bf16_skip_ptrs,
            )
            eff_idx += 1

        return self.norm(x)

    def _streams_host_head(self, stream_dtype):
        w = self.lm_head.weight
        dev = self.main_device
        return bool(
            getattr(self, "serial_cohort_rows", False) is True and not self.head_on_gpu
            and stream_dtype is None and dev is not None and dev.type == "cuda"
            and w.device.type == "cpu" and w.dtype == torch.float32
            and self.embed_tokens.weight is w
        )

    def _streamed_head_loss(self, x, y, xe, host_weight, z_w):
        rows = crowd_v17._v17_stream_rows(xe)
        lo, self.last_next_token_ce = crowd_v17._v17_StreamedCrossEntropyZ.apply(xe, host_weight, y, z_w, rows)
        if self.training and self.mtp_head is not None and self.mtp_weight > 0.0 and x.shape[1] > 1:
            h_mtp = xe[:, :-1, :]
            next_tok_emb = self.embed_only(x[:, 1:], head_w=host_weight).to(xe.dtype)
            mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
            mtp_lo, _ = crowd_v17._v17_StreamedCrossEntropyZ.apply(mtp_hidden, host_weight, y[:, 1:].contiguous(), 0.0, rows)
            lo = lo + self.mtp_weight * mtp_lo
        if self._last_loop_distill_loss is not None:
            lo = lo + self._last_loop_distill_loss
            self._last_loop_distill_loss = None
        return lo, xe, host_weight

    def forward_loss(self, x, y, sl=None, stream_dtype=None, loss_chunk=None):
        """Full Crowd-v1.8 training forward: main CE + Z-loss + 1/4-strided loop self-distillation (+ optional MTP)."""
        z_w = self.z_loss_weight if self.training else 0.0
        host_weight = self.lm_head.weight if device_state.low_vram_device is not None else None
        if (host_weight is not None and self.main_device == device_state.low_vram_device
                and stream_dtype is None and host_weight.device.type == "cpu"
                and host_weight.dtype == torch.float32
                and self.embed_tokens.weight is host_weight):
            xe = self.forward_features(
                x, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=host_weight, capture_loop_distill=True,
            )
            return self._streamed_head_loss(x, y, xe, host_weight, z_w)

        if self._streams_host_head(stream_dtype):
            host_weight = self.lm_head.weight
            xe = self.forward_features(
                x, use_chunked=True, use_ckpt=None, stream_dtype=None, head_w=host_weight, capture_loop_distill=True,
            )
            return self._streamed_head_loss(x, y, xe, host_weight, z_w)

        w = self.head_weight(stream_dtype)
        xe = self.forward_features(
            x, use_chunked=True, use_ckpt=None, stream_dtype=stream_dtype, head_w=w, capture_loop_distill=True,
        )
        distill_lo = self._last_loop_distill_loss
        self._last_loop_distill_loss = None

        y_dev = y.to(xe.device)
        ce_chunk = max(32, int(loss_chunk or self.chunked_ce_tokens))
        loss_ckpt = bool(getattr(self, "use_loss_ckpt", True))
        use_mtp = self.training and self.mtp_head is not None and self.mtp_weight > 0.0 and x.shape[1] > 1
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
                fused_fn = crowd_v17._v17_fused_head_loss
            lo, self.last_next_token_ce = fused_fn(
                xe, mtp_hidden, w, y_dev, mtp_targets,
                z_weight=z_w, mtp_weight=(self.mtp_weight if use_mtp else 0.0), chunk_tokens=ce_chunk,
            )
        else:
            lo, self.last_next_token_ce = crowd_v17._v17_chunked_cross_entropy(
                xe, w, y_dev, z_weight=z_w, chunk_tokens=ce_chunk, use_checkpoint=False, report_ce=True,
            )
            if use_mtp:
                h_mtp = xe[:, :-1, :]
                next_tok_emb = self.embed_only(x[:, 1:], head_w=w).to(xe.dtype)
                mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
                mtp_targets = y_dev[:, 1:].contiguous()
                mtp_lo = crowd_v17._v17_chunked_cross_entropy(
                    mtp_hidden, w, mtp_targets, z_weight=0.0, chunk_tokens=ce_chunk, use_checkpoint=False,
                )
                lo = lo + self.mtp_weight * mtp_lo

        if distill_lo is not None:
            lo = lo + distill_lo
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
            raise RuntimeError(f"CrowdV18 weight size mismatch: loaded {o:,}, expected {ft.numel():,}")


def build_crowd_v18_model(
    bn, device, model_cfg=None, gpu_layers=None, bs=1, sl=4096,
    u8_override=None, act_bytes_override=None, force_head_cpu=False,
    optim_offload=False, deltanet_kernel=None, allow_bf16_saved_acts=True,
):
    return CrowdV18(
        bn, device, model_cfg=model_cfg, gpu_layers=gpu_layers, bs=bs, sl=sl,
        u8_override=u8_override, act_bytes_override=act_bytes_override,
        force_head_cpu=force_head_cpu, optim_offload=optim_offload,
        deltanet_kernel=deltanet_kernel, allow_bf16_saved_acts=allow_bf16_saved_acts,
    )


def build_crowd_v18_replica(
    bn, device, primary, *, bs=1, sl=4096, u8_override=None, act_bytes_override=None,
    force_head_cpu=False, allow_bf16_saved_acts=True,
):
    return CrowdV18(
        bn, device, model_cfg=getattr(primary, "model_cfg", None),
        gpu_layers=None, bs=bs, sl=sl,
        u8_override=u8_override, act_bytes_override=act_bytes_override,
        force_head_cpu=force_head_cpu, optim_offload=True,
        deltanet_kernel=getattr(primary, "deltanet_kernel", None),
        allow_bf16_saved_acts=allow_bf16_saved_acts,
    )
