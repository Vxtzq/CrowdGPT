"""NorMuon inner optimizer for Crowd-v1.8: Polar Express + Long-Axis Variance Norm + Cautious Weight Decay.

Combines three orthogonal upgrades over plain AdamW on 2-D hidden weight matrices:
  1. Polar Express 5-step minimax quintic orthogonalization (Amsel et al., arXiv:2505.16932)
     with 1.01 BF16 safety scaling — cuts ill-conditioned BF16 orthogonalization error by ~2x
     versus stationary Newton-Schulz in the same 5 batched matmuls.
  2. NorMuon long-axis EMA variance equalization (arXiv:2510.05491) with exact Frobenius norm
     preservation and zero host-device syncs.
  3. Cautious Weight Decay (Chen et al., 2025) — decays a parameter coordinate only where the
     orthogonalized update and weight agree in sign (`u * p > 0`).

Embeddings, 1-D norms/biases, attention output gates, MUDD mixing generators, GDN low-rank
initial states / causal conv / chunk momentum / gate biases, and Engram projections are routed
out of NorMuon to standard AdamW (`betas=(0.9, 0.999)`), while the sparse Engram table uses
`_EngramAdam`.
"""
from __future__ import annotations

import logging
import math
from typing import Iterable, Optional

import torch

from crowdgpt.client.core import envvars, errors
from crowdgpt.client.device import device_state, optim_capability
from crowdgpt.client.training import adamw, engram_adam, offload_adamw

log = logging.getLogger("client")

# Polar Express 5-step minimax quintic coefficients with 1.01 BF16 safety scaling folded in.
_POLAR_EXPRESS_5_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
_POLAR_EXPRESS_SAFETY = 1.01
POLAR_EXPRESS_5_COEFFS = tuple(
    (a / _POLAR_EXPRESS_SAFETY, b / (_POLAR_EXPRESS_SAFETY ** 3), c / (_POLAR_EXPRESS_SAFETY ** 5))
    for a, b, c in _POLAR_EXPRESS_5_RAW
)
_POLAR_EXPRESS_ASYMPTOTIC = (
    1.875 / _POLAR_EXPRESS_SAFETY,
    -1.25 / (_POLAR_EXPRESS_SAFETY ** 3),
    0.375 / (_POLAR_EXPRESS_SAFETY ** 5),
)


def _ns_work_dtype(device: torch.device) -> torch.dtype:
    """Use BF16 Tensor Cores on CUDA/XPU where supported, and FP32 elsewhere (CPU/MPS/DirectML)."""
    if device.type == "cuda":
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
    return torch.float32


def newton_schulz_batched(g_batch: torch.Tensor, steps: int = 5, eps: float = 1e-7,
                          ns_mode: str = "polar_express") -> torch.Tensor:
    """Batched quintic orthogonalization on ``[B, m, n]``."""
    mode = str(ns_mode or "polar_express").strip().lower()
    if mode not in ("polar_express", "jordan"):
        raise ValueError(f"Unknown ns_mode: {ns_mode!r}")
    tall = g_batch.shape[1] > g_batch.shape[2]
    x_f = g_batch.float()
    if tall:
        x_f = x_f.transpose(1, 2)
    norms = x_f.flatten(1).norm(dim=1).clamp_min(eps)
    work_dtype = _ns_work_dtype(g_batch.device)
    if mode == "polar_express":
        x = (x_f / (norms[:, None, None] * _POLAR_EXPRESS_SAFETY)).to(work_dtype)
        for s_i in range(int(steps)):
            a, b, c = POLAR_EXPRESS_5_COEFFS[s_i] if s_i < len(POLAR_EXPRESS_5_COEFFS) else _POLAR_EXPRESS_ASYMPTOTIC
            a_mat = torch.bmm(x, x.transpose(1, 2))
            b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
            x = a * x + torch.bmm(b_mat, x)
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        x = (x_f / norms[:, None, None]).to(work_dtype)
        for _ in range(int(steps)):
            a_mat = torch.bmm(x, x.transpose(1, 2))
            b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
            x = a * x + torch.bmm(b_mat, x)
    if tall:
        x = x.transpose(1, 2)
    return x.to(g_batch.dtype)


_OptimizerBase = getattr(getattr(torch, "optim", None), "Optimizer", object)
_MAX_BUCKET_ELEMS = 32_000_000


class NorMuon(_OptimizerBase):
    """Shape-bucketed NorMuon with Polar Express orthogonalization and Cautious Weight Decay."""

    def __init__(
        self,
        params: Iterable,
        lr: float = 1.25e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.03,
        ns_steps: int = 5,
        ns_mode: str = "polar_express",
        norm_rows: bool = True,
        cautious_wd: bool = True,
        beta2: float = 0.95,
        lr_scale: float = 1.0,
    ):
        params_list = list(params)
        if params_list and isinstance(params_list[0], dict):
            norm_groups = []
            for gi, grp in enumerate(params_list):
                if not isinstance(grp, dict) or "params" not in grp:
                    raise ValueError(f"NorMuon param_group {gi} must be a dict containing 'params'")
                grp_ps = list(grp["params"])
                for p in grp_ps:
                    if p.ndim != 2:
                        raise ValueError("NorMuon only handles 2-D weight matrices")
                norm_groups.append({**grp, "params": grp_ps})
            params_list = norm_groups
        else:
            for p in params_list:
                if p.ndim != 2:
                    raise ValueError("NorMuon only handles 2-D weight matrices")
        super().__init__(
            params_list,
            dict(
                lr=float(lr),
                momentum=float(momentum),
                nesterov=bool(nesterov),
                weight_decay=float(weight_decay),
                ns_steps=int(ns_steps),
                ns_mode=str(ns_mode or "polar_express").strip().lower(),
                norm_rows=bool(norm_rows),
                cautious_wd=bool(cautious_wd),
                beta2=float(beta2),
                lr_scale=float(lr_scale),
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr = float(g["lr"])
            mom = float(g["momentum"])
            nesterov = bool(g["nesterov"])
            wd = float(g["weight_decay"])
            ns_steps = int(g["ns_steps"])
            ns_mode = str(g.get("ns_mode", "polar_express"))
            norm_rows = bool(g.get("norm_rows", True))
            cautious_wd = bool(g.get("cautious_wd", True))
            beta2 = float(g.get("beta2", 0.95))

            buckets: dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.get("m")
                if buf is None:
                    buf = torch.zeros_like(p)
                    st["m"] = buf
                if norm_rows:
                    axis_len = max(p.shape[0], p.shape[1])
                    if "v_axis" not in st:
                        st["v_axis"] = torch.zeros(axis_len, dtype=torch.float32, device=p.device)
                        st["step"] = 0
                    st["step"] = int(st.get("step", 0)) + 1
                key = (tuple(p.shape), p.dtype, p.device)
                buckets.setdefault(key, []).append((p, p.grad, buf))

            # Process one shape sub-chunk at a time (<= _MAX_BUCKET_ELEMS per batched NS call)
            # so peak transient VRAM stays ~350-400 MiB instead of stacking the full model.
            for (shape, _dt, dev), items in buckets.items():
                scale = 0.2 * math.sqrt(max(shape))
                mat_elems = max(1, int(shape[0]) * int(shape[1]))
                chunk_sz = max(1, min(len(items), _MAX_BUCKET_ELEMS // mat_elems))
                wide = shape[0] < shape[1]
                red_dim = 1 if wide else 2

                for start in range(0, len(items), chunk_sz):
                    sub = items[start:start + chunk_sz]
                    sub_p = [it[0] for it in sub]
                    sub_g = [it[1] for it in sub]
                    sub_m = [it[2] for it in sub]

                    if dev.type in ("cuda", "cpu"):
                        torch._foreach_mul_(sub_m, mom)
                        torch._foreach_add_(sub_m, sub_g)
                        sub_d = torch._foreach_add(sub_g, sub_m, alpha=mom) if nesterov else sub_m
                    else:
                        sub_d = []
                        for m_buf, grad in zip(sub_m, sub_g):
                            m_buf.mul_(mom).add_(grad)
                            sub_d.append(grad.add(m_buf, alpha=mom) if nesterov else m_buf)

                    d_stack = torch.stack(sub_d, dim=0)
                    del sub_d
                    u_stack = newton_schulz_batched(d_stack, steps=ns_steps, ns_mode=ns_mode)
                    del d_stack

                    if norm_rows:
                        u_f = u_stack.float()
                        norm_before = u_f.flatten(1).norm(dim=1, keepdim=True)
                        axis_ms = u_f.pow(2).mean(dim=red_dim)
                        v_stack = torch.stack([self.state[p]["v_axis"] for p in sub_p], dim=0)
                        v_stack.mul_(beta2).add_(axis_ms, alpha=1.0 - beta2)
                        for p, v_i in zip(sub_p, v_stack.unbind(0)):
                            self.state[p]["v_axis"].copy_(v_i)

                        steps_b = [int(self.state[p]["step"]) for p in sub_p]
                        if len(set(steps_b)) == 1:
                            bc = max(1e-8, 1.0 - (beta2 ** steps_b[0]))
                            v_hat = v_stack / bc
                        else:
                            v_hat = torch.stack(
                                [v_i / max(1e-8, 1.0 - (beta2 ** s_i)) for v_i, s_i in zip(v_stack.unbind(0), steps_b)],
                                dim=0,
                            )
                        u_norm = u_f / v_hat.clamp_min(1e-12).sqrt().unsqueeze(red_dim)
                        norm_after = u_norm.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
                        u_f = u_norm * (norm_before / norm_after).unsqueeze(-1)
                        u_stack = u_f.to(sub_p[0].dtype)
                        del u_f, u_norm, v_stack, v_hat

                    if scale != 1.0:
                        u_stack.mul_(scale)
                    if wd != 0.0 and cautious_wd:
                        p_stack = torch.stack(sub_p, dim=0)
                        u_stack.add_(p_stack.mul((u_stack * p_stack) > 0), alpha=wd)
                        del p_stack

                    sub_u = list(u_stack.unbind(0))
                    del u_stack
                    if dev.type in ("cuda", "cpu"):
                        if wd != 0.0 and not cautious_wd:
                            torch._foreach_mul_(sub_p, 1.0 - lr * wd)
                        torch._foreach_add_(sub_p, sub_u, alpha=-lr)
                    else:
                        for p, u in zip(sub_p, sub_u):
                            if wd != 0.0 and not cautious_wd:
                                p.mul_(1.0 - lr * wd)
                            p.add_(u, alpha=-lr)
                    del sub_u
        return loss


def _partition_v18_params(model):
    """Partition non-engram-table parameters into ``(muon_params, adam_decay, adam_nodecay)`` per device."""
    non_muon = set(model.non_muon_param_ids()) if hasattr(model, "non_muon_param_ids") else set()
    no_decay_ids = set(model.no_decay_param_ids()) if hasattr(model, "no_decay_param_ids") else set()
    seen = set()
    by_dev: dict[str, tuple[list, list, list]] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n == "engram.table" or n.startswith("engram.table."):
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        is_emb_or_head = (
            n.endswith("wte.weight")
            or n.endswith("embed_tokens.weight")
            or n.endswith("lm_head.weight")
        )
        is_ctrl = (
            ("loop_film" in n)
            or ("loop_emb" in n)
            or ("alpha_proj" in n)
            or ("beta_proj" in n)
            or ("ab_bias" in n)
            or ("o_gate" in n)
            or ("mudd_" in n)
            or ("engram." in n)
        )
        no_decay = (p.dim() < 2) or is_emb_or_head or (pid in no_decay_ids) or (
            ("loop_film" in n) or ("loop_emb" in n) or ("alpha_proj" in n) or ("beta_proj" in n)
        )
        muon_eligible = (
            (p.dim() == 2)
            and (not is_emb_or_head)
            and (not is_ctrl)
            and (not no_decay)
            and (pid not in non_muon)
        )
        m_ps, ad_ps, an_ps = by_dev.setdefault(p.device.type, ([], [], []))
        if muon_eligible:
            m_ps.append(p)
        elif no_decay:
            an_ps.append(p)
        else:
            ad_ps.append(p)
    return by_dev


def build_normuon_optimizers(model, lr: float = 4e-4, force_mode: Optional[str] = None,
                             force_lr: bool = False, model_cfg: Optional[dict] = None):
    """Build ``(_MultiOpt([NorMuon, AdamW, ...]), _EngramAdam)`` for Crowd-v1.8."""
    cfg = model_cfg if isinstance(model_cfg, dict) else (getattr(model, "model_cfg", None) or {})
    if force_lr:
        base_lr = float(lr)
        eng_lr = float(lr)
    else:
        base_lr = envvars._env_float_client("CROWDGPT_CLIENT_LR", lr)
        eng_lr = envvars._env_float_client("CROWDGPT_CLIENT_ENGRAM_LR", lr)

    muon_lr_scale = float(cfg.get("muonLrScale", 1.25 / 1.40))
    muon_wd = float(cfg.get("muonWeightDecay", 0.03))
    muon_mom = float(cfg.get("muonMomentum", 0.95))
    muon_beta2 = float(cfg.get("muonBeta2", 0.95))
    muon_ns_steps = int(cfg.get("muonNsSteps", 5))
    muon_ns_mode = str(cfg.get("muonNsMode", "polar_express") or "polar_express")
    muon_cautious_wd = bool(cfg.get("muonCautiousWd", True))
    adam_beta2 = float(cfg.get("adamBeta2", 0.999))
    adam_wd = float(cfg.get("adamWeightDecay", 0.01))

    eng = getattr(model, "engram", None)
    ep = list(eng.table.parameters()) if (eng is not None and hasattr(eng, "table")) else (list(eng.parameters()) if eng is not None else [])

    by_dev = _partition_v18_params(model)
    r9700_fp32 = getattr(model, "_r9700_fp32_moments", False) is True and force_mode != "adamw8bit"
    use_8bit = not r9700_fp32 and optim_capability._predict_optim(
        device_state.train_backend, force_mode=force_mode,
    ) == "adamw8bit"
    offload = bool(getattr(model, "optim_offload", False)) and not use_8bit

    opts = []
    muon_opts = []
    for dev_type, (muon_ps, decay_ps, nodecay_ps) in by_dev.items():
        if muon_ps:
            muon_opts.append(
                NorMuon(
                    muon_ps,
                    lr=base_lr * muon_lr_scale,
                    momentum=muon_mom,
                    nesterov=True,
                    weight_decay=muon_wd,
                    ns_steps=muon_ns_steps,
                    ns_mode=muon_ns_mode,
                    norm_rows=True,
                    cautious_wd=muon_cautious_wd,
                    beta2=muon_beta2,
                    lr_scale=muon_lr_scale,
                )
            )
        pgs = []
        if decay_ps:
            pgs.append({"params": decay_ps, "weight_decay": adam_wd, "lr_scale": 1.0})
        if nodecay_ps:
            pgs.append({"params": nodecay_ps, "weight_decay": 0.0, "lr_scale": 1.0})
        if not pgs:
            continue
        betas = (0.9, adam_beta2)
        o = None
        if dev_type == "cuda" and offload:
            o = offload_adamw._OffloadAdamW(pgs, lr=base_lr, betas=betas, weight_decay=adam_wd)
        elif dev_type == "cuda" and r9700_fp32:
            try:
                import bitsandbytes as bnb
                o = bnb.optim.AdamW32bit(pgs, lr=base_lr, betas=betas, weight_decay=adam_wd)
            except (ImportError, AttributeError, OSError):
                pass
        elif dev_type == "cuda" and use_8bit:
            try:
                import bitsandbytes as bnb
                o = bnb.optim.AdamW8bit(pgs, lr=base_lr, betas=betas, weight_decay=adam_wd)
            except Exception as exc:
                if force_mode == "adamw8bit":
                    raise errors.CohortAbort(
                        f"This cohort requires AdamW8bit, but bitsandbytes AdamW8bit failed to initialize: {exc}"
                    ) from exc
                log.warning(f"[OPTIM] bitsandbytes AdamW8bit failed ({exc}); falling back to FP32 AdamW")
                o = None
        elif dev_type == "mps" and use_8bit:
            try:
                from crowdgpt.client.training import mps_adamw8bit
                o = mps_adamw8bit.MpsAdamW8bit(pgs, lr=base_lr, betas=betas, weight_decay=adam_wd)
            except Exception as exc:
                if force_mode == "adamw8bit":
                    raise errors.CohortAbort(
                        f"This cohort requires AdamW8bit, but MpsAdamW8bit failed to initialize: {exc}"
                    ) from exc
                log.warning(f"[OPTIM] MpsAdamW8bit failed ({exc}); falling back to FP32 AdamW")
                o = None
        elif dev_type == "cpu":
            o = offload_adamw._ram_adamw(pgs, lr=base_lr, betas=betas, weight_decay=adam_wd)
        if o is None:
            o = torch.optim.AdamW(
                pgs, lr=base_lr, betas=betas, weight_decay=adam_wd,
                **({} if dev_type == "cuda" else {"foreach": False}),
            )
        opts.append(o)

    # Keep AdamW (lr_scale=1.0) ahead of NorMuon so ob.opts[0].param_groups[0]["lr"] == base_lr.
    ob = adamw._MultiOpt(opts + muon_opts)
    try:
        oe = engram_adam._EngramAdam(ep, lr=eng_lr)
    except Exception:
        oe = torch.optim.AdamW(ep, lr=eng_lr, weight_decay=0.0)
    return ob, oe
