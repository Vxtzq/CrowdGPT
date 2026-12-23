"""Contiguous chunked-K BMM + fused Metal CE/Z-loss head for Apple Silicon MPS (fp32).

On MPS, the vocabulary projection ``[M, D] @ [D, V]`` and its input gradient ``[M, V] @ [V, D]``
leave significant GEMM throughput on the table with 2D ``F.linear`` / sequential split-K loops,
while PyTorch's ``log_softmax`` + ``gather`` + ``scatter_add_`` add ~286 ms/step for Crowd-v1.7
(Main + MTP over ``V = 65,536``).

Reshaping the tied weight ``w`` as ``[S, KS, D]`` (``S = V // 4096``, ``KS = 4096``) lets
``torch.bmm`` run all three GEMMs (forward logits, ``dX`` reduced with ``.sum(0)``, and in-place
``baddbmm_`` ``dW``) contiguously at ~8.8–9.2 TFLOPS on M1 Max, while a single 256-thread
``float4`` online-softmax Metal kernel computes exact CE, Z-loss, and the in-place logit gradient
in one pass (~42 ms/step vs ~286 ms in PyTorch).

Measured on M1 Max (Crowd-v1.7 Main + MTP, ``bs=2, sl=4096, V=65536, D=1536, fp32``):
  - Full head (fwd + bwd): ~1,923 ms (unfused) / ~1,621 ms (PyTorch fused) -> ~1,170 ms.
  - Peak transient memory: ~0.48 GiB (vs ~6.0 GiB unfused).
  - Full 661M audit vs PyTorch chunked CE+Z+MTP: loss rel 0.0, CE rel ~1.1e-7, grad rel <= 1e-7.

Disable via ``CROWDGPT_BMM_HEAD_METAL=0`` to force the PyTorch head on MPS.
"""

import logging
import os

import torch

log = logging.getLogger("client")

_DEFAULT_KS = 4096

_BMM_HEAD_SRC = r"""
#include <metal_stdlib>
using namespace metal;

constant constexpr uint S = __S__u;
constant constexpr uint KS = __KS__u;
constant constexpr uint KS4 = KS / 4;
constant constexpr float LOG2E = 1.4426950408889634f;
constant constexpr float LN2   = 0.6931471805599453f;

inline void merge_online2(thread float& m2, thread float& s, float om2, float os) {
    float nm = max(m2, om2);
    if (nm == -INFINITY) {
        m2 = -INFINITY;
        s = 0.0f;
        return;
    }
    s = ((m2 == -INFINITY) ? 0.0f : s * exp2(m2 - nm))
      + ((om2 == -INFINITY) ? 0.0f : os * exp2(om2 - nm));
    m2 = nm;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void v17_bmm_ce_z_grad(
    device float* logits,          // [S, M, KS] in-place -> grad [S, M, KS]
    device const int* targets,     // [M] int32 (-100 = ignore)
    device float* ce_out,          // [M]
    device float* z_out,           // [M]
    device const float* params,    // [0]=z_weight, [1]=grad_scale, [2]=M_float, [3]=need_grad
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sm_max[8];
    threadgroup float sm_sum[8];

    uint M = uint(params[2]);
    bool need_grad = (params[3] > 0.5f);
    int tgt = targets[row];
    bool valid = (tgt >= 0 && uint(tgt) < S * KS);
    float z_w = params[0];
    float g_scale = params[1];
    uint s_stride = M * KS;

    if (!valid) {
        if (tid == 0) {
            ce_out[row] = 0.0f;
            z_out[row] = 0.0f;
        }
        if (need_grad) {
            for (uint s = 0; s < S; s++) {
                device float4* p4 = (device float4*)(logits + s * s_stride + row * KS);
                for (uint i = tid; i < KS4; i += 256) p4[i] = float4(0.0f);
            }
        }
        return;
    }

    float local_m2 = -INFINITY;
    float local_s = 0.0f;
    for (uint s = 0; s < S; s++) {
        device const float4* p4 = (device const float4*)(logits + s * s_stride + row * KS);
        if ((KS4 % 512u) == 0u) {
            for (uint i = tid; i < KS4; i += 512u) {
                float4 v0 = p4[i];
                float4 v1 = p4[i + 256u];
                float m8 = max(max(max(v0.x, v0.y), max(v0.z, v0.w)),
                               max(max(v1.x, v1.y), max(v1.z, v1.w))) * LOG2E;
                if (m8 > local_m2) {
                    local_s = (local_m2 == -INFINITY) ? 0.0f : (local_s * exp2(local_m2 - m8));
                    local_m2 = m8;
                }
                float neg_m = -local_m2;
                local_s += exp2(fma(v0.x, LOG2E, neg_m)) + exp2(fma(v0.y, LOG2E, neg_m))
                         + exp2(fma(v0.z, LOG2E, neg_m)) + exp2(fma(v0.w, LOG2E, neg_m))
                         + exp2(fma(v1.x, LOG2E, neg_m)) + exp2(fma(v1.y, LOG2E, neg_m))
                         + exp2(fma(v1.z, LOG2E, neg_m)) + exp2(fma(v1.w, LOG2E, neg_m));
            }
        } else {
            for (uint i = tid; i < KS4; i += 256u) {
                float4 v = p4[i];
                float m4 = max(max(v.x, v.y), max(v.z, v.w)) * LOG2E;
                if (m4 > local_m2) {
                    local_s = (local_m2 == -INFINITY) ? 0.0f : (local_s * exp2(local_m2 - m4));
                    local_m2 = m4;
                }
                float neg_m = -local_m2;
                local_s += exp2(fma(v.x, LOG2E, neg_m)) + exp2(fma(v.y, LOG2E, neg_m))
                         + exp2(fma(v.z, LOG2E, neg_m)) + exp2(fma(v.w, LOG2E, neg_m));
            }
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float om = simd_shuffle_down(local_m2, off);
        float os = simd_shuffle_down(local_s, off);
        merge_online2(local_m2, local_s, om, os);
    }
    uint sg = tid / 32;
    uint lane = tid % 32;
    if (lane == 0) {
        sm_max[sg] = local_m2;
        sm_sum[sg] = local_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m = (lane < 8) ? sm_max[lane] : -INFINITY;
        float s = (lane < 8) ? sm_sum[lane] : 0.0f;
        for (ushort off = 4; off > 0; off >>= 1) {
            float om = simd_shuffle_down(m, off);
            float os = simd_shuffle_down(s, off);
            merge_online2(m, s, om, os);
        }
        if (lane == 0) {
            float lse2 = m + log2(s);
            float lse = lse2 * LN2;
            sm_max[0] = lse2;
            sm_sum[0] = lse;
            uint ts = uint(tgt) / KS;
            uint tk = uint(tgt) % KS;
            float s_tgt = logits[ts * s_stride + row * KS + tk];
            ce_out[row] = lse - s_tgt;
            z_out[row] = lse * lse;
        }
    }
    if (!need_grad) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float neg_lse2 = -sm_max[0];
    float mult = (1.0f + 2.0f * z_w * sm_sum[0]) * g_scale;

    for (uint s = 0; s < S; s++) {
        device float4* p4 = (device float4*)(logits + s * s_stride + row * KS);
        if ((KS4 % 512u) == 0u) {
            for (uint i = tid; i < KS4; i += 512u) {
                float4 v0 = p4[i];
                float4 v1 = p4[i + 256u];
                p4[i]        = exp2(fma(v0, LOG2E, neg_lse2)) * mult;
                p4[i + 256u] = exp2(fma(v1, LOG2E, neg_lse2)) * mult;
            }
        } else {
            for (uint i = tid; i < KS4; i += 256u) {
                p4[i] = exp2(fma(p4[i], LOG2E, neg_lse2)) * mult;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        uint ts = uint(tgt) / KS;
        uint tk = uint(tgt) % KS;
        logits[ts * s_stride + row * KS + tk] -= g_scale;
    }
}
"""

_BMM_HEAD_LIBS = {}
_VOCAB_HEAD_METAL_OK = bool(hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader"))


def _get_bmm_head_lib(s_chunks, ks):
    key = (int(s_chunks), int(ks))
    lib = _BMM_HEAD_LIBS.get(key)
    if lib is None:
        src = _BMM_HEAD_SRC.replace("__S__", str(int(s_chunks))).replace("__KS__", str(int(ks)))
        lib = _BMM_HEAD_LIBS[key] = torch.mps.compile_shader(src)
    return lib


def can_use(h, w, *, ks=_DEFAULT_KS):
    """True when the contiguous-BMM + Metal CE/Z head covers ``(h, w)``."""
    if not _VOCAB_HEAD_METAL_OK:
        return False
    if os.environ.get("CROWDGPT_BMM_HEAD_METAL", "1").strip().lower() in ("0", "false", "no"):
        return False
    ks = int(ks)
    return (
        h.device.type == "mps"
        and w.device == h.device
        and h.dtype == torch.float32
        and w.dtype == torch.float32
        and w.ndim == 2
        and ks >= 4
        and ks % 4 == 0
        and w.shape[0] >= ks
        and w.shape[0] % ks == 0
    )


def _bmm_metal_ce_z_pass(
    h, w, y, z_weight, chunk_tokens, need_h, need_w, *, loss_scale=1.0, gw_acc=None, ks=_DEFAULT_KS
):
    h_flat = h.reshape(-1, h.shape[-1]).contiguous()
    w_c = w.contiguous()
    t_flat = y.reshape(-1)
    n_tok, D = h_flat.shape
    V = w_c.shape[0]
    KS = int(ks)
    S = V // KS
    lib = _get_bmm_head_lib(S, KS)
    w3 = w_c.view(S, KS, D)
    w3_t = w3.transpose(-1, -2)

    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)
    grad_scale = float(loss_scale) / denom
    z_t = torch.tensor(float(z_weight), dtype=torch.float32, device=h.device)
    ng_t = torch.tensor(1.0 if (need_h or need_w) else 0.0, dtype=torch.float32, device=h.device)
    t_i32 = t_flat.to(torch.int32).contiguous()

    ce_sum = torch.zeros((), dtype=torch.float32, device=h.device)
    z_sum = torch.zeros((), dtype=torch.float32, device=h.device) if z_weight > 0.0 else None
    gh = torch.empty_like(h_flat) if need_h else None
    gw = gw_acc if (gw_acc is not None) else (torch.zeros_like(w_c) if need_w else None)
    gw3 = gw.view(S, KS, D) if gw is not None else None
    step = max(32, int(chunk_tokens))

    for start in range(0, n_tok, step):
        end = min(start + step, n_tok)
        M = end - start
        x2 = h_flat[start:end]
        x3 = x2.unsqueeze(0).expand(S, M, D)
        logits3 = torch.bmm(x3, w3_t)
        ce_b = torch.empty((M,), dtype=torch.float32, device=h.device)
        z_b = torch.empty((M,), dtype=torch.float32, device=h.device)
        params = torch.stack((z_t, grad_scale, torch.tensor(float(M), dtype=torch.float32, device=h.device), ng_t))
        lib.v17_bmm_ce_z_grad(logits3, t_i32[start:end], ce_b, z_b, params, threads=M * 256, group_size=256)
        ce_sum = ce_sum + ce_b.sum()
        if z_weight > 0.0:
            z_sum = z_sum + z_b.sum()
        if need_h:
            gh[start:end] = torch.bmm(logits3, w3).sum(0)
        if need_w:
            gw3.baddbmm_(logits3.transpose(-1, -2), x3)
        del logits3, ce_b, z_b

    ce = torch.where(valid_count > 0, ce_sum / denom, torch.zeros_like(ce_sum)).detach()
    if z_weight > 0.0:
        loss = torch.where(valid_count > 0, (ce_sum + z_weight * z_sum) / denom, torch.zeros_like(ce_sum))
    else:
        loss = ce.clone()
    return loss, ce, (gh.reshape_as(h) if gh is not None else None), gw


class _BmmMetalV17HeadBoth(torch.autograd.Function):
    """Single-pass MPS BMM+Metal head (Main CE + Z-loss + optional MTP CE) sharing one weight grad."""

    @staticmethod
    def forward(ctx, xe, mtp_h, w, y_main, y_mtp, z_weight, mtp_weight, chunk_tokens, ks):
        need_xe = ctx.needs_input_grad[0]
        need_mtp = (mtp_h is not None) and ctx.needs_input_grad[1]
        need_w = ctx.needs_input_grad[2]
        lo_m, ce_m, g_xe, gw = _bmm_metal_ce_z_pass(
            xe,
            w,
            y_main,
            z_weight,
            chunk_tokens,
            need_xe,
            need_w,
            loss_scale=1.0,
            gw_acc=None,
            ks=ks,
        )
        g_mtp = None
        lo = lo_m
        if mtp_h is not None and mtp_weight > 0.0:
            lo_p, _, g_mtp, gw = _bmm_metal_ce_z_pass(
                mtp_h,
                w,
                y_mtp,
                0.0,
                chunk_tokens,
                need_mtp,
                need_w,
                loss_scale=mtp_weight,
                gw_acc=gw,
                ks=ks,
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
        return g_xe, g_mtp, gw, None, None, None, None, None, None


def fused_v17_head_loss(
    xe, mtp_h, w, y_main, y_mtp, *, z_weight=0.0, mtp_weight=0.0, chunk_tokens=1024, ks=_DEFAULT_KS
):
    """Single-pass MPS BMM+Metal v1.7 head loss; computes exact gradients in forward when autograd is on."""
    use_mtp = mtp_h is not None and mtp_weight > 0.0
    need_grad = torch.is_grad_enabled() and (xe.requires_grad or w.requires_grad or (use_mtp and mtp_h.requires_grad))
    if need_grad:
        return _BmmMetalV17HeadBoth.apply(
            xe,
            mtp_h if use_mtp else None,
            w,
            y_main,
            y_mtp if use_mtp else None,
            float(z_weight),
            float(mtp_weight if use_mtp else 0.0),
            int(chunk_tokens),
            int(ks),
        )
    lo, ce, _, _ = _bmm_metal_ce_z_pass(xe, w, y_main, float(z_weight), int(chunk_tokens), False, False, ks=int(ks))
    if use_mtp:
        lo_p, _, _, _ = _bmm_metal_ce_z_pass(mtp_h, w, y_mtp, 0.0, int(chunk_tokens), False, False, ks=int(ks))
        lo = lo + float(mtp_weight) * lo_p
    return lo, ce
