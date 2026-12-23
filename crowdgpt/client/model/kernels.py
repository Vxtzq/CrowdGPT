"""The attention kernels: SDPA, expanded, chunked, host, tiled."""

import logging
import math
import os
import struct

import torch
import torch.nn.functional as F

from crowdgpt.client.core import config
from crowdgpt.client.device import accel
from crowdgpt.client.model.mlx_metal_source import _MLX_ATTN, _MLX_COMMON, _MLX_GEMM, _MLX_VJP

log = logging.getLogger("client")


def _sdpa_supports_gqa():
    """torch>=2.5 exposes enable_gqa on SDPA; older builds reject the kwarg."""
    try:
        return "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")
    except Exception:
        return False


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
#   sdpa | sdpa_expanded | chunked | sdpa_chunkbwd | flash_metal | mlx_metal   force one kernel (checked, then auto order)
# ---------------------------------------------------------------------------


def _expand_kv_heads(t, nh):
    """[B, nkv, T, D] -> [B, nh, T, D] by repeating each KV head nh/nkv times."""
    B, nkv, T, D = t.shape
    if nkv == nh:
        return t
    return t.unsqueeze(2).expand(B, nkv, nh // nkv, T, D).reshape(B, nh, T, D)


def _sdpa_fuses_gqa(device_type, dtype):
    """False where SDPA has no fused kernel for grouped KV heads.

    On NVIDIA CUDA, enable_gqa only reaches the flash kernel, which has no FP32 path, so
    FP32 falls back to the math kernel and stores the full T x T matrix per head: over
    4 GiB for one 4,096-token row of Crowd-v1.7, against under 200 MiB with expanded heads.
    ROCm is left as it is until it is measured.
    """
    return not (device_type == "cuda" and dtype == torch.float32 and not getattr(torch.version, "hip", None))


def _attn_sdpa(q, k, v):
    # SDPA can broadcast grouped KV heads, so keep K/V unexpanded on torch>=2.5
    # wherever a fused kernel takes them.
    if _SDPA_GQA and k.size(1) != q.size(1) and _sdpa_fuses_gqa(q.device.type, q.dtype):
        if getattr(torch.version, "hip", None) and q.device.type == "cuda":
            # ROCm flash-attention backward returns contiguous dQ/dK/dV while PyTorch's meta
            # kernel expects the input strides, tripping Inductor's assert_size_stride guard.
            if not q.is_contiguous():
                q = q.contiguous()
            if not k.is_contiguous():
                k = k.contiguous()
            if not v.is_contiguous():
                v = v.contiguous()
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    nh = q.size(1)
    return F.scaled_dot_product_attention(q, _expand_kv_heads(k, nh), _expand_kv_heads(v, nh), is_causal=True)


def _attn_sdpa_expanded(q, k, v):
    nh = q.size(1)
    return F.scaled_dot_product_attention(q, _expand_kv_heads(k, nh), _expand_kv_heads(v, nh), is_causal=True)


_ATTN_BWD_CHUNK = 512  # query rows per backward step; 256: 79 ms, 512: 56, 1024: 61 (M1 Max)
_ATTN_BWD_CHUNK_CUDA = 256  # NVIDIA fp32, 1 x 4096: 256: 47.6 ms and 280 MiB, 512: 48.8 ms and 526 MiB


class _SdpaChunkedBackward(torch.autograd.Function):
    """SDPA's causal forward with a backward that recomputes the probabilities per query chunk.

    MPS, M1 Max, bs 2, seq 2048, 16/4 heads, hd 96: SDPA's forward is 7 ms but its
    backward 77 ms, and it keeps ~800 MiB per block for that backward. This keeps q, k,
    v and the output (294 MiB per compiled block) and recomputes each chunk's
    probabilities against only the keys it can see, skipping the masked half: 56 ms
    forward+backward. Grouped KV heads are folded into the row axis instead of copied.

    NVIDIA FP32, one 4,096-token row, 16/4 heads of 96: SDPA's memory-efficient kernel took
    9.8 ms forward and 158 ms backward on the card this was measured on, 9.5 + 48 ms with this one.
    """

    @staticmethod
    def forward(ctx, q, k, v, cs):
        # Grouped heads where SDPA has a fused kernel for them, expanded elsewhere: with
        # enable_gqa, NVIDIA FP32 runs the math kernel and stores T x T scores per head.
        o = _attn_sdpa(q, k, v)
        ctx.save_for_backward(q, k, v, o)
        ctx.cs = cs
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o = ctx.saved_tensors
        cs = ctx.cs
        B, H, T, D = q.shape
        KV = k.size(1)
        R = H // KV
        scale = 1.0 / math.sqrt(D)
        qg = q.reshape(B, KV, R, T, D)
        dog = do.reshape(B, KV, R, T, D)
        delta = (do * o).sum(-1, keepdim=True).reshape(B, KV, R, T, 1)
        dq = torch.empty_like(qg)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        for i in range(0, T, cs):
            e = min(i + cs, T)
            n = e - i
            qs = qg[:, :, :, i:e].reshape(B, KV, R * n, D)
            dos = dog[:, :, :, i:e].reshape(B, KV, R * n, D)
            ke, ve = k[:, :, :e], v[:, :, :e]
            s = (qs @ ke.transpose(-2, -1)).mul_(scale).view(B, KV, R, n, e)
            s.masked_fill_(~torch.ones(n, e, dtype=torch.bool, device=q.device).tril(i), float("-inf"))
            p = torch.softmax(s, -1).view(B, KV, R * n, e)
            dv[:, :, :e] += p.transpose(-2, -1) @ dos
            ds = dos @ ve.transpose(-2, -1)  # dP, then dS in place
            ds.sub_(delta[:, :, :, i:e].reshape(B, KV, R * n, 1)).mul_(p).mul_(scale)
            dq[:, :, :, i:e] = (ds @ ke).view(B, KV, R, n, D)
            dk[:, :, :e] += ds.transpose(-2, -1) @ qs
        return dq.view_as(q), dk, dv, None


def _attn_sdpa_chunkbwd(q, k, v, cs=None):
    return _SdpaChunkedBackward.apply(
        q, k, v, cs or (_ATTN_BWD_CHUNK_CUDA if q.device.type == "cuda" else _ATTN_BWD_CHUNK)
    )


# ---------------------------------------------------------------------------
# flash_metal: fused causal attention in Metal for MPS (fp32, head dim 96).
#
# Forward: per 32 queries, online softmax over 16-key blocks; saves the row
# log-sum-exp. Backward (FlashAttention-2 split, nothing T x T, no partials):
#   fm_dq    query-outer: recompute P from the log-sum-exp, dQ += dS K
#   fm_dkdv  key-outer, one query head per threadgroup; dK, dV summed over each
#            KV head's query heads afterwards
# M1 Max, bs 2, seq 2048, 16/4 heads: fwd 9.8 + dq 10.1 + dkdv 19.4 ms, about
# 40 ms fwd+bwd vs 58 for sdpa_chunkbwd and 85 for SDPA. Compiled, sdpa_chunkbwd's
# PyTorch backward is fused by inductor (44 ms) while this stays 40, so end to end
# it is +2-4% (1168 -> 1211 tok/s; 933 -> 952 at the 12 GB plan): opt-in for now,
# via CROWDGPT_ATTN=flash_metal, or CROWDGPT_ATTN=fastest when it wins the timing.
#
# The register file is the constraint: about 36 live 8x8 fp32 matrices per
# thread fit; more spill and run up to 9x slower. Hence K/V live in threadgroup
# memory in fm_dkdv, and every shape and stride is a compile-time constant (one
# library per layout, cached). Started from crowd_flash (mps/flash-attention-rope).
# ---------------------------------------------------------------------------

_FM_COMMON = r"""
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr uint D = 96, DP = 100, BQ = 32, BK = 16, NTHREADS = 128, BKV = 32;
constant constexpr uint T = %(T)du, H = %(H)du, KVH = %(KVH)du, R = H / KVH;
constant constexpr uint QSB = %(qsb)du, QSH = %(qsh)du, QST = %(qst)du;
constant constexpr uint KSB = %(ksb)du, KSH = %(ksh)du, KST = %(kst)du;
constant constexpr uint VSB = %(vsb)du, VSH = %(vsh)du, VST = %(vst)du;
constant constexpr uint GSB = %(gsb)du, GSH = %(gsh)du, GST = %(gst)du;
constant constexpr float SCALE = 0.10206207261596575f;   // 1 / sqrt(96)
typedef simdgroup_matrix<float, 8, 8> M8;
// Lane -> (row fr, columns fc and fc + 1) of an 8x8 simdgroup matrix's thread_elements().
#define FM_FRAG ushort qid = lane / 4, fr = (qid & 4) + (lane / 2) %% 4, fc = (qid & 2) * 2 + (lane %% 2) * 2;
"""

_FM_FWD = r"""
[[max_total_threads_per_threadgroup(128)]]
kernel void fm_fwd(device const float* q, device const float* k, device const float* v,
                   device float* o, device float* lse,
                   uint tg [[threadgroup_position_in_grid]], uint ltid [[thread_position_in_threadgroup]]) {
    threadgroup float Ks[BK][DP];
    threadgroup float Vs[BK][DP];
    const uint nqb = T / BQ;
    uint bh = tg / nqb, qb = tg % nqb, b = bh / H, h = bh % H, kvh = h / R;
    uint sg = ltid / 32, lane = ltid % 32, r0 = qb * BQ + sg * 8;
    FM_FRAG
    uint qi = r0 + fr;
    M8 Qt[D / 8], Ot[D / 8];
    for (uint d = 0; d < D / 8; d++) { simdgroup_load(Qt[d], q + b * QSB + h * QSH + r0 * QST + d * 8, QST); Ot[d] = M8(0); }
    float mrow = -INFINITY, lrow = 0;
    for (uint j0 = 0; j0 < qb * BQ + BQ; j0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < BK * D / 4; idx += NTHREADS) {
            uint r = idx / (D / 4), c4 = idx % (D / 4);
            ((threadgroup float4*)&Ks[r][c4 * 4])[0] = ((const device float4*)(k + b * KSB + kvh * KSH + (j0 + r) * KST))[c4];
            ((threadgroup float4*)&Vs[r][c4 * 4])[0] = ((const device float4*)(v + b * VSB + kvh * VSH + (j0 + r) * VST))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j0 > r0 + 7) continue;                   // the whole block is in this simdgroup's future
        M8 S0(0), S1(0);
        for (uint d = 0; d < D / 8; d++) {
            M8 K0; simdgroup_load(K0, &Ks[0][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qt[d], K0, S0);
            M8 K1; simdgroup_load(K1, &Ks[8][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S1, Qt[d], K1, S1);
        }
        thread auto& e0 = S0.thread_elements();
        thread auto& e1 = S1.thread_elements();
        float a0 = (j0 + fc     <= qi) ? e0[0] * SCALE : -INFINITY;
        float a1 = (j0 + fc + 1 <= qi) ? e0[1] * SCALE : -INFINITY;
        float c0 = (j0 + 8 + fc     <= qi) ? e1[0] * SCALE : -INFINITY;
        float c1 = (j0 + 8 + fc + 1 <= qi) ? e1[1] * SCALE : -INFINITY;
        float mx = max(max(a0, a1), max(c0, c1));
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 8));
        float mnew = max(mrow, mx), alpha = exp(mrow - mnew);
        a0 = exp(a0 - mnew); a1 = exp(a1 - mnew); c0 = exp(c0 - mnew); c1 = exp(c1 - mnew);
        float sm = a0 + a1 + c0 + c1; sm += simd_shuffle_xor(sm, 1); sm += simd_shuffle_xor(sm, 8);
        lrow = lrow * alpha + sm; mrow = mnew;
        e0[0] = a0; e0[1] = a1; e1[0] = c0; e1[1] = c1;
        for (uint d = 0; d < D / 8; d++) {
            thread auto& oe = Ot[d].thread_elements(); oe[0] *= alpha; oe[1] *= alpha;
            M8 V0; simdgroup_load(V0, &Vs[0][d * 8], DP);
            simdgroup_multiply_accumulate(Ot[d], S0, V0, Ot[d]);
            M8 V1; simdgroup_load(V1, &Vs[8][d * 8], DP);
            simdgroup_multiply_accumulate(Ot[d], S1, V1, Ot[d]);
        }
    }
    float inv = 1.0f / lrow;
    for (uint d = 0; d < D / 8; d++) {
        thread auto& oe = Ot[d].thread_elements(); oe[0] *= inv; oe[1] *= inv;
        simdgroup_store(Ot[d], o + ((b * T + r0) * H + h) * D + d * 8, H * D);   // [B, T, H, D]
    }
    if (fc == 0) lse[(b * H + h) * T + qi] = mrow + log(lrow);
}
"""

_FM_BWD = r"""
[[max_total_threads_per_threadgroup(128)]]
kernel void fm_dq(device const float* q, device const float* k, device const float* v,
                  device const float* dO, device const float* lse, device const float* delta, device float* dq,
                  uint tg [[threadgroup_position_in_grid]], uint ltid [[thread_position_in_threadgroup]]) {
    threadgroup float Ks[BK][DP];
    threadgroup float Vs[BK][DP];
    const uint nqb = T / BQ;
    uint bh = tg / nqb, qb = tg % nqb, b = bh / H, h = bh % H, kvh = h / R;
    uint sg = ltid / 32, lane = ltid % 32, r0 = qb * BQ + sg * 8;
    FM_FRAG
    float L = lse[(b * H + h) * T + r0 + fr], Dl = delta[(b * H + h) * T + r0 + fr];
    M8 Qt[D / 8], dOt[D / 8];
    for (uint d = 0; d < D / 8; d++) {
        simdgroup_load(Qt[d], q + b * QSB + h * QSH + r0 * QST + d * 8, QST);
        simdgroup_load(dOt[d], dO + b * GSB + h * GSH + r0 * GST + d * 8, GST);
    }
    M8 dQ[D / 8];
    for (uint d = 0; d < D / 8; d++) dQ[d] = M8(0);
    for (uint j0 = 0; j0 < qb * BQ + BQ; j0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < BK * D / 4; idx += NTHREADS) {
            uint r = idx / (D / 4), c4 = idx % (D / 4);
            ((threadgroup float4*)&Ks[r][c4 * 4])[0] = ((const device float4*)(k + b * KSB + kvh * KSH + (j0 + r) * KST))[c4];
            ((threadgroup float4*)&Vs[r][c4 * 4])[0] = ((const device float4*)(v + b * VSB + kvh * VSH + (j0 + r) * VST))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kt = 0; kt < BK / 8; kt++) {
            uint jb = j0 + kt * 8;
            if (jb > r0 + 7) break;
            M8 S(0);
            for (uint d = 0; d < D / 8; d++) {
                M8 Kt; simdgroup_load(Kt, &Ks[kt * 8][d * 8], DP, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S, Qt[d], Kt, S);
            }
            M8 dP(0);
            for (uint d = 0; d < D / 8; d++) {
                M8 Vt; simdgroup_load(Vt, &Vs[kt * 8][d * 8], DP, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(dP, dOt[d], Vt, dP);
            }
            thread auto& e = S.thread_elements();
            thread auto& g = dP.thread_elements();
            float p0 = (jb + fc     <= r0 + fr) ? exp(e[0] * SCALE - L) : 0.0f;
            float p1 = (jb + fc + 1 <= r0 + fr) ? exp(e[1] * SCALE - L) : 0.0f;
            e[0] = p0 * (g[0] - Dl) * SCALE; e[1] = p1 * (g[1] - Dl) * SCALE;   // S now holds dS
            for (uint d = 0; d < D / 8; d++) {
                M8 Kd; simdgroup_load(Kd, &Ks[kt * 8][d * 8], DP);
                simdgroup_multiply_accumulate(dQ[d], S, Kd, dQ[d]);
            }
        }
    }
    for (uint d = 0; d < D / 8; d++) simdgroup_store(dQ[d], dq + ((b * T + r0) * H + h) * D + d * 8, H * D);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void fm_dkdv(device const float* q, device const float* k, device const float* v,
                    device const float* dO, device const float* lse, device const float* delta,
                    device float* dk, device float* dv,
                    uint tg [[threadgroup_position_in_grid]], uint ltid [[thread_position_in_threadgroup]]) {
    threadgroup float Ks[BKV][DP];
    threadgroup float Vs[BKV][DP];
    threadgroup float Qs[8][DP];
    threadgroup float Gs[8][DP];
    threadgroup float Ls[8], Dls[8];
    const uint nkb = T / BKV;
    uint bh = tg / nkb, kb = tg % nkb, b = bh / H, h = bh % H, kvh = h / R;
    uint sg = ltid / 32, lane = ltid % 32, j0 = kb * BKV, js = j0 + sg * 8;
    FM_FRAG
    for (uint idx = ltid; idx < BKV * D / 4; idx += NTHREADS) {
        uint r = idx / (D / 4), c4 = idx % (D / 4);
        ((threadgroup float4*)&Ks[r][c4 * 4])[0] = ((const device float4*)(k + b * KSB + kvh * KSH + (j0 + r) * KST))[c4];
        ((threadgroup float4*)&Vs[r][c4 * 4])[0] = ((const device float4*)(v + b * VSB + kvh * VSH + (j0 + r) * VST))[c4];
    }
    M8 dK[D / 8], dV[D / 8];
    for (uint d = 0; d < D / 8; d++) { dK[d] = M8(0); dV[d] = M8(0); }
    for (uint i0 = j0; i0 < T; i0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < 8 * D / 4; idx += NTHREADS) {
            uint r = idx / (D / 4), c4 = idx % (D / 4);
            ((threadgroup float4*)&Qs[r][c4 * 4])[0] = ((const device float4*)(q + b * QSB + h * QSH + (i0 + r) * QST))[c4];
            ((threadgroup float4*)&Gs[r][c4 * 4])[0] = ((const device float4*)(dO + b * GSB + h * GSH + (i0 + r) * GST))[c4];
        }
        if (ltid < 8) { Ls[ltid] = lse[(b * H + h) * T + i0 + ltid]; Dls[ltid] = delta[(b * H + h) * T + i0 + ltid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i0 + 7 < js) continue;                   // every query of the block precedes every key
        M8 S(0), dP(0);                              // [keys x queries]
        for (uint d = 0; d < D / 8; d++) {
            M8 K8; simdgroup_load(K8, &Ks[sg * 8][d * 8], DP);
            M8 QT; simdgroup_load(QT, &Qs[0][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S, K8, QT, S);
        }
        for (uint d = 0; d < D / 8; d++) {
            M8 V8; simdgroup_load(V8, &Vs[sg * 8][d * 8], DP);
            M8 GT; simdgroup_load(GT, &Gs[0][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(dP, V8, GT, dP);
        }
        thread auto& e = S.thread_elements();
        thread auto& g = dP.thread_elements();
        uint kj = js + fr;
        float p0 = (kj <= i0 + fc)     ? exp(e[0] * SCALE - Ls[fc])     : 0.0f;
        float p1 = (kj <= i0 + fc + 1) ? exp(e[1] * SCALE - Ls[fc + 1]) : 0.0f;
        e[0] = p0; e[1] = p1;                                                    // S now holds P^T
        g[0] = p0 * (g[0] - Dls[fc]) * SCALE; g[1] = p1 * (g[1] - Dls[fc + 1]) * SCALE;   // dP now dS^T
        for (uint d = 0; d < D / 8; d++) {
            M8 G; simdgroup_load(G, &Gs[0][d * 8], DP);
            simdgroup_multiply_accumulate(dV[d], S, G, dV[d]);
        }
        for (uint d = 0; d < D / 8; d++) {
            M8 Q; simdgroup_load(Q, &Qs[0][d * 8], DP);
            simdgroup_multiply_accumulate(dK[d], dP, Q, dK[d]);
        }
    }
    for (uint d = 0; d < D / 8; d++) {                // per query head: [B, H, T, D]
        simdgroup_store(dK[d], dk + ((b * H + h) * T + js) * D + d * 8, D);
        simdgroup_store(dV[d], dv + ((b * H + h) * T + js) * D + d * 8, D);
    }
}
"""

_FM_LIBS = {}


def _fm_ready(t):
    """A [B, H, T, 96] view the kernels can read: unit last stride, 16-byte-aligned rows."""
    if t.stride(-1) == 1 and t.storage_offset() % 4 == 0 and all(s % 4 == 0 for s in t.stride()[:3]):
        return t
    return t.contiguous()


def _fm_library(q, k, v, g=None):
    key = (
        q.shape[1],
        k.shape[1],
        q.shape[2],
        q.stride()[:3],
        k.stride()[:3],
        v.stride()[:3],
        None if g is None else g.stride()[:3],
    )
    lib = _FM_LIBS.get(key)
    if lib is None:
        gs = (0, 0, 0) if g is None else g.stride()[:3]
        p = dict(
            T=q.shape[2],
            H=q.shape[1],
            KVH=k.shape[1],
            qsb=q.stride(0),
            qsh=q.stride(1),
            qst=q.stride(2),
            ksb=k.stride(0),
            ksh=k.stride(1),
            kst=k.stride(2),
            vsb=v.stride(0),
            vsh=v.stride(1),
            vst=v.stride(2),
            gsb=gs[0],
            gsh=gs[1],
            gst=gs[2],
        )
        lib = _FM_LIBS[key] = torch.mps.compile_shader(_FM_COMMON % p + (_FM_FWD if g is None else _FM_BWD))
    return lib


def _fm_forward(q, k, v):
    """(o in [B, T, H, D] memory, lse [B, H, T]) for [B, H, T, D] q and [B, KVH, T, D] k, v."""
    q, k, v = _fm_ready(q), _fm_ready(k), _fm_ready(v)
    B, H, T, D = q.shape
    o = q.new_empty(B, T, H, D)
    lse = q.new_empty(B, H, T)
    _fm_library(q, k, v).fm_fwd(q, k, v, o, lse, threads=B * H * (T // 32) * 128, group_size=128)
    return o, lse


def _fm_backward(q, k, v, o, lse, do):
    """dq in [B, T, H, D] memory, dk and dv as [B, KVH, T, D]; o and do are [B, T, H, D]."""
    q, k, v = _fm_ready(q), _fm_ready(k), _fm_ready(v)
    B, H, T, D = q.shape
    KVH = k.shape[1]
    g = _fm_ready(do.transpose(1, 2))
    delta = (do * o).sum(-1).transpose(1, 2).contiguous()  # rowsum(dO * O): [B, H, T]
    dq = q.new_empty(B, T, H, D)
    dkh = q.new_empty(B, H, T, D)
    dvh = q.new_empty(B, H, T, D)
    lib = _fm_library(q, k, v, g)
    lib.fm_dq(q, k, v, g, lse, delta, dq, threads=B * H * (T // 32) * 128, group_size=128)
    lib.fm_dkdv(q, k, v, g, lse, delta, dkh, dvh, threads=B * H * (T // 32) * 128, group_size=128)
    if H == KVH:
        return dq, dkh, dvh
    return dq, dkh.view(B, KVH, H // KVH, T, D).sum(2), dvh.view(B, KVH, H // KVH, T, D).sum(2)


def _fm_register_ops():
    """Expose the kernels as custom ops: opaque to torch.compile, so compiled blocks keep one graph."""
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "flash_metal_fwd"):
        return True  # registered by another import of this file (the bench loads it under its own name)
    lib = torch.library

    @lib.custom_op("crowdgpt::flash_metal_fwd", mutates_args=())
    def _fwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _fm_forward(q, k, v)

    @_fwd_op.register_fake
    def _(q, k, v):
        B, H, T, D = q.shape
        return q.new_empty(B, T, H, D), q.new_empty(B, H, T)

    @lib.custom_op("crowdgpt::flash_metal_bwd", mutates_args=())
    def _bwd_op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, do: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _fm_backward(q, k, v, o, lse, do)

    @_bwd_op.register_fake
    def _(q, k, v, o, lse, do):
        B, H, T, D = q.shape
        return q.new_empty(B, T, H, D), k.new_empty(k.shape), v.new_empty(v.shape)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)

    def _backward(ctx, do, _dlse):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.crowdgpt.flash_metal_bwd(q, k, v, o, lse, do.contiguous())
        return dq.transpose(1, 2), dk, dv

    _fwd_op.register_autograd(_backward, setup_context=_setup)
    return True


try:
    _FLASH_METAL_OK = (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and hasattr(torch.library, "custom_op")
        and _fm_register_ops()
    )
except Exception as _fm_exc:  # pragma: no cover - old torch or a registration clash: SDPA paths only
    log.debug(f"flash_metal unavailable: {_fm_exc}")
    _FLASH_METAL_OK = False


def _attn_flash_metal(q, k, v):
    """Fused Metal attention on MPS; any shape it does not cover takes the chunked-backward SDPA."""
    if (
        _FLASH_METAL_OK
        and q.device.type == "mps"
        and q.dtype == torch.float32
        and k.dtype == torch.float32
        and v.dtype == torch.float32
        and q.size(-1) == 96
        and q.size(2) >= 32
        and q.size(2) % 32 == 0
        and q.size(1) % k.size(1) == 0
        and k.shape[2:] == q.shape[2:]
        and v.shape == k.shape
    ):
        o, _ = torch.ops.crowdgpt.flash_metal_fwd(q, k, v)
        return o.transpose(1, 2)
    return _attn_sdpa_chunkbwd(q, k, v) if _SDPA_GQA else _attn_sdpa(q, k, v)


# ---------------------------------------------------------------------------
# mlx_metal: MLX's Metal attention kernels for MPS (fp32), vendored from ml-explore/mlx (MIT, Apple).
# Forward: MLX's steel attention kernel (32-query blocks over 4 simdgroups, 32-key tiles), saving the row
# log-sum-exp. Backward: MLX's blocked backward (sdpa_vjp_blocked): for each 512 x 512 block pair on or
# below the diagonal, S = Q K^T and dP = dO V^T as steel GEMMs, one kernel for P = exp(S*scale - lse) and
# dS = P (dP - delta) scale, then dQ = dS K, dK = dS^T Q, dV = P^T dO as steel GEMMs, and reduce kernels
# that accumulate them and sum dK/dV over the query heads sharing a KV head (no copied KV heads).
# M1 Max, bs 2, seq 2048, 16/4 heads, hd 96: ~26 ms forward+backward vs ~40 for flash_metal (its backward
# recomputes QK^T in both kernels and runs dK/dV once per query head); +10.8% tok/s end to end.
# Scratch: three [B*H, 512, 512] fp32 tiles during the backward (~96 MiB at that shape).
# Sources are compiled per shape with torch.mps.compile_shader (function constants and kernel parameters
# baked in). Default on MPS ahead of flash_metal when the head dim has an MLX tile; the setup check verifies
# it first, and any shape it does not cover takes flash_metal. Regenerate the sources with
# scripts/gen_mlx_metal.py (the sources live in mlx_metal_source.py).
# ---------------------------------------------------------------------------

_MX_TILE = {64: 32, 72: 32, 80: 32, 96: 32, 128: 16}  # head dim -> keys per forward tile (MLX's instantiations)
_MX_BLOCK = 512  # backward block rows; fastest of 256..2048 on M1 Max
_MX_G = (64, 64, 16, 2, 2)  # GEMM tiles bm, bn, bk, wm, wn: MLX's fp32 pick on M1/M2 Max
# Head-dim-wide outputs (the backward's dQ, dK, dV) at a width 64 does not divide, e.g. 96: a 64-wide tile wastes half
# of its second tile. 32 divides it. M1 Max, prod shape: backward 19.7 -> 16.7 ms (T=2048), 69.1 -> 59.0 ms (T=4096).
_MX_G_NARROW = (64, 32, 16, 2, 2)


def _mx_gemm_tiles(n):
    """Steel GEMM tiles for an output n columns wide."""
    return _MX_G_NARROW if n % _MX_G[1] and not n % _MX_G_NARROW[1] else _MX_G


_MX_LIBS = {}


def _mx_tf(x):
    return "true" if x else "false"


def _mx_forward(q, k, v):
    """q [B,H,T,D], k/v [B,KVH,T,D] (unit last stride) -> o [B,T,H,D] memory, lse [B,H,T] (natural log)."""
    q, k, v = _fm_ready(q), _fm_ready(k), _fm_ready(v)
    B, H, T, D = q.shape
    KVH = k.shape[1]
    BK = _MX_TILE[D]
    key = ("attn", B, H, KVH, T, D, q.stride()[:3], k.stride()[:3], v.stride()[:3])
    lib = _MX_LIBS.get(key)
    if lib is None:
        s3 = lambda t: "{%d, %d, %d}" % tuple(t)
        pre = (
            "constant constexpr mlx::steel::AttnParams MLXA_PARAMS = {%d, %d, %d, %d, %d, %d, %.17gf, %d, %d, %d, %d, 0, 0, 0, %s, %s, %s, %s};"
            % (
                B,
                H,
                D,
                T,
                T,
                H // KVH,
                1 / math.sqrt(D),
                T // 32,
                T // BK,
                T // 32,
                T // BK,
                s3(q.stride()[:3]),
                s3(k.stride()[:3]),
                s3(v.stride()[:3]),
                s3((T * H * D, D, H * D)),
            )
        )
        inst = f"attention<float, 32, {BK}, {D}, {D}, 4, 1, float, float>"
        lib = _MX_LIBS[key] = torch.mps.compile_shader(
            _MLX_COMMON
            + _MLX_ATTN.replace("MLXA_PRELUDE", pre)
            + f'\ntemplate [[host_name("mx_attn")]] [[kernel]] decltype({inst}) {inst};\n'
        )
    o = q.new_empty(B, T, H, D)
    lse = q.new_empty(B, H, T)
    lib.mx_attn(q, k, v, o, lse, threads=(T, H * 4, B), group_size=(32, 4, 1))
    return o, lse


def _mx_gemm(a, b, out, M, N, K, ta, tb, lda, ldb, bshape, astr, bstr):
    """out[i] = op(a[i]) @ op(b[i]) over the batch ``bshape`` (row-major; astr/bstr are per-dimension element
    strides), out dense [batch, M, N]. a, b and out may be views: the kernel starts at their first element."""
    bm, bn, bk, wm, wn = tiles = _mx_gemm_tiles(N)
    tn, tm, nb = -(-N // bn), -(-M // bm), math.prod(bshape)
    key = ("gemm", tiles, M, N, K, ta, tb, lda, ldb, tuple(bshape), tuple(astr), tuple(bstr))
    lib = _MX_LIBS.get(key)
    if lib is None:
        ints = lambda xs: ", ".join(str(int(x)) for x in xs)
        pre = (
            "constant constexpr mlx::steel::GEMMParams MLXG_PARAMS = {%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, 0, %d, %d};\n"
            % (M, N, K, lda, ldb, N, tn, tm, astr[-1], bstr[-1], M * N, K // bk, len(bshape))
            + f"constant int MLXG_BSHAPE[] = {{{ints(bshape)}}};\n"
            + f"constant int64_t MLXG_BSTRIDES[] = {{{ints(list(astr) + list(bstr))}}};"
        )
        src = (
            _MLX_GEMM.replace("MLXG_PRELUDE", pre)
            .replace("MLXG_HAS_BATCH", _mx_tf(len(bshape) > 1))
            .replace("MLXG_USE_OUT_SOURCE", "false")
            .replace("MLXG_DO_AXPBY", "false")
            .replace("MLXG_ALIGN_M", _mx_tf(M % bm == 0))
            .replace("MLXG_ALIGN_N", _mx_tf(N % bn == 0))
            .replace("MLXG_ALIGN_K", _mx_tf(K % bk == 0))
        )
        inst = f"gemm<float, {bm}, {bn}, {bk}, {wm}, {wn}, {_mx_tf(ta)}, {_mx_tf(tb)}, float>"
        lib = _MX_LIBS[key] = torch.mps.compile_shader(
            _MLX_COMMON + src + f'\ntemplate [[host_name("mx_gemm")]] [[kernel]] decltype({inst}) {inst};\n'
        )
    lib.mx_gemm(a, b, out, threads=(tn * 32, tm * wn, nb * wm), group_size=(32, wn, wm))


def _mx_vjp_lib():
    lib = _MX_LIBS.get("vjp")
    if lib is None:
        lib = _MX_LIBS["vjp"] = torch.mps.compile_shader(_MLX_COMMON + _MLX_VJP)
    return lib


def _mx_tile_params(bq, bk, T, i0, j0, scale, device):
    """struct SDPAVJPTileParams {int bq, bk, qL, i0, j0; float scale; int diag_off, causal;} as a device buffer."""
    key = ("tp", bq, bk, T, i0, j0, scale, str(device))
    t = _MX_LIBS.get(key)
    if t is None:
        raw = struct.pack("<5if2i", bq, bk, T, i0, j0, scale, 0, 1)
        t = _MX_LIBS[key] = torch.frombuffer(bytearray(raw), dtype=torch.int32).to(device)
    return t


def _mx_backward(q, k, v, o, lse, do):
    """q [B,H,T,D], k/v [B,KVH,T,D], o/do [B,T,H,D], lse [B,H,T] -> dq [B,H,T,D], dk/dv [B,KVH,T,D]."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, T, D = q.shape
    KVH = k.shape[1]
    G = H // KVH
    BH = B * H
    scale = 1 / math.sqrt(D)
    g = do.transpose(1, 2).contiguous()  # dO as [B, H, T, D]
    delta = (do * o).sum(-1).transpose(1, 2).contiguous()  # rowsum(dO * O): [B, H, T]
    bl = min(_MX_BLOCK, T)
    ss = bl * bl
    s_buf, dp_buf, p_buf = (q.new_empty(BH, bl, bl) for _ in range(3))
    dq_t, dk_t, dv_t = (q.new_empty(BH, bl, D) for _ in range(3))
    dq = q.new_empty(B, H, T, D)
    dk = q.new_empty(B, KVH, T, D)
    dv = q.new_empty(B, KVH, T, D)
    bshape = (B, KVH, G)  # one batch entry per query head
    q_bs = (H * T * D, G * T * D, T * D)
    k_bs = (KVH * T * D, T * D, 0)
    t_bs = (H * ss, G * ss, ss)
    lib = _mx_vjp_lib()

    def reduce(src, acc, group, off, nbh, add):  # acc[rows off..] (+)= sum_group src
        (lib.sdpa_vjp_reduce_add if add else lib.sdpa_vjp_reduce_set)(
            src, acc, acc, bl, D, group, T, off, threads=(D, bl, nbh), group_size=(min(D, 32), 8, 1)
        )

    for j0 in range(0, T, bl):
        k_sl, v_sl = k[:, :, j0 : j0 + bl], v[:, :, j0 : j0 + bl]
        kv_accum = False
        for i0 in range(j0, T, bl):  # blocks on or below the diagonal
            q_sl, g_sl = q[:, :, i0 : i0 + bl], g[:, :, i0 : i0 + bl]
            _mx_gemm(q_sl, k_sl, s_buf, bl, bl, D, False, True, D, D, bshape, q_bs, k_bs)  # S = Q K^T
            _mx_gemm(g_sl, v_sl, dp_buf, bl, bl, D, False, True, D, D, bshape, q_bs, k_bs)  # dP = dO V^T
            lib.sdpa_vjp_ds(
                s_buf,
                dp_buf,
                lse,
                delta,
                dp_buf,
                p_buf,  # dS over dP; P
                _mx_tile_params(bl, bl, T, i0, j0, scale, q.device),
                threads=(bl, bl, BH),
                group_size=(32, 8, 1),
            )
            _mx_gemm(dp_buf, k_sl, dq_t, bl, D, bl, False, False, bl, D, bshape, t_bs, k_bs)  # dQ = dS K
            _mx_gemm(dp_buf, q_sl, dk_t, bl, D, bl, True, False, bl, D, bshape, t_bs, q_bs)  # dK = dS^T Q
            _mx_gemm(p_buf, g_sl, dv_t, bl, D, bl, True, False, bl, D, bshape, t_bs, q_bs)  # dV = P^T dO
            reduce(dq_t, dq, 1, i0, BH, j0 != 0)
            reduce(dk_t, dk, G, j0, B * KVH, kv_accum)
            reduce(dv_t, dv, G, j0, B * KVH, kv_accum)
            kv_accum = True
    return dq, dk, dv


def _mx_register_ops():
    """Expose the kernels as custom ops: opaque to torch.compile, so compiled blocks keep one graph."""
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "mlx_metal_fwd"):
        return True  # registered by another import of this file (the bench loads it under its own name)
    lib = torch.library

    @lib.custom_op("crowdgpt::mlx_metal_fwd", mutates_args=())
    def _fwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _mx_forward(q, k, v)

    @_fwd_op.register_fake
    def _(q, k, v):
        B, H, T, D = q.shape
        return q.new_empty(B, T, H, D), q.new_empty(B, H, T)

    @lib.custom_op("crowdgpt::mlx_metal_bwd", mutates_args=())
    def _bwd_op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, do: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _mx_backward(q, k, v, o, lse, do)

    @_bwd_op.register_fake
    def _(q, k, v, o, lse, do):
        return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)

    def _backward(ctx, do, _dlse):
        q, k, v, o, lse = ctx.saved_tensors
        return torch.ops.crowdgpt.mlx_metal_bwd(q, k, v, o, lse, do.contiguous())

    _fwd_op.register_autograd(_backward, setup_context=_setup)
    return True


try:
    _MLX_METAL_OK = (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and hasattr(torch.library, "custom_op")
        and _mx_register_ops()
    )
except Exception as _mx_exc:  # pragma: no cover - old torch or a registration clash: flash_metal and SDPA only
    log.debug(f"mlx_metal unavailable: {_mx_exc}")
    _MLX_METAL_OK = False


def _attn_mlx_metal(q, k, v):
    """MLX's Metal attention on MPS; any shape it does not cover takes flash_metal (and its fallback)."""
    T = q.size(2)
    if (
        _MLX_METAL_OK
        and q.device.type == "mps"
        and q.dtype == torch.float32
        and k.dtype == torch.float32
        and v.dtype == torch.float32
        and q.size(-1) in _MX_TILE
        and T >= 32
        and T % 32 == 0
        and T % min(_MX_BLOCK, T) == 0
        and q.size(1) % k.size(1) == 0
        and k.shape[2:] == q.shape[2:]
        and v.shape == k.shape
    ):
        o, _ = torch.ops.crowdgpt.mlx_metal_fwd(q, k, v)
        return o.transpose(1, 2)
    return _attn_flash_metal(q, k, v)


def _attn_chunked(q, k, v, cs=None):
    """Causal attention in query chunks with an fp32 softmax.

    ``cs`` is the query-chunk size in rows; it defaults to ``_rocm_chunk_cs()``.
    64 everywhere except RDNA2 (gfx103x), where a larger chunk wins: it amortizes
    a backward that is launch-bound [dominated by launching many small GPU
    kernels rather than doing math], and the chunk's score block must fit RDNA2's
    Infinity Cache [its large on-die L3]. cs=64 was tuned on Apple MPS and a
    2 GB MX250. Exact for any cs.
    """
    if cs is None:
        cs = _rocm_chunk_cs()
    nh = q.size(1)
    k = _expand_kv_heads(k, nh)
    v = _expand_kv_heads(v, nh)
    T = q.size(2)
    chunks = []
    for i in range(0, T, cs):
        e = min(i + cs, T)
        aw = (q[:, :, i:e, :] @ k[:, :, :e, :].transpose(-2, -1)) * (1.0 / math.sqrt(config.HEAD_DIM))
        ri = torch.arange(i, e, device=q.device).unsqueeze(1)
        ci = torch.arange(e, device=q.device).unsqueeze(0)
        aw = aw.masked_fill(~(ci <= ri).unsqueeze(0).unsqueeze(0), float("-inf"))
        chunks.append(F.softmax(aw, dim=-1, dtype=torch.float32).to(q.dtype) @ v[:, :, :e, :])
    return torch.cat(chunks, dim=2)


def _attn_sdpa_host(q, k, v):
    """DirectML: run SDPA on the CPU and bring the result back."""
    return _attn_sdpa(q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu()).to(q.device)


def _attn_mx250(q, k, v):
    """MX250 64-row tiled kernel (verified at setup); fp32 only, SDPA otherwise."""
    if q.dtype == torch.float32:
        if not _SDPA_GQA:
            k, v = _expand_kv_heads(k, q.size(1)), _expand_kv_heads(v, q.size(1))
        from crowdgpt.client.training.lowmem.mx250.tiled import tiled_attention

        return tiled_attention(q, k, v)
    return _attn_sdpa(q, k, v)


def _attn_legacy(q, k, v):
    """The pre-selection inline dispatch, kept verbatim for CROWDGPT_ATTN=legacy."""
    nh = q.size(1)
    gqa = _SDPA_GQA and k.size(1) != nh
    if not gqa:
        k, v = _expand_kv_heads(k, nh), _expand_kv_heads(v, nh)
    gk = {"enable_gqa": True} if gqa else {}
    if _MX250_ATTN_DEVICE == q.device and q.dtype == torch.float32:
        from crowdgpt.client.training.lowmem.mx250.tiled import tiled_attention

        return tiled_attention(q, k, v)
    if accel._is_directml(q):
        return F.scaled_dot_product_attention(
            q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu(), is_causal=True, **gk
        ).to(q.device)
    if q.device.type == "cuda" and getattr(torch.version, "hip", None):
        if os.environ.get("CROWDGPT_ROCM_SDPA", _rocm_sdpa_default()) != "0":
            try:
                return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, **gk)
            except RuntimeError as exc:
                if accel._is_oom(exc):
                    raise
        return _attn_chunked(q, k, v)
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, **gk)
    except (TypeError, NotImplementedError, RuntimeError) as exc:
        if not gqa or accel._is_oom(exc):
            raise
        return _attn_sdpa_expanded(q, k, v)


_ATTN_KERNELS = {
    "sdpa": _attn_sdpa,
    "sdpa_expanded": _attn_sdpa_expanded,
    "chunked": _attn_chunked,
    "sdpa_host": _attn_sdpa_host,
    "mx250": _attn_mx250,
    "legacy": _attn_legacy,
    "sdpa_chunkbwd": _attn_sdpa_chunkbwd,
    "flash_metal": _attn_flash_metal,
    "mlx_metal": _attn_mlx_metal,
}
_ATTN_FORCEABLE = ("sdpa", "sdpa_expanded", "chunked", "sdpa_chunkbwd", "flash_metal", "mlx_metal")

try:
    _torch_is_compiling = torch.compiler.is_compiling
except AttributeError:  # torch < 2.3: nothing can be compiling

    def _torch_is_compiling():
        return False


_ROCM_SDPA_DEFAULT = None
_ROCM_SDPA_DEVICE = None
_ROCM_GFX = None
_ROCM_GFX_DEVICE = None
_ROCM_CHUNK_CS = None
_ROCM_CHUNK_DEVICE = None


def _rocm_device_gfx(device):
    """Read the target of this replica, tolerating missing ROCm properties."""
    try:
        return str(torch.cuda.get_device_properties(device).gcnArchName or "").split(":")[0].strip().lower()
    except Exception:
        return ""


def _rocm_gfx():
    """Active training GPU's ROCm target, bare and lower-cased ("gfx1030"), or ""
    if there is no ROCm GPU. gcnArchName carries a feature suffix ("gfx1030:sramecc+:
    xnack-"); the suffix is stripped so callers can match the target exactly."""
    global _ROCM_GFX, _ROCM_GFX_DEVICE
    idx = accel._rocm_device_index()
    if _ROCM_GFX is None or (_ROCM_GFX_DEVICE is not None and _ROCM_GFX_DEVICE != idx):
        _ROCM_GFX = _rocm_device_gfx(idx)
        _ROCM_GFX_DEVICE = idx
    return _ROCM_GFX


def _rocm_chunk_cs():
    """Chunk size for `_attn_chunked` on this ROCm part (64 off ROCm).

    The kernel is exact for any cs; cs only trades kernel-launch count against
    wasted causal-diagonal work and the per-chunk score block [B, H, cs, S] fp32
    (64 MiB at cs=256, bs=2, sl=2048). RDNA2's Infinity Cache [its large on-die
    L3] is the binding constraint: cs=256's block fits the 128 MB (gfx1030) but
    spills the 32 MB (gfx1032, RX 6600 XT) and 16 MB (gfx1034, RX 6500 XT), where
    cs=128's 32 MiB block fits. Measured on gfx1030 (PRO V620, bs=2, sl=2048,
    fp32): chunked cs=256 is +15% end to end over the SDPA `math` backend [the
    naive fallback that materializes the full S×S score matrix] (1685 -> 1940
    tok/s); cs=64 - the historical default, tuned on Apple MPS and a 2 GB MX250 -
    is launch-bound and a regression there. gfx1201 also uses 256 rows for
    4096-token FP32 attention. `CROWDGPT_ATTN_CHUNK` overrides.
    """
    global _ROCM_CHUNK_CS, _ROCM_CHUNK_DEVICE
    idx = accel._rocm_device_index()
    if _ROCM_CHUNK_CS is not None and (_ROCM_CHUNK_DEVICE is None or _ROCM_CHUNK_DEVICE == idx):
        return _ROCM_CHUNK_CS
    cs = 0
    try:
        cs = int(os.environ.get("CROWDGPT_ATTN_CHUNK", "0") or 0)
    except ValueError:
        cs = 0
    if cs <= 0:
        gfx = _rocm_gfx()
        if gfx.startswith(("gfx1030", "gfx1031", "gfx1201")):
            cs = 256
        elif gfx.startswith("gfx103"):
            cs = 128  # smaller-cache RDNA2 (32 MB gfx1032 down to 16 MB gfx1034)
        else:
            cs = 64
    _ROCM_CHUNK_CS = cs
    _ROCM_CHUNK_DEVICE = idx
    return cs


def _rocm_sdpa_default():
    """Whether to try SDPA before the manual chunked attention on ROCm.

    gfx115x (Strix Halo / RDNA3.5 APUs) has no enabled AOTriton [Triton-compiled
    fused-attention kernels] flash or memory-efficient backend, so SDPA falls
    back to the `math` kernel [the naive, unfused path]. Measured on a Radeon
    890M (gfx1150), bs4 sl512: 4.79 s/step with SDPA vs 4.09 s/step with the
    chunked kernel, and 16.8 ms vs 6.3 ms for the attention op alone. RDNA2
    gfx1030 - the one measured part - also prefers the chunked kernel, keeping
    SDPA as a fallback (see `_attn_default_order`); the other RDNA2 dies opt in
    through `CROWDGPT_ROCM_SDPA=0` until someone measures them. Other ROCm parts
    keep SDPA. `CROWDGPT_ROCM_SDPA` overrides either way.
    """
    global _ROCM_SDPA_DEFAULT, _ROCM_SDPA_DEVICE
    idx = accel._rocm_device_index()
    if _ROCM_SDPA_DEFAULT is not None and (_ROCM_SDPA_DEVICE is None or _ROCM_SDPA_DEVICE == idx):
        return _ROCM_SDPA_DEFAULT
    val = "1"
    gfx = _rocm_gfx()
    if gfx.startswith("gfx115"):
        val = "0"
    elif gfx == "gfx1030":
        val = "0"  # the measured RDNA2 part: chunked first, SDPA as fallback
    _ROCM_SDPA_DEFAULT = val
    _ROCM_SDPA_DEVICE = idx
    return val
