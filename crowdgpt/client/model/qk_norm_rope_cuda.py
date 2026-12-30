"""Zero-dependency fused CUDA/PTX QK-RMSNorm + Interleaved RoPE + Value Residual (v2).

Replaces TorchInductor's 12 fragmented QK-Norm + RoPE kernels AND all 4 residual Triton
``v_res`` kernels (eliminating 3 extra full-HBM round-trips of ``V`` per attention layer)
with two half-warp shuffle kernels:
  - Forward launches a 2D ``(S, B)`` grid (zero ``rem.s32``), reads ``qkv`` once via 128-bit
    coalesced loads, performs QK-RMSNorm + interleaved RoPE in registers via 4-step
    ``shfl.sync.bfly.b32`` (zero SMEM, zero ``bar.sync``), optionally fuses the value
    residual ``v = (1 - sigmoid(alpha)) * v_raw + sigmoid(alpha) * v0`` directly into the
    V-head branch (zero extra saved tensors — ``v_raw`` is already saved inside ``qkv``!),
    and writes BSHD-contiguous ``q, k, v`` for zero-copy SDPA views.
  - Backward tracks ``pos`` incrementally (zero ``rem.s32`` in the hot loop), keeps ``x*rstd``
    and ``g*w`` in registers (-8 redundant ``mul.f32``/row), packs SMEM writes as
    ``st.shared.v4.f32``, fuses ``dv_raw``, ``dv0``, and deterministic CTA-partial
    ``d_alpha_part`` directly into the V-head branch (zero ``atomicAdd``).
  - Exposed via ``torch.library.custom_op`` so ``torch.compile`` keeps zero graph breaks.

Disable via ``CROWDGPT_QK_ROPE_CUDA=0`` to force the PyTorch path on CUDA.
"""
import logging
from typing import Optional

import torch

from crowdgpt.client.core import envvars
from crowdgpt.client.model import cuda_rtc

log = logging.getLogger("client")

_QK_ROPE_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_sw(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float a, float b) {
#if __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return ((uint32_t)f32_to_bf16_rn_sw(a)) | (((uint32_t)f32_to_bf16_rn_sw(b)) << 16);
#endif
}

__device__ __forceinline__ float exact_rsqrt(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r * fmaf(-0.5f * x, r * r, 1.5f);
}

__device__ __forceinline__ float exact_sig(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hw_sum(float v) {
    // Use __shfl_xor_sync with the exact 16-lane half-warp mask (and width=16) so:
    // 1) odd H+HKV / H+2*HKV configs with divergent half-warps never deadlock, and
    // 2) LLVM/NVRTC treats the shuffle as convergent and never sinks it into `if (lane < HD8)`.
    const uint32_t mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off, 16);
    }
    return v;
}

// Forward BF16 v2: 2D grid (S, B) -> ZERO rem.s32! Optional fused v_res in V-head branch.
extern "C" __global__ void qk_norm_rope_fwd_v2_bf16(
    const uint4* __restrict__ qkv,      // [B*S, (H + 2*HKV)*HD8]
    const float4* __restrict__ w_q,     // [HD/4] fp32
    const float4* __restrict__ w_k,     // [HD/4] fp32
    const float4* __restrict__ cos_tab, // [S, HD8] fp32
    const float4* __restrict__ sin_tab, // [S, HD8] fp32
    const uint4* __restrict__ v0_in,    // [B*S, HKV, HD8] bf16 or dummy
    const float* __restrict__ v_alpha,  // [1] fp32 or dummy
    uint4* __restrict__ q_out,          // [B*S, H, HD8]
    uint4* __restrict__ k_out,          // [B*S, HKV, HD8]
    uint4* __restrict__ v_out,          // [B*S, HKV, HD8]
    float* __restrict__ rstd_q,         // [B*S, H]
    float* __restrict__ rstd_k,         // [B*S, HKV]
    int S, int H, int HKV, int HD8, float inv_hd, float eps, int has_norm, int has_vres)
{
    const int pos = blockIdx.x;
    const int tok = blockIdx.y * S + pos;
    const int h = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int n_tot = H + 2 * HKV;
    if (h >= n_tot) return;

    const size_t qkv_base = ((size_t)tok * (size_t)n_tot + (size_t)h) * (size_t)HD8;

    // V heads: pure 128-bit copy OR fused value-residual blend v = (1 - lam)*v_raw + lam*v0
    if (h >= H + HKV) {
        if (lane < HD8) {
            const int vh = h - (H + HKV);
            const size_t v_idx = ((size_t)tok * (size_t)HKV + (size_t)vh) * (size_t)HD8 + lane;
            const uint4 vr = __ldg(&qkv[qkv_base + lane]);
            if (!has_vres) {
                v_out[v_idx] = vr;
            } else {
                const float lam = exact_sig(__ldg(v_alpha));
                const float oml = 1.0f - lam;
                const uint4 v0r = __ldg(&v0_in[v_idx]);
                uint32_t va[4]  = {vr.x, vr.y, vr.z, vr.w};
                uint32_t v0a[4] = {v0r.x, v0r.y, v0r.z, v0r.w};
                uint32_t out_u[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float a0 = bf16_to_f32((uint16_t)(va[i] & 0xFFFFu));
                    float a1 = bf16_to_f32((uint16_t)(va[i] >> 16));
                    float b0 = bf16_to_f32((uint16_t)(v0a[i] & 0xFFFFu));
                    float b1 = bf16_to_f32((uint16_t)(v0a[i] >> 16));
                    out_u[i] = f32x2_to_bf16x2_rn(fmaf(oml, a0, lam * b0), fmaf(oml, a1, lam * b1));
                }
                v_out[v_idx] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
            }
        }
        return;
    }

    const bool is_k = (h >= H);
    const int kh = is_k ? (h - H) : h;

    float v[8];
    float sum_sq = 0.0f;
    if (lane < HD8) {
        uint4 raw = __ldg(&qkv[qkv_base + lane]);
        uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = bf16_to_f32((uint16_t)(u[i] & 0xFFFFu));
            float b = bf16_to_f32((uint16_t)(u[i] >> 16));
            v[2 * i] = a;
            v[2 * i + 1] = b;
            sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
        }
    }

    float rstd = 1.0f;
    if (has_norm) {
        sum_sq = hw_sum(sum_sq);
        rstd = exact_rsqrt(fmaf(sum_sq, inv_hd, eps));
        if (lane == 0) {
            if (is_k) rstd_k[(size_t)tok * (size_t)HKV + kh] = rstd;
            else      rstd_q[(size_t)tok * (size_t)H + h] = rstd;
        }
    }

    if (lane < HD8) {
        if (has_norm) {
            const float4* wp = is_k ? w_k : w_q;
            float4 w0 = __ldg(&wp[lane * 2]);
            float4 w1 = __ldg(&wp[lane * 2 + 1]);
            v[0] *= rstd * w0.x; v[1] *= rstd * w0.y; v[2] *= rstd * w0.z; v[3] *= rstd * w0.w;
            v[4] *= rstd * w1.x; v[5] *= rstd * w1.y; v[6] *= rstd * w1.z; v[7] *= rstd * w1.w;
        }
        float4 c4 = __ldg(&cos_tab[(size_t)pos * (size_t)HD8 + lane]);
        float4 s4 = __ldg(&sin_tab[(size_t)pos * (size_t)HD8 + lane]);
        float cs[4] = {c4.x, c4.y, c4.z, c4.w};
        float sn[4] = {s4.x, s4.y, s4.z, s4.w};
        uint32_t out_u[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float xe = v[2 * i], xo = v[2 * i + 1];
            float ye = fmaf(xe, cs[i], -xo * sn[i]);
            float yo = fmaf(xe, sn[i],  xo * cs[i]);
            out_u[i] = f32x2_to_bf16x2_rn(ye, yo);
        }
        uint4* dst = is_k
            ? (k_out + ((size_t)tok * (size_t)HKV + (size_t)kh) * (size_t)HD8 + lane)
            : (q_out + ((size_t)tok * (size_t)H   + (size_t)h ) * (size_t)HD8 + lane);
        *dst = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
    }
}

// Persistent deterministic backward BF16 v2:
// - Incremental pos tracking -> ZERO rem.s32 inside hot loop!
// - Saves xn[8] & gw[8] in regs -> -8 redundant mul.f32/row!
// - Packed st.shared.v4.f32 -> 2 vector stores instead of 8 scalar stores!
// - Optional fused v_res backward (dv_raw, dv0, deterministic CTA-partial dalpha_part; 0 atomicAdd!).
extern "C" __global__ void qk_norm_rope_bwd_v2_bf16(
    const uint4* __restrict__ dq_in,    // [T_tot, H, HD8]
    const uint4* __restrict__ dk_in,    // [T_tot, HKV, HD8]
    const uint4* __restrict__ dv_in,    // [T_tot, HKV, HD8]
    const uint4* __restrict__ qkv,      // [T_tot, n_tot, HD8]
    const float4* __restrict__ w_q,     // [HD/4] fp32
    const float4* __restrict__ w_k,     // [HD/4] fp32
    const float4* __restrict__ cos_tab, // [S, HD8] fp32
    const float4* __restrict__ sin_tab, // [S, HD8] fp32
    const float* __restrict__ rstd_q,   // [T_tot, H]
    const float* __restrict__ rstd_k,   // [T_tot, HKV]
    const uint4* __restrict__ v0_in,    // [T_tot, HKV, HD8] bf16 or dummy
    const float* __restrict__ v_alpha,  // [1] fp32 or dummy
    uint4* __restrict__ dqkv_out,       // [T_tot, n_tot, HD8]
    float* __restrict__ dw_q_part,      // [G, HD] fp32
    float* __restrict__ dw_k_part,      // [G, HD] fp32
    uint4* __restrict__ dv0_out,        // [T_tot, HKV, HD8] bf16 or dummy
    float* __restrict__ dalpha_part,    // [G] fp32 or dummy
    int T_tot, int S, int H, int HKV, int HD8, float inv_hd, int has_norm, int has_vres)
{
    __shared__ __align__(16) float sm_h_q[16][128]; // 8 KiB
    __shared__ __align__(16) float sm_h_k[8][128];  // 4 KiB
    __shared__ float sm_dlam[8];

    const int h = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int n_tot = H + 2 * HKV;
    const int HD = HD8 * 8;

    const bool active_h = (h < n_tot);
    const bool is_v = active_h && (h >= H + HKV);
    const bool is_k = active_h && (!is_v) && (h >= H);
    const int kh = is_k ? (h - H) : (is_v ? (h - H - HKV) : h);

    float w[8];
    if (active_h && !is_v && has_norm && lane < HD8) {
        const float4* wp = is_k ? w_k : w_q;
        float4 w0 = __ldg(&wp[lane * 2]);
        float4 w1 = __ldg(&wp[lane * 2 + 1]);
        w[0]=w0.x; w[1]=w0.y; w[2]=w0.z; w[3]=w0.w;
        w[4]=w1.x; w[5]=w1.y; w[6]=w1.z; w[7]=w1.w;
    }
    const float lam = has_vres ? exact_sig(__ldg(v_alpha)) : 0.0f;
    const float oml = 1.0f - lam;
    float dw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dlam_acc = 0.0f;

    if (active_h) {
        int pos = blockIdx.x % S;
        const int step_pos = gridDim.x % S;
        for (int tok = blockIdx.x; tok < T_tot; tok += gridDim.x) {
            const size_t qkv_base = ((size_t)tok * (size_t)n_tot + (size_t)h) * (size_t)HD8;
            if (is_v) {
                if (lane < HD8) {
                    const size_t v_idx = ((size_t)tok * (size_t)HKV + (size_t)kh) * (size_t)HD8 + lane;
                    const uint4 dv_raw = __ldg(&dv_in[v_idx]);
                    if (!has_vres) {
                        dqkv_out[qkv_base + lane] = dv_raw;
                    } else {
                        const uint4 vr = __ldg(&qkv[qkv_base + lane]);
                        const uint4 v0r = __ldg(&v0_in[v_idx]);
                        uint32_t dva[4] = {dv_raw.x, dv_raw.y, dv_raw.z, dv_raw.w};
                        uint32_t va[4]  = {vr.x, vr.y, vr.z, vr.w};
                        uint32_t v0a[4] = {v0r.x, v0r.y, v0r.z, v0r.w};
                        uint32_t out_vr[4], out_v0[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float d0 = bf16_to_f32((uint16_t)(dva[i] & 0xFFFFu));
                            float d1 = bf16_to_f32((uint16_t)(dva[i] >> 16));
                            float a0 = bf16_to_f32((uint16_t)(va[i] & 0xFFFFu));
                            float a1 = bf16_to_f32((uint16_t)(va[i] >> 16));
                            float b0 = bf16_to_f32((uint16_t)(v0a[i] & 0xFFFFu));
                            float b1 = bf16_to_f32((uint16_t)(v0a[i] >> 16));
                            out_vr[i] = f32x2_to_bf16x2_rn(oml * d0, oml * d1);
                            out_v0[i] = f32x2_to_bf16x2_rn(lam * d0, lam * d1);
                            dlam_acc = fmaf(d0, b0 - a0, fmaf(d1, b1 - a1, dlam_acc));
                        }
                        dqkv_out[qkv_base + lane] = make_uint4(out_vr[0], out_vr[1], out_vr[2], out_vr[3]);
                        dv0_out[v_idx] = make_uint4(out_v0[0], out_v0[1], out_v0[2], out_v0[3]);
                    }
                }
            } else {
                float g[8], xn[8], gw[8];
                float dot = 0.0f;
                float rstd = 1.0f;
                if (has_norm) {
                    rstd = is_k ? __ldg(&rstd_k[(size_t)tok * (size_t)HKV + kh])
                                : __ldg(&rstd_q[(size_t)tok * (size_t)H + h]);
                }
                    if (lane < HD8) {
                        const uint4 dy_raw = is_k
                            ? __ldg(&dk_in[((size_t)tok * (size_t)HKV + (size_t)kh) * (size_t)HD8 + lane])
                            : __ldg(&dq_in[((size_t)tok * (size_t)H   + (size_t)h ) * (size_t)HD8 + lane]);
                        uint32_t dyu[4] = {dy_raw.x, dy_raw.y, dy_raw.z, dy_raw.w};
                        float4 c4 = __ldg(&cos_tab[(size_t)pos * (size_t)HD8 + lane]);
                        float4 s4 = __ldg(&sin_tab[(size_t)pos * (size_t)HD8 + lane]);
                        float cs[4] = {c4.x, c4.y, c4.z, c4.w};
                        float sn[4] = {s4.x, s4.y, s4.z, s4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float dye = bf16_to_f32((uint16_t)(dyu[i] & 0xFFFFu));
                            float dyo = bf16_to_f32((uint16_t)(dyu[i] >> 16));
                            g[2 * i]     = fmaf(dye, cs[i],  dyo * sn[i]);
                            g[2 * i + 1] = fmaf(-dye, sn[i], dyo * cs[i]);
                        }
                    }
                    if (has_norm) {
                        if (lane < HD8) {
                            const uint4 x_raw = __ldg(&qkv[qkv_base + lane]);
                            uint32_t xu[4] = {x_raw.x, x_raw.y, x_raw.z, x_raw.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float xa = bf16_to_f32((uint16_t)(xu[i] & 0xFFFFu));
                                float xb = bf16_to_f32((uint16_t)(xu[i] >> 16));
                                float xna = xa * rstd, xnb = xb * rstd;
                                float gwa = g[2 * i] * w[2 * i], gwb = g[2 * i + 1] * w[2 * i + 1];
                                xn[2 * i] = xna; xn[2 * i + 1] = xnb;
                                gw[2 * i] = gwa; gw[2 * i + 1] = gwb;
                                dw_acc[2 * i]     = fmaf(g[2 * i],     xna, dw_acc[2 * i]);
                                dw_acc[2 * i + 1] = fmaf(g[2 * i + 1], xnb, dw_acc[2 * i + 1]);
                                dot = fmaf(gwa, xna, fmaf(gwb, xnb, dot));
                            }
                        }
                        // All 16 lanes of the half-warp reconverge here (immediate post-dominator
                        // of `if (lane < HD8)`, required for pre-Volta sm_6x SIMT stack SSY).
                        dot = hw_sum(dot) * inv_hd;
                        if (lane < HD8) {
                            uint32_t out_u[4];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float dxa = rstd * fmaf(-dot, xn[2 * i],     gw[2 * i]);
                                float dxb = rstd * fmaf(-dot, xn[2 * i + 1], gw[2 * i + 1]);
                                out_u[i] = f32x2_to_bf16x2_rn(dxa, dxb);
                            }
                            dqkv_out[qkv_base + lane] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
                        }
                    } else if (lane < HD8) {
                        uint32_t out_u[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            out_u[i] = f32x2_to_bf16x2_rn(g[2 * i], g[2 * i + 1]);
                        }
                        dqkv_out[qkv_base + lane] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
                    }
            }
            pos += step_pos;
            if (pos >= S) pos -= S;
        }
    }

    // Deterministic CTA reductions (zero atomicAdd, packed st.shared.v4.f32!)
    if (has_norm && active_h && !is_v && lane < HD8) {
        float4 v0 = make_float4(dw_acc[0], dw_acc[1], dw_acc[2], dw_acc[3]);
        float4 v1 = make_float4(dw_acc[4], dw_acc[5], dw_acc[6], dw_acc[7]);
        float* row_p = is_k ? sm_h_k[kh] : sm_h_q[h];
        reinterpret_cast<float4*>(row_p)[lane * 2]     = v0;
        reinterpret_cast<float4*>(row_p)[lane * 2 + 1] = v1;
    }
    if (has_vres && is_v) {
        float hd_sum = hw_sum(dlam_acc);
        if (lane == 0) sm_dlam[kh] = hd_sum;
    }
    if (has_norm || has_vres) {
        __syncthreads();
        if (has_norm) {
            for (int d = threadIdx.x; d < HD; d += blockDim.x) {
                float sq = 0.0f;
                for (int hh = 0; hh < H; ++hh) sq += sm_h_q[hh][d];
                dw_q_part[(size_t)blockIdx.x * (size_t)HD + d] = sq;
                float sk = 0.0f;
                for (int hh = 0; hh < HKV; ++hh) sk += sm_h_k[hh][d];
                dw_k_part[(size_t)blockIdx.x * (size_t)HD + d] = sk;
            }
        }
        if (has_vres && threadIdx.x == 0) {
            float tot_dl = 0.0f;
            for (int hh = 0; hh < HKV; ++hh) tot_dl += sm_dlam[hh];
            dalpha_part[blockIdx.x] = tot_dl * lam * oml;
        }
    }
}
"""

_FN_NAMES = ("qk_norm_rope_fwd_v2_bf16", "qk_norm_rope_bwd_v2_bf16")


def _get_fns(device):
    return cuda_rtc.load_module(_QK_ROPE_CUDA_SRC, "qk_norm_rope_cuda_v2", _FN_NAMES, device=device, name="qk_norm_rope.cu")


def _register_ops():
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "qk_norm_rope_cuda_fwd"):
        return True
    lib = torch.library

    @lib.custom_op("crowdgpt::qk_norm_rope_cuda_fwd", mutates_args=())
    def _fwd(
        qkv: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
        v0: Optional[torch.Tensor], v_res_alpha: Optional[torch.Tensor],
        nh: int, nkv: int, hd: int, eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = qkv.shape
        T_tot = B * S
        hd8 = hd // 8
        n_tot = nh + 2 * nkv
        qkv_c = qkv.contiguous()
        wq_c = w_q.float().contiguous()
        wk_c = w_k.float().contiguous()
        cos_c = cos[0, 0, :S, :].float().contiguous()
        sin_c = sin[0, 0, :S, :].float().contiguous()
        has_vres = 1 if (v0 is not None and v_res_alpha is not None) else 0
        v0_c = v0.contiguous() if has_vres else qkv_c
        va_c = v_res_alpha.float().contiguous() if has_vres else wq_c

        q_out = torch.empty((B, S, nh, hd), dtype=qkv_c.dtype, device=qkv_c.device)
        k_out = torch.empty((B, S, nkv, hd), dtype=qkv_c.dtype, device=qkv_c.device)
        v_out = torch.empty((B, S, nkv, hd), dtype=qkv_c.dtype, device=qkv_c.device)
        rstd_q = torch.empty((T_tot, nh), dtype=torch.float32, device=qkv_c.device)
        rstd_k = torch.empty((T_tot, nkv), dtype=torch.float32, device=qkv_c.device)

        fns = _get_fns(qkv_c.device)
        bx = ((n_tot * 16 + 31) // 32) * 32
        cuda_rtc.launch(
            fns["qk_norm_rope_fwd_v2_bf16"], (S, B), bx,
            qkv_c, wq_c, wk_c, cos_c, sin_c, v0_c, va_c,
            q_out, k_out, v_out, rstd_q, rstd_k,
            S, nh, nkv, hd8, 1.0 / float(hd), float(eps), 1, has_vres,
        )
        return q_out, k_out, v_out, rstd_q, rstd_k

    @_fwd.register_fake
    def _(qkv, w_q, w_k, cos, sin, v0, v_res_alpha, nh, nkv, hd, eps):
        B, S, _ = qkv.shape
        T_tot = B * S
        return (
            qkv.new_empty((B, S, nh, hd)),
            qkv.new_empty((B, S, nkv, hd)),
            qkv.new_empty((B, S, nkv, hd)),
            qkv.new_empty((T_tot, nh), dtype=torch.float32),
            qkv.new_empty((T_tot, nkv), dtype=torch.float32),
        )

    @lib.custom_op("crowdgpt::qk_norm_rope_cuda_bwd", mutates_args=())
    def _bwd(
        dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
        qkv: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
        rstd_q: torch.Tensor, rstd_k: torch.Tensor,
        v0: Optional[torch.Tensor], v_res_alpha: Optional[torch.Tensor],
        nh: int, nkv: int, hd: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = qkv.shape
        T_tot = B * S
        hd8 = hd // 8
        n_tot = nh + 2 * nkv
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()
        qkv_c = qkv.contiguous()
        wq_c = w_q.float().contiguous()
        wk_c = w_k.float().contiguous()
        cos_c = cos[0, 0, :S, :].float().contiguous()
        sin_c = sin[0, 0, :S, :].float().contiguous()
        has_vres = 1 if (v0 is not None and v_res_alpha is not None) else 0
        v0_c = v0.contiguous() if has_vres else qkv_c
        va_c = v_res_alpha.float().contiguous() if has_vres else wq_c

        dqkv = torch.empty_like(qkv_c)
        grid = min(T_tot, 128)
        dwq_p = torch.empty((grid, hd), dtype=torch.float32, device=qkv_c.device)
        dwk_p = torch.empty((grid, hd), dtype=torch.float32, device=qkv_c.device)
        dv0 = torch.empty_like(v0_c) if has_vres else qkv_c.new_empty((0,))
        da_p = torch.empty((grid,), dtype=torch.float32, device=qkv_c.device) if has_vres else dwq_p

        fns = _get_fns(qkv_c.device)
        bx = ((n_tot * 16 + 31) // 32) * 32
        cuda_rtc.launch(
            fns["qk_norm_rope_bwd_v2_bf16"], grid, bx,
            dq_c, dk_c, dv_c, qkv_c, wq_c, wk_c, cos_c, sin_c, rstd_q, rstd_k,
            v0_c, va_c, dqkv, dwq_p, dwk_p, dv0, da_p,
            T_tot, S, nh, nkv, hd8, 1.0 / float(hd), 1, has_vres,
        )
        dwq = dwq_p.sum(dim=0).to(w_q.dtype)
        dwk = dwk_p.sum(dim=0).to(w_k.dtype)
        if has_vres:
            dalpha = da_p.sum().to(v_res_alpha.dtype).reshape(v_res_alpha.shape)
        else:
            dalpha = w_q.new_empty((0,))
        return dqkv, dwq, dwk, dv0, dalpha

    @_bwd.register_fake
    def _(dq, dk, dv, qkv, w_q, w_k, cos, sin, rstd_q, rstd_k, v0, v_res_alpha, nh, nkv, hd):
        has_vres = (v0 is not None and v_res_alpha is not None)
        return (
            qkv.new_empty(qkv.shape),
            w_q.new_empty(w_q.shape),
            w_k.new_empty(w_k.shape),
            v0.new_empty(v0.shape) if has_vres else qkv.new_empty((0,)),
            v_res_alpha.new_empty(v_res_alpha.shape) if has_vres else w_q.new_empty((0,)),
        )

    def _setup(ctx, inputs, output):
        qkv, w_q, w_k, cos, sin, v0, v_res_alpha, nh, nkv, hd, _eps = inputs
        _, _, _, rstd_q, rstd_k = output
        ctx.mark_non_differentiable(rstd_q, rstd_k)
        ctx.has_vres = (v0 is not None and v_res_alpha is not None)
        if ctx.has_vres:
            ctx.save_for_backward(qkv, w_q, w_k, cos, sin, rstd_q.detach(), rstd_k.detach(), v0, v_res_alpha)
        else:
            ctx.save_for_backward(qkv, w_q, w_k, cos, sin, rstd_q.detach(), rstd_k.detach())
        ctx.nh = nh
        ctx.nkv = nkv
        ctx.hd = hd

    def _backward(ctx, dq, dk, dv, _drq, _drk):
        if ctx.has_vres:
            qkv, w_q, w_k, cos, sin, rstd_q, rstd_k, v0, v_res_alpha = ctx.saved_tensors
        else:
            qkv, w_q, w_k, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
            v0 = v_res_alpha = None
        if dq is None and dk is None and dv is None:
            return (None,) * 11
        B, S, _ = qkv.shape
        if dq is None:
            dq = torch.zeros((B, S, ctx.nh, ctx.hd), dtype=qkv.dtype, device=qkv.device)
        if dk is None:
            dk = torch.zeros((B, S, ctx.nkv, ctx.hd), dtype=qkv.dtype, device=qkv.device)
        if dv is None:
            dv = torch.zeros((B, S, ctx.nkv, ctx.hd), dtype=qkv.dtype, device=qkv.device)
        dqkv, dwq, dwk, dv0, dalpha = torch.ops.crowdgpt.qk_norm_rope_cuda_bwd(
            dq, dk, dv, qkv, w_q, w_k, cos, sin, rstd_q, rstd_k, v0, v_res_alpha,
            ctx.nh, ctx.nkv, ctx.hd,
        )
        return (
            dqkv if ctx.needs_input_grad[0] else None,
            dwq if ctx.needs_input_grad[1] else None,
            dwk if ctx.needs_input_grad[2] else None,
            None, None,
            dv0 if (ctx.has_vres and ctx.needs_input_grad[5]) else None,
            dalpha if (ctx.has_vres and ctx.needs_input_grad[6]) else None,
            None, None, None, None,
        )

    _fwd.register_autograd(_backward, setup_context=_setup)
    return True


try:
    _QK_ROPE_CUDA_OK = bool(
        hasattr(torch.library, "custom_op")
        and _register_ops()
    )
except Exception as _qkr_exc:  # pragma: no cover
    log.debug(f"qk_norm_rope_cuda unavailable: {_qkr_exc}")
    _QK_ROPE_CUDA_OK = False


def _env_disabled():
    return not envvars.env_flag("CROWDGPT_QK_ROPE_CUDA", True)


def can_use(qkv, q_norm, k_norm, nh, nkv, hd, *, cos=None, sin=None, v0=None, v_res_alpha=None):
    """True when the fused CUDA QK-RMSNorm + RoPE (+ optional v_res) kernel covers this projection."""
    if not _QK_ROPE_CUDA_OK or _env_disabled():
        return False
    if q_norm is None or k_norm is None:
        return False
    if qkv.device.type != "cuda" or qkv.dtype != torch.bfloat16:
        return False
    if not cuda_rtc.is_available(qkv.device):
        return False
    if qkv.ndim != 3 or qkv.shape[0] <= 0 or qkv.shape[1] <= 0:
        return False
    if cos is not None:
        if cos.device != qkv.device or cos.ndim != 4 or cos.shape[2] < qkv.shape[1] or cos.shape[3] != hd // 2:
            return False
    if sin is not None:
        if sin.device != qkv.device or sin.ndim != 4 or sin.shape[2] < qkv.shape[1] or sin.shape[3] != hd // 2:
            return False
    if v0 is not None:
        if v_res_alpha is None or v0.device != qkv.device or v0.dtype != torch.bfloat16:
            return False
        if v_res_alpha.device != qkv.device or v_res_alpha.numel() != 1:
            return False
    return (
        hd in (64, 96, 128)
        and 1 <= nh <= 16
        and 1 <= nkv <= 8
        and (nh + 2 * nkv) * 16 <= 1024
        and qkv.shape[-1] == (nh + 2 * nkv) * hd
        and q_norm.weight.device == qkv.device
        and k_norm.weight.device == qkv.device
    )


def forward(qkv, w_q, w_k, cos, sin, nh, nkv, hd, eps=1e-6, *, v0=None, v_res_alpha=None):
    """Return ``(q, k, v)`` as zero-copy ``(B, H, S, HD)`` views over BSHD-contiguous buffers.

    When ``(v0, v_res_alpha)`` are supplied (``v0`` in ``(B, HKV, S, HD)``), fuses the
    value residual ``v = (1 - sigmoid(v_res_alpha)) * v_raw + sigmoid(v_res_alpha) * v0``
    directly into the V-head copy branch with zero extra saved tensors.
    """
    v0_bshd = v0.transpose(1, 2) if (v0 is not None and v_res_alpha is not None) else None
    va = v_res_alpha if v0_bshd is not None else None
    q_bshd, k_bshd, v_bshd, _, _ = torch.ops.crowdgpt.qk_norm_rope_cuda_fwd(
        qkv, w_q, w_k, cos, sin, v0_bshd, va, int(nh), int(nkv), int(hd), float(eps),
    )
    return q_bshd.transpose(1, 2), k_bshd.transpose(1, 2), v_bshd.transpose(1, 2)
