"""Zero-dependency activation-lean CUDA/PTX SwiGLU MLP + Down projection (v2) for NVIDIA GPUs.

Standard SwiGLU saves ``gate``, ``up``, and ``y = silu(gate) * up`` for ``down_proj``'s
backward pass (68 MiB extra per Crowd-v1.7 block in BF16, 136 MiB in FP32 — 1.86–3.72 GiB
across 28 effective layers), while TorchInductor's fused ``cat(d_gate, d_up)`` backward
re-reads ``dout`` and ``gate`` twice and emits FP32 weight ``cat+cast`` + SMEM round-trip
BF16->FP32 grad cast kernels (``_to_copy_cat_5``, ``_to_copy_6``).

This v2 module compiles 128-bit streaming CUDA/PTX kernels via ``cuda_rtc`` (zero ``nvcc`` /
Triton dependency) and pairs them with ``linear_cuda.pack_weights_bf16`` and direct FP32
``cublasGemmEx`` weight-gradient GEMMs:
  - ``forward_mlp(x, w_gate, w_up, w_down)`` fuses the entire SwiGLU MLP (cast+cat
    ``[w_gate; w_up]`` -> BF16 GEMM -> lean SwiGLU -> ``down_proj``) and computes exact
    FP32 ``dw_down``, ``dw_gate``, ``dw_up`` directly via strided ``cublasGemmEx`` without
    an FP32 ``torch.cat``, BF16 ``dW`` temps, or Triton ``_to_copy`` casts!
  - ``forward_cat(gu, w_down)`` and ``forward_sep(g, u, w_down)`` remain available for
    callers that compute ``gate``/``up`` externally (including v1.6 ``swiglu.py``).
  - Exposed via ``torch.library.custom_op`` with zero ``torch.compile`` graph breaks.

Disable via ``CROWDGPT_LEAN_SWIGLU_CUDA=0`` to force the PyTorch SwiGLU path on CUDA.
"""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from crowdgpt.client.core import envvars
from crowdgpt.client.model import cuda_rtc, linear_cuda

log = logging.getLogger("client")

_SWIGLU_CUDA_SRC = r"""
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

__device__ __forceinline__ float fast_sig_bf16(float x) {
    float t = fminf(x * -1.4426950408889634f, 126.0f);
    float e, s;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(e + 1.0f));
    return s;
}

__device__ __forceinline__ float exact_sig_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void st_global_cs_v4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// 1. BF16 fused gate_up [M, 2*H] -> y [M, H] (H % 8 == 0)
extern "C" __global__ void swiglu_fwd_bf16_cat(
    const uint4* __restrict__ gu, uint4* __restrict__ y, int H8)
{
    int row = blockIdx.x;
    const uint4* gp = gu + (size_t)row * (size_t)(2 * H8);
    const uint4* up = gp + H8;
    uint4* yp = y + (size_t)row * (size_t)H8;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 g = __ldg(&gp[i]), u = __ldg(&up[i]);
        uint32_t ga[4] = {g.x, g.y, g.z, g.w};
        uint32_t ua[4] = {u.x, u.y, u.z, u.w};
        uint32_t ya[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0 = bf16_to_f32((uint16_t)(ga[k] & 0xFFFFu));
            float g1 = bf16_to_f32((uint16_t)(ga[k] >> 16));
            float u0 = bf16_to_f32((uint16_t)(ua[k] & 0xFFFFu));
            float u1 = bf16_to_f32((uint16_t)(ua[k] >> 16));
            float s0 = fast_sig_bf16(g0), s1 = fast_sig_bf16(g1);
            ya[k] = f32x2_to_bf16x2_rn(g0 * s0 * u0, g1 * s1 * u1);
        }
        st_global_cs_v4(&yp[i], make_uint4(ya[0], ya[1], ya[2], ya[3]));
    }
}

// 2. BF16 lean backward: gu [M, 2*H] + dy [M, H] -> yr [M, H] + dgu [M, 2*H]
extern "C" __global__ void swiglu_bwd_bf16_cat(
    const uint4* __restrict__ gu, const uint4* __restrict__ dy,
    uint4* __restrict__ yr, uint4* __restrict__ dgu, int H8)
{
    int row = blockIdx.x;
    const uint4* gp = gu + (size_t)row * (size_t)(2 * H8);
    const uint4* up = gp + H8;
    const uint4* dp = dy + (size_t)row * (size_t)H8;
    uint4* yrp = yr + (size_t)row * (size_t)H8;
    uint4* dgp = dgu + (size_t)row * (size_t)(2 * H8);
    uint4* dup = dgp + H8;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 g = __ldg(&gp[i]), u = __ldg(&up[i]), d = __ldg(&dp[i]);
        uint32_t ga[4] = {g.x, g.y, g.z, g.w};
        uint32_t ua[4] = {u.x, u.y, u.z, u.w};
        uint32_t da[4] = {d.x, d.y, d.z, d.w};
        uint32_t yo[4], dgo[4], duo[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0 = bf16_to_f32((uint16_t)(ga[k] & 0xFFFFu));
            float g1 = bf16_to_f32((uint16_t)(ga[k] >> 16));
            float u0 = bf16_to_f32((uint16_t)(ua[k] & 0xFFFFu));
            float u1 = bf16_to_f32((uint16_t)(ua[k] >> 16));
            float d0 = bf16_to_f32((uint16_t)(da[k] & 0xFFFFu));
            float d1 = bf16_to_f32((uint16_t)(da[k] >> 16));
            float s0 = fast_sig_bf16(g0), s1 = fast_sig_bf16(g1);
            float sg0 = g0 * s0, sg1 = g1 * s1;
            yo[k]  = f32x2_to_bf16x2_rn(sg0 * u0, sg1 * u1);
            dgo[k] = f32x2_to_bf16x2_rn(d0 * u0 * s0 * fmaf(g0, 1.0f - s0, 1.0f),
                                        d1 * u1 * s1 * fmaf(g1, 1.0f - s1, 1.0f));
            duo[k] = f32x2_to_bf16x2_rn(d0 * sg0, d1 * sg1);
        }
        st_global_cs_v4(&yrp[i], make_uint4(yo[0], yo[1], yo[2], yo[3]));
        st_global_cs_v4(&dgp[i], make_uint4(dgo[0], dgo[1], dgo[2], dgo[3]));
        st_global_cs_v4(&dup[i], make_uint4(duo[0], duo[1], duo[2], duo[3]));
    }
}

// 3. BF16 separate g [M, H], u [M, H] -> y [M, H]
extern "C" __global__ void swiglu_fwd_bf16_sep(
    const uint4* __restrict__ g_in, const uint4* __restrict__ u_in,
    uint4* __restrict__ y, int H8)
{
    int row = blockIdx.x;
    size_t off = (size_t)row * (size_t)H8;
    const uint4* gp = g_in + off;
    const uint4* up = u_in + off;
    uint4* yp = y + off;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 g = __ldg(&gp[i]), u = __ldg(&up[i]);
        uint32_t ga[4] = {g.x, g.y, g.z, g.w};
        uint32_t ua[4] = {u.x, u.y, u.z, u.w};
        uint32_t ya[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0 = bf16_to_f32((uint16_t)(ga[k] & 0xFFFFu));
            float g1 = bf16_to_f32((uint16_t)(ga[k] >> 16));
            float u0 = bf16_to_f32((uint16_t)(ua[k] & 0xFFFFu));
            float u1 = bf16_to_f32((uint16_t)(ua[k] >> 16));
            float s0 = fast_sig_bf16(g0), s1 = fast_sig_bf16(g1);
            ya[k] = f32x2_to_bf16x2_rn(g0 * s0 * u0, g1 * s1 * u1);
        }
        st_global_cs_v4(&yp[i], make_uint4(ya[0], ya[1], ya[2], ya[3]));
    }
}

// 4. BF16 separate backward: g, u, dy -> yr, dg, du
extern "C" __global__ void swiglu_bwd_bf16_sep(
    const uint4* __restrict__ g_in, const uint4* __restrict__ u_in, const uint4* __restrict__ dy,
    uint4* __restrict__ yr, uint4* __restrict__ dg, uint4* __restrict__ du, int H8)
{
    int row = blockIdx.x;
    size_t off = (size_t)row * (size_t)H8;
    const uint4* gp = g_in + off;
    const uint4* up = u_in + off;
    const uint4* dp = dy + off;
    uint4* yrp = yr + off;
    uint4* dgp = dg + off;
    uint4* dup = du + off;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 g = __ldg(&gp[i]), u = __ldg(&up[i]), d = __ldg(&dp[i]);
        uint32_t ga[4] = {g.x, g.y, g.z, g.w};
        uint32_t ua[4] = {u.x, u.y, u.z, u.w};
        uint32_t da[4] = {d.x, d.y, d.z, d.w};
        uint32_t yo[4], dgo[4], duo[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0 = bf16_to_f32((uint16_t)(ga[k] & 0xFFFFu));
            float g1 = bf16_to_f32((uint16_t)(ga[k] >> 16));
            float u0 = bf16_to_f32((uint16_t)(ua[k] & 0xFFFFu));
            float u1 = bf16_to_f32((uint16_t)(ua[k] >> 16));
            float d0 = bf16_to_f32((uint16_t)(da[k] & 0xFFFFu));
            float d1 = bf16_to_f32((uint16_t)(da[k] >> 16));
            float s0 = fast_sig_bf16(g0), s1 = fast_sig_bf16(g1);
            float sg0 = g0 * s0, sg1 = g1 * s1;
            yo[k]  = f32x2_to_bf16x2_rn(sg0 * u0, sg1 * u1);
            dgo[k] = f32x2_to_bf16x2_rn(d0 * u0 * s0 * fmaf(g0, 1.0f - s0, 1.0f),
                                        d1 * u1 * s1 * fmaf(g1, 1.0f - s1, 1.0f));
            duo[k] = f32x2_to_bf16x2_rn(d0 * sg0, d1 * sg1);
        }
        st_global_cs_v4(&yrp[i], make_uint4(yo[0], yo[1], yo[2], yo[3]));
        st_global_cs_v4(&dgp[i], make_uint4(dgo[0], dgo[1], dgo[2], dgo[3]));
        st_global_cs_v4(&dup[i], make_uint4(duo[0], duo[1], duo[2], duo[3]));
    }
}

// 5. FP32 fused gate_up [M, 2*H] -> y [M, H] (H % 4 == 0)
extern "C" __global__ void swiglu_fwd_f32_cat(
    const float4* __restrict__ gu, float4* __restrict__ y, int H4)
{
    int row = blockIdx.x;
    const float4* gp = gu + (size_t)row * (size_t)(2 * H4);
    const float4* up = gp + H4;
    float4* yp = y + (size_t)row * (size_t)H4;
    for (int i = threadIdx.x; i < H4; i += blockDim.x) {
        float4 g = __ldg(&gp[i]), u = __ldg(&up[i]);
        yp[i] = make_float4(
            g.x * exact_sig_f32(g.x) * u.x,
            g.y * exact_sig_f32(g.y) * u.y,
            g.z * exact_sig_f32(g.z) * u.z,
            g.w * exact_sig_f32(g.w) * u.w
        );
    }
}

// 6. FP32 lean backward: gu [M, 2*H] + dy [M, H] -> yr [M, H] + dgu [M, 2*H]
extern "C" __global__ void swiglu_bwd_f32_cat(
    const float4* __restrict__ gu, const float4* __restrict__ dy,
    float4* __restrict__ yr, float4* __restrict__ dgu, int H4)
{
    int row = blockIdx.x;
    const float4* gp = gu + (size_t)row * (size_t)(2 * H4);
    const float4* up = gp + H4;
    const float4* dp = dy + (size_t)row * (size_t)H4;
    float4* yrp = yr + (size_t)row * (size_t)H4;
    float4* dgp = dgu + (size_t)row * (size_t)(2 * H4);
    float4* dup = dgp + H4;
    for (int i = threadIdx.x; i < H4; i += blockDim.x) {
        float4 g = __ldg(&gp[i]), u = __ldg(&up[i]), d = __ldg(&dp[i]);
        float sx = exact_sig_f32(g.x), sy = exact_sig_f32(g.y), sz = exact_sig_f32(g.z), sw = exact_sig_f32(g.w);
        float gx = g.x * sx, gy = g.y * sy, gz = g.z * sz, gw = g.w * sw;
        yrp[i] = make_float4(gx * u.x, gy * u.y, gz * u.z, gw * u.w);
        dgp[i] = make_float4(
            d.x * u.x * sx * fmaf(g.x, 1.0f - sx, 1.0f),
            d.y * u.y * sy * fmaf(g.y, 1.0f - sy, 1.0f),
            d.z * u.z * sz * fmaf(g.z, 1.0f - sz, 1.0f),
            d.w * u.w * sw * fmaf(g.w, 1.0f - sw, 1.0f)
        );
        dup[i] = make_float4(d.x * gx, d.y * gy, d.z * gz, d.w * gw);
    }
}

// 7. FP32 separate g, u -> y
extern "C" __global__ void swiglu_fwd_f32_sep(
    const float4* __restrict__ g_in, const float4* __restrict__ u_in,
    float4* __restrict__ y, int H4)
{
    int row = blockIdx.x;
    size_t off = (size_t)row * (size_t)H4;
    const float4* gp = g_in + off;
    const float4* up = u_in + off;
    float4* yp = y + off;
    for (int i = threadIdx.x; i < H4; i += blockDim.x) {
        float4 g = __ldg(&gp[i]), u = __ldg(&up[i]);
        yp[i] = make_float4(
            g.x * exact_sig_f32(g.x) * u.x,
            g.y * exact_sig_f32(g.y) * u.y,
            g.z * exact_sig_f32(g.z) * u.z,
            g.w * exact_sig_f32(g.w) * u.w
        );
    }
}

// 8. FP32 separate backward: g, u, dy -> yr, dg, du
extern "C" __global__ void swiglu_bwd_f32_sep(
    const float4* __restrict__ g_in, const float4* __restrict__ u_in, const float4* __restrict__ dy,
    float4* __restrict__ yr, float4* __restrict__ dg, float4* __restrict__ du, int H4)
{
    int row = blockIdx.x;
    size_t off = (size_t)row * (size_t)H4;
    const float4* gp = g_in + off;
    const float4* up = u_in + off;
    const float4* dp = dy + off;
    float4* yrp = yr + off;
    float4* dgp = dg + off;
    float4* dup = du + off;
    for (int i = threadIdx.x; i < H4; i += blockDim.x) {
        float4 g = __ldg(&gp[i]), u = __ldg(&up[i]), d = __ldg(&dp[i]);
        float sx = exact_sig_f32(g.x), sy = exact_sig_f32(g.y), sz = exact_sig_f32(g.z), sw = exact_sig_f32(g.w);
        float gx = g.x * sx, gy = g.y * sy, gz = g.z * sz, gw = g.w * sw;
        yrp[i] = make_float4(gx * u.x, gy * u.y, gz * u.z, gw * u.w);
        dgp[i] = make_float4(
            d.x * u.x * sx * fmaf(g.x, 1.0f - sx, 1.0f),
            d.y * u.y * sy * fmaf(g.y, 1.0f - sy, 1.0f),
            d.z * u.z * sz * fmaf(g.z, 1.0f - sz, 1.0f),
            d.w * u.w * sw * fmaf(g.w, 1.0f - sw, 1.0f)
        );
        dup[i] = make_float4(d.x * gx, d.y * gy, d.z * gz, d.w * gw);
    }
}
"""

_FN_NAMES = (
    "swiglu_fwd_bf16_cat", "swiglu_bwd_bf16_cat",
    "swiglu_fwd_bf16_sep", "swiglu_bwd_bf16_sep",
    "swiglu_fwd_f32_cat",  "swiglu_bwd_f32_cat",
    "swiglu_fwd_f32_sep",  "swiglu_bwd_f32_sep",
)


def _get_fns(device):
    return cuda_rtc.load_module(_SWIGLU_CUDA_SRC, "swiglu_cuda_v2", _FN_NAMES, device=device, name="swiglu_cuda.cu")


def _block_threads(vec_cols):
    if vec_cols <= 1024:
        return max(32, ((vec_cols + 31) // 32) * 32)
    return 512


def _register_ops():
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "lean_swiglu_down_cuda_cat_fwd"):
        return True
    lib = torch.library

    # --- Full Fused BF16 MLP: cast+cat [w_gate; w_up] -> GEMM -> SwiGLU -> down_proj + FP32 dW ---
    @lib.custom_op("crowdgpt::lean_swiglu_mlp_cuda_bf16_fwd", mutates_args=())
    def _mlp_fwd(
        x: torch.Tensor, w_g: torch.Tensor, w_u: torch.Tensor, w_d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        hidden = w_g.shape[0]
        x2 = x.contiguous().view(-1, orig_shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        n_rows = x2.shape[0]
        w_gu = linear_cuda.pack_weights_bf16(w_g, w_u)
        with torch.amp.autocast("cuda", enabled=False):
            gu = F.linear(x2, w_gu)
        del w_gu
        y = torch.empty((n_rows, hidden), dtype=torch.bfloat16, device=x2.device)
        fns = _get_fns(x2.device)
        h8 = hidden // 8
        cuda_rtc.launch(fns["swiglu_fwd_bf16_cat"], n_rows, _block_threads(h8), gu, y, h8)
        w_db = linear_cuda.pack_weights_bf16(w_d)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(y, w_db)
        return out.view(*orig_shape[:-1], w_d.shape[0]), gu

    @_mlp_fwd.register_fake
    def _(x, w_g, w_u, w_d):
        n_rows = x.numel() // x.shape[-1]
        return (
            x.new_empty((*x.shape[:-1], w_d.shape[0]), dtype=torch.bfloat16),
            x.new_empty((n_rows, 2 * w_g.shape[0]), dtype=torch.bfloat16),
        )

    @lib.custom_op("crowdgpt::lean_swiglu_mlp_cuda_bf16_bwd", mutates_args=())
    def _mlp_bwd(
        dout: torch.Tensor, x: torch.Tensor, gu: torch.Tensor,
        w_g: torch.Tensor, w_u: torch.Tensor, w_d: torch.Tensor,
        need_x: bool, need_wg: bool, need_wu: bool, need_wd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        in_d = orig_shape[-1]
        hidden = w_g.shape[0]
        out_d = w_d.shape[0]
        n_rows = gu.shape[0]
        do2 = dout.contiguous().view(-1, out_d)
        if do2.dtype != torch.bfloat16:
            do2 = do2.to(torch.bfloat16)

        w_db = linear_cuda.pack_weights_bf16(w_d)
        with torch.amp.autocast("cuda", enabled=False):
            dy = (do2 @ w_db).contiguous()
        del w_db

        yr = torch.empty((n_rows, hidden), dtype=torch.bfloat16, device=gu.device)
        dgu = torch.empty_like(gu)
        fns = _get_fns(gu.device)
        h8 = hidden // 8
        cuda_rtc.launch(fns["swiglu_bwd_bf16_cat"], n_rows, _block_threads(h8), gu, dy, yr, dgu, h8)
        del dy

        if need_wd:
            dw_d = linear_cuda.gemm_tn_dw(do2, yr, out_d, 0, out_d, w_d.dtype)
        else:
            dw_d = w_d.new_empty((0,))
        del yr

        if need_x:
            w_gu = linear_cuda.pack_weights_bf16(w_g, w_u)
            with torch.amp.autocast("cuda", enabled=False):
                dx2 = dgu @ w_gu
            del w_gu
            dx = (dx2 if dx2.dtype == x.dtype else dx2.to(x.dtype)).view(orig_shape)
        else:
            dx = x.new_empty((0,))

        if need_wg or need_wu:
            x2 = x.contiguous().view(-1, in_d)
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            dw_g = linear_cuda.gemm_tn_dw(dgu, x2, hidden, 0, 2 * hidden, w_g.dtype) if need_wg else w_g.new_empty((0,))
            dw_u = linear_cuda.gemm_tn_dw(dgu, x2, hidden, hidden, 2 * hidden, w_u.dtype) if need_wu else w_u.new_empty((0,))
        else:
            dw_g, dw_u = w_g.new_empty((0,)), w_u.new_empty((0,))
        return dx, dw_g, dw_u, dw_d

    @_mlp_bwd.register_fake
    def _(dout, x, gu, w_g, w_u, w_d, need_x, need_wg, need_wu, need_wd):
        return (
            x.new_empty(x.shape if need_x else (0,)),
            w_g.new_empty(w_g.shape if need_wg else (0,)),
            w_u.new_empty(w_u.shape if need_wu else (0,)),
            w_d.new_empty(w_d.shape if need_wd else (0,)),
        )

    def _mlp_setup(ctx, inputs, output):
        x, w_g, w_u, w_d = inputs
        _out, gu = output
        ctx.mark_non_differentiable(gu)
        ctx.save_for_backward(x, gu.detach(), w_g, w_u, w_d)

    def _mlp_backward(ctx, dout, _dgu):
        x, gu, w_g, w_u, w_d = ctx.saved_tensors
        nx, ng, nu, nd = ctx.needs_input_grad
        dx, dw_g, dw_u, dw_d = torch.ops.crowdgpt.lean_swiglu_mlp_cuda_bf16_bwd(
            dout, x, gu, w_g, w_u, w_d, nx, ng, nu, nd,
        )
        return (
            dx if nx else None,
            dw_g if ng else None,
            dw_u if nu else None,
            dw_d if nd else None,
        )

    _mlp_fwd.register_autograd(_mlp_backward, setup_context=_mlp_setup)

    # --- Fused gate_up [..., 2*H] path ---
    @lib.custom_op("crowdgpt::lean_swiglu_down_cuda_cat_fwd", mutates_args=())
    def _cat_fwd(gu: torch.Tensor, w_d: torch.Tensor) -> torch.Tensor:
        orig_shape = gu.shape
        hidden = orig_shape[-1] // 2
        gu2 = gu.contiguous().view(-1, 2 * hidden)
        n_rows = gu2.shape[0]
        y = torch.empty((n_rows, hidden), dtype=gu2.dtype, device=gu2.device)
        fns = _get_fns(gu2.device)
        if gu2.dtype == torch.bfloat16:
            h8 = hidden // 8
            cuda_rtc.launch(fns["swiglu_fwd_bf16_cat"], n_rows, _block_threads(h8), gu2, y, h8)
            w_use = linear_cuda.pack_weights_bf16(w_d)
        else:
            h4 = hidden // 4
            cuda_rtc.launch(fns["swiglu_fwd_f32_cat"], n_rows, _block_threads(h4), gu2, y, h4)
            w_use = w_d if w_d.dtype == y.dtype else w_d.to(y.dtype)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(y, w_use)
        return out.view(*orig_shape[:-1], w_d.shape[0])

    @_cat_fwd.register_fake
    def _(gu, w_d):
        return gu.new_empty(*gu.shape[:-1], w_d.shape[0])

    @lib.custom_op("crowdgpt::lean_swiglu_down_cuda_cat_bwd", mutates_args=())
    def _cat_bwd(
        gu: torch.Tensor, w_d: torch.Tensor, dout: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = gu.shape
        hidden = orig_shape[-1] // 2
        out_d = w_d.shape[0]
        gu2 = gu.contiguous().view(-1, 2 * hidden)
        n_rows = gu2.shape[0]
        do2 = dout.contiguous().view(-1, out_d)
        if do2.dtype != gu2.dtype:
            do2 = do2.to(gu2.dtype)
        w_use = linear_cuda.pack_weights_bf16(w_d) if gu2.dtype == torch.bfloat16 else (
            w_d if w_d.dtype == gu2.dtype else w_d.to(gu2.dtype)
        )
        with torch.amp.autocast("cuda", enabled=False):
            dy = (do2 @ w_use).contiguous()
        del w_use
        yr = torch.empty((n_rows, hidden), dtype=gu2.dtype, device=gu2.device)
        dgu = torch.empty_like(gu2)
        fns = _get_fns(gu2.device)
        if gu2.dtype == torch.bfloat16:
            h8 = hidden // 8
            cuda_rtc.launch(fns["swiglu_bwd_bf16_cat"], n_rows, _block_threads(h8), gu2, dy, yr, dgu, h8)
        else:
            h4 = hidden // 4
            cuda_rtc.launch(fns["swiglu_bwd_f32_cat"], n_rows, _block_threads(h4), gu2, dy, yr, dgu, h4)
        del dy
        dw = linear_cuda.gemm_tn_dw(do2, yr, out_d, 0, out_d, w_d.dtype)
        return dgu.view(orig_shape), dw

    @_cat_bwd.register_fake
    def _(gu, w_d, dout):
        return gu.new_empty(gu.shape), w_d.new_empty(w_d.shape)

    def _cat_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _cat_backward(ctx, dout):
        dgu, dw = torch.ops.crowdgpt.lean_swiglu_down_cuda_cat_bwd(*ctx.saved_tensors, dout)
        return (
            dgu if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
        )

    _cat_fwd.register_autograd(_cat_backward, setup_context=_cat_setup)

    # --- Separate (g, u) [..., H] path (no weight torch.cat; works for v1.6 & v1.7) ---
    @lib.custom_op("crowdgpt::lean_swiglu_down_cuda_sep_fwd", mutates_args=())
    def _sep_fwd(g: torch.Tensor, u: torch.Tensor, w_d: torch.Tensor) -> torch.Tensor:
        orig_shape = g.shape
        hidden = orig_shape[-1]
        g2 = g.contiguous().view(-1, hidden)
        u2 = u.contiguous().view(-1, hidden)
        n_rows = g2.shape[0]
        y = torch.empty_like(g2)
        fns = _get_fns(g2.device)
        if g2.dtype == torch.bfloat16:
            h8 = hidden // 8
            cuda_rtc.launch(fns["swiglu_fwd_bf16_sep"], n_rows, _block_threads(h8), g2, u2, y, h8)
            w_use = linear_cuda.pack_weights_bf16(w_d)
        else:
            h4 = hidden // 4
            cuda_rtc.launch(fns["swiglu_fwd_f32_sep"], n_rows, _block_threads(h4), g2, u2, y, h4)
            w_use = w_d if w_d.dtype == y.dtype else w_d.to(y.dtype)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(y, w_use)
        return out.view(*orig_shape[:-1], w_d.shape[0])

    @_sep_fwd.register_fake
    def _(g, u, w_d):
        return g.new_empty(*g.shape[:-1], w_d.shape[0])

    @lib.custom_op("crowdgpt::lean_swiglu_down_cuda_sep_bwd", mutates_args=())
    def _sep_bwd(
        g: torch.Tensor, u: torch.Tensor, w_d: torch.Tensor, dout: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = g.shape
        hidden = orig_shape[-1]
        out_d = w_d.shape[0]
        g2 = g.contiguous().view(-1, hidden)
        u2 = u.contiguous().view(-1, hidden)
        n_rows = g2.shape[0]
        do2 = dout.contiguous().view(-1, out_d)
        if do2.dtype != g2.dtype:
            do2 = do2.to(g2.dtype)
        w_use = linear_cuda.pack_weights_bf16(w_d) if g2.dtype == torch.bfloat16 else (
            w_d if w_d.dtype == g2.dtype else w_d.to(g2.dtype)
        )
        with torch.amp.autocast("cuda", enabled=False):
            dy = (do2 @ w_use).contiguous()
        del w_use
        yr = torch.empty_like(g2)
        dg = torch.empty_like(g2)
        du = torch.empty_like(u2)
        fns = _get_fns(g2.device)
        if g2.dtype == torch.bfloat16:
            h8 = hidden // 8
            cuda_rtc.launch(fns["swiglu_bwd_bf16_sep"], n_rows, _block_threads(h8), g2, u2, dy, yr, dg, du, h8)
        else:
            h4 = hidden // 4
            cuda_rtc.launch(fns["swiglu_bwd_f32_sep"], n_rows, _block_threads(h4), g2, u2, dy, yr, dg, du, h4)
        del dy
        dw = linear_cuda.gemm_tn_dw(do2, yr, out_d, 0, out_d, w_d.dtype)
        return dg.view(orig_shape), du.view(orig_shape), dw

    @_sep_bwd.register_fake
    def _(g, u, w_d, dout):
        return g.new_empty(g.shape), u.new_empty(u.shape), w_d.new_empty(w_d.shape)

    def _sep_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _sep_backward(ctx, dout):
        dg, du, dw = torch.ops.crowdgpt.lean_swiglu_down_cuda_sep_bwd(*ctx.saved_tensors, dout)
        return (
            dg if ctx.needs_input_grad[0] else None,
            du if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
        )

    _sep_fwd.register_autograd(_sep_backward, setup_context=_sep_setup)
    return True


try:
    _SWIGLU_CUDA_OK = bool(
        hasattr(torch.library, "custom_op")
        and _register_ops()
    )
except Exception as _sw_cuda_exc:  # pragma: no cover
    log.debug(f"swiglu_cuda unavailable: {_sw_cuda_exc}")
    _SWIGLU_CUDA_OK = False


def _env_disabled():
    return not envvars.env_flag("CROWDGPT_LEAN_SWIGLU_CUDA", True)


def can_plan(cfg, act_bytes, *, is_cuda=False, device=None):
    """True when the activation-lean CUDA SwiGLU+Down kernel will cover a planned CUDA run."""
    if not is_cuda or not _SWIGLU_CUDA_OK or _env_disabled() or not cuda_rtc.is_available(device):
        return False
    if int(act_bytes or 0) not in (2, 4):
        return False
    if not isinstance(cfg, dict):
        return False
    try:
        h_mlp = int(cfg.get("mlpHidden", 4352))
    except (TypeError, ValueError):
        return False
    return h_mlp >= 8 and h_mlp % 8 == 0


def can_use(h, down_mod):
    """True when the activation-lean CUDA SwiGLU+Down kernel covers ``(h, down_mod)``."""
    if not _SWIGLU_CUDA_OK or _env_disabled():
        return False
    if type(down_mod) is not nn.Linear or down_mod.bias is not None:
        return False
    if h.device.type != "cuda" or not cuda_rtc.is_available(h.device):
        return False
    if h.numel() <= 0:
        return False
    w = down_mod.weight
    if w.device != h.device or w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] < 8 or (w.shape[1] % 8) != 0:
        return False
    if w.dtype not in (torch.float32, torch.bfloat16):
        return False
    if torch.is_autocast_enabled("cuda"):
        ac_dt = torch.get_autocast_dtype("cuda")
        if ac_dt not in (torch.bfloat16, torch.float32):
            return False
    elif h.dtype not in (torch.bfloat16, torch.float32):
        return False
    return True


def can_use_mlp_bf16(h, gate_mod, up_mod, down_mod):
    """True when the full fused BF16 MLP op covers ``(h, gate_mod, up_mod, down_mod)``."""
    if not can_use(h, down_mod):
        return False
    if type(gate_mod) is not nn.Linear or gate_mod.bias is not None:
        return False
    if type(up_mod) is not nn.Linear or up_mod.bias is not None:
        return False
    if not linear_cuda.can_use_bf16(h, gate_mod.weight, up_mod.weight):
        return False
    return (
        gate_mod.weight.shape == up_mod.weight.shape
        and down_mod.weight.shape[1] == gate_mod.weight.shape[0]
        and (down_mod.weight.shape[0] % 8) == 0
    )


def forward_mlp(x, w_gate, w_up, w_down):
    """Fused BF16 SwiGLU MLP without FP32 weight ``torch.cat`` or BF16 ``dW`` casts."""
    out, _ = torch.ops.crowdgpt.lean_swiglu_mlp_cuda_bf16_fwd(x, w_gate, w_up, w_down)
    return out


def forward_cat(gu, w_down):
    """Compute ``F.linear(F.silu(g) * u, w_down)`` from concatenated ``gu = [g, u]``."""
    return torch.ops.crowdgpt.lean_swiglu_down_cuda_cat_fwd(gu, w_down)


def forward_sep(g, u, w_down):
    """Compute ``F.linear(F.silu(g) * u, w_down)`` from separate ``(g, u)`` without saving ``y``."""
    return torch.ops.crowdgpt.lean_swiglu_down_cuda_sep_fwd(g, u, w_down)
