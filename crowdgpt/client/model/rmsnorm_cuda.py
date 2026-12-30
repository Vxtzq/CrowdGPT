"""Zero-dependency fused CUDA/PTX RMSNorm v2 (+ Loop-FiLM, optional residual add & BF16 output).

In Crowd-v1.7, the residual stream stays FP32 across all 28 effective blocks while all
downstream projections consume BF16 under autocast. PyTorch eager ``F.rms_norm`` takes
~4.17 ms/call (~233 ms/step), while TorchInductor generates double HBM reads, 4x redundant
``rstd`` loads, and a 258-barrier scalar-SMEM ``dw`` kernel.

This v2 module compiles persistent 128-bit CUDA/PTX kernels via ``cuda_rtc`` (active in
BOTH Eager and ``torch.compile`` with zero graph breaks):
  - **Persistent Forward (`grid = min(M, num_SMs * 4)`, 192 threads = 6 full warps for D=1536):**
    holds ``w * (1 + scale_mod)`` in 8 FP32 registers across ~57 rows, reads ``x`` (and
    optional BF16/FP32 residual ``sub_out``) ONCE, uses double-buffered ``sm[2][6]`` (2
    barriers/row), and optionally writes BF16 ``y`` directly (halving output HBM & saved acts).
  - **Persistent Deterministic Backward:** accepts BF16 or FP32 ``dy``, computes ``dx`` (and
    fused ``dx_prev = dx_new + dx_norm`` + BF16 ``d_sub`` for residual blocks) plus
    register-accumulated deterministic ``dw_part [G, D]`` in ONE pass with 2 barriers/row
    (zero ``atomicAdd``).

Disable via ``CROWDGPT_RMSNORM_CUDA=0`` to force PyTorch ``F.rms_norm`` on CUDA.
"""
import logging
from typing import Optional

import torch

from crowdgpt.client.core import envvars
from crowdgpt.client.model import cuda_rtc

log = logging.getLogger("client")

_RMSNORM_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;

__device__ __forceinline__ float exact_rsqrt(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r * fmaf(-0.5f * x, r * r, 1.5f);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    }
    return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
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

__device__ __forceinline__ float4 load_f4_from_bf16(const uint2* p) {
    uint2 v = __ldg(p);
    return make_float4(
        __uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u)
    );
}

__device__ __forceinline__ void store_f4_to_bf16(uint2* p, float4 v) {
    uint2 out = make_uint2(f32x2_to_bf16x2_rn(v.x, v.y), f32x2_to_bf16x2_rn(v.z, v.w));
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(out.x), "r"(out.y) : "memory");
}

// 1. Persistent D=1536 forward (optional BF16 output), double-buffered sm[2][6] -> 2 barriers/row!
extern "C" __global__ void __launch_bounds__(192, 4)
rmsnorm_fwd_v2_d1536(
    const float4* __restrict__ x,      // [M, 384] fp32
    const float4* __restrict__ w,      // [384] fp32
    const float4* __restrict__ smod,   // [384] fp32 or dummy
    void* __restrict__ y,              // [M, 1536] fp32 or bf16
    float* __restrict__ rstd_out,      // [M] fp32
    int M, float eps, int has_mod, int out_bf16
) {
    constexpr float INV_D = 1.0f / 1536.0f;
    __shared__ float sm[2][6];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float4 w0 = __ldg(&w[tid]);
    float4 w1 = __ldg(&w[tid + 192]);
    if (has_mod) {
        float4 m0 = __ldg(&smod[tid]);
        float4 m1 = __ldg(&smod[tid + 192]);
        w0 = make_float4(w0.x * (1.0f + m0.x), w0.y * (1.0f + m0.y), w0.z * (1.0f + m0.z), w0.w * (1.0f + m0.w));
        w1 = make_float4(w1.x * (1.0f + m1.x), w1.y * (1.0f + m1.y), w1.z * (1.0f + m1.z), w1.w * (1.0f + m1.w));
    }

    int buf = 0;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const size_t base = (size_t)row * 384;
        float4 x0 = __ldg(&x[base + tid]);
        float4 x1 = __ldg(&x[base + tid + 192]);
        float ss = warp_sum(dot4(x0, x0) + dot4(x1, x1));
        if (lane == 0) sm[buf][wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 6) ? sm[buf][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            }
            if (lane == 0) {
                float r = exact_rsqrt(fmaf(tot, INV_D, eps));
                sm[buf][0] = r;
                rstd_out[row] = r;
            }
        }
        __syncthreads();
        const float rstd = sm[buf][0];
        float4 y0 = make_float4(x0.x * rstd * w0.x, x0.y * rstd * w0.y, x0.z * rstd * w0.z, x0.w * rstd * w0.w);
        float4 y1 = make_float4(x1.x * rstd * w1.x, x1.y * rstd * w1.y, x1.z * rstd * w1.z, x1.w * rstd * w1.w);
        if (!out_bf16) {
            float4* yp = reinterpret_cast<float4*>(y) + base;
            yp[tid] = y0;
            yp[tid + 192] = y1;
        } else {
            uint2* yp = reinterpret_cast<uint2*>(y) + base;
            store_f4_to_bf16(&yp[tid], y0);
            store_f4_to_bf16(&yp[tid + 192], y1);
        }
        buf ^= 1;
    }
}

// 2. Persistent D=1536 backward (accepts FP32 or BF16 dy!), 2 barriers/row!
extern "C" __global__ void __launch_bounds__(192, 4)
rmsnorm_bwd_v2_d1536(
    const void* __restrict__ dy,        // [M, 1536] fp32 or bf16
    const float4* __restrict__ x,       // [M, 384] fp32
    const float4* __restrict__ w,       // [384] fp32
    const float4* __restrict__ smod,    // [384] fp32 or dummy
    const float* __restrict__ rstd_in,  // [M] fp32
    float4* __restrict__ dx,            // [M, 384] fp32
    float4* __restrict__ dw_part,       // [G, 384] fp32
    int M, int has_mod, int dy_bf16
) {
    constexpr float INV_D = 1.0f / 1536.0f;
    __shared__ float sm[2][6];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float4 w0 = __ldg(&w[tid]);
    float4 w1 = __ldg(&w[tid + 192]);
    if (has_mod) {
        float4 m0 = __ldg(&smod[tid]);
        float4 m1 = __ldg(&smod[tid + 192]);
        w0 = make_float4(w0.x * (1.0f + m0.x), w0.y * (1.0f + m0.y), w0.z * (1.0f + m0.z), w0.w * (1.0f + m0.w));
        w1 = make_float4(w1.x * (1.0f + m1.x), w1.y * (1.0f + m1.y), w1.z * (1.0f + m1.z), w1.w * (1.0f + m1.w));
    }
    float4 dwa0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dwa1 = make_float4(0.f, 0.f, 0.f, 0.f);

    int buf = 0;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const size_t base = (size_t)row * 384;
        const float rstd = __ldg(&rstd_in[row]);
        float4 dy0, dy1;
        if (!dy_bf16) {
            const float4* dyp = reinterpret_cast<const float4*>(dy) + base;
            dy0 = __ldg(&dyp[tid]);
            dy1 = __ldg(&dyp[tid + 192]);
        } else {
            const uint2* dyp = reinterpret_cast<const uint2*>(dy) + base;
            dy0 = load_f4_from_bf16(&dyp[tid]);
            dy1 = load_f4_from_bf16(&dyp[tid + 192]);
        }
        float4 x0 = __ldg(&x[base + tid]);
        float4 x1 = __ldg(&x[base + tid + 192]);

        float4 xn0 = make_float4(x0.x * rstd, x0.y * rstd, x0.z * rstd, x0.w * rstd);
        float4 xn1 = make_float4(x1.x * rstd, x1.y * rstd, x1.z * rstd, x1.w * rstd);
        dwa0 = make_float4(fmaf(dy0.x, xn0.x, dwa0.x), fmaf(dy0.y, xn0.y, dwa0.y),
                           fmaf(dy0.z, xn0.z, dwa0.z), fmaf(dy0.w, xn0.w, dwa0.w));
        dwa1 = make_float4(fmaf(dy1.x, xn1.x, dwa1.x), fmaf(dy1.y, xn1.y, dwa1.y),
                           fmaf(dy1.z, xn1.z, dwa1.z), fmaf(dy1.w, xn1.w, dwa1.w));

        float4 g0 = make_float4(dy0.x * w0.x, dy0.y * w0.y, dy0.z * w0.z, dy0.w * w0.w);
        float4 g1 = make_float4(dy1.x * w1.x, dy1.y * w1.y, dy1.z * w1.z, dy1.w * w1.w);
        float dt = warp_sum(dot4(g0, xn0) + dot4(g1, xn1));
        if (lane == 0) sm[buf][wid] = dt;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 6) ? sm[buf][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            }
            if (lane == 0) sm[buf][0] = tot * INV_D;
        }
        __syncthreads();
        const float c = sm[buf][0];
        dx[base + tid] = make_float4(
            rstd * fmaf(-c, xn0.x, g0.x), rstd * fmaf(-c, xn0.y, g0.y),
            rstd * fmaf(-c, xn0.z, g0.z), rstd * fmaf(-c, xn0.w, g0.w)
        );
        dx[base + tid + 192] = make_float4(
            rstd * fmaf(-c, xn1.x, g1.x), rstd * fmaf(-c, xn1.y, g1.y),
            rstd * fmaf(-c, xn1.z, g1.z), rstd * fmaf(-c, xn1.w, g1.w)
        );
        buf ^= 1;
    }

    const size_t pbase = (size_t)blockIdx.x * 384;
    dw_part[pbase + tid]       = dwa0;
    dw_part[pbase + tid + 192] = dwa1;
}

// 3. Fused Residual-Add + RMSNorm persistent D=1536 forward:
//    x_new = x + sub_out (fp32), y = rmsnorm(x_new, w*(1+smod)) (fp32 or bf16), 1 HBM read!
extern "C" __global__ void __launch_bounds__(192, 4)
rmsnorm_res_fwd_v2_d1536(
    const float4* __restrict__ x,       // [M, 384] fp32
    const void* __restrict__ sub_out,   // [M, 1536] fp32 or bf16
    const float4* __restrict__ w,       // [384] fp32
    const float4* __restrict__ smod,    // [384] fp32 or dummy
    float4* __restrict__ x_new,         // [M, 384] fp32
    void* __restrict__ y,               // [M, 1536] fp32 or bf16
    float* __restrict__ rstd_out,       // [M] fp32
    int M, float eps, int has_mod, int sub_bf16, int out_bf16
) {
    constexpr float INV_D = 1.0f / 1536.0f;
    __shared__ float sm[2][6];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float4 w0 = __ldg(&w[tid]);
    float4 w1 = __ldg(&w[tid + 192]);
    if (has_mod) {
        float4 m0 = __ldg(&smod[tid]);
        float4 m1 = __ldg(&smod[tid + 192]);
        w0 = make_float4(w0.x * (1.0f + m0.x), w0.y * (1.0f + m0.y), w0.z * (1.0f + m0.z), w0.w * (1.0f + m0.w));
        w1 = make_float4(w1.x * (1.0f + m1.x), w1.y * (1.0f + m1.y), w1.z * (1.0f + m1.z), w1.w * (1.0f + m1.w));
    }

    int buf = 0;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const size_t base = (size_t)row * 384;
        float4 x0 = __ldg(&x[base + tid]);
        float4 x1 = __ldg(&x[base + tid + 192]);
        float4 s0, s1;
        if (!sub_bf16) {
            const float4* sp = reinterpret_cast<const float4*>(sub_out) + base;
            s0 = __ldg(&sp[tid]);
            s1 = __ldg(&sp[tid + 192]);
        } else {
            const uint2* sp = reinterpret_cast<const uint2*>(sub_out) + base;
            s0 = load_f4_from_bf16(&sp[tid]);
            s1 = load_f4_from_bf16(&sp[tid + 192]);
        }
        float4 h0 = make_float4(x0.x + s0.x, x0.y + s0.y, x0.z + s0.z, x0.w + s0.w);
        float4 h1 = make_float4(x1.x + s1.x, x1.y + s1.y, x1.z + s1.z, x1.w + s1.w);
        x_new[base + tid]       = h0;
        x_new[base + tid + 192] = h1;

        float ss = warp_sum(dot4(h0, h0) + dot4(h1, h1));
        if (lane == 0) sm[buf][wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 6) ? sm[buf][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            }
            if (lane == 0) {
                float r = exact_rsqrt(fmaf(tot, INV_D, eps));
                sm[buf][0] = r;
                rstd_out[row] = r;
            }
        }
        __syncthreads();
        const float rstd = sm[buf][0];
        float4 y0 = make_float4(h0.x * rstd * w0.x, h0.y * rstd * w0.y, h0.z * rstd * w0.z, h0.w * rstd * w0.w);
        float4 y1 = make_float4(h1.x * rstd * w1.x, h1.y * rstd * w1.y, h1.z * rstd * w1.z, h1.w * rstd * w1.w);
        if (!out_bf16) {
            float4* yp = reinterpret_cast<float4*>(y) + base;
            yp[tid] = y0;
            yp[tid + 192] = y1;
        } else {
            uint2* yp = reinterpret_cast<uint2*>(y) + base;
            store_f4_to_bf16(&yp[tid], y0);
            store_f4_to_bf16(&yp[tid + 192], y1);
        }
        buf ^= 1;
    }
}

// 4. Fused Residual-Add + RMSNorm persistent D=1536 backward:
//    dx_tot = dx_new + d_rmsnorm(dy), writes FP32 dx_prev AND BF16/FP32 d_sub + dw_part in ONE pass!
extern "C" __global__ void __launch_bounds__(192, 4)
rmsnorm_res_bwd_v2_d1536(
    const float4* __restrict__ dx_new,  // [M, 384] fp32 or dummy
    const void* __restrict__ dy,        // [M, 1536] fp32 or bf16
    const float4* __restrict__ x_new,   // [M, 384] fp32
    const float4* __restrict__ w,       // [384] fp32
    const float4* __restrict__ smod,    // [384] fp32 or dummy
    const float* __restrict__ rstd_in,  // [M] fp32
    float4* __restrict__ dx_prev,       // [M, 384] fp32
    void* __restrict__ d_sub,           // [M, 1536] fp32 or bf16
    float4* __restrict__ dw_part,       // [G, 384] fp32
    int M, int has_mod, int has_dx_new, int dy_bf16, int sub_bf16
) {
    constexpr float INV_D = 1.0f / 1536.0f;
    __shared__ float sm[2][6];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float4 w0 = __ldg(&w[tid]);
    float4 w1 = __ldg(&w[tid + 192]);
    if (has_mod) {
        float4 m0 = __ldg(&smod[tid]);
        float4 m1 = __ldg(&smod[tid + 192]);
        w0 = make_float4(w0.x * (1.0f + m0.x), w0.y * (1.0f + m0.y), w0.z * (1.0f + m0.z), w0.w * (1.0f + m0.w));
        w1 = make_float4(w1.x * (1.0f + m1.x), w1.y * (1.0f + m1.y), w1.z * (1.0f + m1.z), w1.w * (1.0f + m1.w));
    }
    float4 dwa0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dwa1 = make_float4(0.f, 0.f, 0.f, 0.f);

    int buf = 0;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const size_t base = (size_t)row * 384;
        const float rstd = __ldg(&rstd_in[row]);
        float4 dy0, dy1;
        if (!dy_bf16) {
            const float4* dyp = reinterpret_cast<const float4*>(dy) + base;
            dy0 = __ldg(&dyp[tid]);
            dy1 = __ldg(&dyp[tid + 192]);
        } else {
            const uint2* dyp = reinterpret_cast<const uint2*>(dy) + base;
            dy0 = load_f4_from_bf16(&dyp[tid]);
            dy1 = load_f4_from_bf16(&dyp[tid + 192]);
        }
        float4 x0 = __ldg(&x_new[base + tid]);
        float4 x1 = __ldg(&x_new[base + tid + 192]);

        float4 xn0 = make_float4(x0.x * rstd, x0.y * rstd, x0.z * rstd, x0.w * rstd);
        float4 xn1 = make_float4(x1.x * rstd, x1.y * rstd, x1.z * rstd, x1.w * rstd);
        dwa0 = make_float4(fmaf(dy0.x, xn0.x, dwa0.x), fmaf(dy0.y, xn0.y, dwa0.y),
                           fmaf(dy0.z, xn0.z, dwa0.z), fmaf(dy0.w, xn0.w, dwa0.w));
        dwa1 = make_float4(fmaf(dy1.x, xn1.x, dwa1.x), fmaf(dy1.y, xn1.y, dwa1.y),
                           fmaf(dy1.z, xn1.z, dwa1.z), fmaf(dy1.w, xn1.w, dwa1.w));

        float4 g0 = make_float4(dy0.x * w0.x, dy0.y * w0.y, dy0.z * w0.z, dy0.w * w0.w);
        float4 g1 = make_float4(dy1.x * w1.x, dy1.y * w1.y, dy1.z * w1.z, dy1.w * w1.w);
        float dt = warp_sum(dot4(g0, xn0) + dot4(g1, xn1));
        if (lane == 0) sm[buf][wid] = dt;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 6) ? sm[buf][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            }
            if (lane == 0) sm[buf][0] = tot * INV_D;
        }
        __syncthreads();
        const float c = sm[buf][0];
        float4 out0 = make_float4(
            rstd * fmaf(-c, xn0.x, g0.x), rstd * fmaf(-c, xn0.y, g0.y),
            rstd * fmaf(-c, xn0.z, g0.z), rstd * fmaf(-c, xn0.w, g0.w)
        );
        float4 out1 = make_float4(
            rstd * fmaf(-c, xn1.x, g1.x), rstd * fmaf(-c, xn1.y, g1.y),
            rstd * fmaf(-c, xn1.z, g1.z), rstd * fmaf(-c, xn1.w, g1.w)
        );
        if (has_dx_new) {
            float4 dn0 = __ldg(&dx_new[base + tid]);
            float4 dn1 = __ldg(&dx_new[base + tid + 192]);
            out0 = make_float4(out0.x + dn0.x, out0.y + dn0.y, out0.z + dn0.z, out0.w + dn0.w);
            out1 = make_float4(out1.x + dn1.x, out1.y + dn1.y, out1.z + dn1.z, out1.w + dn1.w);
        }
        dx_prev[base + tid]       = out0;
        dx_prev[base + tid + 192] = out1;
        if (!sub_bf16) {
            float4* sp = reinterpret_cast<float4*>(d_sub) + base;
            sp[tid]       = out0;
            sp[tid + 192] = out1;
        } else {
            uint2* sp = reinterpret_cast<uint2*>(d_sub) + base;
            store_f4_to_bf16(&sp[tid], out0);
            store_f4_to_bf16(&sp[tid + 192], out1);
        }
        buf ^= 1;
    }

    const size_t pbase = (size_t)blockIdx.x * 384;
    dw_part[pbase + tid]       = dwa0;
    dw_part[pbase + tid + 192] = dwa1;
}

// 5. Generic FP32 forward for any D % 4 == 0 (D <= 1024, e.g., Engram D=512, v1.6 D=1024), optional BF16 out.
extern "C" __global__ void __launch_bounds__(256, 2)
rmsnorm_fwd_v2_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ w,
    const float4* __restrict__ smod,
    void* __restrict__ y,
    float* __restrict__ rstd_out,
    int M, int D4, float inv_d, float eps, int has_mod, int out_bf16
) {
    __shared__ float sm[2][8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float4 wv = (tid < D4) ? __ldg(&w[tid]) : make_float4(0.f, 0.f, 0.f, 0.f);
    if (has_mod && tid < D4) {
        float4 mv = __ldg(&smod[tid]);
        wv = make_float4(wv.x * (1.0f + mv.x), wv.y * (1.0f + mv.y), wv.z * (1.0f + mv.z), wv.w * (1.0f + mv.w));
    }

    int buf = 0;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const size_t base = (size_t)row * (size_t)D4;
        float4 xv = (tid < D4) ? __ldg(&x[base + tid]) : make_float4(0.f, 0.f, 0.f, 0.f);
        float ss = warp_sum((tid < D4) ? dot4(xv, xv) : 0.0f);
        if (lane == 0) sm[buf][wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? sm[buf][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            }
            if (lane == 0) {
                float r = exact_rsqrt(fmaf(tot, inv_d, eps));
                sm[buf][0] = r;
                rstd_out[row] = r;
            }
        }
        __syncthreads();
        if (tid < D4) {
            float rstd = sm[buf][0];
            float4 yv = make_float4(xv.x * rstd * wv.x, xv.y * rstd * wv.y, xv.z * rstd * wv.z, xv.w * rstd * wv.w);
            if (!out_bf16) {
                reinterpret_cast<float4*>(y)[base + tid] = yv;
            } else {
                store_f4_to_bf16(&reinterpret_cast<uint2*>(y)[base + tid], yv);
            }
        }
        buf ^= 1;
    }
}

// 6. Generic persistent backward for D4 <= 256 (D <= 1024), accepts FP32 or BF16 dy, 2 barriers/row!
extern "C" __global__ void __launch_bounds__(256, 2)
rmsnorm_bwd_v2_gen(
    const void* __restrict__ dy,
    const float4* __restrict__ x,
    const float4* __restrict__ w,
    const float4* __restrict__ smod,
    const float* __restrict__ rstd_in,
    float4* __restrict__ dx,
    float4* __restrict__ dw_part,
    int M, int D4, float inv_d, int has_mod, int dy_bf16
) {
    __shared__ float sm[2][8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float4 wv = (tid < D4) ? __ldg(&w[tid]) : make_float4(0.f, 0.f, 0.f, 0.f);
    if (has_mod && tid < D4) {
        float4 mv = __ldg(&smod[tid]);
        wv = make_float4(wv.x * (1.0f + mv.x), wv.y * (1.0f + mv.y), wv.z * (1.0f + mv.z), wv.w * (1.0f + mv.w));
    }
    float4 dwa = make_float4(0.f, 0.f, 0.f, 0.f);

    int buf = 0;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const size_t base = (size_t)row * (size_t)D4;
        const float rstd = __ldg(&rstd_in[row]);
        float4 xnv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 gv  = make_float4(0.f, 0.f, 0.f, 0.f);
        float dt = 0.0f;
        if (tid < D4) {
            float4 dyv = (!dy_bf16)
                ? __ldg(&reinterpret_cast<const float4*>(dy)[base + tid])
                : load_f4_from_bf16(&reinterpret_cast<const uint2*>(dy)[base + tid]);
            float4 xv = __ldg(&x[base + tid]);
            xnv = make_float4(xv.x * rstd, xv.y * rstd, xv.z * rstd, xv.w * rstd);
            dwa = make_float4(fmaf(dyv.x, xnv.x, dwa.x), fmaf(dyv.y, xnv.y, dwa.y),
                              fmaf(dyv.z, xnv.z, dwa.z), fmaf(dyv.w, xnv.w, dwa.w));
            gv = make_float4(dyv.x * wv.x, dyv.y * wv.y, dyv.z * wv.z, dyv.w * wv.w);
            dt = dot4(gv, xnv);
        }
        dt = warp_sum(dt);
        if (lane == 0) sm[buf][wid] = dt;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? sm[buf][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            }
            if (lane == 0) sm[buf][0] = tot * inv_d;
        }
        __syncthreads();
        if (tid < D4) {
            float c = sm[buf][0];
            dx[base + tid] = make_float4(
                rstd * fmaf(-c, xnv.x, gv.x), rstd * fmaf(-c, xnv.y, gv.y),
                rstd * fmaf(-c, xnv.z, gv.z), rstd * fmaf(-c, xnv.w, gv.w)
            );
        }
        buf ^= 1;
    }
    if (tid < D4) {
        dw_part[(size_t)blockIdx.x * (size_t)D4 + tid] = dwa;
    }
}
"""

_FN_NAMES = (
    "rmsnorm_fwd_v2_d1536", "rmsnorm_bwd_v2_d1536",
    "rmsnorm_res_fwd_v2_d1536", "rmsnorm_res_bwd_v2_d1536",
    "rmsnorm_fwd_v2_gen", "rmsnorm_bwd_v2_gen",
)
_SM_COUNT_CACHE = {}


def _get_fns(device):
    return cuda_rtc.load_module(_RMSNORM_CUDA_SRC, "rmsnorm_cuda_v2", _FN_NAMES, device=device, name="rmsnorm_cuda.cu")


def _get_num_sms(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = n
    return n


def _register_ops():
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "rmsnorm_cuda_fwd"):
        return True
    lib = torch.library

    # --- Standalone RMSNorm (optional BF16 output) ---
    @lib.custom_op("crowdgpt::rmsnorm_cuda_fwd", mutates_args=())
    def _fwd(
        x: torch.Tensor, w: torch.Tensor, scale_mod: Optional[torch.Tensor],
        eps: float, out_bf16: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().view(-1, D)
        M = x2.shape[0]
        w_c = w.contiguous()
        has_mod = 1 if scale_mod is not None else 0
        smod_c = scale_mod.contiguous().view(D) if has_mod else w_c
        y_dt = torch.bfloat16 if out_bf16 else torch.float32
        y = torch.empty((M, D), dtype=y_dt, device=x2.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x2.device)
        grid = min(M, max(1, _get_num_sms(x2.device) * 4))
        fns = _get_fns(x2.device)
        if D == 1536:
            cuda_rtc.launch(fns["rmsnorm_fwd_v2_d1536"], grid, 192, x2, w_c, smod_c, y, rstd, M, float(eps), has_mod, int(out_bf16))
        else:
            d4 = D // 4
            cuda_rtc.launch(fns["rmsnorm_fwd_v2_gen"], grid, 256, x2, w_c, smod_c, y, rstd, M, d4, 1.0 / float(D), float(eps), has_mod, int(out_bf16))
        return y.view(orig_shape), rstd

    @_fwd.register_fake
    def _(x, w, scale_mod, eps, out_bf16):
        M = x.numel() // x.shape[-1]
        y_dt = torch.bfloat16 if out_bf16 else torch.float32
        return x.new_empty(x.shape, dtype=y_dt), x.new_empty((M,), dtype=torch.float32)

    @lib.custom_op("crowdgpt::rmsnorm_cuda_bwd", mutates_args=())
    def _bwd(
        dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor,
        scale_mod: Optional[torch.Tensor], rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().view(-1, D)
        dy2 = dy.contiguous().view(-1, D)
        if dy2.dtype not in (torch.float32, torch.bfloat16):
            dy2 = dy2.float()
        dy_bf16 = 1 if dy2.dtype == torch.bfloat16 else 0
        M = x2.shape[0]
        w_c = w.contiguous()
        has_mod = 1 if scale_mod is not None else 0
        smod_c = scale_mod.contiguous().view(D) if has_mod else w_c
        dx = torch.empty_like(x2)
        grid = min(M, max(1, _get_num_sms(x2.device) * 4))
        dw_part = torch.empty((grid, D), dtype=torch.float32, device=x2.device)
        fns = _get_fns(x2.device)
        if D == 1536:
            cuda_rtc.launch(fns["rmsnorm_bwd_v2_d1536"], grid, 192, dy2, x2, w_c, smod_c, rstd, dx, dw_part, M, has_mod, dy_bf16)
        else:
            d4 = D // 4
            cuda_rtc.launch(fns["rmsnorm_bwd_v2_gen"], grid, 256, dy2, x2, w_c, smod_c, rstd, dx, dw_part, M, d4, 1.0 / float(D), has_mod, dy_bf16)
        dw_eff = dw_part.sum(dim=0)
        if has_mod:
            dw = dw_eff * (1.0 + smod_c)
            dmod = (dw_eff * w_c).view(scale_mod.shape)
        else:
            dw = dw_eff
            dmod = torch.empty((0,), dtype=torch.float32, device=x2.device)
        return dx.view(orig_shape), dw, dmod

    @_bwd.register_fake
    def _(dy, x, w, scale_mod, rstd):
        dmod = scale_mod.new_empty(scale_mod.shape) if scale_mod is not None else w.new_empty((0,))
        return x.new_empty(x.shape), w.new_empty(w.shape), dmod

    def _setup(ctx, inputs, output):
        x, w, scale_mod, _eps, _out_bf16 = inputs
        _, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.has_mod = scale_mod is not None
        if ctx.has_mod:
            ctx.save_for_backward(x, w, scale_mod, rstd.detach())
        else:
            ctx.save_for_backward(x, w, rstd.detach())

    def _backward(ctx, dy, _drstd):
        if ctx.has_mod:
            x, w, scale_mod, rstd = ctx.saved_tensors
        else:
            x, w, rstd = ctx.saved_tensors
            scale_mod = None
        dx, dw, dmod = torch.ops.crowdgpt.rmsnorm_cuda_bwd(dy, x, w, scale_mod, rstd)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            dmod if (ctx.has_mod and ctx.needs_input_grad[2]) else None,
            None, None,
        )

    _fwd.register_autograd(_backward, setup_context=_setup)

    # --- Fused Residual-Add + RMSNorm (D=1536, optional BF16 output) ---
    @lib.custom_op("crowdgpt::rmsnorm_res_cuda_fwd", mutates_args=())
    def _res_fwd(
        x: torch.Tensor, sub_out: torch.Tensor, w: torch.Tensor,
        scale_mod: Optional[torch.Tensor], eps: float, out_bf16: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().view(-1, D)
        s2 = sub_out.contiguous().view(-1, D)
        sub_bf16 = 1 if s2.dtype == torch.bfloat16 else 0
        M = x2.shape[0]
        w_c = w.contiguous()
        has_mod = 1 if scale_mod is not None else 0
        smod_c = scale_mod.contiguous().view(D) if has_mod else w_c
        x_new = torch.empty_like(x2)
        y_dt = torch.bfloat16 if out_bf16 else torch.float32
        y = torch.empty((M, D), dtype=y_dt, device=x2.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x2.device)
        grid = min(M, max(1, _get_num_sms(x2.device) * 4))
        fns = _get_fns(x2.device)
        cuda_rtc.launch(
            fns["rmsnorm_res_fwd_v2_d1536"], grid, 192,
            x2, s2, w_c, smod_c, x_new, y, rstd, M, float(eps), has_mod, sub_bf16, int(out_bf16),
        )
        return x_new.view(orig_shape), y.view(orig_shape), rstd

    @_res_fwd.register_fake
    def _(x, sub_out, w, scale_mod, eps, out_bf16):
        M = x.numel() // x.shape[-1]
        y_dt = torch.bfloat16 if out_bf16 else torch.float32
        return (
            x.new_empty(x.shape, dtype=torch.float32),
            x.new_empty(x.shape, dtype=y_dt),
            x.new_empty((M,), dtype=torch.float32),
        )

    @lib.custom_op("crowdgpt::rmsnorm_res_cuda_bwd", mutates_args=())
    def _res_bwd(
        dx_new: Optional[torch.Tensor], dy: torch.Tensor, x_new: torch.Tensor,
        w: torch.Tensor, scale_mod: Optional[torch.Tensor], rstd: torch.Tensor,
        sub_bf16: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x_new.shape
        D = orig_shape[-1]
        xn2 = x_new.contiguous().view(-1, D)
        M = xn2.shape[0]
        has_dx_new = 1 if dx_new is not None else 0
        dxn2 = dx_new.contiguous().view(-1, D) if has_dx_new else xn2
        dy2 = dy.contiguous().view(-1, D)
        if dy2.dtype not in (torch.float32, torch.bfloat16):
            dy2 = dy2.float()
        dy_bf16 = 1 if dy2.dtype == torch.bfloat16 else 0
        w_c = w.contiguous()
        has_mod = 1 if scale_mod is not None else 0
        smod_c = scale_mod.contiguous().view(D) if has_mod else w_c
        dx_prev = torch.empty_like(xn2)
        sub_dt = torch.bfloat16 if sub_bf16 else torch.float32
        d_sub = torch.empty((M, D), dtype=sub_dt, device=xn2.device)
        grid = min(M, max(1, _get_num_sms(xn2.device) * 4))
        dw_part = torch.empty((grid, D), dtype=torch.float32, device=xn2.device)
        fns = _get_fns(xn2.device)
        cuda_rtc.launch(
            fns["rmsnorm_res_bwd_v2_d1536"], grid, 192,
            dxn2, dy2, xn2, w_c, smod_c, rstd, dx_prev, d_sub, dw_part,
            M, has_mod, has_dx_new, dy_bf16, int(sub_bf16),
        )
        dw_eff = dw_part.sum(dim=0)
        if has_mod:
            dw = dw_eff * (1.0 + smod_c)
            dmod = (dw_eff * w_c).view(scale_mod.shape)
        else:
            dw = dw_eff
            dmod = torch.empty((0,), dtype=torch.float32, device=xn2.device)
        return dx_prev.view(orig_shape), d_sub.view(orig_shape), dw, dmod

    @_res_bwd.register_fake
    def _(dx_new, dy, x_new, w, scale_mod, rstd, sub_bf16):
        sub_dt = torch.bfloat16 if sub_bf16 else torch.float32
        dmod = scale_mod.new_empty(scale_mod.shape) if scale_mod is not None else w.new_empty((0,))
        return (
            x_new.new_empty(x_new.shape, dtype=torch.float32),
            x_new.new_empty(x_new.shape, dtype=sub_dt),
            w.new_empty(w.shape),
            dmod,
        )

    def _res_setup(ctx, inputs, output):
        _x, sub_out, w, scale_mod, _eps, _out_bf16 = inputs
        x_new, _y, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.has_mod = scale_mod is not None
        ctx.sub_bf16 = 1 if sub_out.dtype == torch.bfloat16 else 0
        if ctx.has_mod:
            ctx.save_for_backward(x_new.detach(), w, scale_mod, rstd.detach())
        else:
            ctx.save_for_backward(x_new.detach(), w, rstd.detach())

    def _res_backward(ctx, dx_new, dy, _drstd):
        if ctx.has_mod:
            x_new, w, scale_mod, rstd = ctx.saved_tensors
        else:
            x_new, w, rstd = ctx.saved_tensors
            scale_mod = None
        if dy is None:
            if dx_new is None:
                return None, None, None, None, None, None
            d_sub = dx_new.to(torch.bfloat16) if ctx.sub_bf16 else dx_new
            return (
                dx_new if ctx.needs_input_grad[0] else None,
                d_sub if ctx.needs_input_grad[1] else None,
                None, None, None, None,
            )
        dx_prev, d_sub, dw, dmod = torch.ops.crowdgpt.rmsnorm_res_cuda_bwd(
            dx_new, dy, x_new, w, scale_mod, rstd, ctx.sub_bf16,
        )
        return (
            dx_prev if ctx.needs_input_grad[0] else None,
            d_sub if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
            dmod if (ctx.has_mod and ctx.needs_input_grad[3]) else None,
            None, None,
        )

    _res_fwd.register_autograd(_res_backward, setup_context=_res_setup)
    return True


try:
    _RMSNORM_CUDA_OK = bool(
        hasattr(torch.library, "custom_op")
        and _register_ops()
    )
except Exception as _rms_exc:  # pragma: no cover
    log.debug(f"rmsnorm_cuda unavailable: {_rms_exc}")
    _RMSNORM_CUDA_OK = False


def _env_disabled():
    return not envvars.env_flag("CROWDGPT_RMSNORM_CUDA", True)


def can_use(x, weight, scale_mod=None):
    """True when the fused CUDA/PTX FP32 RMSNorm kernel covers ``(x, weight, scale_mod)``."""
    if not _RMSNORM_CUDA_OK or _env_disabled():
        return False
    if x.device.type != "cuda" or x.dtype != torch.float32:
        return False
    if not cuda_rtc.is_available(x.device):
        return False
    if weight.device != x.device or weight.dtype != torch.float32:
        return False
    D = x.shape[-1]
    if D != 1536 and not (4 <= D <= 1024 and (D % 4) == 0):
        return False
    if scale_mod is not None and (scale_mod.device != x.device or scale_mod.dtype != torch.float32 or scale_mod.numel() != D):
        return False
    return x.numel() >= D


def can_use_residual(x, sub_out, weight, scale_mod=None):
    """True when fused residual-add + RMSNorm applies to ``(x, sub_out, weight, scale_mod)``."""
    if not can_use(x, weight, scale_mod):
        return False
    if x.shape[-1] != 1536:
        return False
    return (
        sub_out.device == x.device
        and sub_out.shape == x.shape
        and sub_out.dtype in (torch.float32, torch.bfloat16)
    )


def forward(x, weight, scale_mod=None, eps=1e-6, *, out_bf16=False):
    """Run persistent fused CUDA/PTX RMSNorm with optional Loop-FiLM and BF16 output."""
    y, _ = torch.ops.crowdgpt.rmsnorm_cuda_fwd(x, weight, scale_mod, float(eps), 1 if out_bf16 else 0)
    return y


def forward_residual(x, sub_out, weight, scale_mod=None, eps=1e-6, *, out_bf16=False):
    """Run fused ``x_new = x + sub_out; y = rmsnorm(x_new)`` returning ``(x_new_fp32, y)``."""
    x_new, y, _ = torch.ops.crowdgpt.rmsnorm_res_cuda_fwd(
        x, sub_out, weight, scale_mod, float(eps), 1 if out_bf16 else 0,
    )
    return x_new, y
