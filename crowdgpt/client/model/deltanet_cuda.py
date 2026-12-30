"""Zero-dependency fused CUDA/PTX chunkwise Gated DeltaNet for NVIDIA GPUs.

Pure-PyTorch Gated DeltaNet unrolls 64 sequential chunk steps per layer (~18,000 kernel
launches per micro-step across 12 layers), stalls ``torch.compile`` Inductor codegen on
Blackwell / non-``fla`` setups, and saves ~1,174 MiB of activations per layer.

This module compiles zero-spill CUDA/PTX kernels at runtime via ``cuda_rtc`` (PyTorch's
bundled ``libnvrtc`` + ``libcuda`` / ``nvcuda.dll`` — zero ``nvcc`` and zero Triton):
  - **v3 BF16 Tensor-Core path (default on Ampere+ ``sm_80+`` with BF16 inputs):** runs
    21 BF16 cuBLAS BMMs + single-wave inline-PTX ``mma.sync.aligned.m16n8k16`` / ``ldmatrix``
    state recurrence with 100% FP32 recurrent state across all 64 chunks and FP32 WY solve
    in SMEM (~7.5 ms/layer = 8.0x faster than pure-PyTorch, ~231 MiB/layer saved acts,
    global cosine ~0.9999 vs pure-PyTorch autocast, bitwise deterministic).
  - **v2 Exact FP32 path (used for FP32 inputs, Turing ``sm_75``, or
    ``CROWDGPT_GDN_CUDA_FP32=1``):** matches pure-PyTorch FP32 to ``~3e-7`` relative error
    with thread-safe scoped ``allow_tf32 = False`` around internal FP32 ``torch.bmm`` calls.
  - On Ampere+ (sm_80+) BF16, preferred over ``fla-core`` (including inside ``"fla"`` cohorts)
    when custom CUDA kernels are opted in, delivering 1.53x faster DeltaNet, ~1.8 GiB lower VRAM,
    zero Triton autotune OOM spikes, and 0.9474 600-step SPK3 parity with ``fla-core``.
    Disable via ``CROWDGPT_GDN_CUDA=0`` to restore ``fla-core`` / PyTorch.
  - Exposed via ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd`` so
    ``torch.compile`` compiles all 28 Crowd-v1.7 blocks with zero graph breaks.

Disable via ``CROWDGPT_GDN_CUDA=0``; force exact FP32 via ``CROWDGPT_GDN_CUDA_FP32=1``.
"""
import contextlib
import logging
import os
import threading

import torch

from crowdgpt.client.model import cuda_rtc

log = logging.getLogger("client")

_TF32_LOCK = threading.Lock()
_TF32_DEPTH = 0
_TF32_SAVED = True


@contextlib.contextmanager
def _no_tf32():
    """Thread-safe refcounted context manager disabling ``allow_tf32`` for exact FP32 BMMs."""
    global _TF32_DEPTH, _TF32_SAVED
    with _TF32_LOCK:
        if _TF32_DEPTH == 0:
            _TF32_SAVED = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
        _TF32_DEPTH += 1
    try:
        yield
    finally:
        with _TF32_LOCK:
            _TF32_DEPTH -= 1
            if _TF32_DEPTH == 0:
                torch.backends.cuda.matmul.allow_tf32 = _TF32_SAVED

_GDN_CUDA_SRC = r"""
#define C 64
#define D 96
#define D4 24
#define CP 68

typedef unsigned int uint32_t;
typedef unsigned short uint16_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_sw(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
#if __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(out) : "f"(x));
    return (uint16_t)(out & 0xFFFFu);
#else
    return f32_to_bf16_rn_sw(x);
#endif
}

__device__ __forceinline__ float4 load_f4_bf16(const uint16_t* p, int lane4) {
    uint2 v = __ldg(&((const uint2*)p)[lane4]);
    return make_float4(
        __uint_as_float(v.x << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16),
        __uint_as_float(v.y & 0xFFFF0000u)
    );
}

__device__ __forceinline__ void store_f4_bf16(uint16_t* p, int lane4, float4 f) {
#if __CUDA_ARCH__ >= 800
    uint32_t a, b;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(a) : "f"(f.x), "f"(f.y));
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b) : "f"(f.z), "f"(f.w));
    ((uint2*)p)[lane4] = make_uint2(a, b);
#else
    uint32_t a = ((uint32_t)f32_to_bf16_rn_sw(f.x)) | (((uint32_t)f32_to_bf16_rn_sw(f.y)) << 16);
    uint32_t b = ((uint32_t)f32_to_bf16_rn_sw(f.z)) | (((uint32_t)f32_to_bf16_rn_sw(f.w)) << 16);
    ((uint2*)p)[lane4] = make_uint2(a, b);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_prefix_sum(float v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float x = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += x;
    }
    return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
__device__ __forceinline__ float4 mul4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 sub4(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
__device__ __forceinline__ float4 neg4(float4 a) {
    return make_float4(-a.x, -a.y, -a.z, -a.w);
}
__device__ __forceinline__ float clamp20(float x) {
    // Propagate NaN instead of swallowing it via fminf/fmaxf.
    if (x != x) return x;
    return (x > 20.0f) ? 20.0f : ((x < -20.0f) ? -20.0f : x);
}

// Exact (<3e-7 rel err) 6-op exp for d in [-20, 20]: avoids 14-op subnormal/overflow path.
__device__ __forceinline__ float fast_exp_c20_exact(float d) {
    if (d != d) return d;
    constexpr float L2E_HI = 1.4426950216293335f;
    constexpr float L2E_LO = 1.9259629911266175e-8f;
    float n = rintf(d * 1.4426950408889634f);
    float f = fmaf(d, L2E_LO, fmaf(d, L2E_HI, -n));
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(f));
    return e * __int_as_float(((int)n + 127) << 23);
}

__device__ __forceinline__ float exact_sig(float x) {
    return __frcp_rn(1.0f + expf(-x));
}

// 1. gdn_in_prep: 3D grid (N, H, B), block 256.
// Eliminates v_c, g_c, k_end writes (saves 144 MiB HBM writes/layer) and precomputes G_exp once!
extern "C" __global__ void gdn_in_prep(
    const void* __restrict__ qkvg_v, const void* __restrict__ ab_v,
    float* __restrict__ q_n, float* __restrict__ k_n,
    float* __restrict__ a_c, float* __restrict__ rhs_w, float* __restrict__ rhs_u,
    float* __restrict__ q_sc,
    float* __restrict__ g_cum, float* __restrict__ bt_out, float* __restrict__ dec_out,
    float* __restrict__ q_inv_out, float* __restrict__ k_inv_out,
    int N, int H, int io_bf16
) {
    __shared__ float G[C];
    __shared__ float G_exp[C];
    __shared__ float B_s[C];

    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x;
    const int T_tot = N * C;
    const int HD_TOT = H * D;

    if (tid < C) {
        int tok = b * T_tot + c * C + tid;
        size_t ab_base = (size_t)tok * (size_t)(2 * H);
        float av, bv_raw;
        if (io_bf16) {
            const uint16_t* ab16 = (const uint16_t*)ab_v;
            av = bf16_to_f32(ab16[ab_base + h]);
            bv_raw = bf16_to_f32(ab16[ab_base + H + h]);
        } else {
            const float* ab32 = (const float*)ab_v;
            av = ab32[ab_base + h];
            bv_raw = ab32[ab_base + H + h];
        }
        a_c[tg * C + tid] = av;
        float la = (av != av) ? av : ((av >= 0.0f) ? (-logf(1.0f + expf(-av))) : (av - logf(1.0f + expf(av))));
        if (la < -8.0f) la = -8.0f;
        float bv = exact_sig(bv_raw);
        bt_out[tg * C + tid] = bv;
        B_s[tid] = bv;
        G[tid] = warp_prefix_sum(la, tid & 31);
    }
    __syncthreads();
    if (tid < C) {
        float g_val = (tid >= 32) ? (G[tid] + G[31]) : G[tid];
        G[tid] = g_val;
        g_cum[tg * C + tid] = g_val;
        G_exp[tid] = expf(g_val);
    }
    __syncthreads();
    if (tid == 0) dec_out[tg] = G_exp[C - 1];

    const int sg = tid >> 5;
    const int lane = tid & 31;
    const float* qkvg32 = (const float*)qkvg_v;
    const uint16_t* qkvg16 = (const uint16_t*)qkvg_v;

    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int tok = b * T_tot + c * C + row;
        size_t tok_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(h * D);
        size_t dst_off = (size_t)(tg * C + row) * D;

        float4 q4 = make_float4(0,0,0,0), k4 = make_float4(0,0,0,0);
        if (lane < D4) {
            if (io_bf16) {
                q4 = load_f4_bf16(qkvg16 + tok_off, lane);
                k4 = load_f4_bf16(qkvg16 + tok_off + HD_TOT, lane);
            } else {
                q4 = __ldg(&((const float4*)(qkvg32 + tok_off))[lane]);
                k4 = __ldg(&((const float4*)(qkvg32 + tok_off + HD_TOT))[lane]);
            }
        }
        float q_inv = __frcp_rn(fmaxf(sqrtf(warp_sum(dot4(q4, q4))), 1e-6f));
        float k_inv = __frcp_rn(fmaxf(sqrtf(warp_sum(dot4(k4, k4))), 1e-6f));
        if (lane == 0) {
            q_inv_out[tg * C + row] = q_inv;
            k_inv_out[tg * C + row] = k_inv;
        }
        if (lane < D4) {
            float g_exp = G_exp[row];
            float bv = B_s[row];
            float4 qn = mul4(q4, q_inv);
            float4 kn = mul4(k4, k_inv);
            float4 v4 = io_bf16
                ? load_f4_bf16(qkvg16 + tok_off + 2 * HD_TOT, lane)
                : __ldg(&((const float4*)(qkvg32 + tok_off + 2 * HD_TOT))[lane]);
            ((float4*)(q_n + dst_off))[lane]   = qn;
            ((float4*)(k_n + dst_off))[lane]   = kn;
            ((float4*)(q_sc + dst_off))[lane]  = mul4(qn, g_exp);
            ((float4*)(rhs_w + dst_off))[lane] = mul4(kn, bv * g_exp);
            ((float4*)(rhs_u + dst_off))[lane] = mul4(v4, bv);
        }
    }
}

// 2. gdn_wy_inv_fast: FMA-only merge stages + fast_exp_c20_exact.
extern "C" __global__ void gdn_wy_inv_fast(
    const float* __restrict__ kk, const float* __restrict__ g_cum, const float* __restrict__ bt,
    float* __restrict__ a_inv
) {
    __shared__ float A[C][CP];
    __shared__ float Tmp[32][36];
    __shared__ float G[C];
    __shared__ float B[C];

    int tg = blockIdx.x;
    int tid = threadIdx.x;
    int base_1d = tg * C;
    size_t base_2d = (size_t)tg * (C * C);
    if (tid < C) {
        G[tid] = g_cum[base_1d + tid];
        B[tid] = bt[base_1d + tid];
    }
    __syncthreads();

    for (int idx = tid; idx < C * C; idx += 256) {
        int i = idx >> 6;
        int j = idx & 63;
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (j < i) {
            float e = fast_exp_c20_exact(clamp20(G[i] - G[j]));
            val = B[i] * e * kk[base_2d + idx];
        }
        A[i][j] = val;
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane < 8) {
        int r0 = warp * 8;
        int j = lane;
        for (int r = 1; r < 8; r++) {
            float s = 0.0f;
            if (j < r) {
                for (int k = j; k < r; k++) {
                    s = fmaf(A[r0 + r][r0 + k], A[r0 + k][r0 + j], s);
                }
            }
            __syncwarp(0xFFu);
            if (j < r) A[r0 + r][r0 + j] = -s;
            __syncwarp(0xFFu);
        }
    }
    __syncthreads();

    // Merge 8x8 -> 16x16 (positive FMA + negate once at store)
    {
        int blk = tid >> 6;
        int loc = tid & 63;
        int r = loc >> 3;
        int c = loc & 7;
        int r0 = blk * 16;
        float acc = 0.0f;
        for (int k = 0; k <= r; k++) acc = fmaf(A[r0 + 8 + r][r0 + 8 + k], A[r0 + 8 + k][r0 + c], acc);
        Tmp[blk * 8 + r][c] = acc;
        __syncthreads();
        float acc2 = 0.0f;
        for (int k = c; k < 8; k++) acc2 = fmaf(Tmp[blk * 8 + r][k], A[r0 + k][r0 + c], acc2);
        A[r0 + 8 + r][r0 + c] = -acc2;
    }
    __syncthreads();

    // Merge 16x16 -> 32x32
    {
        int blk = tid >> 7;
        int loc = tid & 127;
        int r0 = blk * 32;
        for (int pass = 0; pass < 2; pass++) {
            int idx = loc + pass * 128;
            int r = idx >> 4;
            int c = idx & 15;
            float acc = 0.0f;
            for (int k = 0; k <= r; k++) acc = fmaf(A[r0 + 16 + r][r0 + 16 + k], A[r0 + 16 + k][r0 + c], acc);
            Tmp[blk * 16 + r][c] = acc;
        }
        __syncthreads();
        for (int pass = 0; pass < 2; pass++) {
            int idx = loc + pass * 128;
            int r = idx >> 4;
            int c = idx & 15;
            float acc2 = 0.0f;
            for (int k = c; k < 16; k++) acc2 = fmaf(Tmp[blk * 16 + r][k], A[r0 + k][r0 + c], acc2);
            A[r0 + 16 + r][r0 + c] = -acc2;
        }
    }
    __syncthreads();

    // Merge 32x32 -> 64x64
    for (int pass = 0; pass < 4; pass++) {
        int idx = tid + pass * 256;
        int r = idx >> 5;
        int c = idx & 31;
        float acc = 0.0f;
        for (int k = 0; k <= r; k++) acc = fmaf(A[32 + r][32 + k], A[32 + k][c], acc);
        Tmp[r][c] = acc;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; pass++) {
        int idx = tid + pass * 256;
        int r = idx >> 5;
        int c = idx & 31;
        float acc2 = 0.0f;
        for (int k = c; k < 32; k++) acc2 = fmaf(Tmp[r][k], A[k][c], acc2);
        A[32 + r][c] = -acc2;
    }
    __syncthreads();

    for (int idx4 = tid; idx4 < (C * C) / 4; idx4 += 256) {
        int i = idx4 >> 4;
        int j = (idx4 & 15) * 4;
        ((float4*)(a_inv + base_2d + i * C + j))[0] = make_float4(A[i][j], A[i][j+1], A[i][j+2], A[i][j+3]);
    }
}

// 3. gdn_state_fwd: zero-spill BV=16, 128 th/CTA, 2D grid=(6, BH), 15.25 KB union SMEM.
// Fuses k_end scaling on-the-fly and eliminates inner-loop neg.f32!
#define UPDATE_S_TILE(R_BASE, SR, SRC_PTR, SCALE_ARR, DO_SCALE, SIGN)          \
    do {                                                                        \
        _Pragma("unroll")                                                       \
        for (int p = 0; p < 4; ++p) {                                           \
            int t = lt_r0 + p * 16;                                             \
            float4 kv = __ldg((const float4*)&(SRC_PTR)[base_cd + t * 96 + (R_BASE) + lt_c]); \
            if (DO_SCALE) {                                                     \
                float sc = (SCALE_ARR)[t];                                      \
                *(float4*)&sTile[t][lt_c] = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc); \
            } else {                                                            \
                *(float4*)&sTile[t][lt_c] = kv;                                 \
            }                                                                   \
        }                                                                       \
        __syncthreads();                                                        \
        _Pragma("unroll")                                                       \
        for (int t = 0; t < 64; ++t) {                                          \
            float kv = sTile[t][ty];                                            \
            float4 uv = *(const float4*)&sm.sU[t][c0];                          \
            (SR).x = fmaf(kv, uv.x, (SR).x); (SR).y = fmaf(kv, uv.y, (SR).y);  \
            (SR).z = fmaf(kv, uv.z, (SR).z); (SR).w = fmaf(kv, uv.w, (SR).w);  \
        }                                                                       \
        __syncthreads();                                                        \
    } while (0)

extern "C" __global__ void __launch_bounds__(128, 4)
gdn_state_fwd(
    const float* __restrict__ w_all,   // [BHN, 64, 96]
    const float* __restrict__ u_all,   // [BHN, 64, 96]
    const float* __restrict__ k_n,     // [BHN, 64, 96]
    const float* __restrict__ g_cum,   // [BHN, 64]
    const float* __restrict__ dec,     // [BHN]
    float* __restrict__ S_hist,        // [BH, N, 96, 96]
    float* __restrict__ u_adj,         // [BHN, 64, 96]
    int N
) {
    const int vb = blockIdx.x, bh = blockIdx.y, v0 = vb * 16;
    const int tid = threadIdx.x, tx = tid & 3, ty = tid >> 2, c0 = tx * 4;
    const int lt_c = (tid & 7) * 4, lt_r0 = tid >> 3;

    __shared__ union { float sS[96][16]; float sU[64][16]; } sm;
    __shared__ float sTile[64][36];
    __shared__ float sKE[64];

    float4 s0 = make_float4(0,0,0,0), s1 = make_float4(0,0,0,0), s2 = make_float4(0,0,0,0);

    for (int c = 0; c < N; ++c) {
        const int bhn = bh * N + c;
        const size_t base_cd = (size_t)bhn * 6144;
        const size_t base_dd = (size_t)bhn * 9216;

        *(float4*)&sm.sS[ty     ][c0] = s0;
        *(float4*)&sm.sS[ty + 32][c0] = s1;
        *(float4*)&sm.sS[ty + 64][c0] = s2;
        *(float4*)&S_hist[base_dd + (ty     ) * 96 + v0 + c0] = s0;
        *(float4*)&S_hist[base_dd + (ty + 32) * 96 + v0 + c0] = s1;
        *(float4*)&S_hist[base_dd + (ty + 64) * 96 + v0 + c0] = s2;

        if (tid < 64) {
            float g_end = __ldg(&g_cum[bhn * 64 + 63]);
            float d = clamp20(g_end - __ldg(&g_cum[bhn * 64 + tid]));
            sKE[tid] = fast_exp_c20_exact(d);
        }

        float4 u0 = __ldg((const float4*)&u_all[base_cd + (ty     ) * 96 + v0 + c0]);
        float4 u1 = __ldg((const float4*)&u_all[base_cd + (ty + 32) * 96 + v0 + c0]);
        __syncthreads();

        // Phase 1: u_adj = u_all + (-W) @ S
        #pragma unroll
        for (int k0 = 0; k0 < 96; k0 += 32) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int r = lt_r0 + p * 16;
                float4 wv = __ldg((const float4*)&w_all[base_cd + r * 96 + k0 + lt_c]);
                *(float4*)&sTile[r][lt_c] = make_float4(-wv.x, -wv.y, -wv.z, -wv.w);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float w0 = sTile[ty     ][k];
                float w1 = sTile[ty + 32][k];
                float4 sv = *(const float4*)&sm.sS[k0 + k][c0];
                u0.x = fmaf(w0, sv.x, u0.x); u0.y = fmaf(w0, sv.y, u0.y);
                u0.z = fmaf(w0, sv.z, u0.z); u0.w = fmaf(w0, sv.w, u0.w);
                u1.x = fmaf(w1, sv.x, u1.x); u1.y = fmaf(w1, sv.y, u1.y);
                u1.z = fmaf(w1, sv.z, u1.z); u1.w = fmaf(w1, sv.w, u1.w);
            }
            __syncthreads();
        }

        *(float4*)&sm.sU[ty     ][c0] = u0;
        *(float4*)&sm.sU[ty + 32][c0] = u1;
        *(float4*)&u_adj[base_cd + (ty     ) * 96 + v0 + c0] = u0;
        *(float4*)&u_adj[base_cd + (ty + 32) * 96 + v0 + c0] = u1;

        float dc = __ldg(&dec[bhn]);
        s0 = mul4(s0, dc); s1 = mul4(s1, dc); s2 = mul4(s2, dc);
        __syncthreads();

        // Phase 2: S += (k_n * sKE)^T @ u_adj
        UPDATE_S_TILE(0,  s0, k_n, sKE, 1, 1);
        UPDATE_S_TILE(32, s1, k_n, sKE, 1, 1);
        UPDATE_S_TILE(64, s2, k_n, sKE, 1, 1);
    }
}

// 4. gdn_state_bwd: zero-spill BV=16, 128 th/CTA, 2D grid=(6, BH), fused k_end & deterministic d_dec_part!
extern "C" __global__ void __launch_bounds__(128, 4)
gdn_state_bwd(
    const float* __restrict__ w_all,     // [BHN, 64, 96]
    const float* __restrict__ k_n,       // [BHN, 64, 96]
    const float* __restrict__ g_cum,     // [BHN, 64]
    const float* __restrict__ dec,       // [BHN]
    const float* __restrict__ S_hist,    // [BH, N, 96, 96]
    const float* __restrict__ dS_from_o, // [BHN, 96, 96]
    const float* __restrict__ du_from_o, // [BHN, 64, 96]
    float* __restrict__ dS_hist,         // [BH, N, 96, 96]
    float* __restrict__ du_adj,          // [BHN, 64, 96]
    float* __restrict__ d_dec_part,      // [BHN, 6] deterministic partial dot products
    int N
) {
    const int vb = blockIdx.x, bh = blockIdx.y, v0 = vb * 16;
    const int tid = threadIdx.x, tx = tid & 3, ty = tid >> 2, c0 = tx * 4;
    const int lt_c = (tid & 7) * 4, lt_r0 = tid >> 3;
    const int wid = tid >> 5, lane = tid & 31;

    __shared__ union { float sS[96][16]; float sU[64][16]; } sm;
    __shared__ float sTile[64][36];
    __shared__ float sKE[64];
    __shared__ float sDot[4];

    float4 s0 = make_float4(0,0,0,0), s1 = make_float4(0,0,0,0), s2 = make_float4(0,0,0,0);

    for (int c = N - 1; c >= 0; --c) {
        const int bhn = bh * N + c;
        const size_t base_cd = (size_t)bhn * 6144;
        const size_t base_dd = (size_t)bhn * 9216;

        *(float4*)&sm.sS[ty     ][c0] = s0;
        *(float4*)&sm.sS[ty + 32][c0] = s1;
        *(float4*)&sm.sS[ty + 64][c0] = s2;
        *(float4*)&dS_hist[base_dd + (ty     ) * 96 + v0 + c0] = s0;
        *(float4*)&dS_hist[base_dd + (ty + 32) * 96 + v0 + c0] = s1;
        *(float4*)&dS_hist[base_dd + (ty + 64) * 96 + v0 + c0] = s2;

        // Fused deterministic d_dec_part[bhn, vb] = dot(dS_hist[bhn, :, v0:v0+16], S_hist[bhn, :, v0:v0+16])
        float4 sh0 = __ldg((const float4*)&S_hist[base_dd + (ty     ) * 96 + v0 + c0]);
        float4 sh1 = __ldg((const float4*)&S_hist[base_dd + (ty + 32) * 96 + v0 + c0]);
        float4 sh2 = __ldg((const float4*)&S_hist[base_dd + (ty + 64) * 96 + v0 + c0]);
        float ld = warp_sum(dot4(s0, sh0) + dot4(s1, sh1) + dot4(s2, sh2));
        if (lane == 0) sDot[wid] = ld;

        if (tid < 64) {
            float g_end = __ldg(&g_cum[bhn * 64 + 63]);
            float d = clamp20(g_end - __ldg(&g_cum[bhn * 64 + tid]));
            sKE[tid] = fast_exp_c20_exact(d);
        }

        float4 du0 = __ldg((const float4*)&du_from_o[base_cd + (ty     ) * 96 + v0 + c0]);
        float4 du1 = __ldg((const float4*)&du_from_o[base_cd + (ty + 32) * 96 + v0 + c0]);
        __syncthreads();

        if (tid == 0) {
            d_dec_part[bhn * 6 + vb] = (sDot[0] + sDot[1]) + (sDot[2] + sDot[3]);
        }

        // Phase 1: du_adj = du_from_o + (k_n * sKE) @ dS
        #pragma unroll
        for (int k0 = 0; k0 < 96; k0 += 32) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int r = lt_r0 + p * 16;
                float ke = sKE[r];
                float4 kv = __ldg((const float4*)&k_n[base_cd + r * 96 + k0 + lt_c]);
                *(float4*)&sTile[r][lt_c] = make_float4(kv.x * ke, kv.y * ke, kv.z * ke, kv.w * ke);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float k0v = sTile[ty     ][k];
                float k1v = sTile[ty + 32][k];
                float4 sv = *(const float4*)&sm.sS[k0 + k][c0];
                du0.x = fmaf(k0v, sv.x, du0.x); du0.y = fmaf(k0v, sv.y, du0.y);
                du0.z = fmaf(k0v, sv.z, du0.z); du0.w = fmaf(k0v, sv.w, du0.w);
                du1.x = fmaf(k1v, sv.x, du1.x); du1.y = fmaf(k1v, sv.y, du1.y);
                du1.z = fmaf(k1v, sv.z, du1.z); du1.w = fmaf(k1v, sv.w, du1.w);
            }
            __syncthreads();
        }

        // Store +du_adj to global and -du_adj to sm.sU (eliminates neg.f32 in Phase 2!)
        *(float4*)&du_adj[base_cd + (ty     ) * 96 + v0 + c0] = du0;
        *(float4*)&du_adj[base_cd + (ty + 32) * 96 + v0 + c0] = du1;
        *(float4*)&sm.sU[ty     ][c0] = neg4(du0);
        *(float4*)&sm.sU[ty + 32][c0] = neg4(du1);

        float dc = __ldg(&dec[bhn]);
        float4 o0 = __ldg((const float4*)&dS_from_o[base_dd + (ty     ) * 96 + v0 + c0]);
        float4 o1 = __ldg((const float4*)&dS_from_o[base_dd + (ty + 32) * 96 + v0 + c0]);
        float4 o2 = __ldg((const float4*)&dS_from_o[base_dd + (ty + 64) * 96 + v0 + c0]);
        s0 = make_float4(fmaf(s0.x, dc, o0.x), fmaf(s0.y, dc, o0.y), fmaf(s0.z, dc, o0.z), fmaf(s0.w, dc, o0.w));
        s1 = make_float4(fmaf(s1.x, dc, o1.x), fmaf(s1.y, dc, o1.y), fmaf(s1.z, dc, o1.z), fmaf(s1.w, dc, o1.w));
        s2 = make_float4(fmaf(s2.x, dc, o2.x), fmaf(s2.y, dc, o2.y), fmaf(s2.z, dc, o2.z), fmaf(s2.w, dc, o2.w));
        __syncthreads();

        // Phase 2: dS += w_all^T @ (-du_adj)
        UPDATE_S_TILE(0,  s0, w_all, sKE, 0, 1);
        UPDATE_S_TILE(32, s1, w_all, sKE, 0, 1);
        UPDATE_S_TILE(64, s2, w_all, sKE, 0, 1);
    }
}

// 5. gdn_qk_mask_inplace: causal_mask * exp(clamp20(g_i - g_j)) in-place on qk [BHN, 64, 64]
extern "C" __global__ void gdn_qk_mask_inplace(float* __restrict__ qk, const float* __restrict__ g_cum) {
    __shared__ float G[C];
    int tg = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    __syncthreads();
    size_t base = (size_t)tg * (C * C);
    for (int idx = tid; idx < C * C; idx += 256) {
        int i = idx >> 6;
        int j = idx & 63;
        if (j <= i) {
            qk[base + idx] *= fast_exp_c20_exact(clamp20(G[i] - G[j]));
        } else {
            qk[base + idx] = 0.0f;
        }
    }
}

// 6. gdn_out_fuse: 3D grid (N, H, B). Reads pre-summed o_sum (in-place baddbmm_) & g directly from qkvg!
extern "C" __global__ void gdn_out_fuse(
    const float* __restrict__ o_sum, const void* __restrict__ qkvg_v,
    const float* __restrict__ o_norm_w,
    float* __restrict__ o_rstd_out, void* __restrict__ y_out_v,
    int N, int H, int io_bf16, int out_bf16
) {
    constexpr float INV_D = 1.0f / 96.0f;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x;
    const int T_tot = N * C;
    const int HD_TOT = H * D;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const float4 w4 = (lane < D4) ? __ldg(&((const float4*)o_norm_w)[lane]) : make_float4(0,0,0,0);
    const float* qkvg32 = (const float*)qkvg_v;
    const uint16_t* qkvg16 = (const uint16_t*)qkvg_v;
    float* y32 = (float*)y_out_v;
    uint16_t* y16 = (uint16_t*)y_out_v;

    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int tok = b * T_tot + c * C + row;
        size_t c_off = (size_t)(tg * C + row) * D;
        size_t bt_off = (size_t)(tok * H + h) * D;
        size_t g_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(3 * HD_TOT + h * D);
        float4 os = (lane < D4) ? __ldg(&((const float4*)(o_sum + c_off))[lane]) : make_float4(0,0,0,0);
        float rstd = rsqrtf(fmaf(warp_sum(dot4(os, os)), INV_D, 1e-6f));
        if (lane == 0) o_rstd_out[tg * C + row] = rstd;
        if (lane < D4) {
            float4 g4 = io_bf16
                ? load_f4_bf16(qkvg16 + g_off, lane)
                : __ldg(&((const float4*)(qkvg32 + g_off))[lane]);
            float4 yv = make_float4(
                os.x * rstd * w4.x * (g4.x * exact_sig(g4.x)),
                os.y * rstd * w4.y * (g4.y * exact_sig(g4.y)),
                os.z * rstd * w4.z * (g4.z * exact_sig(g4.z)),
                os.w * rstd * w4.w * (g4.w * exact_sig(g4.w))
            );
            if (out_bf16) store_f4_bf16(y16 + bt_off, lane, yv);
            else ((float4*)(y32 + bt_off))[lane] = yv;
        }
    }
}

// 7. gdn_out_bwd: 3D grid (N, H, B). Reads g directly from qkvg; zero wasted expf on lanes 24..31!
extern "C" __global__ void gdn_out_bwd(
    const void* __restrict__ dy_v, const float* __restrict__ o_sum, const float* __restrict__ o_rstd,
    const void* __restrict__ qkvg_v, const float* __restrict__ o_norm_w,
    float* __restrict__ do_out, void* __restrict__ dqkvg_v, float* __restrict__ dw_part,
    int N, int H, int out_bf16, int io_bf16
) {
    constexpr float INV_D = 1.0f / 96.0f;
    __shared__ float4 W_acc[8][D4];
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x;
    const int T_tot = N * C;
    const int HD_TOT = H * D;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const float4 w4 = (lane < D4) ? __ldg(&((const float4*)o_norm_w)[lane]) : make_float4(0,0,0,0);
    float4 dw_local = make_float4(0,0,0,0);
    const float* dy32 = (const float*)dy_v;
    const uint16_t* dy16 = (const uint16_t*)dy_v;
    const float* qkvg32 = (const float*)qkvg_v;
    const uint16_t* qkvg16 = (const uint16_t*)qkvg_v;
    float* dq32 = (float*)dqkvg_v;
    uint16_t* dq16 = (uint16_t*)dqkvg_v;

    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int tok = b * T_tot + c * C + row;
        size_t c_off = (size_t)(tg * C + row) * D;
        size_t bt_off = (size_t)(tok * H + h) * D;
        size_t dg_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(3 * HD_TOT + h * D);
        float rstd = o_rstd[tg * C + row];

        float4 dy4 = make_float4(0,0,0,0), os4 = make_float4(0,0,0,0), g4 = make_float4(0,0,0,0);
        float4 sig = make_float4(0,0,0,0), sg4 = make_float4(0,0,0,0), dsw = make_float4(0,0,0,0);
        if (lane < D4) {
            dy4 = out_bf16 ? load_f4_bf16(dy16 + bt_off, lane) : __ldg(&((const float4*)(dy32 + bt_off))[lane]);
            os4 = __ldg(&((const float4*)(o_sum + c_off))[lane]);
            g4  = io_bf16  ? load_f4_bf16(qkvg16 + dg_off, lane) : __ldg(&((const float4*)(qkvg32 + dg_off))[lane]);
            sig = make_float4(exact_sig(g4.x), exact_sig(g4.y), exact_sig(g4.z), exact_sig(g4.w));
            sg4 = make_float4(g4.x * sig.x, g4.y * sig.y, g4.z * sig.z, g4.w * sig.w);
            dsw = make_float4(dy4.x * sg4.x * w4.x, dy4.y * sg4.y * w4.y, dy4.z * sg4.z * w4.z, dy4.w * sg4.w * w4.w);
        }
        float coeff = (warp_sum(dot4(dsw, os4)) * rstd * rstd * rstd) * INV_D;
        if (lane < D4) {
            float4 norm4 = mul4(os4, rstd);
            float4 dsg = make_float4(
                sig.x * fmaf(g4.x, 1.0f - sig.x, 1.0f), sig.y * fmaf(g4.y, 1.0f - sig.y, 1.0f),
                sig.z * fmaf(g4.z, 1.0f - sig.z, 1.0f), sig.w * fmaf(g4.w, 1.0f - sig.w, 1.0f)
            );
            float4 dg_v = make_float4(
                dy4.x * norm4.x * w4.x * dsg.x, dy4.y * norm4.y * w4.y * dsg.y,
                dy4.z * norm4.z * w4.z * dsg.z, dy4.w * norm4.w * w4.w * dsg.w
            );
            if (io_bf16) store_f4_bf16(dq16 + dg_off, lane, dg_v);
            else ((float4*)(dq32 + dg_off))[lane] = dg_v;
            ((float4*)(do_out + c_off))[lane] = make_float4(
                fmaf(-os4.x, coeff, dsw.x * rstd), fmaf(-os4.y, coeff, dsw.y * rstd),
                fmaf(-os4.z, coeff, dsw.z * rstd), fmaf(-os4.w, coeff, dsw.w * rstd)
            );
            dw_local = make_float4(
                fmaf(dy4.x * sg4.x, norm4.x, dw_local.x), fmaf(dy4.y * sg4.y, norm4.y, dw_local.y),
                fmaf(dy4.z * sg4.z, norm4.z, dw_local.z), fmaf(dy4.w * sg4.w, norm4.w, dw_local.w)
            );
        }
    }
    if (lane < D4) W_acc[sg][lane] = dw_local;
    __syncthreads();
    if (sg == 0 && lane < D4) {
        float4 s = make_float4(0,0,0,0);
        #pragma unroll
        for (int k = 0; k < 8; k++) s = add4(s, W_acc[k][lane]);
        ((float4*)(dw_part + (size_t)tg * D))[lane] = s;
    }
}

// 8. gdn_recompute_qsc: only recomputes q_sc (k_end is fused into gdn_state_bwd!).
extern "C" __global__ void gdn_recompute_qsc(
    const float* __restrict__ q_n, const float* __restrict__ g_cum, float* __restrict__ q_sc
) {
    __shared__ float G_exp[C];
    int tg = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < C) G_exp[tid] = expf(g_cum[tg * C + tid]);
    __syncthreads();
    int sg = tid >> 5;
    int lane = tid & 31;
    if (lane < D4) {
        for (int step = 0; step < 8; step++) {
            int row = step * 8 + sg;
            float g_exp = G_exp[row];
            size_t off = (size_t)(tg * C + row) * D;
            ((float4*)(q_sc + off))[lane] = mul4(__ldg(&((const float4*)(q_n + off))[lane]), g_exp);
        }
    }
}

// 9. gdn_bwd_qk_elem: register ColSum accumulators + fast_exp_c20_exact.
extern "C" __global__ void gdn_bwd_qk_elem(
    const float* __restrict__ qk_raw, const float* __restrict__ dM_qk, const float* __restrict__ g_cum,
    float* __restrict__ M_qk, float* __restrict__ dqk_raw, float* __restrict__ dG_qk
) {
    __shared__ float G[C];
    __shared__ float RowSum[C];
    __shared__ float ColSum[8][C];
    int tg = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    int sg = tid >> 5;
    int lane = tid & 31;
    __syncthreads();

    float col0 = 0.0f, col1 = 0.0f;
    size_t base = (size_t)tg * (C * C);
    for (int r_off = 0; r_off < 8; r_off++) {
        int i = sg * 8 + r_off;
        float gi = G[i];
        float r_acc = 0.0f;
        // h2 = 0 (j = lane)
        {
            int j = lane;
            size_t idx = base + i * C + j;
            if (j <= i) {
                float raw_d = gi - G[j];
                float e = fast_exp_c20_exact(clamp20(raw_d));
                float qv = qk_raw[idx] * e;
                float dv = dM_qk[idx];
                M_qk[idx] = qv;
                dqk_raw[idx] = dv * e;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dv * qv) : 0.0f;
                r_acc += mdg;
                col0 += mdg;
            } else {
                M_qk[idx] = 0.0f;
                dqk_raw[idx] = 0.0f;
            }
        }
        // h2 = 1 (j = lane + 32)
        {
            int j = lane + 32;
            size_t idx = base + i * C + j;
            if (j <= i) {
                float raw_d = gi - G[j];
                float e = fast_exp_c20_exact(clamp20(raw_d));
                float qv = qk_raw[idx] * e;
                float dv = dM_qk[idx];
                M_qk[idx] = qv;
                dqk_raw[idx] = dv * e;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dv * qv) : 0.0f;
                r_acc += mdg;
                col1 += mdg;
            } else {
                M_qk[idx] = 0.0f;
                dqk_raw[idx] = 0.0f;
            }
        }
        r_acc = warp_sum(r_acc);
        if (lane == 0) RowSum[i] = r_acc;
    }
    ColSum[sg][lane] = col0;
    ColSum[sg][lane + 32] = col1;
    __syncthreads();
    if (tid < C) {
        float cs_v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) cs_v += ColSum[s][tid];
        dG_qk[tg * C + tid] = RowSum[tid] - cs_v;
    }
}

// 10. gdn_bwd_wy_elem: SMEM-staged symmetrized float4 store (kills 256B-strided uncoalesced transpose!).
extern "C" __global__ void gdn_bwd_wy_elem(
    const float* __restrict__ dA_raw, const float* __restrict__ kk,
    const float* __restrict__ g_cum, const float* __restrict__ bt,
    float* __restrict__ dkk_sym, float* __restrict__ dbt_A, float* __restrict__ dG_A
) {
    __shared__ float S_sym[C][C + 1];
    __shared__ float G[C];
    __shared__ float B[C];
    __shared__ float RowSum[C];
    __shared__ float ColSum[8][C];
    int tg = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < C) {
        G[tid] = g_cum[tg * C + tid];
        B[tid] = bt[tg * C + tid];
    }
    int sg = tid >> 5;
    int lane = tid & 31;
    __syncthreads();

    float col0 = 0.0f, col1 = 0.0f;
    size_t base = (size_t)tg * (C * C);
    for (int r_off = 0; r_off < 8; r_off++) {
        int i = sg * 8 + r_off;
        float gi = G[i];
        float bi = B[i];
        float r_acc = 0.0f;
        float b_acc = 0.0f;
        // h2 = 0 (j = lane)
        {
            int j = lane;
            size_t idx = base + i * C + j;
            if (j < i) {
                float raw_d = gi - G[j];
                float e = fast_exp_c20_exact(clamp20(raw_d));
                float da = -dA_raw[idx];
                float kv = kk[idx];
                float da_e = da * e;
                float dkk_v = da_e * bi;
                S_sym[i][j] = dkk_v;
                S_sym[j][i] = dkk_v;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dkk_v * kv) : 0.0f;
                r_acc += mdg;
                col0 += mdg;
                b_acc = fmaf(da_e, kv, b_acc);
            } else if (j == i) {
                S_sym[i][j] = 0.0f;
            }
        }
        // h2 = 1 (j = lane + 32)
        {
            int j = lane + 32;
            size_t idx = base + i * C + j;
            if (j < i) {
                float raw_d = gi - G[j];
                float e = fast_exp_c20_exact(clamp20(raw_d));
                float da = -dA_raw[idx];
                float kv = kk[idx];
                float da_e = da * e;
                float dkk_v = da_e * bi;
                S_sym[i][j] = dkk_v;
                S_sym[j][i] = dkk_v;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dkk_v * kv) : 0.0f;
                r_acc += mdg;
                col1 += mdg;
                b_acc = fmaf(da_e, kv, b_acc);
            } else if (j == i) {
                S_sym[i][j] = 0.0f;
            }
        }
        r_acc = warp_sum(r_acc);
        b_acc = warp_sum(b_acc);
        if (lane == 0) {
            RowSum[i] = r_acc;
            dbt_A[tg * C + i] = b_acc;
        }
    }
    ColSum[sg][lane] = col0;
    ColSum[sg][lane + 32] = col1;
    __syncthreads();

    // Coalesced float4 write of symmetrized S_sym -> dkk_sym
    for (int idx4 = tid; idx4 < (C * C) / 4; idx4 += 256) {
        int i = idx4 >> 4;
        int j = (idx4 & 15) * 4;
        ((float4*)(dkk_sym + base + i * C + j))[0] = make_float4(S_sym[i][j], S_sym[i][j+1], S_sym[i][j+2], S_sym[i][j+3]);
    }
    if (tid < C) {
        float cs_v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) cs_v += ColSum[s][tid];
        dG_A[tg * C + tid] = RowSum[tid] - cs_v;
    }
}

// 11. gdn_in_bwd: 3D grid (N, H, B). Reads v from qkvg, flips drhs_w_neg sign on load,
// precomputes G_exp/KE_exp once, hoists row scalars out of warp_sum, parallel sum_ke, sums d_dec_part[6]!
extern "C" __global__ void gdn_in_bwd(
    const float* __restrict__ dq_in, const float* __restrict__ dk_in,
    const float* __restrict__ drhs_w_neg, const float* __restrict__ drhs_u,
    const float* __restrict__ dk_end, const float* __restrict__ dq_sc,
    const float* __restrict__ q_n, const float* __restrict__ k_n, const void* __restrict__ qkvg_v,
    const float* __restrict__ q_inv, const float* __restrict__ k_inv, const float* __restrict__ g_cum,
    const float* __restrict__ bt, const float* __restrict__ a_c,
    const float* __restrict__ dG_qk, const float* __restrict__ dG_A,
    const float* __restrict__ dbt_A, const float* __restrict__ d_dec_part,
    void* __restrict__ dqkvg_v, void* __restrict__ dab_v,
    int N, int H, int io_bf16
) {
    __shared__ float G[C];
    __shared__ float G_exp[C];
    __shared__ float KE_exp[C];
    __shared__ float KE_in[C];
    __shared__ float B_s[C];
    __shared__ float DG[C];
    __shared__ float DKEND_G[C];

    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x;
    const int T_tot = N * C;
    const int HD_TOT = H * D;

    if (tid < C) {
        G[tid] = g_cum[tg * C + tid];
        B_s[tid] = bt[tg * C + tid];
    }
    __syncthreads();
    const float g_end = G[C - 1];
    if (tid < C) {
        float gv = G[tid];
        float ge_raw = g_end - gv;
        G_exp[tid] = expf(gv);
        KE_exp[tid] = fast_exp_c20_exact(clamp20(ge_raw));
        KE_in[tid] = (ge_raw > -20.0f && ge_raw < 20.0f) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int sg = tid >> 5;
    const int lane = tid & 31;
    const float* qkvg32 = (const float*)qkvg_v;
    const uint16_t* qkvg16 = (const uint16_t*)qkvg_v;
    float* dq32 = (float*)dqkvg_v;
    uint16_t* dq16 = (uint16_t*)dqkvg_v;
    float* dab32 = (float*)dab_v;
    uint16_t* dab16 = (uint16_t*)dab_v;

    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int id1 = tg * C + row;
        size_t c_off = (size_t)id1 * D;
        int tok = b * T_tot + c * C + row;
        size_t tok_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(h * D);
        float bv = B_s[row];
        float g_exp = G_exp[row];
        float ke_exp = KE_exp[row];
        float ke_in = KE_in[row];
        float q_i = q_inv[id1];
        float k_i = k_inv[id1];
        float bt_gexp = bv * g_exp;

        float4 q4=make_float4(0,0,0,0), k4=make_float4(0,0,0,0), v4=make_float4(0,0,0,0);
        float4 dqs=make_float4(0,0,0,0), drw=make_float4(0,0,0,0), dru=make_float4(0,0,0,0), dke=make_float4(0,0,0,0);
        float4 dq_t=make_float4(0,0,0,0), dk_t=make_float4(0,0,0,0);
        if (lane < D4) {
            q4  = __ldg(&((const float4*)(q_n + c_off))[lane]);
            k4  = __ldg(&((const float4*)(k_n + c_off))[lane]);
            v4  = io_bf16
                ? load_f4_bf16(qkvg16 + tok_off + 2 * HD_TOT, lane)
                : __ldg(&((const float4*)(qkvg32 + tok_off + 2 * HD_TOT))[lane]);
            dqs = __ldg(&((const float4*)(dq_sc + c_off))[lane]);
            drw = neg4(__ldg(&((const float4*)(drhs_w_neg + c_off))[lane]));
            dru = __ldg(&((const float4*)(drhs_u + c_off))[lane]);
            dke = __ldg(&((const float4*)(dk_end + c_off))[lane]);
            dq_t = add4(__ldg(&((const float4*)(dq_in + c_off))[lane]), mul4(dqs, g_exp));
            dk_t = add4(add4(__ldg(&((const float4*)(dk_in + c_off))[lane]), mul4(dke, ke_exp)), mul4(drw, bt_gexp));
        }
        // Hoist row constants outside warp_sum(dot4)!
        float dG_qsc   = warp_sum(dot4(dqs, q4)) * g_exp;
        float drw_dot_k = warp_sum(dot4(drw, k4));
        float dG_rw    = drw_dot_k * bt_gexp;
        float dbt_rw   = drw_dot_k * g_exp;
        float dG_ke    = warp_sum(dot4(dke, k4)) * (ke_exp * ke_in);
        float dbt_ru   = warp_sum(dot4(dru, v4));
        float dq_dot_q = warp_sum(dot4(dq_t, q4));
        float dk_dot_k = warp_sum(dot4(dk_t, k4));

        if (lane < D4) {
            float q_proj = (q_i < 9.99999e5f) ? dq_dot_q : 0.0f;
            float k_proj = (k_i < 9.99999e5f) ? dk_dot_k : 0.0f;
            float4 dq_o = mul4(sub4(dq_t, mul4(q4, q_proj)), q_i);
            float4 dk_o = mul4(sub4(dk_t, mul4(k4, k_proj)), k_i);
            float4 dv_o = mul4(dru, bv);
            if (io_bf16) {
                store_f4_bf16(dq16 + tok_off, lane, dq_o);
                store_f4_bf16(dq16 + tok_off + HD_TOT, lane, dk_o);
                store_f4_bf16(dq16 + tok_off + 2 * HD_TOT, lane, dv_o);
            } else {
                ((float4*)(dq32 + tok_off))[lane] = dq_o;
                ((float4*)(dq32 + tok_off + HD_TOT))[lane] = dk_o;
                ((float4*)(dq32 + tok_off + 2 * HD_TOT))[lane] = dv_o;
            }
        }
        if (lane == 0) {
            DKEND_G[row] = dG_ke;
            DG[row] = dG_qk[id1] + dG_A[id1] + dG_qsc + dG_rw - dG_ke;
            float db_v = (dbt_A[id1] + dbt_rw + dbt_ru) * bv * (1.0f - bv);
            size_t bi = (size_t)tok * (size_t)(2 * H) + (size_t)(H + h);
            if (io_bf16) dab16[bi] = f32_to_bf16_rn(db_v);
            else dab32[bi] = db_v;
        }
    }
    __syncthreads();

    // Parallel 2-warp reduction for sum_ke (replaces 64-step serial tid==0 loop!)
    if (tid < C) {
        float wsum = warp_sum(DKEND_G[tid]);
        if (lane == 0) G[sg] = wsum;  // reuse G[0], G[1]
    }
    __syncthreads();
    if (tid == 0) {
        const float* dp = d_dec_part + tg * 6;
        float d_dec_v = ((dp[0] + dp[1]) + (dp[2] + dp[3])) + (dp[4] + dp[5]);
        DG[C - 1] += (G[0] + G[1]) + d_dec_v * G_exp[C - 1];
    }
    __syncthreads();
    if (tid < C) {
        int rtid = (C - 1) - tid;
        DKEND_G[tid] = warp_prefix_sum(DG[rtid], tid & 31);
    }
    __syncthreads();
    if (tid < C) {
        int rtid = (C - 1) - tid;
        float dla = (tid >= 32) ? (DKEND_G[tid] + DKEND_G[31]) : DKEND_G[tid];
        float av_r = a_c[tg * C + rtid];
        float la_r = (av_r >= 0.0f) ? (-logf(1.0f + expf(-av_r))) : (av_r - logf(1.0f + expf(av_r)));
        float sig_a = exact_sig(av_r);
        int tok_r = b * T_tot + c * C + rtid;
        float da_v = (la_r > -8.0f) ? (dla * (1.0f - sig_a)) : 0.0f;
        size_t ai = (size_t)tok_r * (size_t)(2 * H) + (size_t)h;
        if (io_bf16) dab16[ai] = f32_to_bf16_rn(da_v);
        else dab32[ai] = da_v;
    }
}
"""

# ---------------------------------------------------------------------------
# v3 BF16 + Inline-PTX Tensor-Core (mma.sync.aligned.m16n8k16 + ldmatrix.x4)
# Compiled lazily ONLY on Ampere+ (sm_80..sm_120) when inputs are BF16 and
# CROWDGPT_GDN_CUDA_FP32 != 1. Keeps recurrent S_reg / dS_reg 100% FP32 across
# all chunks (zero exponential drift) and WY solve 100% FP32 in SMEM while
# running all 21 BMMs + state recurrence on BF16 Tensor Cores (~7.5 ms/layer,
# 8.0x faster than pure-PyTorch, -231 MiB/layer saved activation VRAM!).
# ---------------------------------------------------------------------------
_GDN_CUDA_V3_BF16_SRC = r"""
#define C 64
#define D 96
#define D4 24
#define CP 68

typedef unsigned int uint32_t;
typedef unsigned short uint16_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}
__device__ __forceinline__ uint16_t pack_bf16_one(float x) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(out) : "f"(x));
    return (uint16_t)(out & 0xFFFFu);
}
__device__ __forceinline__ void unpack_bf16x2(uint32_t v, float& lo, float& hi) {
    lo = __uint_as_float(v << 16);
    hi = __uint_as_float(v & 0xFFFF0000u);
}
__device__ __forceinline__ float4 load_f4_bf16(const uint16_t* p, int lane4) {
    uint2 v = __ldg(&((const uint2*)p)[lane4]);
    return make_float4(
        __uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u)
    );
}
__device__ __forceinline__ void store_f4_bf16(uint16_t* p, int lane4, float4 f) {
    ((uint2*)p)[lane4] = make_uint2(pack_bf16x2(f.x, f.y), pack_bf16x2(f.z, f.w));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float warp_prefix_sum(float v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float x = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += x;
    }
    return v;
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
__device__ __forceinline__ float4 mul4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 fma4s(float4 a, float s, float4 c) {
    return make_float4(fmaf(a.x, s, c.x), fmaf(a.y, s, c.y), fmaf(a.z, s, c.z), fmaf(a.w, s, c.w));
}
__device__ __forceinline__ float clamp20(float x) {
    // Propagate NaN instead of swallowing it via fminf/fmaxf.
    return (x < -20.0f) ? -20.0f : ((x > 20.0f) ? 20.0f : x);
}
__device__ __forceinline__ float fast_exp_c20(float d) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d * 1.4426950408889634f));
    return r;
}
__device__ __forceinline__ float fast_sig(float x) {
    // Propagate NaN instead of swallowing via fminf(NaN, 126.0f) == 126.0f.
    float raw = x * -1.4426950408889634f;
    float t = (raw > 126.0f) ? 126.0f : raw;
    float e, s;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(e + 1.0f));
    return s;
}
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    uint32_t addr;
    asm volatile("{ .reg .u64 u64a; cvta.to.shared.u64 u64a, %1; cvt.u32.u64 %0, u64a; }\n"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void st_global_cs_v4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// 1. gdn_in_prep_bf16
extern "C" __global__ void gdn_in_prep_bf16(
    const uint16_t* __restrict__ qkvg, const uint16_t* __restrict__ ab,
    uint16_t* __restrict__ q_n, uint16_t* __restrict__ k_n,
    float* __restrict__ a_c, uint16_t* __restrict__ rhs_w, uint16_t* __restrict__ rhs_u,
    uint16_t* __restrict__ q_sc,
    float* __restrict__ g_cum, float* __restrict__ bt_out,
    float* __restrict__ q_inv_out, float* __restrict__ k_inv_out,
    int N, int H
) {
    __shared__ float G[C];
    __shared__ float G_exp[C];
    __shared__ float B_s[C];
    const int c = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x;
    const int T_tot = N * C;
    const int HD_TOT = H * D;

    if (tid < C) {
        int tok = b * T_tot + c * C + tid;
        size_t ab_base = (size_t)tok * (size_t)(2 * H);
        float av = bf16_to_f32(ab[ab_base + h]);
        float bv_raw = bf16_to_f32(ab[ab_base + H + h]);
        a_c[tg * C + tid] = av;
        float neg_a = -fabsf(av);
        float ea = fast_exp_c20((neg_a < -87.0f) ? -87.0f : neg_a);
        float la_raw = ((av < 0.0f) ? av : (av - av)) - log1pf(ea);
        float la = (la_raw < -8.0f) ? -8.0f : la_raw;
        float bv = fast_sig(bv_raw);
        bt_out[tg * C + tid] = bv;
        B_s[tid] = bv;
        G[tid] = warp_prefix_sum(la, tid & 31);
    }
    __syncthreads();
    if (tid < C) {
        float g_val = (tid >= 32) ? (G[tid] + G[31]) : G[tid];
        G[tid] = g_val;
        g_cum[tg * C + tid] = g_val;
        G_exp[tid] = fast_exp_c20(g_val);
    }
    __syncthreads();

    const int sg = tid >> 5, lane = tid & 31;
    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int tok = b * T_tot + c * C + row;
        size_t tok_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(h * D);
        size_t dst_off = (size_t)(tg * C + row) * D;
        float4 q4 = (lane < D4) ? load_f4_bf16(qkvg + tok_off, lane) : make_float4(0,0,0,0);
        float4 k4 = (lane < D4) ? load_f4_bf16(qkvg + tok_off + HD_TOT, lane) : make_float4(0,0,0,0);
        float q_inv = __frcp_rn(fmaxf(sqrtf(warp_sum(dot4(q4, q4))), 1e-6f));
        float k_inv = __frcp_rn(fmaxf(sqrtf(warp_sum(dot4(k4, k4))), 1e-6f));
        if (lane == 0) {
            q_inv_out[tg * C + row] = q_inv;
            k_inv_out[tg * C + row] = k_inv;
        }
        if (lane < D4) {
            float g_exp = G_exp[row], bv = B_s[row];
            float4 qn = mul4(q4, q_inv);
            float4 kn = mul4(k4, k_inv);
            float4 v4 = load_f4_bf16(qkvg + tok_off + 2 * HD_TOT, lane);
            store_f4_bf16(q_n + dst_off, lane, qn);
            store_f4_bf16(k_n + dst_off, lane, kn);
            store_f4_bf16(q_sc + dst_off, lane, mul4(qn, g_exp));
            store_f4_bf16(rhs_w + dst_off, lane, mul4(kn, bv * g_exp));
            store_f4_bf16(rhs_u + dst_off, lane, mul4(v4, bv));
        }
    }
}

// 2. gdn_wy_inv_bf16
extern "C" __global__ void gdn_wy_inv_bf16(
    const uint16_t* __restrict__ kk, const float* __restrict__ g_cum, const float* __restrict__ bt,
    uint16_t* __restrict__ a_inv
) {
    __shared__ float A[C][CP];
    __shared__ float Tmp[32][36];
    __shared__ float G[C];
    __shared__ float B[C];
    int tg = blockIdx.x, tid = threadIdx.x;
    int base_1d = tg * C;
    size_t base_2d = (size_t)tg * (C * C);
    if (tid < C) { G[tid] = g_cum[base_1d + tid]; B[tid] = bt[base_1d + tid]; }
    __syncthreads();

    for (int idx = tid; idx < C * C; idx += 256) {
        int i = idx >> 6, j = idx & 63;
        float val = 0.0f;
        if (i == j) val = 1.0f;
        else if (j < i) val = B[i] * fast_exp_c20(clamp20(G[i] - G[j])) * bf16_to_f32(kk[base_2d + idx]);
        A[i][j] = val;
    }
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    if (lane < 8) {
        int r0 = warp * 8, j = lane;
        for (int r = 1; r < 8; r++) {
            float s = 0.0f;
            if (j < r) for (int k = j; k < r; k++) s = fmaf(A[r0 + r][r0 + k], A[r0 + k][r0 + j], s);
            __syncwarp(0xFFu);
            if (j < r) A[r0 + r][r0 + j] = -s;
            __syncwarp(0xFFu);
        }
    }
    __syncthreads();
    {
        int blk = tid >> 6, loc = tid & 63, r = loc >> 3, c = loc & 7, r0 = blk * 16;
        float acc = 0.0f;
        for (int k = 0; k <= r; k++) acc = fmaf(A[r0 + 8 + r][r0 + 8 + k], A[r0 + 8 + k][r0 + c], acc);
        Tmp[blk * 8 + r][c] = acc;
        __syncthreads();
        float acc2 = 0.0f;
        for (int k = c; k < 8; k++) acc2 = fmaf(Tmp[blk * 8 + r][k], A[r0 + k][r0 + c], acc2);
        A[r0 + 8 + r][r0 + c] = -acc2;
    }
    __syncthreads();
    {
        int blk = tid >> 7, loc = tid & 127, r0 = blk * 32;
        for (int pass = 0; pass < 2; pass++) {
            int idx = loc + pass * 128, r = idx >> 4, c = idx & 15;
            float acc = 0.0f;
            for (int k = 0; k <= r; k++) acc = fmaf(A[r0 + 16 + r][r0 + 16 + k], A[r0 + 16 + k][r0 + c], acc);
            Tmp[blk * 16 + r][c] = acc;
        }
        __syncthreads();
        for (int pass = 0; pass < 2; pass++) {
            int idx = loc + pass * 128, r = idx >> 4, c = idx & 15;
            float acc2 = 0.0f;
            for (int k = c; k < 16; k++) acc2 = fmaf(Tmp[blk * 16 + r][k], A[r0 + k][r0 + c], acc2);
            A[r0 + 16 + r][r0 + c] = -acc2;
        }
    }
    __syncthreads();
    for (int pass = 0; pass < 4; pass++) {
        int idx = tid + pass * 256, r = idx >> 5, c = idx & 31;
        float acc = 0.0f;
        for (int k = 0; k <= r; k++) acc = fmaf(A[32 + r][32 + k], A[32 + k][c], acc);
        Tmp[r][c] = acc;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; pass++) {
        int idx = tid + pass * 256, r = idx >> 5, c = idx & 31;
        float acc2 = 0.0f;
        for (int k = c; k < 32; k++) acc2 = fmaf(Tmp[r][k], A[k][c], acc2);
        A[32 + r][c] = -acc2;
    }
    __syncthreads();
    for (int idx8 = tid; idx8 < (C * C) / 8; idx8 += 256) {
        int i = idx8 >> 3, j = (idx8 & 7) * 8;
        uint4 out = make_uint4(
            pack_bf16x2(A[i][j], A[i][j+1]), pack_bf16x2(A[i][j+2], A[i][j+3]),
            pack_bf16x2(A[i][j+4], A[i][j+5]), pack_bf16x2(A[i][j+6], A[i][j+7])
        );
        *reinterpret_cast<uint4*>(a_inv + base_2d + i * C + j) = out;
    }
}

// 3. gdn_state_fwd_v3_bf16: Tensor-Core mma.m16n8k16, 1-wave 96 CTAs, 20.75 KB SMEM, FP32 S_reg!
extern "C" __global__ __launch_bounds__(128, 4)
void gdn_state_fwd_v3_bf16(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ U,
    const uint16_t* __restrict__ K_n, const float* __restrict__ g_cum,
    uint16_t* __restrict__ S_hist, uint16_t* __restrict__ U_adj, int NC
) {
    constexpr int WK_STRIDE = 104;
    constexpr int SU_STRIDE = 40;
    __shared__ __align__(16) uint16_t sWK[64][WK_STRIDE];
    __shared__ __align__(16) uint16_t sSU[96][SU_STRIDE];
    __shared__ float sKE[64];

    const int vb = blockIdx.x, bh = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 1, wn = wid & 1;
    const int gid = lane >> 2, tcol = lane & 3;
    const int a_row_p1 = (lane & 15), a_col_p1 = ((lane >> 4) & 1) << 3;
    const int a_t_p2 = (lane & 7) + (((lane >> 4) & 1) << 3), a_d_p2 = ((lane >> 3) & 1) << 3;
    const int b_k_off = (lane & 15), b_n_off = ((lane >> 4) & 1) << 3;

    float S_reg[3][2][4];
    #pragma unroll
    for (int m = 0; m < 3; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            S_reg[m][n][0] = S_reg[m][n][1] = S_reg[m][n][2] = S_reg[m][n][3] = 0.f;

    uint32_t* sSU_u32 = reinterpret_cast<uint32_t*>(sSU);
    const int load_r0 = tid >> 4, load_v4 = tid & 15;

    for (int c = 0; c < NC; ++c) {
        const size_t base_c = (size_t)(bh * NC + c);
        const uint16_t* W_c = W + base_c * (64 * 96);
        const uint16_t* U_c = U + base_c * (64 * 96) + vb * 32;
        const uint16_t* K_c = K_n + base_c * (64 * 96);
        const float* g_c = g_cum + base_c * 64;
        uint16_t* Sh_c = S_hist + base_c * (96 * 96) + vb * 32;
        uint16_t* Ua_c = U_adj + base_c * (64 * 96) + vb * 32;

        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            const int r0 = wm * 48 + mi * 16 + gid;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int cp = (wn * 16 + ni * 8) / 2 + tcol;
                sSU_u32[r0       * (SU_STRIDE / 2) + cp] = pack_bf16x2(S_reg[mi][ni][0], S_reg[mi][ni][1]);
                sSU_u32[(r0 + 8) * (SU_STRIDE / 2) + cp] = pack_bf16x2(S_reg[mi][ni][2], S_reg[mi][ni][3]);
            }
        }
        if (load_v4 < 12) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = load_r0 + it * 8;
                *reinterpret_cast<uint4*>(&sWK[r][load_v4 * 8]) = __ldg(reinterpret_cast<const uint4*>(W_c + r * 96 + load_v4 * 8));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 384; idx += 128) {
            const int r = idx >> 2, v4 = idx & 3;
            st_global_cs_v4(Sh_c + r * 96 + v4 * 8, *reinterpret_cast<const uint4*>(&sSU[r][v4 * 8]));
        }

        float U_acc[2][2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                U_acc[m][n][0] = U_acc[m][n][1] = U_acc[m][n][2] = U_acc[m][n][3] = 0.f;

        #pragma unroll
        for (int k = 0; k < 96; k += 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, smem_u32addr(&sSU[k + b_k_off][wn * 16 + b_n_off]));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&sWK[wm * 32 + mi * 16 + a_row_p1][k + a_col_p1]));
                mma_m16n8k16_bf16(U_acc[mi][0][0], U_acc[mi][0][1], U_acc[mi][0][2], U_acc[mi][0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(U_acc[mi][1][0], U_acc[mi][1][1], U_acc[mi][1][2], U_acc[mi][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        const float g_end = __ldg(g_c + 63);
        const float dec = fast_exp_c20(g_end);
        if (tid < 64) sKE[tid] = fast_exp_c20(clamp20(g_end - __ldg(g_c + tid)));
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + gid;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn * 16 + ni * 8 + tcol * 2;
                float u00, u01, u10, u11;
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(U_c + r0       * 96 + col)), u00, u01);
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(U_c + (r0 + 8) * 96 + col)), u10, u11);
                sSU_u32[r0       * (SU_STRIDE / 2) + (col >> 1)] = pack_bf16x2(u00 - U_acc[mi][ni][0], u01 - U_acc[mi][ni][1]);
                sSU_u32[(r0 + 8) * (SU_STRIDE / 2) + (col >> 1)] = pack_bf16x2(u10 - U_acc[mi][ni][2], u11 - U_acc[mi][ni][3]);
            }
        }
        if (load_v4 < 12) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = load_r0 + it * 8;
                const float ke = sKE[r];
                uint4 kv = __ldg(reinterpret_cast<const uint4*>(K_c + r * 96 + load_v4 * 8));
                float f0, f1, f2, f3, f4, f5, f6, f7;
                unpack_bf16x2(kv.x, f0, f1); unpack_bf16x2(kv.y, f2, f3);
                unpack_bf16x2(kv.z, f4, f5); unpack_bf16x2(kv.w, f6, f7);
                uint4 out = make_uint4(
                    pack_bf16x2(f0 * ke, f1 * ke), pack_bf16x2(f2 * ke, f3 * ke),
                    pack_bf16x2(f4 * ke, f5 * ke), pack_bf16x2(f6 * ke, f7 * ke)
                );
                *reinterpret_cast<uint4*>(&sWK[r][load_v4 * 8]) = out;
            }
        }
        #pragma unroll
        for (int m = 0; m < 3; ++m)
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                S_reg[m][n][0] *= dec; S_reg[m][n][1] *= dec;
                S_reg[m][n][2] *= dec; S_reg[m][n][3] *= dec;
            }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            const int r = idx >> 2, v4 = idx & 3;
            st_global_cs_v4(Ua_c + r * 96 + v4 * 8, *reinterpret_cast<const uint4*>(&sSU[r][v4 * 8]));
        }

        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, smem_u32addr(&sSU[k + b_k_off][wn * 16 + b_n_off]));
            #pragma unroll
            for (int mi = 0; mi < 3; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_trans(a0, a1, a2, a3, smem_u32addr(&sWK[k + a_t_p2][wm * 48 + mi * 16 + a_d_p2]));
                mma_m16n8k16_bf16(S_reg[mi][0][0], S_reg[mi][0][1], S_reg[mi][0][2], S_reg[mi][0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(S_reg[mi][1][0], S_reg[mi][1][1], S_reg[mi][1][2], S_reg[mi][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        __syncthreads();
    }
}

// 4. gdn_state_bwd_v3_bf16
extern "C" __global__ __launch_bounds__(128, 4)
void gdn_state_bwd_v3_bf16(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ K_n,
    const float* __restrict__ g_cum, const uint16_t* __restrict__ S_hist,
    const uint16_t* __restrict__ dS_o, const uint16_t* __restrict__ du_o,
    uint16_t* __restrict__ dS_hist, uint16_t* __restrict__ du_adj,
    float* __restrict__ d_dec_part, int NC
) {
    constexpr int WK_STRIDE = 104;
    constexpr int SU_STRIDE = 40;
    __shared__ __align__(16) uint16_t sWK[64][WK_STRIDE];
    __shared__ __align__(16) uint16_t sSU[96][SU_STRIDE];
    __shared__ float sKE[64];
    __shared__ float sDot[4];

    const int vb = blockIdx.x, bh = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 1, wn = wid & 1;
    const int gid = lane >> 2, tcol = lane & 3;
    const int a_row_p1 = (lane & 15), a_col_p1 = ((lane >> 4) & 1) << 3;
    const int a_t_p2 = (lane & 7) + (((lane >> 4) & 1) << 3), a_d_p2 = ((lane >> 3) & 1) << 3;
    const int b_k_off = (lane & 15), b_n_off = ((lane >> 4) & 1) << 3;

    float dS_reg[3][2][4];
    #pragma unroll
    for (int m = 0; m < 3; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            dS_reg[m][n][0] = dS_reg[m][n][1] = dS_reg[m][n][2] = dS_reg[m][n][3] = 0.f;

    uint32_t* sSU_u32 = reinterpret_cast<uint32_t*>(sSU);
    const int load_r0 = tid >> 4, load_v4 = tid & 15;

    for (int c = NC - 1; c >= 0; --c) {
        const size_t base_c = (size_t)(bh * NC + c);
        const uint16_t* W_c   = W + base_c * (64 * 96);
        const uint16_t* K_c   = K_n + base_c * (64 * 96);
        const float*    g_c   = g_cum + base_c * 64;
        const uint16_t* Sh_c  = S_hist + base_c * (96 * 96) + vb * 32;
        const uint16_t* dSo_c = dS_o + base_c * (96 * 96) + vb * 32;
        const uint16_t* duo_c = du_o + base_c * (64 * 96) + vb * 32;
        uint16_t* dSh_c = dS_hist + base_c * (96 * 96) + vb * 32;
        uint16_t* dua_c = du_adj + base_c * (64 * 96) + vb * 32;

        const float g_end = __ldg(g_c + 63);
        const float dec = fast_exp_c20(g_end);
        if (tid < 64) sKE[tid] = fast_exp_c20(clamp20(g_end - __ldg(g_c + tid)));

        float local_dot = 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            const int r0 = wm * 48 + mi * 16 + gid;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn * 16 + ni * 8 + tcol * 2;
                const int cp = col >> 1;
                sSU_u32[r0       * (SU_STRIDE / 2) + cp] = pack_bf16x2(dS_reg[mi][ni][0], dS_reg[mi][ni][1]);
                sSU_u32[(r0 + 8) * (SU_STRIDE / 2) + cp] = pack_bf16x2(dS_reg[mi][ni][2], dS_reg[mi][ni][3]);
                float s00, s01, s10, s11;
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(Sh_c + r0       * 96 + col)), s00, s01);
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(Sh_c + (r0 + 8) * 96 + col)), s10, s11);
                local_dot = fmaf(dS_reg[mi][ni][0], s00, fmaf(dS_reg[mi][ni][1], s01,
                            fmaf(dS_reg[mi][ni][2], s10, fmaf(dS_reg[mi][ni][3], s11, local_dot))));
            }
        }
        local_dot = warp_sum(local_dot);
        if (lane == 0) sDot[wid] = local_dot;
        __syncthreads();

        if (tid == 0) {
            d_dec_part[base_c * 3 + vb] = (sDot[0] + sDot[1]) + (sDot[2] + sDot[3]);
        }
        #pragma unroll
        for (int idx = tid; idx < 384; idx += 128) {
            const int r = idx >> 2, v4 = idx & 3;
            st_global_cs_v4(dSh_c + r * 96 + v4 * 8, *reinterpret_cast<const uint4*>(&sSU[r][v4 * 8]));
        }
        if (load_v4 < 12) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = load_r0 + it * 8;
                const float ke = sKE[r];
                uint4 kv = __ldg(reinterpret_cast<const uint4*>(K_c + r * 96 + load_v4 * 8));
                float f0, f1, f2, f3, f4, f5, f6, f7;
                unpack_bf16x2(kv.x, f0, f1); unpack_bf16x2(kv.y, f2, f3);
                unpack_bf16x2(kv.z, f4, f5); unpack_bf16x2(kv.w, f6, f7);
                uint4 out = make_uint4(
                    pack_bf16x2(f0 * ke, f1 * ke), pack_bf16x2(f2 * ke, f3 * ke),
                    pack_bf16x2(f4 * ke, f5 * ke), pack_bf16x2(f6 * ke, f7 * ke)
                );
                *reinterpret_cast<uint4*>(&sWK[r][load_v4 * 8]) = out;
            }
        }
        __syncthreads();

        float du_acc[2][2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                du_acc[m][n][0] = du_acc[m][n][1] = du_acc[m][n][2] = du_acc[m][n][3] = 0.f;

        #pragma unroll
        for (int k = 0; k < 96; k += 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, smem_u32addr(&sSU[k + b_k_off][wn * 16 + b_n_off]));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&sWK[wm * 32 + mi * 16 + a_row_p1][k + a_col_p1]));
                mma_m16n8k16_bf16(du_acc[mi][0][0], du_acc[mi][0][1], du_acc[mi][0][2], du_acc[mi][0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(du_acc[mi][1][0], du_acc[mi][1][1], du_acc[mi][1][2], du_acc[mi][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + gid;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn * 16 + ni * 8 + tcol * 2;
                float u00, u01, u10, u11;
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(duo_c + r0       * 96 + col)), u00, u01);
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(duo_c + (r0 + 8) * 96 + col)), u10, u11);
                uint32_t p0 = pack_bf16x2(u00 + du_acc[mi][ni][0], u01 + du_acc[mi][ni][1]);
                uint32_t p1 = pack_bf16x2(u10 + du_acc[mi][ni][2], u11 + du_acc[mi][ni][3]);
                sSU_u32[r0       * (SU_STRIDE / 2) + (col >> 1)] = p0 ^ 0x80008000u;
                sSU_u32[(r0 + 8) * (SU_STRIDE / 2) + (col >> 1)] = p1 ^ 0x80008000u;
            }
        }
        if (load_v4 < 12) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = load_r0 + it * 8;
                *reinterpret_cast<uint4*>(&sWK[r][load_v4 * 8]) = __ldg(reinterpret_cast<const uint4*>(W_c + r * 96 + load_v4 * 8));
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            const int r0 = wm * 48 + mi * 16 + gid;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn * 16 + ni * 8 + tcol * 2;
                float o00, o01, o10, o11;
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(dSo_c + r0       * 96 + col)), o00, o01);
                unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(dSo_c + (r0 + 8) * 96 + col)), o10, o11);
                dS_reg[mi][ni][0] = fmaf(dS_reg[mi][ni][0], dec, o00);
                dS_reg[mi][ni][1] = fmaf(dS_reg[mi][ni][1], dec, o01);
                dS_reg[mi][ni][2] = fmaf(dS_reg[mi][ni][2], dec, o10);
                dS_reg[mi][ni][3] = fmaf(dS_reg[mi][ni][3], dec, o11);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            const int r = idx >> 2, v4 = idx & 3;
            uint4 nv = *reinterpret_cast<const uint4*>(&sSU[r][v4 * 8]);
            uint4 pv = make_uint4(nv.x ^ 0x80008000u, nv.y ^ 0x80008000u, nv.z ^ 0x80008000u, nv.w ^ 0x80008000u);
            st_global_cs_v4(dua_c + r * 96 + v4 * 8, pv);
        }

        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, smem_u32addr(&sSU[k + b_k_off][wn * 16 + b_n_off]));
            #pragma unroll
            for (int mi = 0; mi < 3; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_trans(a0, a1, a2, a3, smem_u32addr(&sWK[k + a_t_p2][wm * 48 + mi * 16 + a_d_p2]));
                mma_m16n8k16_bf16(dS_reg[mi][0][0], dS_reg[mi][0][1], dS_reg[mi][0][2], dS_reg[mi][0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(dS_reg[mi][1][0], dS_reg[mi][1][1], dS_reg[mi][1][2], dS_reg[mi][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        __syncthreads();
    }
}

// 5. gdn_qk_mask_bf16
extern "C" __global__ void gdn_qk_mask_bf16(uint16_t* __restrict__ qk, const float* __restrict__ g_cum) {
    __shared__ float G[C];
    int tg = blockIdx.x, tid = threadIdx.x;
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    __syncthreads();
    size_t base = (size_t)tg * (C * C);
    for (int idx = tid; idx < C * C; idx += 256) {
        int i = idx >> 6, j = idx & 63;
        if (j <= i) {
            float v = bf16_to_f32(qk[base + idx]) * fast_exp_c20(clamp20(G[i] - G[j]));
            qk[base + idx] = pack_bf16_one(v);
        } else {
            qk[base + idx] = 0;
        }
    }
}

// 6. gdn_out_fuse_bf16 (supports both FP32 and BF16 y_out)
extern "C" __global__ void gdn_out_fuse_bf16(
    const uint16_t* __restrict__ o_sum, const uint16_t* __restrict__ qkvg,
    const float* __restrict__ o_norm_w, float* __restrict__ o_rstd_out, void* __restrict__ y_out,
    int N, int H, int out_bf16
) {
    constexpr float INV_D = 1.0f / 96.0f;
    const int c = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const int T_tot = N * C, HD_TOT = H * D;
    const float4 w4 = (lane < D4) ? __ldg(&((const float4*)o_norm_w)[lane]) : make_float4(0,0,0,0);
    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int tok = b * T_tot + c * C + row;
        size_t c_off = (size_t)(tg * C + row) * D;
        size_t bt_off = (size_t)(tok * H + h) * D;
        size_t g_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(3 * HD_TOT + h * D);
        float4 os = (lane < D4) ? load_f4_bf16(o_sum + c_off, lane) : make_float4(0,0,0,0);
        float rstd = rsqrtf(fmaf(warp_sum(dot4(os, os)), INV_D, 1e-6f));
        if (lane == 0) o_rstd_out[tg * C + row] = rstd;
        if (lane < D4) {
            float4 g4 = load_f4_bf16(qkvg + g_off, lane);
            float4 y4 = make_float4(
                os.x * rstd * w4.x * (g4.x * fast_sig(g4.x)),
                os.y * rstd * w4.y * (g4.y * fast_sig(g4.y)),
                os.z * rstd * w4.z * (g4.z * fast_sig(g4.z)),
                os.w * rstd * w4.w * (g4.w * fast_sig(g4.w))
            );
            if (out_bf16) store_f4_bf16(reinterpret_cast<uint16_t*>(y_out) + bt_off, lane, y4);
            else ((float4*)(reinterpret_cast<float*>(y_out) + bt_off))[lane] = y4;
        }
    }
}

// 7. gdn_out_bwd_bf16 (supports both FP32 and BF16 dy)
extern "C" __global__ void gdn_out_bwd_bf16(
    const void* __restrict__ dy, const uint16_t* __restrict__ o_sum, const float* __restrict__ o_rstd,
    const uint16_t* __restrict__ qkvg, const float* __restrict__ o_norm_w,
    uint16_t* __restrict__ do_out, uint16_t* __restrict__ dqkvg, float* __restrict__ dw_part,
    int N, int H, int dy_bf16
) {
    constexpr float INV_D = 1.0f / 96.0f;
    __shared__ float4 W_acc[8][D4];
    const int c = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const int T_tot = N * C, HD_TOT = H * D;
    const float4 w4 = (lane < D4) ? __ldg(&((const float4*)o_norm_w)[lane]) : make_float4(0,0,0,0);
    float4 dw_local = make_float4(0,0,0,0);

    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg;
        int tok = b * T_tot + c * C + row;
        size_t c_off = (size_t)(tg * C + row) * D;
        size_t bt_off = (size_t)(tok * H + h) * D;
        size_t dg_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(3 * HD_TOT + h * D);
        float rstd = o_rstd[tg * C + row];
        float4 dy4=make_float4(0,0,0,0), os4=make_float4(0,0,0,0), g4=make_float4(0,0,0,0);
        float4 sig=make_float4(0,0,0,0), sg4=make_float4(0,0,0,0), dsw=make_float4(0,0,0,0);
        if (lane < D4) {
            dy4 = dy_bf16
                ? load_f4_bf16(reinterpret_cast<const uint16_t*>(dy) + bt_off, lane)
                : __ldg(&((const float4*)(reinterpret_cast<const float*>(dy) + bt_off))[lane]);
            os4 = load_f4_bf16(o_sum + c_off, lane);
            g4  = load_f4_bf16(qkvg + dg_off, lane);
            sig = make_float4(fast_sig(g4.x), fast_sig(g4.y), fast_sig(g4.z), fast_sig(g4.w));
            sg4 = make_float4(g4.x * sig.x, g4.y * sig.y, g4.z * sig.z, g4.w * sig.w);
            dsw = make_float4(dy4.x * sg4.x * w4.x, dy4.y * sg4.y * w4.y, dy4.z * sg4.z * w4.z, dy4.w * sg4.w * w4.w);
        }
        float neg_coeff = -(warp_sum(dot4(dsw, os4)) * rstd * rstd * rstd) * INV_D;
        if (lane < D4) {
            float4 norm4 = mul4(os4, rstd);
            float4 dsg = make_float4(
                sig.x * fmaf(g4.x, 1.0f - sig.x, 1.0f), sig.y * fmaf(g4.y, 1.0f - sig.y, 1.0f),
                sig.z * fmaf(g4.z, 1.0f - sig.z, 1.0f), sig.w * fmaf(g4.w, 1.0f - sig.w, 1.0f)
            );
            store_f4_bf16(dqkvg + dg_off, lane, make_float4(
                dy4.x * norm4.x * w4.x * dsg.x, dy4.y * norm4.y * w4.y * dsg.y,
                dy4.z * norm4.z * w4.z * dsg.z, dy4.w * norm4.w * w4.w * dsg.w
            ));
            store_f4_bf16(do_out + c_off, lane, make_float4(
                fmaf(os4.x, neg_coeff, dsw.x * rstd), fmaf(os4.y, neg_coeff, dsw.y * rstd),
                fmaf(os4.z, neg_coeff, dsw.z * rstd), fmaf(os4.w, neg_coeff, dsw.w * rstd)
            ));
            dw_local = make_float4(
                fmaf(dy4.x * sg4.x, norm4.x, dw_local.x), fmaf(dy4.y * sg4.y, norm4.y, dw_local.y),
                fmaf(dy4.z * sg4.z, norm4.z, dw_local.z), fmaf(dy4.w * sg4.w, norm4.w, dw_local.w)
            );
        }
    }
    if (lane < D4) W_acc[sg][lane] = dw_local;
    __syncthreads();
    if (sg == 0 && lane < D4) {
        float4 s = make_float4(0,0,0,0);
        #pragma unroll
        for (int k = 0; k < 8; k++) s = add4(s, W_acc[k][lane]);
        ((float4*)(dw_part + (size_t)tg * D))[lane] = s;
    }
}

// 8. gdn_recompute_qsc_bf16
extern "C" __global__ void gdn_recompute_qsc_bf16(
    const uint16_t* __restrict__ q_n, const float* __restrict__ g_cum, uint16_t* __restrict__ q_sc
) {
    __shared__ float G_exp[C];
    int tg = blockIdx.x, tid = threadIdx.x;
    if (tid < C) G_exp[tid] = fast_exp_c20(g_cum[tg * C + tid]);
    __syncthreads();
    int sg = tid >> 5, lane = tid & 31;
    if (lane < D4) {
        for (int step = 0; step < 8; step++) {
            int row = step * 8 + sg;
            size_t off = (size_t)(tg * C + row) * D;
            store_f4_bf16(q_sc + off, lane, mul4(load_f4_bf16(q_n + off, lane), G_exp[row]));
        }
    }
}

// 9. gdn_bwd_qk_elem_bf16
extern "C" __global__ void gdn_bwd_qk_elem_bf16(
    const uint16_t* __restrict__ qk_raw, const uint16_t* __restrict__ dM_qk, const float* __restrict__ g_cum,
    uint16_t* __restrict__ M_qk, uint16_t* __restrict__ dqk_raw, float* __restrict__ dG_qk
) {
    __shared__ float G[C];
    __shared__ float RowSum[C];
    __shared__ float ColSum[8][C];
    int tg = blockIdx.x, tid = threadIdx.x;
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    int sg = tid >> 5, lane = tid & 31;
    __syncthreads();
    float col0 = 0.0f, col1 = 0.0f;
    size_t base = (size_t)tg * (C * C);
    for (int r_off = 0; r_off < 8; r_off++) {
        int i = sg * 8 + r_off;
        float gi = G[i], r_acc = 0.0f;
        for (int h2 = 0; h2 < 2; h2++) {
            int j = lane + h2 * 32;
            size_t idx = base + i * C + j;
            if (j <= i) {
                float raw_d = gi - G[j];
                float e = fast_exp_c20(clamp20(raw_d));
                float qv = bf16_to_f32(qk_raw[idx]) * e;
                float dv = bf16_to_f32(dM_qk[idx]);
                M_qk[idx] = pack_bf16_one(qv);
                dqk_raw[idx] = pack_bf16_one(dv * e);
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dv * qv) : 0.0f;
                r_acc += mdg;
                if (h2 == 0) col0 += mdg; else col1 += mdg;
            } else {
                M_qk[idx] = 0; dqk_raw[idx] = 0;
            }
        }
        r_acc = warp_sum(r_acc);
        if (lane == 0) RowSum[i] = r_acc;
    }
    ColSum[sg][lane] = col0; ColSum[sg][lane + 32] = col1;
    __syncthreads();
    if (tid < C) {
        float cs_v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) cs_v += ColSum[s][tid];
        dG_qk[tg * C + tid] = RowSum[tid] - cs_v;
    }
}

// 10. gdn_bwd_wy_elem_bf16
extern "C" __global__ void gdn_bwd_wy_elem_bf16(
    const uint16_t* __restrict__ dA_raw, const uint16_t* __restrict__ kk,
    const float* __restrict__ g_cum, const float* __restrict__ bt,
    uint16_t* __restrict__ dkk_sym, float* __restrict__ dbt_A, float* __restrict__ dG_A
) {
    __shared__ float S_sym[C][CP];
    __shared__ float G[C];
    __shared__ float B[C];
    __shared__ float RowSum[C];
    __shared__ float ColSum[8][C];
    int tg = blockIdx.x, tid = threadIdx.x;
    if (tid < C) { G[tid] = g_cum[tg * C + tid]; B[tid] = bt[tg * C + tid]; }
    int sg = tid >> 5, lane = tid & 31;
    __syncthreads();
    float col0 = 0.0f, col1 = 0.0f;
    size_t base = (size_t)tg * (C * C);
    for (int r_off = 0; r_off < 8; r_off++) {
        int i = sg * 8 + r_off;
        float gi = G[i], bi = B[i], r_acc = 0.0f, b_acc = 0.0f;
        for (int h2 = 0; h2 < 2; h2++) {
            int j = lane + h2 * 32;
            size_t idx = base + i * C + j;
            if (j < i) {
                float raw_d = gi - G[j];
                float e = fast_exp_c20(clamp20(raw_d));
                float da = -bf16_to_f32(dA_raw[idx]);
                float kv = bf16_to_f32(kk[idx]);
                float da_e = da * e;
                float dkk_v = da_e * bi;
                S_sym[i][j] = dkk_v;
                S_sym[j][i] = dkk_v;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dkk_v * kv) : 0.0f;
                r_acc += mdg;
                if (h2 == 0) col0 += mdg; else col1 += mdg;
                b_acc = fmaf(da_e, kv, b_acc);
            } else if (j == i) {
                S_sym[i][j] = 0.0f;
            }
        }
        r_acc = warp_sum(r_acc);
        b_acc = warp_sum(b_acc);
        if (lane == 0) { RowSum[i] = r_acc; dbt_A[tg * C + i] = b_acc; }
    }
    ColSum[sg][lane] = col0; ColSum[sg][lane + 32] = col1;
    __syncthreads();
    for (int idx8 = tid; idx8 < (C * C) / 8; idx8 += 256) {
        int i = idx8 >> 3, j = (idx8 & 7) * 8;
        *reinterpret_cast<uint4*>(dkk_sym + base + i * C + j) = make_uint4(
            pack_bf16x2(S_sym[i][j], S_sym[i][j+1]), pack_bf16x2(S_sym[i][j+2], S_sym[i][j+3]),
            pack_bf16x2(S_sym[i][j+4], S_sym[i][j+5]), pack_bf16x2(S_sym[i][j+6], S_sym[i][j+7])
        );
    }
    if (tid < C) {
        float cs_v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) cs_v += ColSum[s][tid];
        dG_A[tg * C + tid] = RowSum[tid] - cs_v;
    }
}

// 11. gdn_in_bwd_bf16
extern "C" __global__ void gdn_in_bwd_bf16(
    const uint16_t* __restrict__ dq_in, const uint16_t* __restrict__ dk_in,
    const uint16_t* __restrict__ drhs_w_neg, const uint16_t* __restrict__ drhs_u,
    const uint16_t* __restrict__ dk_end, const uint16_t* __restrict__ dq_sc,
    const uint16_t* __restrict__ q_n, const uint16_t* __restrict__ k_n, const uint16_t* __restrict__ qkvg,
    const float* __restrict__ q_inv, const float* __restrict__ k_inv, const float* __restrict__ g_cum,
    const float* __restrict__ bt, const float* __restrict__ a_c,
    const float* __restrict__ dG_qk, const float* __restrict__ dG_A,
    const float* __restrict__ dbt_A, const float* __restrict__ d_dec_part,
    uint16_t* __restrict__ dqkvg, uint16_t* __restrict__ dab, int N, int H
) {
    __shared__ float G[C];
    __shared__ float G_exp[C];
    __shared__ float KE_exp[C];
    __shared__ float KE_in[C];
    __shared__ float B_s[C];
    __shared__ float DG[C];
    __shared__ float DKEND_G[C];
    const int c = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tg = (b * H + h) * N + c;
    const int tid = threadIdx.x, T_tot = N * C, HD_TOT = H * D;

    if (tid < C) { G[tid] = g_cum[tg * C + tid]; B_s[tid] = bt[tg * C + tid]; }
    __syncthreads();
    const float g_end = G[C - 1];
    if (tid < C) {
        float gv = G[tid], ge_raw = g_end - gv;
        G_exp[tid] = fast_exp_c20(gv);
        KE_exp[tid] = fast_exp_c20(clamp20(ge_raw));
        KE_in[tid] = (ge_raw > -20.0f && ge_raw < 20.0f) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int sg = tid >> 5, lane = tid & 31;
    for (int step = 0; step < 8; step++) {
        int row = step * 8 + sg, id1 = tg * C + row;
        size_t c_off = (size_t)id1 * D;
        int tok = b * T_tot + c * C + row;
        size_t tok_off = (size_t)tok * (size_t)(4 * HD_TOT) + (size_t)(h * D);
        float bv = B_s[row], g_exp = G_exp[row], ke_exp = KE_exp[row], ke_in = KE_in[row];
        float q_i = q_inv[id1], k_i = k_inv[id1], bt_gexp = bv * g_exp;

        float4 q4=make_float4(0,0,0,0), k4=make_float4(0,0,0,0), v4=make_float4(0,0,0,0);
        float4 dqs=make_float4(0,0,0,0), drw=make_float4(0,0,0,0), dru=make_float4(0,0,0,0), dke=make_float4(0,0,0,0);
        float4 dq_t=make_float4(0,0,0,0), dk_t=make_float4(0,0,0,0);
        if (lane < D4) {
            q4  = load_f4_bf16(q_n + c_off, lane);
            k4  = load_f4_bf16(k_n + c_off, lane);
            v4  = load_f4_bf16(qkvg + tok_off + 2 * HD_TOT, lane);
            dqs = load_f4_bf16(dq_sc + c_off, lane);
            float4 drw_n = load_f4_bf16(drhs_w_neg + c_off, lane);
            drw = make_float4(-drw_n.x, -drw_n.y, -drw_n.z, -drw_n.w);
            dru = load_f4_bf16(drhs_u + c_off, lane);
            dke = load_f4_bf16(dk_end + c_off, lane);
            dq_t = fma4s(dqs, g_exp, load_f4_bf16(dq_in + c_off, lane));
            dk_t = fma4s(drw, bt_gexp, fma4s(dke, ke_exp, load_f4_bf16(dk_in + c_off, lane)));
        }
        float dG_qsc = warp_sum(dot4(dqs, q4)) * g_exp;
        float drw_dot_k = warp_sum(dot4(drw, k4));
        float dG_rw = drw_dot_k * bt_gexp;
        float dbt_rw = drw_dot_k * g_exp;
        float dG_ke = warp_sum(dot4(dke, k4)) * (ke_exp * ke_in);
        float dbt_ru = warp_sum(dot4(dru, v4));
        float dq_dot_q = warp_sum(dot4(dq_t, q4));
        float dk_dot_k = warp_sum(dot4(dk_t, k4));
        if (lane < D4) {
            float neg_qp = (q_i < 9.99999e5f) ? -dq_dot_q : 0.0f;
            float neg_kp = (k_i < 9.99999e5f) ? -dk_dot_k : 0.0f;
            store_f4_bf16(dqkvg + tok_off, lane, mul4(fma4s(q4, neg_qp, dq_t), q_i));
            store_f4_bf16(dqkvg + tok_off + HD_TOT, lane, mul4(fma4s(k4, neg_kp, dk_t), k_i));
            store_f4_bf16(dqkvg + tok_off + 2 * HD_TOT, lane, mul4(dru, bv));
        }
        if (lane == 0) {
            DKEND_G[row] = dG_ke;
            DG[row] = dG_qk[id1] + dG_A[id1] + dG_qsc + dG_rw - dG_ke;
            float db_v = (dbt_A[id1] + dbt_rw + dbt_ru) * bv * (1.0f - bv);
            dab[(size_t)tok * (size_t)(2 * H) + (size_t)(H + h)] = pack_bf16_one(db_v);
        }
    }
    __syncthreads();
    if (tid < C) {
        float wsum = warp_sum(DKEND_G[tid]);
        if (lane == 0) G[sg] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        const float* dp = d_dec_part + tg * 3;
        float d_dec_v = (dp[0] + dp[1]) + dp[2];
        DG[C - 1] += (G[0] + G[1]) + d_dec_v * G_exp[C - 1];
    }
    __syncthreads();
    if (tid < C) {
        int rtid = (C - 1) - tid;
        DKEND_G[tid] = warp_prefix_sum(DG[rtid], tid & 31);
    }
    __syncthreads();
    if (tid < C) {
        int rtid = (C - 1) - tid;
        float dla = (tid >= 32) ? (DKEND_G[tid] + DKEND_G[31]) : DKEND_G[tid];
        float av_r = a_c[tg * C + rtid];
        float neg_a = -fabsf(av_r);
        float ea = fast_exp_c20((neg_a < -87.0f) ? -87.0f : neg_a);
        float la_r = ((av_r < 0.0f) ? av_r : (av_r - av_r)) - log1pf(ea);
        float one_minus_sig = ((av_r >= 0.0f) ? ea : 1.0f) * __frcp_rn(1.0f + ea);
        int tok_r = b * T_tot + c * C + rtid;
        float da_v = (la_r <= -8.0f) ? 0.0f : (dla * one_minus_sig);
        dab[(size_t)tok_r * (size_t)(2 * H) + (size_t)h] = pack_bf16_one(da_v);
    }
}
"""

_FN_NAMES = (
    "gdn_in_prep", "gdn_wy_inv_fast", "gdn_state_fwd", "gdn_state_bwd",
    "gdn_qk_mask_inplace", "gdn_out_fuse", "gdn_out_bwd", "gdn_recompute_qsc",
    "gdn_bwd_qk_elem", "gdn_bwd_wy_elem", "gdn_in_bwd",
)
_FN_NAMES_V3_BF16 = (
    "gdn_in_prep_bf16", "gdn_wy_inv_bf16", "gdn_state_fwd_v3_bf16", "gdn_state_bwd_v3_bf16",
    "gdn_qk_mask_bf16", "gdn_out_fuse_bf16", "gdn_out_bwd_bf16", "gdn_recompute_qsc_bf16",
    "gdn_bwd_qk_elem_bf16", "gdn_bwd_wy_elem_bf16", "gdn_in_bwd_bf16",
)
_BF16_TC_CAP_CACHE = {}


def _get_fns(device):
    return cuda_rtc.load_module(_GDN_CUDA_SRC, "deltanet_cuda_v2", _FN_NAMES, device=device, name="deltanet_cuda.cu")


def _get_fns_v3_bf16(device):
    return cuda_rtc.load_module(
        _GDN_CUDA_V3_BF16_SRC, "deltanet_cuda_v3_bf16", _FN_NAMES_V3_BF16,
        device=device, name="deltanet_cuda_v3_bf16.cu",
    )


def _fp32_forced():
    return os.environ.get("CROWDGPT_GDN_CUDA_FP32", "0").strip().lower() in ("1", "true", "yes")


def _can_use_bf16_tc(device):
    if _fp32_forced():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _BF16_TC_CAP_CACHE.get(idx)
    if ok is None:
        try:
            major, _ = torch.cuda.get_device_capability(idx)
            ok = int(major) >= 8
        except Exception:
            ok = False
        _BF16_TC_CAP_CACHE[idx] = ok
    return ok


def _register_ops():
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "deltanet_cuda_fwd"):
        return True
    lib = torch.library

    @lib.custom_op("crowdgpt::deltanet_cuda_fwd", mutates_args=())
    def _fwd(
        qkvg: torch.Tensor, ab: torch.Tensor, o_norm_w: torch.Tensor,
        cs: int, nh: int, hd: int, out_bf16: int, use_bf16_tc: int,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor,
    ]:
        dev = qkvg.device
        qkvg_c = qkvg.contiguous()
        ab_c = (ab if ab.dtype == qkvg_c.dtype else ab.to(qkvg_c.dtype)).contiguous()
        onw_c = o_norm_w.float().contiguous()
        B, T, _ = qkvg_c.shape
        N = T // cs
        BH = B * nh
        BHN = BH * N
        io_bf16 = 1 if qkvg_c.dtype == torch.bfloat16 else 0
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32

        if use_bf16_tc and io_bf16:
            fns = _get_fns_v3_bf16(dev)
            bf, f32 = torch.bfloat16, torch.float32
            with torch.amp.autocast("cuda", enabled=False):
                q_n = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                k_n = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                a_c = torch.empty((BHN, cs), dtype=f32, device=dev)
                rhs_w = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                rhs_u = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                q_sc = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                g_cum = torch.empty((BHN, cs), dtype=f32, device=dev)
                bt = torch.empty((BHN, cs), dtype=f32, device=dev)
                dec = torch.empty((0,), dtype=f32, device=dev)
                q_inv = torch.empty((BHN, cs), dtype=f32, device=dev)
                k_inv = torch.empty((BHN, cs), dtype=f32, device=dev)

                cuda_rtc.launch(
                    fns["gdn_in_prep_bf16"], (N, nh, B), 256,
                    qkvg_c, ab_c, q_n, k_n, a_c, rhs_w, rhs_u, q_sc,
                    g_cum, bt, q_inv, k_inv, N, nh,
                )

                kk = torch.bmm(k_n, k_n.transpose(1, 2))
                a_inv = torch.empty((BHN, cs, cs), dtype=bf, device=dev)
                cuda_rtc.launch(fns["gdn_wy_inv_bf16"], BHN, 256, kk, g_cum, bt, a_inv)
                del kk

                w_all = torch.bmm(a_inv, rhs_w)
                u_all = torch.bmm(a_inv, rhs_u)
                del rhs_w, rhs_u

                S_hist = torch.empty((BH, N, hd, hd), dtype=bf, device=dev)
                u_adj = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                cuda_rtc.launch(
                    fns["gdn_state_fwd_v3_bf16"], (3, BH), 128,
                    w_all, u_all, k_n, g_cum, S_hist, u_adj, N,
                )

                o_sum = torch.bmm(q_sc, S_hist.view(BHN, hd, hd))
                del q_sc
                qk = torch.bmm(q_n, k_n.transpose(1, 2))
                cuda_rtc.launch(fns["gdn_qk_mask_bf16"], BHN, 256, qk, g_cum)
                o_sum.baddbmm_(qk, u_adj)
                del qk

                o_rstd = torch.empty((BHN, cs), dtype=f32, device=dev)
                y_out = torch.empty((B, T, nh * hd), dtype=out_dtype, device=dev)
                cuda_rtc.launch(
                    fns["gdn_out_fuse_bf16"], (N, nh, B), 256,
                    o_sum, qkvg_c, onw_c, o_rstd, y_out, N, nh, int(out_bf16),
                )
                return (
                    y_out, q_n, k_n, a_c, q_inv, k_inv, g_cum, bt, dec,
                    a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd,
                )

        fns = _get_fns(dev)
        with _no_tf32(), torch.amp.autocast("cuda", enabled=False):
            q_n = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            k_n = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            a_c = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            rhs_w = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            rhs_u = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            q_sc = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            g_cum = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            bt = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            dec = torch.empty((BHN,), dtype=torch.float32, device=dev)
            q_inv = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            k_inv = torch.empty((BHN, cs), dtype=torch.float32, device=dev)

            cuda_rtc.launch(
                fns["gdn_in_prep"], (N, nh, B), 256,
                qkvg_c, ab_c, q_n, k_n, a_c, rhs_w, rhs_u, q_sc,
                g_cum, bt, dec, q_inv, k_inv, N, nh, io_bf16,
            )

            kk = torch.bmm(k_n, k_n.transpose(1, 2))
            a_inv = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
            cuda_rtc.launch(fns["gdn_wy_inv_fast"], BHN, 256, kk, g_cum, bt, a_inv)
            del kk

            w_all = torch.bmm(a_inv, rhs_w)
            u_all = torch.bmm(a_inv, rhs_u)
            del rhs_w, rhs_u

            S_hist = torch.empty((BH, N, hd, hd), dtype=torch.float32, device=dev)
            u_adj = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            cuda_rtc.launch(
                fns["gdn_state_fwd"], (6, BH), 128,
                w_all, u_all, k_n, g_cum, dec, S_hist, u_adj, N,
            )

            o_sum = torch.bmm(q_sc, S_hist.view(BHN, hd, hd))
            del q_sc
            qk = torch.bmm(q_n, k_n.transpose(1, 2))
            cuda_rtc.launch(fns["gdn_qk_mask_inplace"], BHN, 256, qk, g_cum)
            o_sum.baddbmm_(qk, u_adj)
            del qk

            o_rstd = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            y_out = torch.empty((B, T, nh * hd), dtype=out_dtype, device=dev)
            cuda_rtc.launch(
                fns["gdn_out_fuse"], (N, nh, B), 256,
                o_sum, qkvg_c, onw_c, o_rstd, y_out, N, nh, io_bf16, int(out_bf16),
            )
            return (
                y_out, q_n, k_n, a_c, q_inv, k_inv, g_cum, bt, dec,
                a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd,
            )

    @_fwd.register_fake
    def _(qkvg, ab, o_norm_w, cs, nh, hd, out_bf16, use_bf16_tc):
        B, T, _ = qkvg.shape
        N = T // cs
        BH = B * nh
        BHN = BH * N
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        f = torch.float32
        m = torch.bfloat16 if (use_bf16_tc and qkvg.dtype == torch.bfloat16) else torch.float32
        dec_n = 0 if (use_bf16_tc and qkvg.dtype == torch.bfloat16) else BHN
        return (
            qkvg.new_empty((B, T, nh * hd), dtype=out_dtype),
            qkvg.new_empty((BHN, cs, hd), dtype=m),
            qkvg.new_empty((BHN, cs, hd), dtype=m),
            qkvg.new_empty((BHN, cs), dtype=f),
            qkvg.new_empty((BHN, cs), dtype=f),
            qkvg.new_empty((BHN, cs), dtype=f),
            qkvg.new_empty((BHN, cs), dtype=f),
            qkvg.new_empty((BHN, cs), dtype=f),
            qkvg.new_empty((dec_n,), dtype=f),
            qkvg.new_empty((BHN, cs, cs), dtype=m),
            qkvg.new_empty((BHN, cs, hd), dtype=m),
            qkvg.new_empty((BHN, cs, hd), dtype=m),
            qkvg.new_empty((BHN, cs, hd), dtype=m),
            qkvg.new_empty((BH, N, hd, hd), dtype=m),
            qkvg.new_empty((BHN, cs, hd), dtype=m),
            qkvg.new_empty((BHN, cs), dtype=f),
        )

    @lib.custom_op("crowdgpt::deltanet_cuda_bwd", mutates_args=())
    def _bwd(
        dy: torch.Tensor, o_norm_w: torch.Tensor,
        qkvg: torch.Tensor, q_n: torch.Tensor, k_n: torch.Tensor, a_c: torch.Tensor,
        q_inv: torch.Tensor, k_inv: torch.Tensor, g_cum: torch.Tensor, bt: torch.Tensor,
        dec: torch.Tensor, a_inv: torch.Tensor, w_all: torch.Tensor, u_all: torch.Tensor,
        u_adj: torch.Tensor, S_hist: torch.Tensor, o_sum: torch.Tensor, o_rstd: torch.Tensor,
        cs: int, nh: int, hd: int, use_bf16_tc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = dy.device
        qkvg_c = qkvg.contiguous()
        dy_c = dy.contiguous()
        onw_c = o_norm_w.float().contiguous()
        B, T, _ = dy_c.shape
        N = T // cs
        BH = B * nh
        BHN = BH * N
        io_bf16 = 1 if qkvg_c.dtype == torch.bfloat16 else 0
        dy_bf16 = 1 if dy_c.dtype == torch.bfloat16 else 0
        io_dtype = qkvg_c.dtype
        S_f = S_hist.view(BHN, hd, hd)

        if use_bf16_tc and io_bf16:
            fns = _get_fns_v3_bf16(dev)
            bf, f32 = torch.bfloat16, torch.float32
            with torch.amp.autocast("cuda", enabled=False):
                dqkvg = torch.empty((B, T, 4 * nh * hd), dtype=bf, device=dev)
                dab = torch.empty((B, T, 2 * nh), dtype=bf, device=dev)
                do_c = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                dw_part = torch.empty((BHN, hd), dtype=f32, device=dev)
                cuda_rtc.launch(
                    fns["gdn_out_bwd_bf16"], (N, nh, B), 256,
                    dy_c, o_sum, o_rstd, qkvg_c, onw_c, do_c, dqkvg, dw_part,
                    N, nh, dy_bf16,
                )
                d_onorm_w = dw_part.sum(dim=0).to(o_norm_w.dtype)
                del dw_part

                q_sc = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                cuda_rtc.launch(fns["gdn_recompute_qsc_bf16"], BHN, 256, q_n, g_cum, q_sc)

                dq_sc = torch.bmm(do_c, S_f.transpose(1, 2))
                dS_from_o = torch.bmm(q_sc.transpose(1, 2), do_c)
                del q_sc

                dM_qk = torch.bmm(do_c, u_adj.transpose(1, 2))
                qk_raw = torch.bmm(q_n, k_n.transpose(1, 2))
                M_qk = torch.empty_like(qk_raw)
                dqk_raw = torch.empty_like(qk_raw)
                dG_qk = torch.empty((BHN, cs), dtype=f32, device=dev)
                cuda_rtc.launch(fns["gdn_bwd_qk_elem_bf16"], BHN, 256, qk_raw, dM_qk, g_cum, M_qk, dqk_raw, dG_qk)
                del qk_raw, dM_qk

                du_from_o = torch.bmm(M_qk.transpose(1, 2), do_c)
                del M_qk
                dq_in = torch.bmm(dqk_raw, k_n)
                dk_in = torch.bmm(dqk_raw.transpose(1, 2), q_n)
                del dqk_raw

                dS_hist = torch.empty((BH, N, hd, hd), dtype=bf, device=dev)
                du_adj = torch.empty((BHN, cs, hd), dtype=bf, device=dev)
                d_dec_part = torch.empty((BHN, 3), dtype=f32, device=dev)
                cuda_rtc.launch(
                    fns["gdn_state_bwd_v3_bf16"], (3, BH), 128,
                    w_all, k_n, g_cum, S_hist, dS_from_o, du_from_o,
                    dS_hist, du_adj, d_dec_part, N,
                )
                del dS_from_o, du_from_o
                dS_f = dS_hist.view(BHN, hd, hd)

                dk_end = torch.bmm(u_adj, dS_f.transpose(1, 2))
                dw_neg = torch.bmm(du_adj, S_f.transpose(1, 2))
                del dS_hist, dS_f

                a_inv_t = a_inv.transpose(1, 2)
                drhs_w_neg = torch.bmm(a_inv_t, dw_neg)
                drhs_u = torch.bmm(a_inv_t, du_adj)
                del dw_neg, du_adj

                dA_raw = torch.bmm(drhs_u, u_all.transpose(1, 2))
                dA_raw.baddbmm_(drhs_w_neg, w_all.transpose(1, 2), alpha=-1.0)
                kk = torch.bmm(k_n, k_n.transpose(1, 2))
                dkk_sym = torch.empty_like(dA_raw)
                dbt_A = torch.empty((BHN, cs), dtype=f32, device=dev)
                dG_A = torch.empty((BHN, cs), dtype=f32, device=dev)
                cuda_rtc.launch(fns["gdn_bwd_wy_elem_bf16"], BHN, 256, dA_raw, kk, g_cum, bt, dkk_sym, dbt_A, dG_A)
                del dA_raw, kk

                dk_in.baddbmm_(dkk_sym, k_n)
                del dkk_sym

                cuda_rtc.launch(
                    fns["gdn_in_bwd_bf16"], (N, nh, B), 256,
                    dq_in, dk_in, drhs_w_neg, drhs_u, dk_end, dq_sc,
                    q_n, k_n, qkvg_c, q_inv, k_inv, g_cum, bt, a_c,
                    dG_qk, dG_A, dbt_A, d_dec_part, dqkvg, dab, N, nh,
                )
                return dqkvg, dab, d_onorm_w

        fns = _get_fns(dev)
        with _no_tf32(), torch.amp.autocast("cuda", enabled=False):
            dqkvg = torch.empty((B, T, 4 * nh * hd), dtype=io_dtype, device=dev)
            dab = torch.empty((B, T, 2 * nh), dtype=io_dtype, device=dev)
            do_c = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            dw_part = torch.empty((BHN, hd), dtype=torch.float32, device=dev)
            cuda_rtc.launch(
                fns["gdn_out_bwd"], (N, nh, B), 256,
                dy_c, o_sum, o_rstd, qkvg_c, onw_c, do_c, dqkvg, dw_part,
                N, nh, dy_bf16, io_bf16,
            )
            d_onorm_w = dw_part.sum(dim=0).to(o_norm_w.dtype)
            del dw_part

            q_sc = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            cuda_rtc.launch(fns["gdn_recompute_qsc"], BHN, 256, q_n, g_cum, q_sc)

            dq_sc = torch.bmm(do_c, S_f.transpose(1, 2))
            dS_from_o = torch.bmm(q_sc.transpose(1, 2), do_c)
            del q_sc

            dM_qk = torch.bmm(do_c, u_adj.transpose(1, 2))
            qk_raw = torch.bmm(q_n, k_n.transpose(1, 2))
            M_qk = torch.empty_like(qk_raw)
            dqk_raw = torch.empty_like(qk_raw)
            dG_qk = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            cuda_rtc.launch(fns["gdn_bwd_qk_elem"], BHN, 256, qk_raw, dM_qk, g_cum, M_qk, dqk_raw, dG_qk)
            del qk_raw, dM_qk

            du_from_o = torch.bmm(M_qk.transpose(1, 2), do_c)
            del M_qk
            dq_in = torch.bmm(dqk_raw, k_n)
            dk_in = torch.bmm(dqk_raw.transpose(1, 2), q_n)
            del dqk_raw

            dS_hist = torch.empty((BH, N, hd, hd), dtype=torch.float32, device=dev)
            du_adj = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
            d_dec_part = torch.empty((BHN, 6), dtype=torch.float32, device=dev)
            cuda_rtc.launch(
                fns["gdn_state_bwd"], (6, BH), 128,
                w_all, k_n, g_cum, dec, S_hist, dS_from_o, du_from_o,
                dS_hist, du_adj, d_dec_part, N,
            )
            del dS_from_o, du_from_o
            dS_f = dS_hist.view(BHN, hd, hd)

            dk_end = torch.bmm(u_adj, dS_f.transpose(1, 2))
            dw_neg = torch.bmm(du_adj, S_f.transpose(1, 2))
            del dS_hist, dS_f

            a_inv_t = a_inv.transpose(1, 2)
            drhs_w_neg = torch.bmm(a_inv_t, dw_neg)
            drhs_u = torch.bmm(a_inv_t, du_adj)
            del dw_neg, du_adj

            dA_raw = torch.bmm(drhs_u, u_all.transpose(1, 2))
            dA_raw.baddbmm_(drhs_w_neg, w_all.transpose(1, 2), alpha=-1.0)
            kk = torch.bmm(k_n, k_n.transpose(1, 2))
            dkk_sym = torch.empty_like(dA_raw)
            dbt_A = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            dG_A = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
            cuda_rtc.launch(fns["gdn_bwd_wy_elem"], BHN, 256, dA_raw, kk, g_cum, bt, dkk_sym, dbt_A, dG_A)
            del dA_raw, kk

            dk_in.baddbmm_(dkk_sym, k_n)
            del dkk_sym

            cuda_rtc.launch(
                fns["gdn_in_bwd"], (N, nh, B), 256,
                dq_in, dk_in, drhs_w_neg, drhs_u, dk_end, dq_sc,
                q_n, k_n, qkvg_c, q_inv, k_inv, g_cum, bt, a_c,
                dG_qk, dG_A, dbt_A, d_dec_part, dqkvg, dab, N, nh, io_bf16,
            )
            return dqkvg, dab, d_onorm_w

    @_bwd.register_fake
    def _(dy, o_norm_w, qkvg_c, q_n, k_n, a_c, q_inv, k_inv, g_cum, bt, dec,
          a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd, cs, nh, hd, use_bf16_tc):
        B, T, _ = qkvg_c.shape
        return (
            qkvg_c.new_empty(qkvg_c.shape),
            qkvg_c.new_empty((B, T, 2 * nh)),
            o_norm_w.new_empty(o_norm_w.shape),
        )

    def _setup(ctx, inputs, output):
        qkvg, _ab, o_norm_w, cs, nh, hd, _out_bf16, use_bf16_tc = inputs
        saved_out = output[1:]
        ctx.mark_non_differentiable(*saved_out)
        ctx.save_for_backward(o_norm_w, qkvg, *[t.detach() for t in saved_out])
        ctx.cs = cs
        ctx.nh = nh
        ctx.hd = hd
        ctx.use_bf16_tc = use_bf16_tc

    def _backward(ctx, dy, *_unused):
        o_norm_w, *saved = ctx.saved_tensors
        dqkvg, dab, dw = torch.ops.crowdgpt.deltanet_cuda_bwd(
            dy, o_norm_w, *saved, ctx.cs, ctx.nh, ctx.hd, ctx.use_bf16_tc,
        )
        return (
            dqkvg if ctx.needs_input_grad[0] else None,
            dab if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
            None, None, None, None, None,
        )

    _fwd.register_autograd(_backward, setup_context=_setup)
    return True


try:
    _GDN_CUDA_OK = bool(
        hasattr(torch.library, "custom_op")
        and _register_ops()
    )
except Exception as _gdn_cuda_exc:  # pragma: no cover
    log.debug(f"deltanet_cuda unavailable: {_gdn_cuda_exc}")
    _GDN_CUDA_OK = False


def _env_disabled():
    return os.environ.get("CROWDGPT_GDN_CUDA", "1").strip().lower() in ("0", "false", "no")


def can_plan(cfg, sl, act_bytes, *, is_cuda=False, device=None):
    """True when the fused CUDA/PTX DeltaNet kernel will cover a planned CUDA run."""
    if not is_cuda or not _GDN_CUDA_OK or _env_disabled() or not cuda_rtc.is_available(device):
        return False
    if int(act_bytes or 0) not in (2, 4):
        return False
    if not isinstance(cfg, dict) or not bool(cfg.get("useDeltanet", True)):
        return False
    try:
        cs = max(16, int(cfg.get("deltanetChunkSize", 64)))
        hd = int(cfg.get("headDim", 96))
        eps = float(cfg.get("rmsNormEps", 1e-6))
        t = int(sl)
    except (TypeError, ValueError):
        return False
    return cs == 64 and hd == 96 and abs(eps - 1e-6) < 1e-12 and t >= cs and (t % cs) == 0


def can_plan_bf16_tc(cfg, sl, act_bytes, *, is_cuda=False, device=None):
    """True when v3 BF16 Tensor-Core DeltaNet (halved saved acts) will cover a planned run."""
    if int(act_bytes or 0) != 2 or not can_plan(cfg, sl, act_bytes, is_cuda=is_cuda, device=device):
        return False
    if device is None:
        return False
    return _can_use_bf16_tc(device)


def can_use(h, chunk_size, head_dim, eps, o_norm_w):
    """True when the fused CUDA/PTX DeltaNet kernel covers this forward invocation."""
    if not _GDN_CUDA_OK or _env_disabled():
        return False
    if h.device.type != "cuda" or not cuda_rtc.is_available(h.device):
        return False
    if h.dtype not in (torch.float32, torch.bfloat16):
        return False
    if o_norm_w.device != h.device or o_norm_w.dtype not in (torch.float32, torch.bfloat16):
        return False
    if torch.is_autocast_enabled("cuda"):
        ac_dt = torch.get_autocast_dtype("cuda")
        if ac_dt not in (torch.bfloat16, torch.float32):
            return False
    return (
        h.ndim == 3
        and h.shape[0] > 0
        and int(chunk_size) == 64
        and int(head_dim) == 96
        and abs(float(eps) - 1e-6) < 1e-12
        and h.shape[1] >= 64
        and (h.shape[1] % 64) == 0
    )


def forward(qkvg, ab, o_norm_w, chunk_size, num_heads, head_dim, *, out_dtype=torch.float32):
    """Run fused CUDA/PTX chunkwise Gated DeltaNet returning ``[B, T, num_heads * head_dim]``."""
    out_bf16 = 1 if out_dtype == torch.bfloat16 else 0
    use_bf16_tc = 1 if (qkvg.dtype == torch.bfloat16 and _can_use_bf16_tc(qkvg.device)) else 0
    y, *_ = torch.ops.crowdgpt.deltanet_cuda_fwd(
        qkvg, ab, o_norm_w, int(chunk_size), int(num_heads), int(head_dim), out_bf16, use_bf16_tc,
    )
    return y
