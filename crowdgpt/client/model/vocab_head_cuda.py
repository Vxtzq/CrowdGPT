"""Zero-dependency fused CUDA/PTX chunked CE + Z-loss + MTP vocabulary head.

Replaces PyTorch's 8-sweep chunked head (``F.linear -> float -> max -> log_softmax -> gather
-> exp_ -> mul_ -> scatter_add_ -> mul_ -> bf16`` + MPS split-K ``dX`` + duplicate ``w`` casts)
with a single persistent L2-aware online-softmax CUDA/PTX kernel compiled via ``cuda_rtc``:
  - Computes ``logits = x_chunk @ w_gemm.T`` directly in ``gemm_dtype`` (BF16 under autocast,
    FP32 otherwise), avoiding the 256 MiB FP32 logit buffer.
  - Runs an in-place 2-pass online-softmax CE + Z-loss + logit-gradient kernel with:
      * persistent CTAs sized to L2 (``min(M, 2 * num_SMs)``) so rows stay warm in L2 between
        Pass 1 and reverse-order Pass 2,
      * 2-phase branchless block reduction (zero ``-Inf`` branch chains),
      * 4x-unrolled, 100% branchless Pass 2 with streaming stores (``st.global.cs.v4.u32``),
        followed by a single exact target-gradient write on ``tid == 0``.
  - Computes ``dX`` in one cuBLAS ``torch.mm`` (no split-K loop), accumulates ``dW`` into a
    single shared FP32 ``gw`` buffer across Main + MTP, and casts ``w`` to BF16 once for both.

Disable via ``CROWDGPT_VOCAB_HEAD_CUDA=0`` to force the PyTorch fused head on CUDA.
"""
import logging

import torch

from crowdgpt.client.core import envvars
from crowdgpt.client.model import cuda_rtc

log = logging.getLogger("client")

_VOCAB_HEAD_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;

__device__ __forceinline__ float ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float lg2_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_sw(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return ((uint32_t)f32_to_bf16_rn_sw(lo)) | (((uint32_t)f32_to_bf16_rn_sw(hi)) << 16);
#endif
}

__device__ __forceinline__ uint16_t pack_bf16_one(float x) {
#if __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(out) : "f"(x));
    return (uint16_t)(out & 0xFFFFu);
#else
    return f32_to_bf16_rn_sw(x);
#endif
}

__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
        :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
        v = fmaxf(v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    }
    return v;
}

__device__ __forceinline__ uint4 xform_u4_bf16(uint4 v, float scale_eff, float neg_lse2) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint32_t in_u[4] = {v.x, v.y, v.z, v.w};
    uint32_t out_u[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = __uint_as_float(in_u[k] << 16);
        float b = __uint_as_float(in_u[k] & 0xFFFF0000u);
        out_u[k] = pack_bf16x2(
            scale_eff * ex2_ftz(fmaf(a, LOG2E, neg_lse2)),
            scale_eff * ex2_ftz(fmaf(b, LOG2E, neg_lse2))
        );
    }
    return make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
}

__device__ __forceinline__ float4 xform_f4_f32(float4 v, float scale_eff, float neg_lse2) {
    constexpr float LOG2E = 1.4426950408889634f;
    return make_float4(
        scale_eff * ex2_ftz(fmaf(v.x, LOG2E, neg_lse2)),
        scale_eff * ex2_ftz(fmaf(v.y, LOG2E, neg_lse2)),
        scale_eff * ex2_ftz(fmaf(v.z, LOG2E, neg_lse2)),
        scale_eff * ex2_ftz(fmaf(v.w, LOG2E, neg_lse2))
    );
}

// Persistent L2-aware BF16 online-softmax CE + Z-loss + in-place dlogits (V % 8 == 0).
extern "C" __global__ void __launch_bounds__(256, 2)
v17_ce_z_grad_bf16(
    uint16_t* __restrict__ logits,       // [M, V] bf16, overwritten in-place with dlogits if need_grad
    const int* __restrict__ targets,     // [M] int32 (-100 = ignore)
    float* __restrict__ ce_out,          // [M] fp32
    float* __restrict__ z_out,           // [M] fp32
    const float* __restrict__ scale_ptr, // [1] fp32 (= loss_scale / max(valid_count, 1))
    float z_w,
    int M, int V, int need_grad
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int V8 = V >> 3;
    const float g_scale = scale_ptr[0];

    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        int tgt = targets[row];
        uint16_t* row_ptr = logits + (size_t)row * (size_t)V;
        uint4* row_v4 = reinterpret_cast<uint4*>(row_ptr);

        if (tgt < 0 || tgt >= V) {
            if (tid == 0) {
                ce_out[row] = 0.0f;
                z_out[row] = 0.0f;
            }
            if (need_grad) {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int i = tid; i < V8; i += 256) {
                    st_cs_u4(&row_v4[i], z4);
                }
            }
            __syncthreads();
            continue;
        }

        // --- Pass 1: 2x-unrolled online log2-sum-exp with balanced 3-deep reduction ---
        float m = -1e38f;
        float s = 0.0f;
        int i = tid;
        for (; i + 256 < V8; i += 512) {
            uint4 v0 = __ldg(&row_v4[i]);
            uint4 v1 = __ldg(&row_v4[i + 256]);
            float a0 = __uint_as_float(v0.x << 16), a1 = __uint_as_float(v0.x & 0xFFFF0000u);
            float a2 = __uint_as_float(v0.y << 16), a3 = __uint_as_float(v0.y & 0xFFFF0000u);
            float a4 = __uint_as_float(v0.z << 16), a5 = __uint_as_float(v0.z & 0xFFFF0000u);
            float a6 = __uint_as_float(v0.w << 16), a7 = __uint_as_float(v0.w & 0xFFFF0000u);
            float b0 = __uint_as_float(v1.x << 16), b1 = __uint_as_float(v1.x & 0xFFFF0000u);
            float b2 = __uint_as_float(v1.y << 16), b3 = __uint_as_float(v1.y & 0xFFFF0000u);
            float b4 = __uint_as_float(v1.z << 16), b5 = __uint_as_float(v1.z & 0xFFFF0000u);
            float b6 = __uint_as_float(v1.w << 16), b7 = __uint_as_float(v1.w & 0xFFFF0000u);
            float ma = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
            float mb = fmaxf(fmaxf(fmaxf(b0, b1), fmaxf(b2, b3)), fmaxf(fmaxf(b4, b5), fmaxf(b6, b7)));
            float m16 = fmaxf(ma, mb) * LOG2E;
            float m_new = fmaxf(m, m16);
            s *= ex2_ftz(m - m_new);
            m = m_new;
            float nm = -m;
            float sa = ((ex2_ftz(fmaf(a0, LOG2E, nm)) + ex2_ftz(fmaf(a1, LOG2E, nm)))
                      + (ex2_ftz(fmaf(a2, LOG2E, nm)) + ex2_ftz(fmaf(a3, LOG2E, nm))))
                     + ((ex2_ftz(fmaf(a4, LOG2E, nm)) + ex2_ftz(fmaf(a5, LOG2E, nm)))
                      + (ex2_ftz(fmaf(a6, LOG2E, nm)) + ex2_ftz(fmaf(a7, LOG2E, nm))));
            float sb = ((ex2_ftz(fmaf(b0, LOG2E, nm)) + ex2_ftz(fmaf(b1, LOG2E, nm)))
                      + (ex2_ftz(fmaf(b2, LOG2E, nm)) + ex2_ftz(fmaf(b3, LOG2E, nm))))
                     + ((ex2_ftz(fmaf(b4, LOG2E, nm)) + ex2_ftz(fmaf(b5, LOG2E, nm)))
                      + (ex2_ftz(fmaf(b6, LOG2E, nm)) + ex2_ftz(fmaf(b7, LOG2E, nm))));
            s += (sa + sb);
        }
        for (; i < V8; i += 256) {
            uint4 v0 = __ldg(&row_v4[i]);
            float a0 = __uint_as_float(v0.x << 16), a1 = __uint_as_float(v0.x & 0xFFFF0000u);
            float a2 = __uint_as_float(v0.y << 16), a3 = __uint_as_float(v0.y & 0xFFFF0000u);
            float a4 = __uint_as_float(v0.z << 16), a5 = __uint_as_float(v0.z & 0xFFFF0000u);
            float a6 = __uint_as_float(v0.w << 16), a7 = __uint_as_float(v0.w & 0xFFFF0000u);
            float m8 = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))) * LOG2E;
            float m_new = fmaxf(m, m8);
            s *= ex2_ftz(m - m_new);
            m = m_new;
            float nm = -m;
            s += ((ex2_ftz(fmaf(a0, LOG2E, nm)) + ex2_ftz(fmaf(a1, LOG2E, nm)))
                + (ex2_ftz(fmaf(a2, LOG2E, nm)) + ex2_ftz(fmaf(a3, LOG2E, nm))))
               + ((ex2_ftz(fmaf(a4, LOG2E, nm)) + ex2_ftz(fmaf(a5, LOG2E, nm)))
                + (ex2_ftz(fmaf(a6, LOG2E, nm)) + ex2_ftz(fmaf(a7, LOG2E, nm))));
        }

        // --- 2-Phase Branchless Block Reduction ---
        float wm = warp_max(m);
        if (lane == 0) sm_max[wid] = wm;
        __syncthreads();
        if (wid == 0) {
            float bm = (lane < 8) ? sm_max[lane] : -1e38f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                float o = __shfl_xor_sync(0xFFFFFFFFu, bm, d);
                bm = fmaxf(bm, o);
            }
            if (lane == 0) sm_max[0] = bm;
        }
        __syncthreads();
        const float m_blk = sm_max[0];
        float ws = warp_sum(s * ex2_ftz(m - m_blk));
        if (lane == 0) sm_sum[wid] = ws;
        __syncthreads();

        float t_logit = 0.0f;
        if (wid == 0) {
            float bs = (lane < 8) ? sm_sum[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                bs += __shfl_xor_sync(0xFFFFFFFFu, bs, d);
            }
            if (lane == 0) {
                float lse2 = m_blk + lg2_ftz(bs);
                float lse = lse2 * LN2;
                t_logit = __uint_as_float(((uint32_t)row_ptr[tgt]) << 16);
                ce_out[row] = lse - t_logit;
                z_out[row] = lse * lse;
                sm_max[0] = lse2;
                sm_sum[0] = lse;
            }
        }
        __syncthreads();
        if (!need_grad) continue;

        // --- Pass 2: Reverse-Order, 4x-Unrolled, 100% Branchless, Streaming Stores ---
        const float neg_lse2 = -sm_max[0];
        const float scale_eff = g_scale * fmaf(2.0f * z_w, sm_sum[0], 1.0f);

        int idx = (V8 - 1) - tid;
        for (; idx >= 768; idx -= 1024) {
            uint4 v0 = __ldg(&row_v4[idx]);
            uint4 v1 = __ldg(&row_v4[idx - 256]);
            uint4 v2 = __ldg(&row_v4[idx - 512]);
            uint4 v3 = __ldg(&row_v4[idx - 768]);
            st_cs_u4(&row_v4[idx],       xform_u4_bf16(v0, scale_eff, neg_lse2));
            st_cs_u4(&row_v4[idx - 256], xform_u4_bf16(v1, scale_eff, neg_lse2));
            st_cs_u4(&row_v4[idx - 512], xform_u4_bf16(v2, scale_eff, neg_lse2));
            st_cs_u4(&row_v4[idx - 768], xform_u4_bf16(v3, scale_eff, neg_lse2));
        }
        for (; idx >= 0; idx -= 256) {
            uint4 v0 = __ldg(&row_v4[idx]);
            st_cs_u4(&row_v4[idx], xform_u4_bf16(v0, scale_eff, neg_lse2));
        }
        __syncthreads();
        if (tid == 0) {
            float g_t = fmaf(scale_eff, ex2_ftz(fmaf(t_logit, LOG2E, neg_lse2)), -g_scale);
            row_ptr[tgt] = pack_bf16_one(g_t);
        }
        __syncthreads();
    }
}

// Persistent L2-aware FP32 online-softmax CE + Z-loss + in-place dlogits (V % 4 == 0).
extern "C" __global__ void __launch_bounds__(256, 2)
v17_ce_z_grad_f32(
    float* __restrict__ logits,          // [M, V] fp32, overwritten in-place with dlogits
    const int* __restrict__ targets,     // [M] int32
    float* __restrict__ ce_out,          // [M] fp32
    float* __restrict__ z_out,           // [M] fp32
    const float* __restrict__ scale_ptr, // [1] fp32
    float z_w,
    int M, int V, int need_grad
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int V4 = V >> 2;
    const float g_scale = scale_ptr[0];

    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        int tgt = targets[row];
        float* row_ptr = logits + (size_t)row * (size_t)V;
        float4* row_f4 = reinterpret_cast<float4*>(row_ptr);

        if (tgt < 0 || tgt >= V) {
            if (tid == 0) {
                ce_out[row] = 0.0f;
                z_out[row] = 0.0f;
            }
            if (need_grad) {
                float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int i = tid; i < V4; i += 256) st_cs_f4(&row_f4[i], z4);
            }
            __syncthreads();
            continue;
        }

        float m = -1e38f;
        float s = 0.0f;
        int i = tid;
        for (; i + 256 < V4; i += 512) {
            float4 v0 = __ldg(&row_f4[i]);
            float4 v1 = __ldg(&row_f4[i + 256]);
            float m8 = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                             fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w))) * LOG2E;
            float m_new = fmaxf(m, m8);
            s *= ex2_ftz(m - m_new);
            m = m_new;
            float nm = -m;
            s += ((ex2_ftz(fmaf(v0.x, LOG2E, nm)) + ex2_ftz(fmaf(v0.y, LOG2E, nm)))
                + (ex2_ftz(fmaf(v0.z, LOG2E, nm)) + ex2_ftz(fmaf(v0.w, LOG2E, nm))))
               + ((ex2_ftz(fmaf(v1.x, LOG2E, nm)) + ex2_ftz(fmaf(v1.y, LOG2E, nm)))
                + (ex2_ftz(fmaf(v1.z, LOG2E, nm)) + ex2_ftz(fmaf(v1.w, LOG2E, nm))));
        }
        for (; i < V4; i += 256) {
            float4 v0 = __ldg(&row_f4[i]);
            float m4 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)) * LOG2E;
            float m_new = fmaxf(m, m4);
            s *= ex2_ftz(m - m_new);
            m = m_new;
            float nm = -m;
            s += (ex2_ftz(fmaf(v0.x, LOG2E, nm)) + ex2_ftz(fmaf(v0.y, LOG2E, nm)))
               + (ex2_ftz(fmaf(v0.z, LOG2E, nm)) + ex2_ftz(fmaf(v0.w, LOG2E, nm)));
        }

        float wm = warp_max(m);
        if (lane == 0) sm_max[wid] = wm;
        __syncthreads();
        if (wid == 0) {
            float bm = (lane < 8) ? sm_max[lane] : -1e38f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                float o = __shfl_xor_sync(0xFFFFFFFFu, bm, d);
                bm = fmaxf(bm, o);
            }
            if (lane == 0) sm_max[0] = bm;
        }
        __syncthreads();
        const float m_blk = sm_max[0];
        float ws = warp_sum(s * ex2_ftz(m - m_blk));
        if (lane == 0) sm_sum[wid] = ws;
        __syncthreads();

        float t_logit = 0.0f;
        if (wid == 0) {
            float bs = (lane < 8) ? sm_sum[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                bs += __shfl_xor_sync(0xFFFFFFFFu, bs, d);
            }
            if (lane == 0) {
                float lse2 = m_blk + lg2_ftz(bs);
                float lse = lse2 * LN2;
                t_logit = row_ptr[tgt];
                ce_out[row] = lse - t_logit;
                z_out[row] = lse * lse;
                sm_max[0] = lse2;
                sm_sum[0] = lse;
            }
        }
        __syncthreads();
        if (!need_grad) continue;

        const float neg_lse2 = -sm_max[0];
        const float scale_eff = g_scale * fmaf(2.0f * z_w, sm_sum[0], 1.0f);
        int idx = (V4 - 1) - tid;
        for (; idx >= 768; idx -= 1024) {
            float4 v0 = __ldg(&row_f4[idx]);
            float4 v1 = __ldg(&row_f4[idx - 256]);
            float4 v2 = __ldg(&row_f4[idx - 512]);
            float4 v3 = __ldg(&row_f4[idx - 768]);
            st_cs_f4(&row_f4[idx],       xform_f4_f32(v0, scale_eff, neg_lse2));
            st_cs_f4(&row_f4[idx - 256], xform_f4_f32(v1, scale_eff, neg_lse2));
            st_cs_f4(&row_f4[idx - 512], xform_f4_f32(v2, scale_eff, neg_lse2));
            st_cs_f4(&row_f4[idx - 768], xform_f4_f32(v3, scale_eff, neg_lse2));
        }
        for (; idx >= 0; idx -= 256) {
            float4 v0 = __ldg(&row_f4[idx]);
            st_cs_f4(&row_f4[idx], xform_f4_f32(v0, scale_eff, neg_lse2));
        }
        __syncthreads();
        if (tid == 0) {
            row_ptr[tgt] = fmaf(scale_eff, ex2_ftz(fmaf(t_logit, LOG2E, neg_lse2)), -g_scale);
        }
        __syncthreads();
    }
}
"""

_FN_NAMES = ("v17_ce_z_grad_bf16", "v17_ce_z_grad_f32")
_SM_COUNT_CACHE = {}


def _get_fns(device):
    return cuda_rtc.load_module(_VOCAB_HEAD_CUDA_SRC, "vocab_head_cuda_v2", _FN_NAMES, device=device, name="vocab_head.cu")


def _get_num_sms(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = n
    return n


def _env_disabled():
    return not envvars.env_flag("CROWDGPT_VOCAB_HEAD_CUDA", True)


def can_use(h, w):
    """True when the fused CUDA/PTX CE+Z-loss vocabulary head covers ``(h, w)``."""
    if _env_disabled():
        return False
    if h.device.type != "cuda" or w.device != h.device:
        return False
    if not cuda_rtc.is_available(h.device):
        return False
    if w.ndim != 2 or w.shape[0] < 8 or (w.shape[0] % 8) != 0:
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


def _cuda_ce_z_pass(h, w, w_gemm, y, z_weight, chunk_tokens, need_h, need_w, *,
                    loss_scale=1.0, gw_acc=None, dw_scratch=None):
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = y.reshape(-1)
    n_tok, D = h_flat.shape
    V = w_gemm.shape[0]
    gemm_dtype = w_gemm.dtype
    dev = h.device

    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)
    scale_t = (float(loss_scale) / denom).reshape(1).contiguous()
    t_i32 = t_flat.to(torch.int32).contiguous()

    ce_sum = torch.zeros((), dtype=torch.float32, device=dev)
    z_sum = torch.zeros((), dtype=torch.float32, device=dev) if z_weight > 0.0 else None
    gh = torch.empty_like(h_flat) if need_h else None
    gw = gw_acc if (gw_acc is not None) else (torch.zeros_like(w) if need_w else None)
    step = max(32, int(chunk_tokens))

    fns = _get_fns(dev)
    fn = fns["v17_ce_z_grad_bf16"] if gemm_dtype == torch.bfloat16 else fns["v17_ce_z_grad_f32"]
    max_ctas = max(1, _get_num_sms(dev) * 2)
    need_grad_i = 1 if (need_h or need_w) else 0

    w_t = w_gemm.t()
    logits_buf = torch.empty((min(step, n_tok), V), dtype=gemm_dtype, device=dev)
    ce_buf = torch.empty((min(step, n_tok),), dtype=torch.float32, device=dev)
    z_buf = torch.empty((min(step, n_tok),), dtype=torch.float32, device=dev)
    use_cublas_fp32_acc = bool(
        need_w
        and gemm_dtype == torch.bfloat16
        and gw.dtype == torch.float32
        and gw.is_contiguous()
        and cuda_rtc._get_cublas() is not None
    )
    if need_w and gw.dtype != gemm_dtype and not use_cublas_fp32_acc and dw_scratch is None:
        dw_scratch = torch.empty((V, D), dtype=gemm_dtype, device=dev)

    with torch.amp.autocast("cuda", enabled=False):
        for start in range(0, n_tok, step):
            end = min(start + step, n_tok)
            M = end - start
            x2 = h_flat[start:end]
            if x2.dtype != gemm_dtype:
                x2 = x2.to(gemm_dtype)
            x2 = x2.contiguous()

            logits = logits_buf[:M]
            ce_b = ce_buf[:M]
            z_b = z_buf[:M]
            torch.mm(x2, w_t, out=logits)

            grid = min(M, max_ctas)
            cuda_rtc.launch(
                fn, grid, 256,
                logits, t_i32[start:end], ce_b, z_b, scale_t,
                float(z_weight), M, V, need_grad_i,
            )
            ce_sum = ce_sum + ce_b.sum()
            if z_weight > 0.0:
                z_sum = z_sum + z_b.sum()
            if need_h:
                gx = torch.mm(logits, w_gemm)
                gh[start:end] = gx if gx.dtype == h.dtype else gx.to(h.dtype)
            if need_w:
                if gw.dtype == gemm_dtype:
                    gw.addmm_(logits.t(), x2)
                elif use_cublas_fp32_acc and cuda_rtc.cublas_bf16_tn_add_fp32(logits, x2, gw):
                    pass
                else:
                    if dw_scratch is None:
                        dw_scratch = torch.empty((V, D), dtype=gemm_dtype, device=dev)
                    torch.mm(logits.t(), x2, out=dw_scratch)
                    gw.add_(dw_scratch)

    del logits_buf, ce_buf, z_buf
    ce = torch.where(valid_count > 0, ce_sum / denom, torch.zeros_like(ce_sum)).detach()
    if z_weight > 0.0:
        loss = torch.where(valid_count > 0, (ce_sum + z_weight * z_sum) / denom, torch.zeros_like(ce_sum))
    else:
        loss = ce.clone()
    return loss, ce, (gh.reshape_as(h) if gh is not None else None), gw, dw_scratch


def _resolve_gemm_dtype(h, w):
    try:
        if h.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
    except Exception:
        pass
    return w.dtype


class _CudaV17HeadBoth(torch.autograd.Function):
    """Single-pass CUDA/PTX v1.7 head (Main CE + Z-loss + optional MTP CE) sharing w_gemm & gw."""

    @staticmethod
    def forward(ctx, xe, mtp_h, w, y_main, y_mtp, z_weight, mtp_weight, chunk_tokens):
        need_xe = ctx.needs_input_grad[0]
        need_mtp = (mtp_h is not None) and ctx.needs_input_grad[1]
        need_w = ctx.needs_input_grad[2]
        gemm_dtype = _resolve_gemm_dtype(xe, w)
        w_gemm = w if w.dtype == gemm_dtype else w.to(gemm_dtype)
        w_gemm = w_gemm.contiguous()

        lo_m, ce_m, g_xe, gw, dw_scratch = _cuda_ce_z_pass(
            xe, w, w_gemm, y_main, z_weight, chunk_tokens, need_xe, need_w,
            loss_scale=1.0, gw_acc=None, dw_scratch=None,
        )
        g_mtp = None
        lo = lo_m
        if mtp_h is not None and mtp_weight > 0.0:
            lo_p, _, g_mtp, gw, dw_scratch = _cuda_ce_z_pass(
                mtp_h, w, w_gemm, y_mtp, 0.0, chunk_tokens, need_mtp, need_w,
                loss_scale=mtp_weight, gw_acc=gw, dw_scratch=dw_scratch,
            )
            lo = lo_m + mtp_weight * lo_p
        del w_gemm, dw_scratch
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


def fused_v17_head_loss(xe, mtp_h, w, y_main, y_mtp, *, z_weight=0.0, mtp_weight=0.0,
                        chunk_tokens=1024):
    """Single-pass CUDA/PTX v1.7 head loss; computes exact gradients in forward when autograd is on."""
    use_mtp = mtp_h is not None and mtp_weight > 0.0
    need_grad = torch.is_grad_enabled() and (
        xe.requires_grad or w.requires_grad or (use_mtp and mtp_h.requires_grad)
    )
    if need_grad:
        return _CudaV17HeadBoth.apply(
            xe, mtp_h if use_mtp else None, w, y_main, y_mtp if use_mtp else None,
            float(z_weight), float(mtp_weight if use_mtp else 0.0), int(chunk_tokens),
        )
    gemm_dtype = _resolve_gemm_dtype(xe, w)
    w_gemm = (w if w.dtype == gemm_dtype else w.to(gemm_dtype)).contiguous()
    lo, ce, _, _, _ = _cuda_ce_z_pass(xe, w, w_gemm, y_main, float(z_weight), int(chunk_tokens), False, False)
    if use_mtp:
        lo_p, _, _, _, _ = _cuda_ce_z_pass(mtp_h, w, w_gemm, y_mtp, 0.0, int(chunk_tokens), False, False)
        lo = lo + float(mtp_weight) * lo_p
    return lo, ce
