"""Zero-dependency deterministic GPU-accelerated Engram lookup & scatter backward.

In Crowd-v1.7, the 2/3-gram Engram table (``683,593 x 512`` FP32, ~1.40 GB) is normally
offloaded to CPU RAM with ``sparse=True``. Computing the 2/3-gram hashes, ``torch.unique``,
``F.embedding(inv, cr)``, averaging, and deterministic CPU backward on the host can take
35–140 ms per micro-step (especially on containerized hosts where PyTorch spawns 32–64
OpenMP threads).

This module moves hashing, ``torch.unique``, gather+average forward, and exact
fixed-order CSR scatter backward onto the CUDA GPU via ``cuda_rtc`` while keeping the
1.40 GB sparse table on CPU RAM and transferring only the deduplicated rows (``~30 MB``)
once in forward and once in backward:
  - Bit-exact ``0.00e+00`` parity with CPU ``F.embedding(inv, cr)`` on output and sparse
    table gradients (CSR groups each unique bucket's occurrences in exact ascending order).
  - Deterministic across repeated runs (zero ``atomicAdd``).

Disable via ``CROWDGPT_ENGRAM_CUDA=0`` to force the CPU path.
"""
import logging

import torch

from crowdgpt.client.core import envvars
from crowdgpt.client.model import cuda_rtc

log = logging.getLogger("client")

_ENGRAM_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef long long int64_t;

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

// Forward: out[i] = 0.5 * (cr[inv[i]] + cr[inv[i + N]]), vectorized float4 (D % 4 == 0).
// Grid: (N, 1), Block: (min(256, D4))
extern "C" __global__ void engram_gather_avg_fwd(
    const float4* __restrict__ cr,     // [U, D4] fp32
    const int64_t* __restrict__ inv,   // [2 * N] int64
    void* __restrict__ out,            // [N, D] fp32 or bf16
    int N, int D4, int out_bf16
) {
    const int row = blockIdx.x;
    const int64_t i0 = inv[row];
    const int64_t i1 = inv[row + N];
    const float4* p0 = cr + (size_t)i0 * (size_t)D4;
    const float4* p1 = cr + (size_t)i1 * (size_t)D4;
    if (!out_bf16) {
        float4* dst = reinterpret_cast<float4*>(out) + (size_t)row * (size_t)D4;
        for (int c = threadIdx.x; c < D4; c += blockDim.x) {
            float4 a = __ldg(&p0[c]);
            float4 b = __ldg(&p1[c]);
            dst[c] = make_float4(0.5f * (a.x + b.x), 0.5f * (a.y + b.y),
                                 0.5f * (a.z + b.z), 0.5f * (a.w + b.w));
        }
    } else {
        uint2* dst = reinterpret_cast<uint2*>(out) + (size_t)row * (size_t)D4;
        for (int c = threadIdx.x; c < D4; c += blockDim.x) {
            float4 a = __ldg(&p0[c]);
            float4 b = __ldg(&p1[c]);
            dst[c] = make_uint2(
                f32x2_to_bf16x2_rn(0.5f * (a.x + b.x), 0.5f * (a.y + b.y)),
                f32x2_to_bf16x2_rn(0.5f * (a.z + b.z), 0.5f * (a.w + b.w))
            );
        }
    }
}

// Deterministic CSR scatter backward: 1 CTA per unique row u in [0, U).
// Sums 0.5 * grad_e[order[p] % N] in exact ascending p order -> 0.00e+00 parity with CPU!
// Grid: (U, 1), Block: (min(256, D4))
extern "C" __global__ void engram_scatter_csr_bwd(
    const void* __restrict__ grad_e,    // [N, D] fp32 or bf16
    const int64_t* __restrict__ order,  // [2 * N] int64
    const int64_t* __restrict__ offsets,// [U + 1] int64
    float4* __restrict__ d_cr,          // [U, D4] fp32
    int N, int D4, int ge_bf16
) {
    const int u = blockIdx.x;
    const int64_t beg = offsets[u];
    const int64_t end = offsets[u + 1];
    float4* dst = d_cr + (size_t)u * (size_t)D4;
    if (!ge_bf16) {
        const float4* ge = reinterpret_cast<const float4*>(grad_e);
        for (int c = threadIdx.x; c < D4; c += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t p = beg; p < end; ++p) {
                int64_t idx = order[p];
                int tok = (idx >= N) ? (int)(idx - N) : (int)idx;
                float4 g = __ldg(&ge[(size_t)tok * (size_t)D4 + c]);
                acc.x = fmaf(0.5f, g.x, acc.x);
                acc.y = fmaf(0.5f, g.y, acc.y);
                acc.z = fmaf(0.5f, g.z, acc.z);
                acc.w = fmaf(0.5f, g.w, acc.w);
            }
            dst[c] = acc;
        }
    } else {
        const uint2* ge = reinterpret_cast<const uint2*>(grad_e);
        for (int c = threadIdx.x; c < D4; c += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t p = beg; p < end; ++p) {
                int64_t idx = order[p];
                int tok = (idx >= N) ? (int)(idx - N) : (int)idx;
                uint2 gv = __ldg(&ge[(size_t)tok * (size_t)D4 + c]);
                acc.x = fmaf(0.5f, bf16_to_f32((uint16_t)(gv.x & 0xFFFFu)), acc.x);
                acc.y = fmaf(0.5f, bf16_to_f32((uint16_t)(gv.x >> 16)), acc.y);
                acc.z = fmaf(0.5f, bf16_to_f32((uint16_t)(gv.y & 0xFFFFu)), acc.z);
                acc.w = fmaf(0.5f, bf16_to_f32((uint16_t)(gv.y >> 16)), acc.w);
            }
            dst[c] = acc;
        }
    }
}
"""

_FN_NAMES = ("engram_gather_avg_fwd", "engram_scatter_csr_bwd")


def _get_fns(device):
    return cuda_rtc.load_module(_ENGRAM_CUDA_SRC, "engram_cuda_v1", _FN_NAMES, device=device, name="engram_cuda.cu")


class _GpuEngramGatherAvg(torch.autograd.Function):
    """Transfer deduplicated CPU embedding rows once, gather+avg and deterministic CSR-scatter on GPU."""

    @staticmethod
    def forward(ctx, cr_cpu, inv_gpu, counts_gpu, u_count, bsz, seqlen, target_dtype):
        dev = inv_gpu.device
        D = cr_cpu.shape[1]
        D4 = D // 4
        N = bsz * seqlen
        cr_gpu = cr_cpu.to(device=dev, dtype=torch.float32, non_blocking=False).contiguous()
        out_bf16 = 1 if target_dtype == torch.bfloat16 else 0
        out_dt = torch.bfloat16 if out_bf16 else torch.float32
        e = torch.empty((N, D), dtype=out_dt, device=dev)
        bx = min(256, max(32, ((D4 + 31) // 32) * 32))
        fns = _get_fns(dev)
        cuda_rtc.launch(fns["engram_gather_avg_fwd"], N, bx, cr_gpu, inv_gpu, e, N, D4, out_bf16)
        ctx.save_for_backward(inv_gpu, counts_gpu)
        ctx.u_count = int(u_count)
        ctx.n = int(N)
        ctx.d = int(D)
        ctx.cr_device = cr_cpu.device
        ctx.cr_dtype = cr_cpu.dtype
        return e.view(bsz, seqlen, D)

    @staticmethod
    def backward(ctx, grad_e):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        inv_gpu, counts_gpu = ctx.saved_tensors
        dev = inv_gpu.device
        N = ctx.n
        D = ctx.d
        D4 = D // 4
        U = ctx.u_count
        ge = grad_e.contiguous().view(N, D)
        if ge.dtype not in (torch.float32, torch.bfloat16):
            ge = ge.float()
        ge_bf16 = 1 if ge.dtype == torch.bfloat16 else 0

        # Deterministic CSR in exact ascending occurrence order (0..2N-1);
        # uses counts from torch.unique(return_counts=True) so torch.bincount is never called
        # (stays compatible with torch.use_deterministic_algorithms(True)).
        order = torch.argsort(inv_gpu, stable=True)
        offsets = torch.empty((U + 1,), dtype=torch.int64, device=dev)
        offsets[0] = 0
        torch.cumsum(counts_gpu, dim=0, out=offsets[1:])

        d_cr_gpu = torch.empty((U, D), dtype=torch.float32, device=dev)
        bx = min(256, max(32, ((D4 + 31) // 32) * 32))
        fns = _get_fns(dev)
        cuda_rtc.launch(fns["engram_scatter_csr_bwd"], U, bx, ge, order, offsets, d_cr_gpu, N, D4, ge_bf16)
        d_cr_cpu = d_cr_gpu.to(device=ctx.cr_device, dtype=ctx.cr_dtype, non_blocking=False)
        return d_cr_cpu, None, None, None, None, None, None


def _env_disabled():
    return not envvars.env_flag("CROWDGPT_ENGRAM_CUDA", True)


def can_use(gpu_device, table_weight, engram_dim, target_dtype):
    """True when GPU-accelerated Engram hashing/gather/CSR-scatter applies."""
    if _env_disabled():
        return False
    if gpu_device is None or gpu_device.type != "cuda":
        return False
    if table_weight.device.type != "cpu" or table_weight.dtype != torch.float32:
        return False
    if target_dtype not in (torch.float32, torch.bfloat16):
        return False
    if int(engram_dim) < 4 or (int(engram_dim) % 4) != 0:
        return False
    return cuda_rtc.is_available(gpu_device)


def lookup(input_ids, table_mod, buckets, gpu_device, target_dtype):
    """Compute exact 2/3-gram Engram average ``[B, S, engram_dim]`` on ``gpu_device``."""
    ids_gpu = input_ids.detach().to(device=gpu_device, dtype=torch.int64)
    bsz, seqlen = ids_gpu.shape
    if bsz == 0 or seqlen == 0:
        return torch.empty((bsz, seqlen, table_mod.weight.shape[1]), device=gpu_device, dtype=target_dtype)
    prefix = torch.zeros((bsz, 2), dtype=torch.int64, device=gpu_device)
    full = torch.cat((prefix, ids_gpu), dim=1)
    prev1 = full[:, 1:-1]
    prev2 = full[:, :-2]
    b_mod = int(buckets)
    h2 = ((ids_gpu * 1000003) ^ (prev1 * 2654435761)) % b_mod
    h3 = ((ids_gpu * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) % b_mod
    both = torch.cat((h2.reshape(-1), h3.reshape(-1)), dim=0)
    uq_gpu, inv_gpu, counts_gpu = torch.unique(both, return_inverse=True, return_counts=True)
    uq_cpu = uq_gpu.to(device=table_mod.weight.device, non_blocking=False)
    cr_cpu = table_mod(uq_cpu)
    return _GpuEngramGatherAvg.apply(cr_cpu, inv_gpu, counts_gpu, int(uq_gpu.shape[0]), bsz, seqlen, target_dtype)
