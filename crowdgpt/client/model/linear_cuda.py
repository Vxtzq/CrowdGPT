"""Zero-dependency fused CUDA/PTX BF16 weight cast+concat and direct FP32-dW linear ops.

Under ``torch.amp.autocast("cuda", bfloat16)`` with FP32 master weights, standard
``F.linear(x, torch.cat((w0, w1, ...), dim=0))`` incurs four redundant HBM passes per
projection:
  1. ``torch.cat`` materializes an FP32 concatenated copy of the weights,
  2. autocast casts that buffer FP32 -> BF16 in forward,
  3. backward re-casts the weights FP32 -> BF16,
  4. backward computes BF16 ``dW``, then launches a Triton SMEM round-trip ``_to_copy``
     kernel to cast BF16 ``dW`` -> FP32 (plus ``split`` for concatenated weights).

This module compiles 128-bit ``float4 -> uint2`` NVRTC cast+cat kernels and uses
``cuda_rtc.cublas_bf16_tn_fp32`` (strided ``cublasGemmEx`` BF16 x BF16 -> FP32) to:
  - Pack 1, 2, 3, or 4 FP32 weight matrices directly into contiguous BF16 without an
    FP32 ``torch.cat`` temporary,
  - Compute exact FP32 ``dW`` slices directly from strided ``dout [M, Out_tot]`` without
    splitting ``dout`` or allocating/casting BF16 ``dW`` temporaries,
  - Keep zero persistent weight cache VRAM and zero ``torch.compile`` graph breaks.

Disable via ``CROWDGPT_LINEAR_CUDA=0`` to force the standard PyTorch ``F.linear`` path.
"""
import logging

import torch
import torch.nn.functional as F

from crowdgpt.client.core import envvars
from crowdgpt.client.model import cuda_rtc

log = logging.getLogger("client")

_LINEAR_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;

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

__device__ __forceinline__ uint2 pack_f4_to_bf16x4(float4 v) {
    return make_uint2(f32x2_to_bf16x2_rn(v.x, v.y), f32x2_to_bf16x2_rn(v.z, v.w));
}

__device__ __forceinline__ void st_global_cs_v2(void* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

extern "C" __global__ void cast_f32_to_bf16_1(
    const float4* __restrict__ w0, uint2* __restrict__ out, int n4_tot
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4_tot; i += stride) {
        st_global_cs_v2(&out[i], pack_f4_to_bf16x4(__ldg(&w0[i])));
    }
}

extern "C" __global__ void cast_f32_to_bf16_2(
    const float4* __restrict__ w0, const float4* __restrict__ w1,
    uint2* __restrict__ out, int n4_0, int n4_tot
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4_tot; i += stride) {
        float4 v = (i < n4_0) ? __ldg(&w0[i]) : __ldg(&w1[i - n4_0]);
        st_global_cs_v2(&out[i], pack_f4_to_bf16x4(v));
    }
}

extern "C" __global__ void cast_f32_to_bf16_3(
    const float4* __restrict__ w0, const float4* __restrict__ w1, const float4* __restrict__ w2,
    uint2* __restrict__ out, int n4_0, int n4_01, int n4_tot
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4_tot; i += stride) {
        float4 v;
        if (i < n4_0)       v = __ldg(&w0[i]);
        else if (i < n4_01) v = __ldg(&w1[i - n4_0]);
        else                v = __ldg(&w2[i - n4_01]);
        st_global_cs_v2(&out[i], pack_f4_to_bf16x4(v));
    }
}

extern "C" __global__ void cast_f32_to_bf16_4(
    const float4* __restrict__ w0, const float4* __restrict__ w1,
    const float4* __restrict__ w2, const float4* __restrict__ w3,
    uint2* __restrict__ out, int n4_0, int n4_01, int n4_012, int n4_tot
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4_tot; i += stride) {
        float4 v;
        if (i < n4_0)        v = __ldg(&w0[i]);
        else if (i < n4_01)  v = __ldg(&w1[i - n4_0]);
        else if (i < n4_012) v = __ldg(&w2[i - n4_01]);
        else                 v = __ldg(&w3[i - n4_012]);
        st_global_cs_v2(&out[i], pack_f4_to_bf16x4(v));
    }
}
"""

_FN_NAMES = (
    "cast_f32_to_bf16_1", "cast_f32_to_bf16_2",
    "cast_f32_to_bf16_3", "cast_f32_to_bf16_4",
)


def _get_fns(device):
    return cuda_rtc.load_module(_LINEAR_CUDA_SRC, "linear_cuda_v1", _FN_NAMES, device=device, name="linear_cuda.cu")


def pack_weights_bf16(*weights):
    """Cast+concatenate 1..4 contiguous 2D weights along dim 0 directly into BF16."""
    n = len(weights)
    w0 = weights[0]
    dev = w0.device
    in_dim = w0.shape[1]
    out_tot = sum(w.shape[0] for w in weights)
    if n == 1 and w0.dtype == torch.bfloat16 and w0.is_contiguous():
        return w0
    if all(w.dtype == torch.bfloat16 for w in weights):
        return torch.cat(weights, dim=0)
    if all(w.dtype == torch.float32 and (w.numel() % 4) == 0 for w in weights) and n in (1, 2, 3, 4):
        wc = [w.contiguous() for w in weights]
        out = torch.empty((out_tot, in_dim), dtype=torch.bfloat16, device=dev)
        n4s = [w.numel() // 4 for w in wc]
        n4_tot = sum(n4s)
        grid = min((n4_tot + 255) // 256, 2048)
        fns = _get_fns(dev)
        if n == 1:
            cuda_rtc.launch(fns["cast_f32_to_bf16_1"], grid, 256, wc[0], out, n4_tot)
        elif n == 2:
            cuda_rtc.launch(fns["cast_f32_to_bf16_2"], grid, 256, wc[0], wc[1], out, n4s[0], n4_tot)
        elif n == 3:
            cuda_rtc.launch(fns["cast_f32_to_bf16_3"], grid, 256, wc[0], wc[1], wc[2], out, n4s[0], n4s[0] + n4s[1], n4_tot)
        else:
            s01 = n4s[0] + n4s[1]
            cuda_rtc.launch(fns["cast_f32_to_bf16_4"], grid, 256, wc[0], wc[1], wc[2], wc[3], out, n4s[0], s01, s01 + n4s[2], n4_tot)
        return out
    return torch.cat([w.to(torch.bfloat16) for w in weights], dim=0)


def gemm_tn_dw(dout2, x2, out_rows, col_offset, ld_dout, target_dtype):
    """Compute ``dw = dout2[:, col_offset:col_offset+out_rows].T @ x2`` directly in ``target_dtype``."""
    if target_dtype == torch.float32 and dout2.dtype == torch.bfloat16 and x2.dtype == torch.bfloat16:
        dw = torch.empty((out_rows, x2.shape[1]), dtype=torch.float32, device=x2.device)
        if cuda_rtc.cublas_bf16_tn_fp32(dout2, x2, dw, beta=0.0, a_col_offset=col_offset, a_ld=ld_dout):
            return dw
    sl = dout2 if (col_offset == 0 and out_rows == ld_dout) else dout2[:, col_offset:col_offset + out_rows]
    with torch.amp.autocast("cuda", enabled=False):
        dw = sl.t() @ x2
    return dw if dw.dtype == target_dtype else dw.to(target_dtype)


def _register_ops():
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "linear1_cuda_bf16_fwd"):
        return True
    lib = torch.library

    # --- 1-weight BF16 linear (o_proj, deltanet.proj) ---
    @lib.custom_op("crowdgpt::linear1_cuda_bf16_fwd", mutates_args=())
    def _l1_fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, orig_shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        wb = pack_weights_bf16(w)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(x2, wb)
        return out.view(*orig_shape[:-1], w.shape[0])

    @_l1_fwd.register_fake
    def _(x, w):
        return x.new_empty((*x.shape[:-1], w.shape[0]), dtype=torch.bfloat16)

    @lib.custom_op("crowdgpt::linear1_cuda_bf16_bwd", mutates_args=())
    def _l1_bwd(
        dout: torch.Tensor, x: torch.Tensor, w: torch.Tensor,
        need_x: bool, need_w: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        in_d = orig_shape[-1]
        out_d = w.shape[0]
        do2 = dout.contiguous().view(-1, out_d)
        if do2.dtype != torch.bfloat16:
            do2 = do2.to(torch.bfloat16)
        if need_x:
            wb = pack_weights_bf16(w)
            with torch.amp.autocast("cuda", enabled=False):
                dx2 = do2 @ wb
            dx = (dx2 if dx2.dtype == x.dtype else dx2.to(x.dtype)).view(orig_shape)
        else:
            dx = x.new_empty((0,))
        if need_w:
            x2 = x.contiguous().view(-1, in_d)
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            dw = gemm_tn_dw(do2, x2, out_d, 0, out_d, w.dtype)
        else:
            dw = w.new_empty((0,))
        return dx, dw

    @_l1_bwd.register_fake
    def _(dout, x, w, need_x, need_w):
        return (
            x.new_empty(x.shape if need_x else (0,)),
            w.new_empty(w.shape if need_w else (0,)),
        )

    def _l1_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _l1_backward(ctx, dout):
        x, w = ctx.saved_tensors
        nx, nw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dx, dw = torch.ops.crowdgpt.linear1_cuda_bf16_bwd(dout, x, w, nx, nw)
        return (dx if nx else None, dw if nw else None)

    _l1_fwd.register_autograd(_l1_backward, setup_context=_l1_setup)

    # --- 3-weight fused cat+BF16 linear (Attention QKV) ---
    @lib.custom_op("crowdgpt::linear_cat3_cuda_bf16_fwd", mutates_args=())
    def _l3_fwd(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, orig_shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        wb = pack_weights_bf16(w0, w1, w2)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(x2, wb)
        return out.view(*orig_shape[:-1], wb.shape[0])

    @_l3_fwd.register_fake
    def _(x, w0, w1, w2):
        return x.new_empty((*x.shape[:-1], w0.shape[0] + w1.shape[0] + w2.shape[0]), dtype=torch.bfloat16)

    @lib.custom_op("crowdgpt::linear_cat3_cuda_bf16_bwd", mutates_args=())
    def _l3_bwd(
        dout: torch.Tensor, x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
        need_x: bool, need_w0: bool, need_w1: bool, need_w2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        in_d = orig_shape[-1]
        o0, o1, o2 = w0.shape[0], w1.shape[0], w2.shape[0]
        otot = o0 + o1 + o2
        do2 = dout.contiguous().view(-1, otot)
        if do2.dtype != torch.bfloat16:
            do2 = do2.to(torch.bfloat16)
        if need_x:
            wb = pack_weights_bf16(w0, w1, w2)
            with torch.amp.autocast("cuda", enabled=False):
                dx2 = do2 @ wb
            dx = (dx2 if dx2.dtype == x.dtype else dx2.to(x.dtype)).view(orig_shape)
        else:
            dx = x.new_empty((0,))
        if need_w0 or need_w1 or need_w2:
            x2 = x.contiguous().view(-1, in_d)
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            dw0 = gemm_tn_dw(do2, x2, o0, 0, otot, w0.dtype) if need_w0 else w0.new_empty((0,))
            dw1 = gemm_tn_dw(do2, x2, o1, o0, otot, w1.dtype) if need_w1 else w1.new_empty((0,))
            dw2 = gemm_tn_dw(do2, x2, o2, o0 + o1, otot, w2.dtype) if need_w2 else w2.new_empty((0,))
        else:
            dw0, dw1, dw2 = w0.new_empty((0,)), w1.new_empty((0,)), w2.new_empty((0,))
        return dx, dw0, dw1, dw2

    @_l3_bwd.register_fake
    def _(dout, x, w0, w1, w2, need_x, need_w0, need_w1, need_w2):
        return (
            x.new_empty(x.shape if need_x else (0,)),
            w0.new_empty(w0.shape if need_w0 else (0,)),
            w1.new_empty(w1.shape if need_w1 else (0,)),
            w2.new_empty(w2.shape if need_w2 else (0,)),
        )

    def _l3_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _l3_backward(ctx, dout):
        x, w0, w1, w2 = ctx.saved_tensors
        nx, n0, n1, n2 = ctx.needs_input_grad
        dx, dw0, dw1, dw2 = torch.ops.crowdgpt.linear_cat3_cuda_bf16_bwd(dout, x, w0, w1, w2, nx, n0, n1, n2)
        return (dx if nx else None, dw0 if n0 else None, dw1 if n1 else None, dw2 if n2 else None)

    _l3_fwd.register_autograd(_l3_backward, setup_context=_l3_setup)

    # --- 4-weight fused cat+BF16 linear (DeltaNet QKVG) ---
    @lib.custom_op("crowdgpt::linear_cat4_cuda_bf16_fwd", mutates_args=())
    def _l4_fwd(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, orig_shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        wb = pack_weights_bf16(w0, w1, w2, w3)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(x2, wb)
        return out.view(*orig_shape[:-1], wb.shape[0])

    @_l4_fwd.register_fake
    def _(x, w0, w1, w2, w3):
        return x.new_empty(
            (*x.shape[:-1], w0.shape[0] + w1.shape[0] + w2.shape[0] + w3.shape[0]),
            dtype=torch.bfloat16,
        )

    @lib.custom_op("crowdgpt::linear_cat4_cuda_bf16_bwd", mutates_args=())
    def _l4_bwd(
        dout: torch.Tensor, x: torch.Tensor,
        w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor,
        need_x: bool, need_w0: bool, need_w1: bool, need_w2: bool, need_w3: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        in_d = orig_shape[-1]
        o0, o1, o2, o3 = w0.shape[0], w1.shape[0], w2.shape[0], w3.shape[0]
        otot = o0 + o1 + o2 + o3
        do2 = dout.contiguous().view(-1, otot)
        if do2.dtype != torch.bfloat16:
            do2 = do2.to(torch.bfloat16)
        if need_x:
            wb = pack_weights_bf16(w0, w1, w2, w3)
            with torch.amp.autocast("cuda", enabled=False):
                dx2 = do2 @ wb
            dx = (dx2 if dx2.dtype == x.dtype else dx2.to(x.dtype)).view(orig_shape)
        else:
            dx = x.new_empty((0,))
        if need_w0 or need_w1 or need_w2 or need_w3:
            x2 = x.contiguous().view(-1, in_d)
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            dw0 = gemm_tn_dw(do2, x2, o0, 0, otot, w0.dtype) if need_w0 else w0.new_empty((0,))
            dw1 = gemm_tn_dw(do2, x2, o1, o0, otot, w1.dtype) if need_w1 else w1.new_empty((0,))
            dw2 = gemm_tn_dw(do2, x2, o2, o0 + o1, otot, w2.dtype) if need_w2 else w2.new_empty((0,))
            dw3 = gemm_tn_dw(do2, x2, o3, o0 + o1 + o2, otot, w3.dtype) if need_w3 else w3.new_empty((0,))
        else:
            dw0, dw1, dw2, dw3 = w0.new_empty((0,)), w1.new_empty((0,)), w2.new_empty((0,)), w3.new_empty((0,))
        return dx, dw0, dw1, dw2, dw3

    @_l4_bwd.register_fake
    def _(dout, x, w0, w1, w2, w3, need_x, need_w0, need_w1, need_w2, need_w3):
        return (
            x.new_empty(x.shape if need_x else (0,)),
            w0.new_empty(w0.shape if need_w0 else (0,)),
            w1.new_empty(w1.shape if need_w1 else (0,)),
            w2.new_empty(w2.shape if need_w2 else (0,)),
            w3.new_empty(w3.shape if need_w3 else (0,)),
        )

    def _l4_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _l4_backward(ctx, dout):
        x, w0, w1, w2, w3 = ctx.saved_tensors
        nx, n0, n1, n2, n3 = ctx.needs_input_grad
        dx, dw0, dw1, dw2, dw3 = torch.ops.crowdgpt.linear_cat4_cuda_bf16_bwd(
            dout, x, w0, w1, w2, w3, nx, n0, n1, n2, n3,
        )
        return (dx if nx else None, dw0 if n0 else None, dw1 if n1 else None, dw2 if n2 else None, dw3 if n3 else None)

    _l4_fwd.register_autograd(_l4_backward, setup_context=_l4_setup)
    return True


try:
    _LINEAR_CUDA_OK = bool(
        hasattr(torch.library, "custom_op")
        and _register_ops()
    )
except Exception as _lin_exc:  # pragma: no cover
    log.debug(f"linear_cuda unavailable: {_lin_exc}")
    _LINEAR_CUDA_OK = False


def _env_disabled():
    return not envvars.env_flag("CROWDGPT_LINEAR_CUDA", True)


def can_use_bf16(x, *weights):
    """True when fused BF16 cast+cat linear + direct FP32-dW applies to ``(x, *weights)``."""
    if not _LINEAR_CUDA_OK or _env_disabled():
        return False
    if x.device.type != "cuda" or not cuda_rtc.is_available(x.device):
        return False
    if torch.is_autocast_enabled("cuda"):
        if torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return False
    elif x.dtype != torch.bfloat16:
        return False
    if x.dtype not in (torch.bfloat16, torch.float32) or x.numel() <= 0:
        return False
    in_d = x.shape[-1]
    if in_d < 8 or (in_d % 8) != 0:
        return False
    for w in weights:
        if w.device != x.device or w.ndim != 2 or w.shape[1] != in_d:
            return False
        if w.dtype not in (torch.float32, torch.bfloat16) or w.shape[0] < 8 or (w.shape[0] % 8) != 0:
            return False
    return True


def linear1_bf16(x, w):
    return torch.ops.crowdgpt.linear1_cuda_bf16_fwd(x, w)


def linear_cat3_bf16(x, w0, w1, w2):
    return torch.ops.crowdgpt.linear_cat3_cuda_bf16_fwd(x, w0, w1, w2)


def linear_cat4_bf16(x, w0, w1, w2, w3):
    return torch.ops.crowdgpt.linear_cat4_cuda_bf16_fwd(x, w0, w1, w2, w3)
