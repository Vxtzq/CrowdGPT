"""Activation-lean fused Metal SwiGLU + Down projection for Apple Silicon MPS (fp32).

Standard SwiGLU saves ``gate``, ``up``, and the intermediate ``y = silu(gate) * up`` for
``down_proj``'s backward pass (three ``[B, T, H]`` buffers per block; compiled Inductor
keeps ``y`` alongside ``gate``/``up`` = 136 MiB extra per Crowd-v1.7 block, or 3.72 GiB
across 28 effective layers / 7.44 GiB eager).

This custom op fuses ``silu(g) * u`` in a 256-thread ``float4`` Metal shader and recomputes
``y = silu(g) * u`` alongside ``(dg, du)`` during backward instead of saving ``y``:
  - Frees ~136 MiB/block (~3.72 GiB compiled / ~7.44 GiB eager on Crowd-v1.7 661M),
    allowing ``0/28`` activation checkpointing on 64 GB Macs (~38 GiB Metal driver, 0 pageouts)
    and fewer checkpointed blocks on 24–48 GB Macs.
  - Matches compiled Inductor MLP speed (~119.6 vs ~120.0 ms/block on M1 Max) while avoiding
    per-layer ``torch.cat((gate_proj.weight, up_proj.weight))`` weight copies.
  - Exposed via ``torch.library.custom_op`` so ``torch.compile`` keeps one graph per block
    with zero graph breaks.
  - Exact fp32 math (forward bitwise identical; backward rel <= 2.3e-7).

Disable via ``CROWDGPT_LEAN_SWIGLU_METAL=0`` to force the PyTorch SwiGLU path on MPS.
"""
import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("client")

_SWIGLU_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;
constant constexpr uint H = __H__u;
constant constexpr uint H4 = H / 4;

[[max_total_threads_per_threadgroup(256)]]
kernel void sw_sep_fwd(
    device const float* g, device const float* u, device float* y,
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    device const float4* g4 = (device const float4*)(g + row * H);
    device const float4* u4 = (device const float4*)(u + row * H);
    device float4* y4 = (device float4*)(y + row * H);
    for (uint i = tid; i < H4; i += 256) {
        float4 gv = g4[i], uv = u4[i];
        y4[i] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void sw_sep_bwd(
    device const float* g, device const float* u, device const float* dy,
    device float* yr, device float* dg, device float* du,
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    device const float4* g4 = (device const float4*)(g + row * H);
    device const float4* u4 = (device const float4*)(u + row * H);
    device const float4* d4 = (device const float4*)(dy + row * H);
    device float4* yr4 = (device float4*)(yr + row * H);
    device float4* dg4 = (device float4*)(dg + row * H);
    device float4* du4 = (device float4*)(du + row * H);
    for (uint i = tid; i < H4; i += 256) {
        float4 gv = g4[i], uv = u4[i], dv = d4[i];
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 sg = gv * sig;
        float4 dsg = sig * (1.0f + gv * (1.0f - sig));
        yr4[i] = sg * uv;
        dg4[i] = dv * uv * dsg;
        du4[i] = dv * sg;
    }
}
"""

_SW_LIBS = {}


def _get_sw_lib(hidden):
    key = int(hidden)
    lib = _SW_LIBS.get(key)
    if lib is None:
        lib = _SW_LIBS[key] = torch.mps.compile_shader(_SWIGLU_METAL_SRC.replace("__H__", str(key)))
    return lib


def _register_ops():
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "lean_swiglu_down_fwd"):
        return True
    lib = torch.library

    @lib.custom_op("crowdgpt::lean_swiglu_down_fwd", mutates_args=())
    def _fwd(g: torch.Tensor, u: torch.Tensor, w_d: torch.Tensor) -> torch.Tensor:
        orig_shape = g.shape
        hidden = orig_shape[-1]
        g2 = g.contiguous().view(-1, hidden)
        u2 = u.contiguous().view(-1, hidden)
        n_rows = g2.shape[0]
        y = torch.empty_like(g2)
        _get_sw_lib(hidden).sw_sep_fwd(g2, u2, y, threads=n_rows * 256, group_size=256)
        out = F.linear(y, w_d)
        return out.view(*orig_shape[:-1], w_d.shape[0])

    @_fwd.register_fake
    def _(g, u, w_d):
        return g.new_empty(*g.shape[:-1], w_d.shape[0])

    @lib.custom_op("crowdgpt::lean_swiglu_down_bwd", mutates_args=())
    def _bwd(
        g: torch.Tensor, u: torch.Tensor, w_d: torch.Tensor, dout: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = g.shape
        hidden = orig_shape[-1]
        g2 = g.contiguous().view(-1, hidden)
        u2 = u.contiguous().view(-1, hidden)
        do2 = dout.contiguous().view(-1, w_d.shape[0])
        n_rows = g2.shape[0]
        dy = do2 @ w_d
        yr = torch.empty_like(g2)
        dg = torch.empty_like(g2)
        du = torch.empty_like(u2)
        _get_sw_lib(hidden).sw_sep_bwd(g2, u2, dy.contiguous(), yr, dg, du, threads=n_rows * 256, group_size=256)
        del dy
        dw = do2.t() @ yr
        return dg.view(orig_shape), du.view(orig_shape), dw

    @_bwd.register_fake
    def _(g, u, w_d, dout):
        return g.new_empty(g.shape), u.new_empty(u.shape), w_d.new_empty(w_d.shape)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _backward(ctx, dout):
        dg, du, dw = torch.ops.crowdgpt.lean_swiglu_down_bwd(*ctx.saved_tensors, dout)
        return (
            dg if ctx.needs_input_grad[0] else None,
            du if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
        )

    _fwd.register_autograd(_backward, setup_context=_setup)
    return True


try:
    _SWIGLU_METAL_OK = (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and hasattr(torch.library, "custom_op")
        and _register_ops()
    )
except Exception as _sw_exc:  # pragma: no cover - old torch or registration clash
    log.debug(f"swiglu_metal unavailable: {_sw_exc}")
    _SWIGLU_METAL_OK = False


def _env_disabled():
    return os.environ.get("CROWDGPT_LEAN_SWIGLU_METAL", "1").strip().lower() in ("0", "false", "no")


def can_plan(cfg, act_bytes, *, is_mps=True):
    """True when the activation-lean Metal SwiGLU+Down kernel will cover a planned MPS run."""
    if not is_mps or not _SWIGLU_METAL_OK or int(act_bytes or 0) != 4 or _env_disabled():
        return False
    if not isinstance(cfg, dict):
        return False
    try:
        h_mlp = int(cfg.get("mlpHidden", 4352))
    except (TypeError, ValueError):
        return False
    return h_mlp >= 4 and h_mlp % 4 == 0


def can_use(h, down_mod):
    """True when the activation-lean Metal SwiGLU+Down kernel covers ``(h, down_mod)``."""
    if not _SWIGLU_METAL_OK or _env_disabled():
        return False
    if type(down_mod) is not nn.Linear or down_mod.bias is not None:
        return False
    w = down_mod.weight
    return (
        h.device.type == "mps"
        and h.dtype == torch.float32
        and w.device == h.device
        and w.dtype == torch.float32
        and w.ndim == 2
        and w.shape[1] >= 4
        and w.shape[1] % 4 == 0
    )


def forward(g, u, w_down):
    """Compute ``F.linear(F.silu(g) * u, w_down)`` without saving ``silu(g) * u``."""
    return torch.ops.crowdgpt.lean_swiglu_down_fwd(g, u, w_down)
