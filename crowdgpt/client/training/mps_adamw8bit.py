"""Bitsandbytes-compatible blockwise 8-bit AdamW optimizer for Apple Silicon MPS.

Matches ``bitsandbytes.optim.AdamW8bit`` so Apple Silicon Macs save ~6 bytes/param of
unified RAM (~3.95 GiB on Crowd-v1.7 661M: 5.29 GiB -> 1.34 GiB) while preserving
cross-check parity with CUDA ``adamw8bit`` peers:

- Exact ``create_dynamic_map(signed=True/False)`` 256-entry dynamic-exponent codebooks.
- Exact ``BLOCK_SIZE = 256`` per-block ``absmax`` quantization for ``m`` and ``v``
  (1 Metal threadgroup of 256 threads = 1 exact block).
- Exact ``min_8bit_size = 4096`` threshold: small parameters (< 4096 elements, e.g. 1D
  norms, biases, gates) stay in uncompressed FP32 moments.
- Exact decoupled weight decay, bias-corrected AdamW update, non-finite gradient guard,
  and sign-preserving quantization for ``m`` (``state1``) matching ``kOptimizerStatic8bit2StateBlockwise``.

Disable via ``CROWDGPT_MPS_ADAMW8BIT=0`` to fall back to FP32 ``torch.optim.AdamW`` on MPS.
"""

import math
import os

import torch

_OptimizerBase = getattr(getattr(torch, "optim", None), "Optimizer", object)

BLOCK_SIZE = 256
MIN_8BIT_SIZE = 4096

_MPS_ADAMW8_SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline uchar quantize_2d(threadgroup const float* code, float x, bool is_signed) {
    int pivot = 127;
    int upper_pivot = 255;
    int lower_pivot = 0;

    float lower = is_signed ? -1.0f : 0.0f;
    float upper = 1.0f;
    float val = code[pivot];

    for (int i = 64; i > 0; i >>= 1) {
        if (x > val) {
            lower_pivot = pivot;
            lower = val;
            pivot += i;
        } else {
            upper_pivot = pivot;
            upper = val;
            pivot -= i;
        }
        val = code[pivot];
    }

    if (x > val) {
        float midpoint = (upper + val) * 0.5f;
        return uchar(x > midpoint ? upper_pivot : pivot);
    } else {
        float midpoint = (lower + val) * 0.5f;
        return uchar(x < midpoint ? lower_pivot : pivot);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void adamw8bit_blockwise(
    device float* p               [[buffer(0)]],
    device const float* g         [[buffer(1)]],
    device uchar* state1          [[buffer(2)]],
    device uchar* state2          [[buffer(3)]],
    device float* absmax1         [[buffer(4)]],
    device float* absmax2         [[buffer(5)]],
    device const float* qmap1     [[buffer(6)]],
    device const float* qmap2     [[buffer(7)]],
    device const float* cfg       [[buffer(8)]],
    constant uint& n              [[buffer(9)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float tg_q1[256];
    threadgroup float tg_q2[256];
    threadgroup float tg_m1[8];
    threadgroup float tg_m2[8];

    tg_q1[tid] = qmap1[tid];
    tg_q2[tid] = qmap2[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta1        = cfg[0];
    const float beta2        = cfg[1];
    const float eps          = cfg[2];
    const float lr           = cfg[3];
    const float weight_decay = cfg[4];
    const float correction2  = cfg[5];
    const float step_size    = cfg[6];

    const uint idx = tg_id * 256u + tid;
    const bool valid = idx < n;

    float g_val = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    bool g_ok = false;

    if (valid) {
        g_val = g[idx];
        g_ok = isfinite(g_val);
        if (g_ok) {
            const float old_a1 = absmax1[tg_id];
            const float old_a2 = absmax2[tg_id];
            s2 = (tg_q2[state2[idx]] * old_a2) * beta2 + (1.0f - beta2) * (g_val * g_val);
            s1 = (tg_q1[state1[idx]] * old_a1) * beta1 + (1.0f - beta1) * g_val;
        }
    }

    // 256-element block absmax reduction (8 simdgroups x 32 lanes)
    float sm1 = simd_max(fabs(s1));
    float sm2 = simd_max(fabs(s2));
    if (lane == 0u) {
        tg_m1[sg] = sm1;
        tg_m2[sg] = sm2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v1 = (lane < 8u) ? tg_m1[lane] : 0.0f;
        float v2 = (lane < 8u) ? tg_m2[lane] : 0.0f;
        v1 = simd_max(v1);
        v2 = simd_max(v2);
        if (lane == 0u) {
            tg_m1[0] = v1;
            tg_m2[0] = v2;
            absmax1[tg_id] = v1;
            absmax2[tg_id] = v2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;

    const float new_a1 = tg_m1[0];
    const float new_a2 = tg_m2[0];

    if (g_ok) {
        float p_val = p[idx];
        if (weight_decay > 0.0f) {
            p_val = p_val * (1.0f - lr * weight_decay);
        }
        p_val = p_val + step_size * (s1 / (sqrt(s2) + correction2 * eps));
        p[idx] = p_val;
    }

    const float x1 = (new_a1 > 0.0f) ? (s1 / new_a1) : 0.0f;
    const float x2 = (new_a2 > 0.0f) ? (s2 / new_a2) : 0.0f;
    uchar nc1 = quantize_2d(tg_q1, x1, true);
    uchar nc2 = quantize_2d(tg_q2, x2, false);

    // Match bitsandbytes sign-preservation rule for state1
    if (signbit(tg_q1[nc1]) != signbit(s1)) {
        if (s1 > 0.0f && nc1 < 255u) {
            nc1 += 1u;
        } else if (s1 < 0.0f && nc1 > 0u) {
            nc1 -= 1u;
        }
    }

    state1[idx] = nc1;
    state2[idx] = nc2;
}
"""

_SHADER_LIB = None
_QMAPS_CPU = {}


def create_dynamic_map(signed=True, max_exponent_bits=7, total_bits=8):
    """Exact ``bitsandbytes.functional.create_dynamic_map`` 256-entry dynamic codebook."""
    data = []
    non_sign_bits = total_bits - 1
    additional_items = 2 ** (non_sign_bits - max_exponent_bits) - 1
    for i in range(max_exponent_bits):
        fraction_items = int(
            2 ** (i + non_sign_bits - max_exponent_bits) + 1
            if signed
            else 2 ** (i + non_sign_bits - max_exponent_bits + 1) + 1
        )
        boundaries = torch.linspace(0.1, 1.0, fraction_items, dtype=torch.float32)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        scale = 10.0 ** (-(max_exponent_bits - 1) + i)
        data += (scale * means).tolist()
        if signed:
            data += (-scale * means).tolist()

    if additional_items > 0:
        boundaries = torch.linspace(0.1, 1.0, additional_items + 1, dtype=torch.float32)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        scale = 10.0 ** (-(max_exponent_bits - 1) + i)
        data += (scale * means).tolist()
        if signed:
            data += (-scale * means).tolist()

    data.append(0.0)
    data.append(1.0)
    assert len(data) == 2**total_bits
    gap = 256 - len(data)
    for _ in range(gap):
        data.append(0.0)
    data.sort()
    return torch.tensor(data, dtype=torch.float32)


def _get_qmaps_cpu():
    if "signed" not in _QMAPS_CPU:
        _QMAPS_CPU["signed"] = create_dynamic_map(signed=True)
        _QMAPS_CPU["unsigned"] = create_dynamic_map(signed=False)
    return _QMAPS_CPU["signed"], _QMAPS_CPU["unsigned"]


def _get_shader_lib():
    global _SHADER_LIB
    if _SHADER_LIB is None:
        _SHADER_LIB = torch.mps.compile_shader(_MPS_ADAMW8_SRC)
    return _SHADER_LIB


def is_disabled_by_env():
    raw = (os.environ.get("CROWDGPT_MPS_ADAMW8BIT") or "").strip().lower()
    return raw in ("0", "false", "no", "off")


def is_available():
    """True when the Metal blockwise 8-bit AdamW shader can run on this MPS device."""
    if is_disabled_by_env():
        return False
    return bool(
        hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def _quantize_reference(code, x, is_signed):
    """Exact vectorized PyTorch implementation of ``bitsandbytes`` ``quantize_2D``."""
    # code: [256] sorted ascending; x: arbitrary shape float32
    shape = x.shape
    xf = x.reshape(-1)
    idx = torch.searchsorted(code, xf, right=False).clamp(0, 255)
    # Match quantize_2D midpoint rule: compare against predecessor (idx - 1)
    prev = (idx - 1).clamp(0, 255)
    c_hi = code[idx]
    c_lo = code[prev]
    mid = (c_lo + c_hi) * 0.5
    # quantize_2D picks upper when x > midpoint, lower when x < midpoint
    choose_lo = (xf <= mid) & (idx > 0)
    out = torch.where(choose_lo, prev, idx).to(torch.uint8)
    if is_signed:
        q = code[out.long()]
        pos_fix = (xf > 0.0) & (q < 0.0) & (out < 255)
        neg_fix = (xf < 0.0) & (q >= 0.0) & (out > 0)
        out = torch.where(pos_fix, out + 1, torch.where(neg_fix, out - 1, out))
    return out.view(shape)


def _step_blockwise_reference(
    p_flat,
    g_flat,
    state1,
    state2,
    absmax1,
    absmax2,
    qmap1,
    qmap2,
    beta1,
    beta2,
    eps,
    lr,
    weight_decay,
    correction2,
    step_size,
):
    """Pure-PyTorch reference of the exact bitsandbytes blockwise 8-bit AdamW step."""
    n = p_flat.numel()
    n_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    pad = n_blocks * BLOCK_SIZE - n

    g_ok = torch.isfinite(g_flat)
    s1 = qmap1[state1.long()] * absmax1.repeat_interleave(BLOCK_SIZE)[:n]
    s2 = qmap2[state2.long()] * absmax2.repeat_interleave(BLOCK_SIZE)[:n]

    s2_new = torch.where(g_ok, s2 * beta2 + (1.0 - beta2) * (g_flat * g_flat), torch.zeros_like(s2))
    s1_new = torch.where(g_ok, s1 * beta1 + (1.0 - beta1) * g_flat, torch.zeros_like(s1))

    if pad:
        s1_pad = torch.cat((s1_new, s1_new.new_zeros(pad)))
        s2_pad = torch.cat((s2_new, s2_new.new_zeros(pad)))
    else:
        s1_pad, s2_pad = s1_new, s2_new
    new_a1 = s1_pad.view(n_blocks, BLOCK_SIZE).abs().amax(dim=1)
    new_a2 = s2_pad.view(n_blocks, BLOCK_SIZE).abs().amax(dim=1)
    absmax1.copy_(new_a1)
    absmax2.copy_(new_a2)

    p_upd = p_flat * (1.0 - lr * weight_decay) if weight_decay > 0.0 else p_flat
    p_upd = p_upd + step_size * (s1_new / (s2_new.sqrt() + correction2 * eps))
    p_flat.copy_(torch.where(g_ok, p_upd, p_flat))

    a1_exp = new_a1.repeat_interleave(BLOCK_SIZE)[:n]
    a2_exp = new_a2.repeat_interleave(BLOCK_SIZE)[:n]
    x1 = torch.where(a1_exp > 0.0, s1_new / a1_exp.clamp_min(1e-30), torch.zeros_like(s1_new))
    x2 = torch.where(a2_exp > 0.0, s2_new / a2_exp.clamp_min(1e-30), torch.zeros_like(s2_new))
    state1.copy_(_quantize_reference(qmap1, x1, True))
    state2.copy_(_quantize_reference(qmap2, x2, False))


class MpsAdamW8bit(_OptimizerBase):
    """Blockwise 8-bit AdamW matching ``bitsandbytes.optim.AdamW8bit`` on Apple Silicon MPS."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, min_8bit_size=MIN_8BIT_SIZE):
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "min_8bit_size": int(min_8bit_size),
        }
        super().__init__(params, defaults)
        self._qmaps_by_dev = {}

    def load_state_dict(self, state_dict):
        """Restore optimizer state without PyTorch's base class upcasting uint8 states to float32."""
        raw_state = state_dict.get("state") or {}
        u8_saved = {}
        cleaned_state = {}
        for k, v in raw_state.items():
            if not isinstance(v, dict):
                cleaned_state[k] = v
                continue
            c_v, u_v = {}, {}
            for sk, sv in v.items():
                if isinstance(sv, torch.Tensor) and sv.dtype == torch.uint8:
                    u_v[sk] = sv
                else:
                    c_v[sk] = sv
            cleaned_state[k] = c_v
            if u_v:
                u8_saved[k] = u_v
        super().load_state_dict({"state": cleaned_state, "param_groups": state_dict["param_groups"]})
        if u8_saved:
            id_to_param = {}
            for g, sg in zip(self.param_groups, state_dict["param_groups"]):
                for p, sid in zip(g["params"], sg["params"]):
                    id_to_param[sid] = p
            for sid, u_v in u8_saved.items():
                p = id_to_param.get(sid)
                if p is not None:
                    st = self.state[p]
                    for sk, sv in u_v.items():
                        st[sk] = sv.detach().clone().to(device=p.device, dtype=torch.uint8)

    def _get_qmaps(self, device):
        key = str(device)
        pair = self._qmaps_by_dev.get(key)
        if pair is None:
            q1_cpu, q2_cpu = _get_qmaps_cpu()
            pair = (q1_cpu.to(device=device, dtype=torch.float32), q2_cpu.to(device=device, dtype=torch.float32))
            self._qmaps_by_dev[key] = pair
        return pair

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            min_8bit_size = int(group["min_8bit_size"])

            cfg_cache = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MpsAdamW8bit does not support sparse gradients")
                n = p.numel()
                if n == 0:
                    continue

                state = self.state[p]
                use_8bit = (n >= min_8bit_size) and (p.dtype == torch.float32)

                if len(state) == 0:
                    state["step"] = 0
                    if use_8bit:
                        n_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
                        state["state1"] = torch.zeros(n, dtype=torch.uint8, device=p.device)
                        state["state2"] = torch.zeros(n, dtype=torch.uint8, device=p.device)
                        state["absmax1"] = torch.zeros(n_blocks, dtype=torch.float32, device=p.device)
                        state["absmax2"] = torch.zeros(n_blocks, dtype=torch.float32, device=p.device)
                    else:
                        state["state1"] = torch.zeros_like(p, dtype=torch.float32)
                        state["state2"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_num = int(state["step"])
                correction1 = 1.0 - (beta1**step_num)
                correction2 = math.sqrt(1.0 - (beta2**step_num))
                step_size = (-lr * correction2) / correction1

                if not use_8bit or state["state1"].dtype != torch.uint8:
                    # Exact FP32 path for small tensors (< min_8bit_size)
                    g_f = grad.float()
                    g_ok = torch.isfinite(g_f)
                    s1 = state["state1"]
                    s2 = state["state2"]
                    s1.copy_(torch.where(g_ok, s1 * beta1 + (1.0 - beta1) * g_f, torch.zeros_like(s1)))
                    s2.copy_(torch.where(g_ok, s2 * beta2 + (1.0 - beta2) * (g_f * g_f), torch.zeros_like(s2)))
                    p_f = p.float()
                    p_upd = p_f * (1.0 - lr * weight_decay) if weight_decay > 0.0 else p_f
                    p_upd = p_upd + step_size * (s1 / (s2.sqrt() + correction2 * eps))
                    p.copy_(torch.where(g_ok, p_upd, p_f).to(p.dtype))
                    continue

                q1, q2 = self._get_qmaps(p.device)
                g_c = grad.contiguous().view(-1)
                if g_c.dtype != torch.float32:
                    g_c = g_c.float()
                p_is_contig = p.is_contiguous()
                p_buf = p.view(-1) if p_is_contig else p.contiguous().view(-1)

                if p.device.type == "mps" and is_available():
                    cfg_key = (str(p.device), step_num)
                    cfg_t = cfg_cache.get(cfg_key)
                    if cfg_t is None:
                        cfg_t = torch.tensor(
                            [beta1, beta2, eps, lr, weight_decay, correction2, step_size],
                            dtype=torch.float32,
                            device=p.device,
                        )
                        cfg_cache[cfg_key] = cfg_t
                    n_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
                    _get_shader_lib().adamw8bit_blockwise(
                        p_buf,
                        g_c,
                        state["state1"],
                        state["state2"],
                        state["absmax1"],
                        state["absmax2"],
                        q1,
                        q2,
                        cfg_t,
                        int(n),
                        threads=n_blocks * BLOCK_SIZE,
                        group_size=BLOCK_SIZE,
                    )
                else:
                    _step_blockwise_reference(
                        p_buf,
                        g_c,
                        state["state1"],
                        state["state2"],
                        state["absmax1"],
                        state["absmax2"],
                        q1,
                        q2,
                        beta1,
                        beta2,
                        eps,
                        lr,
                        weight_decay,
                        correction2,
                        step_size,
                    )

                if not p_is_contig:
                    p.copy_(p_buf.view_as(p))

        return loss
