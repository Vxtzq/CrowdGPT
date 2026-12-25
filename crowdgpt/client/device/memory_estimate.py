"""Byte estimates for a batch, and whether activation and loss-head checkpointing can be turned off."""
import os
import torch

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, optim_capability, accel


def _rocm_profile():
    if device_state.train_backend != "ROCM":
        return {}
    info = {"gfx": "", "arch_supported": None, "bf16": False, "bnb8": False,
            "budget_gb": device_state.memory_config.get("ram_gb")}
    try:
        props = torch.cuda.get_device_properties(accel._rocm_device_index())
        info["gfx"] = str(getattr(props, "gcnArchName", "") or "")
        archs = [str(a) for a in torch.cuda.get_arch_list()]
        gfx_base = info["gfx"].split(":")[0]
        info["arch_supported"] = accel._rocm_arch_supported(gfx_base, archs)
    except Exception:
        pass
    try: info["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception: pass
    info["bf16_emulated"] = bool(info["bf16"] and accel._bf16_emulated_rocm())
    info["bnb8"] = bool(optim_capability._bnb_optimizer_works())
    return info

def _engram_gpu_enabled(backend, device, bs, sl, u8, act_bytes=None):
    if os.environ.get("CROWDGPT_ENGRAM_GPU") != "1":
        return False
    if backend != "ROCM" or device is None or getattr(device, "type", None) != "cuda":
        return False
    try:
        spare = device_state.memory_config["ram_gb"] * 1024 ** 3 - estimate_vram_bytes(bs, sl, u8, act_bytes)
        return spare > 2.0 * 1024 ** 3
    except Exception:
        return False

def _bytes_per_block_params():
    return (config.DIM * 2 + config.DIM * (config.N_HEADS * config.HEAD_DIM) + config.DIM * (config.N_KV_HEADS * config.HEAD_DIM)
            + config.DIM * (config.N_KV_HEADS * config.HEAD_DIM) + config.DIM * config.DIM + config.DIM * 2
            + config.DIM * config.MLP_HIDDEN + config.DIM * config.MLP_HIDDEN + config.MLP_HIDDEN * config.DIM)

def _head_grad_copies(vocab, dim, act_bytes=None):
    """Bytes of the head-weight copies that are live during a micro-step's backward, on top of its
    `.grad`, for a tied head of ``vocab`` x ``dim``. Shared by the v1.6 and v1.7 estimates.

    The loss runs in chunks, and each chunk's backward returns a full [vocab, dim] gradient for
    the tied head weight. Autograd adds them up out of place, so from the second micro-step
    on, the running sum, the newest chunk's gradient and their sum are live together. Under
    autocast those are in the autocast dtype, and the head's cast copy is live as well.
    fp32: 3 copies at 4 bytes; bf16: 4 copies at 2 bytes. ``None`` = the larger of the two on its
    own; the estimators resolve ``None`` on their totals instead, so don't add helpers up with ``None``.
    """
    if act_bytes is None: return max(_head_grad_copies(vocab, dim, 4), _head_grad_copies(vocab, dim, 2))
    h = 4 if int(act_bytes) >= 4 else int(act_bytes)
    copies = 3 if h == 4 else 4
    return vocab * dim * h * copies

def _head_grad_transient_bytes(act_bytes=None):
    """Head-weight copies that are live during a micro-step's backward, on top of its `.grad`.

    The loss runs in chunks, and each chunk's backward returns a full [vocab, dim] gradient for
    the tied head weight. Autograd adds them up out of place, so from the second micro-step
    on, the running sum, the newest chunk's gradient and their sum are live together. Under
    autocast those are in the autocast dtype, and the head's cast copy is live as well.
    Measured with an allocator snapshot on a 16 GB gfx1201 at bs 2, seq 2048, accum 4:
    fp32 3 x 0.87 GB, bf16 4 x 0.43 GB.

    ``act_bytes`` is the task's activation width (4 = fp32, 2 = bf16 autocast). ``None`` means
    the precision is not known yet (the advertised batch size), so the largest of the
    candidates is counted.
    """
    return _head_grad_copies(config.VOCAB_SIZE, config.DIM, act_bytes)

def _allocator_fragmentation_bytes(act_bytes=None):
    """Allocator fragmentation beyond the ALLOCATOR_RESERVE_GB workspace the estimate already counts.
    Measured reserved minus allocated (GiB) at bs 2, seq 2048, adamw32, steady state from the second
    optimizer step, on a 16 GB gfx1201 with the allocator the client sets on ROCm (expandable segments
    off): fp32 13.95 - 12.70 = 1.25, bf16 14.39 - 12.19 = 2.21. ROCm only: other backends run with
    expandable segments on (or another allocator) and were not measured, so they count none.
    ``None`` = the larger, bf16; the estimators resolve ``None`` on their totals instead."""
    if device_state.train_backend != "ROCM": return 0
    frag_gb = 2.21 if act_bytes is None or int(act_bytes) < 4 else 1.25
    return int(max(0.0, frag_gb - config.ALLOCATOR_RESERVE_GB) * 1024 ** 3)

def estimate_vram_bytes(bs, sl, u8, act_bytes=None):
    """``act_bytes``: the task's precision (4 = fp32, 2 = bf16 autocast). ``None`` = not known yet
    (the advertised batch size, the doctor), so the larger of the two estimates."""
    if act_bytes is None: return max(estimate_vram_bytes(bs, sl, u8, 4), estimate_vram_bytes(bs, sl, u8, 2))
    per_block = _bytes_per_block_params(); head_params = config.VOCAB_SIZE * config.DIM
    head_bytes  = head_params * (4 + 4 + (2 if u8 else 8))
    blocks = config.N_LAYERS * per_block; opt_state_per_param = 2 if u8 else 8
    block_bytes = blocks * (4 + 4 + opt_state_per_param)
    act = config.N_LAYERS * bs * sl * config.DIM * 4 + bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4; loss = bs * config.LOSS_CHUNK * config.VOCAB_SIZE * 4
    workspace = int(config.ALLOCATOR_RESERVE_GB * 1024**3)
    return int(head_bytes + block_bytes + act + loss + workspace + _head_grad_transient_bytes(act_bytes)
               + _allocator_fragmentation_bytes(act_bytes))

def _checkpoint_extra_bytes(bs, sl):
    """Extra activation memory if checkpointing is disabled.

    Checkpointing retains one block input per layer plus one layer's transient
    working set. Without it every layer's working set stays live until backward.
    The loss term is not included: the loss head has its own switch (`use_loss_ckpt`).
    """
    per_layer = bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4
    return max(0, (config.N_LAYERS - 1) * per_layer)

def _can_disable_checkpoint(bs, sl, u8, budget_gb, margin=1.25, act_bytes=None):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8, act_bytes)
    return spare > margin * _checkpoint_extra_bytes(bs, sl)

def _initial_use_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8, act_bytes=None):
    """Activation checkpointing for a freshly built model.

    efa77ee made this VRAM-aware; the line that applied it was lost in merge a459833, so every
    model since has recomputed every block. Only a fully resident model is a candidate (all
    blocks and the head on the accelerator, engram table on the host, so nothing else is
    spending the same spare VRAM), and only when the conservative estimate leaves room for
    every layer's activations. If it is ever wrong, the first rung of `_train_step_safe`'s OOM
    ladder turns checkpointing back on and retries the same batch.
    """
    if is_cpu or int(gpu_layers) < config.N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_checkpoint(bs, sl, u8, device_state.memory_config["ram_gb"], act_bytes=act_bytes)
    except Exception: return True

def _loss_head_extra_bytes(bs, sl):
    """Conservative extra memory for skipping loss-head checkpointing.

    Without the fused head (`_fused_head_loss`), all `sl // loss_chunk` chunks' logits/log-softmax
    tensors stay live until `lo.backward()` (~`bs * sl * VOCAB_SIZE * 4` bytes worst case;
    measured +0.90 GB peak on M1 Max at bs=2, sl=2048).
    """
    return max(0, int(bs) * int(sl) * config.VOCAB_SIZE * 4)

def _can_disable_loss_checkpoint(bs, sl, u8, budget_gb, margin=1.25, act_bytes=None):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8, act_bytes)
    return spare > margin * _loss_head_extra_bytes(bs, sl)

def _initial_use_loss_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8, act_bytes=None):
    """Decoupled loss-head memory saving: True runs the fused head (`_fused_head_loss`, one
    chunk of logits live); False lets 24–32 GB unified-memory Macs and 16–24 GB fp32 cards
    keep every chunk's logits for a slightly faster head even when the 24 transformer
    blocks still need checkpointing.
    """
    if is_cpu or int(gpu_layers) < config.N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_loss_checkpoint(bs, sl, u8, device_state.memory_config["ram_gb"], act_bytes=act_bytes)
    except Exception: return True
