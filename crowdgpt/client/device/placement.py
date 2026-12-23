"""Which blocks, and whether the head, go on the GPU within the memory budget."""

import os

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, memory_estimate


def _placement_budget_gb():
    return max(0.25, float(device_state.memory_config["ram_gb"]) - config.PLACEMENT_SAFETY_GB)


def _cohort_predegrade(cc_bs, bs_est):
    try:
        return bool(cc_bs and int(cc_bs) > int(bs_est))
    except (TypeError, ValueError):
        return False


def _placement_fixed_bytes(bs, sl, lc, cd):
    """GPU bytes every placement needs whatever stays resident: activations, two streamed blocks,
    the loss chunk's logits and the allocator reserve."""
    return (
        config.N_LAYERS * bs * sl * config.DIM * 4
        + bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4
        + memory_estimate._bytes_per_block_params() * cd * 2
        + bs * lc * config.VOCAB_SIZE * 4 * 3
        + int(config.ALLOCATOR_RESERVE_GB * 1024**3)
    )


def _min_round_vram_gb(bs=2, sl=config.MAX_SEQ_LEN, act_bytes=4):
    """The smallest GPU footprint a round can get down to: every block and the head streamed, loss
    chunk 32. The defaults are an fp32 pool at the usual cohort batch, since a pool can force fp32."""
    return (_placement_fixed_bytes(bs, sl, 32, act_bytes) + config.VOCAB_SIZE * config.DIM * act_bytes * 2) / 1024**3


def _plan_placement(
    device,
    backend_name,
    budget_gb,
    bs=1,
    sl=config.MAX_SEQ_LEN,
    u8=False,
    loss_chunk=config.LOSS_CHUNK,
    act_bytes=None,
    offload=False,
):
    if backend_name == "ROCM":
        try:
            rocm_chunk = max(64, min(512, int(os.environ.get("CROWDGPT_ROCM_LOSS_CHUNK", "128"))))
        except ValueError:
            rocm_chunk = 128
        loss_chunk = min(loss_chunk, rocm_chunk)
    if device is None or device.type == "cpu":
        return False, 0, loss_chunk
    GB = 1024**3
    cd = act_bytes if act_bytes is not None else (2 if device.type in ("cuda", "xpu") else 4)
    budget = int(max(0.0, budget_gb) * GB)
    per_block = memory_estimate._bytes_per_block_params()
    head_params = config.VOCAB_SIZE * config.DIM
    opt_b = 0 if offload else (2 if u8 else 8)  # offload: Adam state lives in host RAM

    def fixed_cost(lc):
        return _placement_fixed_bytes(bs, sl, lc, cd)

    blk_res = per_block * (4 + 4 + opt_b)
    head_res = head_params * (4 + 4 + opt_b)
    head_stream = head_params * cd * 2
    lc = loss_chunk
    while lc > 32 and budget - fixed_cost(lc) <= head_stream:
        lc //= 2
    fixed = fixed_cost(lc)
    remaining = budget - fixed
    head_gpu, n = False, 0
    if remaining > head_stream:
        n = int((remaining - head_stream) // blk_res)
        n = max(0, min(config.N_LAYERS, n))
        if n == config.N_LAYERS and remaining >= config.N_LAYERS * blk_res + head_res:
            head_gpu = True
        elif remaining >= head_res + blk_res:
            # Keeping the head on the GPU is cheaper than offloading it and
            # copying it back every step; stream the blocks that do not fit.
            n = max(0, min(config.N_LAYERS - 1, int((remaining - head_res) // blk_res)))
            head_gpu = True
    if backend_name == "DIRECTML":
        head_gpu, n = False, min(n, 2)
    return head_gpu, n, lc
