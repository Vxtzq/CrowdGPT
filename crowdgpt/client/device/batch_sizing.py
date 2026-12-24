"""The batch size the client declares for this device."""
import os

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, optim_capability, memory_estimate


def recommend_batch_size(sl=config.MAX_SEQ_LEN, force_mode=None, offload=False):
    """force_mode: None = native (8bit if available, else 32); "adamw8bit" = force 8bit (2 bytes/param);
    "adamw32" = force fp32 (8 bytes/param). Forcing matters because 8bit<->fp32 changes the VRAM
    estimate by ~6 bytes per param on the optimizer state, which can be the difference between
    fitting and OOMing at model build. offload=True drops the fp32 optimizer state from the GPU
    estimate (matching _plan_placement when optimizer offload keeps Adam state in host RAM)."""
    if force_mode == "adamw8bit":
        u8 = True
    elif force_mode == "adamw32":
        u8 = False
    else:
        u8 = optim_capability._optimizer_8bit_available(device_state.train_backend)
    budget_gb = float(device_state.memory_config["ram_gb"])
    rocm_cap = 0
    if device_state.train_backend == "ROCM":
        try:
            frac = float(os.environ.get("CROWDGPT_ROCM_VRAM_FRACTION", "0.85"))
            # On unified memory the budget already came from the UMA ceiling
            # (total RAM x CROWDGPT_UMA_VRAM_SHARE, 0.75 by default), so applying the
            # ROCm fraction on top charges the share twice: 0.75 x 0.85 = 0.64 of RAM.
            # Measured on a 30.5 GB Strix Halo: 21.9 GB budget became 18.6 GB, which
            # rejected batch 32 by 0.19 GB while the run peaked at 13.2 GB.
            if 0.5 <= frac <= 1.0 and not device_state.memory_config.get("unified"):
                budget_gb *= frac
        except (TypeError, ValueError): pass
        raw_cap = os.environ.get("CROWDGPT_ROCM_BATCH", "").strip()
        if raw_cap:
            try: rocm_cap = max(1, min(8, int(raw_cap)))
            except ValueError: rocm_cap = 0
    budget = int(budget_gb * 1024**3); best = 1
    opt_offload = bool(offload and not u8)
    for bs in config.ALLOWED_BATCH_SIZES:
        if memory_estimate.estimate_vram_bytes(bs, sl, u8, offload=opt_offload) <= budget: best = bs
        else: break
    if rocm_cap: best = min(best, rocm_cap)
    if device_state.train_backend == "CPU": best = min(best, 2)
    return best

def estimate_vram_bytes_v17(bs, sl=4096, u8=True, model_cfg=None, offload=False):
    """Conservative VRAM estimate for Crowd-v1.7 (6+8x2+6, 661M core, 65k vocab, 4096 ctx)."""
    cfg = model_cfg if isinstance(model_cfg, dict) else {}
    dim = int(cfg.get("dim", 1536))
    vocab = int(cfg.get("vocabSize", 65536))
    d_ff = int(cfg.get("mlpHidden", 4352))
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    n_loops = int(cfg.get("numLoops", 2))
    n_phys = n_entry + n_core + n_exit
    n_eff = int(cfg.get("effectiveLayers", n_entry + n_core * n_loops + n_exit))
    ce_chunk = max(32, int(cfg.get("chunkedCeTokens", 1024)))
    # Core weights + gradients + optimizer state (~661M params at default 6+8x2+6, d_ff=4352)
    head_params = vocab * dim * (1 if cfg.get("weightTying", True) else 2)
    per_block = dim * d_ff * 3 + dim * dim * 4
    eng_buckets = max(0, int(cfg.get("engramBuckets", 683593) or 0))
    eng_dim = max(0, int(cfg.get("engramDim", 512) or 0)) if eng_buckets > 0 else 0
    mtp_params = (dim * dim * 2) if float(cfg.get("mtpWeight", 0.2) or 0.0) > 0.0 else 0
    extra_params = mtp_params + dim * eng_dim  # MTP head + Engram proj (~5.5M)
    total_core = head_params + n_phys * per_block + extra_params
    opt_b = 0 if offload else (2 if u8 else 8)
    param_bytes = total_core * (4 + 4 + opt_b)
    # Activations with checkpointing at sl=4096 (28 effective boundaries + 1 recomputed layer)
    act = n_eff * bs * sl * dim * 4 + bs * sl * (dim * 14 + d_ff * 3) * 4
    # Chunked CE keeps fp32 logits + log_softmax buffers live simultaneously (matches _v17_plan_placement)
    loss = min(bs * sl, ce_chunk) * vocab * 4 * 2
    workspace = int(config.ALLOCATOR_RESERVE_GB * 1024**3)
    return int(param_bytes + act + loss + workspace)

def recommend_batch_size_v17(sl=4096, force_mode=None, model_cfg=None, offload=False):
    """Batch size recommendation sized for Crowd-v1.7 (default 4096 context)."""
    if force_mode == "adamw8bit":
        u8 = True
    elif force_mode == "adamw32":
        u8 = False
    else:
        u8 = optim_capability._optimizer_8bit_available(device_state.train_backend)
    budget_gb = float(device_state.memory_config["ram_gb"])
    rocm_cap = 0
    if device_state.train_backend == "ROCM":
        try:
            frac = float(os.environ.get("CROWDGPT_ROCM_VRAM_FRACTION", "0.85"))
            if 0.5 <= frac <= 1.0 and not device_state.memory_config.get("unified"):
                budget_gb *= frac
        except (TypeError, ValueError): pass
        raw_cap = os.environ.get("CROWDGPT_ROCM_BATCH", "").strip()
        if raw_cap:
            try: rocm_cap = max(1, min(8, int(raw_cap)))
            except ValueError: rocm_cap = 0
    budget = int(budget_gb * 1024**3); best = 1
    opt_offload = bool(offload and not u8)
    for bs in config.ALLOWED_BATCH_SIZES:
        if estimate_vram_bytes_v17(bs, sl, u8, model_cfg=model_cfg, offload=opt_offload) <= budget: best = bs
        else: break
    if rocm_cap: best = min(best, rocm_cap)
    if device_state.train_backend == "CPU": best = min(best, 2)
    return best

# Batch-size state shared between the sizing call, the OOM ladder and the
# request headers. An OOM downscale is legitimate on a small card, but the
# server keys a peer's identity off the batch size it declared, so a silent
# halving used to look like a different machine and the delta got flagged as a
# cross-check outlier. Declared is what we sized for; downscales count the
# reductions, so the coordinator can tell "small card" from "claiming to be big".
_BS_STATE = {"declared": 0, "declared_v17": 0, "downscales": 0}
