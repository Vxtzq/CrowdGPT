"""The X-Client-* headers that describe this machine to the coordinator."""
import os
import torch

from crowdgpt.client.core import launcher, device_id, config, throughput, envvars
from crowdgpt.client.transfer import delta_codec, spk3
from crowdgpt.client.device import device_state, accel, gpu_pin, hardware, optim_capability, batch_sizing
from crowdgpt.client.model import compiling, crowd_v17, registry

_LAST_AUTOCAST = None   # "bf16"/"fp32" as last reported to the coordinator, once a backend is set up


def _protocol_headers():
    """Protocol/capability headers shared between /fl/round_status and /fl/task."""
    return {
        "X-Client-SPK3": spk3.TAG if delta_codec.SPARSE_CONTAINER == "sk2" and not os.getenv("CROWDGPT_DELTA_CODEC") else "",
        "X-Client-Engram-Codec": delta_codec.ENGRAM_CODEC_CAPABILITY,
        "X-Client-Model-Versions": ",".join(registry.supported_model_versions()),
        "X-Client-Capabilities": ",".join(registry.client_capabilities()),
        "X-Client-DeltaNet-Kernel": crowd_v17._detect_deltanet_kernel(),
    }


def _hardware_headers(force_mode=None):
    try: bs = batch_sizing.recommend_batch_size(config.MAX_SEQ_LEN, force_mode=force_mode)
    except Exception: bs = 1
    gpu = hardware._accel_name()
    try:
        _ua, _ad = accel._pick_autocast(device_state.train_backend); autocast_str = "bf16" if _ua else "fp32"
    except Exception: autocast_str = "fp32"
    native, can_fp32, can_8bit = optim_capability._detect_optim_capability()
    if gpu_pin._multi_gpu_heterogeneous():
        autocast_str = "fp32"
    try:
        bs_v17 = batch_sizing.recommend_batch_size_v17(
            4096, force_mode=force_mode, act_bytes=(2 if autocast_str == "bf16" else 4)
        )
    except Exception: bs_v17 = 1
    global _LAST_AUTOCAST
    if device_state.train_backend: _LAST_AUTOCAST = autocast_str   # shown in the overview's GPU box

    # NEW in v2.5: report CUDA compute capability so the coordinator can pool
    # same-arch GPUs together in bf16 and fall back to fp32 only for mixed pools.
    # Only populated for CUDA — ROCm/XPU/MPS/DirectML/CPU leave this empty so the
    # server's name-based inference produces consistent values across old and new
    # clients (all ROCm clients resolve to "gfx_unknown", etc.).
    _cc = ""
    if device_state.train_backend == "CUDA" and torch.cuda.is_available():
        try:
            _dev_idx = device_state.train_device.index if (device_state.train_device is not None and device_state.train_device.index is not None) else 0
            _cap = torch.cuda.get_device_capability(_dev_idx)
            _cc = f"sm_{_cap[0]}{_cap[1]}"
        except Exception:
            _cc = ""

    headers = {
        "X-Client-Backend":   (device_state.train_backend or "UNKNOWN").upper(),
        "X-Client-Batch-Size": str(bs),
        "X-Client-Batch-Size-Declared": str(int(batch_sizing._BS_STATE["declared"] or bs)),
        "X-Client-Oom-Downscales": str(int(batch_sizing._BS_STATE["downscales"])),
        "X-Client-Vram-Gb":   f"{device_state.memory_config.get('ram_gb', 0.0):.2f}",
        "X-Client-Gpu-Name":  gpu,
        "X-Client-Autocast":  autocast_str,
        "X-Client-Optim":     native,
        "X-Client-Optim-Can-Fp32": "1" if can_fp32 else "0",
        "X-Client-Optim-Can-8bit": "1" if can_8bit else "0",
        "X-Client-Engram":    "1" if config.ENGRAM_ACTIVE else "0",
        "X-Client-Checkpoint-Diff": (
            "xor-zlib-v1" if config.USE_HF_WEIGHTS and os.getenv("CROWDGPT_CHECKPOINT_DIFF", "1") != "0" else ""),
        # Tells the coordinator this client can ship a sparse base block. A deployment that
        # requires sparse refuses clients that do not advertise it, at /fl/task time, rather
        # than after a 1.3 GB upload it would throw away.
        "X-Client-SPK3": spk3.TAG if delta_codec.SPARSE_CONTAINER == "sk2" and not os.getenv("CROWDGPT_DELTA_CODEC") else "",
        "X-Client-Delta-Codec": delta_codec.CODEC_CAPABILITY,
        "X-Client-Engram-Codec": delta_codec.ENGRAM_CODEC_CAPABILITY,
        # Tells the coordinator this client honors crossCheck.targetLr (so mixed rolling-upgrade
        # cohorts with older clients automatically stay on 1e-4 instead of failing cross-check).
        "X-Client-Target-Lr": "1",
        # Tells the coordinator this client honors crossCheck.targetWarmupSteps (linear warmup
        # across the first N optimizer steps of each cold-start pool).
        "X-Client-Target-Warmup": "1",
        "X-Client-Async-Peer": "1" if config.USE_HF_WEIGHTS and not envvars._paradigm_name() else "",
        # Tells the coordinator whether this client runs compiled blocks or eager fallback
        # (DirectML / unsupported torch / compile failure) so strict matchmaking groups like peers.
        "X-Client-Compiled": "1" if compiling._predict_compiled() else "0",
        "X-Client-Model-Versions": ",".join(registry.supported_model_versions()),
        "X-Client-Capabilities": ",".join(registry.client_capabilities()),
        "X-Client-DeltaNet-Kernel": crowd_v17._detect_deltanet_kernel(),
        "X-Client-Batch-Size-V17": str(bs_v17),
        "X-Client-Batch-Size-Declared-V17": str(int(batch_sizing._BS_STATE.get("declared_v17") or bs_v17)),
        "X-Client-Device":    device_id.DEVICE_ID,
        "X-Client-Compute-Cap": _cc,   # NEW
        "X-Client-Version":   launcher.CLIENT_VERSION,
    }
    # Measured on this device's own finished tasks; absent until the first one, so a fresh
    # install keeps today's memory-based sizing. Per-precision headers are sent alongside the
    # legacy header so coordinators can size bf16 and fp32 pools independently.
    by_prec = throughput._reported_tokens_per_sec_by_precision(throughput._throughput_key(gpu=gpu))
    tok_s = (by_prec.get("fp32") if autocast_str == "fp32"
             else (min(by_prec.values()) if by_prec else None))
    if tok_s: headers["X-Client-Tokens-Per-Sec"] = f"{tok_s:.0f}"
    if "bf16" in by_prec: headers["X-Client-Tokens-Per-Sec-Bf16"] = f"{by_prec['bf16']:.0f}"
    if "fp32" in by_prec: headers["X-Client-Tokens-Per-Sec-Fp32"] = f"{by_prec['fp32']:.0f}"
    return headers
