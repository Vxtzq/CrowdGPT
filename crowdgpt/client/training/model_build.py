"""Builds the model for a task: placement, base weights, optional objectives."""

from crowdgpt.client.core import config, errors
from crowdgpt.client.device import device_state, accel, batch_sizing
from crowdgpt.client.model import kernel_select, compiling, transformer, crowd_v17, registry
from crowdgpt.client.training import mtp_hook, paradigm_hook


def _build_model(bn, device, iw, ie, emit, bs=1, sl=config.MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False,
                 autocast=None, model_cfg=None, deltanet_kernel=None, allow_bf16_saved_acts=True,
                 model_version=None):
    # autocast: what the round trains with (None = this backend's native choice). The compile
    # warm-up must use it: a cohort that forces fp32 would otherwise warm up a bf16 graph.
    # Before the weights land on the device, so the check has memory to spare. Cached per device.
    try:
        spec = registry.resolve_model_spec(model_version=model_version, model_cfg=model_cfg)
    except registry.UnsupportedModelError as exc:
        raise errors.CohortAbort(str(exc)) from exc
    is_v17 = spec.is_v17_family or crowd_v17._is_v17_model_cfg(model_cfg)
    has_custom_attn = isinstance(model_cfg, dict) and all(k in model_cfg for k in ("nHeads", "nKvHeads", "headDim"))
    kernel_select._select_attention(device, sl, accel._pick_autocast(bn) if autocast is None else autocast, emit,
                                    shape=crowd_v17._v17_attn_shape(model_cfg) if (is_v17 or has_custom_attn) else None)
    if spec.build_model is not None:
        model = spec.build_model(
            bn, device, model_cfg=model_cfg, gpu_layers=None, bs=bs, sl=sl,
            u8_override=u8_override, act_bytes_override=act_bytes_override,
            force_head_cpu=force_head_cpu, optim_offload=optim_offload,
            deltanet_kernel=deltanet_kernel, allow_bf16_saved_acts=allow_bf16_saved_acts,
        )
    elif spec.is_v17_family:
        model = crowd_v17.CrowdV17(bn, device, model_cfg=model_cfg, gpu_layers=None, bs=bs, sl=sl,
                                   u8_override=u8_override, act_bytes_override=act_bytes_override,
                                   force_head_cpu=force_head_cpu, optim_offload=optim_offload,
                                   deltanet_kernel=deltanet_kernel,
                                   allow_bf16_saved_acts=allow_bf16_saved_acts)
    else:
        model = transformer.SotaGPT(bn, device, gpu_layers=None, bs=bs, sl=sl,
                        u8_override=u8_override, act_bytes_override=act_bytes_override,
                        force_head_cpu=force_head_cpu, optim_offload=optim_offload)
    if not getattr(model, "model_version", None):
        model.model_version = spec.version
    if getattr(model, "engram", None) is not None:
        model.engram.table.to(model.engram_device)
    model.load_base_weights(iw)
    if config.ENGRAM_ACTIVE and ie is not None and getattr(model, "engram", None) is not None:
        model.engram.table.weight.data.copy_(ie.view(model.engram.table.weight.shape))
        model.engram.table.to(model.engram_device)
    if not (getattr(model, "_is_crowd_v17", False) or spec.is_v17_family):
        paradigm_hook._attach_paradigm(model, emit)
        mtp_hook._attach_mtp(model, emit)
    model.train()
    if getattr(model, "serial_cohort_rows", False) is True:
        emit("log", f"[CrowdV17] Low VRAM: processing batch {bs} one {sl}-token row at a time "
                    f"(loss chunk {model.loss_chunk_hint}).")
        bs = 1  # Warm up the shape actually used by training.
    compiling._apply_block_compile(model, bs, sl, accel._pick_autocast(bn) if autocast is None else autocast, emit)
    return model


def build_with_oom_retry(iw, ie, emit, bs, sl, u8_override, act_bytes_override, predegrade, offload, cohort_mode, cc_bs, autocast=None,
                         model_cfg=None, deltanet_kernel=None, allow_bf16_saved_acts=True,
                         fallback_predegrade=None, model_version=None):
    """Build the model, halving the batch size on out-of-memory unless the pool fixes it.

    Returns (model, batch size). The model is None when the round has to be skipped.
    """
    model = None
    while bs >= 1:
        try:
            accel._clear_accel_cache(device_state.train_device)
            model = _build_model(
                device_state.train_backend, device_state.train_device, iw, ie, emit, bs=bs, sl=sl,
                u8_override=u8_override, act_bytes_override=act_bytes_override,
                force_head_cpu=predegrade, optim_offload=offload, autocast=autocast,
                model_cfg=model_cfg, deltanet_kernel=deltanet_kernel,
                allow_bf16_saved_acts=allow_bf16_saved_acts,
                model_version=model_version,
            )
            break
        except RuntimeError as e:
            if not accel._is_oom(e): raise
            if model: del model; model = None
            accel._clear_accel_cache(device_state.train_device)
            if offload:
                offload = False
                if fallback_predegrade is not None:
                    predegrade = bool(fallback_predegrade)
                emit('log', "[OFFLOAD] model build OOM; retrying with the standard placement")
                continue
            if bs == 1 or (cohort_mode and cc_bs and bs <= int(cc_bs)):
                emit('log', f"Model build OOM at bs={bs}; skipping this round (try a lower --vram-gb)"); break
            batch_sizing._BS_STATE["downscales"] += 1
            bs = max(1, bs // 2); emit('log', f"Model build OOM → bs={bs}")
    if model is None:
        if cohort_mode:
            raise errors.CohortMemoryAbort(f"Insufficient memory to build the model at cohort batch size {bs}.")
        return None, bs
    if cohort_mode and cc_bs and bs < int(cc_bs):
        raise errors.CohortMemoryAbort(f"Insufficient memory for the required cohort batch size {cc_bs}.")
    return model, bs
