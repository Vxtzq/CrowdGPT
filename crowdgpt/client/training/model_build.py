"""Builds the model for a task: placement, base weights, optional objectives."""

from ..core import config
from ..device import accel
from ..model import kernel_select, compiling, transformer
from . import mtp_hook, paradigm_hook


def _build_model(bn, device, iw, ie, emit, bs=1, sl=config.MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False):
    # Before the weights land on the device, so the check has memory to spare. Cached per device.
    kernel_select._select_attention(device, sl, accel._pick_autocast(bn), emit)
    model = transformer.SotaGPT(bn, device, gpu_layers=None, bs=bs, sl=sl,
                    u8_override=u8_override, act_bytes_override=act_bytes_override,
                    force_head_cpu=force_head_cpu, optim_offload=optim_offload)
    model.engram.table.to(model.engram_device); model.load_base_weights(iw)
    if config.ENGRAM_ACTIVE and ie is not None: model.engram.table.weight.data.copy_(ie.view(model.engram.table.weight.shape))
    model.engram.table.to(model.engram_device)
    paradigm_hook._attach_paradigm(model, emit)
    mtp_hook._attach_mtp(model, emit)
    model.train()
    compiling._apply_block_compile(model, bs, sl, accel._pick_autocast(bn), emit)
    return model
