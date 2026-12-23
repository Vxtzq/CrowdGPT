"""SotaGPT: the model. Builds the layers and ties them together; each step it runs lives in its own module."""

import logging

import torch
import torch.nn.functional as F
from torch import nn

from crowdgpt.client.core import config, profiler
from crowdgpt.client.device import device_state, memory_estimate, optim_capability, placement
from crowdgpt.client.model import base_weights, block_runner, embedding, engram, residency, rotary, transformer_block

log = logging.getLogger("client")


class SotaGPT(nn.Module):
    def __init__(
        self,
        bn,
        device,
        gpu_layers=None,
        bs=1,
        sl=config.MAX_SEQ_LEN,
        u8_override=None,
        act_bytes_override=None,
        force_head_cpu=False,
        optim_offload=False,
    ):
        super().__init__()
        self.main_device = device
        self.accel_device = device
        self.cpu_device = torch.device("cpu")
        self.backend_name = bn
        is_cpu = (device is None) or (device.type == "cpu")
        if gpu_layers is None:
            u8 = (
                u8_override
                if u8_override is not None
                else (
                    optim_capability._optimizer_8bit_available(bn)
                    and device is not None
                    and device.type in ("cuda", "mps")
                )
            )
            head_gpu, gpu_layers, self.loss_chunk_hint = placement._plan_placement(
                device,
                bn,
                placement._placement_budget_gb(),
                bs=bs,
                sl=sl,
                u8=u8,
                act_bytes=act_bytes_override,
                offload=optim_offload,
            )
        else:
            head_gpu = int(gpu_layers) >= config.N_LAYERS
            self.loss_chunk_hint = config.LOSS_CHUNK
        self.gpu_layers = 0 if is_cpu else max(0, min(config.N_LAYERS, int(gpu_layers)))
        self.gpu_layer_set = set(range(self.gpu_layers))
        self.head_on_gpu = bool(head_gpu) and not is_cpu and not bool(force_head_cpu)
        self.optim_offload = bool(optim_offload) and not is_cpu  # read by _build_optimizers
        _u8 = (
            u8_override
            if u8_override is not None
            else (
                optim_capability._optimizer_8bit_available(bn)
                and device is not None
                and device.type in ("cuda", "rocm", "mps")
            )
        )
        # Caching streamed parameter copies removes the duplicate H2D copy that
        # checkpoint recompute would otherwise repeat. It costs ~849 MB on the
        # default model, so only do it when the budget leaves real headroom.
        self.cache_streamed_params = False
        if not is_cpu and self.gpu_layers < config.N_LAYERS:
            try:
                spare = device_state.memory_config["ram_gb"] * 1024**3 - memory_estimate.estimate_vram_bytes(
                    bs, sl, _u8
                )
                self.cache_streamed_params = spare > 2.5 * 1024**3
            except Exception:
                self.cache_streamed_params = False
        _eng_u8 = u8_override if u8_override is not None else optim_capability._optimizer_8bit_available(bn)
        self.engram_on_gpu = (
            memory_estimate._engram_gpu_enabled(bn, device, bs, sl, _eng_u8) if config.ENGRAM_ACTIVE else False
        )
        self.engram_device = device if self.engram_on_gpu else self.cpu_device
        self.use_ckpt = memory_estimate._initial_use_ckpt(
            is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8
        )
        self.use_loss_ckpt = (
            False
            if not self.use_ckpt
            else memory_estimate._initial_use_loss_ckpt(
                is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8
            )
        )
        if not self.use_ckpt:
            log.info(
                f"[VRAM] activation checkpointing off: the {device_state.memory_config['ram_gb']:.1f} GB budget leaves room "
                f"for every layer's activations at bs {bs}, seq {sl}"
            )
        elif not self.use_loss_ckpt:
            log.info(
                f"[VRAM] loss-head checkpointing off: the {device_state.memory_config['ram_gb']:.1f} GB budget leaves room "
                f"for un-checkpointed loss head at bs {bs}, seq {sl} (blocks stay checkpointed)"
            )
        self.wte = nn.Embedding(config.VOCAB_SIZE, config.DIM)
        self.engram = engram.EngramMemory(bn, device, table_device=self.engram_device)
        self.blocks = nn.ModuleList([transformer_block.Block() for _ in range(config.N_LAYERS)])
        self.ln_f = nn.LayerNorm(config.DIM)
        self.lm_head = nn.Linear(config.DIM, config.VOCAB_SIZE, bias=False)
        if config.MODEL_CONFIG["weightTying"]:
            self.wte.weight = self.lm_head.weight
        cm_main, sm_main = rotary.precompute_freqs(config.HEAD_DIM, config.MAX_SEQ_LEN, device)
        self.register_buffer("freqs_cos_main", cm_main)
        self.register_buffer("freqs_sin_main", sm_main)
        cm_cpu, sm_cpu = rotary.precompute_freqs(config.HEAD_DIM, config.MAX_SEQ_LEN, self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu)
        self.register_buffer("freqs_sin_cpu", sm_cpu)
        for i, block in enumerate(self.blocks):
            block.to(device if i in self.gpu_layer_set else self.cpu_device)
        self._place_head()
        self.engram.table.to(self.engram_device)

    def _place_head(self):
        return residency._place_head(self)

    def set_gpu_layers(self, n):
        return residency.set_gpu_layers(self, n)

    def _refresh_compiled_blocks(self, keep=None):
        return residency._refresh_compiled_blocks(self, keep)

    def force_head_cpu(self):
        return residency.force_head_cpu(self)

    def to_cpu_only(self):
        return residency.to_cpu_only(self)

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        if w.device != self.main_device:
            return w.to(self.main_device, dtype=dtype) if dtype is not None else w.to(self.main_device)
        if dtype is not None and w.dtype != dtype:
            return w.to(dtype)
        return w

    def embed(self, idx, head_w=None):
        return embedding.embed(self, idx, head_w)

    def run_blocks(self, x, start=0, stop=None, use_chunked=True, use_ckpt=True, stream_dtype=None):
        return block_runner.run_blocks(self, x, start, stop, use_chunked, use_ckpt, stream_dtype)

    def forward_features(self, idx, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
        with profiler.section("forward.embed"):
            x = self.embed(idx, head_w=head_w)
        return self.ln_f(self.run_blocks(x, use_chunked=use_chunked, use_ckpt=use_ckpt, stream_dtype=stream_dtype))

    def forward(self, idx, use_chunked=True, use_ckpt=True):
        return F.linear(self.forward_features(idx, use_chunked, use_ckpt), self.head_weight())

    def load_base_weights(self, fw):
        return base_weights.load_base_weights(self, fw)
