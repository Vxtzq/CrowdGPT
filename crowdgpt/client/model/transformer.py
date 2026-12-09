"""SotaGPT: token embedding, block runner with activation checkpointing, final LayerNorm, base-weight loading."""
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import param_layout, rotary, kernels, transformer_block, engram, compiling
from ..core import config
from ..device import device_state, optim_capability, memory_estimate, placement

log = logging.getLogger("client")


class SotaGPT(nn.Module):
    def __init__(self, bn, device, gpu_layers=None, bs=1, sl=config.MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False):
        super().__init__()
        self.main_device = device; self.accel_device = device; self.cpu_device  = torch.device('cpu'); self.backend_name = bn
        is_cpu = (device is None) or (device.type == 'cpu')
        if gpu_layers is None:
            u8 = u8_override if u8_override is not None else (
                optim_capability.has_bitsandbytes() and device is not None and device.type in ('cuda',))
            head_gpu, gpu_layers, self.loss_chunk_hint = placement._plan_placement(
                device, bn, placement._placement_budget_gb(), bs=bs, sl=sl,
                u8=u8, act_bytes=act_bytes_override, offload=optim_offload,
            )
        else:
            head_gpu = int(gpu_layers) >= config.N_LAYERS; self.loss_chunk_hint = config.LOSS_CHUNK
        self.gpu_layers = 0 if is_cpu else max(0, min(config.N_LAYERS, int(gpu_layers)))
        self.gpu_layer_set = set(range(self.gpu_layers))
        self.head_on_gpu = bool(head_gpu) and not is_cpu and not bool(force_head_cpu)
        self.optim_offload = bool(optim_offload) and not is_cpu   # read by _build_optimizers
        _u8 = u8_override if u8_override is not None else (
            optim_capability.has_bitsandbytes() and device is not None and device.type in ('cuda', 'rocm'))
        # Caching streamed parameter copies removes the duplicate H2D copy that
        # checkpoint recompute would otherwise repeat. It costs ~849 MB on the
        # default model, so only do it when the budget leaves real headroom.
        self.cache_streamed_params = False
        if not is_cpu and self.gpu_layers < config.N_LAYERS:
            try:
                spare = device_state.memory_config["ram_gb"] * 1024 ** 3 - memory_estimate.estimate_vram_bytes(bs, sl, _u8)
                self.cache_streamed_params = spare > 2.5 * 1024 ** 3
            except Exception:
                self.cache_streamed_params = False
        _eng_u8 = u8_override if u8_override is not None else optim_capability._optimizer_8bit_available(bn)
        self.engram_on_gpu = memory_estimate._engram_gpu_enabled(bn, device, bs, sl, _eng_u8) if config.ENGRAM_ACTIVE else False
        self.engram_device = device if self.engram_on_gpu else self.cpu_device
        self.use_ckpt = memory_estimate._initial_use_ckpt(is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8)
        self.use_loss_ckpt = False if not self.use_ckpt else memory_estimate._initial_use_loss_ckpt(is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8)
        if not self.use_ckpt:
            log.info(f"[VRAM] activation checkpointing off: the {device_state.memory_config['ram_gb']:.1f} GB budget leaves room "
                     f"for every layer's activations at bs {bs}, seq {sl}")
        elif not self.use_loss_ckpt:
            log.info(f"[VRAM] loss-head checkpointing off: the {device_state.memory_config['ram_gb']:.1f} GB budget leaves room "
                     f"for un-checkpointed loss head at bs {bs}, seq {sl} (blocks stay checkpointed)")
        self.wte = nn.Embedding(config.VOCAB_SIZE, config.DIM); self.engram = engram.EngramMemory(bn, device, table_device=self.engram_device)
        self.blocks = nn.ModuleList([transformer_block.Block() for _ in range(config.N_LAYERS)])
        self.ln_f = nn.LayerNorm(config.DIM); self.lm_head = nn.Linear(config.DIM, config.VOCAB_SIZE, bias=False)
        if config.MODEL_CONFIG["weightTying"]: self.wte.weight = self.lm_head.weight
        cm_main, sm_main = rotary.precompute_freqs(config.HEAD_DIM, config.MAX_SEQ_LEN, device)
        self.register_buffer("freqs_cos_main", cm_main); self.register_buffer("freqs_sin_main", sm_main)
        cm_cpu, sm_cpu = rotary.precompute_freqs(config.HEAD_DIM, config.MAX_SEQ_LEN, self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu); self.register_buffer("freqs_sin_cpu", sm_cpu)
        for i, block in enumerate(self.blocks): block.to(device if i in self.gpu_layer_set else self.cpu_device)
        self._place_head(); self.engram.table.to(self.engram_device)

    def _place_head(self):
        head_dev = self.main_device if self.head_on_gpu else self.cpu_device
        self.wte.to(head_dev); self.lm_head.to(head_dev); self.ln_f.to(self.main_device)

    def set_gpu_layers(self, n):
        n = max(0, min(config.N_LAYERS, int(n)))
        if self.main_device.type == 'cpu': n = 0
        self.gpu_layers = n; self.gpu_layer_set = set(range(n))
        if n < config.N_LAYERS: self.head_on_gpu = False
        for i, blk in enumerate(self.blocks): blk.to(self.main_device if i < n else self.cpu_device)
        self._place_head(); self._refresh_compiled_blocks()

    def _refresh_compiled_blocks(self, keep=None):
        """Blocks that left the resident set go back to eager (they are streamed now)."""
        comp = getattr(self, "_compiled_blocks", None)
        if not comp: return
        keep = set(compiling._resident_block_ids(self)) if keep is None else set(keep)
        for i in sorted(comp - keep):
            compiling._set_block_compiled(self.blocks[i], False); comp.discard(i)

    def force_head_cpu(self): self.head_on_gpu = False; self._place_head()

    def to_cpu_only(self):
        self.gpu_layers = 0; self.gpu_layer_set = set(); self.head_on_gpu = False; self.main_device = self.cpu_device
        self._refresh_compiled_blocks(keep=())   # a CPU fallback runs eager: no C++ toolchain assumed
        for blk in self.blocks: blk.to(self.cpu_device)
        self.engram_on_gpu = False; self.engram_device = self.cpu_device; self.engram.table_device = self.cpu_device
        self._place_head(); self.engram.table.to(self.cpu_device); self.engram.device = self.cpu_device

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        if w.device != self.main_device: return w.to(self.main_device, dtype=dtype) if dtype is not None else w.to(self.main_device)
        if dtype is not None and w.dtype != dtype: return w.to(dtype)
        return w

    def embed(self, idx, head_w=None):
        """Token (+ engram) embedding. Split out so a paradigm can run the trunk in pieces."""
        dev = self.main_device; wdev = self.wte.weight.device
        # Only reuse the on-device head copy when it carries the weight's own dtype.
        # In a bf16 cohort head_w is a bf16 cast of the tied weight, so embedding
        # from it rounds the ids and sends the embedding gradient back through a
        # bf16 cast, while a GPU-head peer embeds from the fp32 wte.weight. That
        # made pre-degraded (CPU-head) clients look like cross-check outliers.
        if (head_w is not None and not self.head_on_gpu and head_w.device == dev
                and head_w.dtype == self.wte.weight.dtype):
            x = F.embedding(idx.to(dev), head_w)
            if x.dtype != torch.float32: x = x.float()
        else:
            sparse_input = (kernels._MX250_ATTN_DEVICE is not None and dev == kernels._MX250_ATTN_DEVICE
                            and wdev.type == "cpu" and head_w is self.wte.weight)
            x = F.embedding(idx.to(wdev), self.wte.weight, sparse=sparse_input)
            if x.device != dev: x = x.to(dev)
        if config.ENGRAM_ACTIVE:
            eng = self.engram(idx)
            if eng.dtype != x.dtype: eng = eng.to(x.dtype)
            x = x + eng
        return x

    def run_blocks(self, x, start=0, stop=None, use_chunked=True, use_ckpt=True, stream_dtype=None):
        """Blocks ``[start, stop)``. The SOLO/MOSAIC paradigms train a slice at a time."""
        dev = self.main_device
        stop = len(self.blocks) if stop is None else min(int(stop), len(self.blocks))
        if dev.type == 'cpu': cos, sin = self.freqs_cos_cpu, self.freqs_sin_cpu
        else: cos, sin = self.freqs_cos_main, self.freqs_sin_main
        for i in range(max(0, int(start)), stop):
            block = self.blocks[i]
            if dev.type == 'cpu' or i in self.gpu_layer_set:
                if use_ckpt: x = checkpoint(block, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
                else: x = block(x, cos, sin, use_chunked)
            else:
                if getattr(self, 'cache_streamed_params', False):
                    params = transformer_block._streamed_block_params(block, dev, stream_dtype)
                    x = checkpoint(transformer_block._streamed_block_cached, block, params, dev, stream_dtype, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
                else:
                    x = checkpoint(transformer_block._streamed_block, block, dev, stream_dtype, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
        return x

    def forward_features(self, idx, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
        x = self.embed(idx, head_w=head_w)
        return self.ln_f(self.run_blocks(x, use_chunked=use_chunked, use_ckpt=use_ckpt, stream_dtype=stream_dtype))

    def forward(self, idx, use_chunked=True, use_ckpt=True): return F.linear(self.forward_features(idx, use_chunked, use_ckpt), self.head_weight())

    def load_base_weights(self, fw):
        ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw; o = 0
        lora = param_layout._lora_layers(self)
        for n, p in self.named_parameters():
            if param_layout._is_server_param(n, lora):
                s = 1
                for d in p.shape: s *= int(d)
                src = ft[o:o + s].view(p.shape)
                if p.device.type == 'privateuseone':
                    src = src.to(device='cpu', dtype=p.dtype).contiguous(); src = src.to(device=p.device)
                elif p.device.type != 'cpu':
                    src = src.to(device=p.device, dtype=p.dtype)
                # copy_ converts directly into an existing CPU parameter. A separate
                # FP32 conversion of the tied vocabulary weight costs ~889 MiB here.
                p.data.copy_(src); o += s
