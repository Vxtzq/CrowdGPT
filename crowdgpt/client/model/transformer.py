"""The model: SwiGLU blocks, engram memory, SotaGPT, block compilation and the server's flat parameter layout."""
import logging, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..core import config
from ..device import hardware, placement
from . import attention

log = logging.getLogger("client")


try:
    # Optional helper module (ReLoRA paradigm). The auto-updater only ships client.py and
    # client.html, so a missing training/paradigms/relora.py must never stop the stock client from starting.
    from ..training.paradigms.relora import LoRALinear as _LoRALinear
except Exception:
    class _LoRALinear(nn.Module):  # never instantiated: isinstance() is simply always False
        pass

class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(config.DIM, config.MLP_HIDDEN, bias=False); self.w2 = nn.Linear(config.DIM, config.MLP_HIDDEN, bias=False); self.w3 = nn.Linear(config.MLP_HIDDEN, config.DIM, bias=False)
    def forward(self, x): return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.DIM); self.attn = attention.GroupedQueryAttention()
        self.ln_2 = nn.LayerNorm(config.DIM); self.mlp = SwiGLU()
    def forward(self, x, cos, sin, use_chunked=True):
        x = x + self.attn(self.ln_1(x), cos, sin, use_chunked)
        return x + self.mlp(self.ln_2(x))

class EngramMemory(nn.Module):
    def __init__(self, bn, device, table_device=None):
        super().__init__()
        self.device = device
        self.table_device = torch.device(table_device or 'cpu')
        rows = config.ENG_NUM_BUCKETS if config.ENGRAM_ACTIVE else 1
        self.table = nn.Embedding(rows, config.DIM, sparse=True).to(self.table_device)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
    def forward(self, idx):
        if self.table.num_embeddings <= 1:
            return torch.zeros(idx.shape[0], idx.shape[1], config.DIM, device=self.device, dtype=torch.float32)
        idx_dev = idx.detach().to(self.table.weight.device)
        px = torch.cat([torch.zeros_like(idx_dev[:, :1]), idx_dev[:, :-1]], dim=1)
        hi = (px * 1000003 + idx_dev) % config.ENG_NUM_BUCKETS
        uq, inv = torch.unique(hi.reshape(-1), return_inverse=True)
        cr = self.table(uq)
        out = cr[inv].view(idx.shape[0], idx.shape[1], config.DIM)
        return out.to(self.device)

def _streamed_block_params(block, dev, dtype):
    if dtype is not None:
        return {n: (p.to(dev, dtype=dtype) if p.dim() > 1 else p.to(dev)) for n, p in block.named_parameters()}
    return {n: p.to(dev) for n, p in block.named_parameters()}

def _streamed_block(block, dev, dtype, x, cos, sin, use_chunked):
    params = _streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))

def _streamed_block_cached(block, params, dev, dtype, x, cos, sin, use_chunked):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))

# ---------------------------------------------------------------------------
# Default-on torch.compile of the resident transformer blocks.
#
# Resident blocks on the training device are compiled automatically on supported
# backends (CUDA/ROCm/MPS/CPU); DirectML and older PyTorch fall back to eager.
# Streamed blocks (weights copied in from RAM per step) stay eager: functional_call
# swaps their parameters each call, which a compiled graph would have to re-guard.
# The head, loss and engram are not compiled. CROWDGPT_COMPILE_BACKEND picks the
# backend (default inductor; aot_eager checks the plumbing without generating
# kernels). nn.Module.compile keeps parameter names, so checkpoints and delta
# layout are unchanged.
# ---------------------------------------------------------------------------

_COMPILE_RUNTIME_OK = None   # None = untested, True = compiled ok, False = eager fallback

def _compile_requested(device=None):
    """Block compilation is always on, on every supported device (no opt-in flag).

    Measured +17% tokens/s on an M1 Max (bs 2, seq 2048, MPS, inductor). A failure
    at the warm-up leaves the blocks eager, so a device that cannot compile still
    trains.
    """
    return True

def _predict_compiled(device=None):
    """Whether this client is expected to run compiled blocks (for X-Client-Compiled)."""
    dev = hardware.train_device if device is None else device
    if _COMPILE_RUNTIME_OK is False:
        return False
    if not _compile_requested(dev):
        return False
    if dev is not None and hardware._is_directml_device(dev):
        return False
    nn_mod = getattr(nn, "Module", None)
    if nn_mod is None or not hasattr(nn_mod, "compile"):
        return False
    return True

def _compile_backend():
    return (os.environ.get("CROWDGPT_COMPILE_BACKEND") or "inductor").strip()

def _set_block_compiled(block, on, backend="inductor"):
    if on: block.compile(backend=backend, dynamic=False)
    else: block._compiled_call_impl = None

def _resident_block_ids(model):
    if model.main_device is None or model.main_device.type == "cpu": return list(range(len(model.blocks)))
    return sorted(i for i in model.gpu_layer_set if i < len(model.blocks))

def _apply_block_compile(model, bs, sl, autocast=(False, None), emit=None):
    """Compile the resident blocks and warm one up so a failure shows now, not mid-round.

    Returns True when the blocks run compiled. Any failure leaves them eager.
    """
    global _COMPILE_RUNTIME_OK
    say = (lambda m: emit('log', m)) if emit else log.info
    model._compiled_blocks = set(); model._compile_status = "off"
    dev = model.main_device if model.main_device is not None else torch.device("cpu")
    if not _compile_requested(dev):
        _COMPILE_RUNTIME_OK = False; return False
    if hardware._is_directml_device(dev):
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "unsupported (DirectML)"; say("⚙️ torch.compile skipped: DirectML is not supported"); return False
    if not hasattr(nn.Module, "compile"):
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "unsupported (torch too old)"; say(f"⚙️ torch.compile skipped: torch {torch.__version__} has no nn.Module.compile"); return False
    ids = _resident_block_ids(model)
    if not ids:
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "no resident blocks"; say("⚙️ torch.compile skipped: every block is streamed from RAM"); return False
    backend = _compile_backend()
    try:
        for i in ids: _set_block_compiled(model.blocks[i], True, backend)
        model._compiled_blocks = set(ids)
        t0 = time.perf_counter()
        _warm_compiled_block(model, ids[0], bs, sl, autocast)
        _COMPILE_RUNTIME_OK = True
        model._compile_status = f"on ({backend})"
        say(f"⚙️ torch.compile ({backend}): {len(ids)}/{len(model.blocks)} blocks compiled, "
            f"first compile took {time.perf_counter() - t0:.1f} s")
        return True
    except Exception as exc:
        if hardware._is_oom(exc):
            hardware._clear_accel_cache(dev)
            _COMPILE_RUNTIME_OK = True
            model._compile_status = f"on ({backend}, warm-up skipped)"
            say(f"⚙️ torch.compile ({backend}): warm-up ran out of memory; compiling on the first step instead")
            return True
        for i in ids: _set_block_compiled(model.blocks[i], False)
        _COMPILE_RUNTIME_OK = False
        model._compiled_blocks = set(); model._compile_status = f"failed ({type(exc).__name__})"
        say(f"⚠️ torch.compile ({backend}) failed, running eager: {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}")
        return False

def _warm_compiled_block(model, i, bs, sl, autocast):
    """One forward+backward through block ``i`` without touching any .grad."""
    block = model.blocks[i]; dev = model.main_device
    if dev.type == 'cpu': cos, sin = model.freqs_cos_cpu, model.freqs_sin_cpu
    else: cos, sin = model.freqs_cos_main, model.freqs_sin_main
    g = torch.Generator().manual_seed(1234)    # leave the global RNG (cohort seeds) untouched
    x = torch.randn(int(bs), int(sl), config.DIM, generator=g).to(dev).requires_grad_(True)
    params = [p for p in block.parameters() if p.requires_grad]
    use_ac = bool(autocast and autocast[0] and autocast[1] is not None)
    if use_ac:
        with torch.autocast(device_type=dev.type, dtype=autocast[1]): out = block(x, cos, sin, True)
    else: out = block(x, cos, sin, True)
    torch.autograd.grad(out.float().sum(), [x] + params)
    attention._device_sync(dev)

class SotaGPT(nn.Module):
    def __init__(self, bn, device, gpu_layers=None, bs=1, sl=config.MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False):
        super().__init__()
        self.main_device = device; self.accel_device = device; self.cpu_device  = torch.device('cpu'); self.backend_name = bn
        is_cpu = (device is None) or (device.type == 'cpu')
        if gpu_layers is None:
            u8 = u8_override if u8_override is not None else (
                placement.has_bitsandbytes() and device is not None and device.type in ('cuda',))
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
            placement.has_bitsandbytes() and device is not None and device.type in ('cuda', 'rocm'))
        # Caching streamed parameter copies removes the duplicate H2D copy that
        # checkpoint recompute would otherwise repeat. It costs ~849 MB on the
        # default model, so only do it when the budget leaves real headroom.
        self.cache_streamed_params = False
        if not is_cpu and self.gpu_layers < config.N_LAYERS:
            try:
                spare = hardware.memory_config["ram_gb"] * 1024 ** 3 - placement.estimate_vram_bytes(bs, sl, _u8)
                self.cache_streamed_params = spare > 2.5 * 1024 ** 3
            except Exception:
                self.cache_streamed_params = False
        _eng_u8 = u8_override if u8_override is not None else placement._optimizer_8bit_available(bn)
        self.engram_on_gpu = placement._engram_gpu_enabled(bn, device, bs, sl, _eng_u8) if config.ENGRAM_ACTIVE else False
        self.engram_device = device if self.engram_on_gpu else self.cpu_device
        self.use_ckpt = placement._initial_use_ckpt(is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8)
        self.use_loss_ckpt = False if not self.use_ckpt else placement._initial_use_loss_ckpt(is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8)
        if not self.use_ckpt:
            log.info(f"[VRAM] activation checkpointing off: the {hardware.memory_config['ram_gb']:.1f} GB budget leaves room "
                     f"for every layer's activations at bs {bs}, seq {sl}")
        elif not self.use_loss_ckpt:
            log.info(f"[VRAM] loss-head checkpointing off: the {hardware.memory_config['ram_gb']:.1f} GB budget leaves room "
                     f"for un-checkpointed loss head at bs {bs}, seq {sl} (blocks stay checkpointed)")
        self.wte = nn.Embedding(config.VOCAB_SIZE, config.DIM); self.engram = EngramMemory(bn, device, table_device=self.engram_device)
        self.blocks = nn.ModuleList([Block() for _ in range(config.N_LAYERS)])
        self.ln_f = nn.LayerNorm(config.DIM); self.lm_head = nn.Linear(config.DIM, config.VOCAB_SIZE, bias=False)
        if config.MODEL_CONFIG["weightTying"]: self.wte.weight = self.lm_head.weight
        cm_main, sm_main = attention.precompute_freqs(config.HEAD_DIM, config.MAX_SEQ_LEN, device)
        self.register_buffer("freqs_cos_main", cm_main); self.register_buffer("freqs_sin_main", sm_main)
        cm_cpu, sm_cpu = attention.precompute_freqs(config.HEAD_DIM, config.MAX_SEQ_LEN, self.cpu_device)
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
        keep = set(_resident_block_ids(self)) if keep is None else set(keep)
        for i in sorted(comp - keep):
            _set_block_compiled(self.blocks[i], False); comp.discard(i)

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
            sparse_input = (attention._MX250_ATTN_DEVICE is not None and dev == attention._MX250_ATTN_DEVICE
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
                    params = _streamed_block_params(block, dev, stream_dtype)
                    x = checkpoint(_streamed_block_cached, block, params, dev, stream_dtype, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
                else:
                    x = checkpoint(_streamed_block, block, dev, stream_dtype, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
        return x

    def forward_features(self, idx, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
        x = self.embed(idx, head_w=head_w)
        return self.ln_f(self.run_blocks(x, use_chunked=use_chunked, use_ckpt=use_ckpt, stream_dtype=stream_dtype))

    def forward(self, idx, use_chunked=True, use_ckpt=True): return F.linear(self.forward_features(idx, use_chunked, use_ckpt), self.head_weight())

    def load_base_weights(self, fw):
        ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw; o = 0
        lora = _lora_layers(self)
        for n, p in self.named_parameters():
            if _is_server_param(n, lora):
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

# ---------------------------------------------------------------------------
# Upload layout
#
# The server merges one flat vector of exactly ``model_size`` values in
# base-model order, and it sends the same vector back for the next round. Two
# paradigms add client-side tensors -- ReLoRA's rank-r factors and the
# SOLO/MOSAIC local heads -- so walking ``named_parameters()`` blindly both
# shifts every offset after them and, for ReLoRA, renames the base weight to
# ``<module>.base.weight``. A real round under those paradigms therefore died in
# the writer with "The size of tensor a (256) must match the size of tensor b
# (192)" (relora) or "a (32) must match b (0)" (solo/mosaic): the tensors ran
# past the reference vector. The helpers below keep the wire format
# byte-identical to the stock model: local tensors are skipped, and a ReLoRA
# adapter is folded into the weight position it actually updates, so the server
# needs no new layout to merge another round.
_LOCAL_ONLY_PREFIXES = ('engram.', 'solo_heads.', 'mtp_projs.')

def _lora_layers(model):
    """Map dotted module path -> LoRALinear wrapper (empty when ReLoRA is off)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, _LoRALinear):
            out[name] = mod
    return out

def _is_server_param(name, lora_paths):
    """True when ``name`` occupies a slot in the server's flat vector."""
    if name.startswith(_LOCAL_ONLY_PREFIXES):
        return False
    parent, _, leaf = name.rpartition('.')
    return not (parent in lora_paths and leaf in ('A', 'B'))
