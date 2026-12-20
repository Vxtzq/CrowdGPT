"""Which parts of a model live on the device: moving blocks and the head between GPU and RAM."""

from crowdgpt.client.model import compiling
from crowdgpt.client.core import config


def _place_head(model):
    head_dev = model.main_device if model.head_on_gpu else model.cpu_device
    model.wte.to(head_dev)
    model.lm_head.to(head_dev)
    model.ln_f.to(model.main_device)


def set_gpu_layers(model, n):
    n = max(0, min(config.N_LAYERS, int(n)))
    if model.main_device.type == "cpu":
        n = 0
    model.gpu_layers = n
    model.gpu_layer_set = set(range(n))
    if n < config.N_LAYERS:
        model.head_on_gpu = False
    for i, blk in enumerate(model.blocks):
        blk.to(model.main_device if i < n else model.cpu_device)
    model._place_head()
    model._refresh_compiled_blocks()


def _refresh_compiled_blocks(model, keep=None):
    """Blocks that left the resident set go back to eager (they are streamed now)."""
    comp = getattr(model, "_compiled_blocks", None)
    if not comp:
        return
    keep = set(compiling._resident_block_ids(model)) if keep is None else set(keep)
    for i in sorted(comp - keep):
        compiling._set_block_compiled(model.blocks[i], False)
        comp.discard(i)


def force_head_cpu(model):
    model.head_on_gpu = False
    model._place_head()


def to_cpu_only(model):
    model.gpu_layers = 0
    model.gpu_layer_set = set()
    model.head_on_gpu = False
    model.main_device = model.cpu_device
    model._refresh_compiled_blocks(keep=())  # a CPU fallback runs eager: no C++ toolchain assumed
    for blk in model.blocks:
        blk.to(model.cpu_device)
    model.engram_on_gpu = False
    model.engram_device = model.cpu_device
    model.engram.table_device = model.cpu_device
    model._place_head()
    model.engram.table.to(model.cpu_device)
    model.engram.device = model.cpu_device
