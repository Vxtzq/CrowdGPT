"""Runs a range of blocks, with activation checkpointing, streaming the ones that are not on the device."""

from torch.utils.checkpoint import checkpoint

from crowdgpt.client.core import profiler
from crowdgpt.client.model import transformer_block


def run_blocks(model, x, start=0, stop=None, use_chunked=True, use_ckpt=True, stream_dtype=None):
    """Blocks ``[start, stop)``. The SOLO/MOSAIC paradigms train a slice at a time."""
    dev = model.main_device
    stop = len(model.blocks) if stop is None else min(int(stop), len(model.blocks))
    if dev.type == "cpu":
        cos, sin = model.freqs_cos_cpu, model.freqs_sin_cpu
    else:
        cos, sin = model.freqs_cos_main, model.freqs_sin_main
    for i in range(max(0, int(start)), stop):
        block = model.blocks[i]
        on_device = dev.type == "cpu" or i in model.gpu_layer_set
        with profiler.section("forward.block.device" if on_device else "forward.block.ram"):
            if on_device:
                if use_ckpt:
                    x = checkpoint(block, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
                else:
                    x = block(x, cos, sin, use_chunked)
            elif getattr(model, "cache_streamed_params", False):
                params = transformer_block._streamed_block_params(block, dev, stream_dtype)
                x = checkpoint(
                    transformer_block._streamed_block_cached,
                    block,
                    params,
                    dev,
                    stream_dtype,
                    x,
                    cos,
                    sin,
                    use_chunked,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                x = checkpoint(
                    transformer_block._streamed_block,
                    block,
                    dev,
                    stream_dtype,
                    x,
                    cos,
                    sin,
                    use_chunked,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
    return x
