"""Dense weight delta: trained minus base in bf16, gzip container."""

import gzip
import os

import numpy as np
import torch

from crowdgpt.client.model import param_layout


def _bf16_from_bytes(buf, offset, nbytes):
    a = np.frombuffer(buf, dtype=np.int16, count=nbytes // 2, offset=offset).copy()
    return torch.from_numpy(a).view(torch.bfloat16)


def _write_base_delta_bf16(gz, model, iw_bf16, piece=16 * 1024 * 1024):
    o = 0
    lora = param_layout._lora_layers(model)
    for n, p in model.named_parameters():
        if not param_layout._is_server_param(n, lora):
            continue
        s = p.numel()
        flat = p.detach().reshape(-1)
        extra = None
        if n.endswith(".base.weight"):
            mod = lora.get(n[: -len(".base.weight")])
            if mod is not None:
                extra = mod.delta_weight().detach().reshape(-1).to("cpu", torch.float32)
        for i in range(0, s, piece):
            cur = flat[i : i + piece].to("cpu", torch.float32)
            if extra is not None:
                cur = cur + extra[i : i + cur.numel()]
            d = (cur - iw_bf16[o + i : o + i + cur.numel()].float()).to(torch.bfloat16)
            gz.write(memoryview(d.view(torch.int16).numpy()).cast("B"))
        flat = cur = d = None
        p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        o += s
    if o != iw_bf16.numel():
        raise RuntimeError(f"delta size mismatch: {o} vs {iw_bf16.numel()}")


def _write_delta_file(path, header_bytes, model, iw_bf16, engram_arrays, level=6, piece=64 * 1024 * 1024):
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=level) as gz:
        gz.write(header_bytes)
        _write_base_delta_bf16(gz, model, iw_bf16)
        for a in engram_arrays:
            mv = memoryview(np.ascontiguousarray(a)).cast("B")
            for i in range(0, len(mv), piece):
                gz.write(mv[i : i + piece])
    return os.path.getsize(path)
