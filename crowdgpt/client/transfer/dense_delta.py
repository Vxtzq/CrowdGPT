"""Dense weight delta (bf16), shared server-param delta iteration, and gzip delta container."""
import gzip, os
import numpy as np
import torch

from crowdgpt.client.model import param_layout

_DELTA_CHUNK = 4 * 1024 * 1024  # 4M float32 entries = 16 MB per streamed slice (multiple of SPK2_CHUNK)


def _bf16_from_bytes(buf, offset, nbytes):
    a = np.frombuffer(buf, dtype=np.int16, count=nbytes // 2, offset=offset).copy()
    return torch.from_numpy(a).view(torch.bfloat16)


def _iter_server_params(model, iw_bf16, *, free_params=False, error_prefix="delta"):
    """Yield ``(name, offset, param, lora_mod)`` for each server-visible parameter.

    Validates the total element count against ``iw_bf16.numel()`` before yielding so a
    layout mismatch fails loudly without freeing parameters or mutating encoder state.
    """
    lora = param_layout._lora_layers(model)
    params = []
    total_params = 0
    for name, param in model.named_parameters():
        if not param_layout._is_server_param(name, lora):
            continue
        mod = lora.get(name[:-len(".base.weight")]) if name.endswith(".base.weight") else None
        params.append((name, param, mod))
        total_params += int(param.numel())
    expected = int(iw_bf16.numel())
    if total_params != expected:
        raise RuntimeError(f"{error_prefix} size mismatch: {total_params} vs {expected}")
    offset = 0
    for name, param, mod in params:
        size = int(param.numel())
        yield name, offset, param, mod
        if free_params:
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        offset += size


def _lora_delta_cpu(lora_mod):
    with torch.no_grad():
        return lora_mod.delta_weight().detach().reshape(-1).to("cpu", torch.float32)


def _iter_param_delta_slices(param, iw_bf16, offset, lora_mod=None, *, chunk=_DELTA_CHUNK):
    """Yield bounded float32 CPU delta slices ``(param [+ lora]) - iw_bf16`` for one parameter."""
    flat = param.detach().reshape(-1)
    size = int(flat.numel())
    extra = _lora_delta_cpu(lora_mod) if lora_mod is not None else None
    for pos in range(0, size, chunk):
        end = min(size, pos + chunk)
        cur = flat[pos:end].to("cpu", torch.float32, copy=True)
        if extra is not None:
            cur.add_(extra[pos:end])
        cur.sub_(iw_bf16[offset + pos:offset + end].float())
        yield cur


def _param_delta_fp32(param, iw_bf16, offset, lora_mod=None, *, chunk=_DELTA_CHUNK):
    """Materialise one full parameter delta on CPU float32 with chunked ``iw_bf16`` subtraction."""
    flat = param.detach().reshape(-1)
    size = int(flat.numel())
    cur = flat.to("cpu", torch.float32, copy=True)
    if lora_mod is not None:
        cur.add_(_lora_delta_cpu(lora_mod))
    for pos in range(0, size, chunk):
        end = min(size, pos + chunk)
        cur[pos:end].sub_(iw_bf16[offset + pos:offset + end].float())
    return cur


def _write_base_delta_bf16(gz, model, iw_bf16, piece=_DELTA_CHUNK):
    for _, offset, param, mod in _iter_server_params(model, iw_bf16, free_params=True):
        for delta in _iter_param_delta_slices(param, iw_bf16, offset, mod, chunk=piece):
            d = delta.to(torch.bfloat16)
            gz.write(memoryview(d.view(torch.int16).numpy()).cast("B"))


def _write_gzip_delta(path, header_bytes, base, engram_arrays, level=6, piece=64 * 1024 * 1024):
    """Write ``header_bytes``, ``base`` (bytes/buffer or writer callable), and chunked engram arrays to gzip."""
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=level) as gz:
        gz.write(header_bytes)
        if callable(base):
            base(gz)
        else:
            mv = memoryview(base).cast("B")
            for i in range(0, len(mv), piece):
                gz.write(mv[i:i + piece])
        for a in engram_arrays:
            arr = np.ascontiguousarray(a)
            if arr.size == 0:
                continue
            mv = memoryview(arr).cast("B")
            for i in range(0, len(mv), piece):
                gz.write(mv[i:i + piece])
    return os.path.getsize(path)


def _write_delta_file(path, header_bytes, model, iw_bf16, engram_arrays, level=6, piece=64 * 1024 * 1024):
    return _write_gzip_delta(
        path, header_bytes, lambda gz: _write_base_delta_bf16(gz, model, iw_bf16),
        engram_arrays, level=level, piece=piece,
    )
