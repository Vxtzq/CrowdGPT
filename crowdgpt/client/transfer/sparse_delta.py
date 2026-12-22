"""Sparse weight delta containers (sk1 / sk2) with error feedback between rounds."""
import gzip, logging, os
import numpy as np
import torch

from crowdgpt.client.model import param_layout

log = logging.getLogger("client")


# Sparse-delta state, kept for the life of the process: the error-feedback
# residual is only correct if it survives between rounds (that is the whole point).
_SPARSE = {"feedback": None, "cfg": None, "key": ("unset",), "residual": None}


def _spk2_residual(total):
    """Flat fp16 error-feedback buffer, allocated once and kept for the process.

    fp16 rather than bf16: the residual holds small numbers (a fraction of one round's
    delta) and fp16 has three more mantissa bits exactly where they are needed, at the same
    2 bytes. It is flat, not a per-parameter dict, because the chunk-wise codec rewrites
    arbitrary 4096-position windows of the flat vector — windows that straddle parameters,
    which a name-keyed dict cannot address.
    """
    r = _SPARSE.get("residual")
    if r is None or r.size != total:
        _SPARSE["residual"] = r = np.zeros(int(total), dtype=np.float16)
        print(f"🔻 Sparse error feedback: {r.size * 2 / 1024 ** 3:.2f} GB fp16 residual")
    return r


def _sparse_reset_feedback():
    """Drop the residual at the start of every task.

    Each task starts from a fresh server base and a fresh chunk, so the unsent part of the
    previous task's delta is relative to another base and unrelated data. Carrying it into
    this task adds a stale, client-specific vector to every upload: two honest members on
    the same seed and chunk then ship decorrelated deltas, which is exactly the duo-gate
    false flag (same tokens, same steps, cos ~0.07). The codec encodes a task once, so
    there is no second round in which the residual could legitimately correct anything.
    """
    r = _SPARSE.get("residual")
    if r is not None: r.fill(0)
    try:
        from crowdgpt.client.transfer import sparse as crowd_sparse
        _SPARSE["feedback"] = crowd_sparse.ErrorFeedback()
    except Exception:
        _SPARSE["feedback"] = None


def _sparse_config(frac=None):
    """Resolve the sparse codec; ``None`` means "do not use it".

    ``frac`` is the sparsity the coordinator asked for.  ``None`` means "no fraction specified":
    if the operator set CROWDGPT_DELTA_CODEC the env decides, otherwise the library default
    applies — *not* "no sparse", which would make a client silently ship dense and be refused.
    """
    key = None if frac is None else round(float(frac), 6)
    if _SPARSE["cfg"] is not None and _SPARSE["key"] == (key,):
        return _SPARSE["cfg"]
    try:
        from crowdgpt.client.transfer import sparse as crowd_sparse
    except ImportError:
        # An install that predates the module: say it once, plainly, instead of a traceback in the
        # middle of a submit. Returning None makes the caller fall back to a dense delta, which the
        # coordinator will refuse with 426 and a reason — visible, not fatal.
        if not _SPARSE.get("_reported"):
            _SPARSE["_reported"] = True
            log.error("crowdgpt/client/transfer/sparse.py is missing: this install cannot produce "
                      "sparse deltas. Run the updater, or copy crowdgpt/client/transfer/sparse.py from the repository.")
        return None
    if key is not None:
        try: cfg = crowd_sparse.SparseConfig(frac=key, error_feedback=True)
        except (TypeError, ValueError): cfg = crowd_sparse.SparseConfig()
    elif os.environ.get("CROWDGPT_DELTA_CODEC"):
        cfg = crowd_sparse.config_from_env()
    else:
        cfg = crowd_sparse.SparseConfig()
    if cfg is not None:
        if _SPARSE["feedback"] is None:
            _SPARSE["feedback"] = crowd_sparse.ErrorFeedback()
        print(f"🔻 Sparse deltas: top {cfg.frac:.2%} of coordinates, "
              f"error feedback {'on' if cfg.error_feedback else 'off'}"
              f"{' (set by the server)' if key is not None else ''}")
    _SPARSE["cfg"] = cfg; _SPARSE["key"] = (key,)
    return cfg


def _sparse_base_block(model, iw_bf16, cfg, feedback):
    """Encode the server-visible delta as top-|value| entries (see `transfer.sparse`).

    Returns ``(block_bytes, stats)``. Every entry carries a **global** index into
    the flat server vector so the server can `index_add_` straight into the weights
    it already holds: it never builds a dense 1.3 GB delta on the receive side.
    With ``cfg.error_feedback`` the dropped mass goes back into ``feedback`` and is
    added to this tensor's next delta, which is what keeps the codec unbiased instead
    of merely small.
    """
    from crowdgpt.client.transfer import sparse as crowd_sparse
    lora = param_layout._lora_layers(model)
    o = 0; pairs = []
    total_abs = sent_abs = 0.0; coords = 0; emitted = 0
    for n, p in model.named_parameters():
        if not param_layout._is_server_param(n, lora): continue
        s = p.numel(); flat = p.detach().reshape(-1)
        cur = flat.to('cpu', torch.float32)
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None:
                cur = cur + mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        d = cur - iw_bf16[o:o + s].float()
        if cfg.error_feedback: d = feedback.correct(n, d)
        idx, val = crowd_sparse.select(d, cfg)
        if cfg.error_feedback:
            kept = torch.zeros(s, dtype=torch.float32); kept[idx] = val
            feedback.keep(n, d - kept)
        total_abs += float(d.abs().sum()); sent_abs += float(val.abs().sum())
        coords += s; emitted += int(idx.numel())
        pairs.append((idx + o, val))
        o += s
    if o != iw_bf16.numel():
        raise RuntimeError(f"delta size mismatch: {o} vs {iw_bf16.numel()}")
    stats = {"emitted": emitted, "coords": coords,
             "mass": total_abs, "massSent": sent_abs,
             "feedbackBytes": feedback.bytes()}
    return crowd_sparse.encode_block(pairs, o), stats


def _spk2_base_block(model, iw_bf16, cfg, residual, *, protect=False):
    """Encode the flat delta as SPK2: chunk-wise top-k + 2-bit, the SparseLoCo config.

    One pass in `named_parameters()` order — the order the coordinator's flat vector uses.
    The writer aligns its 4096-parameter chunks to that vector and raises unless the pieces
    add up to `iw.numel()`, so a layout regression fails loudly here instead of shipping a
    delta whose coordinates belong to other weights.

    ``residual`` is the flat fp16 error-feedback buffer; the writer adds it before selection
    and rewrites it as `delta - dequantized`, which is the paper's line 15 (`e ← e + Δ − Δ̂`).
    """
    from crowdgpt.client.transfer import spk2 as crowd_sparse
    if protect:
        from crowdgpt.client.transfer import spk3
        if iw_bf16.numel() != spk3.MODEL or cfg.frac != 0.0625:
            raise ValueError("unsupported SPK3 configuration")
        if residual is not None and residual.size != spk3.COMPACT:
            raise ValueError("wrong SPK3 feedback shape")
        spans, controls = [], []
        if not hasattr(crowd_sparse, "SPK2Writer"):
            raise RuntimeError("SPK3 requires the SPK2 writer")
    if not hasattr(crowd_sparse, "SPK2Writer"):
        # A 4.7-era module sitting next to a 4.8 client. Every container is decodable by the
        # coordinator from its magic, so SK1 is always accepted: degrade instead of losing the
        # whole round to an AttributeError.
        log.warning("crowdgpt/client/transfer/spk2.py has no SPK2Writer (an older copy of the module) — sending "
                    "SK1 instead of SK2. Copy crowdgpt/client/transfer/sparse.py from the repository for the 2-bit "
                    "codec.")
        return _sparse_base_block(model, iw_bf16, cfg, _SPARSE["feedback"])
    lora = param_layout._lora_layers(model)
    total = int(iw_bf16.numel())
    w = crowd_sparse.SPK2Writer(spk3.COMPACT if protect else total, cfg.frac, residual=residual)
    o = 0
    for n, p in model.named_parameters():
        if not param_layout._is_server_param(n, lora): continue
        s = p.numel()
        cur = p.detach().reshape(-1).to('cpu', torch.float32)
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None:
                cur = cur + mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        delta = (cur - iw_bf16[o:o + s].float()).numpy()
        if protect and s <= spk3.MAX_CONTROL_SIZE:
            # Include loop embeddings and FiLM controls. Never enter top-k twice.
            spans.append((o, s))
            controls.append(delta)
        else:
            w.feed(delta)
        o += s
    if o != total:
        raise RuntimeError(f"delta size mismatch: {o} vs {total}")
    block = w.finish()                       # must run first: it emits the trailing partial chunk
    stats = {"emitted": w.entries, "coords": total, "chunks": w.n_chunks,
             "mass": w.mass_in, "massSent": w.mass_sent,
             "quantErr": getattr(w, "quant_error", None)}   # None from an older crowdgpt/client/transfer/sparse.py
    if protect:
        block = spk3.pack(spans, controls, block)
        if len(block) != spk3.block_bytes():
            raise ValueError("unexpected SPK3 block size")
        mass = sum(float(np.abs(x).sum(dtype=np.float64)) for x in controls)
        stats["mass"] += mass
        stats["massSent"] += mass
        stats["emitted"] += spk3.CONTROLS
    return block, stats


def _write_delta_file_sparse(path, header_bytes, block, engram_arrays, level=6, piece=64 * 1024 * 1024):
    """Same container as the dense path (gzip of header + base + engram tail), but the
    base block is a sparse entry list. The header declares `baseBytes`, so the server
    finds the engram tail after the entries instead of after `model_size * 2` bytes."""
    with open(path, 'wb') as f, gzip.GzipFile(fileobj=f, mode='wb', compresslevel=level) as gz:
        gz.write(header_bytes); gz.write(block)
        for a in engram_arrays:
            mv = memoryview(np.ascontiguousarray(a)).cast('B')
            for i in range(0, len(mv), piece): gz.write(mv[i:i + piece])
    return os.path.getsize(path)
