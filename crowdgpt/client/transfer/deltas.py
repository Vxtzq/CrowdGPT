"""Weight-delta containers: dense bf16, sparse (sk1/sk2), 1-bit ngd1 and the sparse engram delta."""
import gzip, logging, math, os, struct, zlib
import numpy as np
import torch

from ..model import transformer

log = logging.getLogger("client")


def _bf16_from_bytes(buf, offset, nbytes):
    a = np.frombuffer(buf, dtype=np.int16, count=nbytes // 2, offset=offset).copy()
    return torch.from_numpy(a).view(torch.bfloat16)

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
        from . import sparse as crowd_sparse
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
        from . import sparse as crowd_sparse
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
    from . import sparse as crowd_sparse
    lora = transformer._lora_layers(model)
    o = 0; pairs = []
    total_abs = sent_abs = 0.0; coords = 0; emitted = 0
    for n, p in model.named_parameters():
        if not transformer._is_server_param(n, lora): continue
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


def _spk2_base_block(model, iw_bf16, cfg, residual):
    """Encode the flat delta as SPK2: chunk-wise top-k + 2-bit, the SparseLoCo config.

    One pass in `named_parameters()` order — the order the coordinator's flat vector uses.
    The writer aligns its 4096-parameter chunks to that vector and raises unless the pieces
    add up to `iw.numel()`, so a layout regression fails loudly here instead of shipping a
    delta whose coordinates belong to other weights.

    ``residual`` is the flat fp16 error-feedback buffer; the writer adds it before selection
    and rewrites it as `delta - dequantized`, which is the paper's line 15 (`e ← e + Δ − Δ̂`).
    """
    from . import sparse as crowd_sparse
    if not hasattr(crowd_sparse, "SPK2Writer"):
        # A 4.7-era module sitting next to a 4.8 client. Every container is decodable by the
        # coordinator from its magic, so SK1 is always accepted: degrade instead of losing the
        # whole round to an AttributeError.
        log.warning("crowdgpt/client/transfer/sparse.py has no SPK2Writer (an older copy of the module) — sending "
                    "SK1 instead of SK2. Copy crowdgpt/client/transfer/sparse.py from the repository for the 2-bit "
                    "codec.")
        return _sparse_base_block(model, iw_bf16, cfg, _SPARSE["feedback"])
    lora = transformer._lora_layers(model)
    total = int(iw_bf16.numel())
    w = crowd_sparse.SPK2Writer(total, cfg.frac, residual=residual)
    o = 0
    for n, p in model.named_parameters():
        if not transformer._is_server_param(n, lora): continue
        s = p.numel()
        cur = p.detach().reshape(-1).to('cpu', torch.float32)
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None:
                cur = cur + mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        w.feed((cur - iw_bf16[o:o + s].float()).numpy())
        o += s
    if o != total:
        raise RuntimeError(f"delta size mismatch: {o} vs {total}")
    block = w.finish()                       # must run first: it emits the trailing partial chunk
    stats = {"emitted": w.entries, "coords": total, "chunks": w.n_chunks,
             "mass": w.mass_in, "massSent": w.mass_sent,
             "quantErr": getattr(w, "quant_error", None)}   # None from an older crowdgpt/client/transfer/sparse.py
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

def _write_base_delta_bf16(gz, model, iw_bf16, piece=16 * 1024 * 1024):
    o = 0
    lora = transformer._lora_layers(model)
    for n, p in model.named_parameters():
        if not transformer._is_server_param(n, lora): continue
        s = p.numel(); flat = p.detach().reshape(-1)
        extra = None
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None: extra = mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        for i in range(0, s, piece):
            cur = flat[i:i + piece].to('cpu', torch.float32)
            if extra is not None: cur = cur + extra[i:i + cur.numel()]
            d = (cur - iw_bf16[o + i:o + i + cur.numel()].float()).to(torch.bfloat16)
            gz.write(memoryview(d.view(torch.int16).numpy()).cast('B'))
        flat = cur = d = None; p.data = torch.empty(0, dtype=p.dtype, device=p.device); o += s
    if o != iw_bf16.numel(): raise RuntimeError(f"delta size mismatch: {o} vs {iw_bf16.numel()}")

def _select_rows_by_mass(masses, max_frac=0.10, mass_frac=0.995):
    """Tensor-free core of the engram row selection.

    Chooses the smallest prefix of rows sorted by update mass that covers
    ``mass_frac`` of the total, capped at ``max_frac`` of the table. Returns
    ``(indices, covered, omitted)``; the omitted fraction bounds the per-lookup
    L1 error when a token hits a dropped row, because each row's update norm is
    at most the omitted mass.
    """
    n = len(masses)
    if n == 0: return [], 0.0, 0.0
    total = float(sum(masses))
    if not math.isfinite(total) or total <= 0.0: return [], 0.0, 0.0
    max_frac = min(1.0, max(0.0, float(max_frac)))
    mass_frac = min(1.0, max(0.0, float(mass_frac)))
    budget = max(1, int(math.floor(n * max_frac)))
    order = sorted(range(n), key=lambda i: -masses[i])  # stable: equal masses keep row order
    target = total * mass_frac
    need = budget; running = 0.0
    for k, i in enumerate(order[:budget], 1):
        running += masses[i]
        if running >= target: need = k; break
    keep = min(n, budget, max(1, need))
    selected = [i for i in order[:keep] if masses[i] > 1e-8]
    if not selected: return [], 0.0, 0.0
    covered = float(sum(masses[i] for i in selected)) / total
    return selected, covered, max(0.0, 1.0 - covered)

def _engram_select_rows(row_mass, max_frac=0.10, mass_frac=0.995):
    n = int(row_mass.numel())
    if n == 0: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    idx, covered, omitted = _select_rows_by_mass(row_mass.tolist(), max_frac=max_frac, mass_frac=mass_frac)
    if not idx: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    return torch.tensor(idx, dtype=torch.long, device=row_mass.device), covered, omitted

def _engram_sparse_delta(table, iew_bf16, frac=None, chunk=32768):
    """Upload the rows that actually moved, not a fixed slice of the table.

    Two separate things, and confusing them is what makes the tuning arbitrary:

    * **which rows** — the mass criterion (`CROWDGPT_ENGRAM_DELTA_MASS`, default 0.995):
      sort by update mass and keep the smallest prefix covering that share. That is the
      "every important change is kept" guarantee, and it is what makes the upload shrink
      when the round is concentrated.
    * **how many at most** — the byte budget (`CROWDGPT_ENGRAM_DELTA_MAX_FRAC`, default
      0.10). It is a *ceiling*, not a target, and lowering it is not free: measured on a
      power-law row-mass distribution — what an engram actually looks like — 2% of the rows
      covers only 81.8% of the mass and 1% covers 77.8%. The cumulative mass of a power law
      never ends, so any cap below what 99.5% needs silently discards real update mass while
      still reporting success.

    So the honest lever is not fewer rows but cheaper ones: a row is 1536 bf16 values =
    3072 B, and the server applies it as `avg * lr * trust * pw_total` with `pw_total` ~
    0.005, so the tail tolerates coarse values the same way the base delta does. Quantising
    the row payload is where the bytes are; dropping rows is where the learning is lost.
    """
    n = table.shape[0]; rn = torch.empty(n, device=table.device)
    ref = iew_bf16.to(table.device) if iew_bf16.device != table.device else iew_bf16
    for i in range(0, n, chunk): rn[i:i + chunk] = (table[i:i + chunk] - ref[i:i + chunk].float()).abs().sum(dim=1)
    max_frac = frac
    if max_frac is None:
        try: max_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MAX_FRAC", "0.10"))
        except (TypeError, ValueError): max_frac = 0.10
    try: mass_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MASS", "0.995"))
    except (TypeError, ValueError): mass_frac = 0.995
    ai, covered, omitted = _engram_select_rows(rn, max_frac=max_frac, mass_frac=mass_frac)
    if len(ai) == 0: return np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
    # Report the shape of the trade on every submission, and above all whether the update mass
    # is CONCENTRATED or nearly UNIFORM, because the two imply opposite fixes:
    #
    #   concentrated -> the cap keeps the learning and drops noise; raise it a little at a time
    #   uniform      -> nearly every row moved by about the same amount, which is the signature
    #                   of weight decay rather than of learning. The tail is then mostly a
    #                   constant shrinkage: dropping rows costs little, and the right fix is to
    #                   stop transmitting the uniform part -- not to send more rows, and not to
    #                   quantise it.
    #
    # `near` is the share of rows whose update is within 2x the median row: ~0 for a genuine
    # concentration, 0.5+ for uniform decay. Production reported a 10% cap covering 29% of the
    # mass, which is neither, so this line is what decides which of the two fixes applies.
    try:
        _med = float(rn.median()); _mean = float(rn.mean())
        _near = float((rn <= 2.0 * _med).float().mean()) if _med > 0 else 0.0
    except Exception:
        _med = _mean = _near = 0.0
    _mb = len(ai) * int(table.shape[1]) * 2 / (1024 * 1024)
    log.info(f"[ENGRAM] {len(ai):,} rows ({len(ai) / max(1, n):.2%} of table, {_mb:.1f} MB) "
             f"cover {covered:.2%} of update mass"
             + (f" [cap {max_frac:.0%} cut {omitted:.2%}]" if omitted > 1e-4 else "")
             + f" | row mass median {_med:.3g}, mean/median "
               f"{(_mean / _med if _med else 0.0):.2f}, {_near:.0%} of rows within 2x median")
    sv = (table[ai] - ref[ai].float()).to(torch.bfloat16).view(torch.int16).detach().cpu().numpy().view(np.uint16)
    return ai.detach().cpu().numpy().astype(np.uint32), sv

def _ngd1_frame(n, scales_f16, packed_bits):
    """One NGD1 frame: magic, (count, block) header, fp16 block scales, sign bits, zlib.

    ``bitorder="little"`` packing and the 1024-param block size are a wire contract with the
    coordinator's decoder; change both sides together. Kept free of numpy so the layout is
    testable without the training stack.
    """
    return zlib.compress(b"NGD1" + struct.pack("<QI", n, 1024) + scales_f16 + packed_bits, 6)

def _ngd1_compress(values):
    """1-bit signs + per-1024 fp16 mean-abs scale + zlib (server-compatible)."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    n = int(arr.size)
    nb = max(1, (n + 1023) // 1024)
    padded = np.zeros(nb * 1024, dtype=np.float32)
    padded[:n] = arr
    matrix = padded.reshape(nb, 1024)
    # The last block is zero-padded: divide by its real length or its scale comes out short.
    counts = np.full(nb, 1024, dtype=np.float64)
    counts[-1] = n - (nb - 1) * 1024
    scales = (np.abs(matrix).sum(axis=1) / counts).astype(np.float16)
    bits = (matrix >= 0).astype(np.uint8)
    packed = np.packbits(bits.reshape(-1), bitorder="little").tobytes()
    return _ngd1_frame(n, scales.tobytes(), packed)

def _write_delta_file_ngd1(path, header_bytes, model, iw_bf16, piece=4_000_000):
    """Framed 1-bit container (NGD2). Only used when no engram tail is present."""
    frames = []
    total = 0
    lora = transformer._lora_layers(model)
    for name, p in model.named_parameters():
        if not transformer._is_server_param(name, lora): continue
        flat = p.detach().reshape(-1); size = flat.numel()
        extra = None
        if name.endswith('.base.weight'):
            mod = lora.get(name[:-len('.base.weight')])
            if mod is not None: extra = mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        for i in range(0, size, piece):
            cur = flat[i:i + piece].to('cpu', torch.float32)
            if extra is not None: cur = cur + extra[i:i + cur.numel()]
            delta = (cur - iw_bf16[total:total + cur.numel()].float()).numpy()
            frames.append(_ngd1_compress(delta))
            total += int(cur.numel())
            del cur, delta
        flat = None
        p.data = torch.empty(0, dtype=p.dtype, device=p.device)
    if total != iw_bf16.numel():
        raise RuntimeError(f"ngd1 delta size mismatch: {total} vs {iw_bf16.numel()}")
    with open(path, 'wb') as f:
        f.write(header_bytes)
        f.write(b"NGD2" + struct.pack("<QI", total, len(frames)))
        for frame in frames:
            f.write(struct.pack("<I", len(frame)))
            f.write(frame)
    return os.path.getsize(path)

def _write_delta_file(path, header_bytes, model, iw_bf16, engram_arrays, level=6, piece=64 * 1024 * 1024):
    with open(path, 'wb') as f, gzip.GzipFile(fileobj=f, mode='wb', compresslevel=level) as gz:
        gz.write(header_bytes); _write_base_delta_bf16(gz, model, iw_bf16)
        for a in engram_arrays:
            mv = memoryview(np.ascontiguousarray(a)).cast('B')
            for i in range(0, len(mv), piece): gz.write(mv[i:i + piece])
    return os.path.getsize(path)
