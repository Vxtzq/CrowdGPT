"""Sparse weight delta containers (sk1 / sk2) with error feedback between solo rounds."""
import gzip, logging, math, os
import numpy as np
import torch

from crowdgpt.client.model import param_layout

log = logging.getLogger("client")


# Cached sparse-delta config and per-process error-feedback state.
# Solo tasks (cohortSize == 1) carry the residual across consecutive rounds with
# step-gap staleness decay; paired cross-check tasks (cohortSize >= 2) pause the
# residual and encode from a clean base so cohort partners stay aligned.
_SPARSE = {"feedback": None, "cfg": None, "key": ("unset",), "residual": None, "ef_meta": None}

_EF_SCALE_CHUNK = 4 * 1024 * 1024   # 4M fp16 entries = 16 MB float32 scratch


def _solo_ef_config():
    """Parse solo error-feedback settings from the environment."""
    raw_en = os.environ.get("CROWDGPT_SOLO_ERROR_FEEDBACK", "1").strip().lower()
    enabled = raw_en not in ("0", "false", "no", "off")
    try:
        decay = float(os.environ.get("CROWDGPT_EF_DECAY", "0.985").strip())
        if not math.isfinite(decay):
            decay = 0.985
    except ValueError:
        decay = 0.985
    decay = max(0.0, min(1.0, decay))
    try:
        max_gap = int(float(os.environ.get("CROWDGPT_EF_MAX_STEP_GAP", "64").strip()))
    except ValueError:
        max_gap = 64
    max_gap = max(0, max_gap)
    try:
        min_scale_ratio = float(os.environ.get("CROWDGPT_EF_MIN_SCALE_RATIO", "0.65").strip())
        if not math.isfinite(min_scale_ratio):
            min_scale_ratio = 0.65
    except ValueError:
        min_scale_ratio = 0.65
    min_scale_ratio = max(0.0, min(1.0, min_scale_ratio))
    try:
        min_avail_gb = float(os.environ.get("CROWDGPT_EF_MIN_AVAIL_GB", "3.0").strip())
        if not math.isfinite(min_avail_gb):
            min_avail_gb = 3.0
    except ValueError:
        min_avail_gb = 3.0
    min_avail_gb = max(0.0, min_avail_gb)
    return {
        "enabled": enabled,
        "decay": decay,
        "max_step_gap": max_gap,
        "min_scale_ratio": min_scale_ratio,
        "min_avail_gb": min_avail_gb,
    }


def _effective_step_scale(opt_steps, *, warmup_steps=0, target_lr=None):
    """Expected RMS delta norm scale under linear LR warmup and target_lr."""
    if opt_steps is None:
        return None
    steps = max(1, int(opt_steps))
    ws = max(0, int(warmup_steps or 0))
    if ws <= 0:
        eff_steps = float(steps)
    else:
        wn = min(steps, ws)
        eff_steps = (wn * (wn + 1) * (2 * wn + 1)) / (6.0 * ws * ws) + max(0, steps - ws)
    scale = math.sqrt(max(1e-12, eff_steps))
    if target_lr is not None:
        lr_val = float(target_lr)
        if math.isfinite(lr_val) and lr_val > 0.0:
            scale *= lr_val / 1e-4
    return scale


def _available_ram_bytes():
    """Return available host RAM in bytes (respecting Linux cgroups), or None when unavailable."""
    try:
        from crowdgpt.client.device import offload_plan
        return int(offload_plan._available_training_ram())
    except Exception:
        pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def _has_ram_for_residual(need_bytes: int, min_avail_gb: float) -> bool:
    """Guard against allocating a ~1.3 GB fp16 residual on tight-RAM machines."""
    if need_bytes <= 0 or min_avail_gb <= 0.0:
        return True
    avail = _available_ram_bytes()
    if avail is None:
        return False
    headroom = int(min_avail_gb * (1024 ** 3))
    return avail >= int(need_bytes) + headroom


def _scale_residual_inplace(buf: np.ndarray, factor: float) -> None:
    """Decay a flat fp16 residual in place using bounded scratch memory."""
    f = float(factor)
    if f >= 1.0:
        return
    if f <= 0.0:
        buf.fill(0)
        return
    n = int(buf.size)
    for off in range(0, n, _EF_SCALE_CHUNK):
        end = min(n, off + _EF_SCALE_CHUNK)
        chunk = buf[off:end].astype(np.float32)
        chunk *= f
        np.nan_to_num(chunk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if buf.dtype == np.float16:
            np.clip(chunk, -65504.0, 65504.0, out=chunk)
        buf[off:end] = chunk.astype(buf.dtype)


def _sparse_reset_feedback():
    """Drop any carried error-feedback residual buffer and metadata."""
    _SPARSE["residual"] = None
    _SPARSE["ef_meta"] = None
    try:
        from crowdgpt.client.transfer import sparse as crowd_sparse
        _SPARSE["feedback"] = crowd_sparse.ErrorFeedback()
    except Exception:
        _SPARSE["feedback"] = None


def _prepare_solo_feedback(*, is_solo: bool, container: str, total: int, frac: float,
                           cfg, global_step=None, model_version: str = "", task_scale=None,
                           emit=None):
    """Prepare the error-feedback buffer for this task.

    * Paired tasks (``is_solo=False``): return ``None`` so partners stay aligned,
      pausing any existing buffer (or freeing it if it has already expired).
    * Solo tasks (``is_solo=True``): carry, decay by step gap, pause when a short
      task's scale would be swamped by a much larger carried residual, or lazily
      allocate the residual buffer subject to a host-RAM guard.

    Returns ``(buffer_or_None, info_dict)``.
    """
    ef_cfg = _solo_ef_config()
    meta = _SPARSE.get("ef_meta")
    step_now = int(global_step) if isinstance(global_step, int) and not isinstance(global_step, bool) else None
    cur_scale = (float(task_scale) if (isinstance(task_scale, (int, float))
                                       and not isinstance(task_scale, bool)
                                       and math.isfinite(float(task_scale))
                                       and float(task_scale) > 0.0) else None)
    layout = (str(model_version or ""), str(container), int(total), round(float(frac), 6))

    def _compute_gap():
        if meta is None or step_now is None or meta.get("last_step") is None:
            return None
        return step_now - int(meta["last_step"])

    if not is_solo:
        gap = _compute_gap()
        if meta is not None and (
            meta.get("layout") != layout
            or (gap is not None and (gap < 0 or gap > ef_cfg["max_step_gap"]))
        ):
            _sparse_reset_feedback()
            return None, {"active": False, "status": "paused_expired", "scale": 1.0,
                          "step_gap": gap, "layout": layout, "tasks": 0, "resid_scale": None}
        has_buf = _SPARSE.get("residual") is not None or (
            _SPARSE.get("feedback") is not None and _SPARSE["feedback"].bytes() > 0
        )
        return None, {"active": False, "status": "paused" if has_buf else "paired",
                      "scale": 1.0, "step_gap": gap, "layout": layout,
                      "tasks": int((meta or {}).get("tasks", 0)),
                      "resid_scale": (meta or {}).get("resid_scale")}

    if not ef_cfg["enabled"] or not getattr(cfg, "error_feedback", True):
        if _SPARSE.get("residual") is not None or _SPARSE.get("ef_meta") is not None:
            _sparse_reset_feedback()
        return None, {"active": False, "status": "disabled", "scale": 1.0,
                      "step_gap": None, "layout": layout, "tasks": 0, "resid_scale": None}

    use_flat = container in ("spk2", "spk3")
    cur_buf = _SPARSE.get("residual") if use_flat else _SPARSE.get("feedback")
    has_existing = (cur_buf is not None and meta is not None
                    and (not use_flat or cur_buf.size == int(total)))

    scale = 1.0
    gap = _compute_gap()
    status = "carried"
    next_resid_scale = cur_scale

    if has_existing:
        if meta.get("layout") != layout:
            _sparse_reset_feedback()
            has_existing = False
            status = "reset_layout"
        elif gap is not None and gap < 0:
            _sparse_reset_feedback()
            has_existing = False
            status = "reset_rollback"
        elif gap is not None and gap > ef_cfg["max_step_gap"]:
            _sparse_reset_feedback()
            has_existing = False
            status = "reset_stale"
        else:
            extra_gap = max(0, (gap - 1) if gap is not None else 0)
            scale = ef_cfg["decay"] ** extra_gap if extra_gap > 0 else 1.0
            prev_rs = meta.get("resid_scale")
            decayed_rs = (float(prev_rs) * scale) if prev_rs is not None else None
            if (cur_scale is not None and decayed_rs is not None
                    and ef_cfg["min_scale_ratio"] > 0.0
                    and cur_scale < ef_cfg["min_scale_ratio"] * decayed_rs):
                # Short solo task (e.g. near round end) after a larger task: pause the
                # carried residual untouched so it does not swamp this delta's norm envelope.
                return None, {"active": False, "status": "paused_short", "scale": 1.0,
                              "step_gap": gap, "layout": layout,
                              "tasks": int(meta.get("tasks", 0)), "resid_scale": prev_rs}
            if scale < 1.0:
                if use_flat:
                    _scale_residual_inplace(_SPARSE["residual"], scale)
                elif _SPARSE.get("feedback") is not None:
                    _SPARSE["feedback"].scale(scale)
                status = "decayed"
            if cur_scale is not None and decayed_rs is not None:
                next_resid_scale = max(cur_scale, decayed_rs)
            elif cur_scale is None:
                next_resid_scale = decayed_rs
    else:
        status = "fresh"

    if not has_existing:
        need_bytes = int(total) * 2
        if not _has_ram_for_residual(need_bytes, ef_cfg["min_avail_gb"]):
            if callable(emit):
                emit("log", f"[CODEC] solo error feedback skipped (low RAM for {need_bytes / (1024 ** 3):.2f} GiB buffer)")
            return None, {"active": False, "status": "low_ram", "scale": 1.0,
                          "step_gap": gap, "layout": layout, "tasks": 0, "resid_scale": None}
        if use_flat:
            _SPARSE["feedback"] = None
            _SPARSE["residual"] = np.zeros(int(total), dtype=np.float16)
        else:
            _SPARSE["residual"] = None
            from crowdgpt.client.transfer import sparse as crowd_sparse
            _SPARSE["feedback"] = crowd_sparse.ErrorFeedback()

    buf = _SPARSE["residual"] if use_flat else _SPARSE["feedback"]
    prev_tasks = int((_SPARSE.get("ef_meta") or {}).get("tasks", 0)) if has_existing else 0
    return buf, {"active": True, "status": status, "scale": scale,
                 "step_gap": gap, "layout": layout, "tasks": prev_tasks,
                 "resid_scale": next_resid_scale}


def _commit_solo_feedback(*, layout, global_step=None, prev_tasks: int = 0, resid_scale=None) -> None:
    """Record that a solo error-feedback encoding completed cleanly."""
    step_now = int(global_step) if isinstance(global_step, int) and not isinstance(global_step, bool) else None
    _SPARSE["ef_meta"] = {
        "layout": layout,
        "last_step": step_now,
        "tasks": int(prev_tasks) + 1,
        "resid_scale": float(resid_scale) if resid_scale is not None else None,
    }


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
    When ``feedback`` is provided and ``cfg.error_feedback`` is true, the dropped mass
    goes back into ``feedback`` and is added to this tensor's next delta, which is what
    keeps the codec unbiased instead of merely small.
    """
    from crowdgpt.client.transfer import sparse as crowd_sparse
    use_feedback = bool(cfg.error_feedback and feedback is not None)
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
        if use_feedback: d = feedback.correct(n, d)
        idx, val = crowd_sparse.select(d, cfg)
        if use_feedback:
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
             "feedbackBytes": feedback.bytes() if feedback is not None else 0}
    return crowd_sparse.encode_block(pairs, o), stats


def _spk2_base_block(model, iw_bf16, cfg, residual, *, protect=False):
    """Encode the flat delta as SPK2: chunk-wise top-k + 2-bit, the SparseLoCo config.

    One pass in `named_parameters()` order — the order the coordinator's flat vector uses.
    The writer aligns its 4096-parameter chunks to that vector and raises unless the pieces
    add up to `iw.numel()`, so a layout regression fails loudly here instead of shipping a
    delta whose coordinates belong to other weights.

    ``residual`` is an optional flat fp16 error-feedback buffer (or ``None``); when
    provided, the writer adds it before selection and rewrites it as
    `delta - dequantized`, which is the paper's line 15 (`e ← e + Δ − Δ̂`).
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
        return _sparse_base_block(model, iw_bf16, cfg, None if residual is None else _SPARSE["feedback"])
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
             "quantErr": getattr(w, "quant_error", None),
             "feedbackBytes": int(residual.nbytes) if residual is not None else 0}   # None from an older crowdgpt/client/transfer/sparse.py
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
