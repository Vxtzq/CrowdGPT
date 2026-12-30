"""Encodes a trained model as the delta file to upload: engram rows, base codec, header."""
import json, os, struct, tempfile
import numpy as np

from crowdgpt.client.core import config, storage
from crowdgpt.client.transfer import delta_codec, dense_delta, sparse_delta, engram_delta, ngd1


def encode(model, iw, iew, task_fields, submit_extra, emit, *, error_feedback_ctx=None):
    """Write the delta of `model` against its base weights to a temporary file.

    `task_fields` are the first fields of the header (task id, loss, steps, tokens); `submit_extra`
    the ones the round adds after the codec's. When ``error_feedback_ctx`` is provided (dict with
    ``is_solo``, ``global_step``, ``model_version``), solo tasks carry a SparseLoCo error-feedback
    residual across rounds with staleness decay, while paired cross-check tasks pause the residual
    and encode from a clean base. Returns (path, size in bytes, header fields).
    """
    _engram_codec = delta_codec._effective_engram_codec()
    if config.ENGRAM_ACTIVE and iew is not None:
        si, sv = engram_delta._engram_sparse_delta(model.engram.table.weight.data, iew, codec=_engram_codec)
        if len(si) > 0: emit('log', f"[ENGRAM] uploading {len(si):,} sparse row updates ({_engram_codec})")
    else: si, sv = np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
    has_engram = bool(len(si) > 0); engram_sparse_count = int(len(si))

    _codec_want = delta_codec._effective_codec()
    # A local CROWDGPT_DELTA_CODEC decides everything, including the fraction; otherwise the
    # server's sparsity applies. Passing None here is "no fraction given", not "no sparse".
    _frac = None if os.environ.get("CROWDGPT_DELTA_CODEC") else delta_codec._SERVER_CODEC.get("frac")
    _sparse_cfg = sparse_delta._sparse_config(_frac) if _codec_want == "sparse" else None
    _codec = ("sparse" if _sparse_cfg is not None
              else ("ngd1" if (_codec_want == "ngd1" and not has_engram) else "off"))
    protected = submit_extra.get("controlCodec")
    if protected:
        from crowdgpt.client.transfer import spk3
        if (protected != spk3.TAG or _codec != "sparse" or _sparse_cfg.frac != 0.0625
                or delta_codec.SPARSE_CONTAINER != "sk2" or os.getenv("CROWDGPT_DELTA_CODEC")):
            raise ValueError("unsupported control codec or sparse configuration")
    _block = None; _sparse_stats = None; _base_meta = {}; _ef_info = None
    if _codec == "sparse":
        # Built before the header: the server needs `baseBytes` to find the engram tail,
        # and the length is only known once the entries exist.
        _ef_buf = None
        if error_feedback_ctx is not None:
            _ef_container = ("spk3" if protected
                             else ("spk2" if delta_codec.SPARSE_CONTAINER == "sk2" else "sk1"))
            _ef_total = spk3.COMPACT if protected else int(iw.numel())
            _ef_task_scale = error_feedback_ctx.get("task_scale")
            if _ef_task_scale is None and error_feedback_ctx.get("opt_steps") is not None:
                _ef_task_scale = sparse_delta._effective_step_scale(
                    error_feedback_ctx.get("opt_steps"),
                    warmup_steps=error_feedback_ctx.get("warmup_steps") or 0,
                    target_lr=error_feedback_ctx.get("target_lr"),
                )
            _ef_buf, _ef_info = sparse_delta._prepare_solo_feedback(
                is_solo=bool(error_feedback_ctx.get("is_solo", False)),
                container=_ef_container,
                total=_ef_total,
                frac=_sparse_cfg.frac,
                cfg=_sparse_cfg,
                global_step=error_feedback_ctx.get("global_step"),
                model_version=error_feedback_ctx.get("model_version") or "",
                track_id=error_feedback_ctx.get("track_id") or "",
                task_scale=_ef_task_scale,
                emit=emit,
            )
        try:
            if protected:
                _block, _sparse_stats = sparse_delta._spk2_base_block(
                    model, iw, _sparse_cfg, _ef_buf, protect=True)
            elif delta_codec.SPARSE_CONTAINER == "sk2":
                _block, _sparse_stats = sparse_delta._spk2_base_block(model, iw, _sparse_cfg, _ef_buf)
            else:
                _block, _sparse_stats = sparse_delta._sparse_base_block(model, iw, _sparse_cfg, _ef_buf)
        except BaseException:
            if _ef_info and _ef_info.get("active"):
                sparse_delta._sparse_reset_feedback()
            raise
        if _ef_info and _ef_info.get("active"):
            sparse_delta._commit_solo_feedback(
                layout=_ef_info["layout"],
                global_step=error_feedback_ctx.get("global_step"),
                prev_tasks=_ef_info.get("tasks", 0),
                resid_scale=_ef_info.get("resid_scale"),
            )
        _base_meta = {"baseCodec": "sparse", "baseBytes": len(_block),
                      "baseCount": _sparse_stats["emitted"]}
        if _ef_info is not None:
            _base_meta["errorFeedbackUsed"] = bool(_ef_info["active"])
    meta = {**task_fields, "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": has_engram, "engramSparseCount": engram_sparse_count, "engramCodec": _engram_codec, "deltaCodec": _codec, **_base_meta, **submit_extra}
    pl = json.dumps(meta).encode()
    delta_fd, delta_path = tempfile.mkstemp(prefix="delta-", suffix=".gz", dir=str(storage._state_dir())); os.close(delta_fd)
    header_bytes = struct.pack('<I', len(pl)) + pl
    try:
        if _codec == "sparse":
            delta_size = dense_delta._write_gzip_delta(delta_path, header_bytes, _block, (si, sv))
            _m = (_sparse_stats["massSent"] / _sparse_stats["mass"]) if _sparse_stats["mass"] > 0 else 0.0
            _res = _sparse_stats.get("feedbackBytes"); _qe = _sparse_stats.get("quantErr")
            _ef_note = ""
            if _ef_info is not None:
                if _ef_info["active"]:
                    _ef_note = (f", EF {_ef_info['status']}"
                                + (f" x{_ef_info['scale']:.2f}" if _ef_info["scale"] < 1.0 else ""))
                elif _ef_info["status"] == "paused":
                    _ef_note = ", EF paused (paired)"
                elif _ef_info["status"] == "paused_short":
                    _ef_note = ", EF paused (short task)"
            emit('log', f"[CODEC] {'SPK3' if protected else delta_codec.SPARSE_CONTAINER} {_sparse_cfg.frac:.1%}: "
                        f"{_sparse_stats['emitted']:,}/{_sparse_stats['coords']:,} entries "
                        f"({_m:.1%} of |delta|), {delta_size / (1024 * 1024):.1f} MB"
                        + (f", 2-bit error {_qe:.1%} of sent values" if _qe is not None else "")
                        + (f", residual {_res / (1024 * 1024):.0f} MB" if _res else "")
                        + _ef_note)
        elif _codec == "ngd1":
            delta_size = ngd1._write_delta_file_ngd1(delta_path, header_bytes, model, iw)
            emit('log', f"[CODEC] ngd1 payload {delta_size / (1024 * 1024):.1f} MB")
        else:
            delta_size = dense_delta._write_delta_file(delta_path, header_bytes, model, iw, (si, sv))
    except BaseException:
        try: os.unlink(delta_path)
        except OSError: pass
        raise
    finally: del si, sv, pl, _block
    return delta_path, delta_size, meta
