"""Encodes a trained model as the delta file to upload: engram rows, base codec, header."""

import json
import os
import struct
import tempfile

import numpy as np

from crowdgpt.client.core import config, storage
from crowdgpt.client.transfer import delta_codec, dense_delta, engram_delta, ngd1, sparse_delta


def encode(model, iw, iew, task_fields, submit_extra, emit):
    """Write the delta of `model` against its base weights to a temporary file.

    `task_fields` are the first fields of the header (task id, loss, steps, tokens); `submit_extra`
    the ones the round adds after the codec's. Returns (path, size in bytes, header fields).
    """
    _engram_codec = delta_codec._effective_engram_codec()
    if config.ENGRAM_ACTIVE and iew is not None:
        si, sv = engram_delta._engram_sparse_delta(model.engram.table.weight.data, iew, codec=_engram_codec)
        if len(si) > 0:
            emit("log", f"[ENGRAM] uploading {len(si):,} sparse row updates ({_engram_codec})")
    else:
        si, sv = np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
    has_engram = bool(len(si) > 0)
    engram_sparse_count = len(si)

    _codec_want = delta_codec._effective_codec()
    # A local CROWDGPT_DELTA_CODEC decides everything, including the fraction; otherwise the
    # server's sparsity applies. Passing None here is "no fraction given", not "no sparse".
    _frac = None if os.environ.get("CROWDGPT_DELTA_CODEC") else delta_codec._SERVER_CODEC.get("frac")
    _sparse_cfg = sparse_delta._sparse_config(_frac) if _codec_want == "sparse" else None
    _codec = "sparse" if _sparse_cfg is not None else ("ngd1" if (_codec_want == "ngd1" and not has_engram) else "off")
    protected = submit_extra.get("controlCodec")
    if protected:
        from crowdgpt.client.transfer import spk3

        if (
            protected != spk3.TAG
            or _codec != "sparse"
            or _sparse_cfg.frac != 0.0625
            or delta_codec.SPARSE_CONTAINER != "sk2"
            or os.getenv("CROWDGPT_DELTA_CODEC")
        ):
            raise ValueError("unsupported control codec or sparse configuration")
    _block = None
    _sparse_stats = None
    _base_meta = {}
    if _codec == "sparse":
        # Built before the header: the server needs `baseBytes` to find the engram tail,
        # and the length is only known once the entries exist.
        # Each task starts from a fresh server base and resets error feedback (see
        # sparse_delta._sparse_reset_feedback), so passing None avoids allocating and
        # writing a ~1.3 GB residual buffer that is never read on the next task.
        if protected:
            _block, _sparse_stats = sparse_delta._spk2_base_block(model, iw, _sparse_cfg, None, protect=True)
        elif delta_codec.SPARSE_CONTAINER == "sk2":
            _block, _sparse_stats = sparse_delta._spk2_base_block(model, iw, _sparse_cfg, None)
        else:
            _block, _sparse_stats = sparse_delta._sparse_base_block(model, iw, _sparse_cfg, None)
        _base_meta = {"baseCodec": "sparse", "baseBytes": len(_block), "baseCount": _sparse_stats["emitted"]}
    meta = {
        **task_fields,
        "loraRank": 0,
        "isDelta": True,
        "weightFormat": "bf16",
        "hasEngram": has_engram,
        "engramSparseCount": engram_sparse_count,
        "engramCodec": _engram_codec,
        "deltaCodec": _codec,
        **_base_meta,
        **submit_extra,
    }
    pl = json.dumps(meta).encode()
    delta_fd, delta_path = tempfile.mkstemp(prefix="delta-", suffix=".gz", dir=str(storage._state_dir()))
    os.close(delta_fd)
    try:
        if _codec == "sparse":
            delta_size = sparse_delta._write_delta_file_sparse(
                delta_path, struct.pack("<I", len(pl)) + pl, _block, (si, sv)
            )
            _m = (_sparse_stats["massSent"] / _sparse_stats["mass"]) if _sparse_stats["mass"] > 0 else 0.0
            _res = _sparse_stats.get("feedbackBytes")
            _qe = _sparse_stats.get("quantErr")
            emit(
                "log",
                f"[CODEC] {'SPK3' if protected else delta_codec.SPARSE_CONTAINER} {_sparse_cfg.frac:.1%}: "
                f"{_sparse_stats['emitted']:,}/{_sparse_stats['coords']:,} entries "
                f"({_m:.1%} of |delta|), {delta_size / (1024 * 1024):.1f} MB"
                + (f", 2-bit error {_qe:.1%} of sent values" if _qe is not None else "")
                + (f", residual {_res / (1024 * 1024):.0f} MB" if _res is not None else ""),
            )
        elif _codec == "ngd1":
            delta_size = ngd1._write_delta_file_ngd1(delta_path, struct.pack("<I", len(pl)) + pl, model, iw)
            emit("log", f"[CODEC] ngd1 payload {delta_size / (1024 * 1024):.1f} MB")
        else:
            delta_size = dense_delta._write_delta_file(delta_path, struct.pack("<I", len(pl)) + pl, model, iw, (si, sv))
    except BaseException:
        try:
            os.unlink(delta_path)
        except OSError:
            pass
        raise
    finally:
        del si, sv, pl, _block
    return delta_path, delta_size, meta
