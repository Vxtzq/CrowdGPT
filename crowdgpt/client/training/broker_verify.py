"""Volunteer Broker-GPU sparse-delta verification (broker-verify-v1).

Executes lightweight forward-only loss verification jobs dispatched by the
coordinator (`taskType == "verify_delta"`):

  1. Downloads the anonymized `BVD1` sparse delta stream from the coordinator
     and verifies its SHA-256 digest.
  2. Loads the pinned Hugging Face base weights (typically already cached on
     disk) into an eval-only model (no backward pass, no optimizer state).
  3. Evaluates per-window next-token cross-entropy on the exact server-chosen
     held-out windows (caching `baseLosses` per `(revision, chunk, seed, windows)`
     so subsequent verifications on the same HF revision skip the base pass)
     plus optional post-upload probe windows from the trainer's shard.
  4. Applies the decoded SPK3/SPK2/SPK1 + sparse engram delta in-place to the
     model parameters, re-evaluates the exact same windows, and submits the
     per-window loss arrays to `POST /fl/verify/submit`.
"""
from __future__ import annotations

from collections import OrderedDict
import gc
import hashlib
import json
import logging
import math
import os
import struct
import time

import numpy as np
import torch

from crowdgpt.client.core import config, errors
from crowdgpt.client.device import accel, device_state, hardware
from crowdgpt.client.model import crowd_v17, param_layout
from crowdgpt.client.training import cross_entropy, heap, model_build
from crowdgpt.client.transfer import client_headers, dataset, hf_cache, sparse, spk2, spk3, transport, weights

log = logging.getLogger("client")

PROTOCOL = "broker-verify-v1"
BVD1_MAGIC = b"BVD1"
VERIFY_ROUND_RESULT = "verify_delta_ok"
VERIFY_ROUND_FAILED = "verify_delta_failed"

# Per-process LRU cache of base-model held-out per-window losses keyed by
# (revision, chunkIdx, sliceSlot, seed, tuple(windowIndices), backend, precision).
_BASE_LOSS_CACHE: OrderedDict = OrderedDict()
_BASE_LOSS_CACHE_MAX = 8


def client_enabled(env=None) -> bool:
    """True when this client should advertise and run broker-verify-v1 jobs."""
    return client_headers.broker_verify_client_enabled(env)


def _decode_spk3_flat(raw: bytes, model_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode SPK3 to strictly ascending ``(int64 indices, float32 values)``."""
    spans, controls, scale = spk3.unpack(raw, model_size)
    compact = memoryview(raw)[spk3.PREFIX:]
    c_idx, c_vals = spk2.decode_spk2(bytes(compact), spk3.COMPACT)
    ix = c_idx.numpy()
    val = c_vals.numpy()
    out_i = np.empty(ix.size + controls.size, dtype=np.int64)
    out_v = np.empty(out_i.size, dtype=np.float32)
    pos = 0
    for start, end, src, dense in spk3.segments(spans):
        n = end - start
        if dense:
            out_i[pos:pos + n] = np.arange(start, end, dtype=np.int64)
            out_v[pos:pos + n] = controls[src:src + n]
        else:
            lo, hi = np.searchsorted(ix, [src, src + n])
            cnt = int(hi - lo)
            np.add(ix[lo:hi], start - src, out=out_i[pos:pos + cnt])
            out_v[pos:pos + cnt] = val[lo:hi]
            n = cnt
        pos += n
    if pos != out_i.size or not np.isfinite(out_v).all():
        raise ValueError("invalid SPK3 entries")
    if scale != 1.0:
        out_v *= float(scale)
    return torch.from_numpy(out_i), torch.from_numpy(out_v)


def decode_bvd1(raw: bytes) -> dict:
    """Parse an anonymized ``BVD1`` broker-verification delta payload.

    Returns a dict with:
      - ``header``: parsed JSON header
      - ``base_kind``: ``"sparse"`` or ``"dense"``
      - ``base_indices`` / ``base_values`` (for sparse) OR ``base_dense`` (for dense bf16)
      - ``engram_indices`` (int64 tensor, possibly empty)
      - ``engram_values`` (float32 tensor ``[n_rows, engram_dim]``, possibly empty)
    """
    if len(raw) < 8 or raw[:4] != BVD1_MAGIC:
        raise ValueError("invalid BVD1 magic")
    hdr_len = struct.unpack("<I", raw[4:8])[0]
    if hdr_len <= 0 or 8 + hdr_len > len(raw):
        raise ValueError(f"invalid BVD1 header length {hdr_len}")
    hdr = json.loads(raw[8:8 + hdr_len].decode("utf-8"))
    model_size = int(hdr["modelSize"])
    base_bytes = int(hdr["baseBytes"])
    base_off = 8 + hdr_len
    tail_off = base_off + base_bytes
    if tail_off > len(raw):
        raise ValueError(f"truncated BVD1 base payload: {len(raw)} < {tail_off}")
    base_raw = raw[base_off:tail_off]

    base_kind = "sparse"
    base_indices = None
    base_values = None
    base_dense = None
    if len(base_raw) >= 4 and base_raw[:4] == spk3.MAGIC:
        base_indices, base_values = _decode_spk3_flat(base_raw, model_size)
    elif len(base_raw) >= 4 and base_raw[:4] == spk2.SPK2_MAGIC:
        base_indices, base_values = spk2.decode_spk2(base_raw, model_size)
    elif len(base_raw) >= 4 and base_raw[:4] == sparse.MAGIC:
        idx_np, vals_np, total = sparse.decode_block(base_raw)
        if total != model_size:
            raise ValueError(f"SPK1 covers {total} params, expected {model_size}")
        order = np.argsort(idx_np, kind="mergesort")
        base_indices = torch.from_numpy(idx_np[order].astype(np.int64, copy=False))
        base_values = torch.from_numpy(vals_np[order].astype(np.float32, copy=False))
    elif str(hdr.get("baseCodec") or "dense") == "dense" and len(base_raw) == model_size * 2:
        base_kind = "dense"
        base_dense = torch.frombuffer(bytearray(base_raw), dtype=torch.uint16).view(torch.bfloat16)
    else:
        raise ValueError(f"unsupported BVD1 base block: codec={hdr.get('baseCodec')!r} magic={base_raw[:4]!r}")

    engram_dim = int(hdr.get("engramDim") or 0)
    eng_idx = torch.empty(0, dtype=torch.int64)
    eng_vals = torch.empty((0, max(1, engram_dim)), dtype=torch.float32)
    if tail_off + 4 <= len(raw):
        eng_count = struct.unpack("<I", raw[tail_off:tail_off + 4])[0]
        if eng_count > 0:
            if engram_dim <= 0:
                raise ValueError("BVD1 engram tail present without engramDim")
            idx_end = tail_off + 4 + eng_count * 4
            val_end = idx_end + eng_count * engram_dim * 2
            if val_end > len(raw):
                raise ValueError(f"truncated BVD1 engram tail: {len(raw)} < {val_end}")
            eng_idx_np = np.frombuffer(raw[tail_off + 4:idx_end], dtype="<u4").copy()
            eng_vals_u16 = np.frombuffer(raw[idx_end:val_end], dtype="<u2").copy()
            eng_idx = torch.from_numpy(eng_idx_np.astype(np.int64))
            eng_vals = torch.from_numpy(eng_vals_u16).view(torch.bfloat16).reshape(eng_count, engram_dim).float()

    return {
        "header": hdr,
        "base_kind": base_kind,
        "base_indices": base_indices,
        "base_values": base_values,
        "base_dense": base_dense,
        "engram_indices": eng_idx,
        "engram_values": eng_vals,
    }


def apply_decoded_delta_inplace(model, decoded: dict, *, sign: float = 1.0) -> int:
    """Apply (or revert with ``sign=-1.0``) a decoded BVD1 delta in-place on ``model``."""
    lora = param_layout._lora_layers(model)
    s = float(sign)
    touched = 0
    if decoded["base_kind"] == "dense":
        dense = decoded["base_dense"]
        off = 0
        with torch.no_grad():
            for n, p in model.named_parameters():
                if not param_layout._is_server_param(n, lora):
                    continue
                cnt = p.numel()
                sl = dense[off:off + cnt].view(p.shape).to(device=p.device, dtype=p.dtype)
                p.data.add_(sl, alpha=s)
                off += cnt
                touched += cnt
        return touched

    idx_np = decoded["base_indices"].numpy()
    vals = decoded["base_values"]
    off = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if not param_layout._is_server_param(n, lora):
                continue
            cnt = p.numel()
            lo = int(np.searchsorted(idx_np, off, side="left"))
            hi = int(np.searchsorted(idx_np, off + cnt, side="left"))
            if hi > lo:
                local_idx = torch.from_numpy((idx_np[lo:hi] - off).astype(np.int64)).to(p.device)
                local_vals = vals[lo:hi].to(device=p.device, dtype=p.dtype)
                if s != 1.0:
                    local_vals = local_vals * s
                p.data.view(-1).index_add_(0, local_idx, local_vals)
                touched += (hi - lo)
            off += cnt

    eng_idx = decoded.get("engram_indices")
    eng_vals = decoded.get("engram_values")
    if (eng_idx is not None and eng_idx.numel() > 0
            and getattr(model, "engram", None) is not None
            and hasattr(model.engram, "table")):
        tbl = model.engram.table.weight.data
        valid = eng_idx < tbl.shape[0]
        if bool(valid.all()):
            e_idx = eng_idx.to(tbl.device)
            e_vals = eng_vals.to(device=tbl.device, dtype=tbl.dtype)
        else:
            e_idx = eng_idx[valid].to(tbl.device)
            e_vals = eng_vals[valid].to(device=tbl.device, dtype=tbl.dtype)
        if e_idx.numel() > 0:
            if s != 1.0:
                e_vals = e_vals * s
            tbl.index_add_(0, e_idx, e_vals)
    return touched


def fetch_eval_windows(eval_spec: dict, auth_token=None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Fetch the exact deterministic held-out ``(inp, tgt)`` windows specified by the coordinator."""
    slice_slot = int(eval_spec["sliceSlot"]) if "sliceSlot" in eval_spec else int(eval_spec.get("seed", 0))
    ds = dataset.StreamingShardDataset(
        eval_spec.get("repoId", config.DATASET_REPO_ID),
        int(eval_spec["chunkIdx"]),
        int(eval_spec.get("subChunkSize", 10 * 1024 * 1024)),
        int(eval_spec.get("tokensPerSample", int(eval_spec.get("seqLen", 4096)) + 1)),
        slice_slot,
        auth_token,
        cohort_mode=False,
        token_bytes=int(eval_spec.get("tokenBytes", 2)),
    )
    if ds.data is None or ds.n <= 0:
        raise RuntimeError(f"Empty eval shard for chunk {eval_spec.get('chunkIdx')}")
    out = []
    for raw_idx in eval_spec["windowIndices"]:
        k = int(raw_idx) % ds.n
        start = k * ds.tps
        inp = torch.from_numpy(ds.data[start:start + ds.tps - 1].astype(np.int64, copy=True))
        tgt = torch.from_numpy(ds.data[start + 1:start + ds.tps].astype(np.int64, copy=True))
        out.append((inp, tgt))
    return out


def fetch_train_eval_windows(train_spec: dict, auth_token=None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Fetch the exact cohort-order probe windows from the trainer's assigned shard."""
    slice_slot = int(train_spec["sliceSlot"]) if "sliceSlot" in train_spec else int(train_spec.get("slot", 0))
    ds = dataset.StreamingShardDataset(
        train_spec.get("repoId", config.DATASET_REPO_ID),
        int(train_spec["chunkIdx"]),
        int(train_spec.get("subChunkSize", 10 * 1024 * 1024)),
        int(train_spec.get("tokensPerSample", int(train_spec.get("seqLen", 4096)) + 1)),
        slice_slot,
        auth_token,
        cohort_mode=bool(train_spec.get("cohortMode", True)),
        steps=int(train_spec.get("steps", 500)),
        bs=int(train_spec.get("batchSize", 2)),
        token_bytes=int(train_spec.get("tokenBytes", 2)),
    )
    if ds.data is None or ds.n <= 0:
        raise RuntimeError(f"Empty train-eval shard for chunk {train_spec.get('chunkIdx')}")
    out = []
    for pos in train_spec["windowIndices"]:
        if ds.cohort_mode:
            w = int(ds._cohort_windows(int(pos), 1)[0])
        else:
            w = int(pos) % ds.n
        start = w * ds.tps
        inp = torch.from_numpy(ds.data[start:start + ds.tps - 1].astype(np.int64, copy=True))
        tgt = torch.from_numpy(ds.data[start + 1:start + ds.tps].astype(np.int64, copy=True))
        out.append((inp, tgt))
    return out


def eval_windows_losses(model, windows: list[tuple[torch.Tensor, torch.Tensor]],
                        seq_len: int, ua: bool, ad) -> list[float]:
    """Compute per-window next-token cross-entropy losses in pure eval mode."""
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for inp, tgt in windows:
            x = inp.unsqueeze(0)
            y = tgt.unsqueeze(0)
            lo, _ = cross_entropy._fwl(model, x, y, seq_len, ua, ad, ls=1.0, preview=False)
            ce = getattr(model, "last_next_token_ce", None)
            val = float((ce if ce is not None else lo).detach().float().item())
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite verification loss ({val})")
            losses.append(val)
    return losses


def _download_bvd1(srv: str, h: dict, delta_meta: dict, se, emit) -> tuple[bytes, str]:
    url_path = str(delta_meta["url"])
    expected_sha = str(delta_meta.get("sha256") or "").strip().lower()
    expected_bytes = int(delta_meta.get("totalBytes") or 0)
    r = transport._get_with_failover(
        srv, url_path, headers=h, timeout=(15, 120), emit=emit, se=se, stream=True,
    )
    if r.status_code != 200:
        detail = transport._http_detail(r)
        try:
            r.close()
        except Exception:
            pass
        raise RuntimeError(f"GET {url_path} HTTP {r.status_code}: {detail}")
    buf = bytearray()
    hasher = hashlib.sha256()
    try:
        for chunk in r.iter_content(chunk_size=512 * 1024):
            if not chunk:
                continue
            if se.is_set():
                raise KeyboardInterrupt("Stop requested")
            buf.extend(chunk)
            hasher.update(chunk)
    finally:
        try:
            r.close()
        except Exception:
            pass
    if expected_bytes > 0 and len(buf) != expected_bytes:
        raise RuntimeError(f"Truncated BVD1 delta: got {len(buf):,}, expected {expected_bytes:,}")
    digest = hasher.hexdigest()
    if expected_sha and digest != expected_sha:
        raise RuntimeError(f"BVD1 SHA-256 mismatch: {digest[:12]} != {expected_sha[:12]}")
    return bytes(buf), digest


def _release_job(srv: str, h: dict, job_id: str, se, emit) -> None:
    try:
        transport._post_json_with_retry(
            f"{srv.rstrip('/')}/fl/verify/release",
            {"verifyJobId": job_id},
            h, emit, se, timeout=10, retries=2, srv=srv,
        )
    except Exception:
        pass


def run_verify_task(srv: str, h: dict, md: dict, se, emit, timing=None) -> bool:
    """Run one coordinator-dispatched `verify_delta` job end to end."""
    t0 = time.monotonic()
    job_id = str(md.get("verifyJobId") or "")
    eval_spec = md.get("eval") or {}
    train_spec = md.get("trainEval")
    delta_meta = md.get("delta") or {}
    wcfg = md.get("weights") or {}
    model_cfg = md.get("modelConfig") or {}
    rev = str(wcfg.get("revision") or "")
    seq_len = int(eval_spec.get("seqLen") or model_cfg.get("maxSeqLen") or 4096)
    timing_done = False
    timing_err = "verify_failed"

    if not client_enabled():
        emit("log", f"⏭️ [BROKER] Broker verification disabled locally; releasing {job_id}.")
        if job_id:
            _release_job(srv, h, job_id, se, emit)
        if timing is not None:
            timing.finish(ok=False, error="broker_verify_disabled")
        return False

    emit("status", "preparing")
    emit("log", f"🔎 [BROKER] Verifying sparse delta {job_id} ({eval_spec.get('windowCount', 0)} held-out windows"
                + (f" + {train_spec.get('windowCount', 0)} train probe windows" if train_spec else "")
                + f", rev={rev[:10]})...")

    model = iw = ie = None
    submitted = False
    try:
        # 1. Load pinned HF base weights (typically an instant local cache hit).
        need_engram = bool(config.ENGRAM_ACTIVE and int(md.get("engramParams") or 0) > 0)
        iw, ie = weights.fetch_weights_from_hf(md, se, emit)
        if iw is None or (need_engram and ie is None):
            raise RuntimeError("Incomplete Hugging Face base weights for broker verify")

        # 2. Download anonymized BVD1 sparse delta & fetch exact token windows.
        raw_bvd1, delta_sha = _download_bvd1(srv, h, delta_meta, se, emit)
        decoded = decode_bvd1(raw_bvd1)
        del raw_bvd1

        auth_tok = None
        auth_hdr = (h or {}).get("Authorization") or ""
        if auth_hdr.startswith("Bearer "):
            auth_tok = auth_hdr[7:].strip()
        eval_windows = fetch_eval_windows(eval_spec, auth_token=auth_tok)
        train_windows = fetch_train_eval_windows(train_spec, auth_token=auth_tok) if train_spec else None

        # 3. Build eager eval-only model (batch=1, no torch.compile warm-up, no optimizers).
        ua, ad = accel._pick_autocast(device_state.train_backend)
        prec_label = "bf16" if ua else "fp32"
        is_v17 = crowd_v17._is_v17_model_cfg(model_cfg)
        dn_kernel = "auto" if is_v17 else None
        model, _ = model_build.build_with_oom_retry(
            iw, ie, emit, bs=1, sl=seq_len,
            u8_override=False, act_bytes_override=(2 if ua else 4),
            predegrade=False, offload=False, cohort_mode=False, cc_bs=1,
            autocast=(ua, ad), model_cfg=model_cfg, deltanet_kernel=dn_kernel,
            allow_bf16_saved_acts=True, fallback_predegrade=False,
            compile_blocks=False,
        )
        iw = ie = None
        if model is None:
            raise RuntimeError("Could not build eval model for broker verify")

        # 4. Evaluate base model (using per-revision cache for matching held-out windows).
        eval_slot = int(eval_spec["sliceSlot"]) if "sliceSlot" in eval_spec else int(eval_spec.get("seed", 0))
        cache_key = (
            rev,
            int(eval_spec.get("chunkIdx", 0)),
            eval_slot,
            int(eval_spec.get("seed", 0)),
            tuple(int(i) for i in eval_spec.get("windowIndices", ())),
            (device_state.train_backend or "UNKNOWN").upper(),
            prec_label,
        )
        base_losses = _BASE_LOSS_CACHE.get(cache_key)
        if base_losses is not None:
            _BASE_LOSS_CACHE.move_to_end(cache_key)
            base_losses = list(base_losses)
        else:
            base_losses = eval_windows_losses(model, eval_windows, seq_len, ua, ad)
            _BASE_LOSS_CACHE[cache_key] = tuple(base_losses)
            while len(_BASE_LOSS_CACHE) > _BASE_LOSS_CACHE_MAX:
                _BASE_LOSS_CACHE.popitem(last=False)

        train_base_losses = (
            eval_windows_losses(model, train_windows, seq_len, ua, ad)
            if train_windows else None
        )

        # 5. Apply decoded sparse delta in-place and evaluate candidate.
        apply_decoded_delta_inplace(model, decoded, sign=1.0)
        cand_losses = eval_windows_losses(model, eval_windows, seq_len, ua, ad)
        train_cand_losses = (
            eval_windows_losses(model, train_windows, seq_len, ua, ad)
            if train_windows else None
        )

        eval_s = time.monotonic() - t0
        body = {
            "verifyJobId": job_id,
            "deltaSha256": delta_sha,
            "baseLosses": base_losses,
            "candLosses": cand_losses,
            "evalSeconds": round(eval_s, 3),
            "backend": (device_state.train_backend or "UNKNOWN").upper(),
            "precision": prec_label,
            "engine": f"pytorch/{hardware._accel_name()[:32]}",
        }
        if train_base_losses is not None and train_cand_losses is not None:
            body["trainBaseLosses"] = train_base_losses
            body["trainCandLosses"] = train_cand_losses

        r = transport._post_json_with_retry(
            f"{srv.rstrip('/')}/fl/verify/submit",
            body, h, emit, se, timeout=30, retries=3, srv=srv,
        )
        submitted = True
        d_ho = (sum(cand_losses) - sum(base_losses)) / max(1, len(base_losses))
        d_tr_msg = ""
        if train_base_losses and train_cand_losses:
            d_tr = (sum(train_cand_losses) - sum(train_base_losses)) / len(train_base_losses)
            d_tr_msg = f", dTrain={d_tr:+.5f}"
        if r.status_code == 200:
            res_json = {}
            try:
                res_json = r.json()
            except Exception:
                pass
            emit("log", f"✅ [BROKER] Verified {job_id} in {eval_s:.1f}s "
                        f"(dLoss={d_ho:+.5f}{d_tr_msg}, verdict={res_json.get('outcome', 'ok')})")
            if timing is not None:
                timing.finish(ok=True)
                timing_done = True
            return True
        timing_err = f"verify_submit_http_{r.status_code}"
        emit("log", f"⚠️ [BROKER] Submit {job_id} returned HTTP {r.status_code}: {transport._http_detail(r)}")
        return False
    except (KeyboardInterrupt, errors.AuthRejected, errors.CoordinatorRejected) as exc:
        timing_err = type(exc).__name__
        if job_id and not submitted:
            _release_job(srv, h, job_id, se, emit)
        raise
    except Exception as exc:
        timing_err = type(exc).__name__
        emit("log", f"⚠️ [BROKER] Verification {job_id} failed ({exc}); releasing lease")
        if job_id and not submitted:
            _release_job(srv, h, job_id, se, emit)
        return False
    finally:
        model = iw = ie = None
        gc.collect()
        heap._trim_heap()
        accel._clear_accel_cache(device_state.train_device)
        try:
            hf_cache.prune_hf_cache()
        except Exception:
            pass
        if timing is not None and not timing_done:
            timing.finish(ok=False, error=timing_err)
