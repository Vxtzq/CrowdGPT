"""Delta upload: chunked submit and the single background uploader."""
import gc, math, os, threading, time
import requests

from ..core import config
from . import network


def _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size):
    total = os.path.getsize(delta_path); chunks = max(1, math.ceil(total / chunk_size)); checksum = network._sha256_file(delta_path)
    init_payload = {**meta, "totalBytes": total, "chunkSize": chunk_size, "chunks": chunks, "checksum": checksum}
    emit("log", f"Initializing chunked upload: {chunks} chunks, {total / (1024 * 1024):.1f} MB total")
    r = network._post_json_with_retry(f"{srv}/fl/submit/init", init_payload, h, emit, se, timeout=60, retries=4, srv=srv)
    if r.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
    if not 200 <= r.status_code < 300: return r
    j = r.json(); upload_id = j.get("uploadId")
    if not upload_id: raise RuntimeError("Server did not return uploadId")
    for idx in range(chunks):
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        start = idx * chunk_size; end = min(total, start + chunk_size)
        with open(delta_path, 'rb') as f: f.seek(start); part = f.read(end - start)
        part_sha = network._sha256_hex(part); attempt = 0
        while True:
            try:
                rr = requests.post(f"{srv}/fl/submit/chunk?uploadId={upload_id}&index={idx}", data=part, headers={**h, "Content-Type": "application/octet-stream", "X-Chunk-Sha256": part_sha}, timeout=300)
                if rr.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
                rr.raise_for_status(); break
            except KeyboardInterrupt: raise
            except Exception as e:
                if "CHUNK_TOO_LARGE" in str(e): raise
                if getattr(e, "response", None) is not None and e.response.status_code == 429:
                    retry_after = int(e.response.headers.get("Retry-After", "60"))
                    emit("log", f"⏳ Server rate-limited chunk {idx+1}/{chunks}; waiting {retry_after}s"); time.sleep(min(retry_after, 3600)); continue
                attempt += 1
                if se.is_set() or attempt >= config.MAX_CHUNK_RETRY: raise
                emit("log", f"Chunk {idx + 1}/{chunks} retry {attempt}: {e}"); time.sleep(min(20, 2 ** attempt))
        emit("overlay_progress", {"done": end, "total": total}); emit("log", f"  ✓ chunk {idx + 1}/{chunks} ({end / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    emit("log", "Finalizing chunked upload...")
    return network._post_json_with_retry(f"{srv}/fl/submit/finalize", {"uploadId": upload_id}, h, emit, se, timeout=900, retries=2, srv=srv)

def chunked_submit_delta(srv, h, delta_path, meta, emit, se):
    chunk_size = config.UPLOAD_CHUNK_BYTES
    while True:
        try: return _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size)
        except Exception as e:
            msg = str(e)
            if ("CHUNK_TOO_LARGE" in msg or "413" in msg) and chunk_size > 8 * 1024 * 1024:
                chunk_size = max(8 * 1024 * 1024, chunk_size // 2)
                emit("log", f"Chunk too large. Reducing to {chunk_size / (1024 * 1024):.0f} MB and retrying."); continue
            raise

# ---- v3.1: background uploader (max 1 upload in flight; training continues meanwhile) ----
_upload_lock = threading.Lock()
_upload_thread = None
# Set only while the single background uploader runs, so the upload function
# keeps its existing call signature (and its tests stay honest).
_upload_timing = None
# Task id of the delta the uploader is working on. The coordinator re-serves a task to a client until that
# client's delta has landed, so without this guard a client would retrain the very same task while uploading it.
_inflight_task_id = None
# Uploads are aborted only on a real hard shutdown, never by pause/Stop: a
# paused training loop must not kill a POST that already owns a finished round.
_UPLOAD_ABORT = threading.Event()

def _upload_active():
    t = _upload_thread
    return bool(t is not None and t.is_alive())

def _wait_for_upload(se, emit=None, poll=0.5, hb=None):
    """Block until the in-flight upload (if any) finishes. Returns False if stopped (or refused, via hb) first."""
    announced = False
    while _upload_active():
        # A training pause/Stop must not cancel an upload; only a coordinator
        # refusal makes this round's delta not worth writing.
        if hb is not None and hb.rejected is not None: return False
        if emit is not None and not announced:
            emit('log', "⏳ Previous upload still in progress; this round's delta will upload right after it."); emit('status', 'waiting'); announced = True
        time.sleep(poll)
    return True

def _bg_emit(emit):
    """The uploader must not touch the live training UI: no overlay, no status changes."""
    def _e(ev, *a, **k):
        if ev in ('overlay_show', 'overlay_progress', 'overlay_hide', 'status'): return
        return emit(ev, *a, **k)
    return _e

def _submit_delta_background(srv, h, delta_path, delta_size, meta, emit, se, hb=None, timing=None):
    global _upload_thread, _inflight_task_id
    # Only one upload at a time: if the previous one is still running, hold this (already written) delta until it is done.
    # The previous upload itself is never cancelled here. A refusal (hb) before the hand-over discards this delta.
    if not _wait_for_upload(se, emit, hb=hb) or (hb is not None and not hb.commit()):
        emit('log', "Coordinator refused this client; delta discarded, no upload." if hb is not None and hb.rejected is not None
             else "Stopped while waiting to upload; delta discarded.")
        try: os.unlink(delta_path)
        except OSError: pass
        if timing is not None: timing.finish(ok=False, error="upload_not_started")
        return False
    with _upload_lock:
        _tid_up = (meta or {}).get("taskId")
        def _run():
            global _upload_timing, _inflight_task_id
            ok = False
            _upload_timing = timing
            try:
                ok = _upload_delta_file(srv, h, delta_path, delta_size, meta, _bg_emit(emit), _UPLOAD_ABORT)
            except BaseException as e:
                try: emit('log', f"Upload failed: {e}")
                except Exception: pass
                try: os.unlink(delta_path)
                except OSError: pass
            finally:
                _upload_timing = None
                if _inflight_task_id == _tid_up: _inflight_task_id = None
                if timing is not None: timing.finish(ok=ok, error=None if ok else "upload_failed")
        _inflight_task_id = _tid_up
        _upload_thread = threading.Thread(target=_run, daemon=True, name="crowdgpt-upload")
        _upload_thread.start()
    return True

def _join_upload(se=None, timeout=None):
    """Wait for the background upload at shutdown / before a restart.

    ``se`` is accepted for call-site compatibility but deliberately does not
    abort the wait: on quit it is already set, and returning early can kill a
    half-written POST and leak the delta file. ``timeout=None`` waits as long as
    the upload takes (callers pass a cap only when the user is quitting).
    """
    t = _upload_thread
    if t is None: return
    end = None if timeout is None else time.time() + timeout
    while t.is_alive():
        if end is not None and time.time() > end: return
        t.join(0.5)

def _upload_delta_file(srv, h, delta_path, delta_size, meta, emit, se):
    """Upload one finished delta file and delete it. Runs in the background uploader thread."""
    global _upload_timing
    upload_size_mb = delta_size / (1024 * 1024)
    emit('log', f"⬆️ Uploading {upload_size_mb:.1f} MB delta to server (in background)...")
    r = None
    accepted = False
    started = time.monotonic()
    timing = _upload_timing
    try:
        if delta_size <= config.MAX_DIRECT_UPLOAD_BYTES:
            r = None
            for attempt in range(3):
                try:
                    with open(delta_path, 'rb') as f: body = f.read()
                    _hdr = {"Content-Type": "application/octet-stream", **h}
                    if meta.get("deltaCodec", "off") != "ngd1":
                        _hdr["Content-Encoding"] = "gzip"
                    r = requests.post(f"{srv}/fl/submit", headers=_hdr, data=body, timeout=600); body = None
                    if r.status_code in (413, 429, 500, 502, 503, 504):
                        r = chunked_submit_delta(srv, h, delta_path, meta, emit, se)
                    break
                except Exception as e:
                    body = None
                    if attempt == 2:
                        emit('log', f"Direct submit failed: {e}; trying chunked upload")
                        r = chunked_submit_delta(srv, h, delta_path, meta, emit, se)
                    else:
                        time.sleep(2 ** attempt)
        else: r = chunked_submit_delta(srv, h, delta_path, meta, emit, se)
        if r is not None and r.status_code == 200:
            try: j = r.json()
            except Exception: j = {}
            if j.get("duplicate"): emit("log", f"⏭️ Not counted by server ({j.get('reason','duplicate')})")
            else:
                emit("log", "✅ Submitted successfully!")
                accepted = True
        elif r is not None:
            code = r.status_code; detail = network._http_detail(r)
            if code == 401:
                if network._auth_really_rejected(srv, h, emit):
                    emit("log", f"❌ Round lost — the server refused your session during the upload (HTTP 401): {detail}. You stay signed in.")
                else:
                    emit("log", f"❌ Round lost — upload got HTTP 401 but your session is still valid (proxy hiccup?): {detail}")
            elif code == 403:
                emit("log", f"❌ Round lost — coordinator rejected the upload (HTTP 403): {detail or 'forbidden'}")
            elif code == 426:
                emit("log", f"❌ Round lost — client update required (HTTP 426): {detail or 'update the client'}")
            else:
                emit("log", f"❌ Round lost — submit failed (HTTP {code}): {detail}")
    except Exception as e: emit("log", f"Upload failed: {e}")
    finally:
        try: os.unlink(delta_path)
        except OSError: pass
        gc.collect()
        if timing is not None:
            timing.phase(
                "upload",
                time.monotonic() - started,
                bytes=delta_size,
                tokens=int(meta.get("tokensProcessed") or 0),
                ok=accepted,
            )
    return accepted
