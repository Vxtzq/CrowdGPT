"""Chunked submission of a delta file."""
import io, math, os, time
import requests

from crowdgpt.client.core import config, errors
from crowdgpt.client.transfer import transport

MAX_UPLOAD_RESTARTS = 3   # new uploads started because the coordinator forgot the one in progress


class _UploadForgotten(Exception): pass   # 404 on a chunk: open uploads don't survive a coordinator restart


def _is_gateway_error(r):
    """A 429/5xx from the proxy in front of the coordinator. A refusal the coordinator stored for the
    upload can be a 5xx too, but it always comes as JSON with a "detail"."""
    if r.status_code != 429 and r.status_code < 500: return False
    try: return "detail" not in r.json()
    except Exception: return True

def _is_busy_refusal(r):
    """A "Server busy" (503) or rate limit (429) the background finalize stored for the upload. The
    coordinator keeps the upload open with its chunks, and a new async finalize starts it again."""
    if r.status_code not in (429, 503): return False
    try: detail = r.json().get("detail")
    except Exception: return False
    return r.status_code == 429 or detail == "Server busy"

def _await_async_finalize(srv, h, upload_id, task_id, emit, se):
    """Poll /fl/submit/status on the node that took the chunks until the async finalize lands.

    Only that node knows the upload, so polling deliberately does not fail over.
    Returns the terminal response (200 result, or the stored refusal). A stored "Server busy" or 429
    is not final: the upload is still open there, so it is finalized again after a wait. The coordinator already has the
    whole delta, so a poll that gets no answer in time leaves the upload unconfirmed, not lost."""
    deadline = time.monotonic() + config.SUBMIT_TRANSIENT_BUDGET_S
    told = False
    while True:
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        try:
            r = requests.get(f"{srv}/fl/submit/status", headers=h,
                             params={"uploadId": upload_id, "taskId": task_id}, timeout=30)
            if _is_gateway_error(r): raise RuntimeError(f"HTTP {r.status_code} {transport._http_detail(r)}".rstrip())
        except Exception as e:
            if time.monotonic() >= deadline:
                raise errors.UploadUnconfirmed(f"no answer about the background finalize for {config.SUBMIT_TRANSIENT_BUDGET_S // 60} min (last: {e})")
            emit("log", f"Finalize poll retry: {e}")
            if se.wait(5): raise KeyboardInterrupt("Stop requested")
            continue
        if r.status_code == 202:
            if time.monotonic() >= deadline:
                raise errors.UploadUnconfirmed(f"the server was still finalizing it after {config.SUBMIT_TRANSIENT_BUDGET_S // 60} min")
            if not told:
                emit("log", "⏳ Server is finishing the upload in the background; waiting for its result...")
                told = True
            if se.wait(5): raise KeyboardInterrupt("Stop requested")
            continue
        if _is_busy_refusal(r):
            while _is_busy_refusal(r):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise errors.UploadUnconfirmed(f"the server was still too busy to finish it after {config.SUBMIT_TRANSIENT_BUDGET_S // 60} min")
                try: retry_after = max(1, int(r.headers.get("Retry-After", "30")))
                except (TypeError, ValueError, AttributeError): retry_after = 30
                wait_s = min(retry_after, 600, max(1, math.ceil(left)))
                emit("log", f"⏳ The server was too busy to finish the upload (HTTP {r.status_code}); asking again in {wait_s}s")
                if se.wait(wait_s): raise KeyboardInterrupt("Stop requested")
                r = _finalize_chunked_upload(srv, h, upload_id, emit, se, task_id=task_id)
            if r.status_code == 202: continue
        return r

def _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size):
    total = os.path.getsize(delta_path); chunks = max(1, math.ceil(total / chunk_size)); checksum = transport._sha256_file(delta_path)
    init_payload = {**meta, "totalBytes": total, "chunkSize": chunk_size, "chunks": chunks, "checksum": checksum}
    emit("log", f"Initializing chunked upload: {chunks} chunks, {total / (1024 * 1024):.1f} MB total")
    r = transport._post_json_with_retry(f"{srv}/fl/submit/init", init_payload, h, emit, se, timeout=60, retries=4, srv=srv, budget_s=config.SUBMIT_TRANSIENT_BUDGET_S)
    if r.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
    if not 200 <= r.status_code < 300: return r
    j = r.json(); upload_id = j.get("uploadId")
    if not upload_id: raise RuntimeError("Server did not return uploadId")
    # Only the coordinator that answered init knows this upload, and failover may have moved off `srv`.
    answered_by = getattr(r, "url", None) or ""
    if answered_by.endswith("/fl/submit/init"): srv = answered_by.removesuffix("/fl/submit/init")
    for idx in range(chunks):
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        start = idx * chunk_size; end = min(total, start + chunk_size)
        with open(delta_path, 'rb') as f: f.seek(start); part = f.read(end - start)
        part_sha = transport._sha256_hex(part); attempt = 0; chunk_deadline = time.monotonic() + config.SUBMIT_TRANSIENT_BUDGET_S
        while True:
            try:
                rr = requests.post(f"{srv}/fl/submit/chunk?uploadId={upload_id}&index={idx}", data=io.BytesIO(part), headers={**h, "Content-Type": "application/octet-stream", "X-Chunk-Sha256": part_sha}, timeout=300)
                if rr.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
                if rr.status_code == 404: raise _UploadForgotten(f"chunk {idx + 1}/{chunks}: HTTP 404 {transport._http_detail(rr)}")
                if rr.status_code == 403: return rr   # banned, or not the owner: the caller reports it, as for init
                rr.raise_for_status(); break
            except (KeyboardInterrupt, _UploadForgotten): raise
            except Exception as e:
                if "CHUNK_TOO_LARGE" in str(e): raise
                if getattr(e, "response", None) is not None and e.response.status_code == 429:
                    try: retry_after = max(1, int(e.response.headers.get("Retry-After", "60")))
                    except (TypeError, ValueError): retry_after = 60
                    # A rate limit counts against the same budget as any other transient error on this chunk.
                    left = chunk_deadline - time.monotonic()
                    if left <= 0: raise
                    wait_s = min(retry_after, 3600, max(1, math.ceil(left)))
                    emit("log", f"⏳ Server rate-limited chunk {idx+1}/{chunks}; waiting {wait_s}s")
                    if se.wait(wait_s): raise KeyboardInterrupt("Stop requested")
                    continue
                attempt += 1
                if se.is_set() or time.monotonic() >= chunk_deadline: raise
                emit("log", f"Chunk {idx + 1}/{chunks} retry {attempt}: {e}")
                if se.wait(min(30, 2 ** attempt)): raise KeyboardInterrupt("Stop requested")
        emit("overlay_progress", {"done": end, "total": total}); emit("log", f"  ✓ chunk {idx + 1}/{chunks} ({end / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    emit("log", "Finalizing chunked upload...")
    # taskId lets the coordinator answer "already submitted" when this finalize is a retry of one whose
    # response was lost after the delta landed. "async" asks it to finish in the background and answer
    # 202 so the wait is not cut by the proxy timeout; older coordinators ignore the flag and answer
    # synchronously, which the 202 check below passes through.
    r = _finalize_chunked_upload(srv, h, upload_id, emit, se, task_id=meta.get("taskId"))
    if r.status_code == 202:
        return _await_async_finalize(srv, h, upload_id, meta.get("taskId"), emit, se)
    return r

def _finalize_chunked_upload(srv, h, upload_id, emit, se, clock=time.monotonic, task_id=None):
    """POST /fl/submit/finalize. Once an attempt has gone unanswered (5xx, timeout, dropped
    connection), the coordinator may still be working on it: a 409 then means "wait", and a 404
    means it no longer knows the upload, so neither is reported as a lost round."""
    url = f"{srv}/fl/submit/finalize"
    payload = {"uploadId": upload_id, "async": True}
    if task_id is not None:
        payload["taskId"] = task_id
    unanswered = 0; deadline = None; told = False
    while True:
        try:
            r = transport._post_json_with_retry(url, payload, h, emit, se, timeout=900, retries=1, srv=srv,
                                                quiet=(404, 409) if unanswered else ())
        except KeyboardInterrupt: raise
        except Exception as e:
            unanswered += 1
            if deadline is None: deadline = clock() + config.FINALIZE_PENDING_WAIT_S
            if clock() >= deadline:
                raise errors.UploadUnconfirmed(f"no answer to finalize for {config.FINALIZE_PENDING_WAIT_S // 60} min (last: {e})")
            emit("log", f"Finalize retry {unanswered}: {e}")
            if se.wait(min(config.FINALIZE_PENDING_POLL_S, 2 ** unanswered)): raise KeyboardInterrupt("Stop requested")
            continue
        if unanswered and r.status_code == 409:
            if clock() >= deadline:
                raise errors.UploadUnconfirmed(f"the server was still finalizing it after {config.FINALIZE_PENDING_WAIT_S // 60} min")
            if not told:
                emit("log", f"⏳ The server is still finalizing this upload from the attempt that timed out; "
                            f"checking every {config.FINALIZE_PENDING_POLL_S}s for up to {config.FINALIZE_PENDING_WAIT_S // 60} min")
                told = True
            if se.wait(config.FINALIZE_PENDING_POLL_S): raise KeyboardInterrupt("Stop requested")
            continue
        if unanswered and r.status_code == 404:
            raise errors.UploadUnconfirmed("the coordinator no longer knows this upload: the attempt that timed out "
                                           "most likely finished it, unless the server restarted in between")
        return r

def chunked_submit_delta(srv, h, delta_path, meta, emit, se):
    chunk_size = config.UPLOAD_CHUNK_BYTES; restarts = 0
    while True:
        try: return _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size)
        except errors.UploadUnconfirmed: raise
        except _UploadForgotten as e:
            restarts += 1
            if restarts > MAX_UPLOAD_RESTARTS: raise
            emit("log", f"The coordinator no longer knows this upload ({e}). Starting it again ({restarts}/{MAX_UPLOAD_RESTARTS}).")
        except Exception as e:
            msg = str(e)
            if "CHUNK_TOO_LARGE" in msg and chunk_size > 8 * 1024 * 1024:
                chunk_size = max(8 * 1024 * 1024, chunk_size // 2)
                emit("log", f"Chunk too large. Reducing to {chunk_size / (1024 * 1024):.0f} MB and retrying."); continue
            raise
