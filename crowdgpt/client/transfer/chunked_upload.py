"""Chunked submission of a delta file."""
import math, os, time
import requests

from crowdgpt.client.core import config
from crowdgpt.client.transfer import transport


def _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size):
    total = os.path.getsize(delta_path); chunks = max(1, math.ceil(total / chunk_size)); checksum = transport._sha256_file(delta_path)
    init_payload = {**meta, "totalBytes": total, "chunkSize": chunk_size, "chunks": chunks, "checksum": checksum}
    emit("log", f"Initializing chunked upload: {chunks} chunks, {total / (1024 * 1024):.1f} MB total")
    r = transport._post_json_with_retry(f"{srv}/fl/submit/init", init_payload, h, emit, se, timeout=60, retries=4, srv=srv)
    if r.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
    if not 200 <= r.status_code < 300: return r
    j = r.json(); upload_id = j.get("uploadId")
    if not upload_id: raise RuntimeError("Server did not return uploadId")
    for idx in range(chunks):
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        start = idx * chunk_size; end = min(total, start + chunk_size)
        with open(delta_path, 'rb') as f: f.seek(start); part = f.read(end - start)
        part_sha = transport._sha256_hex(part); attempt = 0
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
    return transport._post_json_with_retry(f"{srv}/fl/submit/finalize", {"uploadId": upload_id}, h, emit, se, timeout=900, retries=2, srv=srv)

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
