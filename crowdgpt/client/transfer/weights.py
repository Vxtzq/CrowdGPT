"""Base-weight and task download, the content-addressed weight cache and Hugging Face cache pruning."""
import gc, json, logging, os, re, shutil, struct, sys, threading, time
from contextlib import contextmanager
from pathlib import Path
import requests
import torch

from ..core import launcher, errors, config, storage
from . import network, upload

try:
    import msvcrt
except Exception:
    msvcrt = None

log = logging.getLogger("client")


MAX_CACHED_REVISIONS = 1; MAX_HF_CACHE_GB = 6.0; STALE_PART_AGE_SEC = 60 * 60; STALE_BAK_AGE_SEC = 24 * 60 * 60
# A half-open download must not stall a training round for an hour. The
# existing .part/Range resume path handles the retry after a short timeout.
STREAM_CONNECT_TIMEOUT = 15; STREAM_READ_TIMEOUT = 120

def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try: total += p.stat().st_size
                except Exception: pass
    except Exception: pass
    return total

def _safe_rmtree(path: Path):
    try:
        if path.is_dir(): shutil.rmtree(path, ignore_errors=True)
    except Exception: pass

def prune_hf_cache(keep_revision: str = None, log_fn=None):
    """v2.9: weights live in hf_weights/blobs/<role>__<sha256>__<size>.safetensors (content-addressed).
    Keep the newest MAX_CACHED_REVISIONS file per role; legacy per-revision folders (<= v2.8) are removed."""
    def _log(msg):
        if log_fn is not None:
            try: log_fn(msg)
            except Exception: pass
        log.info(msg)
    try:
        hf_root = storage.CHECKPOINT_DIR / "hf_weights"
        if hf_root.is_dir():
            for p in list(hf_root.iterdir()):
                if p.is_dir() and p.name != "blobs":
                    sz = _dir_size_bytes(p); _safe_rmtree(p); _log(f"[cache] removed legacy revision folder {p.name} ({sz/1024**2:.0f} MB)")
            blobs = hf_root / "blobs"
            if blobs.is_dir():
                groups = {}
                for f in blobs.glob("*.safetensors"): groups.setdefault(f.name.split("__", 1)[0], []).append(f)
                for role, fs in groups.items():
                    fs.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
                    for f in fs[MAX_CACHED_REVISIONS:]:
                        try: sz = f.stat().st_size; f.unlink(); _log(f"[cache] pruned old {role} weights ({sz/1024**2:.0f} MB)")
                        except Exception: pass
                files = sorted(blobs.glob("*.safetensors"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
                total = sum(f.stat().st_size for f in files if f.exists()); cap = int(MAX_HF_CACHE_GB * 1024**3)
                while total > cap and len(files) > 1:
                    victim = files.pop(0)
                    try: sz = victim.stat().st_size; victim.unlink(); total -= sz; _log(f"[cache] pruned {victim.name} for size cap ({sz/1024**2:.0f} MB)")
                    except Exception: pass
            try:
                if hf_root.is_dir() and not any(hf_root.iterdir()): hf_root.rmdir()
            except Exception: pass
        now = time.time()
        try:
            for part in storage.CHECKPOINT_DIR.rglob("*.part"):
                try:
                    if now - part.stat().st_mtime > STALE_PART_AGE_SEC: part.unlink(); _log(f"[cache] removed stale {part.name}")
                except Exception: pass
        except Exception: pass
        try:
            if not upload._upload_active():
                for f in storage._state_dir().glob("delta-*.gz"):       # a --gpu worker's deltas live in its own folder
                    try:
                        if now - f.stat().st_mtime > STALE_PART_AGE_SEC: f.unlink(); _log(f"[cache] removed stale {f.name}")
                    except Exception: pass
        except Exception: pass
        try:
            here = launcher.CLIENT_FILE.resolve().parent
            for pat in ("*.bak", "*.new"):
                for f in here.glob(pat):
                    try:
                        if now - f.stat().st_mtime > STALE_BAK_AGE_SEC: f.unlink(); _log(f"[cache] removed stale {f.name}")
                    except Exception: pass
        except Exception: pass
    except Exception as e: log.warning(f"[cache] prune failed: {e}")

def _weight_cache_path(revision, filename):
    rev = str(revision or "main").strip().replace("/", "_").replace("\\", "_")
    d = storage.CHECKPOINT_DIR / "hf_weights" / rev; d.mkdir(parents=True, exist_ok=True); return d / filename

# The background prefetch and the next round can download the same blob; they must not
# append to one .part file together, and cleanup must not delete a partial that is in use.
_DOWNLOAD_LOCKS = {}
_DOWNLOAD_LOCKS_GUARD = threading.Lock()


@contextmanager
def _cross_process_lock(lock_path, stop_evt=None, poll_s=0.2):
    """Advisory cross-process file lock so two local --gpu workers never download the same
    2 GB weight blob concurrently. Uses os.open (not builtins.open) and honors stop_evt."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        if sys.platform == "win32" and msvcrt is not None:
            if os.fstat(fd).st_size == 0:
                try:
                    os.write(fd, b"0")
                except OSError:
                    pass
            while True:
                if stop_evt is not None and stop_evt.is_set():
                    raise KeyboardInterrupt("Stop requested")
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                except OSError:
                    if stop_evt is not None:
                        if stop_evt.wait(poll_s):
                            raise KeyboardInterrupt("Stop requested")
                    else:
                        time.sleep(poll_s)
        else:
            try:
                import fcntl
            except ImportError:
                fcntl = None
            if fcntl is not None:
                while True:
                    if stop_evt is not None and stop_evt.is_set():
                        raise KeyboardInterrupt("Stop requested")
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                        break
                    except BlockingIOError:
                        if stop_evt is not None:
                            if stop_evt.wait(poll_s):
                                raise KeyboardInterrupt("Stop requested")
                        else:
                            time.sleep(poll_s)
        yield
    finally:
        if acquired:
            try:
                if sys.platform == "win32" and msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except Exception:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _download_file_with_progress(url, dest, emit, stop_evt, expected_size=None, label="file"):
    with _DOWNLOAD_LOCKS_GUARD: lock = _DOWNLOAD_LOCKS.setdefault(Path(dest), threading.Lock())
    with lock:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _cross_process_lock(dest.with_name(dest.name + ".lock"), stop_evt):
            expected = int(expected_size) if expected_size is not None else None
            if dest.exists():
                sz = dest.stat().st_size
                if expected is not None and sz == expected: return dest
                if expected is None and sz > 10_000_000: return dest
                try: dest.unlink()
                except Exception: pass
            # The lock above serialises processes sharing one cache so a second --gpu worker
            # reuses the finished blob instead of downloading 2 GB twice; each worker still
            # writes into its own .gpu-<tag>.part for crash-safe resumption.
            tmp = dest.with_suffix(dest.suffix + storage._PART_SUFFIX)
            last_err = None
            for attempt in range(3):
                if stop_evt.is_set(): raise KeyboardInterrupt("Stop requested")
                try: done = tmp.stat().st_size if tmp.exists() else 0
                except OSError: done = 0
                if expected is not None and done > expected:
                    # Stale/oversized fragment; a Range request would be unsatisfiable.
                    try: tmp.unlink()
                    except Exception: pass
                    done = 0
                if expected is not None and done == expected:
                    os.replace(tmp, dest); return dest
                try:
                    hdrs = {"Range": f"bytes={done}-"} if done > 0 else {}
                    r = requests.get(url, headers=hdrs, stream=True, timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT), allow_redirects=True)
                    if r.status_code == 416:
                        if expected is not None and done >= expected:
                            os.replace(tmp, dest); return dest
                        try: tmp.unlink()
                        except Exception: pass
                        done = 0
                        r.raise_for_status()
                    if r.status_code not in (200, 206): r.raise_for_status()
                    append = r.status_code == 206 and done > 0
                    if not append: done = 0  # server ignored Range (or we had nothing): rewrite
                    remaining = int(r.headers.get("content-length", 0) or 0)
                    total = expected if expected is not None else done + remaining
                    last_emit = 0.0
                    with open(tmp, "ab" if append else "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if stop_evt.is_set(): raise KeyboardInterrupt("Stop requested")
                            if not chunk: continue
                            f.write(chunk); done += len(chunk); now = time.time()
                            if now - last_emit > 0.25: emit("overlay_progress", {"done": done, "total": total}); last_emit = now
                    if expected is not None and done != expected: raise RuntimeError(f"Size mismatch for {label}: got {done}, expected {expected}")
                    os.replace(tmp, dest); return dest
                except KeyboardInterrupt:
                    # Keep the partial file so a later run can resume from it.
                    raise
                except Exception as e:
                    last_err = e
                    if attempt < 2: emit("log", f"Download retry {attempt + 1} for {label}: {e}"); time.sleep(5 * (attempt + 1))
            raise RuntimeError(f"Failed to download {label}: {last_err}")

def _load_safetensors_flat(path, expected_numel, label="weights"):
    try: from safetensors.torch import load_file
    except ImportError as e: raise RuntimeError("Missing dependency: safetensors.") from e
    tensors = load_file(str(path))
    if "weights" in tensors: t = tensors["weights"]
    elif "flat" in tensors: t = tensors["flat"]
    elif len(tensors) == 1: t = next(iter(tensors.values()))
    else: raise RuntimeError(f"{label}: cannot identify tensor key.")
    t = t.contiguous().reshape(-1)
    if t.dtype not in (torch.bfloat16, torch.float32): t = t.to(torch.float32)
    del tensors; gc.collect()
    if t.numel() != int(expected_numel): raise RuntimeError(f"{label} size mismatch: got {t.numel()}, expected {expected_numel}.")
    return t

def fetch_task(srv, h, prec, se, emit, hb=None):
    while not se.is_set() and (not hb or not hb.should_stop()):
        try:
            emit('status', 'downloading')
            emit('overlay_show', {'title_key': 'dl_weights', 'indeterminate': False})
            req_headers = {**(h or {}), **network._hardware_headers()}
            r = network._get_with_failover(srv, f"/fl/task?format={prec}", headers=req_headers,
                                   timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT),
                                   emit=emit, se=se, stream=True)
            if r.status_code == 401:
                r.close()
                if not network._auth_really_rejected(srv, h, emit):
                    emit('overlay_hide', {})
                    emit('log', "⚠️ HTTP 401 on the weights download, but your session is still valid on the server (proxy hiccup?). Retrying...")
                    se.wait(10); continue
                emit('overlay_hide', {}); network._wait_auth_rejected(se, emit); continue
            if r.status_code == 403:
                detail = network._http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"⛔ coordinator rejected the task request (403): {detail or 'forbidden'}")
                emit('login_error', {'code': 'forbidden'})
                raise errors.CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            if r.status_code == 426:
                detail = network._http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"⬆️ update required by the coordinator: {detail or 'update the client'}")
                raise errors.CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            if r.status_code != 200:
                detail = network._http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"[wait] /fl/task HTTP {r.status_code}" + (f": {detail}" if detail else "") + " — retrying in 10s")
                time.sleep(10); continue
            if r.headers.get("X-Status") == "wait":
                pool_fill = r.headers.get("X-Pool-Fill")
                pool_size_hdr = r.headers.get("X-Pool-Size")
                r.close(); emit('overlay_hide', {})
                if pool_fill:
                    msg = f"⏳ Pool matchmaking {pool_fill}"
                    if pool_size_hdr: msg += f"/{pool_size_hdr}"
                    emit('log', msg + " (waiting for peers)")
                for _ in range(10):
                    if se.is_set() or (hb and hb.should_stop()): return None, None
                    time.sleep(1)
                continue
            cl_total = int(r.headers.get('content-length', 0) or 0)
            total = cl_total if cl_total > 0 else config.EXPECTED_WEIGHT_BYTES
            # One buffer, no list + join + full-payload slice: the inline
            # payload is ~1.9 GiB, and the old path held two copies at once.
            buf = bytearray(); done = 0; last = 0.0
            for chunk in r.iter_content(chunk_size=512 * 1024):
                if not chunk: continue
                if se.is_set() or (hb and hb.should_stop()):
                    r.close()
                    # A heartbeat "task gone / round ended" is not a user stop. Raising
                    # KeyboardInterrupt here made the caller set stop_event and go idle until
                    # Start was pressed again — which is what parked clients for hours when a
                    # round ended mid-download. Only se means the user asked to stop; a round
                    # that ended just returns None, and the caller starts the next cycle.
                    if se.is_set(): raise KeyboardInterrupt("Stop requested")
                    emit('log', "Round ended while downloading weights; asking for the next task.")
                    return None, None
                buf.extend(chunk); done += len(chunk)
                now = time.time()
                if now - last > 0.25:
                    emit('overlay_progress', {'done': done, 'total': total}); last = now
            r.close()
            emit('overlay_progress', {'done': done, 'total': total}); emit('overlay_hide', {}); emit('status', 'preparing')
            if len(buf) < 4:
                emit('log', f"/fl/task returned only {len(buf)} bytes; retrying"); time.sleep(5); continue
            ml = struct.unpack('<I', buf[:4])[0]
            if 4 + ml > len(buf):
                emit('log', f"Truncated header; retrying"); time.sleep(5); continue
            md = json.loads(bytes(buf[4:4 + ml]).decode()); wb = memoryview(buf)[4 + ml:]
            emit('log', f"/fl/task inline: metadata OK, weights={len(wb):,} bytes")
            if len(wb) < config.EXPECTED_WEIGHT_BYTES:
                emit('log', f"⚠️ inline truncated at {len(wb):,}; retrying"); time.sleep(10); continue
            return md, wb
        except (errors.AuthRejected, errors.CoordinatorRejected):
            raise
        except KeyboardInterrupt:
            raise
        except Exception as e:
            emit('overlay_hide', {})
            if se.is_set() or (hb and hb.should_stop()): return None, None
            emit('log', f"Task fetch failed: {e}")
            time.sleep(15)
    return None, None      # stop requested or the round already ended: the caller unpacks (metadata, weights)


# =================== LOSS / TRAINING ===================

def _hf_head_identity(url):
    """(content_id, size) of a Hugging Face file WITHOUT following the CDN redirect.
    HF answers the resolve URL with X-Linked-Etag (= sha256 of the LFS file) and X-Linked-Size, so this
    is a tiny request that tells us whether the bytes changed, whatever the commit sha says."""
    try:
        r = requests.head(url, allow_redirects=False, timeout=15)
        cid = r.headers.get("X-Linked-Etag") or r.headers.get("ETag") or ""
        cid = re.sub(r"[^0-9A-Za-z]", "", cid.replace("W/", ""))[:64] or None
        sz = r.headers.get("X-Linked-Size") or (r.headers.get("Content-Length") if r.status_code == 200 else None)
        return cid, (int(sz) if sz and str(sz).isdigit() else None)
    except Exception: return None, None

def _weight_blob_path(role, cid, size, revision):
    d = storage.CHECKPOINT_DIR / "hf_weights" / "blobs"; d.mkdir(parents=True, exist_ok=True)
    key = cid or ("rev-" + re.sub(r"[^0-9A-Za-z]", "", str(revision or "main"))[:40])
    return d / f"{role}__{key}__{int(size or 0)}.safetensors"

def fetch_weights_from_hf(md, se, emit):
    wcfg = md.get("weights") or {}
    if wcfg.get("source") != "huggingface": raise RuntimeError("Task metadata does not advertise Hugging Face weights.")
    revision = wcfg.get("revision") or "main"; files = wcfg.get("files") or {}
    model_info = files.get("model") or {}; engram_info = files.get("engram") or {}
    model_url = model_info.get("url") or f"https://huggingface.co/{config.HF_MODEL_REPO_ID}/resolve/{revision}/model_bf16.safetensors"
    engram_url = engram_info.get("url") or f"https://huggingface.co/{config.HF_MODEL_REPO_ID}/resolve/{revision}/engram_bf16.safetensors"
    # SHA-256 published by the coordinator (from the HF LFS listing); None/absent -> not verified
    expected_sha = {"model": (model_info.get("sha256") or "").lower() or None,
                    "engram": (engram_info.get("sha256") or "").lower() or None}
    jobs = []     # (role, url, path, size, label, cached)
    for role, url, info, label, active in (("model", model_url, model_info, "model_bf16.safetensors", True),
                                           ("engram", engram_url, engram_info, "engram_bf16.safetensors", bool(config.ENGRAM_ACTIVE))):
        if not active: continue
        cid, hsize = _hf_head_identity(url)
        size = info.get("size") or hsize
        if not size:
            try: size = int(requests.head(url, allow_redirects=True, timeout=30).headers.get("content-length", 0) or 0) or None
            except Exception: pass
        path = _weight_blob_path(role, cid, size, revision)
        cached = path.exists() and ((size is not None and path.stat().st_size == int(size)) or (size is None and path.stat().st_size > 10_000_000))
        jobs.append((role, url, path, size, label, cached, cid))
    need = [j for j in jobs if not j[5]]
    if need:
        emit("status", "downloading"); emit("overlay_show", {"title_key": "dl_weights", "indeterminate": False})
        emit("log", f"Downloading {', '.join(j[4] for j in need)} from Hugging Face...")
        for role, url, path, size, label, cached, cid in need:
            _download_file_with_progress(url, path, emit, se, expected_size=size, label=label)
            want = expected_sha.get(role)
            if want:
                got = network._sha256_file(path)
                if got != str(want).lower():
                    try: path.unlink()
                    except OSError: pass
                    raise RuntimeError(f"{label} SHA-256 mismatch: expected {want}, got {got}")
    hits = sum(1 for j in jobs if j[5])
    emit("log", f"Weight cache: {hits}/{len(jobs)} hit ({100 * hits // max(1, len(jobs))}%)")
    for role, url, path, size, label, cached, cid in jobs:
        if cached:
            emit("log", f"♻️ {label} unchanged on Hugging Face ({(cid or 'rev ' + str(revision))[:10]}…): using cached copy, no download")
        try: os.utime(path, None)            # mark as the one in use for pruning
        except Exception: pass
    emit("overlay_hide", {}); emit("status", "preparing")
    paths = {j[0]: j[2] for j in jobs}
    iw = _load_safetensors_flat(paths["model"], config.EXPECTED_MODEL_SIZE, "model weights")
    ie = _load_safetensors_flat(paths["engram"], config.EXPECTED_ENGRAM_SIZE, "engram weights") if config.ENGRAM_ACTIVE else None
    try:
        for p in storage.CHECKPOINT_DIR.rglob("*" + storage._PART_SUFFIX):
            if storage._PART_SUFFIX == ".part" and re.search(r"\.gpu-[0-9a-f]{8}\.part$", p.name): continue   # a --gpu worker's
            busy = _DOWNLOAD_LOCKS.get(p.with_name(p.name[:-len(storage._PART_SUFFIX)]))
            if busy is not None and busy.locked(): continue   # another thread is still downloading it
            try: p.unlink()
            except Exception: pass
    except Exception: pass
    return iw, ie

def prefetch_latest_hf_weights(se=None, emit=None):
    """Warm the content-addressed cache for the model repo's latest revision.

    Runs after an upload has been handed off. It never asks the coordinator for
    a task, so it cannot reserve a pool slot that this client will not train.
    """
    try:
        if os.environ.get("CROWDGPT_PREFETCH", "1") == "0": return
        if se is not None and not upload._wait_for_upload(se): return     # let the delta upload finish first
        r = requests.get(f"https://huggingface.co/api/models/{config.HF_MODEL_REPO_ID}", timeout=15)
        if not r.ok: return
        revision = r.json().get("sha")
        if not revision: return
        for role, fn, active in (("model", "model_bf16.safetensors", True),
                                 ("engram", "engram_bf16.safetensors", bool(config.ENGRAM_ACTIVE))):
            if not active or (se is not None and se.is_set()): continue
            url = f"https://huggingface.co/{config.HF_MODEL_REPO_ID}/resolve/{revision}/{fn}"
            cid, size = _hf_head_identity(url)
            path = _weight_blob_path(role, cid, size, revision)
            if path.exists() and (size is None or path.stat().st_size == int(size)): continue
            _download_file_with_progress(url, path, emit or (lambda *a, **k: None), se,
                                         expected_size=size, label=fn)
    except Exception as e:
        log.debug(f"prefetch skipped: {e}")
