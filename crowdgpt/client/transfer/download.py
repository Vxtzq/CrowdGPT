"""Resumable file download with progress, deduplicated across processes by a lock file."""
import os, sys, threading, time
from contextlib import contextmanager
from pathlib import Path
import requests

from crowdgpt.client.core import storage

try:
    import msvcrt
except Exception:
    msvcrt = None


# A half-open download must not stall a training round for an hour. The
# existing .part/Range resume path handles the retry after a short timeout.
STREAM_CONNECT_TIMEOUT = 15; STREAM_READ_TIMEOUT = 120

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


def _download_file_with_progress(url, dest, emit, stop_evt, expected_size=None, label="file",
                                 *, alternative=None, expected_sha256=None):
    def verified(path):
        if expected_sha256 is None:
            return True
        from crowdgpt.client.transfer.checkpoint_diff import digest
        return digest(path, stop_evt) == expected_sha256

    def install(tmp):
        if not verified(tmp):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {label}")
        os.replace(tmp, dest)
        return dest

    with _DOWNLOAD_LOCKS_GUARD: lock = _DOWNLOAD_LOCKS.setdefault(Path(dest), threading.Lock())
    with lock:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _cross_process_lock(dest.with_name(dest.name + ".lock"), stop_evt):
            expected = int(expected_size) if expected_size is not None else None
            if dest.exists():
                sz = dest.stat().st_size
                if expected is not None and sz == expected and verified(dest): return dest
                if expected is None and sz > 10_000_000: return dest
                try: dest.unlink()
                except Exception: pass
            # Prefetch and foreground callers share this destination lock. A patch
            # must install an exact verified target atomically or yield to the full file.
            if alternative is not None and alternative():
                return dest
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
                    return install(tmp)
                try:
                    hdrs = {"Range": f"bytes={done}-"} if done > 0 else {}
                    r = requests.get(url, headers=hdrs, stream=True, timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT), allow_redirects=True)
                    if r.status_code == 416:
                        if expected is not None and done >= expected:
                            return install(tmp)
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
                            if expected is not None and done + len(chunk) > expected:
                                raise RuntimeError(f"Oversized response for {label}")
                            f.write(chunk); done += len(chunk); now = time.time()
                            if now - last_emit > 0.25: emit("overlay_progress", {"done": done, "total": total}); last_emit = now
                    if expected is not None and done != expected: raise RuntimeError(f"Size mismatch for {label}: got {done}, expected {expected}")
                    return install(tmp)
                except KeyboardInterrupt:
                    # Keep the partial file so a later run can resume from it.
                    raise
                except Exception as e:
                    last_err = e
                    if attempt < 2: emit("log", f"Download retry {attempt + 1} for {label}: {e}"); time.sleep(5 * (attempt + 1))
            raise RuntimeError(f"Failed to download {label}: {last_err}")
