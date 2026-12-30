"""Where the client keeps its files: the checkpoints folder, per-worker state folders, private writes, file locks."""
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from crowdgpt.client.core import launcher

try:
    import msvcrt
except Exception:
    msvcrt = None


CHECKPOINT_DIR = launcher.CLIENT_FILE.resolve().parent / "checkpoints"
if not launcher._DOCTOR_ONLY:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
AUTH_TOKEN_FILE = CHECKPOINT_DIR / "auth_token.json"
GPU_SELECTION_FILE = CHECKPOINT_DIR / "selected_gpu.json"
DEVICE_ID_FILE = CHECKPOINT_DIR / "device_id.json"
WEB_TOKEN_FILE = CHECKPOINT_DIR / "web_token"
# Files one training process owns: delta temp files, unit checkpoints, the stall trace, and the suffix of its partial
# weight downloads. A --gpu worker (_pin_gpu) moves them to checkpoints/gpu-<tag>/ and tags its downloads, so
# workers sharing one install never append to, prune or overwrite each other's. Without --gpu nothing moves.
_GPU_PIN = None; _GPU_TAG = ""; _PART_SUFFIX = ".part"
_MULTI_GPU_INDICES = []

def _state_dir():
    return CHECKPOINT_DIR / f"gpu-{_GPU_TAG}" if _GPU_TAG else CHECKPOINT_DIR

def _client_log_dir():
    state = CHECKPOINT_DIR.resolve().parent
    return state / "logs"


def _write_private(path, text):
    """Atomically write text to path readable by the owner only (0600)."""
    target = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        try:
            f = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        with f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        for attempt in range(5):
            try:
                os.replace(tmp_name, str(target))
                break
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

@contextmanager
def _cross_process_lock(lock_path, stop_evt=None, poll_s=0.2):
    """Advisory cross-process file lock on a sibling file that never gets replaced.

    Uses os.open (not builtins.open), retries non-blocking locks instead of failing with
    EDEADLK after 10 s on Windows, and honors an optional stop_evt while waiting."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        if os.name == "nt" and msvcrt is not None:
            import errno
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
                except OSError as exc:
                    if exc.errno is not None and exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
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
                if os.name == "nt" and msvcrt is not None:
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
