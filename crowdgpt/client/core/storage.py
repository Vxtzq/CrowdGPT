"""Where the client keeps its files: the checkpoints folder, per-worker state folders, private writes, file locks."""

import os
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
_GPU_PIN = None
_GPU_TAG = ""
_PART_SUFFIX = ".part"
_MULTI_GPU_INDICES = []


def _state_dir():
    return CHECKPOINT_DIR / f"gpu-{_GPU_TAG}" if _GPU_TAG else CHECKPOINT_DIR


def _client_log_dir():
    state = CHECKPOINT_DIR.resolve().parent
    return state / "logs"


def _write_private(path, text):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        os.chmod(str(path), 0o600)
    except OSError:
        pass


@contextmanager
def _local_file_lock(path):
    """Serialize cooperating processes on a sibling file that never gets replaced."""
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), "r+b") as lock:
        if os.name == "nt":
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                # The CRT asks for locks to be released before the file is closed.
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield
