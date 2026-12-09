"""On-disk state next to client.py: checkpoints folder, session token, device id, UI preferences, file locks."""
import json, logging, os, shutil, threading, time, uuid
from contextlib import contextmanager
from pathlib import Path

from . import launcher

try:
    import msvcrt
except Exception:
    msvcrt = None

log = logging.getLogger("client")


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
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f: f.write(text)
    try: os.chmod(str(path), 0o600)
    except OSError: pass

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

# ---- desktop appearance (theme, custom CSS, tab icon) ----
UI_PREFS_FILE = CHECKPOINT_DIR / "ui_prefs.json"
UI_PREF_KEYS = frozenset({"crowdgpt-theme", "crowdgpt-user-theme", "crowdgpt-favicon"})  # client.html's localStorage keys
UI_PREF_MAX_CHARS = 65536
_UI_PREFS_LOCK = threading.Lock()  # pywebview runs every js_api call on its own thread

def _valid_ui_pref(key, value):
    return isinstance(key, str) and key in UI_PREF_KEYS and isinstance(value, str) and len(value) <= UI_PREF_MAX_CHARS

def _load_ui_prefs():
    """Saved appearance settings; {} when the file is missing or unreadable."""
    try: return {k: v for k, v in json.loads(UI_PREFS_FILE.read_text(encoding="utf-8")).items() if _valid_ui_pref(k, v)}
    except Exception: return {}

def _save_ui_pref(key, value):
    """Save one appearance setting, or remove it when value is None. Anything invalid is ignored."""
    if not _valid_ui_pref(key, "" if value is None else value): return
    with _UI_PREFS_LOCK:
        prefs = _load_ui_prefs()
        if value is None: prefs.pop(key, None)
        else: prefs[key] = value
        try: _write_private(UI_PREFS_FILE, json.dumps(prefs))
        except OSError as e: log.warning(f"[ui] could not save appearance settings: {e}")

def _save_auth_token(server, username, token, remember=True):
    _write_private(AUTH_TOKEN_FILE, json.dumps({
        "token": token,
        "username": username,
        "server": server,
        "remember": bool(remember),
    }))

def _migrate_cwd_checkpoints():
    old = Path.cwd() / "checkpoints"
    try:
        if not old.is_dir() or old.resolve() == CHECKPOINT_DIR: return
    except OSError: return
    for name in ("hf_weights", "auth_token.json", "selected_backend.json", "selected_vram.json"):
        src, dst = old / name, CHECKPOINT_DIR / name
        if src.exists() and not dst.exists():
            try: shutil.move(str(src), str(dst)); log.info(f"[cache] moved {src} -> {dst}")
            except Exception as e: log.warning(f"[cache] could not move {src}: {e}")
    try: old.rmdir()
    except OSError: pass

if not launcher._DOCTOR_ONLY:
    try: _migrate_cwd_checkpoints()
    except Exception: pass
    if AUTH_TOKEN_FILE.exists():
        try: os.chmod(str(AUTH_TOKEN_FILE), 0o600)
        except OSError: pass

def _load_or_create_device_id() -> str:
    """Stable per-install ID used to distinguish multiple devices on one account.
    The coordinator keys per-client dicts on user:<uuid>:dev:<device>, so two
    devices running the same account are treated as distinct training clients
    (separate pools, delta slots, quotas). The UUID part is still used for
    user-level bans / trust / token accounting."""
    def _read_id():
        try:
            v = json.loads(DEVICE_ID_FILE.read_text()).get("id")
            if isinstance(v, str) and 8 <= len(v) <= 32: return v
        except Exception:
            pass
        return None

    winner = _read_id()
    if winner: return winner
    new_id = uuid.uuid4().hex[:16]
    payload = json.dumps({"id": new_id, "created": time.time()})
    for _ in range(3):
        try:
            fd = os.open(str(DEVICE_ID_FILE), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # Another process won the create race. Give it a moment to finish writing,
            # then use its ID so both instances agree on one device identity.
            for _ in range(20):
                winner = _read_id()
                if winner: return winner
                time.sleep(0.05)
            # A corrupt/empty file would otherwise make every launch generate a new
            # ID; clear it and retry the exclusive create (bounded).
            try: os.unlink(str(DEVICE_ID_FILE))
            except OSError: break
            continue
        except OSError:
            return new_id
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload); f.flush(); os.fsync(f.fileno())
            return new_id
        except Exception:
            try: os.unlink(str(DEVICE_ID_FILE))
            except OSError: pass
            return new_id
    return new_id

DEVICE_ID = None
if not launcher._DOCTOR_ONLY:
    DEVICE_ID = _load_or_create_device_id()
    log.info(f"[device] id={DEVICE_ID[:8]}… ({DEVICE_ID_FILE.name})")
