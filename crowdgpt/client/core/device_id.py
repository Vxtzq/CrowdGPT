"""The persistent identifier of this machine."""
import json, logging, os, time, uuid

from crowdgpt.client.core import storage

log = logging.getLogger("client")


def _load_or_create_device_id() -> str:
    """Stable per-install ID used to distinguish multiple devices on one account.
    The coordinator keys per-client dicts on user:<uuid>:dev:<device>, so two
    devices running the same account are treated as distinct training clients
    (separate pools, delta slots, quotas). The UUID part is still used for
    user-level bans / trust / token accounting."""
    def _read_id():
        try:
            v = json.loads(storage.DEVICE_ID_FILE.read_text()).get("id")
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
            fd = os.open(str(storage.DEVICE_ID_FILE), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # Another process won the create race. Give it a moment to finish writing,
            # then use its ID so both instances agree on one device identity.
            for _ in range(20):
                winner = _read_id()
                if winner: return winner
                time.sleep(0.05)
            # A corrupt/empty file would otherwise make every launch generate a new
            # ID; clear it and retry the exclusive create (bounded).
            try: os.unlink(str(storage.DEVICE_ID_FILE))
            except OSError: break
            continue
        except OSError:
            return new_id
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload); f.flush(); os.fsync(f.fileno())
            return new_id
        except Exception:
            try: os.unlink(str(storage.DEVICE_ID_FILE))
            except OSError: pass
            return new_id
    return new_id

DEVICE_ID = None


def init_device_id():
    """Load or create this installation's persistent device ID (idempotent)."""
    global DEVICE_ID
    if DEVICE_ID is not None:
        return DEVICE_ID
    storage.ensure_checkpoint_dir()
    DEVICE_ID = _load_or_create_device_id()
    log.info(f"[device] id={DEVICE_ID[:8]}… ({storage.DEVICE_ID_FILE.name})")
    return DEVICE_ID
