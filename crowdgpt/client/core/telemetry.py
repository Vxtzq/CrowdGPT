"""Opt-in per-round phase timing and the measured tokens-per-second estimate."""
import datetime, json, logging, math, os, threading, time
from pathlib import Path

from . import storage
from ..device import hardware

log = logging.getLogger("client")


TIMING_ENV_VAR = "CROWDGPT_TIMING_LOG"


class TimingRecorder:
    """Opt-in per-round phase timer. Construction and writes never raise."""

    def __init__(self, path=None, round_id=None):
        raw = path if path is not None else os.environ.get(TIMING_ENV_VAR, "")
        self.path = Path(raw).expanduser() if str(raw).strip() else None
        self.round = round_id
        self.started = time.monotonic()
        self.enabled = self.path is not None
        self._finished = False
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls):
        return cls()

    def set_round(self, round_id):
        if round_id is not None:
            self.round = int(round_id)

    def phase(self, name, seconds, *, bytes=0, tokens=0, ok=True, **extra):
        if not self.enabled:
            return
        row = {
            "schema": "ng-timing-1",
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
            "round": self.round,
            "phase": name,
            "seconds": round(max(0.0, float(seconds)), 6),
            "bytes": int(max(0, bytes)),
            "tokens": int(max(0, tokens)),
            "ok": bool(ok),
        }
        for key, value in extra.items():
            if value is not None and isinstance(value, (str, int, float, bool)):
                row[key] = value
        line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except OSError:
            pass

    def finish(self, *, ok=True, error=None):
        with self._lock:
            if self._finished:
                return
            self._finished = True
        fields = {"error": error} if error else {}
        self.phase("total", time.monotonic() - self.started, ok=ok, **fields)

# ---- measured training throughput (X-Client-Tokens-Per-Sec) ----
# The coordinator sizes a pool's micro-steps from the members' memory budget, which on an
# iGPU/APU, a Mac or a CPU is most of system RAM, so such a machine was handed hours of
# training against a 75-minute pool deadline and its work was thrown away. Reporting the
# tokens/s this machine actually trained at lets the coordinator shorten that pool's task.
THROUGHPUT_FILE = storage.CHECKPOINT_DIR / "throughput.json"
THROUGHPUT_MIN_TRAIN_S = 120.0   # shorter runs are mostly warm-up (allocator, kernels, first data)
THROUGHPUT_EMA = 0.5             # weight of the newest task in the running estimate
_THROUGHPUT_LOCK = threading.Lock()

def _throughput_key(backend=None, gpu=None):
    """One estimate per device: a GPU switch or a CPU run must not inherit another device's rate."""
    base = f"{(backend or hardware.train_backend or 'UNKNOWN').upper()}|{gpu or hardware._accel_name()}"
    if len(storage._MULTI_GPU_INDICES) >= 2:
        return f"{base}|x{len(storage._MULTI_GPU_INDICES)}"
    return base

def _load_throughput():
    try:
        data = json.loads(THROUGHPUT_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("devices"), dict): return data
    except Exception: pass
    return {"devices": {}}

def _record_throughput(key, mode, tokens, seconds):
    """Fold one task's training throughput (tokens trained / training wall-clock, so no weight
    download and no upload) into the per-device, per-precision estimate and persist it.
    Returns the new estimate, or None when the run was too short to say anything."""
    try: tokens, seconds = int(tokens), float(seconds)
    except (TypeError, ValueError): return None
    if tokens <= 0 or not math.isfinite(seconds) or seconds < THROUGHPUT_MIN_TRAIN_S: return None
    rate = tokens / seconds
    try:
        with _THROUGHPUT_LOCK:
            data = _load_throughput()
            dev = data["devices"].get(key)
            if not isinstance(dev, dict): dev = data["devices"][key] = {}
            cur = dev.get(mode)
            prev = cur.get("tok_s") if isinstance(cur, dict) else None
            if isinstance(prev, (int, float)) and math.isfinite(prev) and prev > 0:
                rate = THROUGHPUT_EMA * rate + (1.0 - THROUGHPUT_EMA) * prev
            dev[mode] = {"tok_s": round(rate, 1), "at": int(time.time())}
            tmp = THROUGHPUT_FILE.with_name(f"{THROUGHPUT_FILE.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
            os.replace(str(tmp), str(THROUGHPUT_FILE))
    except Exception as e:
        log.warning(f"[throughput] could not save {THROUGHPUT_FILE}: {e}")
    return rate

def _reported_tokens_per_sec(key=None):
    """The slower of this device's bf16/fp32 estimates, or None before the first measured task.
    The slower one on purpose: the coordinator only ever uses the value to LOWER a pool's step
    count, and a bf16 rate quoted for an fp32 pool (about half as fast) would size that task
    about twice too long -- the timeout this header exists to prevent. A fast card is not
    affected either way: its step count stays far below what even its fp32 rate allows."""
    dev = _load_throughput()["devices"].get(key or _throughput_key())
    if not isinstance(dev, dict): return None
    rates = [v.get("tok_s") for v in dev.values() if isinstance(v, dict)]
    rates = [float(r) for r in rates if isinstance(r, (int, float)) and math.isfinite(r) and r > 0]
    return min(rates) if rates else None
