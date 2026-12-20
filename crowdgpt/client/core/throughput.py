"""The measured tokens-per-second estimate reported to the coordinator."""
import json, logging, math, os, threading, time

from crowdgpt.client.core import storage, config
from crowdgpt.client.device import device_state, hardware

log = logging.getLogger("client")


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
    b = (backend or device_state.train_backend or 'UNKNOWN').upper()
    if b == "DIRECTML": return "DIRECTML"   # backend only: the reported name is display text and used to be the literal "DIRECTML" (see _reported_tokens_per_sec)
    base = f"{b}|{gpu or hardware._accel_name()}"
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

def _device_entry(key=None):
    """What throughput.json holds for this device ({precision: entry}); {} when there is nothing."""
    devices = _load_throughput()["devices"]
    want = key or _throughput_key()
    dev = devices.get(want)
    if dev is None and want.split("|")[0].upper() == "DIRECTML":
        # installs from before the DirectML name was reported recorded under "DIRECTML|DIRECTML" (or the marketing name): adopt it instead of starting cold
        for k in sorted(devices):
            if k.startswith("DIRECTML|"):
                dev = devices[k]
                break
    return dev if isinstance(dev, dict) else {}

def _rates_of(dev):
    out = {}
    for m, entry in dev.items():
        if not isinstance(entry, dict): continue
        r = entry.get("tok_s")
        if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r > 0:
            out[str(m)] = float(r)
    return out

def _reported_tokens_per_sec_by_precision(key=None):
    """Per-precision measured training throughput for this device (e.g. {'bf16': ..., 'fp32': ...})."""
    return _rates_of(_device_entry(key))

def _reported_rates(key=None):
    """(every measured rate by precision, the rates the legacy header may quote), from one read
    of the file. The second leaves out the precisions marked too slow (see below): tasks at a
    marked precision are declined, and its rate would shrink every other pool to a size this
    device does not need. It is the full set when every precision is marked."""
    dev = _device_entry(key)
    rates = _rates_of(dev)
    kept = {m: r for m, r in rates.items() if not _slow_mark(dev.get(m))}
    return rates, (kept or rates)

def _reported_tokens_per_sec(key=None, mode=None):
    """This device's legacy estimate for X-Client-Tokens-Per-Sec, or None until measured.

    When the device trains in fp32 the bf16 estimates are skipped: a card that moved to fp32
    because bf16 is emulated there (ROCm gfx10xx, ~5x slower -- docs/ROCM-GFX10XX-PRECISION.md)
    would otherwise be pinned to the bf16 rate measured before the switch forever (#338: a PRO
    V620 reported 325 tok/s to the coordinator while training at 1,685), and the coordinator
    kept sizing its pools for the emulated rate.

    Otherwise the slower of the estimates for legacy coordinators that only read
    X-Client-Tokens-Per-Sec; coordinators that know a pool's precision before sizing can read
    X-Client-Tokens-Per-Sec-Bf16 and X-Client-Tokens-Per-Sec-Fp32 instead."""
    rates, kept = _reported_rates(key)
    if mode == "fp32":
        return rates.get("fp32")
    return min(kept.values()) if kept else None


# ---- precisions too slow for a full task ----
# The coordinator chooses a pool's precision, and the same device can be many times slower at
# one of them (seen on ROCm: 7,000 tok/s at bf16, 300 tok/s at fp32). A task at the slow one
# then trains for the whole pool time limit and is thrown away. So the speed is measured per
# precision on the task itself: after SLOW_CHECK_AFTER_S of training the rest of the task is
# projected, and when it cannot end in time the task is stopped there. When the pool time limit
# is what it would have missed, the precision is marked too slow for this device (a task that
# only ran into the end of the round says nothing about the precision). While the mark holds, a task at that precision is declined
# before its weights are downloaded, unless the stored rate says this one fits.
TASK_TIME_LIMIT_MIN = 75.0                  # the pool time limit; CROWDGPT_TASK_TIME_LIMIT_MIN overrides, 0 turns the check off
SLOW_CHECK_AFTER_S = THROUGHPUT_MIN_TRAIN_S  # the same warm-up the throughput estimate skips
SLOW_PRECISION_RETRY_S = 7 * 86400.0        # a mark expires: a driver or PyTorch update can change the speed
SLOW_DECLINE_WAIT_S = 300.0                 # pause after a declined task the coordinator did not take back, so the same one is not fetched in a loop
SLOW_RELEASED_WAIT_S = 30.0                 # pause after one it did take back

def _task_time_limit_s():
    """The pool time limit in seconds, or None when the check is turned off."""
    try: minutes = float(os.environ.get("CROWDGPT_TASK_TIME_LIMIT_MIN", TASK_TIME_LIMIT_MIN))
    except (TypeError, ValueError): minutes = TASK_TIME_LIMIT_MIN
    return minutes * 60.0 if math.isfinite(minutes) and minutes > 0 else None

def _task_deadline(task_t0, round_t0, rs):
    """(when training has to be over, on the time.monotonic() clock; whether the pool time limit
    is what sets it), or (None, False) when the check is off. The earlier of: the pool time limit
    counted from `task_t0`, the moment the task was handed out, and the end of the round minus
    the time kept for the upload. `round_t0` is the moment `rs` (the round status) was read."""
    limit = _task_time_limit_s()
    if limit is None: return None, False
    deadline = task_t0 + limit; by_pool = True
    try:
        left_h = float(rs.get("max_round_hours")) - float(rs.get("round_elapsed_hours", 0))
        round_end = round_t0 + left_h * 3600.0 - config.UPLOAD_BUFFER_MIN * 60.0
        if math.isfinite(round_end) and round_end < deadline: deadline = round_end; by_pool = False
    except (AttributeError, TypeError, ValueError): pass
    return deadline, by_pool

class _SpeedCheck:
    """The one check a task gets while it trains. The speed is taken over the second half of the
    first SLOW_CHECK_AFTER_S seconds, so kernel compilation and the first allocations, which
    all fall in the first half, do not make a device look slower than it is."""

    def __init__(self, deadline, t0, tokens0):
        self.deadline = deadline; self.t0 = t0; self.tokens0 = tokens0
        self.mark = None; self.done = deadline is None

    def step(self, tokens, tokens_left, now=None):
        """Call before each optimizer step with the tokens trained so far and those still to
        train. Returns (seconds still needed, seconds left) once, when the task cannot end in
        time; None on every other call."""
        if self.done: return None
        now = time.monotonic() if now is None else now
        elapsed = now - self.t0
        if self.mark is None:
            if elapsed >= SLOW_CHECK_AFTER_S / 2: self.mark = (now, tokens)
            return None
        if elapsed < SLOW_CHECK_AFTER_S or tokens <= self.mark[1] or now <= self.mark[0]: return None
        self.done = True
        return _too_slow(tokens_left, (tokens - self.mark[1]) / (now - self.mark[0]), self.deadline, now=now)

def _too_slow(tokens_left, tok_s, deadline, now=None):
    """(seconds still needed, seconds left) when `tokens_left` cannot be trained by `deadline`
    at `tok_s`, else None. None as well when there is nothing to compare."""
    try: tokens_left, tok_s = float(tokens_left), float(tok_s)
    except (TypeError, ValueError): return None
    if deadline is None or tokens_left <= 0 or not math.isfinite(tok_s) or tok_s <= 0: return None
    need = tokens_left / tok_s; left = max(0.0, deadline - (time.monotonic() if now is None else now))
    return (need, left) if need > left else None

def _slow_mark(entry, now=None):
    """The mark on one precision's entry ({"at", "need_s", "limit_s"}), or None when there is none or it has expired."""
    slow = entry.get("slow") if isinstance(entry, dict) else None
    if not isinstance(slow, dict): return None
    at = slow.get("at")
    if not isinstance(at, (int, float)) or (time.time() if now is None else now) - at > SLOW_PRECISION_RETRY_S: return None
    return slow

def _slow_precision(mode, key=None, now=None):
    """The mark left on `mode` for this device, or None when the precision is not marked."""
    return _slow_mark(_device_entry(key).get(mode), now)

def _mark_slow_precision(key, mode, need_s, left_s):
    """Remember that a task at `mode` could not end in time on this device. The next measured
    task at that precision replaces the entry (see _record_throughput), which removes the mark."""
    try:
        with _THROUGHPUT_LOCK:
            data = _load_throughput()
            dev = data["devices"].get(key)
            if not isinstance(dev, dict): dev = data["devices"][key] = {}
            cur = dev.get(mode)
            if not isinstance(cur, dict): cur = dev[mode] = {}
            cur["slow"] = {"at": int(time.time()), "need_s": round(float(need_s)), "limit_s": round(float(left_s))}
            tmp = THROUGHPUT_FILE.with_name(f"{THROUGHPUT_FILE.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
            os.replace(str(tmp), str(THROUGHPUT_FILE))
    except Exception as e:
        log.warning(f"[throughput] could not save {THROUGHPUT_FILE}: {e}")

def _declined_as_too_slow(mode, tokens, deadline, key=None, now=None):
    """Before a task starts: (seconds needed, seconds left, tok/s) when its precision is marked
    too slow and the stored rate says this task does not fit either, else None. A precision
    that was never marked is not judged here: its first task is measured while it trains."""
    cur = _device_entry(key).get(mode)
    if not _slow_mark(cur): return None
    slow = _too_slow(tokens, cur.get("tok_s"), deadline, now=now)
    return (slow[0], slow[1], float(cur["tok_s"])) if slow else None

def _fmt_minutes(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 5400 else f"{max(1, round(seconds / 60))} min"
