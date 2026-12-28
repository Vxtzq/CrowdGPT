"""The measured tokens-per-second estimate reported to the coordinator."""
import json, logging, math, os, threading, time

from crowdgpt.client.core import storage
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

def _record_throughput(key, mode, tokens, seconds, *, kernel=None):
    """Fold one task's training throughput (tokens trained / training wall-clock, so no weight
    download and no upload) into the per-device, per-precision estimate and persist it.
    Returns the new estimate, or None when the run was too short to say anything."""
    try: tokens, seconds = int(tokens), float(seconds)
    except (TypeError, ValueError): return None
    if tokens <= 0 or not math.isfinite(seconds) or seconds < THROUGHPUT_MIN_TRAIN_S: return None
    rate = tokens / seconds
    try:
        with _THROUGHPUT_LOCK, storage._local_file_lock(f"{THROUGHPUT_FILE}.lock"):
            data = _load_throughput()
            dev = data["devices"].get(key)
            if not isinstance(dev, dict): dev = data["devices"][key] = {}
            cur = dev.get(mode)
            # Keep the legacy estimate and independent BF16 averages in one atomic write.
            # A forced Torch cohort must not pull down this device's measured FLA rate.
            split = {}
            if mode == "bf16" and isinstance(cur, dict) and isinstance(cur.get("kernels"), dict):
                split = cur["kernels"]
            if mode == "bf16" and kernel in ("fla", "torch"):
                old = split.get(kernel)
                estimate = rate
                if type(old) in (float, int) and math.isfinite(old) and old > 0:
                    estimate = THROUGHPUT_EMA * rate + (1.0 - THROUGHPUT_EMA) * old
                split[kernel] = round(estimate, 1)
            prev = cur.get("tok_s") if isinstance(cur, dict) else None
            if isinstance(prev, (int, float)) and not isinstance(prev, bool) and math.isfinite(prev) and prev > 0:
                rate = THROUGHPUT_EMA * rate + (1.0 - THROUGHPUT_EMA) * prev
            dev[mode] = {"tok_s": round(rate, 1), "at": int(time.time())}
            if split:
                dev[mode]["kernels"] = split
            tmp = THROUGHPUT_FILE.with_name(f"{THROUGHPUT_FILE.name}.{os.getpid()}.tmp")
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(data, sort_keys=True))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(str(tmp), str(THROUGHPUT_FILE))
            except BaseException:
                try: tmp.unlink(missing_ok=True)
                except OSError: pass
                raise
    except Exception as e:
        log.warning(f"[throughput] could not save {THROUGHPUT_FILE}: {e}")
    return rate

def _reported_tokens_per_sec_by_precision(key=None, *, kernel=None):
    """Per-precision measured training throughput for this device (e.g. {'bf16': ..., 'fp32': ...})."""
    devices = _load_throughput()["devices"]
    want = key or _throughput_key()
    dev = devices.get(want)
    if dev is None and want.split("|")[0].upper() == "DIRECTML":
        # installs from before the DirectML name was reported recorded under "DIRECTML|DIRECTML" (or the marketing name): adopt it instead of starting cold
        for k in sorted(devices):
            if k.startswith("DIRECTML|"):
                dev = devices[k]
                break
    if not isinstance(dev, dict): return {}
    out = {}
    for m, entry in dev.items():
        if not isinstance(entry, dict): continue
        r = entry.get("tok_s")
        split = entry.get("kernels")
        if m == "bf16" and kernel in ("torch", "fla") and isinstance(split, dict) and split:
            # A known Torch speed can conservatively bootstrap FLA. Never use a
            # faster FLA-only sample as a measurement for a Torch fallback.
            r = split.get(kernel, split.get("torch"))
        if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r > 0:
            out[str(m)] = float(r)
    return out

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
    rates = _reported_tokens_per_sec_by_precision(key)
    if mode == "fp32":
        return rates.get("fp32")
    return min(rates.values()) if rates else None
