"""Run the reviewed SENECA package as a separate desktop child. No coordinator configuration."""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile

# The installer and the final fallback always use this client release's pin.
URL = "https://github.com/seneca-lm/seneca-lm/releases/download/lab-v1.0.0-beta.4.17/SENECA-Lab.zip"
DIGEST = "05464960c93d453d73121988de9713c8bfc1f821c414b51fd3176d8ec3b6e1b6"
MAXIMUM = 8 * 1024**2
# Keep device consent scoped to one job. FP32 always uses a single profile.
PREFERENCES = ("pilot", "pilot_direct", "pilot_optimize")
FP32_MODES = {
    f"{mode}_{target}": (mode, target)
    for mode in ("pilot_direct", "pilot_peer")
    for target in ("fp32", "mps", "cpu")
}
ASYNC = (*PREFERENCES, "pilot_peer", *FP32_MODES)
MODES = ("speed", *ASYNC, "receipt", "reference")
EVENTS = ("setup", "download", "transfer", "stage", "progress", "result", "skipped", "submitted", "full_checks", "upload",
          "offer","installing","torch_only","recommended","checks","checks_unavailable","no_runtime",
          "encode_failed",
          "session", "verification", "peer_role", "peer_unavailable", "finishing", "paused", "enrollment_limit",
          "incomplete", "saved", "done", "cancelled", "unavailable", "profile_failed", "block_failed", "failed")


def preferred_startup():
    try:
        with (Path.home()/".cache"/"crowdgpt-lab"/"startup.txt").open(encoding="ascii") as f:
            mode = f.read(32)
        if mode in PREFERENCES:
            return mode
    except (OSError, UnicodeError):
        pass
    return "pilot"


def environment(vram_gb=0, attention=None):
    """Pass only the local machine configuration needed by Python, CUDA and ROCm."""
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "SYSTEMDRIVE",
               "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
               "HOME", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LD_LIBRARY_PATH",
               "ROCM_PATH", "HIP_PATH", "CUDA_PATH", "CUDA_HOME", "VIRTUAL_ENV",
               "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}
    env = {k:v for k,v in os.environ.items() if k.upper() in allowed}
    # Never pass the client's environment or its settings file into the Lab.
    # The worker probes cuDNN only when explicitly selected on compatible CUDA.
    if attention == "cudnn":
        env["SENECA_LAB_ATTN"] = "cudnn"
    if vram_gb:
        limit = float(vram_gb)
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("Invalid memory limit")
        env["SENECA_DESKTOP_CAP"] = str(limit)
    return env


def unpack(folder, payload, digest=None):
    if len(payload) > MAXIMUM or hashlib.sha256(payload).hexdigest() != (digest or DIGEST):
        raise ValueError("Unexpected SENECA package")
    import io
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if sum(e.file_size for e in archive.infolist()) > 40 * 1024**2:
            raise ValueError("Unexpected package size")
        for entry in archive.infolist():
            parts = entry.filename.split("/")
            if parts[0] != "SENECA-Lab" or any(
                p in ("", ".", "..") or "\\" in p or ":" in p for p in parts
            ):
                raise ValueError("Invalid archive path")
            target = folder.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(archive.read(entry))
    entry = folder / "SENECA-Lab" / "start.py"
    if not entry.is_file():
        raise ValueError("Missing SENECA entry point")
    return entry


def _pinned(folder, cache, check):
    path = cache / (DIGEST + ".zip")
    if path.is_file() and path.stat().st_size <= MAXIMUM:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == DIGEST:
            return unpack(folder, data)
    data = bytearray()
    with urllib.request.urlopen(URL, timeout=20) as reply:
        if not reply.geturl().startswith("https://"):
            raise ValueError("Expected HTTPS")
        while len(data) <= MAXIMUM:
            check()
            chunk = reply.read(128*1024)
            if not chunk:
                break
            data.extend(chunk)
    entry = unpack(folder, data)
    part = folder / "package.zip"
    part.write_bytes(data)
    part.replace(path)
    return entry


def _probe(entry, check):
    """Check imports and bridge hooks before any job, prompt or submission."""
    bridge = Path(__file__).with_name("lab_desktop.py").resolve()
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(bridge), str(entry), "--check"]
    env = dict(environment(), CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
               ROCR_VISIBLE_DEVICES="-1")
    with subprocess.Popen(cmd, cwd=entry.parent, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          start_new_session=os.name != "nt",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        deadline = time.monotonic() + 20
        try:
            while proc.poll() is None:
                check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("SENECA preflight timed out")
                time.sleep(0.05)
            if proc.returncode:
                raise ValueError("Incompatible SENECA package")
        finally:
            if proc.poll() is None:
                terminate(proc)


def package(folder, cache, check, notify=None):
    if notify is None:
        # Isolated installer preload. No client imports or code execution.
        return _pinned(folder, cache, check)
    from crowdgpt.client.app import lab_update
    entry, version, fallback = lab_update.select(folder, cache, check, unpack, _probe, DIGEST)
    check()
    if entry is None:
        entry = _pinned(folder, cache, check)
    check()
    notify({"event": "lab_version", "version": version, "fallback": fallback})
    return entry


def message(line):
    if not line.startswith(b"LAB ") or len(line) > 1024:
        return None
    data = json.loads(line[4:])
    if not isinstance(data, dict) or data.get("event") not in EVENTS:
        return None
    clean = {"event": data["event"]}
    if data["event"] in ("progress", "result") and data.get("attention") in (
            "checking", "cudnn", "efficient", "flash", "math", "mixed", "sdpa", "sdpa_expanded",
            "sdpa_host", "sdpa_chunkbwd", "chunked", "flash_metal", "mlx_metal", "mx250", "legacy"):
        clean["attention"] = data["attention"]
        if data.get("fallback") is True:
            clean["attentionFallback"] = True
    if data["event"] == "transfer":
        # A snapshot plus update packets can exceed the normal 1e9 metric limit.
        if data.get("phase") not in ("sample", "model", "updates"):
            return None
        fields = ("received", "size", "bps", "index", "count")
        if not all(type(data.get(k)) is int and 0 <= data[k] <= 2**40 for k in fields):
            return None
        if not (data["size"] and data["received"] <= data["size"] and
                1 <= data["index"] <= data["count"] <= 32):
            return None
        return {k: data[k] for k in ("event", "phase", *fields)}
    for key in ("speed","reserved","loss","steps","total","lag","weight","failed","pending","space","cosine","ratio","accepted","rejected","delayed","session","eta","matched","disputed"):
        value = data.get(key)
        low, high = (-1,1) if key=="cosine" else (0,1e9)
        if type(value) in (float,int) and math.isfinite(value) and low <= value <= high:
            clean[key] = value
    for key in ("case","phase"):
        value = data.get(key)
        if isinstance(value,str) and len(value)<=32 and value.replace("-","").replace("_","").isalnum():
            clean[key] = value
    return clean


class Budget:
    """Reserve time before launch. A crash can only reduce the remaining allowance."""
    def __init__(self, path):
        self.path = path

    def change(self, month, cap, refund=0):
        db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS usage(month TEXT PRIMARY KEY, seconds INTEGER)")
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT seconds FROM usage WHERE month=?", (month,)).fetchone()
                used = row[0] if row else 0
                amount = -refund if refund else max(0, cap - used)
                db.execute("INSERT OR REPLACE INTO usage VALUES(?,?)", (month, max(0, used + amount)))
                db.execute("COMMIT")
                return amount
            except BaseException:
                try:
                    db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
        finally:
            db.close()


def terminate(proc):
    if proc.poll() is not None:
        return
    if proc.stdin is not None:
        try:
            proc.stdin.close()  # runner cancels its worker and waits for it
        except OSError:
            pass
    try:
        proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        if proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run([str(Path(os.environ["SystemRoot"])/"System32"/"taskkill.exe"),
                                    "/PID",str(proc.pid),"/T","/F"], capture_output=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=12)
                else:
                    os.killpg(proc.pid,signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError, subprocess.TimeoutExpired):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


def run(mode, minutes, cancel, notify, vram_gb=0, replies=None, repeat=False, attention=None):
    if (mode not in MODES or type(minutes) is not int or not 1 <= minutes <= 1440
            or type(repeat) is not bool or (repeat and mode not in ASYNC)):
        raise ValueError("Invalid lab request")
    cache = Path.home()/".cache"/"crowdgpt-lab"
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    month = time.strftime("%Y-%m", time.gmtime())
    budget = Budget(cache/"usage.sqlite3")
    allowed = 120 if mode=="receipt" else budget.change(month, minutes*60)
    if not allowed:
        return "limit"
    start = time.monotonic()

    def expired():
        return time.monotonic()-start >= allowed or month != time.strftime("%Y-%m", time.gmtime())

    def check():
        if cancel.is_set() or expired():
            raise InterruptedError

    try:
        with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as tmp:
            check()
            entry = package(Path(tmp),cache,check,notify)
            check()
            if mode in PREFERENCES:
                # Only the startup profile persists. No enrollment or restart permissions.
                try:
                    choice = Path(tmp)/"startup.txt"
                    choice.write_text(mode,encoding="ascii")
                    choice.replace(cache/"startup.txt")
                except OSError:
                    pass
            setup = "ask" if replies is not None and mode!="receipt" else "existing"
            bridge = Path(__file__).with_name("lab_desktop.py").resolve()
            job, target = FP32_MODES.get(mode, (mode, None))
            cmd = [sys.executable, "-I", "-B", "-u", "-X", "utf8", str(bridge), str(entry),
                   "--desktop", "pilot_receipt" if job == "receipt" else job,
                   setup, "repeat-v1" if repeat else "consent-v1"]
            if target:
                cmd.append(target)
            env = environment(0 if target == "cpu" else vram_gb, None if target else attention)
            if target in ("cpu", "mps"):
                env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
            with subprocess.Popen(cmd,cwd=entry.parent,env=env,stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                  start_new_session=os.name!="nt",
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
                last = []

                def read():
                    stage = None
                    for line in iter(proc.stdout.readline,b""):
                        try:
                            record = message(line)
                        except (ValueError,TypeError,OverflowError):
                            continue
                        if record:
                            # The same profile can run at 16, 24 and 600 steps.
                            # Keep the stage length on each result for Web UI replay.
                            if mode == "reference":
                                if record["event"] == "stage":
                                    stage = record.get("total")
                                elif record["event"] == "result" and stage is not None:
                                    record["total"] = stage
                            last[:] = [record["event"]]
                            notify(record)

                reader = threading.Thread(target=read,daemon=True)
                reader.start()
                try:
                    while proc.poll() is None:
                        check()
                        if replies is not None and not replies.empty():
                            response = replies.get_nowait()
                            try:
                                proc.stdin.write(b's' if response == b's' else b'y' if response is True else b'n')
                                proc.stdin.flush()
                            except (BrokenPipeError, OSError):
                                try:
                                    proc.stdin.close()
                                except OSError:
                                    pass
                                break
                        cancel.wait(.25)
                finally:
                    terminate(proc)
                    reader.join(timeout=3)
                check()
                if proc.returncode and (not last or last[0] not in (
                        "cancelled","enrollment_limit","unavailable","peer_unavailable")):
                    # The child may print local paths or tokens. Keep only the
                    # exit code and the allowlisted event in the client log.
                    logging.getLogger(__name__).warning(
                        "SENECA Lab exited with code %s (last event %s)",
                        proc.returncode, last[0] if last else "none")
                if last and last[0] in ("unavailable","peer_unavailable","incomplete","cancelled","no_runtime","profile_failed","block_failed","enrollment_limit"):
                    return last[0]
                if proc.returncode==0 and last and last[0] in ("done","saved","paused"):
                    return last[0]
                if proc.returncode==3 and last and last[0]=="encode_failed":
                    return "encode_failed"
                return "failed"
    except InterruptedError:
        return "cancelled" if cancel.is_set() else "limit"
    finally:
        refund = allowed - math.ceil(time.monotonic()-start)
        if refund > 0 and mode!="receipt":
            budget.change(month,0,refund)
