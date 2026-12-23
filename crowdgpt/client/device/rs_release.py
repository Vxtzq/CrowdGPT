"""The crowdgpt-rs binary of the signed release, and whether it can train on this machine.

A release signed with crowdgpt-rs lists the code tree its binaries were built from and the sha256
of each platform's binary (`crowdgpt-rs: <tree>`, `crowdgpt-rs linux-x86_64: <sha256>`, see
scripts/sign_release.py). `ensure_binary` keeps `crowdgpt-rs` next to client.py at that hash: it
downloads the binary of that tree from the `crowdgpt-rs` prerelease, checks the hash before writing
anything, and swaps it in. A failed download keeps the binary that is there and is tried again at the
next start. Only a client whose files are the signed release's (package_state "release") downloads;
a development build, or one started with CROWDGPT_RS_BIN, uses what it has.

`check` runs `crowdgpt-rs --check --device <dev>`, which opens the GPU, loads its libraries and
compiles the kernels without training. A pass is remembered per binary hash and device, so it runs
once per new binary; a failure is tried again at the next start (a repair may have added the CUDA
libraries since). Flash mode prefers crowdgpt-rs to Burn only on a device whose check passed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sysconfig
import threading
from pathlib import Path

from crowdgpt.client.core import launcher, package_state, storage

log = logging.getLogger("client")

RELEASE_URL = "https://github.com/Vxtzq/CrowdGPT/releases/download/crowdgpt-rs/"
MAX_BYTES = 256 * 1024 * 1024
CHECK_TIMEOUT_S = 300
_DEVICES = {"rs-cuda": "cuda", "rs-rocm": "rocm", "rs-metal": "metal"}

_LOCK = threading.Lock()
_PREPARE_LOCK = threading.Lock()
_HASHES = {}  # (path, size, mtime_ns) -> sha256
_CHECKS = {}  # (sha256, device) -> (ok, reason), this run


def platform_key(system=None, machine=None):
    """The release's name for this platform, or None where no crowdgpt-rs binary is built."""
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    if system == "linux" and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    if system == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-aarch64"
    return None


def _is_hex(s, n):
    return isinstance(s, str) and len(s) == n and all(c in "0123456789abcdef" for c in s)


def signed_pin(manifest, plat):
    """(tree, sha256) the parsed signed manifest names for `plat`, or None."""
    if not manifest or not plat:
        return None
    tree = str(manifest.get("crowdgpt-rs") or "").lower()
    want = str(manifest.get(f"crowdgpt-rs {plat}") or "").lower()
    return (tree, want) if _is_hex(tree, 40) and _is_hex(want, 64) else None


def _sha256(path):
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def _download(url):
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": f"CrowdGPT/{launcher.CLIENT_VERSION}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES} bytes")
    return data


def _base():
    return launcher.CLIENT_FILE.resolve().parent


def ensure_binary(base=None, manifest=None, fetch=None):
    """Path of `crowdgpt-rs` next to client.py once it has the signed hash, else None. See the module doc."""
    if os.environ.get("CROWDGPT_RS_BIN"):
        return None
    plat = platform_key()
    if plat is None:
        return None
    base = Path(base) if base is not None else _base()
    if manifest is None:
        if package_state.STATE != "release":
            return None
        manifest = launcher._local_release(base)
    pin = signed_pin(manifest, plat)
    if pin is None:
        return None
    tree, want = pin
    dst = base / "crowdgpt-rs"
    with _LOCK:
        try:
            if dst.is_file() and _sha256(dst) == want:
                return dst
        except OSError:
            pass
        name = f"crowdgpt-rs-{tree[:12]}-{plat}"
        try:
            data = (fetch or _download)(RELEASE_URL + name)
        except Exception as e:  # noqa: BLE001 - network/fetch failure is non-fatal
            log.warning(f"crowdgpt-rs: could not download {name} ({e}); keeping what is there, trying again next start")
            return None
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            log.warning(
                f"crowdgpt-rs: {name} does not have the hash the release signed ({got[:12]}, not {want[:12]}); "
                "it was not written"
            )
            return None
        tmp = dst.with_name(".crowdgpt-rs.new")
        try:
            tmp.write_bytes(data)
            tmp.chmod(0o755)
            os.replace(tmp, dst)
        except OSError as e:
            log.warning(f"crowdgpt-rs: could not write {dst} ({e})")
            return None
        finally:
            tmp.unlink(missing_ok=True)
        log.info(f"crowdgpt-rs: {name} installed ({len(data)} bytes, sha256 {want[:12]})")
        return dst


def engine_env(env=None):
    """`env` (by default this process's) for crowdgpt-rs: on Linux it is pointed at this venv's CUDA 12
    NVRTC and cuBLAS when they are installed and no directory was chosen by hand."""
    env = dict(os.environ if env is None else env)
    if env.get("CROWDGPT_VENV_NVIDIA") or env.get("CROWDGPT_NVIDIA_DIR"):
        return env
    try:
        nvidia = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
        if (nvidia / "cublas" / "lib").is_dir():
            env["CROWDGPT_VENV_NVIDIA"] = str(nvidia)
    except Exception:  # noqa: BLE001, S110 - best-effort venv CUDA lookup
        pass
    return env


def _check_file():
    return storage.CHECKPOINT_DIR / "crowdgpt-rs" / "check.json"


def _saved():
    try:
        data = json.loads(_check_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - treat missing/corrupt cache file as empty
        return {}


def _save_pass(sha, device):
    data = _saved()
    data.setdefault(sha, {})[device] = "ok"
    data = {k: data[k] for k in list(data)[-4:]}  # a few binaries back is enough
    try:
        path = _check_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def check(exe, device, run=None):
    """(ok, reason) of `exe --check --device <device>`. See the module doc."""
    exe = Path(exe)
    try:
        sha = _sha256(exe)
    except OSError as e:
        return False, str(e)
    key = (sha, device)
    if key in _CHECKS:
        return _CHECKS[key]
    if _saved().get(sha, {}).get(device) == "ok":
        _CHECKS[key] = (True, "")
        return _CHECKS[key]
    cmd = [str(exe), "--check", "--device", device]
    try:
        done = (run or subprocess.run)(
            cmd, capture_output=True, text=True, timeout=CHECK_TIMEOUT_S, env=engine_env(), stdin=subprocess.DEVNULL
        )
        lines = [l.strip() for l in (done.stdout or "").splitlines() if l.strip().startswith("[check] ")]
        last = lines[-1][len("[check] ") :] if lines else ""
        if last.startswith("ok") and done.returncode == 0:
            result = (True, "")
        elif last.startswith("fail"):
            result = (False, last[4:].strip() or "failed")
        else:
            result = (False, f"exit code {done.returncode}, no check line")
    except subprocess.TimeoutExpired:
        result = (False, f"no answer within {CHECK_TIMEOUT_S} s (timed out)")
    except OSError as e:
        result = (False, str(e))
    _CHECKS[key] = result
    if result[0]:
        _save_pass(sha, device)
        log.info(f"crowdgpt-rs: {device} check passed; Flash mode trains with crowdgpt-rs on it")
    else:
        log.info(f"crowdgpt-rs: {device} check failed ({result[1]}); Flash mode keeps Burn on it")
    return result


def check_passed(device, exe):
    """Whether the crowdgpt-rs binary `exe` passed its check on `device` (this run or before). Never runs it."""
    if not exe:
        return False
    try:
        sha = _sha256(Path(exe))
    except OSError:
        return False
    got = _CHECKS.get((sha, device))
    if got is not None:
        return got[0]
    return _saved().get(sha, {}).get(device) == "ok"


def prepare(find_bin, available):
    """Fetch the signed binary when needed, then check it on every crowdgpt-rs device this machine has.
    `find_bin` and `available` are burn_backend's find_rs_bin and available_backends. Blocks (a download,
    a kernel compile): call it from a background thread such as the hardware probe."""
    with _PREPARE_LOCK:
        try:
            ensure_binary()
        except Exception as e:  # noqa: BLE001 - background fetch failure is non-fatal
            log.warning(f"crowdgpt-rs: {e}")
        exe = find_bin()
        if not exe:
            return
        avail = available()
        for key, device in _DEVICES.items():
            if avail.get(key):
                check(exe, device)
