"""Opt-in CrowdGPT v2 pure-Rust engine release manager (Windows, Linux, macOS).

Nothing in this module runs unless the user explicitly opts in via Settings
("CrowdGPT v2 Rust Engine"), `CROWDGPT_V2_ENGINE=1`, `CROWDGPT_V2_BIN`, or
`--backend v2-*`.

Binaries are hosted per target (`windows-x86_64-cuda`, `windows-x86_64`,
`linux-x86_64-cuda`, `linux-x86_64`, `macos-aarch64`) and verified against a
pinned SHA-256 digest before anything is written to disk. A signed client
release manifest (`crowdgpt-v2 <target>: <sha256>`) overrides the built-in
pin when present.

On Windows and Linux, `engine_env()` also exposes the active Python venv's
`nvidia/{cudnn,cublas,cuda_nvrtc,cuda_runtime}` and `torch/lib` directories so
`v2-cuda` picks up CUDA 12/13 + cuDNN 9 automatically with zero extra install.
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

from crowdgpt.client.core import launcher, storage

log = logging.getLogger("client")

RELEASE_REPO = "seneca-lm/crowdgpt-v2"
RELEASE_TAG = "v0.1.0-v17-optin"
DEFAULT_RELEASE_URL = f"https://github.com/{RELEASE_REPO}/releases/download/{RELEASE_TAG}/"
MAX_BYTES = 256 * 1024 * 1024
CHECK_TIMEOUT_S = 300

# Built-in SHA-256 pins for RELEASE_TAG assets (from CI SHA256SUMS.txt of v0.1.0-v17-optin).
# A signed client manifest (`crowdgpt-v2 <target>: <sha256>`) overrides these pins.
PINNED_SHA256: dict[str, str] = {
    "linux-x86_64": "7a5d07c3a0763b6b97859d9400b859ee4d745dcfb026d654d77726ceb29e5142",
    "linux-x86_64-cuda": "0dc7ff31c299e5513172af948091b61e26ee14779ef88c89ebf8d9b73397bbea",
    "windows-x86_64": "0fb6bdfed95bd65bdf2506183c1ca8749cce7ecee374b3f9cd24a86a26879d6d",
    "windows-x86_64-cuda": "5013510fe3d5e3c6cddfd746828aa2b20298e1ede6da9cced89507e49f9e405a",
    "macos-aarch64": "e975469732e382c4b551ed3864f5523ab5e2b07e36f67408e75feb5773ab0c45",
}

_BACKEND_TO_DEVICE = {
    "v2-cuda": "cuda",
    "v2-rocm": "rocm",
    "v2-vulkan": "vulkan",
    "v2-metal": "metal",
    "cuda": "cuda",
    "rocm": "rocm",
    "vulkan": "vulkan",
    "metal": "metal",
}
_DEVICE_ENV_VARS = {
    "cuda": "CROWDGPT_V2_CUDA_BIN",
    "rocm": "CROWDGPT_V2_ROCM_BIN",
    "vulkan": "CROWDGPT_V2_VULKAN_BIN",
    "metal": "CROWDGPT_V2_METAL_BIN",
}

_LOCK = threading.Lock()
_STATUS_LOCK = threading.Lock()
_PREPARE_LOCK = threading.Lock()
_HASHES: dict[tuple[str, int, int], str] = {}
_CHECKS: dict[tuple[str, str], tuple[bool, str]] = {}
_STATUS: dict[str, str] = {"state": "idle", "detail": ""}


def _norm_device(backend_or_device) -> str:
    raw = str(backend_or_device or "").strip().lower()
    return _BACKEND_TO_DEVICE.get(raw, raw)


def _is_hex(s, n: int) -> bool:
    return isinstance(s, str) and len(s) == n and all(c in "0123456789abcdef" for c in s)


def _set_status(state: str, detail: str = "") -> None:
    with _STATUS_LOCK:
        _STATUS["state"] = state
        _STATUS["detail"] = detail


def get_status() -> dict[str, str]:
    with _STATUS_LOCK:
        return dict(_STATUS)


def release_url() -> str:
    url = (os.environ.get("CROWDGPT_V2_RELEASE_URL") or "").strip()
    if url:
        return url.rstrip("/") + "/"
    return DEFAULT_RELEASE_URL


def target_info(backend_or_device, system=None, machine=None):
    """Return `(target_name, asset_filename)` for `(backend_or_device, OS, arch)`, or None."""
    dev = _norm_device(backend_or_device)
    sys_name = (system or platform.system()).lower()
    mach = (machine or platform.machine()).lower()
    if sys_name == "windows" and mach in ("amd64", "x86_64"):
        if dev == "cuda":
            return ("windows-x86_64-cuda", "crowdgpt-client-windows-x86_64-cuda.exe")
        if dev == "vulkan":
            return ("windows-x86_64", "crowdgpt-client-windows-x86_64.exe")
    elif sys_name == "linux" and mach in ("x86_64", "amd64"):
        if dev == "cuda":
            return ("linux-x86_64-cuda", "crowdgpt-client-linux-x86_64-cuda")
        if dev == "vulkan":
            return ("linux-x86_64", "crowdgpt-client-linux-x86_64")
    elif sys_name == "darwin" and mach in ("arm64", "aarch64"):
        if dev == "metal":
            return ("macos-aarch64", "crowdgpt-client-macos-aarch64")
    return None


def platform_supported(system=None, machine=None) -> bool:
    """Whether this OS/architecture has prebuilt CrowdGPT v2 binaries (or an explicit CROWDGPT_V2_BIN)."""
    if any(os.environ.get(v) for v in ("CROWDGPT_V2_BIN", *_DEVICE_ENV_VARS.values())):
        return True
    sys_name = (system or platform.system()).lower()
    mach = (machine or platform.machine()).lower()
    if sys_name in ("windows", "linux") and mach in ("amd64", "x86_64"):
        return True
    if sys_name == "darwin" and mach in ("arm64", "aarch64"):
        return True
    return False


def _base(base=None) -> Path:
    return Path(base) if base is not None else launcher.CLIENT_FILE.resolve().parent


def bin_dir(base=None) -> Path:
    return _base(base) / "crowdgpt-v2"


def find_v2_bin(backend_or_device=None, base=None):
    """Locate the CrowdGPT v2 binary for `backend_or_device`, or None when not installed."""
    dev = _norm_device(backend_or_device)
    candidates: list[str] = []
    if dev in _DEVICE_ENV_VARS:
        candidates.append(os.environ.get(_DEVICE_ENV_VARS[dev], ""))
    candidates.append(os.environ.get("CROWDGPT_V2_BIN", ""))

    root = _base(base)
    managed = bin_dir(root)
    info = target_info(dev) if dev else None
    if info is not None:
        _target, asset = info
        candidates.append(str(managed / asset))
        candidates.append(str(root / asset))
    elif dev == "rocm":
        candidates.append(str(managed / "crowdgpt-client-linux-x86_64-rocm"))
        candidates.append(str(root / "crowdgpt-v2-rocm"))
    elif not dev:
        for fallback_dev in ("cuda", "metal", "vulkan"):
            fi = target_info(fallback_dev)
            if fi is not None:
                candidates.append(str(managed / fi[1]))
                candidates.append(str(root / fi[1]))

    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(Path(cand))
    return None


def _sha256(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def expected_sha256(target: str, manifest=None) -> str | None:
    """Return pinned 64-hex SHA-256 for `target` from signed manifest or built-in pins."""
    if manifest and isinstance(manifest, dict):
        from_manifest = str(manifest.get(f"crowdgpt-v2 {target}") or "").strip().lower()
        if _is_hex(from_manifest, 64):
            return from_manifest
    pin = str(PINNED_SHA256.get(target) or "").strip().lower()
    return pin if _is_hex(pin, 64) else None


def _download(url: str) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": f"CrowdGPT/{launcher.CLIENT_VERSION}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES} bytes")
    return data


def ensure_binary(backend_or_device, *, base=None, manifest=None, fetch=None, emit=None):
    """Ensure the verified CrowdGPT v2 binary for `backend_or_device` is on disk and return its Path."""
    dev = _norm_device(backend_or_device)
    if dev in _DEVICE_ENV_VARS and os.environ.get(_DEVICE_ENV_VARS[dev]):
        p = Path(os.environ[_DEVICE_ENV_VARS[dev]])
        return p if p.is_file() else None
    if os.environ.get("CROWDGPT_V2_BIN"):
        p = Path(os.environ["CROWDGPT_V2_BIN"])
        return p if p.is_file() else None

    info = target_info(dev)
    if info is None:
        return None
    target, asset = info
    root = _base(base)
    if manifest is None:
        try:
            manifest = launcher._local_release(root)
        except Exception:
            manifest = None
    want = expected_sha256(target, manifest)
    dst = bin_dir(root) / asset

    with _LOCK:
        try:
            if dst.is_file() and (want is None or _sha256(dst) == want):
                return dst
        except OSError:
            pass
        if want is None:
            msg = f"CrowdGPT v2: no SHA-256 pin available for {target}; refusing unverified download."
            log.warning(msg)
            _set_status("error", msg)
            if emit:
                emit("log", msg)
            return None

        url = release_url() + asset
        _set_status("downloading", f"Downloading {asset}…")
        if emit:
            emit("log", f"CrowdGPT v2: downloading verified binary {asset}…")
        try:
            data = (fetch or _download)(url)
        except Exception as e:
            msg = f"CrowdGPT v2: could not download {asset} ({e})."
            log.warning(msg)
            _set_status("error", msg)
            if emit:
                emit("log", msg)
            return None

        got = hashlib.sha256(data).hexdigest()
        if got != want:
            msg = (f"CrowdGPT v2: SHA-256 mismatch for {asset} "
                   f"(got {got[:12]}, expected {want[:12]}); refusing to install.")
            log.warning(msg)
            _set_status("error", msg)
            if emit:
                emit("log", msg)
            return None

        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{asset}.new")
            try:
                tmp.write_bytes(data)
                if os.name != "nt":
                    tmp.chmod(0o755)
                os.replace(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)
        except OSError as e:
            msg = f"CrowdGPT v2: could not write {dst} ({e})."
            log.warning(msg)
            _set_status("error", msg)
            if emit:
                emit("log", msg)
            return None

        mb = len(data) / (1024 * 1024)
        log.info(f"CrowdGPT v2: installed {asset} ({mb:.1f} MB, sha256 {want[:12]})")
        if emit:
            emit("log", f"CrowdGPT v2: installed {asset} ({mb:.1f} MB, sha256 {want[:12]}).")
        return dst


def _venv_cuda_lib_dirs() -> list[Path]:
    """Discover CUDA / cuBLAS / NVRTC / cuDNN runtime directories inside this Python venv."""
    roots: list[Path] = []
    try:
        paths = sysconfig.get_paths()
        for key in ("platlib", "purelib"):
            p = paths.get(key)
            if p:
                rp = Path(p)
                if rp not in roots:
                    roots.append(rp)
    except Exception:
        pass

    sub = "bin" if os.name == "nt" else "lib"
    found: list[Path] = []
    for site in roots:
        nvidia = site / "nvidia"
        for pkg in ("cudnn", "cublas", "cuda_nvrtc", "cuda_runtime", "nvjitlink"):
            d = nvidia / pkg / sub
            if d.is_dir() and d not in found:
                found.append(d)
        torch_lib = site / "torch" / "lib"
        if torch_lib.is_dir() and torch_lib not in found:
            found.append(torch_lib)
    return found


def engine_env(device=None, env=None) -> dict[str, str]:
    """Environment for `crowdgpt-client`: wires PyTorch venv CUDA/cuDNN libs + safe Vulkan batching."""
    out = dict(os.environ if env is None else env)
    out.setdefault("CUBECL_WGPU_MAX_TASKS", "32")
    dev = _norm_device(device)
    if dev in ("", "cuda"):
        dirs = _venv_cuda_lib_dirs()
        if dirs:
            var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            sep = os.pathsep
            existing = [p for p in out.get(var, "").split(sep) if p]
            add = [str(d) for d in dirs if str(d) not in existing]
            if add:
                out[var] = sep.join(add + existing)
            if os.name != "nt" and not out.get("CROWDGPT_VENV_NVIDIA"):
                for d in dirs:
                    if d.name == "lib" and d.parent.name == "cublas" and d.parent.parent.name == "nvidia":
                        out["CROWDGPT_VENV_NVIDIA"] = str(d.parent.parent)
                        break
    return out


def _check_file() -> Path:
    return storage.CHECKPOINT_DIR / "crowdgpt-v2" / "check.json"


def _saved_checks() -> dict:
    try:
        data = json.loads(_check_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_pass(sha: str, device: str) -> None:
    data = _saved_checks()
    data.setdefault(sha, {})[device] = "ok"
    data = {k: data[k] for k in list(data)[-4:]}
    try:
        path = _check_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def check(exe, device, run=None):
    """Run `exe --check --device <device>` and cache passes per `(sha256, device)`."""
    dev = _norm_device(device)
    exe = Path(exe)
    try:
        sha = _sha256(exe)
    except OSError as e:
        return False, str(e)
    key = (sha, dev)
    if key in _CHECKS:
        return _CHECKS[key]
    if _saved_checks().get(sha, {}).get(dev) == "ok":
        _CHECKS[key] = (True, "")
        return _CHECKS[key]
    _set_status("checking", f"Verifying CrowdGPT v2 on {dev}…")
    cmd = [str(exe), "--check", "--device", dev]
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": CHECK_TIMEOUT_S,
        "env": engine_env(dev),
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000
    try:
        done = (run or subprocess.run)(cmd, **kwargs)
        lines = [l.strip() for l in (done.stdout or "").splitlines() if l.strip().startswith("[check] ")]
        last = lines[-1][len("[check] "):] if lines else ""
        if last.startswith("ok") and done.returncode == 0:
            result = (True, "")
        elif last.startswith("fail"):
            result = (False, last[4:].strip() or "failed")
        else:
            result = (False, f"exit code {done.returncode}, no check line")
    except subprocess.TimeoutExpired:
        result = (False, f"timed out after {CHECK_TIMEOUT_S} s")
    except OSError as e:
        result = (False, str(e))
    _CHECKS[key] = result
    if result[0]:
        _save_pass(sha, dev)
        log.info(f"CrowdGPT v2: {dev} self-check passed")
    else:
        log.warning(f"CrowdGPT v2: {dev} self-check failed ({result[1]})")
    return result


def check_passed(device, exe) -> bool:
    """Whether `exe` passed its check on `device` (this run or cached). Never spawns a process."""
    if not exe:
        return False
    dev = _norm_device(device)
    try:
        sha = _sha256(Path(exe))
    except OSError:
        return False
    got = _CHECKS.get((sha, dev))
    if got is not None:
        return got[0]
    return _saved_checks().get(sha, {}).get(dev) == "ok"


def target_devices_for_machine(has_nvidia: bool, has_amd: bool, darwin: bool) -> list[str]:
    """Devices worth preparing when the user opts into CrowdGPT v2 on this machine."""
    if darwin:
        return ["metal"]
    devs: list[str] = []
    if has_nvidia:
        devs.append("cuda")
    devs.append("vulkan")
    return devs


def prepare(has_nvidia: bool, has_amd: bool, darwin: bool, *, emit=None) -> list[str]:
    """Download & verify CrowdGPT v2 binaries for this machine's GPUs. Blocks; call off UI thread."""
    ready: list[str] = []
    with _PREPARE_LOCK:
        devices = target_devices_for_machine(has_nvidia, has_amd, darwin)
        for dev in devices:
            exe = find_v2_bin(dev) or ensure_binary(dev, emit=emit)
            if not exe:
                continue
            ok, reason = check(exe, dev)
            if ok:
                ready.append(f"v2-{dev}")
            elif emit:
                emit("log", f"CrowdGPT v2 ({dev}) self-check failed: {reason}")
        if ready:
            _set_status("ready", "Ready (" + ", ".join(ready) + ")")
        elif get_status().get("state") != "error":
            _set_status("error", "No compatible CrowdGPT v2 GPU backend passed self-check.")
    return ready
