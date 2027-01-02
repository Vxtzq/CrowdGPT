"""Opt-in CrowdGPT v2 pure-Rust engine release manager (Windows, Linux, macOS).

Nothing in this module runs unless the user explicitly opts in via Settings
("CrowdGPT v2 Rust Engine"), `CROWDGPT_V2_ENGINE=1`, `CROWDGPT_V2_BIN`, or
`--backend v2-*`.

Binaries are hosted per target (`windows-x86_64-cuda`, `windows-x86_64`,
`linux-x86_64-cuda`, `linux-x86_64-rocm`, `linux-x86_64`, `macos-aarch64`) and verified against a
pinned SHA-256 digest before anything is written to disk. A signed client
release manifest (`crowdgpt-v2 <target>: <sha256>`) overrides the built-in
pin when present.

On Windows and Linux, `engine_env()` also exposes the active Python venv's
`nvidia/{cudnn,cublas,cuda_nvrtc,cuda_runtime}`, `torch/lib`, and ROCm library directories so
`v2-cuda` picks up CUDA 12/13 + cuDNN 9 and `v2-rocm` picks up ROCm HIP/hipBLAS automatically.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sysconfig
import threading
from pathlib import Path

from crowdgpt.client.core import launcher, storage

log = logging.getLogger("client")

RELEASE_REPO = "seneca-lm/crowdgpt-v2"
RELEASE_TAG = "v0.1.9-v17-optin"
DEFAULT_RELEASE_URL = f"https://github.com/{RELEASE_REPO}/releases/download/{RELEASE_TAG}/"
MAX_BYTES = 384 * 1024 * 1024
CHECK_TIMEOUT_S = 300

# Built-in SHA-256 pins for RELEASE_TAG assets (from CI SHA256SUMS.txt of v0.1.9-v17-optin).
# A signed client manifest (`crowdgpt-v2 <target>: <sha256>`) overrides these pins.
PINNED_SHA256: dict[str, str] = {
    "linux-x86_64": "0f93db4c89e293c89628ff51d24d16945507637c544fc9241611a84bc233b332",
    "linux-x86_64-cuda": "9f22a35d515698d986e112605621561cbaa20422d634bd676802c81e51875d87",
    "linux-x86_64-rocm": "9b922b72fc4be20c6bccb6e1c615a8d89013f5bbefccf1cda089e1ed8adbfb96",
    "windows-x86_64": "6ee354b7abd1eee89b0892b67c186a1817d0793a3d711ade26001124744a6638",
    "windows-x86_64-cuda": "8aeea07311c9cd1faddd2faa960293797db4987ab8190cbadee96ddbf01b808c",
    "macos-aarch64": "781788682eee530a52139ee33bafbb29da8860d033adff4e1aaa405f6a3c0e1e",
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
_CHECKS_LOCK = threading.Lock()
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
        if dev == "rocm":
            return ("linux-x86_64-rocm", "crowdgpt-client-linux-x86_64-rocm")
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
        if dev == "rocm":
            candidates.append(str(root / "crowdgpt-v2-rocm"))
    elif dev == "rocm":
        candidates.append(str(managed / "crowdgpt-client-linux-x86_64-rocm"))
        candidates.append(str(root / "crowdgpt-v2-rocm"))
    elif not dev:
        for fallback_dev in ("cuda", "metal", "rocm", "vulkan"):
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

        upgrading = dst.is_file()
        url = release_url() + asset
        action = "Updating" if upgrading else "Downloading"
        _set_status("downloading", f"{action} {asset}…")
        if emit:
            verb = "updating" if upgrading else "downloading"
            emit("log", f"CrowdGPT v2: {verb} verified binary {asset} ({RELEASE_TAG})…")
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
            hint = " (binary may be in use by another running worker; keeping existing copy)" if upgrading else ""
            msg = f"CrowdGPT v2: could not write {dst} ({e}){hint}."
            log.warning(msg)
            _set_status("error", msg)
            if emit:
                emit("log", msg)
            return None

        mb = len(data) / (1024 * 1024)
        done_verb = "updated" if upgrading else "installed"
        log.info(f"CrowdGPT v2: {done_verb} {asset} ({mb:.1f} MB, sha256 {want[:12]})")
        if emit:
            emit("log", f"CrowdGPT v2: {done_verb} {asset} ({mb:.1f} MB, sha256 {want[:12]}).")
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


def _venv_rocm_lib_dirs() -> list[Path]:
    """Discover ROCm HIP / hipBLAS runtime directories in the active Python venv or `/opt/rocm`."""
    found: list[Path] = []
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

    for site in roots:
        for rel in (
            ("torch", "lib"),
            ("_rocm_sdk_core", "lib"),
            ("_rocm_sdk_libraries_custom", "lib"),
        ):
            d = site.joinpath(*rel)
            if d.is_dir() and d not in found:
                found.append(d)

    for raw in ("/opt/rocm/lib", "/opt/rocm/lib64", "/usr/lib/x86_64-linux-gnu/rocm/lib"):
        d = Path(raw)
        if d.is_dir() and d not in found:
            found.append(d)
    return found


def engine_env(device=None, env=None) -> dict[str, str]:
    """Environment for `crowdgpt-client`: wires PyTorch venv CUDA/cuDNN & ROCm libs + safe Vulkan batching."""
    out = dict(os.environ if env is None else env)
    out.setdefault("CUBECL_WGPU_MAX_TASKS", "32")
    dev = _norm_device(device)
    if dev == "vulkan":
        # Vulkan F16 overflows on some chunks and discards paired rounds.
        out["CROWDGPT_DTYPE"] = "fp32"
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
    if dev in ("", "rocm") and os.name != "nt":
        rdirs = _venv_rocm_lib_dirs()
        if rdirs:
            sep = os.pathsep
            existing = [p for p in out.get("LD_LIBRARY_PATH", "").split(sep) if p]
            add = [str(d) for d in rdirs if str(d) not in existing]
            if add:
                out["LD_LIBRARY_PATH"] = sep.join(add + existing)
        if dev == "rocm":
            out.setdefault("ROCBLAS_USE_HIPBLASLT", "1")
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
    with _CHECKS_LOCK:
        data = _saved_checks()
        data.setdefault(sha, {})[device] = "ok"
        data = {k: data[k] for k in list(data)[-4:]}
        try:
            path = _check_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.new")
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
    with _CHECKS_LOCK:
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
    with _CHECKS_LOCK:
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
    with _CHECKS_LOCK:
        got = _CHECKS.get((sha, dev))
        if got is not None:
            return got[0]
        return _saved_checks().get(sha, {}).get(dev) == "ok"


def _has_rocm_runtime(system: str | None = None) -> bool:
    """Whether a ROCm HIP runtime (`libamdhip64.so`) or explicit `CROWDGPT_V2_ROCM_BIN` is available on Linux."""
    sys_name = (system or platform.system()).lower()
    if sys_name != "linux":
        return False
    if os.environ.get("CROWDGPT_V2_ROCM_BIN"):
        return True
    hip_path, _ = _search_library(
        ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"),
        _venv_rocm_lib_dirs(),
        "linux",
    )
    return bool(hip_path)


def target_devices_for_machine(
    has_nvidia: bool,
    has_amd: bool,
    darwin: bool,
    *,
    system: str | None = None,
) -> list[str]:
    """Devices worth preparing when the user opts into CrowdGPT v2 on this machine."""
    if darwin:
        return ["metal"]
    sys_name = (system or platform.system()).lower()
    devs: list[str] = []
    if has_nvidia:
        devs.append("cuda")
    if has_amd and sys_name == "linux" and _has_rocm_runtime(sys_name):
        devs.append("rocm")
    devs.append("vulkan")
    return devs


def prepare(has_nvidia: bool, has_amd: bool, darwin: bool, *, base=None, emit=None) -> list[str]:
    """Download, upgrade stale pins, & verify CrowdGPT v2 binaries for this machine's GPUs. Blocks."""
    ready: list[str] = []
    with _PREPARE_LOCK:
        devices = target_devices_for_machine(has_nvidia, has_amd, darwin)
        for dev in devices:
            # Always run `ensure_binary` first so upgrading the client automatically replaces
            # stale on-disk binaries whose SHA-256 no longer matches the pinned release (while
            # respecting CROWDGPT_V2*_BIN overrides and falling back to an existing binary offline).
            exe = ensure_binary(dev, base=base, emit=emit) or find_v2_bin(dev, base=base)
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


def _search_library(names: tuple[str, ...], extra_dirs: list[Path], system: str) -> tuple[str | None, str]:
    """Locate any shared library in `names` across venv dirs, PATH/LD_LIBRARY_PATH, and OS defaults.
    Returns `(path_or_soname, source_label)` or `(None, '')`."""
    venv_set = {str(d).lower() for d in extra_dirs}
    dirs: list[Path] = list(extra_dirs)
    env_var = "PATH" if system == "windows" else "LD_LIBRARY_PATH"
    for raw in os.environ.get(env_var, "").split(os.pathsep):
        if raw:
            p = Path(raw)
            if p not in dirs:
                dirs.append(p)
    if system == "windows":
        for env_root in ("CUDA_PATH", "CUDNN_PATH"):
            r = os.environ.get(env_root, "").strip()
            if r:
                for sub in ("bin", "bin\\x64", "lib\\x64"):
                    p = Path(r) / sub
                    if p.is_dir() and p not in dirs:
                        dirs.append(p)
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        for p in (windir / "System32",):
            if p.is_dir() and p not in dirs:
                dirs.append(p)
    elif system == "linux":
        for raw in (
            "/usr/local/cuda/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
            "/lib/x86_64-linux-gnu",
        ):
            p = Path(raw)
            if p.is_dir() and p not in dirs:
                dirs.append(p)

    for d in dirs:
        for name in names:
            cand = d / name
            try:
                if cand.is_file():
                    src = "venv" if str(d).lower() in venv_set else "system"
                    return str(cand), src
            except OSError:
                continue

    if system != "windows":
        for name in names:
            base = name.split(".so", 1)[0]
            if base.startswith("lib"):
                base = base[3:]
            found = ctypes.util.find_library(base)
            if found and (".so" in found or name in found):
                if name.endswith(".9") and ".so.9" not in found:
                    continue
                if name.endswith(".12") and ".so.12" not in found:
                    continue
                if name.endswith(".13") and ".so.13" not in found:
                    continue
                return found, "system"
    return None, ""


def _probe_cudnn_version(lib_path: str) -> str:
    """Best-effort query of `cudnnGetVersion()` without failing if dependent DLLs are absent."""
    try:
        lib = ctypes.CDLL(lib_path)
        fn = getattr(lib, "cudnnGetVersion", None)
        if fn is None:
            return ""
        fn.restype = ctypes.c_size_t
        v = int(fn())
        if v >= 90000:
            return f"v{v // 10000}.{(v % 10000) // 100}.{v % 100}"
    except Exception:
        pass
    return ""


def scan_dependencies(*, system=None, machine=None, base=None) -> dict:
    """Scan local runtime libraries needed/recommended by CrowdGPT v2 (CUDA, NVRTC, cuBLAS, cuDNN 9, Vulkan, Metal).
    Read-only and safe to run from a background thread or `--doctor`."""
    sys_name = (system or platform.system()).lower()
    mach = (machine or platform.machine()).lower()
    venv_dirs = _venv_cuda_lib_dirs()
    checks: list[dict] = []

    if sys_name == "darwin":
        is_arm = mach in ("arm64", "aarch64")
        checks.append({
            "id": "metal",
            "label": "Apple Metal",
            "status": "ok" if is_arm else "warn",
            "detail": "Apple Silicon Metal supported" if is_arm else f"Prebuilt Metal binary requires arm64 (detected {mach})",
            "hint": "" if is_arm else "Intel Macs are not supported by the prebuilt v2-metal binary.",
        })
    else:
        if sys_name == "windows":
            drv_names = ("nvcuda.dll",)
            nvrtc_names = ("nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_120.dll")
            blas_names = ("cublasLt64_12.dll", "cublasLt64_13.dll", "cublas64_12.dll", "cublas64_13.dll")
            cudnn_names = ("cudnn64_9.dll",)
            vk_names = ("vulkan-1.dll",)
        else:
            drv_names = ("libcuda.so.1", "libcuda.so")
            nvrtc_names = ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so")
            blas_names = ("libcublasLt.so.12", "libcublasLt.so.13", "libcublas.so.12", "libcublas.so.13")
            cudnn_names = ("libcudnn.so.9",)
            vk_names = ("libvulkan.so.1", "libvulkan.so")

        has_nv_gpu = bool(
            Path("/dev/nvidia0").exists()
            or (sys_name == "windows" and (Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "nvcuda.dll").exists())
            or shutil.which("nvidia-smi")
        )

        drv_path, drv_src = _search_library(drv_names, venv_dirs, sys_name)
        checks.append({
            "id": "cuda_driver",
            "label": "NVIDIA CUDA driver",
            "status": "ok" if drv_path else ("warn" if has_nv_gpu else "info"),
            "detail": f"{Path(drv_path).name} ({drv_src})" if drv_path else "Not detected (only needed for NVIDIA v2-cuda)",
            "hint": "" if drv_path or not has_nv_gpu else "Install or update the NVIDIA GPU driver.",
        })

        if has_nv_gpu or drv_path:
            nvrtc_path, nvrtc_src = _search_library(nvrtc_names, venv_dirs, sys_name)
            checks.append({
                "id": "nvrtc",
                "label": "CUDA NVRTC (JIT)",
                "status": "ok" if nvrtc_path else "missing",
                "detail": f"{Path(nvrtc_path).name} ({nvrtc_src})" if nvrtc_path else "Missing — required for v2-cuda",
                "hint": "" if nvrtc_path else "Install the PyTorch CUDA venv or CUDA 12/13 Toolkit (needed for v2-cuda; v2-vulkan works without it).",
            })

            blas_path, blas_src = _search_library(blas_names, venv_dirs, sys_name)
            checks.append({
                "id": "cublas",
                "label": "cuBLASLt (fast GEMM)",
                "status": "ok" if blas_path else "warn",
                "detail": f"{Path(blas_path).name} ({blas_src})" if blas_path else "Missing — CubeCL matmul fallback active",
                "hint": "" if blas_path else "Optional: install CUDA 12/13 runtime (`nvidia-cublas-cu12`) for full NVIDIA Tensor Core matmul speed.",
            })

            cudnn_path, cudnn_src = _search_library(cudnn_names, venv_dirs, sys_name)
            cudnn_ver = _probe_cudnn_version(cudnn_path) if cudnn_path else ""
            ver_tag = f" {cudnn_ver}" if cudnn_ver else ""
            checks.append({
                "id": "cudnn9",
                "label": "cuDNN 9 (FlashAttention)",
                "status": "ok" if cudnn_path else "warn",
                "detail": (
                    f"{Path(cudnn_path).name}{ver_tag} ({cudnn_src}) — fast SDPA active"
                    if cudnn_path
                    else "Missing — CubeCL FlashAttention fallback active"
                ),
                "hint": (
                    ""
                    if cudnn_path
                    else "Optional (+8–15% on RTX 40/50): install NVIDIA cuDNN 9 or run `pip install nvidia-cudnn-cu12` in this venv."
                ),
            })

        if sys_name == "linux":
            has_amd_gpu = Path("/dev/kfd").exists() or bool(shutil.which("rocm-smi"))
            if not has_amd_gpu:
                try:
                    for card in Path("/sys/class/drm").glob("card*/device/vendor"):
                        if card.read_text().strip().lower() == "0x1002":
                            has_amd_gpu = True
                            break
                except Exception:
                    pass
            rocm_dirs = _venv_rocm_lib_dirs()
            hip_path, hip_src = _search_library(
                ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"),
                rocm_dirs,
                "linux",
            )
            if has_amd_gpu or hip_path:
                checks.append({
                    "id": "rocm_hip",
                    "label": "ROCm HIP runtime (v2-rocm)",
                    "status": "ok" if hip_path else "info",
                    "detail": (
                        f"{Path(hip_path).name} ({hip_src}) — native BF16 v2-rocm ready"
                        if hip_path
                        else "Not detected — v2-vulkan fallback active"
                    ),
                    "hint": (
                        ""
                        if hip_path
                        else "Optional (+13% native BF16 on Linux AMD): install ROCm or a PyTorch ROCm venv to enable v2-rocm; v2-vulkan works without it."
                    ),
                })
                if hip_path:
                    hblas_path, hblas_src = _search_library(
                        ("libhipblas.so", "libhipblas.so.3", "libhipblas.so.2"),
                        rocm_dirs,
                        "linux",
                    )
                    checks.append({
                        "id": "rocm_hipblas",
                        "label": "ROCm hipBLAS (fast GEMM)",
                        "status": "ok" if hblas_path else "warn",
                        "detail": (
                            f"{Path(hblas_path).name} ({hblas_src})"
                            if hblas_path
                            else "Missing — CubeCL matmul fallback active"
                        ),
                        "hint": (
                            ""
                            if hblas_path
                            else "Optional: install ROCm hipBLAS (`hipblas` or PyTorch ROCm venv) for full AMD matrix-core GEMM speed."
                        ),
                    })

        vk_path, vk_src = _search_library(vk_names, venv_dirs, sys_name)
        checks.append({
            "id": "vulkan",
            "label": "Vulkan runtime",
            "status": "ok" if vk_path else "warn",
            "detail": f"{Path(vk_path).name} ({vk_src})" if vk_path else "Not detected (needed for v2-vulkan on AMD/Intel/NVIDIA)",
            "hint": "" if vk_path else "Update your GPU driver or install the Vulkan loader (`vulkan-icd-loader` on Linux).",
        })

    binaries = {}
    for key in ("v2-cuda", "v2-vulkan", "v2-metal", "v2-rocm"):
        found = find_v2_bin(key, base=base)
        if found:
            info = target_info(key, system=system, machine=machine)
            want = expected_sha256(info[0]) if info else None
            try:
                up_to_date = want is None or _sha256(Path(found)) == want
            except OSError:
                up_to_date = False
            binaries[key] = {
                "path": found,
                "checked": check_passed(key, found),
                "up_to_date": up_to_date,
            }

    missing = [c["label"] for c in checks if c["status"] == "missing"]
    warns = [c["label"] for c in checks if c["status"] == "warn"]
    if missing:
        summary = "Missing required: " + ", ".join(missing) + "."
    elif warns:
        summary = "Ready with optional fallback: " + ", ".join(warns) + "."
    else:
        summary = "All checked CrowdGPT v2 dependencies are ready."

    return {
        "platform": f"{platform.system()} {platform.machine()}",
        "checks": checks,
        "binaries": binaries,
        "summary": summary,
    }
