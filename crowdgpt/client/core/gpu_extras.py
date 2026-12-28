"""Optional v1.7 GPU wheels for the installer's private environment.

The signed handoff and opted-in startups can provision missing wheels.
Only a verified directory is added after site-packages, before importing torch.
"""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time


# Release-reviewed PyPI wheel hashes. Pin the optional dependencies too.
# Missing Triton is supported only on the indicated CUDA build, never on ROCm.
_WHEELS = {
    "fla": "fla-core==0.6.2 --hash=sha256:8b061ad4dd4aba3f9ddf91dbd75aed1fe4473a011d12d2251df52a19530e7e4a",
    "fla_rocm29": "fla-core==0.5.2 --hash=sha256:5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761",
    "einops": "einops==0.8.2 --hash=sha256:54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193",
    "packaging": "packaging==25.0 --hash=sha256:29572ef2b1f17581046b3a2227d5c611fb25ec70ca1ba8554b24b0e69331a484",
    "win32": ("triton-windows==3.9.0.post30"
              " --hash=sha256:1306dc6e289388453951311977a81469f24bff3b1c61c439bef5ea13027a3ca9"
              " --hash=sha256:a3d0034649de95a8bb19bd805b33d230c87af5a031fa26bddbb56b490acc2436"),
    "linux": ("triton==3.8.0"
              " --hash=sha256:68988ac85d5e7086baeda0ddc175af9667db7529b3c5e11a5c0601b8bef2200a"
              " --hash=sha256:e91ffa46d095b252248297292dd22bcbacd53a125a0c2eefbbbf74925a320bc3"),
}


def setup_choice(base, default=False):
    """Resolve download consent before importing any of the training modules."""
    if os.getenv("CROWD_V1_7_DISABLE_FLA", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    override = os.getenv("CROWDGPT_AUTO_FLA", "").strip().lower()
    if override:
        return override in ("1", "true", "yes", "on")
    try:
        saved = json.loads((base / "checkpoints" / "training_options.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, ValueError):
        return False
    if not isinstance(saved, dict):
        return False
    return saved.get("auto_fla", default) is True


def _target(base):
    """No changes to system Python, source checkouts or volunteer-managed venvs."""
    venv = base / ".venv"
    if (sys.platform not in ("linux", "win32") or sys.prefix == sys.base_prefix
            or venv.is_symlink() or venv.resolve() != Path(sys.prefix).resolve()
            or (base / ".git").exists() or platform.machine().lower() not in ("amd64", "x86_64")
            or os.getenv("CROWD_V1_7_DISABLE_FLA", "").strip().lower() in ("1", "true", "yes", "on")
            or os.getenv("CROWDGPT_AUTO_FLA", "1").strip().lower() in ("0", "false", "no", "off")):
        return None
    try:
        stamp = (base / ".installed-version").read_text(encoding="utf-8", errors="replace")
        if not re.search(r"^mode:[ \t]*(full|everything)[ \t]*$", stamp, re.MULTILINE):
            return None
        torch_version = importlib.metadata.version("torch")
    except (OSError, importlib.metadata.PackageNotFoundError):
        return None
    key = repr((sys.implementation.cache_tag, torch_version, _WHEELS)).encode()
    return venv / ("crowdgpt-gpu-" + hashlib.sha256(key).hexdigest()[:16])


def activate(base):
    folder = _target(base)
    if folder and not folder.is_symlink() and (folder / ".ready").is_file() and str(folder) not in sys.path:
        sys.path.append(str(folder))  # never shadow the user's installations
        importlib.invalidate_caches()


# Probe in a fresh process. An unavailable driver, a broken native extension
# or an import that hangs must not bring down the updater.
_PROBE = """
import importlib.util, json, torch
if torch.cuda.is_available() and (torch.version.cuda or torch.version.hip):
    hip = bool(torch.version.hip)
    devices = [] if hip else [torch.cuda.get_device_capability(i)[0] for i in range(torch.cuda.device_count())]
    missing = [k for k in ('triton', 'fla', 'einops', 'packaging') if importlib.util.find_spec(k) is None]
    version = None
    if 'triton' not in missing:
        import triton
        version = triton.__version__
    print(json.dumps([torch.__version__, hip, devices, missing, version]))
"""
_VERIFY = """
import sys
sys.path.append(sys.argv[1])
import torch, triton
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
if not callable(chunk_gated_delta_rule):
    raise RuntimeError('missing FLA kernel')
"""


def _requirements(system, torch_version, hip, devices, missing, triton_version):
    torch_match = re.match(r"^(\d+)\.(\d+)\.", torch_version)
    if not torch_match or tuple(map(int, torch_match.groups())) < (2, 7):
        return []
    if hip:
        if system != "linux" or os.getenv("CROWDGPT_ROCM_AUTOUPDATE", "").strip() == "0":
            return []
    elif not devices or min(devices) < 8:
        return []
    packages = []
    if "triton" in missing:
        if hip or torch_version != "2.14.1+cu130" or system not in ("linux", "win32"):
            return []
        packages.append(_WHEELS[system])
    else:
        minimum = (3, 7, 1) if not hip and max(devices) >= 10 else (3, 3, 0)
        match = re.match(r"^(\d+)\.(\d+)\.(\d+)", triton_version or "")
        if not match or tuple(map(int, match.groups())) < minimum:
            return []
    if "fla" in missing:
        # R9700 with ROCm Torch 2.9 + Triton 3.5 timed out on first use
        # with 0.6.2 even though the import check succeeded.
        use_052 = hip and torch_version.startswith("2.9.") and triton_version.startswith("3.5.")
        packages.append(_WHEELS["fla_rocm29" if use_052 else "fla"])
    packages.extend(_WHEELS[k] for k in ("einops", "packaging") if k in missing)
    return packages


def _run(args, timeout):
    # Keep local pip settings from adding requirements or redirecting the install.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull
    return subprocess.run([sys.executable, "-I", "-B", *args], check=True, timeout=timeout,
                          env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _stage(target, packages):
    # Both processes have their own staging folder even if two clients
    # finish the same update together. Only a complete folder is visible.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".gpu-update-") as folder:
        req = Path(folder) / "wheels.txt"
        req.write_text("\n".join(packages) + "\n", encoding="ascii")
        stage = Path(folder) / "packages"
        _run(["-m", "pip", "--disable-pip-version-check", "--no-input", "install",
              "--index-url", "https://pypi.org/simple",
              "--only-binary=:all:", "--no-deps", "--no-compile", "--require-hashes",
              "--retries", "1", "--timeout", "12", "--target", str(stage), "-r", str(req)], 180)
        _run(["-c", _VERIFY, str(stage)], 60)
        (stage / ".ready").touch()
        try:
            stage.rename(target)
        except OSError:
            if target.is_symlink() or not (target / ".ready").is_file():
                raise


def needs_setup(base):
    """Cheap negative check before hashing a complete release on an ordinary start."""
    target = _target(base)
    return (target is not None and not target.exists() and not target.is_symlink()
            and any(importlib.util.find_spec(k) is None for k in ("triton", "fla", "einops", "packaging")))


def _claim_attempt(target, startup):
    """Serialize just the timestamp check across simultaneous GPU workers.

    The launcher has not bound core.storage yet during signed handoff.
    Never wait on another install or let a stale worker own a permanent lock.
    """
    stamp = target.with_suffix(".attempt")
    if stamp.is_symlink():
        return False
    with os.fdopen(os.open(stamp, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600), "r+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        try:
            now = time.time()
            try:
                age = now - float(f.read(32))
            except ValueError:
                age = float("inf")
            if -1 <= age < (86400 if startup else 300):
                return False
            f.seek(0)
            f.write(str(now).encode("ascii"))
            f.truncate()
            f.flush()
            return True
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def custom_index():
    return (os.getenv("PIP_NO_INDEX", "").strip().lower() in ("true", "yes", "1", "on")
            or os.getenv("PIP_INDEX_URL", "").rstrip("/") not in ("", "https://pypi.org/simple")
            or bool(os.getenv("PIP_EXTRA_INDEX_URL", "").strip()))


def provision(base, progress, say, *, startup=False):
    if custom_index() or not needs_setup(base):
        return
    target = _target(base)
    if target is None or not _claim_attempt(target, startup):
        return
    probe = _run(["-c", _PROBE], 30).stdout.strip()
    if not probe:
        return
    info = json.loads(probe.splitlines()[-1])
    packages = _requirements(sys.platform, *info)
    if packages:
        progress("accelerators")
        say("Adding optional GPU packages: " + ", ".join(p.split()[0] for p in packages))
        _stage(target, packages)
        say("Optional GPU packages passed their import check.")
    elif info[3]:
        say("FLA setup skipped: no compatible pinned wheels for this GPU, PyTorch and Triton combination.")
