"""The individual checks of --doctor: package versions, saved session, signed release, network reachability, device self-test."""

import hashlib
import importlib.metadata as importlib_metadata
import json
import signal
import sys
import time
from pathlib import Path

import requests
import torch

from crowdgpt.client.core import launcher, package_state, storage
from crowdgpt.client.device import hwprobe


def _doctor_package_version(name):
    """Return an installed distribution version, or None. Optional packages are probed lazily."""
    try:
        return importlib_metadata.version(name)
    except Exception:
        try:
            mod = __import__(name.replace("-", "_"))
            value = getattr(mod, "__version__", None)
            return str(value) if value else "installed"
        except Exception:
            return None


def _doctor_sha256_local(path):
    """Hash a shipped file after normalizing CRLF, matching the release manifest convention."""
    try:
        data = Path(path).read_bytes().replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()
    except OSError:
        return None


def _doctor_package_probe():
    """What client.py found at start when it compared its files with the signed manifest on disk. No network."""
    return {"state": package_state.STATE, "differs": list(package_state.DIFFERS)}


def _doctor_session_probe():
    """Read the saved session without ever returning the token for display."""
    result = {"present": False, "username": None, "server": None, "remember": None, "error": None}
    try:
        data = json.loads(storage.AUTH_TOKEN_FILE.read_text(encoding="utf-8"))
        token = data.get("token") if isinstance(data, dict) else None
        if isinstance(token, str) and token.strip():
            result.update(
                {
                    "present": True,
                    "username": data.get("username"),
                    "server": data.get("server"),
                    "remember": data.get("remember"),
                }
            )
            return result, token
        result["error"] = "auth file has no usable token"
    except FileNotFoundError:
        pass
    except Exception as exc:
        result["error"] = type(exc).__name__
    return result, None


def _doctor_update_probe():
    """Fetch and verify the signed update manifest without applying an update."""
    result = {
        "checked": False,
        "signature": None,
        "remote_version": None,
        "client_present": None,
        "html_present": None,
        "client_matches": None,
        "html_matches": None,
        "error": None,
    }
    try:
        response = requests.get(launcher.VERSION_URL, timeout=5)
        response.raise_for_status()
        signature = requests.get(launcher.VERSION_SIG_URL, timeout=5)
        signature.raise_for_status()
        manifest = launcher._parse_manifest(response.content)
        result["checked"] = True
        result["remote_version"] = manifest.get("version")
        result["signature"] = bool(launcher._verify_manifest(response.content, signature.text.strip()))
        local_py = _doctor_sha256_local(launcher.CLIENT_FILE.resolve())
        local_html = _doctor_sha256_local(launcher.CLIENT_FILE.resolve().parent / "client.html")
        result["client_present"] = local_py is not None
        result["html_present"] = local_html is not None
        result["client_matches"] = bool(local_py and local_py == manifest.get("sha256_clientpy"))
        result["html_matches"] = bool(local_html and local_html == manifest.get("sha256_clienthtml"))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# certifi does not read the macOS keychain or Windows store, so a TLS-inspecting
# corporate proxy breaks every HTTPS call until the user points requests at its CA.
_TLS_HINT = (
    "Certificate check failed; a TLS-inspecting proxy (for example a corporate network) "
    "is likely. Set REQUESTS_CA_BUNDLE and SSL_CERT_FILE to a PEM bundle that includes "
    "its root CA, then rerun"
)


def _doctor_http_probe(url, headers=None, timeout=3.0):
    started = time.time()
    try:
        with requests.get(
            url, headers=headers or {}, timeout=timeout, stream=True, allow_redirects=not headers
        ) as response:
            status = response.status_code
        return {
            "ok": 200 <= status < 400,
            "status": status,
            "ms": int((time.time() - started) * 1000),
            "error": None,
        }
    except requests.exceptions.SSLError as exc:
        return {
            "ok": False,
            "status": None,
            "ms": int((time.time() - started) * 1000),
            "error": f"{type(exc).__name__}: {exc}. {_TLS_HINT}",
            "tls": True,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "ms": int((time.time() - started) * 1000),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _doctor_gpu_child_test(device):
    """CUDA/ROCm: the matmul and the 8-bit optimizer test run in the hardware-probe child. A GPU the
    driver can't run may segfault instead of raising (ROCm on a chip the build lacks), and the
    report still has to be printed. "bnb8" is the child's 8-bit verdict, for the optimizer line."""
    started = time.time()
    data = hwprobe._hw_probe_subprocess(warm=True, gpu=device.index or 0)
    elapsed = int((time.time() - started) * 1000)
    if data is None:
        rc = hwprobe._HW_PROBE.get("exit")
        if isinstance(rc, int) and rc < 0:
            try:
                how = f"crashed with {signal.Signals(-rc).name}"
            except ValueError:
                how = f"was killed by signal {-rc}"
        elif rc == "timeout":
            how = "did not finish in time"
        else:
            how = f"ended without an answer (exit code {rc})"
        return {
            "status": "fail",
            "detail": f"the GPU test {how}; it ran in a separate process",
            "ms": None,
            "bnb8": False,
        }
    bnb8 = bool(data.get("bnb8"))
    if data.get("warmed"):
        return {
            "status": "ok",
            "detail": f"matmul on {device} in a separate process ({elapsed} ms with its start)",
            "ms": elapsed,
            "bnb8": bnb8,
        }
    return {
        "status": "fail",
        "detail": data.get("error") or f"the matmul on {device} did not run",
        "ms": None,
        "bnb8": bnb8,
    }


def _doctor_self_test(device, backend):
    if device is None or backend == "DIRECTML":
        return {"status": "info", "detail": "no supported torch device for this backend", "ms": None}
    if device.type == "cuda" and not getattr(sys, "frozen", False):
        return _doctor_gpu_child_test(device)
    started = time.time()
    try:
        with torch.no_grad():
            left = torch.ones((8, 8), device=device)
            right = left @ left
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        elif device.type == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.synchronize()
        elapsed = int((time.time() - started) * 1000)
        del left, right
        return {"status": "ok", "detail": f"8x8 matmul on {device} ({elapsed} ms)", "ms": elapsed}
    except Exception as exc:
        return {"status": "fail", "detail": f"{type(exc).__name__}: {exc}", "ms": None}
