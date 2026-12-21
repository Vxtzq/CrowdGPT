#!/usr/bin/env python3
"""Stable CrowdGPT installer bootstrapper for PyInstaller.

At runtime it downloads the latest installer.py from the CrowdGPT main branch,
checks that it is a plausible Python installer, caches it, and runs it in-process.
pywebview and the OS GUI backend are bundled into the executable so the downloaded
installer can open its window without a separate installer venv.

Build with the helper (recommended):

    python scripts/build_installer_bootstrap.py

or directly with PyInstaller:

    pyinstaller --noconfirm --clean --onedir --noupx --collect-all webview installer_bootstrap.py

Linux also needs qtpy, PyQt6 and PyQt6-WebEngine at build time. Windows needs
pythonnet for pywebview's EdgeChromium backend. macOS uses pywebview's Cocoa backend.

Antivirus notes:
  - Prefer --onedir over --onefile. One-file PyInstaller apps extract themselves to
    a temporary folder and start a child process, which is a common false-positive trigger.
  - Keep --noupx. UPX-compressed executables are flagged much more often.
  - Do not request admin/UAC privileges or obfuscate imports.
  - An Authenticode signature is the real fix; unsigned binaries can still get a
    SmartScreen warning even when they are clean.
"""
from __future__ import annotations

import os
import runpy
import ssl
import sys
import tempfile
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

INSTALLER_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/installer.py"
MAX_INSTALLER_BYTES = 2 * 1024 * 1024
MIN_INSTALLER_BYTES = 10_000
REQUIRED_MARKERS = (
    "CrowdGPT GUI installer",
    "--logo-dark",
    "def main(",
)


def _pyinstaller_gui_modules():
    """Imports kept here so PyInstaller sees and bundles the installer GUI stack.

    They are not called by the bootstrap itself; the downloaded installer imports
    pywebview and the selected backend when it starts.
    """
    import webview  # noqa: F401
    if sys.platform == "win32":
        import clr  # noqa: F401
        import clr_loader  # noqa: F401
        import pythonnet  # noqa: F401
        from webview.platforms import edgechromium, winforms  # noqa: F401
    elif sys.platform == "darwin":
        from webview.platforms import cocoa  # noqa: F401
    else:
        import qtpy  # noqa: F401
        from PyQt6 import (  # noqa: F401
            QtCore,
            QtGui,
            QtSvg,
            QtWidgets,
            QtWebEngineCore,
            QtWebEngineWidgets,
        )
        from webview.platforms import qt  # noqa: F401


def _cache_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "CrowdGPT" / "installer-bootstrap"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "CrowdGPT" / "installer-bootstrap"
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "crowdgpt" / "installer-bootstrap"


def _validate_installer_source(data: bytes, label: str) -> str:
    if len(data) < MIN_INSTALLER_BYTES:
        raise RuntimeError(f"downloaded installer is too small ({len(data)} bytes)")
    if len(data) > MAX_INSTALLER_BYTES:
        raise RuntimeError(f"downloaded installer is unexpectedly large ({len(data)} bytes)")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError("downloaded installer is not UTF-8 text") from exc
    missing = [marker for marker in REQUIRED_MARKERS if marker not in text]
    if missing:
        raise RuntimeError(f"downloaded file does not look like installer.py (missing {missing[0]!r})")
    try:
        compile(text, label, "exec")
    except SyntaxError as exc:
        raise RuntimeError(f"downloaded installer.py has invalid Python syntax: {exc}") from exc
    return text


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _download_latest_installer(dest: Path) -> str:
    parsed = urllib.parse.urlparse(INSTALLER_URL)
    if parsed.scheme != "https" or parsed.hostname != "raw.githubusercontent.com":
        raise RuntimeError("refusing a non-GitHub installer URL")
    req = urllib.request.Request(
        INSTALLER_URL,
        headers={
            "User-Agent": "CrowdGPT-Installer/1.0",
            "Cache-Control": "no-cache",
        },
    )
    with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise RuntimeError(f"GitHub answered HTTP {status}")
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in content_type:
            raise RuntimeError("GitHub returned an HTML page instead of installer.py")
        data = resp.read(MAX_INSTALLER_BYTES + 1)
    text = _validate_installer_source(data, str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="installer-", suffix=".py.tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return text


def _get_installer_script():
    dest = _cache_dir() / "installer.py"
    print("[bootstrap] Fetching the latest CrowdGPT installer…", flush=True)
    try:
        _download_latest_installer(dest)
        print("[bootstrap] Latest installer downloaded.", flush=True)
        return dest
    except Exception as exc:
        if dest.is_file():
            try:
                _validate_installer_source(dest.read_bytes(), str(dest))
                print(
                    f"[bootstrap] Could not fetch the latest installer ({exc}); "
                    "using the last cached copy.",
                    file=sys.stderr,
                    flush=True,
                )
                return dest
            except Exception:
                pass
        raise RuntimeError(f"Could not download the latest CrowdGPT installer: {exc}") from exc


def _prepare_frozen_runtime():
    # On Linux the build bundles Qt WebEngine. Tell pywebview to use it so an
    # unrelated system GTK installation cannot change the backend at runtime.
    if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
        os.environ.setdefault("PYWEBVIEW_GUI", "qt")


def main() -> int:
    _prepare_frozen_runtime()
    try:
        script = _get_installer_script()
    except Exception as exc:
        print(f"[bootstrap] {exc}", file=sys.stderr, flush=True)
        return 1
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(str(code), file=sys.stderr, flush=True)
        return 1
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
