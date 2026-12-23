#!/usr/bin/env python3
"""Build the standalone CrowdGPT installer executable with PyInstaller.

Requires PyInstaller and pywebview's GUI dependencies in this Python:

    pip install pyinstaller pywebview "pywebview[qt]" PyQt6 PyQt6-WebEngine
    python scripts/build_installer.py

The binary is written to dist/installer/. Linux uses Qt WebEngine, Windows
uses pywebview's EdgeChromium backend, and macOS uses the Cocoa backend.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LINUX_HIDDEN = [
    "webview.platforms.qt",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "PyQt6.QtSvg",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebEngineCore",
]
WINDOWS_HIDDEN = [
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
    "clr",
    "clr_loader",
    "pythonnet",
]
MACOS_HIDDEN = ["webview.platforms.cocoa"]


def platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    return f"{system}-{machine}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the CrowdGPT installer binary")
    p.add_argument("--onedir", action="store_true", help="Build a directory instead of one file")
    p.add_argument("--output-dir", default=str(ROOT / "dist" / "installer"))
    p.add_argument("--name", default=f"CrowdGPT-Installer-{platform_tag()}")
    args = p.parse_args(argv)

    system = platform.system()
    if system == "Linux":
        hidden = LINUX_HIDDEN
    elif system == "Windows":
        hidden = WINDOWS_HIDDEN
    elif system == "Darwin":
        hidden = MACOS_HIDDEN
    else:
        hidden = []

    out = Path(args.output_dir)
    work = ROOT / "build" / "installer"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir" if args.onedir else "--onefile",
        "--name",
        args.name,
        "--distpath",
        str(out),
        "--workpath",
        str(work),
        "--specpath",
        str(work),
        "--paths",
        str(ROOT),
    ]
    for module in hidden:
        cmd += ["--hidden-import", module]
    # The installer embeds its HTML and default logo, but carrying the SVG as
    # data also lets the Linux window pick it up as an icon.
    cmd += ["--add-data", f"{ROOT / 'docs' / 'logo-app.svg'}{':' if system != 'Windows' else ';'}docs"]
    cmd.append(str(ROOT / "installer.py"))
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    suffix = ".exe" if system == "Windows" else ""
    target = out / (args.name + suffix)
    print(f"Built {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
