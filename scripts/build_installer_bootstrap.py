#!/usr/bin/env python3
"""Build the stable CrowdGPT installer bootstrap with PyInstaller.

Default build uses --onedir and --noupx because one-file PyInstaller executables
(self-extraction to %TEMP% + child process) and UPX packing are common causes of
antivirus false positives. Pass --onefile only if a single file is required.

Requirements in the build Python:
    pip install pyinstaller pywebview
    Linux:   pip install qtpy PyQt6 PyQt6-WebEngine
    Windows: pip install pythonnet
    macOS:   pywebview's Cocoa backend comes with pywebview

Example:
    python scripts/build_installer_bootstrap.py
"""
from __future__ import annotations

import argparse
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LINUX_HIDDEN = [
    "webview",
    "webview.platforms.qt",
    "qtpy",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "PyQt6.QtSvg",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebEngineCore",
]
WINDOWS_HIDDEN = [
    "webview",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
    "clr",
    "clr_loader",
    "pythonnet",
]
MACOS_HIDDEN = [
    "webview",
    "webview.platforms.cocoa",
]


def platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    return f"{system}-{machine}"


def client_version() -> str:
    try:
        text = (ROOT / "client.py").read_text(encoding="utf-8")
        match = re.search(r'CLIENT_VERSION\s*=\s*"([^"]+)"', text)
        if match:
            return match.group(1)
    except OSError:
        pass
    return "1.0.0"


def _version_tuple(version: str) -> tuple[int, int, int, int]:
    parts = [int(x) for x in re.findall(r"\d+", version)][:4]
    parts.extend([0] * (4 - len(parts)))
    return tuple(parts[:4])


def write_windows_version_file(path: Path, version: str) -> None:
    v = _version_tuple(version)
    text = f"""VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={v},
    prodvers={v},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [
          StringStruct('CompanyName', 'CrowdGPT'),
          StringStruct('FileDescription', 'CrowdGPT Installer'),
          StringStruct('FileVersion', '{version}'),
          StringStruct('InternalName', 'CrowdGPT-Installer'),
          StringStruct('LegalCopyright', 'GPL-3.0'),
          StringStruct('OriginalFilename', 'CrowdGPT-Installer.exe'),
          StringStruct('ProductName', 'CrowdGPT'),
          StringStruct('ProductVersion', '{version}')
        ]
      )
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    system = platform.system()
    default_icon = ""
    if system == "Windows" and (ROOT / "res" / "icon.ico").is_file():
        default_icon = str(ROOT / "res" / "icon.ico")
    elif system == "Darwin" and (ROOT / "res" / "icon.icns").is_file():
        default_icon = str(ROOT / "res" / "icon.icns")

    p = argparse.ArgumentParser(description="Build the CrowdGPT installer bootstrap with PyInstaller")
    p.add_argument("--onefile", action="store_true",
                   help="Build one file (less AV friendly: extracts to temp at runtime)")
    p.add_argument("--windowed", action="store_true", help="Hide the console window")
    p.add_argument("--output-dir", default=str(ROOT / "dist" / "installer-bootstrap"))
    p.add_argument("--name", default=f"CrowdGPT-Installer-{platform_tag()}")
    p.add_argument("--icon", default=default_icon, help="Optional .ico/.icns path")
    args = p.parse_args(argv)

    hidden = LINUX_HIDDEN if system == "Linux" else WINDOWS_HIDDEN if system == "Windows" else MACOS_HIDDEN if system == "Darwin" else []

    out = Path(args.output_dir)
    work = ROOT / "build" / "installer-bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    version = client_version()
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--noupx",
        "--onedir" if not args.onefile else "--onefile",
        "--name", args.name,
        "--distpath", str(out),
        "--workpath", str(work),
        "--specpath", str(work),
        "--collect-all", "webview",
        "--collect-all", "certifi",
    ]
    if args.windowed:
        cmd.append("--windowed")
    if args.icon:
        cmd += ["--icon", args.icon]
    if system == "Windows":
        version_file = work / "version_info.txt"
        write_windows_version_file(version_file, version)
        cmd += ["--version-file", str(version_file)]
    for module in hidden:
        cmd += ["--hidden-import", module]
    cmd.append(str(ROOT / "installer_bootstrap.py"))

    print(" ".join(cmd), flush=True)
    if args.onefile:
        print("Warning: --onefile is more often flagged by antivirus; --onedir is safer.", flush=True)
    subprocess.run(cmd, check=True)
    suffix = ".exe" if system == "Windows" else ""
    if system == "Darwin" and args.windowed:
        target = out / (args.name + ".app")
        print(f"Built {target}", flush=True)
    elif args.onefile:
        target = out / (args.name + suffix)
        print(f"Built {target}", flush=True)
    else:
        print(f"Built {out / args.name} ({args.name + suffix} inside)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
