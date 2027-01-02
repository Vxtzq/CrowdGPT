#!/usr/bin/env python3
"""CrowdGPT uninstaller — removes the app, its private venv, launchers and shortcuts.

Shipped inside the install, so it always matches the layout the installer created:

  Linux    app  ~/.local/share/crowdgpt      cmd ~/.local/bin/crowdgpt
                                              desktop ~/.local/share/applications/crowdgpt.desktop
  macOS    app  ~/Library/Application Support/CrowdGPT
                                              cmd ~/.local/bin/crowdgpt   bundle ~/Applications/CrowdGPT.app
  Windows  app  %LOCALAPPDATA%\\CrowdGPT     Start Menu + Desktop shortcuts, HKCU Uninstall key
                                              cmd %LOCALAPPDATA%\\CrowdGPT\\bin\\crowdgpt.cmd
                                                  + crowdgpt-uninstall.cmd in the user PATH

Usage
  crowdgpt-uninstall                  GUI (falls back to a console prompt)
  crowdgpt-uninstall --yes            no questions, remove everything
  crowdgpt-uninstall --keep-data      keep checkpoints/ and logs/, and keep the
                                      command so a later run can finish
  crowdgpt-uninstall --dry-run        print what would be removed, touch nothing
  crowdgpt-uninstall --list           same as --dry-run without the header

Exit codes: 0 removed or nothing to do, 1 user cancelled, 2 refused (unrecognised app dir).
"""
from __future__ import annotations

import argparse
import ntpath
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"
APP_NAME = "CrowdGPT"

# Per-user data worth keeping on request: checkpoints/ holds the login, settings, task
# journal and downloaded model; logs/ holds the diagnostic log for bug reports. Everything
# else in the app directory is code, the private venv, or a cache that can be re-downloaded.
KEEP_ON_DATA = ("checkpoints", "logs")

# Needed to be able to come back and finish the job: with --keep-data the app directory
# survives, so the marker must too, and so must the script plus its command, otherwise
# the kept checkpoints can only be deleted by hand. uninstall-quiet.bat and icon.ico are
# Windows-only: the Add/Remove entry stays on --keep-data so Settings > Apps can finish too.
KEEP_TO_FINISH = (".installed-version", "uninstall.py",
                  "uninstall-quiet.bat", "icon.ico")
UNINSTALL_CMD = "crowdgpt-uninstall"


# ───────────────────────────── layout ─────────────────────────────
def home() -> Path:
    return Path.home()


def app_dir() -> Path:
    """Where installer.py put the tree. CROWDGPT_CLIENT_HOME overrides it.

    Not CROWDGPT_HOME: that is the server's state directory, and an operator who exports
    it for a coordinator must not have the client uninstaller delete it.
    """
    override = os.environ.get("CROWDGPT_CLIENT_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if IS_WIN:
        return Path(os.environ.get("LOCALAPPDATA") or home() / "AppData" / "Local") / APP_NAME
    if IS_MAC:
        return home() / "Library" / "Application Support" / APP_NAME
    return home() / ".local" / "share" / "crowdgpt"


def _bin_dir() -> Path:
    return home() / ".local" / "bin"


# ───────────────────────── Windows user PATH ─────────────────────────
_WINDOWS_USER_ENV_KEY = r"Environment"


def _windows_path_key(entry) -> str:
    """Normalise one PATH entry for comparison: case, slashes, quotes, %VARS%, trailing slash."""
    text = re.sub(r"%([^%]+)%", lambda m: os.environ.get(m.group(1), m.group(0)), entry.strip().strip('"'))
    return ntpath.normcase(ntpath.normpath(text))


def _windows_path_without_entry(value, entry) -> tuple[str, bool]:
    """Return (new_value, changed): drop entries equivalent to entry from value."""
    raw = value or ""
    parts = raw.split(";")
    key = _windows_path_key(entry)
    kept = [p for p in parts if not (p.strip() and _windows_path_key(p) == key)]
    if len(kept) == len(parts):
        return raw, False
    return ";".join(kept).strip(";"), True


def _read_windows_user_path():
    """(value, regtype) of HKCU\\Environment Path; ("", None) when the value does not exist."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _WINDOWS_USER_ENV_KEY, 0, winreg.KEY_READ) as k:
            return winreg.QueryValueEx(k, "Path")
    except FileNotFoundError:
        return "", None


def _broadcast_environment_change() -> None:
    try:
        import ctypes
        ctypes.windll.user32.SendMessageTimeoutW(
            0xFFFF, 0x001A, 0, ctypes.c_wchar_p("Environment"), 0x0002, 5000, None)
    except Exception:
        pass


def _write_windows_user_path(value, regtype) -> None:
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _WINDOWS_USER_ENV_KEY, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "Path", 0, regtype or winreg.REG_EXPAND_SZ, value)
    _broadcast_environment_change()


def _remove_windows_path_entry(bin_dir: Path, log, dry_run: bool = False) -> bool:
    try:
        value, regtype = _read_windows_user_path()
    except Exception as exc:
        log(f"  could not read the user PATH ({exc})")
        return False
    new, changed = _windows_path_without_entry(str(value or ""), str(bin_dir))
    if not changed:
        return False
    if dry_run:
        log(f"  would remove {bin_dir} from the user PATH")
        return True
    try:
        _write_windows_user_path(new, regtype)
    except Exception as exc:
        log(f"  failed  to update the user PATH ({exc})")
        return False
    log(f"  removed {bin_dir} from the user PATH")
    return True


def integration_paths() -> list[Path]:
    """Launchers, desktop entries, icons, bundles: everything outside the app directory.

    The `crowdgpt-uninstall` wrapper is in the list on purpose: it is a shell script
    pointing into the app directory, so leaving it behind leaves a command that fails
    with "No such file or directory" forever.
    """
    if IS_WIN:
        start = Path(os.environ.get("APPDATA") or home()) / "Microsoft" / "Windows" / \
            "Start Menu" / "Programs"
        desktop = Path(os.environ.get("USERPROFILE") or home()) / "Desktop"
        bin_dir = app_dir() / "bin"
        return [start / f"{APP_NAME}.lnk", desktop / f"{APP_NAME}.lnk",
                bin_dir / "crowdgpt.cmd", bin_dir / "crowdgpt-uninstall.cmd"]
    if IS_MAC:
        return [
            _bin_dir() / "crowdgpt",
            _bin_dir() / "crowdgpt-uninstall",
            home() / "Applications" / f"{APP_NAME}.app",
            maybe_system_bin() / "crowdgpt",
            maybe_system_bin() / "crowdgpt-uninstall",
            home() / "Library" / "Saved Application State" / "net.crowdgpt.client.savedState",
            home() / "Library" / "Preferences" / "net.crowdgpt.client.plist",
        ]
    icons = home() / ".local" / "share" / "icons" / "hicolor"
    return [
        _bin_dir() / "crowdgpt",
        _bin_dir() / "crowdgpt-uninstall",
        home() / ".local" / "share" / "applications" / "crowdgpt.desktop",
        icons / "256x256" / "apps" / "crowdgpt.png",
        icons / "scalable" / "apps" / "crowdgpt.svg",
        maybe_system_bin() / "crowdgpt",
        maybe_system_bin() / "crowdgpt-uninstall",
        Path("/usr/share/applications/crowdgpt.desktop"),
    ]


def maybe_system_bin() -> Path:
    """A system-wide launcher only when we may actually delete it without sudo."""
    return Path("/usr/local/bin")


def _hf_cache() -> Path:
    """Where the tokenizer and weights were downloaded. Shared, so never removed."""
    return Path(os.environ.get("HF_HOME") or home() / ".cache" / "huggingface")


def looks_like_install(p: Path) -> bool:
    """Never `rm -rf` a directory we did not create.

    The app dir is user-writable, and one wrong CROWDGPT_CLIENT_HOME (or a `~` typo) is enough
    to delete a home directory. client.py is the file the installer verifies last, so its
    presence plus the absence of the marker meaning "this is a home dir" is the check.
    venv/ counts too: the installer builds it before it copies the sources, so a run
    interrupted early leaves a tree with no client.py but nothing to rescue either.
    """
    try:
        if not p.is_dir():
            return False
        if p == home() or p == Path("/") or p.parent == Path("/"):
            return False
        return ((p / "client.py").is_file() or (p / ".installed-version").exists()
                or (p / ".venv").is_dir() or (p / "venv").is_dir())
    except OSError:
        return False


# ──────────────────────────── deleting ────────────────────────────
def _rm(path: Path, keep: set[str], log) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        if keep:
            for child in sorted(path.iterdir()):
                if child.name in keep:
                    log(f"  kept   {child}")
                else:
                    _rm(child, set(), log)
        else:
            shutil.rmtree(path, ignore_errors=True)
            log(f"  removed {path}")
    else:
        try:
            path.unlink()
            log(f"  removed {path}")
        except OSError as exc:
            log(f"  failed  {path} ({exc})")


def _refresh_caches(log) -> None:
    if IS_WIN:
        return
    if IS_MAC:
        cmds = [["/System/Library/Frameworks/CoreServices.framework/Frameworks/"
                 "LaunchServices.framework/Support/lsregister", "-kill", "-r", "-domain", "local",
                 "-domain", "user"]]
    else:
        cmds = [["update-desktop-database", str(home() / ".local" / "share" / "applications")],
                ["gtk-update-icon-cache", "-f", "-t", str(home() / ".local" / "share" / "icons" / "hicolor")]]
    for c in cmds:
        try:
            subprocess.run(c, check=False, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=20)
        except Exception:
            pass


def _windows_base_python():
    """The interpreter this Python was made from: for the app venv, uv's Python."""
    base = getattr(sys, "_base_executable", "") or ""
    return base if base and os.path.isfile(base) else None


def _windows_gui_python(base_python: str) -> str:
    """The console-less pythonw next to base_python when present, else base_python."""
    pyw = Path(base_python).with_name("pythonw.exe")
    return str(pyw) if pyw.is_file() else base_python


def _windows_cmd_path(path: str) -> str:
    """Use %APPDATA% and the other known folders so a .cmd line stays ASCII for any user name."""
    full = ntpath.abspath(path)
    norm = ntpath.normcase(full)
    for var in ("APPDATA", "LOCALAPPDATA", "USERPROFILE",
                "PROGRAMFILES", "PROGRAMFILES(X86)"):
        base = os.environ.get(var)
        if not base:
            continue
        base_full = ntpath.abspath(base)
        base_norm = ntpath.normcase(base_full)
        if norm == base_norm:
            return f"%{var}%"
        if norm.startswith(base_norm + "\\"):
            return f"%{var}%\\" + ntpath.relpath(full, base_full)
    return full


def _rewrite_windows_keep_data_finish(app: Path, log) -> None:
    """Point the kept uninstall command, quiet script and Settings entry at the base Python.

    --keep-data deletes the app venv. On an install made by install.bat that venv was built
    from uv's Python, which is not on PATH, and the WindowsApps py/python aliases only open
    the Store. sys._base_executable is the interpreter that made the venv and outlives it.
    """
    base = _windows_base_python()
    if not base:
        return
    gui = _windows_gui_python(base)
    wrapper = app / "bin" / "crowdgpt-uninstall.cmd"
    if wrapper.exists():
        try:
            wrapper.write_bytes(
                b'@echo off\r\n' +
                f'"{_windows_cmd_path(base)}" "%~dp0..\\uninstall.py" %*\r\n'.encode("ascii") +
                b'exit /b %ERRORLEVEL%\r\n')
        except (OSError, UnicodeError) as exc:
            log(f"  could not update {wrapper} ({exc})")
    quiet = app / "uninstall-quiet.bat"
    if quiet.exists():
        try:
            quiet.write_bytes(
                b'@echo off\r\n' +
                f'start "" "{_windows_cmd_path(gui)}" "%~dp0uninstall.py" --yes\r\n'.encode("ascii") +
                b'exit /b\r\n')
        except (OSError, UnicodeError) as exc:
            log(f"  could not update {quiet} ({exc})")
    try:
        import winreg
        key = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\CrowdGPT"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ,
                               f'"{gui}" "{app / "uninstall.py"}"')
    except FileNotFoundError:
        pass
    except Exception as exc:
        log(f"  could not update the Settings uninstall entry ({exc})")


def _windows_cmd_escape(path: Path) -> str:
    """Escape literal % signs so a path embedded in a .cmd file is not expanded as a variable."""
    return str(path).replace("%", "%%")


def _windows_self_delete(app: Path, extra: list[Path], log, keep=None) -> None:
    """A running interpreter cannot delete its own venv on Windows.

    Hand the deletion to a hidden cmd.exe that waits for this process to exit and then
    retries rmdir a few times (antivirus and the file indexer keep handles open for a
    second or two). With keep (top-level names to preserve), only the other children are
    deleted and the app directory itself survives, like the POSIX `_rm(app, keep, ...)`.
    """
    keep = set(keep or ())
    script = Path(tempfile.gettempdir()) / f"crowdgpt-uninstall-{os.getpid()}.cmd"
    # chcp 65001 switches cmd.exe to UTF-8 so non-ASCII user profiles (e.g. Müller) work;
    # CREATE_NO_WINDOW gives cmd.exe a hidden console so chcp succeeds (DETACHED_PROCESS has none).
    lines = ["@echo off", "setlocal disabledelayedexpansion", "chcp 65001 >nul", "ping -n 3 127.0.0.1 >nul"]
    app_cmd = _windows_cmd_escape(app)
    if keep:
        targets = [child for child in sorted(app.iterdir()) if child.name not in keep]
        for _ in range(5):
            for target in targets:
                target_cmd = _windows_cmd_escape(target)
                if target.is_dir() and not target.is_symlink():
                    lines.append(f'if exist "{target_cmd}" rmdir /s /q "{target_cmd}" 2>nul')
                else:
                    lines.append(f'if exist "{target_cmd}" del /f /q "{target_cmd}" 2>nul')
            lines.append("ping -n 2 127.0.0.1 >nul")
    else:
        for _ in range(1, 6):
            lines.append(f'rmdir /s /q "{app_cmd}" 2>nul')
            lines.append(f'if not exist "{app_cmd}" goto shortcuts')
            lines.append("ping -n 2 127.0.0.1 >nul")
        lines.append(":shortcuts")
    for p in extra:
        suffix = p.suffix.lower()
        if suffix == ".lnk" or (not keep and suffix == ".cmd"):
            lines.append(f'del /q "{_windows_cmd_escape(p)}" 2>nul')
    if not keep:
        lines.append('reg delete "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\CrowdGPT" /f >nul 2>&1')
    lines.append('del /q "%~f0"')
    script.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    flags = 0x08000000 | 0x00000200          # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(["cmd.exe", "/c", str(script)], creationflags=flags,
                     close_fds=True, cwd=tempfile.gettempdir())
    log("  a background job removes the remaining files in a few seconds" if keep else
        "  a background job finishes the deletion in a few seconds")


def remove(keep_data: bool = False, dry_run: bool = False, log=print) -> int:
    app = app_dir()
    if not looks_like_install(app):
        exists = app.exists()
        log(f"Nothing to remove: {app} is not a CrowdGPT install.")
        # Still clean the launchers, which may outlive a hand-deleted tree.
        for p in integration_paths():
            if p.exists() and (p.is_file() or p.is_symlink()):
                if dry_run:
                    log(f"  would remove {p}")
                else:
                    _rm(p, set(), log)
        # A directory that exists but is not an install is a bad CROWDGPT_CLIENT_HOME, not a
        # no-op: say so instead of pretending the removal worked.
        if IS_WIN:
            _remove_windows_path_entry(app / "bin", log, dry_run)
        return 2 if exists else 0

    keep: set[str] = set(KEEP_ON_DATA) | set(KEEP_TO_FINISH) if keep_data else set()
    if IS_WIN and keep_data:
        # The bin directory stays so the kept crowdgpt-uninstall.cmd keeps working; the
        # integration loop below removes the crowdgpt.cmd wrapper from it.
        keep.add("bin")
    log(f"CrowdGPT install: {app}")
    if keep:
        log(f"Keeping: {', '.join(sorted(keep))}")

    for p in integration_paths():
        if p.exists() or p.is_symlink():
            # The uninstall command is how a keep-data run gets finished later, so it
            # stays behind when the app directory stays behind. On Windows the wrapper
            # has a .cmd suffix, so compare the stem.
            if keep_data and p.stem == UNINSTALL_CMD:
                log(f"  kept   {p}")
            elif dry_run:
                log(f"  would remove {p}")
            elif IS_WIN and p.stem == UNINSTALL_CMD:
                # Deleting the batch file that is running this leaves cmd printing "The
                # batch file cannot be found." and exit code 1 even though it worked; the
                # background job removes it after this process exits.
                continue
            else:
                _rm(p, set(), log)

    if IS_WIN:
        if keep_data:
            if dry_run:
                log(f"  would keep {app / 'bin'} on the user PATH")
            else:
                log(f"  kept   {app / 'bin'} on the user PATH")
        else:
            _remove_windows_path_entry(app / "bin", log, dry_run)

    if dry_run:
        for child in sorted(app.iterdir()):
            log(f"  would {'keep' if child.name in keep else 'remove'} {child}")
        log(f"  would keep {_hf_cache()} (shared Hugging Face cache)")
        return 0

    if IS_WIN:
        if keep_data:
            _rewrite_windows_keep_data_finish(app, log)
        _windows_self_delete(app, integration_paths(), log, keep=keep)
    else:
        _rm(app, keep, log)
        _refresh_caches(log)
    # The tokenizer and weights live in the Hugging Face cache, shared with every other
    # project on the machine, so deleting it here would be a favour nobody asked for.
    log(f"Left alone: {_hf_cache()}")
    return 0


# ─────────────────────────────── gui ───────────────────────────────
def gui() -> int | None:
    """Small Tk window. Returns None when Tk or a display is unavailable."""
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        return None
    try:
        root = tk.Tk()
    except Exception:
        return None

    root.title("Uninstall CrowdGPT")
    root.resizable(False, False)
    try:
        root.eval("tk::PlaceWindow . center")
    except Exception:
        pass

    app = app_dir()
    pad = {"padx": 16, "pady": 6}

    tk.Label(root, text="Remove CrowdGPT from this computer?",
             font=("TkDefaultFont", 12, "bold")).pack(anchor="w", **pad)
    tk.Label(root, text=f"{app}", fg="#555").pack(anchor="w", padx=16)

    tk.Label(root, justify="left", text=(
        "This deletes the application, its private Python environment,\n"
        "the launch command and the desktop entry. Your downloaded\n"
        "weights are re-downloadable, so nothing is lost for the network."
    )).pack(anchor="w", **pad)

    keep_var = tk.BooleanVar(value=False)
    tk.Checkbutton(root, text="Keep my local training data (checkpoints, device id)",
                   variable=keep_var).pack(anchor="w", **pad)
    tk.Label(root, text="Kept data can be removed later by running crowdgpt-uninstall again.",
             fg="#777").pack(anchor="w", padx=16)

    out = tk.Text(root, height=6, width=64, state="disabled", relief="flat",
                  background=root.cget("background"))
    out.pack(**pad)

    def emit(msg: str) -> None:
        out.configure(state="normal")
        out.insert("end", msg + "\n")
        out.see("end")
        out.configure(state="disabled")
        root.update_idletasks()

    buttons = tk.Frame(root)
    buttons.pack(fill="x", padx=16, pady=(0, 14))

    exit_code = 1

    def do_it() -> None:
        nonlocal exit_code
        if not messagebox.askyesno("Uninstall CrowdGPT",
                                   "Delete CrowdGPT now?\n\nThis cannot be undone."):
            return
        uninstall_btn.configure(state="disabled")
        cancel_btn.configure(state="disabled")
        emit(f"Removing {app} …")
        try:
            rc = remove(keep_data=keep_var.get(), log=emit)
        except Exception as exc:                      # keep the window open on failure
            exit_code = 1
            emit(f"Error: {exc}")
            messagebox.showerror("Uninstall failed", str(exc))
            uninstall_btn.configure(state="normal")
            cancel_btn.configure(state="normal")
            return
        exit_code = rc
        if rc != 0:
            messagebox.showerror("Uninstall failed",
                                 f"Could not remove {app} (exit code {rc}).")
            uninstall_btn.configure(state="normal")
            cancel_btn.configure(state="normal")
            return
        emit("Done.")
        root.after(900, root.destroy)

    uninstall_btn = tk.Button(buttons, text="Uninstall", command=do_it, default="active")
    uninstall_btn.pack(side="right")
    cancel_btn = tk.Button(buttons, text="Cancel", command=root.destroy)
    cancel_btn.pack(side="right", padx=(0, 8))

    root.mainloop()
    return exit_code


# ────────────────────────────── cli ──────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="crowdgpt-uninstall",
        description="Remove CrowdGPT, its venv, launchers and shortcuts.")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--keep-data", action="store_true",
                    help="keep checkpoints/ and logs/")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, remove nothing")
    ap.add_argument("--list", action="store_true", help="alias of --dry-run")
    ap.add_argument("--gui", action="store_true", help="force the window even on a tty")
    ap.add_argument("--no-gui", action="store_true", help="never open a window")
    args = ap.parse_args(argv)

    dry = args.dry_run or args.list
    log = print

    if not dry and not args.yes and not args.no_gui and not args.gui:
        # Desktop launchers start with no terminal; a GUI is the only sane default there.
        if not sys.stdin.isatty():
            rc = gui()
            if rc is not None:
                return rc
    elif args.gui and not dry:
        rc = gui()
        if rc is not None:
            return rc

    if dry:
        return remove(keep_data=args.keep_data, dry_run=True, log=log)

    if not args.yes:
        log(f"About to remove {app_dir()}")
        if args.keep_data:
            log(f"Keeping: {', '.join(KEEP_ON_DATA + KEEP_TO_FINISH)}")
        try:
            answer = input("Type 'yes' to continue: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            log("Cancelled.")
            return 1
        if answer not in ("y", "yes"):
            log("Cancelled.")
            return 1

    return remove(keep_data=args.keep_data, log=log)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(1)
