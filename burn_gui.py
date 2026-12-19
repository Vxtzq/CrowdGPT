#!/usr/bin/env python3
"""Desktop GUI for the Burn backend, reusing CrowdGPT's client.html dashboard.

It runs the same pywebview page as the normal client, starts `crowdgpt-burn run`
as the training engine, and translates its plain log lines into the page's
status/stats/log events.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SERVER = "https://server.crowdgpt.net"


def _xdg_data_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))


def _burn_dir() -> Path:
    app = "CrowdGPT" if os.name == "nt" or sys.platform == "darwin" else "crowdgpt"
    return Path(os.environ.get("CROWDGPT_BURN_DIR") or
                (_xdg_data_dir() / app / "checkpoints" / "crowdgpt-burn"))


TOKEN_FILE = _burn_dir() / "auth_token.json"


def find_burn_bin(explicit: str = "") -> str:
    candidates = [
        explicit,
        os.environ.get("CROWDGPT_BURN_BIN", ""),
        str(ROOT / "crowdgpt_burn" / "target" / "release" / "crowdgpt-burn"),
        str(ROOT / "crowdgpt_burn" / "target" / "debug" / "crowdgpt-burn"),
        str(ROOT / "crowdgpt-burn"),
    ]
    for name in candidates:
        if name and Path(name).is_file():
            return str(Path(name))
    found = shutil.which("crowdgpt-burn")
    if found:
        return found
    raise FileNotFoundError("crowdgpt-burn binary not found; build it or pass --burn-bin")


def _svg_uri(path: Path) -> str:
    svg = path.read_text(encoding="utf-8")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def render_html(server: str) -> str:
    html = (ROOT / "client.html").read_text(encoding="utf-8")
    logo = _svg_uri(ROOT / "docs" / "logo-app.svg")
    html = (html.replace("__LOGO__", logo)
                .replace("__LOGO_DARK__", logo)
                .replace("__VERSION__", "burn")
                .replace("__UPDATE_MODE__", "off")
                .replace(f'value="{DEFAULT_SERVER}"', f'value="{server}"'))
    # Live loss chart is the useful default for the Burn engine; no merged-round history yet.
    inject = ("<script>try{localStorage.setItem('crowdgpt-dz-loss-mode','live');"
              "localStorage.setItem('crowdgpt-show-activity','0')}catch(e){}</script>")
    idx = html.lower().find("<script")
    if idx >= 0:
        html = html[:idx] + inject + html[idx:]
    return html


class BurnApi:
    def __init__(self, burn_bin: str, server: str, device: str = "auto"):
        self._burn_bin = burn_bin
        self._server = server
        self._device = device
        self._anon = False
        self._username = ""
        self._token = ""
        self._window = None
        self._proc = None
        self._reader = None
        self._stop_requested = False
        self._round = 0
        self._activity = []
        self._events = queue.Queue()
        self._dash_dirty = False
        self._last_dash = 0.0
        self._lock = threading.Lock()
        threading.Thread(target=self._pump, daemon=True, name="burn-gui-pump").start()

    # ---- event bridge ----
    def _emit(self, ev, data=None):
        self._events.put((ev, data))

    def _pump(self):
        while True:
            try:
                ev, data = self._events.get(timeout=0.2)
                if self._window is not None:
                    script = f"window.handleEvent({json.dumps(ev)}, {json.dumps(data)});"
                    try:
                        self._window.evaluate_js(script)
                    except Exception as exc:
                        print(f"[burn-gui] evaluate_js failed: {exc}", file=sys.stderr)
            except queue.Empty:
                pass
            if self._dash_dirty and time.time() - self._last_dash >= 1.0:
                self._dash_dirty = False
                self._last_dash = time.time()
                self._emit('dash', {
                    "at": time.time(), "rounds": [], "pending": None,
                    "activity": list(self._activity[-80:]),
                })

    def _add_activity(self, message: str, kind: str = "info"):
        with self._lock:
            self._activity.append({"ts": time.time(), "k": kind, "a": message[:160], "b": ""})
            if len(self._activity) > 120:
                del self._activity[:-100]
        self._dash_dirty = True

    def _load_saved(self):
        try:
            data = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
            if data.get("server", "").rstrip("/") != self._server.rstrip("/"):
                return False
            self._token = data.get("token") or ""
            self._username = data.get("username") or ""
            return bool(self._token)
        except Exception:
            return False

    def _boot(self):
        if self._load_saved():
            self._emit('login_success', {'username': self._username or 'saved session', 'autologin': True})
        self._emit_dash_soon()
        # The dashboard starts on All time; Burn has no merged-round history, so show live loss.
        try:
            self._window.evaluate_js(
                "setTimeout(()=>document.querySelector('#dz-n-loss-tabs button[data-m=\\'live\\']')?.click(),80)"
            )
        except Exception:
            pass

    def _emit_dash_soon(self):
        self._dash_dirty = True

    # ---- pywebview API used by client.html ----
    def get_backends(self):
        self._emit('backends', {
            'available': {'burn': True, 'cuda': False, 'rocm': False, 'mps': False,
                          'xpu': False, 'directml': False, 'cpu': False},
            'current': 'burn', 'probing': False,
        })
        self._emit('vram', {'current': 0})
        self._emit('gpus', {'list': [], 'current': 0, 'selected': [0]})

    def set_backend(self, backend_name):
        self.get_backends()

    def set_gpu(self, idx=None):
        self.get_backends()

    def set_vram(self, gb=0):
        self._emit('log', 'Burn uses its own placement budget; VRAM limit is not used.')

    def set_ui_pref(self, key, value):
        return True

    def _burn_account(self, args, env):
        res = subprocess.run([self._burn_bin] + args, capture_output=True, text=True, env=env)
        return res.returncode, (res.stdout + res.stderr).strip()

    def login(self, srv=None, user=None, password=None, remember=True):
        self._server = (srv or self._server or DEFAULT_SERVER).rstrip("/")
        threading.Thread(target=self._do_login, args=(user, password), daemon=True).start()

    def _do_login(self, user, password):
        env = os.environ.copy()
        env["CROWDGPT_PASSWORD"] = str(password or "")
        rc, out = self._burn_account(["login", "--server", self._server, "--user", str(user or "")], env)
        if rc == 0 and self._load_saved():
            self._anon = False
            self._emit('login_success', {'username': self._username or user})
        else:
            code = "network" if ("reach" in out.lower() or "network" in out.lower()) else "invalid_credentials"
            self._emit('login_error', {'code': code})

    def register(self, srv=None, user=None, email=None, password=None, remember=True):
        self._server = (srv or self._server or DEFAULT_SERVER).rstrip("/")
        threading.Thread(target=self._do_register,
                         args=(user, email, password), daemon=True).start()

    def _do_register(self, user, email, password):
        env = os.environ.copy()
        env["CROWDGPT_PASSWORD"] = str(password or "")
        env["CROWDGPT_EMAIL"] = str(email or "")
        rc, out = self._burn_account(["register", "--server", self._server,
                                      "--user", str(user or ""), "--email", str(email or "")], env)
        if rc == 0 and self._load_saved():
            self._anon = False
            self._emit('login_success', {'username': self._username or user})
        else:
            low = out.lower()
            code = "network" if "reach" in low else "username_taken" if "taken" in low else "register_failed"
            self._emit('login_error', {'code': code})

    def login_anon(self):
        self._anon = True
        self._username = "anonymous"
        self._emit('login_success', {'username': 'anonymous'})

    def logout(self):
        self.stop()
        self._anon = False
        self._token = ""
        self._username = ""
        self._emit('logged_out', {})

    def start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self._anon and not self._load_saved():
            self._emit('log', 'Sign in first, or use anonymous training.')
            self._emit('start_refused', {})
            return
        self._stop_requested = False
        cmd = [self._burn_bin, "run", "--server", self._server, "--no-tui", "--device", self._device]
        if self._anon:
            cmd.append("--anon")
        self._emit('started', {})
        self._emit('status', 'waiting')
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                bufsize=1, env=os.environ.copy(),
                start_new_session=(os.name != "nt"),
            )
        except Exception as exc:
            self._proc = None
            self._emit('log', f'Could not start Burn: {exc}')
            self._emit('status', 'idle')
            return
        self._reader = threading.Thread(target=self._read_proc, args=(self._proc,), daemon=True)
        self._reader.start()

    def stop(self):
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self._stop_requested = True
            self._emit('stopped', {})
            try:
                if os.name == "nt":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGINT)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def stop_after_current(self):
        self._emit('log', 'Burn stops at the next micro-step.')
        self.stop()

    def open_github(self, url=None):
        webbrowser.open(str(url or "https://github.com/Vxtzq/CrowdGPT"))

    def open_install_folder(self):
        webbrowser.open(ROOT.as_uri())

    # ---- Burn log parser ----
    _STATUS_RE = re.compile(r"\[status\]\s+(\w+)")
    _TRAIN_RE = re.compile(r"\[train\]\s+step\s+(\d+)/(\d+)\s+loss=([0-9.]+)\s+tps=(\d+)\s+left=(-?[0-9.]+)m")
    _PROGRESS_RE = re.compile(r"\[progress\]\s+([0-9.]+)%\s+\(([0-9.]+)/([0-9.]+)\s+MB\)")
    _ROUND_RE = re.compile(r"\bRound\s+(\d+)(?:/\d+)?\b")
    _LINE_RE = re.compile(r"^\d\d:\d\d:\d\d\s+\[(\w+)\]\s+(.*)$")

    def _read_proc(self, proc):
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                self._handle_line(line)
        finally:
            rc = proc.wait()
            if self._stop_requested:
                self._emit('status', 'idle')
            else:
                self._emit('log', f'Burn exited with code {rc}')
                self._emit('status', 'idle')
                if rc == 2:
                    self._emit('logged_out', {})
            self._proc = None

    def _handle_line(self, line):
        m = self._LINE_RE.match(line)
        level, msg = (m.group(1), m.group(2)) if m else ("INFO", line)
        kind = "bad" if level in ("ERROR", "WARNING") else "info"
        m = self._STATUS_RE.search(msg)
        if m:
            st = m.group(1).lower()
            if st in ("waiting", "downloading", "preparing", "training", "uploading", "idle"):
                self._emit('status', st)
            return
        m = self._TRAIN_RE.search(msg)
        if m:
            step, target, loss, tps, left = m.groups()
            if self._round == 0:
                self._round = 1
            self._emit('stats', {
                'step': int(step), 'target': int(target), 'loss': float(loss),
                'tps': float(tps), 'time_left': float(left), 'round': self._round,
            })
            return
        m = self._PROGRESS_RE.search(msg)
        if m:
            pct, done, total = m.groups()
            self._emit('overlay_progress', {'done': float(done) * 1048576, 'total': float(total) * 1048576})
            return
        m = self._ROUND_RE.search(msg)
        if m:
            self._round = int(m.group(1))
        if msg.startswith("[COHORT]") or msg.startswith("Training:") or "Pool matchmaking" in msg:
            kind = "wait" if "Pool matchmaking" in msg else "info"
        self._add_activity(msg, kind)
        # Keep the last log line visible in the old top bar too.
        if not msg.startswith("Pool matchmaking"):
            self._emit('log', msg)


def main(argv=None):
    p = argparse.ArgumentParser(description="CrowdGPT Burn GUI client")
    p.add_argument("--burn-bin", default="")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--device", default="auto")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    try:
        burn_bin = find_burn_bin(args.burn_bin)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    import webview

    api = BurnApi(burn_bin, args.server.rstrip("/"), args.device)
    window = webview.create_window(
        "CrowdGPT Burn", html=render_html(args.server.rstrip("/")),
        js_api=api, width=1000, height=720, min_size=(320, 240),
    )
    api._window = window

    def _loaded():
        threading.Thread(target=api._boot, daemon=True).start()

    subscribed = False
    for chain in (("events", "loaded"), ("loaded",)):
        try:
            obj = window
            for attr in chain:
                obj = getattr(obj, attr)
            obj += _loaded
            subscribed = True
            break
        except Exception:
            continue
    if not subscribed:
        threading.Timer(1.5, _loaded).start()
    webview.start(debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
