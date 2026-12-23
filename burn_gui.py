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
    return Path(os.environ.get("CROWDGPT_BURN_DIR") or (_xdg_data_dir() / app / "checkpoints" / "crowdgpt-burn"))


TOKEN_FILE = _burn_dir() / "auth_token.json"
BURN_LOG = _burn_dir() / "burn.log"


def find_burn_bin(explicit: str = "") -> str:
    candidates = [
        explicit,
        os.environ.get("CROWDGPT_BURN_BIN", ""),
        str(ROOT / "crowdgpt_burn" / "target" / "release" / "crowdgpt-burn"),
        str(ROOT / "crowdgpt_burn" / "target" / "debug" / "crowdgpt-burn"),
        str(ROOT / "crowdgpt-burn"),
        str(ROOT / "crowdgpt-burn.exe"),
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


def _client_version() -> str:
    try:
        text = (ROOT / "client.py").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^CLIENT_VERSION\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
        if m:
            return m.group(1).strip()
    except OSError:
        pass
    try:
        lines = (ROOT / "docs" / "version.txt").read_text(encoding="utf-8", errors="replace").splitlines()
        if lines and lines[0].strip():
            return lines[0].strip()
    except OSError:
        pass
    return "dev"


def render_html(server: str) -> str:
    html = (ROOT / "client.html").read_text(encoding="utf-8")
    logo = _svg_uri(ROOT / "docs" / "logo-app.svg")
    html = (
        html.replace("__LOGO__", logo)
        .replace("__LOGO_DARK__", logo)
        .replace("__VERSION__", _client_version())
        .replace("__PACKAGE_STATE__", "{}")
        .replace("__UPDATE_MODE__", "off")
        .replace(f'value="{DEFAULT_SERVER}"', f'value="{server}"')
    )
    # Live loss chart is the useful default for the Burn engine; no merged-round history yet.
    inject = (
        "<script>try{localStorage.setItem('crowdgpt-dz-loss-mode','live');"
        "localStorage.setItem('crowdgpt-show-activity','0')}catch(e){}</script>"
    )
    idx = html.lower().find("<script")
    if idx >= 0:
        html = html[:idx] + inject + html[idx:]
    return html


class BurnApi:
    def __init__(self, burn_bin: str, server: str, device: str = "auto"):
        self._burn_bin = burn_bin
        self._server = server
        self._device = device
        self._os = "darwin" if sys.platform == "darwin" else "windows" if os.name == "nt" else "linux"
        self._backend = "burn-metal" if self._os == "darwin" else "burn-cuda" if self._has_nvidia() else "burn-vulkan"
        if device in ("cuda", "vulkan", "metal"):
            self._backend = f"burn-{device}"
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
        self._log_file = None
        self._recent_lines = []
        self._tokenizer = None
        threading.Thread(target=self._load_tokenizer, daemon=True, name="burn-gui-tokenizer").start()
        threading.Thread(target=self._pump, daemon=True, name="burn-gui-pump").start()

    def _load_tokenizer(self):
        try:
            from transformers import AutoTokenizer

            for repo in ("Qwen/Qwen3-0.6B", "Vxtzq/Crowd-v1.6"):
                try:
                    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
                    if len(tok) >= 151000:
                        self._tokenizer = tok
                        return
                except Exception:
                    continue
        except Exception:
            pass
        try:
            from tokenizers import Tokenizer

            for repo in ("Qwen/Qwen3-0.6B", "Vxtzq/Crowd-v1.6"):
                try:
                    tok = Tokenizer.from_pretrained(repo)
                    if 151000 <= int(tok.get_vocab_size()):
                        self._tokenizer = tok
                        return
                except Exception:
                    continue
        except Exception:
            pass

    def _decode_ids(self, ids, max_chars=220):
        if self._tokenizer is not None:
            try:
                text = self._tokenizer.decode([int(i) for i in ids], skip_special_tokens=True)
                text = " ".join(text.split())
                if len(text) > max_chars:
                    text = text[:max_chars] + "…"
                return text or "…"
            except Exception:
                pass
        text = " ".join(f"#{int(i)}" for i in ids)
        return text[:max_chars] + ("…" if len(text) > max_chars else "")

    def _decode_one(self, token_id):
        return self._decode_ids([int(token_id)], max_chars=32) or "␠"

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
                self._emit(
                    "dash",
                    {
                        "at": time.time(),
                        "rounds": [],
                        "pending": None,
                        "activity": list(self._activity[-80:]),
                    },
                )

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
            self._emit("login_success", {"username": self._username or "saved session", "autologin": True})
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

    @staticmethod
    def _has_nvidia():
        if Path("/dev/nvidia0").exists():
            return True
        try:
            import pynvml

            pynvml.nvmlInit()
            ok = pynvml.nvmlDeviceGetCount() > 0
            pynvml.nvmlShutdown()
            return ok
        except Exception:
            pass
        if os.name == "nt":
            windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
            return (windir / "System32" / "nvcuda.dll").exists()
        return shutil.which("nvidia-smi") is not None

    @staticmethod
    def _has_amd():
        if Path("/dev/kfd").exists():
            return True
        try:
            for card in Path("/sys/class/drm").glob("card*/device/vendor"):
                if card.read_text().strip().lower() == "0x1002":
                    return True
        except Exception:
            pass
        if os.name == "nt":
            windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
            return (windir / "System32" / "amdhip64.dll").exists()
        return False

    def _available_backends(self):
        avail = {
            k: False
            for k in ("burn-cuda", "burn-rocm", "burn-vulkan", "burn-metal", "cuda", "rocm", "mps", "xpu", "cpu")
        }
        if self._os == "darwin":
            avail["burn-metal"] = True
        else:
            has_nv = self._has_nvidia()
            has_amd = self._has_amd()
            avail["burn-vulkan"] = True
            avail["burn-cuda"] = has_nv
            avail["burn-rocm"] = has_amd
            avail["rocm"] = has_amd
        return avail

    # ---- pywebview API used by client.html ----
    def get_backends(self):
        self._emit(
            "backends",
            {
                "available": self._available_backends(),
                "current": self._backend,
                "probing": False,
                "os": self._os,
            },
        )
        self._emit("vram", {"current": 0})
        self._emit("gpus", {"list": [], "current": 0, "selected": [0]})

    def set_backend(self, backend_name):
        if backend_name in ("burn-cuda", "burn-rocm", "burn-vulkan", "burn-metal"):
            self._backend = backend_name
        self.get_backends()

    def set_gpu(self, idx=None):
        self.get_backends()

    def set_vram(self, gb=0):
        self._emit("log", "Burn uses its own placement budget; VRAM limit is not used.")

    def set_ui_pref(self, key, value):
        return True

    def _burn_account(self, args, env):
        res = subprocess.run([self._burn_bin] + args, capture_output=True, text=True, env=env, check=False)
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
            self._emit("login_success", {"username": self._username or user})
        else:
            code = "network" if ("reach" in out.lower() or "network" in out.lower()) else "invalid_credentials"
            self._emit("login_error", {"code": code})

    def register(self, srv=None, user=None, email=None, password=None, remember=True):
        self._server = (srv or self._server or DEFAULT_SERVER).rstrip("/")
        threading.Thread(target=self._do_register, args=(user, email, password), daemon=True).start()

    def _do_register(self, user, email, password):
        env = os.environ.copy()
        env["CROWDGPT_PASSWORD"] = str(password or "")
        env["CROWDGPT_EMAIL"] = str(email or "")
        rc, out = self._burn_account(
            ["register", "--server", self._server, "--user", str(user or ""), "--email", str(email or "")], env
        )
        if rc == 0 and self._load_saved():
            self._anon = False
            self._emit("login_success", {"username": self._username or user})
        else:
            low = out.lower()
            code = "network" if "reach" in low else "username_taken" if "taken" in low else "register_failed"
            self._emit("login_error", {"code": code})

    def login_anon(self):
        self._anon = True
        self._username = "anonymous"
        self._emit("login_success", {"username": "anonymous"})

    def logout(self):
        self.stop()
        self._anon = False
        self._token = ""
        self._username = ""
        self._emit("logged_out", {})

    def start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self._anon and not self._load_saved():
            self._emit("log", "Sign in first, or use anonymous training.")
            self._emit("start_refused", {})
            return
        self._stop_requested = False
        device = {"burn-cuda": "cuda", "burn-rocm": "rocm", "burn-vulkan": "vulkan", "burn-metal": "metal"}.get(
            self._backend, self._device
        )
        # The full-device max layout runs out of VRAM in CUDA AdamW on a 12 GB card;
        # the head layout keeps the head on GPU and 12/24 blocks, well within budget.
        layout = "head" if device == "cuda" else "max"
        cmd = [self._burn_bin, "run", "--server", self._server, "--no-tui", "--device", device, "--layout", layout]
        if self._anon:
            cmd.append("--anon")
        env = os.environ.copy()
        env.setdefault("CUBECL_WGPU_MAX_TASKS", "64")
        try:
            BURN_LOG.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(BURN_LOG, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - kept open as the child log
            self._log_file.write("$ " + " ".join(cmd) + "\n")
        except Exception:
            self._log_file = None
        self._recent_lines = []
        self._emit("started", {})
        self._emit("status", "waiting")
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                start_new_session=(os.name != "nt"),
            )
        except Exception as exc:
            self._proc = None
            self._emit("log", f"Could not start Burn: {exc}")
            self._emit("status", "idle")
            return
        self._reader = threading.Thread(target=self._read_proc, args=(self._proc,), daemon=True)
        self._reader.start()

    def stop(self):
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self._stop_requested = True
            self._emit("stopped", {})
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
        self._emit("log", "Burn stops at the next micro-step.")
        self.stop()

    def open_github(self, url=None):
        webbrowser.open(str(url or "https://github.com/Vxtzq/CrowdGPT"))

    def open_install_folder(self):
        webbrowser.open(ROOT.as_uri())

    # ---- Burn log parser ----
    _STATUS_RE = re.compile(r"\[status\]\s+(\w+)")
    _TRAIN_RE = re.compile(r"\[train\]\s+step\s+(\d+)/(\d+)\s+loss=([0-9.]+)\s+tps=(\d+)\s+left=(-?[0-9.]+)m")
    _PROGRESS_RE = re.compile(r"\[progress\]\s+([0-9.]+)%\s+\(([0-9.]+)/([0-9.]+)\s+MB\)")
    _PREVIEW_RE = re.compile(r"\[preview\]\s+(\{.*\})")
    _ROUND_RE = re.compile(r"\bRound\s+(\d+)(?:/\d+)?\b")
    _LINE_RE = re.compile(r"^\d\d:\d\d:\d\d\s+\[(\w+)\]\s+(.*)$")

    def _read_proc(self, proc):
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if self._log_file is not None:
                    try:
                        self._log_file.write(line + "\n")
                    except Exception:
                        pass
                self._recent_lines.append(line)
                if len(self._recent_lines) > 40:
                    del self._recent_lines[:-30]
                self._handle_line(line)
        finally:
            rc = proc.wait()
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None
            if self._stop_requested:
                self._emit("status", "idle")
            else:
                text = "\n".join(self._recent_lines).lower()
                oom = any(
                    k in text
                    for k in ("out of device memory", "out of memory", "cuda_error_out_of_memory", "bad_alloc")
                )
                if oom:
                    self._emit("log", f"Burn a manqué de VRAM (OOM CUDA). Log complet : {BURN_LOG}")
                else:
                    detail = next((l for l in reversed(self._recent_lines) if "panicked" in l or "Error" in l), "")
                    extra = f" : {detail[:180]}" if detail else ""
                    self._emit("log", f"Burn exited with code {rc}{extra} (log : {BURN_LOG})")
                self._emit("status", "idle")
                if rc == 2:
                    self._emit("logged_out", {})
            self._proc = None

    def _handle_line(self, line):
        m = self._LINE_RE.match(line)
        level, msg = (m.group(1), m.group(2)) if m else ("INFO", line)
        kind = "bad" if level in ("ERROR", "WARNING") else "info"
        m = self._STATUS_RE.search(msg)
        if m:
            st = m.group(1).lower()
            if st in ("waiting", "downloading", "preparing", "training", "uploading", "idle"):
                self._emit("status", st)
            return
        m = self._TRAIN_RE.search(msg)
        if m:
            step, target, loss, tps, left = m.groups()
            if self._round == 0:
                self._round = 1
            self._emit(
                "stats",
                {
                    "step": int(step),
                    "target": int(target),
                    "loss": float(loss),
                    "tps": float(tps),
                    "time_left": float(left),
                    "round": self._round,
                },
            )
            return
        m = self._PROGRESS_RE.search(msg)
        if m:
            pct, done, total = m.groups()
            self._emit("overlay_progress", {"done": float(done) * 1048576, "total": float(total) * 1048576})
            return
        m = self._PREVIEW_RE.search(msg)
        if m:
            try:
                data = json.loads(m.group(1))
                cards = []
                for c in data.get("cards", []):
                    tid = int(c.get("target_id", 0))
                    pid = int(c.get("pred_id", 0))
                    cards.append(
                        {
                            "context": self._decode_ids(c.get("context_ids", [])),
                            "target": self._decode_one(tid),
                            "pred": self._decode_one(pid),
                            "match": tid == pid,
                            "prob": c.get("prob", 0.0),
                            "target_id": tid,
                            "pred_id": pid,
                        }
                    )
                self._emit("model_preview", {"step": data.get("step", 0), "cards": cards})
            except Exception:
                pass
            return
        m = self._ROUND_RE.search(msg)
        if m:
            self._round = int(m.group(1))
        if msg.startswith("[COHORT]") or msg.startswith("Training:") or "Pool matchmaking" in msg:
            kind = "wait" if "Pool matchmaking" in msg else "info"
        self._add_activity(msg, kind)
        # Keep the last log line visible in the old top bar too.
        if not msg.startswith("Pool matchmaking"):
            self._emit("log", msg)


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
        "CrowdGPT",
        html=render_html(args.server.rstrip("/")),
        js_api=api,
        width=1000,
        height=720,
        min_size=(320, 240),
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
