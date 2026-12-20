#!/usr/bin/env python3
"""
CrowdGPT GUI Client v4.18
v4.18 changes
  - The client never logs the user out by itself: a session the server refuses (401 confirmed three times by /auth/me) no longer
    deletes the saved session or returns to the login page; it waits (30 s up to 5 min) and resumes alone. Only Logout signs out.
  - Remember me is checked by default (client.html), so a restart no longer shows the login page.
  - A page reload puts the signed-in session back, and one evaluate_js call that never returns can no longer wedge the event
    pump (frozen login button while training carries on).
  - Linux watchdog: a page showing the login form while signed in (web view reset on its own) is detected within about 12 s and
    the session is put back. On Qt a reload cannot bring the pywebview bridge back (QtWebEngine hit pthread_create EAGAIN /
    bad_alloc, then "Registered new object after initialization"): the client restarts itself and resumes training, at most twice.
  - Stop after current task: a button (GUI/web) / the x key (terminal dashboard) stops training
    once the current task finishes and uploads, instead of aborting it. Clicking/pressing again cancels.

v4.17 and older: see git history.
v4.13 changes
  - Shared-mode projection on the embedding step. Measured 2026-11-27 -> 2026-12-04, the wte
    delta is 90.8% rank-1 and ~80% a constant shift every row receives, which grew ||wte||
    536 -> 970 in a week for 0.24 nat of held-out gain. Every optimizer step now keeps
    CROWDGPT_EMB_SHARED (default 0.1) of the step's row-mean and 100% of the per-token part.
    This is a subspace projection, not a magnitude clamp: it never touches the weights on its
    own and cannot amplify anything (||P|| = 1). CROWDGPT_EMB_SHARED=1 disables it.
  - The projection starts at CROWDGPT_EMB_SHARED_AT (default 2026-12-05T18:00:00Z, about 6 h
    after the release), not on install, so the fleet can update first. The switch is keyed to the
    task's server-side `createdAt`, so every member of a pool computes the same beta; if the
    coordinator does not send it, beta stays 1.0 and this build behaves exactly like 4.12. From
    the switch on, set the coordinator's min_client_version to 4.13: a 4.12 delta has 100% of the
    shared mode while a 4.13 delta has 10%, and the cross-check would flag the pair.

v4.12 changes
  - Fixed: after one failed sign-in (wrong password, coordinator unreachable) Sign in, Create account and Continue
    anonymously stayed disabled until a restart. Dashboard action errors show text instead of their i18n key.
  - Fixed: the import-time cache prune is gone again (#197), and a --gpu worker prunes only its own delta folder (#210).
  - The tab icon is the hexagon without a "C" (#204).

v4.11 changes
  - Fixed: the v4.10 page shipped a duplicated, unterminated script block, so the desktop window rendered with no
    text at all (every label is filled by the page's i18n script, and window.handleEvent was never defined).
    client.html parses again and the dashboard text is back.

v4.4 changes
  - Update consent: on first launch the GUI asks once (A never / B ask before updating, with a GitHub link / C automatic);
    nothing installs before the answer. Change it later via "Update settings" in the footer.
    CROWDGPT_UPDATE_POLICY=off|ask|auto overrides it; headless/CLI/web keep automatic updates unless set.
  - Optimizer offload ("rung 0", CROWDGPT_OPTIM_OFFLOAD=auto|1|0): on CUDA with fp32 AdamW, the Adam state and an
    fp32 master copy of GPU-resident parameters move to pinned host RAM, so small cards keep the head and more
    blocks on the GPU instead of streaming them. Same update rule, delta within run-to-run noise. Falls back to the
    standard placement on build OOM; the VRAM ladder still applies during training.

v3.4 changes
  - Auto-pause: VRAM is measured as growth since start (the CUDA context and desktop were counted as "another app"), 4 samples of debounce
  - Stop now fully releases VRAM (the degradation ladder kept the model alive after Stop)
  - Auto-pause: training stops when another app (game, render, …) starts using the GPU/CPU/RAM;
    disable with CROWDGPT_ACTIVITY_PAUSE=0, tune with CROWDGPT_ACTIVITY_PAUSE_INTERVAL/CPU/RAM/VRAM

v3.3 changes
  - Fixed: registration sent a corrupted e-mail field
  - Fixed: Hugging Face weight check (expected_sha) crashed after every download and forced the slow coordinator stream
  - Fixed: a client no longer retrains the task whose delta it is still uploading
  - Weight prefetch waits for the upload to finish instead of competing with it for bandwidth

v3.2 changes
  - Merged pull requests
  - Many bugfixes
v3.1 changes
  - Fixed register bugs
  - Background upload: training continues while the previous delta uploads (max 1 upload in flight;
    a finished delta waits for the running upload before starting its own)
v3.0 changes
  - Enhanced CLI client
  - better Engram training
  - Merged pull requests

v2.9 changes
  - Crisp app icon: multi-size icon (16..256 px) rendered natively from the logo SVG and embedded in the client.
    Windows picks the right size for the window's DPI (title bar, taskbar, Alt-Tab); Linux/Qt uses the real
    16/24/32/48/... images instead of down-scaling one 256 px PNG; GTK gets a full icon list.
  - Weights are cached by FILE CONTENT (Hugging Face sha256), not by commit. If the weights file on Hugging Face
    did not change (new commit, same bytes) nothing is downloaded again. Only the changed file is fetched.

v2.8 changes
  - Fixed buttton bugs again!

v2.7 changes
  - fix UI button bugs
  - Same user on multiple devices
  - Fixed missing import
  - Clarified auto-login
  - Less false-flags
  - fixed XPU backend
  - fixed random OOMs
  - Smoothed out loss reported by clients
v2.0 changes (dynamic optimizer adaptation):
  - Reports optimizer capabilities to server: X-Client-Optim-Can-Fp32, X-Client-Optim-Can-8bit
  - Honors crossCheck.targetOptimizer from the pool (asymmetric: fp32 accepts any, 8bit requires native)
  - recommend_batch_size() and _build_optimizers() accept force_mode so a native-8bit client
    can be downgraded to fp32 without OOMing on the wrong bs estimate
  - _on_step_down preserves force_mode across OOM recovery (otherwise pool mismatch mid-round)
  - Round aborts if server forces adamw8bit and client cannot (defensive; v2 server filters this)
  - X-Client-Optim continues to report native preference; forced mode goes into the new headers

v1.9 changes (retained):
  - Engram training ENABLED by default (CROWDGPT_ENGRAM=0 to disable)
  - Engram wired into forward pass (x = x + self.engram(idx))
  - Reports X-Client-Autocast and X-Client-Optim to the coordinator
  - Honors targetAutocast=fp32 from the pool (disables AMP)
  - CPU batch-size capped at 2 (prevents "bs=128 on CPU" advertisement)
  - Reports X-Client-Engram for forward-compat server matching
  - Fix a freeze on certain computers on startup
"""

import os

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")
# PYTORCH_{CUDA,ALLOC}_CONF defaults are set after the torch import below: on ROCm
# builds the CUDA variable (not the HIP one) drives the allocator, and expandable
# segments there reserve tens of GiB of VA segments on the first allocation
# (measured: one Block.to(cuda) -> +45 GiB RSS, avail 52 -> 7 GiB). Non-ROCm CUDA
# keeps expandable segments; ROCm gets them off. User presets always win.
# torch._inductor spawns one compile worker per core (up to 32) the first time anything in
# the process graph-compiles, and each worker carries its own copy of the torch runtime:
# 32 extra processes, about 0.2 GB of resident memory each, for a pool the client never
# asked for. One worker still answers any lazy compile; the other 31 are pure overhead.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import re, sys, io, json, time, struct, math, gc, threading, queue, base64, logging, tempfile, atexit, subprocess, hashlib, shutil, ctypes, signal, argparse, datetime, uuid, getpass
_DOCTOR_ONLY = __name__ == "__main__" and "--doctor" in sys.argv[1:]
if _DOCTOR_ONLY:
    sys.dont_write_bytecode = True
import platform
from html import unescape as _html_unescape
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler

from html import escape as _html_escape
import webbrowser
# pythonw.exe (what CrowdGPT.pyw / the Start-Menu shortcut use) starts with sys.stdout/sys.stderr = None: every print() or
# logging StreamHandler would raise. Give them a sink.
for _n in ("stdout", "stderr"):
    if getattr(sys, _n, None) is None:
        try: setattr(sys, _n, open(os.devnull, "w", encoding="utf-8", errors="replace"))
        except Exception: pass
import importlib.metadata as importlib_metadata
from pathlib import Path

try:
    import termios, tty, select
    _POSIX_KEYS = True
except Exception:
    termios = tty = select = None
    _POSIX_KEYS = False
try:
    import msvcrt
except Exception:
    msvcrt = None

# Linux/WebKitGTK: a white, empty window usually means the web view lost its GPU context (NVIDIA drivers, or VRAM taken
# by training). The dashboard is simple, so render it in software and keep the GPU for training.
# CROWDGPT_WEBKIT_GPU=1 keeps WebKit's GPU rendering.
if sys.platform.startswith("linux") and os.environ.get("CROWDGPT_WEBKIT_GPU", "0") != "1":
    os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1")
    os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")
try:
    import webview
    _WEBVIEW_OK = True
    _WEBVIEW_ERR = None
except Exception as _e:
    webview = None
    _WEBVIEW_OK = False
    _WEBVIEW_ERR = _e

import numpy as np
import torch
if getattr(torch.version, "hip", None):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:False")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import torch.nn as nn
import torch.nn.functional as F
import requests
from torch.utils.checkpoint import checkpoint
try:
    # Optional helper module (ReLoRA paradigm). The auto-updater only ships client.py and
    # client.html, so a missing crowd_relora.py must never stop the stock client from starting.
    from crowd_relora import LoRALinear as _LoRALinear
except Exception:
    class _LoRALinear(nn.Module):  # never instantiated: isinstance() is simply always False
        pass
import http.client
from requests.exceptions import ChunkedEncodingError
import gzip
import zlib

try:
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box as rich_box
    _RICH_OK = True
except Exception:
    # Rich is optional; the client still runs with plain line logs.
    Console = Group = Layout = Live = Panel = Table = Text = None
    rich_box = None
    _RICH_OK = False

from collections import deque

if _WEBVIEW_OK:
    logging.getLogger("pywebview").setLevel(logging.CRITICAL)
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name)
    if _stream is None:
        _stream = open(os.devnull, "w", encoding="utf-8")
    elif getattr(_stream, "buffer", None) is not None:
        _stream = io.TextIOWrapper(_stream.buffer, encoding="utf-8", errors="replace")
    setattr(sys, _stream_name, _stream)
del _stream_name, _stream
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

TIMING_ENV_VAR = "CROWDGPT_TIMING_LOG"


class TimingRecorder:
    """Opt-in per-round phase timer. Construction and writes never raise."""

    def __init__(self, path=None, round_id=None):
        raw = path if path is not None else os.environ.get(TIMING_ENV_VAR, "")
        self.path = Path(raw).expanduser() if str(raw).strip() else None
        self.round = round_id
        self.started = time.monotonic()
        self.enabled = self.path is not None
        self._finished = False
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls):
        return cls()

    def set_round(self, round_id):
        if round_id is not None:
            self.round = int(round_id)

    def phase(self, name, seconds, *, bytes=0, tokens=0, ok=True, **extra):
        if not self.enabled:
            return
        row = {
            "schema": "ng-timing-1",
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
            "round": self.round,
            "phase": name,
            "seconds": round(max(0.0, float(seconds)), 6),
            "bytes": int(max(0, bytes)),
            "tokens": int(max(0, tokens)),
            "ok": bool(ok),
        }
        for key, value in extra.items():
            if value is not None and isinstance(value, (str, int, float, bool)):
                row[key] = value
        line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except OSError:
            pass

    def finish(self, *, ok=True, error=None):
        with self._lock:
            if self._finished:
                return
            self._finished = True
        fields = {"error": error} if error else {}
        self.phase("total", time.monotonic() - self.started, ok=ok, **fields)


CLIENT_VERSION = "4.36"
VERSION_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/docs/version.txt"
CLIENT_URL  = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/client.py"
# The client is not one file any more: `crowd_sparse` is imported lazily, so an install that
# lacks it starts, trains, and only fails the moment the coordinator asks for sparse deltas.
# It is published and signed alongside client.py so an update can deliver it.
SPARSE_URL  = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/crowd_sparse.py"
HTML_URL    = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/client.html"
VERSION_SIG_URL = VERSION_URL + ".sig"

UPDATE_PUBKEYS = [
    "rVmzV5syTbiv3okEACObqUyZDNa1S5iWZHKpTJJs8kc=",
    "ZF5A5Wt9+Gwib8hlPYH0Uqxk+gdhmMadETKy+60NT5A=",
]

_ED_P = 2 ** 255 - 19
_ED_L = 2 ** 252 + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)

class UnitCheckpoint:
    """Opt-in mid-unit resume: model + optimizer + counters every N steps.

    Off by default because a full state dict is ~1.4 GB. Enable with
    CROWDGPT_UNIT_CHECKPOINT_EVERY=<steps>; a checkpoint is keyed by task id and
    removed once the delta is handed to the uploader.
    """
    def __init__(self, task_id, every):
        safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(task_id))[:120]
        self.path = _state_dir() / "unit_resume" / f"{safe}.pt"
        self.every = max(0, int(every))
        self._last = 0

    @classmethod
    def from_env(cls, task_id):
        try: every = int(os.environ.get("CROWDGPT_UNIT_CHECKPOINT_EVERY", "0") or 0)
        except ValueError: every = 0
        return cls(task_id, every)

    @property
    def enabled(self): return self.every > 0

    def load(self, model, optimizers):
        if not self.enabled or not self.path.exists(): return None
        applied = False
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=False)
            model_state = state["model"]
            if isinstance(optimizers[0], _MultiOpt): optimizers[0].check_state_dict(state["optim_base"])
            applied = True   # a failure from here on can leave a partial restore, so the round must stop
            model.load_state_dict(model_state, strict=False)
            for opt, key in zip(optimizers, ("optim_base", "optim_engram")):
                opt.load_state_dict(state[key])
            return state.get("counters") or {}
        except Exception as e:
            self.clear()
            if applied: raise RuntimeError(f"Unit checkpoint application failed: {e}") from e
            log.warning(f"Unit checkpoint load failed ({e}); starting the unit over")
            return None

    def maybe_save(self, model, optimizers, *, micro_step, tt, loss_sum, loss_sq, loss_count, opt_steps=0):
        if not self.enabled or micro_step - self._last < self.every: return
        self._last = micro_step
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            torch.save({"schema": "ng-unit-1", "model": model.state_dict(),
                        "optim_base": optimizers[0].state_dict(),
                        "optim_engram": optimizers[1].state_dict(),
                        "counters": {"micro_step": int(micro_step), "tokens": int(tt),
                                     "loss_sum": float(loss_sum), "loss_sq": float(loss_sq),
                                     "loss_count": int(loss_count), "opt_steps": int(opt_steps)}},
                       tmp)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning(f"Unit checkpoint save failed: {e}")
            try: tmp.unlink()
            except OSError: pass

    def clear(self):
        try: self.path.unlink(missing_ok=True)
        except OSError as e: log.warning(f"Could not delete unit checkpoint {self.path}: {e}")

def _ed_recover_x(y, sign):
    if y >= _ED_P: return None
    x2 = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_P - 2, _ED_P) % _ED_P
    if x2 == 0: return None if sign else 0
    x = pow(x2, (_ED_P + 3) // 8, _ED_P)
    if (x * x - x2) % _ED_P: x = x * _ED_I % _ED_P
    if (x * x - x2) % _ED_P: return None
    return _ED_P - x if (x & 1) != sign else x

def _ed_add(p, q):
    a = (p[1] - p[0]) * (q[1] - q[0]) % _ED_P
    b = (p[1] + p[0]) * (q[1] + q[0]) % _ED_P
    c = 2 * p[3] * q[3] * _ED_D % _ED_P
    d = 2 * p[2] * q[2] % _ED_P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _ED_P, g * h % _ED_P, f * g % _ED_P, e * h % _ED_P)

def _ed_mul(s, p):
    r = (0, 1, 1, 0)
    while s > 0:
        if s & 1: r = _ed_add(r, p)
        p = _ed_add(p, p)
        s >>= 1
    return r

def _ed_decode(b):
    y = int.from_bytes(b, "little")
    sign, y = y >> 255, y & ((1 << 255) - 1)
    x = _ed_recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % _ED_P)

_ED_GY = 4 * pow(5, _ED_P - 2, _ED_P) % _ED_P
_ED_G = (_ed_recover_x(_ED_GY, 0), _ED_GY, 1, _ed_recover_x(_ED_GY, 0) * _ED_GY % _ED_P)

def ed25519_verify(public_key, message, signature):
    try:
        if len(public_key) != 32 or len(signature) != 64: return False
        a, r = _ed_decode(public_key), _ed_decode(signature[:32])
        s = int.from_bytes(signature[32:], "little")
        if a is None or r is None or s >= _ED_L: return False
        h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _ED_L
        lhs, rhs = _ed_mul(s, _ED_G), _ed_add(r, _ed_mul(h, a))
        return (lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_P == 0 and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_P == 0
    except Exception: return False

class AuthRejected(Exception): pass
class CohortAbort(Exception): pass
class CohortMemoryAbort(CohortAbort):
    """A cohort round ran out of accelerator memory (the round cannot fall back to CPU)."""
class CohortKernelAbort(CohortAbort):
    """In-cohort DeltaNet kernel ('fla') failure that recovers by rejoining next round as 'torch'."""
class ArchIncompatible(Exception): pass
class CoordinatorRejected(Exception):
    def __init__(self, message, status=None): super().__init__(message); self.status = status   # HTTP 403 or 426
class UploadUnconfirmed(Exception): pass   # the delta may have landed, but the coordinator never said so

def _parse_version(v):
    try: return tuple(int(x) for x in str(v).strip().split("-")[0].split(".")[:4])
    except Exception: return (0,)

def _verify_manifest(manifest_bytes, sig_text, pubkeys=None):
    try: sig = base64.b64decode(str(sig_text).strip(), validate=True)
    except Exception: return False
    for k in (UPDATE_PUBKEYS if pubkeys is None else pubkeys):
        try:
            if ed25519_verify(base64.b64decode(k), manifest_bytes, sig): return True
        except Exception: continue
    return False

def _parse_manifest(manifest_bytes):
    lines = [l.strip() for l in manifest_bytes.decode("utf-8").replace("\r\n", "\n").split("\n") if l.strip()]
    m = {"version": lines[0]}
    for l in lines[1:]:
        if ":" in l:
            k, v = l.split(":", 1)
            m[k.strip().lower()] = v.strip()
    return m

def _is_sha256(h): return isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)

# Files the manifest may pin beyond client.py/client.html. Kept out of _fetch_remote_version's
# return value on purpose: its three-tuple is consumed in several places, and a manifest without
# `sha256_clientsparse` (any release before 4.8) must keep working exactly as before.
_REMOTE_EXTRA = {}

# Modules imported lazily (the low-memory MX250 path, the overview dashboard), each pinned by its
# own manifest key. They are fetched at first use rather than through the updater: the updater
# delivers exactly client.py/client.html/crowd_sparse.py, and it is the *old* client that runs
# during an update, so a release that introduces new modules cannot ship them through that path.
# Nothing here is executed unless the signed manifest pins its hash.
_EXTRA_MODULES = {
    "mx250_tiled.py": "sha256_mx250tiled",
    "mx250_head.py": "sha256_mx250head",
    "mx250_budget.py": "sha256_mx250budget",
    "mx250_engram_pages.py": "sha256_mx250engrampages",
    "crowd_dash.py": "sha256_crowddash",
}
_MX250_MODULES = [n for n in _EXTRA_MODULES if n.startswith("mx250_")]
EXTRA_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/"

def _extra_module_outdated(name):
    """True when an update left an older copy of this module next to client.py: the signed release of
    this exact version pins another hash. A git checkout is left alone, its copy may be work in progress."""
    base = Path(__file__).resolve().parent
    if (base / ".git").exists(): return False
    try: src = (base / name).read_text(encoding="utf-8")      # text mode: on Windows it is saved with CRLF
    except (OSError, UnicodeDecodeError): return False
    version = _fetch_remote_version()[0]
    want = _REMOTE_EXTRA.get(name)
    return version == CLIENT_VERSION and bool(want) and hashlib.sha256(src.encode("utf-8")).hexdigest() != want

def _ensure_extra_modules(names=None, refresh=False):
    """Download any of these pinned modules (all of them by default) that is missing next to
    client.py, then let the caller import it. refresh=True replaces the copies already there too."""
    base = Path(__file__).resolve().parent
    missing = [n for n in (names or _EXTRA_MODULES) if refresh or not (base / n).exists()]
    if not missing: return
    _fetch_remote_version()      # (re)reads the signed manifest into _REMOTE_EXTRA
    for name in missing:
        want = _REMOTE_EXTRA.get(name)
        if not want:
            raise RuntimeError(
                f"{name} is missing and the signed release does not pin it. Copy it next to "
                f"client.py from the repository, or ship it with a signed release.")
        try:
            r = requests.get(EXTRA_URL + name, timeout=60); r.raise_for_status(); src = r.text
        except Exception as e:
            raise RuntimeError(f"could not download {name}: {e}") from e
        if hashlib.sha256(src.encode('utf-8')).hexdigest() != want:
            raise RuntimeError(f"{name} does not match the hash in the signed release")
        try: compile(src, name, "exec")
        except Exception as e:
            raise RuntimeError(f"{name} does not compile: {e}") from e
        tmp = base / (name + ".new")
        tmp.write_text(src, encoding="utf-8")
        os.replace(tmp, base / name)
        log.info(f"installed {name} ({want[:12]}… from the signed release)")

def _fetch_remote_version():
    if not UPDATE_PUBKEYS: return None, None, None
    try:
        rv = requests.get(VERSION_URL, timeout=5); rv.raise_for_status()
        rs = requests.get(VERSION_SIG_URL, timeout=5); rs.raise_for_status()
        manifest = rv.content
        if not _verify_manifest(manifest, rs.text): return None, None, None
        m = _parse_manifest(manifest)
        exp = m.get("expires")
        if exp and datetime.datetime.now(datetime.timezone.utc).date() > datetime.date.fromisoformat(exp): return None, None, None
        hash_py, hash_html = m.get("sha256_clientpy", "").lower(), m.get("sha256_clienthtml", "").lower()
        if not (_is_sha256(hash_py) and _is_sha256(hash_html)): return None, None, None
        # A pinned module the manifest declares must be well formed; one it does not mention is
        # simply not distributed, which is what every pre-4.8 manifest looks like.
        for _fname, _key in {"crowd_sparse.py": "sha256_clientsparse",
                             **_EXTRA_MODULES}.items():
            _h = m.get(_key, "").lower()
            if _h:
                if not _is_sha256(_h): return None, None, None
                _REMOTE_EXTRA[_fname] = _h
            else:
                _REMOTE_EXTRA.pop(_fname, None)
        return m["version"], hash_py, hash_html
    except Exception: return None, None, None

def _download_new_client(expected_version, expected_hash_py=None, expected_hash_html=None):
    try:
        response = requests.get(CLIENT_URL, timeout=60); response.raise_for_status(); code = response.text
        response = requests.get(HTML_URL, timeout=60); response.raise_for_status(); html = response.text
    except Exception as e:
        log.warning(f"Could not download client update: {e}"); return None
    if not (_is_sha256(expected_hash_py) and _is_sha256(expected_hash_html)): return None
    if hashlib.sha256(code.encode('utf-8')).hexdigest() != expected_hash_py: return None
    if hashlib.sha256(html.encode('utf-8')).hexdigest() != expected_hash_html: return None
    try: compile(code, "client.py", "exec")
    except Exception: return None
    if not any(m in code for m in (f'CLIENT_VERSION = "{expected_version}"', f"CLIENT_VERSION = '{expected_version}'")): return None
    if not html.lstrip().lower().startswith("<!doctype html") and "<html" not in html[:500].lower(): return None
    if not all(ph in html for ph in ("__LOGO__", "__LOGO_DARK__", "__VERSION__")): return None
    want_sparse = _REMOTE_EXTRA.get("crowd_sparse.py")
    if not want_sparse:
        return code, html
    try:
        sparse = requests.get(SPARSE_URL, timeout=60); sparse.raise_for_status(); sparse = sparse.text
    except Exception as e:
        log.warning(f"Could not download crowd_sparse.py: {e}"); return None
    if hashlib.sha256(sparse.encode('utf-8')).hexdigest() != want_sparse: return None
    try: compile(sparse, "crowd_sparse.py", "exec")
    except Exception: return None
    return code, html, sparse

def _apply_update(new_files):
    if (not isinstance(new_files, tuple) or len(new_files) not in (2, 3)
            or not all(isinstance(x, str) for x in new_files)): return False
    base = Path(__file__).resolve().parent
    targets = {base / n: c for n, c in zip(("client.py", "client.html", "crowd_sparse.py"),
                                           new_files)}
    backups, temps, replaced = {}, {}, []
    try:
        for target, content in targets.items():
            if target.exists():
                backup = target.with_name(target.name + ".bak"); shutil.copy2(str(target), str(backup)); backups[target] = backup
            tmp = target.with_name(target.name + ".new")
            tmp.write_text(content, encoding="utf-8")
            if target.exists():
                try: os.chmod(str(tmp), target.stat().st_mode)
                except OSError: pass
            temps[target] = tmp
        for target, tmp in temps.items():
            os.replace(str(tmp), str(target)); replaced.append(target)
        return True
    except Exception as e:
        log.error(f"Could not apply update: {e}; attempting rollback")
        for target in reversed(replaced):
            try:
                b = backups.get(target)
                if b is not None and b.exists(): os.replace(str(b), str(target))
                elif target.exists(): target.unlink()
            except Exception: pass
        return False
    finally:
        for tmp in temps.values():
            try: tmp.unlink(missing_ok=True)
            except Exception: pass

def _newer_release():
    """(version, files) of a newer signed release, downloaded and checked but not installed, or (None, None)."""
    remote, hash_py, hash_html = _fetch_remote_version()
    if not remote or _parse_version(remote) <= _parse_version(CLIENT_VERSION): return None, None
    downloaded = _download_new_client(remote, hash_py, hash_html)
    return (remote, downloaded) if downloaded else (None, None)

def check_for_update():
    _version, downloaded = _newer_release()
    return bool(downloaded and _apply_update(downloaded))

def _restart_self(resume_training=False):
    # resume_training=True only when an update lands WHILE training: the new process then logs back in and resumes by itself
    if resume_training: os.environ["CROWDGPT_RESUME_TRAINING"] = "1"
    else: os.environ.pop("CROWDGPT_RESUME_TRAINING", None)
    python = sys.executable; script = str(Path(__file__).resolve()); args = [python, script] + sys.argv[1:]
    if os.name == "nt":
        subprocess.Popen(args, close_fds=True, creationflags=0x00000008)
        # Always terminate the old process tree immediately: sys.exit on the main thread can leave the
        # old Qt/WebView window alive while the new process opens its own, doubling RAM on every update.
        os._exit(0)
    else: os.execv(python, args)

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
if not _DOCTOR_ONLY:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
AUTH_TOKEN_FILE = CHECKPOINT_DIR / "auth_token.json"
GPU_SELECTION_FILE = CHECKPOINT_DIR / "selected_gpu.json"
DEVICE_ID_FILE = CHECKPOINT_DIR / "device_id.json"
WEB_TOKEN_FILE = CHECKPOINT_DIR / "web_token"
# Files one training process owns: delta temp files, unit checkpoints, the stall trace, and the suffix of its partial
# weight downloads. A --gpu worker (_pin_gpu) moves them to checkpoints/gpu-<tag>/ and tags its downloads, so
# workers sharing one install never append to, prune or overwrite each other's. Without --gpu nothing moves.
_GPU_PIN = None; _GPU_TAG = ""; _PART_SUFFIX = ".part"
_MULTI_GPU_INDICES = []

def _state_dir():
    return CHECKPOINT_DIR / f"gpu-{_GPU_TAG}" if _GPU_TAG else CHECKPOINT_DIR

def _client_log_dir():
    state = CHECKPOINT_DIR.resolve().parent
    return state / "logs"


def _write_private(path, text):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f: f.write(text)
    try: os.chmod(str(path), 0o600)
    except OSError: pass

@contextmanager
def _local_file_lock(path):
    """Serialize cooperating processes on a sibling file that never gets replaced."""
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), "r+b") as lock:
        if os.name == "nt":
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                # The CRT asks for locks to be released before the file is closed.
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield



# ---- update consent (asked once, in the GUI, on a fresh install) ----
UPDATE_POLICY_FILE = CHECKPOINT_DIR / "update_policy.json"
GITHUB_URL = "https://github.com/Vxtzq/CrowdGPT"
_UPDATE_ALIASES = {"a": "off", "off": "off", "never": "off", "no": "off", "0": "off",
                   "b": "ask", "ask": "ask",
                   "c": "auto", "auto": "auto", "yes": "auto", "1": "auto"}
_UPDATE_PROMPTED = set()             # versions already announced this session (ask mode shows each once)
_UPDATE_APPROVED = threading.Event() # user pressed "Update now" while a round was running: apply at the round boundary

def _update_mode():
    """off | ask | auto | pending. CROWDGPT_UPDATE_POLICY (a/b/c or off/ask/auto) wins, then the saved choice.
    Nothing chosen yet: the desktop GUI is 'pending' (no update installs until the user answers the popup);
    headless/CLI/web/Docker keep the historical behaviour, 'auto'."""
    env = os.environ.get("CROWDGPT_UPDATE_POLICY", "").strip().lower()
    if env in _UPDATE_ALIASES: return _UPDATE_ALIASES[env]
    try:
        m = _UPDATE_ALIASES.get(str(json.loads(UPDATE_POLICY_FILE.read_text(encoding="utf-8")).get("mode", "")).lower())
        if m: return m
    except Exception: pass
    return "pending" if _GUI_MODE else "auto"

def _save_update_mode(mode):
    mode = _UPDATE_ALIASES.get(str(mode).strip().lower())
    if not mode: return None
    _write_private(UPDATE_POLICY_FILE, json.dumps({"mode": mode, "chosen_at": int(time.time())}))
    return mode

# ---- desktop appearance (theme, custom CSS, tab icon) ----
UI_PREFS_FILE = CHECKPOINT_DIR / "ui_prefs.json"
UI_PREF_KEYS = frozenset({"crowdgpt-theme", "crowdgpt-user-theme", "crowdgpt-favicon",
                          "crowdgpt-show-activity", "crowdgpt-dz-loss-mode"})  # client.html's localStorage keys
UI_PREF_MAX_CHARS = 65536
_UI_PREFS_LOCK = threading.Lock()  # pywebview runs every js_api call on its own thread

def _valid_ui_pref(key, value):
    return isinstance(key, str) and key in UI_PREF_KEYS and isinstance(value, str) and len(value) <= UI_PREF_MAX_CHARS

def _load_ui_prefs():
    """Saved appearance settings; {} when the file is missing or unreadable."""
    try: return {k: v for k, v in json.loads(UI_PREFS_FILE.read_text(encoding="utf-8")).items() if _valid_ui_pref(k, v)}
    except Exception: return {}

def _save_ui_pref(key, value):
    """Save one appearance setting, or remove it when value is None. Anything invalid is ignored."""
    if not _valid_ui_pref(key, "" if value is None else value): return
    with _UI_PREFS_LOCK:
        prefs = _load_ui_prefs()
        if value is None: prefs.pop(key, None)
        else: prefs[key] = value
        try: _write_private(UI_PREFS_FILE, json.dumps(prefs))
        except OSError as e: log.warning(f"[ui] could not save appearance settings: {e}")

ROCM_AUTOUPDATE_DEPRECATED = ("CROWDGPT_ROCM_AUTOUPDATE is deprecated. To disable automated updates, use "
                              "CROWDGPT_NO_UPDATE=1 instead. Auto-updates for ROCm is now supported by default.")
_ROCM_AUTOUPDATE_WARNED = threading.Event()

def _no_update_env():
    """True when the environment turns updates off: CROWDGPT_NO_UPDATE=1, or, on a ROCm build of PyTorch
    only, the deprecated CROWDGPT_ROCM_AUTOUPDATE=0.

    Until 4.23 CROWDGPT_ROCM_AUTOUPDATE gated updates on ROCm by itself (they ran only when it was 1), so
    ROCm installs made with install.sh never updated. It no longer blocks anything on its own; any value
    logs the deprecation warning once, and only 0 is read, as a toggle for CROWDGPT_NO_UPDATE=1 on ROCm."""
    rocm = os.environ.get("CROWDGPT_ROCM_AUTOUPDATE", "").strip()
    if rocm and not _ROCM_AUTOUPDATE_WARNED.is_set():
        _ROCM_AUTOUPDATE_WARNED.set()
        log.warning(ROCM_AUTOUPDATE_DEPRECATED)
    rocm_off = rocm == "0" and bool(getattr(torch.version, "hip", None))
    return os.environ.get("CROWDGPT_NO_UPDATE", "").strip() == "1" or rocm_off

def _offer_update(emit):
    """'Ask' mode: announce a newer signed release once per version; nothing is downloaded or installed."""
    remote, _hp, _hh = _fetch_remote_version()
    if not remote or _parse_version(remote) <= _parse_version(CLIENT_VERSION): return None
    if remote not in _UPDATE_PROMPTED:
        _UPDATE_PROMPTED.add(remote)
        emit('update_available', {"version": remote, "current": CLIENT_VERSION, "url": GITHUB_URL + "/commits/main"})
    return remote

def _save_auth_token(server, username, token, remember=True):
    _write_private(AUTH_TOKEN_FILE, json.dumps({
        "token": token,
        "username": username,
        "server": server,
        "remember": bool(remember),
    }))

def _migrate_cwd_checkpoints():
    old = Path.cwd() / "checkpoints"
    try:
        if not old.is_dir() or old.resolve() == CHECKPOINT_DIR: return
    except OSError: return
    for name in ("hf_weights", "auth_token.json", "selected_backend.json", "selected_vram.json"):
        src, dst = old / name, CHECKPOINT_DIR / name
        if src.exists() and not dst.exists():
            try: shutil.move(str(src), str(dst)); log.info(f"[cache] moved {src} -> {dst}")
            except Exception as e: log.warning(f"[cache] could not move {src}: {e}")
    try: old.rmdir()
    except OSError: pass

if not _DOCTOR_ONLY:
    try: _migrate_cwd_checkpoints()
    except Exception: pass
    if AUTH_TOKEN_FILE.exists():
        try: os.chmod(str(AUTH_TOKEN_FILE), 0o600)
        except OSError: pass

def _load_or_create_device_id() -> str:
    """Stable per-install ID used to distinguish multiple devices on one account.
    The coordinator keys per-client dicts on user:<uuid>:dev:<device>, so two
    devices running the same account are treated as distinct training clients
    (separate pools, delta slots, quotas). The UUID part is still used for
    user-level bans / trust / token accounting."""
    def _read_id():
        try:
            v = json.loads(DEVICE_ID_FILE.read_text()).get("id")
            if isinstance(v, str) and 8 <= len(v) <= 32: return v
        except Exception:
            pass
        return None

    winner = _read_id()
    if winner: return winner
    new_id = uuid.uuid4().hex[:16]
    payload = json.dumps({"id": new_id, "created": time.time()})
    for _ in range(3):
        try:
            fd = os.open(str(DEVICE_ID_FILE), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # Another process won the create race. Give it a moment to finish writing,
            # then use its ID so both instances agree on one device identity.
            for _ in range(20):
                winner = _read_id()
                if winner: return winner
                time.sleep(0.05)
            # A corrupt/empty file would otherwise make every launch generate a new
            # ID; clear it and retry the exclusive create (bounded).
            try: os.unlink(str(DEVICE_ID_FILE))
            except OSError: break
            continue
        except OSError:
            return new_id
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload); f.flush(); os.fsync(f.fileno())
            return new_id
        except Exception:
            try: os.unlink(str(DEVICE_ID_FILE))
            except OSError: pass
            return new_id
    return new_id

DEVICE_ID = None
if not _DOCTOR_ONLY:
    DEVICE_ID = _load_or_create_device_id()
    log.info(f"[device] id={DEVICE_ID[:8]}… ({DEVICE_ID_FILE.name})")

_FILE_EVENTS = logging.getLogger("crowdgpt.file_events")
_FILE_EVENTS.setLevel(logging.INFO)
_FILE_EVENTS.propagate = False
_LOG_QUERY_SECRET = re.compile(r"(?i)([?&](?:token|access_token|signature|x-amz-signature|x-goog-signature|x-amz-security-token|sig)=)[^&\s\"']+")
_LOG_URL_USERINFO = re.compile(r"(https?://)[^/\s]+@", re.IGNORECASE)
_LOG_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]+")


class _ClientFileLog(RotatingFileHandler):
    def _open(self):
        return open(self.baseFilename, self.mode, encoding=self.encoding, errors=self.errors,
                    opener=lambda path, flags: os.open(path, flags, 0o600))

    def format(self, record):
        message = super().format(record)
        message = _LOG_URL_USERINFO.sub(r"\1<redacted>@", message)
        message = _LOG_QUERY_SECRET.sub(r"\1<redacted>", message)
        return _LOG_BEARER.sub(r"\1<redacted>", message)

    def emit(self, record):
        # Each message opens and closes under the same lock, including during rotation.
        # This lets clients in one installation share the log on Windows and POSIX.
        try:
            with _local_file_lock(self.baseFilename + ".lock"):
                try:
                    super().emit(record)
                finally:
                    if self.stream is not None:
                        self.stream.close()
                        self.stream = None
        except OSError:
            self.handleError(record)

    def handleError(self, record):
        # Handler errors must not dump the original, unredacted record.
        if not getattr(self, "_failed", False):
            self._failed = True
            print("CrowdGPT could not write its diagnostic log.", file=sys.stderr)


def _configure_file_logging():
    log_dir = _client_log_dir()
    if os.environ.get("CROWDGPT_LOG_FILE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        level = os.environ.get("CROWDGPT_LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("CROWDGPT_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        max_bytes = int(os.environ.get("CROWDGPT_LOG_MAX_BYTES", 5 * 1024 * 1024))
        backups = int(os.environ.get("CROWDGPT_LOG_BACKUPS", 3))
        if max_bytes < 1 or backups < 1:
            raise ValueError("CROWDGPT_LOG_MAX_BYTES and CROWDGPT_LOG_BACKUPS must be positive")
        log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        handler = _ClientFileLog(log_dir / "client.log", maxBytes=max_bytes, backupCount=backups,
                                 encoding="utf-8", errors="replace", delay=True)
        handler.setLevel(level)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("Could not enable file logging (%s). Check the settings and %s.",
                    type(exc).__name__, log_dir)
        return
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [pid=%(process)d] %(message)s"))
    logging.getLogger().addHandler(handler)
    _FILE_EVENTS.addHandler(handler)
    if level == "DEBUG": logging.getLogger().setLevel(logging.DEBUG)
    log.info("[client] v%s", CLIENT_VERSION)

MAX_CACHED_REVISIONS = 1; MAX_HF_CACHE_GB = 6.0; STALE_PART_AGE_SEC = 60 * 60; STALE_BAK_AGE_SEC = 24 * 60 * 60
# A half-open download must not stall a training round for an hour. The
# existing .part/Range resume path handles the retry after a short timeout.
STREAM_CONNECT_TIMEOUT = 15; STREAM_READ_TIMEOUT = 120

def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try: total += p.stat().st_size
                except Exception: pass
    except Exception: pass
    return total

def _safe_rmtree(path: Path):
    try:
        if path.is_dir(): shutil.rmtree(path, ignore_errors=True)
    except Exception: pass

def prune_hf_cache(keep_revision: str = None, log_fn=None):
    """v2.9: weights live in hf_weights/blobs/<role>__<sha256>__<size>.safetensors (content-addressed).
    Keep the newest MAX_CACHED_REVISIONS file per role; legacy per-revision folders (<= v2.8) are removed."""
    def _log(msg):
        if log_fn is not None:
            try: log_fn(msg)
            except Exception: pass
        log.info(msg)
    try:
        hf_root = CHECKPOINT_DIR / "hf_weights"
        if hf_root.is_dir():
            for p in list(hf_root.iterdir()):
                if p.is_dir() and p.name != "blobs":
                    sz = _dir_size_bytes(p); _safe_rmtree(p); _log(f"[cache] removed legacy revision folder {p.name} ({sz/1024**2:.0f} MB)")
            blobs = hf_root / "blobs"
            if blobs.is_dir():
                groups = {}
                for f in blobs.glob("*.safetensors"): groups.setdefault(f.name.split("__", 1)[0], []).append(f)
                for role, fs in groups.items():
                    fs.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
                    for f in fs[MAX_CACHED_REVISIONS:]:
                        try: sz = f.stat().st_size; f.unlink(); _log(f"[cache] pruned old {role} weights ({sz/1024**2:.0f} MB)")
                        except Exception: pass
                files = sorted(blobs.glob("*.safetensors"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
                total = sum(f.stat().st_size for f in files if f.exists()); cap = int(MAX_HF_CACHE_GB * 1024**3)
                while total > cap and len(files) > 1:
                    victim = files.pop(0)
                    try: sz = victim.stat().st_size; victim.unlink(); total -= sz; _log(f"[cache] pruned {victim.name} for size cap ({sz/1024**2:.0f} MB)")
                    except Exception: pass
            try:
                if hf_root.is_dir() and not any(hf_root.iterdir()): hf_root.rmdir()
            except Exception: pass
        now = time.time()
        try:
            for part in CHECKPOINT_DIR.rglob("*.part"):
                try:
                    if now - part.stat().st_mtime > STALE_PART_AGE_SEC: part.unlink(); _log(f"[cache] removed stale {part.name}")
                except Exception: pass
        except Exception: pass
        try:
            if not _upload_active():
                for f in _state_dir().glob("delta-*.gz"):       # a --gpu worker's deltas live in its own folder
                    try:
                        if now - f.stat().st_mtime > STALE_PART_AGE_SEC: f.unlink(); _log(f"[cache] removed stale {f.name}")
                    except Exception: pass
        except Exception: pass
        try:
            here = Path(__file__).resolve().parent
            for pat in ("*.bak", "*.new"):
                for f in here.glob(pat):
                    try:
                        if now - f.stat().st_mtime > STALE_BAK_AGE_SEC: f.unlink(); _log(f"[cache] removed stale {f.name}")
                    except Exception: pass
        except Exception: pass
    except Exception as e: log.warning(f"[cache] prune failed: {e}")

DEFAULT_SERVER ="https://server.crowdgpt.net"
DATASET_REPO_ID = "Vxtzq/CrowdGPT"
TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
HF_MODEL_REPO_ID = "Vxtzq/Crowd-v1.6"
USE_HF_WEIGHTS = True
# Upload bodies go to requests as file objects, not bytes. A bytes body is sent in one write and the
# timeout then covers all of it, so a 64 MiB chunk with timeout=300 needed ~1.8 Mbit/s up or failed on
# every retry. A file object goes out in small blocks and the timeout only fires when nothing moves.
UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024
MAX_DIRECT_UPLOAD_BYTES = 80 * 1024 * 1024
# How long a submit (init / chunk / finalize) waits out a transient server or
# proxy outage before the round is given up. Observed origin outages run
# 3-7 minutes (Cloudflare 502s); the old fixed counts gave up after ~20s.
SUBMIT_TRANSIENT_BUDGET_S = 900
MAX_CHUNK_RETRY = 4
# A finalize the proxy gives up on (Cloudflare answers 524 after 100 s) keeps running on the
# coordinator. A retry meanwhile gets 409 "Upload not open"; once the first call is done the
# server replays its result, or 404s if it kept none. How long to keep asking, and how often:
FINALIZE_PENDING_WAIT_S = 900
FINALIZE_PENDING_POLL_S = 30

MODEL_CONFIG = {
    "vocabSize": 151669, "dim": 1536, "nLayers": 24, "nHeads": 16, "nKvHeads": 4,
    "headDim": 96, "maxSeqLen": 2048, "mlpHidden": 2560, "weightTying": True,
}
VOCAB_SIZE = MODEL_CONFIG["vocabSize"]; DIM = MODEL_CONFIG["dim"]; N_LAYERS = MODEL_CONFIG["nLayers"]
N_HEADS = MODEL_CONFIG["nHeads"]; N_KV_HEADS = MODEL_CONFIG["nKvHeads"]; HEAD_DIM = MODEL_CONFIG["headDim"]
MAX_SEQ_LEN = MODEL_CONFIG["maxSeqLen"]; MLP_HIDDEN = MODEL_CONFIG["mlpHidden"]
ENG_NUM_BUCKETS = 227865

ENGRAM_ACTIVE = os.environ.get("CROWDGPT_ENGRAM", "1") == "1"
# Opt-in 1-bit delta container (see _ngd1_compress). "off" keeps the dense gzip path; a
# coordinator only accepts "ngd1" once it ships the decoder, so this stays opt-in.
DELTA_CODEC = (os.environ.get("CROWDGPT_DELTA_CODEC", "off") or "off").strip().lower()

# The coordinator can dictate the base codec for a round in the task payload
# (`crossCheck.targetDeltaCodec`), so a fleet of 100 volunteers converges on sparse without
# CROWDGPT_DELTA_CODEC being set on every machine.  An explicit local value still wins: the
# person running the box is the one who knows its uplink.  `_effective_codec()` reads this.
_SERVER_CODEC = {"codec": None, "frac": None, "engram_codec": None}
CODEC_CAPABILITY = "sparse"          # advertised as X-Client-Delta-Codec
ENGRAM_CODEC_CAPABILITY = "q4"       # advertised as X-Client-Engram-Codec
ENGRAM_Q4_BLOCK = 128                # per-block symmetric 4-bit quantization group size
ENGRAM_Q4_LEVELS = 7                 # signed levels in [-7, +7], stored as nibble (q + 8)
# Which sparse container to write. "sk2" is the SparseLoCo configuration (chunk-wise top-k
# plus 2-bit values, ~2.25 B/entry); "sk1" is the older global top-k at bf16 (6 B/entry).
# The coordinator picks the decoder from the block magic, so the two sides need no agreement
# in advance and either can be upgraded first.
SPARSE_CONTAINER = (os.environ.get("CROWDGPT_SPARSE_CONTAINER", "sk2") or "sk2").strip().lower()
if SPARSE_CONTAINER not in ("sk1", "sk2"): SPARSE_CONTAINER = "sk2"


def _effective_codec():
    """Which base codec this round uses: explicit local env > server instruction > dense."""
    if os.environ.get("CROWDGPT_DELTA_CODEC"):
        return DELTA_CODEC
    srv = _SERVER_CODEC.get("codec")
    return srv if srv in ("off", "sparse", "ngd1") else "off"


def _effective_engram_codec():
    """Which engram delta codec this round uses: explicit local env > server instruction > bf16.

    Defaults to ``bf16`` when the server does not advertise ``targetEngramCodec`` so an
    updated client stays 100% compatible with an older coordinator during rolling upgrades.
    """
    env_val = (os.environ.get("CROWDGPT_ENGRAM_CODEC", "") or "").strip().lower()
    if env_val in ("bf16", "q4"):
        return env_val
    srv = _SERVER_CODEC.get("engram_codec")
    return srv if srv in ("bf16", "q4") else "bf16"

LOSS_CHUNK = 256; UPLOAD_BUFFER_MIN = 25; ALLOWED_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
SAFETY_MARGIN_GB = 1.0; ALLOCATOR_RESERVE_GB = 0.5; MIN_HEADROOM_GB = 0.25
# The planner's byte estimate is tight enough that a 512 MiB allocation can
# still fail on a 12 GB card. Keep a full gigabyte out of placement decisions.
PLACEMENT_SAFETY_GB = 1.0
# Optimizer offload ("rung 0"): AdamW moments plus an fp32 master copy of every GPU-resident
# dense parameter live in (pinned) host RAM; weights and grads stay on the GPU. That halves the
# resident cost per parameter (8 instead of 16 bytes), so a small card can keep the head and
# more blocks on the GPU instead of pre-degrading them to system RAM. Same AdamW update, so the
# delta matches the on-device optimizer within normal run-to-run noise.
# CROWDGPT_OPTIM_OFFLOAD: "auto" (default: when the planner keeps more on the GPU with it and
# enough system RAM is free), "1" (whenever the optimizer is fp32 AdamW on CUDA), "0" (off).
OFFLOAD_HOST_MARGIN_GB = 2.0
# Host-RAM guardrail (see _host_ram_footprint_bytes): the VRAM planner budgets only
# accelerator memory, so anything streamed, offloaded or CPU-fallback lands in system
# RAM. Keep this much available RAM untouched as reserve for the OS/GUI/allocator
# slack; CROWDGPT_HOST_RAM_RESERVE_GB overrides it, CROWDGPT_HOST_RAM_GUARD=0 disables
# the guard (legacy behavior).
HOST_RAM_RESERVE_GB = 2.0
RAM_CRITICAL_GB = 0.5   # with less free than this the activity monitor pauses at once, without waiting for more readings
CAL_TIME_BUDGET = 90.0; CAL_MIN_MICRO = 3; CAL_MAX_MICRO_HARD = 20

def _calc_model_size():
    size = VOCAB_SIZE * DIM
    for _ in range(N_LAYERS):
        size += DIM * 2 + DIM * (N_HEADS * HEAD_DIM) + DIM * (N_KV_HEADS * HEAD_DIM) * 2 + DIM * DIM + DIM * 2
        size += DIM * MLP_HIDDEN * 2 + MLP_HIDDEN * DIM
    size += DIM * 2
    return size

EXPECTED_MODEL_SIZE = _calc_model_size()
EXPECTED_ENGRAM_SIZE = ENG_NUM_BUCKETS * DIM
EXPECTED_MODEL_BYTES = EXPECTED_MODEL_SIZE * 2
EXPECTED_ENGRAM_BYTES = EXPECTED_ENGRAM_SIZE * 2
EXPECTED_WEIGHT_BYTES = EXPECTED_MODEL_BYTES + EXPECTED_ENGRAM_BYTES
memory_config = {"ram_gb": 12, "is_auto_detected": False}
train_device, train_backend = None, None

def safe_float(v, default=0.0):
    try:
        if v is None or math.isnan(v) or math.isinf(v): return default
        return float(v)
    except Exception: return default

def sanitize_for_json(obj):
    if isinstance(obj, dict): return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (int, float, str, bool, type(None))):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)): return 0.0
        return obj
    try:
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating):
            v = float(obj); return 0.0 if math.isnan(v) or math.isinf(v) else v
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
    except ImportError: pass
    return str(obj)

TOKENIZER = None; _tokenizer_started = False; PREVIEW_EVERY = 10
TOKENIZER_V17 = None; _tokenizer_v17_started = False; _ACTIVE_PREVIEW_VERSION = "v1.6"
TOKENIZER_V17_REPO = "CrowdGPT/Crowd-v1.7"

def start_tokenizer_loader():
    global _tokenizer_started
    if _tokenizer_started: return
    _tokenizer_started = True
    threading.Thread(target=_load_tokenizer_worker, daemon=True).start()

def start_v17_tokenizer_loader():
    """Lazily load the 65k Crowd-v1.7 tokenizer for live previews (only triggered on v1.7 tasks)."""
    global _tokenizer_v17_started
    if _tokenizer_v17_started: return
    _tokenizer_v17_started = True
    threading.Thread(target=_load_v17_tokenizer_worker, daemon=True).start()

def _load_tokenizer_worker():
    global TOKENIZER
    try:
        from transformers import AutoTokenizer
        candidates = [TOKENIZER_REPO, "Qwen/Qwen3-0.6B", "Vxtzq/Crowd-v1.6"]
        for repo in candidates:
            try:
                tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
                if len(tok) >= 151000:
                    TOKENIZER = tok; log.info(f"Tokenizer loaded: {repo} ({len(tok)} tokens)"); return
            except Exception: continue
    except ImportError: pass
    TOKENIZER = None

class _RawJsonTokenizerAdapter:
    """Minimal decode-only wrapper around ``tokenizers.Tokenizer`` so v1.7 live previews
    work on ``transformers 4.x`` (which cannot parse ``transformers 5.x`` tokenizer_config.json)
    as well as ``transformers 5.x`` or environments with only ``tokenizers`` installed."""
    def __init__(self, raw_tok):
        self._tok = raw_tok

    def __len__(self):
        return int(self._tok.get_vocab_size())

    def decode(self, ids, skip_special_tokens=True):
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)


def _load_raw_json_tokenizer_file(path: str):
    """Load a Hugging Face ``tokenizer.json`` directly via ``tokenizers.Tokenizer``."""
    from tokenizers import Tokenizer as _RawTokenizer
    return _RawJsonTokenizerAdapter(_RawTokenizer.from_file(str(path)))


def _load_v17_tokenizer_worker():
    global TOKENIZER_V17
    try:
        from transformers import AutoTokenizer
        candidates = [
            (TOKENIZER_V17_REPO, None),
        ]
        for repo, subfolder in candidates:
            try:
                kw = {"trust_remote_code": False}
                if subfolder: kw["subfolder"] = subfolder
                tok = AutoTokenizer.from_pretrained(repo, **kw)
                if 60000 <= len(tok) <= 70000:
                    TOKENIZER_V17 = tok
                    log.info(f"Crowd-v1.7 tokenizer loaded: {repo}{('/' + subfolder) if subfolder else ''} ({len(tok)} tokens)")
                    return
            except Exception:
                continue
    except ImportError:
        pass
    # Fallback for transformers 4.x (e.g. 4.57.6 on older PyTorch/GPU stacks) where
    # tokenizer_config.json saved by transformers 5.x fails AutoTokenizer parsing:
    # load tokenizer.json directly with the Rust `tokenizers` library.
    try:
        from huggingface_hub import hf_hub_download
        raw_candidates = [
            (TOKENIZER_V17_REPO, "tokenizer.json", "model"),
            ("CrowdGPT/CrowdGPT-v2-600B", "tokenizer/tokenizer.json", "dataset"),
        ]
        for repo, filename, repo_type in raw_candidates:
            try:
                local_path = hf_hub_download(repo_id=repo, filename=filename, repo_type=repo_type)
                tok = _load_raw_json_tokenizer_file(local_path)
                if 60000 <= len(tok) <= 70000:
                    TOKENIZER_V17 = tok
                    log.info(f"Crowd-v1.7 tokenizer loaded (raw tokenizer.json fallback): {repo}/{filename} ({len(tok)} tokens)")
                    return
            except Exception:
                continue
    except ImportError:
        pass
    TOKENIZER_V17 = None

def decode_ids(ids, max_chars=220, model_version=None):
    try:
        ids = [int(i) for i in ids]
        ver = str(model_version or _ACTIVE_PREVIEW_VERSION or "v1.6").strip().lower()
        tok = TOKENIZER_V17 if ver in ("v1.7", "1.7") else TOKENIZER
        if tok is not None:
            s = tok.decode(ids, skip_special_tokens=True); s = ' '.join(s.split())
            if len(s) > max_chars: s = s[:max_chars] + "…"
            return s or "…"
    except Exception: pass
    s = ' '.join(f"#{int(i)}" for i in ids)
    if len(s) > max_chars: s = s[:max_chars] + "…"
    return s

def decode_one(tok_id, model_version=None):
    return decode_ids([tok_id], max_chars=32, model_version=model_version) or "␠"

# ---- embedded assets: the updates bring client.py but not docs/, so the icon and the logo are in here ----
_EMBEDDED_ICO_B64 = "AAABAAoAEBAAAAEAIADiAQAApgAAABQUAAABACAATAIAAIgCAAAYGAAAAQAgAMwCAADUBAAAICAAAAEAIABuAwAAoAcAACgoAAABACAAFQQAAA4LAAAwMAAAAQAgADwEAAAjDwAAQEAAAAEAIAD/BAAAXxMAAGBgAAABACAAjQYAAF4YAACAgAAAAQAgAA0JAADrHgAAAAAAAAEAIAAlEQAA+CcAAIlQTkcNChoKAAAADUlIRFIAAAAQAAAAEAgGAAAAH/P/YQAAAalJREFUOMulk99Lk2EYhq/33Q9rcw4lPkMygrAg6ZsQSKBBEXbY+hskocNGRHQQ7MCis3YWGP0P5VmCM4hAlA4S6mDVSYNlU0pE3eea392B39ThRiPvs/uB+3pfbp4HAEkpSW8lefq3PElzklwOhNsJNgO5RtIccBWgtFXjfdlDqvL1exYhAAyG+6kRItZCbATCfQTKG0kV4BhAOr/MdHGTK6F7vCu+5qCmhmDiDJBIw6lX9bFnJAkg/6PC9ZkSnbZMbGWU8rbfAHCiUBiDZAQ4/QbiNwCwADuCzOIqAJf8O4fCAOUqPCkE5mcGVNsHvCiss/S7Sn94gfnlJVop9w2+bADbn2Ht5S5g/Y9P9uMvAPq27tLk8T1VfXjwKTArj2BnDWsAQ/syptHYRMSSHeoBoBTL0WFbh6MWnl6otzoJNrnbwe2BLtzuKMXaMJd7Uy0BmbMw0Al0DEJyfL/EkIHc8AkAPoSe4zT5hhOFh+cC0/sMTHgP4AFcO3mcdH+cDd/hvHPzEODxYLADiVsQH2tYpCOtMpLc/zymiqSL9Yt0JeWDYTvB2Xr4LwO+bKN0uELSAAAAAElFTkSuQmCCiVBORw0KGgoAAAANSUhEUgAAABQAAAAUCAYAAACNiR0NAAACE0lEQVQ4y62UTU8TURiFn3vbWsuHGAuoEdBATEwa2Whig+50bVxoIoYfoATUBcEETXShiWhd+Rf8DobE3yBojAsQq7iRCKgRKYJQ2mrLcTEzOASRGns2d07eO8+9970zBwBJAUlnJb2SlFPxykkaltQhKYAP1q//V58ki6ROlU7tRtIw0IyrJxNp7rxfACA808mn2QH8Ory9lp69ux2zqQ0qj/rLQ0ZSDtgAkCmIPf3jjKfzbLOvmf98jHRhBY9IAEaPQEMECO6Apndgy71yznowgOsj3xhP5wFo+tGxCuYsChffuCb/EVI3/eWw9Z4mF/PcSs4BEAv0MTg1yVq6OwEDKdekbsDPD8u1ZWD3yxTp/BKGJez8VcTaEtCVdEaUgamelcBnX7M8GHMuosVeYWR2gfX0fAbueYf4fh8WnzpAAedfTCMgYuYYm35IsbqQxO2z4Ms5YMnZYcia5UnGFM3D+PtiQoDBGiCxP4oBMqpiV/XJooG9MSgPABioTThAgHjNRlobKwAYLFymeXPFurD4Fmitd03VKSg7tPKWe/dFKQ9ahKVQeYm/ndwAiZgzYiJQc231Z1NXFqQrVgVAsnCcltq6NYFt9XAw6ppoN4R2+vpa4l8vCIx64RAJGG4fqHbDIU644sQfw6Fhqy8cfsMA3uKGY6l02gvYxyWAPZJkvdS2ktolDUnK/gMk675zxoP9AsteYIAJZ0ogAAAAAElFTkSuQmCCiVBORw0KGgoAAAANSUhEUgAAABgAAAAYCAYAAADgdz34AAACk0lEQVRIx7WW30vTYRTGP9/v3DSHm8255ZWSGiSsQkXxTqTrLuoviAwiIu2HkBFigZQ6DImuyugPiKD7ILwoKdAirczfQuCmudRluul2uvC77d2mTGmdu/Oc8z7Py/ue854XDBMRt4h4RWRSREJycAuJyISI9IqIC9VEpF5EFiV75heROgBNRNzAKFBMds0PeHSg7T+QA7iBm5qITACVaqT53RIDk2sAVJheM/fjEtuSvNqkwUgjnLAbQGEzlDxJFZnQgVIV+RQI8XxqLe7b1m+lkQNEBFrHFGDlGWwOp6aV6YBFRVo/LBMxCOtNXkYCK3uewZsleOWLeVHwtQBJu7Hoqvdi/jeD/o2dCH/wBwYyHvT1UQhFDWfjLQRfJsXjAuGo0D4ciAcatKvMrW9lFJhZh0czau20gWymC/R9WWUquENYpE/z0T+473K5Nw6+kOFszUKgP1lgcTPCg7FfcbBq6zJru93sHhbchs5vCvCzC7YXEgK3RwKshqPxshxanD5w0T+dh8+rsfsOwlJHQkBTnw30LPWZlhDoqnZgNwpqOtJEg7viwHQXS5Wm0wug+G5CwJVnot1zOJ78NecxdrO2b3KbGTqPK4DzDuSUJFfRtSo7lTYzAMvRck65Gvct0HEM3LmGYz4Kjpb0MrXoGveri+KBIemnzGrOSF5uhSvl6hPXC1puugDAuVIrp0sO7TQe+bgdzRkF+jyQG2PJb4SCs2mdHFYBb60Tk3H87yM3qHEU7kne5IQzRxQqtzc1JawD8ypy0mHhfIUt8Uhae8jZ5b5NGjz0KEDhBcirSU2bxZih/8u6NWNAjwKuLE80H+CJDf06EfFlcecLIlKb+rMoFpEeEfn+D9+WcRHpFhFnjPcvbBJOE3UB8ewAAAAASUVORK5CYIKJUE5HDQoaCgAAAA1JSERSAAAAIAAAACAIBgAAAHN6evQAAAM1SURBVFjDxZdBTFxVGIW/+wZoJyOFUkEQwbQNMaWYElEmQRNJg3sDNCbaTePKTY0J2EabNMa0SYWFMcaVcWN0gQJxqTHRhXTAYqJgapRoUxjoOJQWpHQKw8xxIQPvvXnDwIDD2d1z733/mbn/+f97wQZJRtIpSYOSpiXFtXPE1741IKlTksELkmoljej/x7CkmlRckwoODANV5Ae3gKAxZspIsoAQ0Ex+MQy0GEmngD72Bp0FwCubrZhfSSLbOLY8y0rinufaQEER5f6HbIwBX+lmn3/ZSJrJdPbfRWKc/Hpmfew3Cxyca2bmQcLza9V++L0NAj4bWfsNBF7IJCBsAeVeM0lB9+icgwvqtYzBAaZj0DPhIqPdQMY9lRZQ4DXz8cQ//DS3vD6ussa49vePWQ/1vQm4ed9GPPgF5j/JtLzA8mIX40ku/nzHwR1ePstSIntWxRLw9nUXOXsBkgue6z0FvDt2l0hsI1qDr4/QbHjLqf15GH6w61+Nwu3LWxPw12KcD35bsOVxErN42eGEbBDQNY5zz533YWUiu4Cu0TmWExtbW3wXGZ+/t22Dj9yFz6bsqlYgen5zAd9HYgxOLjlsd2M29xp1/jrOvFkcgKVvvQUk9d+v347tssHbll0OW1o7td1ObWk52qIjkaxdK/gm7QZg0gW8WneApkP71iciyQaeeSS44+Dn6qDWbyP2N0LpmXQBloHepw85M9l8xKP7fTkHr/ZDV52LrOgBfN4uaK300/54YKOqqYTDD7+Us4Arx12NqbgDAm3Ow5AkdyGq/2pqvRYYkjTcf2rbtSB4EELP207bFMGRX6GobvNCdKS4kNePlTiSUcVvYbaTdEDvk67ELnsjLbjnP5BqRk8MTnLL1g+eXW1lKLq1fnC6Bj5tsve8Cjj6B1glW2tGxYUW7zSWObg/iz50nmcG+H1wqd5Fll/yDJ4SsOo1kast30yz3QmH7VxYtYCop7IcbFnth+402/U6bOdCxEgaBF7co0tpv5HUCXyxR9fyDrP2VgsBwTwHvwo8Z38XTit/mLa/D1MiaiSF8hB8SNJjmV7IRlKHpH5J4V18noclfSmp3f08/xeK6imYLA8rhgAAAABJRU5ErkJggolQTkcNChoKAAAADUlIRFIAAAAoAAAAKAgGAAAAjP64bQAAA9xJREFUWMPNmV1sFFUUx3/3dnf74VLKbtkFNYEKFq2toQYJET/e0NSEmBATgz5ojA+aGEsVAzZoolCTEus2foRoND75pL6YSHzkAUm0UGKxFUWKRq392kp3actsd48PbI0zO52ZXQaZ83jOPTP/3I/fvfdchY2JyC3A40AHsB5IABp/rQBMAKPAV8CnSqnzjhkicoOIvCMihvz/dllE+kWkbjlxN4rIKbn+dlJE1i7pUkVxtcAx4G6CYYPAfUqpS0vzqjdA4gDagUMAqrggfgTCBMsM4DYNPBFAcQARYHcIeMitZSZX4OWT0xTE7F+ceJapzJBj7l3xOK9tbjM7lYZEL+gVbr/uCAEb3Fr1DM1w5OysybdOf8PYn59jFJxzj/4Oj8VPsMmqRa+CRI/br5s00OjUYjSbIzV8scSfmO9yFQeQE9g7bBNIvwXGObf0hHbbIfYOTLOQN49te9WHfDc95XkyfTkGX49bwWvA5H631CpHcccnFvji10vmDGWQnUmVPeP3DMGiZQ4z+xnMHXPMW1ZgQaDz2yms39yuXuLn7OWyBY5k4YMLNoHxTiBfvsCPz80yMG0WslL9wZnxoxVz48AIpA2Lc+E0/P1JeQIzuQKvDqZL/Jvzz5HOScUC0wYc/MkmMPkKFGa9Czz0/Qxj8/kSrJyY+OGq6fvuL3A2gxWoMPWmN4Gj2Rz9I5VjpXLs9NliR3vCSuijsrDiJ3a0J6yk+3zfaLvOeMOO/i9WXvARK242nPGGHVMPKttPqWt2XFEeIv8K1ApSWxtLko7LYW6NVvsurmUFPLPeJpBMmfrN1IPbEzXsWhc1tc9LhGisy3eBb7dByNob9Y9C3QPOq7h3S4yaKnPm4OLTbI03+iZu5xrYkbCOagRW97hjpikaprNlZUnDv2pTVPtwMw4rONxqE4i9CJGN3naS7jtXsba2yuT7rbCNbck7rlrg8xugOWpxhpLQuM/7VhcNad5oj5X4T+v3iYUrX9WxCHQ32wRW94CuL+8089TGerbEzav3otxEa7KjYoEHb78i0mQ17dDwZPnHLa2g30fseMWKZ4EA9/iInb7W5bByv+uJ2vGM4gd2dq6BB5NWrFTbYsVieQ1MOt77omH2tDRUjJ1lsRK3x4p1Zw4B54GkU6v9bQ3MGHnLxX0Hi/W7PF3cm2+2ubjH93np/FElIgeA1wmmdS8Vj0aKtZCgFY826WLZ9UgAe+89pdSFIBcw71VKzWkApdQ88AhwKgDiBoCHlVJzJRERqRORVLGgfT2K6H3F0XQ+dYtIE7CbK88QTUUMXYtniPEi5paeIUpuKf8AqXjSnYmv9aQAAAAASUVORK5CYIKJUE5HDQoaCgAAAA1JSERSAAAAMAAAADAIBgAAAFcC+YcAAAQDSURBVGje1ZpdaFxFFMd/M7tb102axm6a1IgktIFqq0iq1qa2IpqK6EOh9EMf1AdBEB+saDESEfqg9aNC+6AiiNAWhfqFPhQfpA/1Iy20KhbbYJuS1mJjliyt+dhs3c0eH3aDm+zc3bm7ey+7B+7LnLmH/7l37m/O3BmFg4nIAmAjsAlYC7QBrfhjo7nrOPAN8J1SKmV1p4goEXlMRIakduyciGwXEVVKfFhEDkrt2iERieRrVnniI8CR3HCpZTsGPKiUmgbQs8MG+KgOxAP0AAdmh5PONT6eu+rFtgBbAVSONmeA5dSXDQErNfBQHYoH6AJ6gznOW9vFyTQzIgXtU9cuMZ4YtorR2bSYmxoWGTwBCHW4kbMpCKyx7T0QS7L+278Qg++O6W5+uzJhFefeKPywIQ+B+dZxFCL32Uq6RwPtNj0zAjtOjBnFrw3sthYP8FMcvrrsNAfvADK2odo1ELXpuf/8BCfGrhW0LyDBSHy/6wG88zQkZwyO5K/wzwHbMEs0Dm8y3ybTGfp/iRt96/RzXEykXScwPAV7zzs4Y32QGbcJo7RNr92nrjIyXfi4WvQQP4/+WDZG3jgLI0mDIz0K8betYpRM4NJUmr2DV42+W1PPMpGSshOYSMNrgw7O+LuQulB5Ai+ejJNIF4pcETjMQGyYSu3jP+HkFVNlmYTYy5UlMBBL8sWFSaMvPPkqM1Kx/izdfsdIN8Y/g8T35SVQTWx6iVXtFza9wqr2C5teYVX7iU0vsKr9xKYXWNV+Y7PaWNV+Y7PaWJ2TgCpSFQUI+LZSCaliBZpyTqBnSZitnY3G26YadxFQ3ovXCvbc5uBs2g6RDcW/gT13RYkEC5X+MfMo61qXeZ7A0x1wZ7PpwYeh9c3SH/HNDUFeWNlsDD4Yep+moHevYWEQdt3i4Iy+BKFOu3mg7/Zm2iPBgvaxTBer29Z7lkD/CrgxbHAE2yC6034iawxqXu9ebC7w5D06G0JVF7+sAZ53GqGtb4FuclcLPbl8IXe3XFfQ/i8RlkafqnoC76yCsAl04W5Y9IT7Yk4r2LemxYiz4+k+Vt/QXDXx97fAZqdfC237ilb9RdcDfmDVLTZdr8i8xqpbbLpOwEusloNN1wl4idVysGlKoGSJ5gVWy8Xm/BpVA2M2PauN1XKxOX+tpoHLtrSoFlYrweY8G1Ei8iHwjO0dNfZ7/QMlIo8Ah6lPe1iJSIjsFlNXnYk/B6zSuR3w/jp8+q8opVKzX8vnwKd1JP4TpdSXcxaYInI92Y3unhoXPwD0ztnozi7o1TTwAHCwhsUfAjbOijdPbdnDHttyByxqxc6KyJbS/yjmJhICevn/uM1Sskdu/LBR4G+yx22+Bo44Hbf5D5UPXP6MqztoAAAAAElFTkSuQmCCiVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAExklEQVR42u2bT0wcdRTHP7/ZJSyVmrZQoBAiLRZtijFVREWJ/0ibqhcvvak9mNaqpFxMa1sTjbamTUxoPOmtHjw0TbRJD2Jiok2DsSQ1xhSBigILKFYQYdNlXXafh51Kg7u/HWZmZ9kd33F/M5P9vt+b93lvZp7CgolIAOgAdgIPAFuB9UApq8NiwJ/ANaAP6AG+VEolHF1VREpE5DURmZDCswkReVVESuyK3y0i16TwbUhEdq1U/EERSUjxWFJE3kqnVaUR/yGwj+K0j5RS+2/9wVgm/lARiwfYJyKvp40AEdkNXFjulCK0JPC0UqrnXweYmbIfuBN/2M/ANqXU3zd3+2UfiQfYArwEoEQkCIwCtfjLJoA7DOApH4oHqAMeN8zy1q+20zBre7/ag0GzsbHfLwAHL//Bb9H0fYciycJEB5HY7IquW1VWyiftLf+t1G5asAaqT6er5VZiW4NmV2fbzo5E+ODHvzKuPxx4l2/C/bau/VzlL+yp0xxQ9ijcvsfJ31+vRETsnr2QELZ9NsZIZDHtekjNUTnTynh00db168tgoAPWBDIcUFIPWwbAWGPbA46qvvevzmYUD/AQnbbFA4Sj0D2sOSAehpluR0nAdgRMRRM0fTrGXDyZdn2jMcTC1DPMx8XRHywPwmAH1IYybWE5NA5CsNbbCDh8ZTqjeIC74gcciweILMIxXQpJRuD6MW9vge9mYnw8PJ9x/e7ABXp/H3WNVWfC0KeDyOwZiPZ554Cuy9MkNZtbOv+mdn3F7ZtA1w8p5GZs8Ka60B3hmgPOjkS4OBXVYO8438/Ou16x9E7DuUnNAdFemDuX2ySYa+zlA4srioBcYy8fWLQcAV5hzwoWhzpgkxaLQxDc5G4EeIU9K1g8mhWLR929BbzGnpdYtOQAr7HnJRazOiBf2PMKi9okmG/seYFFYzVjzwssZoyA1YK9XGOx2N8C2U+C1WUBDt2zLuOJ15NN3L/xkbwLONKk2X2AyiPaokibBGMJofl8mJ/m4+nxZ0SomWlh9EZ+8sDm26D/SQhlTIKbobEfVMheEiwNKE7ctyHjeixZTm3lC3nb/VPbNeIBqk5pxVvuBR77fFJbC9x7Y4fntUBbBVxq1zwUL2uDhktke2xuKQl2t1ZgaK4TW/uOdt31xKXgdLNOmgE11t4ZWHLAjg2lvNi4NuP6QOJZ2qoaPHPA3npo0b3NWLcXQi3/t8OutsOrBYtOsefokVgsIWw/H2ZYg8XqmRbGcoRFN7DnqBIsDSjey4LFuhxi0Q3sOYqAfGLRLey50gt4jUU3seeKA7zGopvYc+UW8BKLbmPPtXbYKyy6jT3XIsALLOYCe+kiIGb3ZCvdYl3F87b/3Mms2DvpSDwQVSLyK1Bj9woF/pHUpBKRi0C7T5+IfW2QmrHxq31rkBow8qv1KHMibAz/fS88DjQY5mjZCR/u/nGlVOLWgYmrOPxstoBsCGhWSsUNAKVUHOgkNU5S7JYAOk3NS6WwOUPzhg8ccFgp9cVSnbK8sPHz2JwZCfuBLjNUisUEeHu5eP0ZIrvMsdNCt0ERsTcVYw5PvyIi4wUoPCwiB7INTyuLjggAT5CaL2oFmkgNWoRWSYgvkBqfH2RpfP4rK+Pz/wAq9UzEK9+FhQAAAABJRU5ErkJggolQTkcNChoKAAAADUlIRFIAAABgAAAAYAgGAAAA4ph3OAAABlRJREFUeNrtnUtsFVUYx3/f9LZILcUCaRFCpCWmVJAG5BE1EQqoUBLj2sRHYjAhRHksRE2Ux0bDAmOIIZqwUEjcuSABjEEeOxUpFCFUQIhQpQVpaYEabluOixmwrX3M3Dtn5sxw/st2Zu7k/5/vnN+cuXc+IU8ppaYBdcB8oBqYBhQDZaRL7cBt4HfgLPATcEhELuRzUMnR9InA68BrwBM82DoNfA18JSKtWgNQSk0G3gfeBB7Cqq/+AXYCH4vIX6EGoJTKAO8Am4Ax1uth1QlsBLaLSG/eASilKoDdwFLrbSAdAV4ZqRpkBPPnAnuBcutnTmoBVohIw1AbOMOYvwg4aM3PSxOBw0qphYEqwLvyD9rxPjTdBOpE5NiIAXik02CvfC3D0RwRuTLkEKSUKvCY1pqvZzj6xvN4yDlgLbDYeqVNC4HVgw5B3tBzxo772tUBTBeRloEV8IE1PxKNBTb0qwBvbeeiXV6ITF1ApYhcvVcBb1jzI1Ux7kLm/Qo4jV3VjFonRaRWvPX889aPWFTp4D5MsYpHdQ7ukyyreLTAAaZbH2JTdQaYqvtT9jV3seKHK763n5fZztFLn4V7Dk/D8ooAO0zZByXLdVtT5Xg3BtrUoxTvHrvue/uMytLetiP081h/CrpVgB1a14Pq1h1AqQM8rPMTPm/q5PSNrO/tn3XWcv5WNvTzaLoJOy4G2CHbBO07dAcwRpRSStfR27N3efzbS1y/0+tr+0fkMs61xbRl9ZxSWSGcex7GF/ncoaAMpp2DgvHaEnB0xrvxRJtv8wFm3V2lzXyA9m7Y0hRgh952+HuL1hLQVgFnOrLU7mmm+66/w1cVHOJy88pg43QOyggcr4OZpX4dykDlcRg1M1kVsP7odd/mA4y7vUG7+S4UwLpfA+ygeqB1XbKGoH3NXXz3Z1cg7PylrS0y+D5wDfYH+Q7b7QNwa38yAjAFO5OCpaEHYAp2JgVLQ52ETcPOJGBpqBVgGnYmAUtDqwBTsdN0LA2tAkzFTtOxNJQATMdOk7HUyf8KSgZ2moqleQeQFOw0FUvzmoSThp0mYmleFZA07DQRS3OugKRip2lYmnMFJBU7TcPSnAJIOnaahKVO8CskHdhpCpYGDiAt2GkKlgaahNOGnSZgaaAKSBt2moClvisgrdgZN5b6roC0YmfcWOo7gMDvtRFSo6KgqCJF4Qewbd4ECh3/rrYVb6UwBSFkBLYGucmVDJRvDT+A6WMLWVVd6vvAF3oX8UxFTeIDWF0FM4L8drRsNYyaYTE0lRhaVuTwUa3/V8HdUFN4svyFxF79m2sCmA8wYXPgpenAq6E9SjF7TzOnfN4NZ1SWqTdnc/7WnUSZX1MCjUvwP4+NqoHKRpBCvUsRGRE+nT/Bf2BSROm4NYm7+rfNIhhElG8LbH5OAQAsfXQ0yycX+96+oect5o4flxjz6ytgWZD3xZTUQ8mynD4r5+cBacVS3dgZWgBpxVLd2Jn3JJxmLE3cQ/m0YWkU2BlqBaQJS6PCzlArIE1YGhV2hh5AGrA0SuzUEkCSsTRq7NQWQFKxNGrsDH0STjKWpu4nSknD0jiwU2sFJAlL48JOrRWQJCyNCzu1B5AELI0TOyMJwGQsjRs7IwvAVCyNGzu1T8ImY6mpL2zq1XVw07DUBOwcoF5RSnUApbo+wRQsNQU7B15zDu777DVOemZgqSnYOUAdopQ6AjyHVRw65AC/WR9i01kH+Nn6EJt+FKVUFW6LVqvoNdXx+uGesl5ErkYR+ePenfBu60fk2gX/tTCpwG3iM9r6Eon6N/HxOkHvtL5Epi9E5Or9CvCqYBJuI7dS649W3cBt5NYKfVZDvcbDm6w/2vVh397z/W7OlVIO8D2wxPqkRYeBpX1bnQ/WznYScAy3+6dVeLqC2862pe8f//dAxhuKXvTGKqtw1Inb2rxl4D8GfSImIieBl3E7QVvlb/5LInJ8UK+H21MpNQfYa4ejvIadehE5MdQGwz4TFpEGoNabmK2CT7hPDWf+iAF4IVwF6oE1aH54kyLOfxtYMrB/fOAhaJAhaSLwHrAStyWrVf/lhS+BT/pyfqgB9AmiHLcf7qvArAfc+EbchbVd95YXgijvr0IppR4DFgMLgGqg0lvOKEuRycobWjqBC8BZ4EfgoIhcyufA/wKNaH9nFqHS4AAAAABJRU5ErkJggolQTkcNChoKAAAADUlIRFIAAACAAAAAgAgGAAAAwz5hywAACNRJREFUeNrtnWuMFWcZx3/PcLasu8u2KZdtS9dgt3YplOKiFERFLX6wfqi9LNuURg2JMfGTNFh0IW3F1BZijaTxEjVamkiN0KKY2KYfSCtWQulakrJLLa5RWORSYEPP2Wv3cF4/7GxctlvgzJy5vO88/4QvJDNn9vn/55nn986cOUJEMsZUAbcBS4Bm4CagEbgSqAU+hGq8BoF+4F2gBzgMvA3sA/aLSDGKD5UKm14P3Au0AZ/xjVaFVx+wB9gO7BSRQqoCYIxZADzkm1+jfkWqAWAH8KSIdCYaAGPMQmAjcGelu4nq0uUHdgGPiMjBWANgjKkFHgbWAjn1IlEVgZ8BD4tIPvIAGGOWA9uA67X2qVIPsEpEXi1nI68M4z1jzAZgt5qfSjUCLxtj2o0xUtEOYIzJAb8EVmudrdA2YLWIjIQOgH+9fw74otbVKr0ItIrIQOAA+Is5u4A7tJ5WajfwJRF5r+wZwL+O/ErNt1orgKeNMV6QIXAD8DWtofVaBawr6xLgo95uZXyn1go+PxkiyiTm1wNdinpOrhPMn3gfYbJLwEY139l1gkcu2gH8tf0Obf3OagRYNP4m0sQO8H0132lVAd+btAMYY+YBByljeVhlpQxw61gXGG/2d9X8TEiAb1/QAfzJ/wT6MEdW1A9cKyKFsTO+Vc3PlGqBu8dfAlq1JplTG4D4N3x6gTqtSaZUAKZ7jD66reZnT9OAj3uMPrevyqaWesBcrUNm1Zxj9Fs7iau7MMKBs8OBt88XXuFk70uxHOvt1zXxyYbZwXdQ3QJX3JiKAIgx5l/ADUkeRcnAkj8foyNgADwp0lxo4a38YCzH23IldHwOPAkRgI90kIJ1t27PHwYS1dbuQmDzAZbJhtjMBzjwLjzTE2IHQwfg3DOpGATFGDMIVCd1BH3FEjftPMqJwfMBVzTOUHd2GaeGS7Eed8NUOPwFqK8KuINcAzQdBq8+yQAMeEmaD/D4m+cCmw+w2HwzdvMBTg3D5n+G2EHxFJzdnHQHqBFjjEnq0//dN8K8P/YwdD7YITR6r3P6xP0MnU/m+Kd60LUCmoJ+B1qmwg1dcEVTYglIdAr5zt97A5sPcP3Qg4mZDzBcgvWHQuzADMPp9Ym2gMQCsPedIZ77T1/g7Rfkfse+MycTn6K2/xf2nA2xg/x2GNiTrQCUDHxr/xmCnvueFCmeexxDOrTmzdG/KfhAsQYoZScAtmGfy1gY+xBoK/a5ioWxdwBbsc9VLIy1A9iOfS5iYawdYF1HOOybPfxgas0fw8L2rrBY2O7mJWDvO0M8fyQc9r12+iRp147jYbFwR6xYGEsAXMM+l7AwlgC4hn0uYWHkQ6Cr2OcKFkbeAVzFPlewMNIO4Dr2uYCFkXYA17HPBSyMLABZwT7bsTCSAGQN+2zGwkgCkDXssxkLKz4EZhX7bMXCineArGKfrVhY0Q6Qdey7HCzsXAE3hsLCzop+q6iiHSDr2Hc5WLg+NBZW9iHSigVAsc9OLKxIABT77MXCigTg6e58KOz7lOcW9l0OFm49GhYLt6ZjCFTssxsLQ3cAxT67sTBUB1Dssx8LQ3UAxT77sTBwABT73MDCQAFQ7HMHCwMFQLHPHSwMFAAJ+TvRRk/999c09E9vB9tBIAooGVj6wjFePxP8rV5zC4s4lB9Q50n2rWNeMANhy+IZgftAyeSYclW7/t68ry23hjAfoGFL4Hk+MAUsm1VN65zgrxg+WLyfpTOuybz5bbNh+fQQO6hvg5rlyawD/OgT06nJBY/ukeqfUjMlu+ZXT4HN88Nc9qthVrjVwFABaKzNsebmqwJvf7y0kNsaFmU2AGubYE6Yn+mYvhaq5oQbHfVmUDJy5mZQXc7jsZbgF7F+ZvDRmXdn7ux/Yn4I8wFmPlGRB0Qr8kygYqE92FfxDqBYaBf2RRIAxUJ7sC+yACgW2oF9kQZAsTD92BfJEKhYaA/2RdoBxrDwB4tCYuGse5w7+zfNC4l9szZF8rqYSN4QoliYXuyLvAMoFqYb+2IJgGJherEvtgAoFqYT+2INQNaxMI3YF8sQqFioL4rMPBamFfti7wBZxEKbflo2lpdFZw0L04x9iQQgS1iYduxLLABZwEIbsC/RALiOhTZgXyJD4EQsbP5DD8cHik5hof5sXBlY+FjL1c5hoS3Yl3gHcBELbcK+xDuAi1hoE/alIgBjWLgyLBbOvDZx8+8LjX33xYp9qQkAwJNhsXDqTxLFwuopsCk09m1KNMCJBsB2LLQR+yYbAgeB6qQOwFYstBX7JmjAAwpJHoGtWGgr9k1QQYwx3UBTkkdhGxbajH0T1J0DjiUdAE/g2eUNHAjx5rF84fec7H0pluO9/bomvIbZIabHljSYD3BUjDG/AL6BKov6uQf8Q+uQWb3tAfu1DpnVPjHG5IBeYJrWI1MqAFd7IlIE/qr1yJxeEZHi2Ci6Q+uROW0H/wWzxpg64ARQp3XJhPqBa0SkzwMQkT5gp9YlO2e/7/n/b6kbY24GOknJCoUqMpWAhSLSyXizReQt4E9aH+f1/Jj5F3QAvwssAN4AclonJzUCfExEDo39xwXtXkQOAk9pnZzVj8eb/74O4HeBaUAX0Kj1ckpHgFvGhr9JO4DfBQpAm98uVG6oCDww0Xw+aOIXkX3Ao1o3Z7ReRP42qdcftIUxRoBfA6u1flZrG/AVETFlBcAPQRWwC7hD62ilXgC+7N/vmVQXXfQRkRGgFXhRa2ml+SsvZv4lA+CHYAC4E/iN1tQa/Ra4y/eOUAHwQ1AEvg60+xOlKr3T/jrgq373vrS35X6CMebTwLO6TpBKzl8lInvL2ajsGz8i8iowF9gIvKd1T8VZ/xSwoFzzA3WACd3gFj8Id6F3EeNWidFb+I9OXN6NLQDjgjAfeMgnhlr1JlL1MfoE1w/9O7ihVNGv2PtPFt0DrAQ+iz5oWinlgb/4xu8Ukf5K7Tiydyz4TxsvBpYAzf6/D/uhqANq1NcLNOCf3XngKHCY0e9svAZ0XIrng+p/fJi9HELtgrgAAAAASUVORK5CYIKJUE5HDQoaCgAAAA1JSERSAAABAAAAAQAIBgAAAFxyqGYAABDsSURBVHja7d17jB3lecfx73u8eG3HUMBXLqY2EDAxqDK4gC9pK3ASCEilKg3/lABVFIlItERCLbdIlQKlkIZikkaq1CrcGkFAIeTeJqnU1piLuahJMAZiMF6MgrHN1t7YrL27b/84s3i9rNd7OWfeuXw/kiXLBp/ZZ+Z9zjPzOzMnUAExxiOAxcDHgEXAQmABMGvIL4CjgYA0yuEEdGe/35H92g50AZuzXxuAjSGE/WX/YUNJF/ypwEpgBXAecAYw1WNXOdqXNYJngHXAkyGETTaA9r3DrwYuBS4CTvb4UwFtAn4M/BD4WQihzwYwuYW/BLgSuBqY5/GlEtkJPAY8GEJYawMY+6KfC1yTLfwlHkeqgF8BDwL3hRC22QBGXvjzgeuB64AZHjOqoF7gfuC2EEKXDaC58BdlC//zwDSPEdXAfuBh4PYQwiu1bAAxxnnAncCfA1M8JlRDfcADwE2pTg1CgoXfyBb93RzI56U66wb+Fvh6CKG/sg0gxng28A2a2b2kg70IfCGE8HReL9jIaeF3xhj/EVjv4pcOaSmwNsb41RhjLh9sCzks/t+lecHjfPevNGbPA1e0+9OFjTYv/suyscbFL43POcALMcYrStcAYoxTY4xfBx4HjnFfShNyFPBwjPHedp0ShDYs/o/Q/AjkRe4/qWX+E7gshLC7sA0gxngs8ANguftLarnngE+HEN4tXAPILvb9O3C6+0lqm03Ap1p1cTC0aPEvAf4DON79I7XdVuCTIYQNyRtAjHEB8CTNJ/BIysfbwMoQwubJ/CONSS7+2dk7v4tfytfxwE+ze2rybwAxxhnA92g+i09S/k4Fvh9jnJlrA8ge0fUdvNovpfb7wBMxxs48J4B7gE9Ze6kQLgDumsj/OO6LgDHGy4FHrblUOH8aQvhO2xpAjPEUmjcp/I61lgqnGzgnhPB6y08BsvP+h1z8UmEdDTwynvsGxnMN4Ct4V59UdMuAv2/pKUCMcRnwND67TyqDAWB5COHZSTeA7Bl+TwHnWlepNJ4Dzj/cMwbHcgpwrYtfKuWpwOcmNQFkHzN8GR/qIZXRe8Dpo90+fLgJ4E4Xv1RaxwB3TGgCyDL/jUCHdZRKqx9YHEL49XgngJtc/FLpTQFuGNcEEGM8keaTR6ZaP6n09gOnhhC2jHUC+GsXv1QZRwBfHNMEEGOcC2wGpls3qTL2AIuGfwnpSBPANS5+qXJmAFeNZQL4BXCW9ZIq56UQwpmHnABijOe4+KXKWhJjXDraKcCV1kiqtCtHPAWIMXYAbwHzrJFUWduAE0IIfcMngE+4+KXKmwtcONIpwKXWRqqFT4/UAHzKr1QPFx90DSDGeCrwmnWRamNRCGHz4ASwynpItbJq6CnACush1crKoQ3AR35J9XI+QMie99+Dd/9JddILHNkAznDxS7XTCXx0sAFIqp+PNYBF1kGqpUUdwELrcEAE/urZ7fxmb3+S1w8M8P7W1fT0dleqrnOnd/Ktjy8b/9dRt0rHfJi3BtJtQREt7AAWWIcDvr25h6+9/H/JXn/5lNt4qmtDJWv7J7Pf4DMnJNyA6avgqM94kB9wUgOYYx2a3u+P3Pj8jmSvPy3somv7Q5Wt7w2/gj39CTdg2w0wsMcD/YDZDWCWdWj66kvdbO7pS/b653Mdb+3tq2x9u/bCPZsSbsD+Lth5jwf6AbNCjHG7TQDe2dvPaY9vYdf+gSSvP6fxKu+/cwm798dK13lmB7yyGo6flmgDGjPhlFeg43iXP2xvANOsA9z4wo5kix/g9P3XVn7xA/T0wa0pL3EM9MC7t3rAN3U28ENAvLizlwc27U72+oun/IB1296sTb3v74L13Qk3oPt+2Lve5Z81gNp//df1z+5gIOGbb+fuLyV9/dzfhCNc/8tm5JpoC+Cd60m5BQVxRIOaB6OPbO7hv9/Zm+z1l0+5jf/t3l27uq/bAY9uTbgBe9fBrkfr3gBCiDHWtg2+3x8547tbkl35nxZ2MXvnuZW+8j+aBdNh42qYMSXV+98COHkjNGbUtgM06tz+jP3SMhYswAhQ1wnA2K8YjAWdAJIw9isGY0EbQO6M/YrFWNAGkCtjv2IxFrQB5MbYr5iMBdOo1UVAY79iMxZ0AmgrY79iMxZ0AmgbY79yMBZ0AmgLY79yMBa0AbScsV+5GAvaAFrK2K9cjAVtAC3z7eSx3+3GfhOwbgc89nbCDdi7DnY9Vvk6V/oioLFfuRkLOgFMirFfuRkLOgFMmLFfNRgLOgFMiLFfNRgL2gDGzdivWowFbQDjYuxXLcaCNoAxM/arJmPB9qjURUBjv2ozFnQCGJWxX7UZCzoBHJKxXz3M7IBXV8NxSWPBV6HjOCeAIjH2q4eePrgleSx4i6cARWLsVy/GgjaAgxj71YuxoA3gA8Z+9WQs2Bqlvgho7FdvxoI1nwCM/erNWLDGE4Cxn8BYsLYTgLGfwFiwlg3A2E9DGQvWrAEY++mgN2Fjwfo0AGM/jcRYcGJKdRHQ2E+jMRas+ARg7KfRGAtWeAIw9tNYGAtWdAIw9tNYGAtWsAEY+2k8jAUr1gCM/TSuN2Fjweo0AGM/TYSx4NgU+iKgsZ8mw1iw5BOAsZ8mw1iwxBOAsZ9awViwpBOAsZ9awViwhA3A2E+tZCxYsgZg7KeWvgkbC5anARj7qR2MBUdWqIuAxn5qJ2PBgk8Axn5qJ2PBAk8Axn7Kg7FgQSeAm5LHfl9w8ddATx/cmjwWvNVTgKFe3NnL/cljv82ujpq4L3kseF9hYsFCNABjP+X6JmwsWJwGYOynFIwFm5JeBDT2U0rGgoknAGM/pWQsmHACMPZTEdQ9Fkw2ARj7qQjqHgsmaQDGfiqSOseCSRqAsZ+KpM6xYO4NwNhPRVTXWDDXi4DGfiqyOsaCuU4Ad29IHPvFv3Tx65C69sKa1LHge2uqOQEY+6kM6hYLNtzlUn3l1gDmTZ/CjWcdnewHfXfgNM6Zt8o9rlHdclrCd3+A2bfk+qGgXC8C7huILPluF7/evT9Jbaeyh+O6z+bNPV4H0Ict+ghsuACmJbsIuAhO2QAhvw6U6ynA1Ebg784+NtkO3scMjp/9WY90jeiuJQkXP8Dcu3Jd/LlPAIP+8CdvJ/0swO/tWepnAXSQFbNg7cchpNqA6Stg4Vry3oIkFwHvOXcWjZBuZ/ce+eWkr69iaQRYc2bCxU8D5q8hxRYkaQBLj+3k6lOPTFbujf2XsmLOIo98AXDNSbDsmIQbcPQ1MG1Zkpf2dmA/F1Br3g6cyLzpU/ib1LHgnJWugJq7OXnsd3PSR4QnfSRYb3/kzCfSxYKdjR7m71xmLFhTdYz9CjMBAHROSRsL9g7MNBassTrGfoWaAAYZCypvdY39CjUBDDIWVK4HfY1jv0I2AGNB5anOsV8hTwHAWFD58MtBCzgBgLGg8lH32K+wEwAYC6q9jP0KPAGAsaDay9iv4BPAIGNBtZqxXwkmgEHGgmrpQW7sV64GsPTYTq46JXEsOHehK6cirl6QOva7ujCxXylOAcBYUK1h7FfCCQCMBdUaxn4lnQDAWFCTY+xX4gkAjAU1OcZ+JZ8ABhkLaryM/SowAQwyFtS4Dmpjv2o1AGNBjYexX8VOAcBYUGNj7FfBCQCMBTU2xn4VnQDAWFCjM/ar8AQAxoIanbFfxSeAQcaCGs7YrwYTwCBjQR10EBv71asBGAtqKGO/mp0CgLGgmoz9ajgBgLGgmoz9ajoBQDMWXPJEF5sSxoLzdi5ji7FgEsZ+NZ4AoBkL3pE4FjzBWDAZY7+aTwCDjAXrx9jPCeADxoL1YuxnAziIsWC9GPt5CvAhxoL1YOznBDAiY8F6MPZzAjj0ubixYKUZ+zkBjL4AjQUrzdjPCWBMjAWrx9jPCWDMjAWrxdjPBjAuxoLVYuznKcC4GQtWg7GfE8CEGAtWg7GfE8DEz8WNBUvN2M8JYHIL0Fiw1Iz9nABawliwfIz9nABaxliwZAelsZ8NoJWMBcvF2M9TgJYzFiwHYz8ngLYwFiwHYz8ngPadixsLFpqxnxNAexdgAb5b8IRZV7rSD+HO5LHfnbVa/LWbAAYZCxaPsZ8TQG6MBQt2EBr72QDyZCxYLMZ+ngLkzliwGIz9nACSMBYsBmM/J4B05+LGgkkZ+zkBJGUsmJaxXzEmgAHqePlzCGPB/Bn7FUJsALX/WJqxYM5jp7FfUexrAPvqXgVjwXwZ+xWnAYQY43ZgVt0rYSyYD2O/Qnm3AXRbB2PBvBj7Fcp7Icb4NHCetTAWbDdjv8JZ1wC2W4dsARoLtpWxX+Hs6ADesg4H/NnCmazd9j6/2duf5PUDtzOn8Qw9vdU6M5s7vZPLFye88NYxH4663AP8YF0dwGbrMHQBwr3nzk68FS+5I5SHNxrA69ZBqm8DeNk6SLW0IcQYO4AeoNN6SLXRC8xshBD6nAKkGr77h9A3eDfgM9ZDqpWn4MDtwOush1QrTw5tAE9aD6mmDSCEsAnYZE2kWnglhPDm0AkA4MfWRaqFnwz+ZmgD+KF1kWrhR4O/+eCRKNnnAbqA+dZHqqx3gBOz+P/ABJD9wcPWR6q0hwYX//BTAIAHrY9UaQet8Q89FTHG+AvgLOskVc5LIYQzh/7BSN8L8G/WSaqk+4b/wUgTwFzgDWCG9ZIqYw+wMITw7qgTQAhhG/Av1kuqlH8evvhHnACyKeBEmp8MnGrdpNLrBU4JIWwd/hcjfjdgCOEt4AHrJlXCN0da/IecALIp4GTgFaDD+kmltR84PYTwxkh/echvBw4hvO4UIJXefYda/KNOANkUMCubAmZZR6l0dgKLR7r4d9gJIJsCdgBfso5SKd042uI/7ASQTQENmk8M8uvDpPJYD5wfQhiYVAPImsA5NJ8bOMW6SoU3ACwPITx7uP+wMZZ/LYTwPHCvdZVK4e6xLP4xTwDZFHAE8F/AcusrFXr0XxVC2NfSBpA1gZOAF4FjrbNUON3A2aPFfhM6BRhyKrAFuBqI1loqlAj8xXgW/7gbQNYEvg/8k/WWCmVNCOHxca/nCbWa5vWAJ4CLrbuU3M+AS8Z63j/pBpA1gRnAT4EV1l9KZj1wQQihZyL/c5jMK8cYZwP/Ayx2P0i5e43mFf9tE/0HwmS3IHt2wJPASe4PKTdvAysGv+FnohqT3Yrs2QEXA1vdJ1IutgKfmOzib0kDyJrABmAlzTsHJbXPxuydf0Mr/rFGq7Yq60Yr8KvGpXZZD/xB9nkcCtUAsiawE/gkftGo1Go/By483O29SRtA1gR+C1wGfM19Jk1aBNYAF4cQdrd8vbZ1y2P8Y+CbwDHuR2ncdgGfCyE82q4XCO3+CbIbiB7Guwil8XgOuCJ7NmfbNNr9U2QXLP4IuBvod79Ko+oH/gFY2e7Fn8sEMGwaWErzRiKnAenDXgCuHevDPEoxAQybBl6k+XmBq4Dt7m8JgPeA64Fz81z8uU8Aw6aBOcAdWTPwy0dUR/tpfmPvzSGEJG+IIXUFYowLgS8CnwemeUyoBvYBjwBfDiG8lnJDQlEqEmOclzWC6/CryVVNvwX+FfhKdg9NcqFoFYoxzs1OCz4LnOkxowr4Jc2v2bu/1Z/kq1wDGNYMlgBXZg1hvseRSmQn8BjwYAhhbVE3MpShkjHGDuBC4BLgIuCjHl8qoFdp3gfzI+DnIYTCf+4llLHK2YXDVTQjxfOAJcBUjz/lqBfYADxN84E4a1txf74NYOITwunAGcAiYCHNJxTNGvKrARyFX2+m0fXT/Az+ALBjyK8twBvA5mzhvxpC6Cv7D/v/Tdnp6pxixnUAAAAASUVORK5CYII="
def _logo_uri(blue, yellow, green):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 76 56"><path fill="{blue}" d="M16 0h32l16 28-16 28H16L0 28z"/>'
           f'<path fill="{yellow}" d="M28 0h32l16 28-16 28H28L12 28z"/><path fill="{green}" d="M28 0h20l16 28-16 28H28L12 28z"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
LOGO_URI_LIGHT = _logo_uri("#00a0dc", "#ffd600", "#008600"); LOGO_URI_DARK = _logo_uri("#2fa9e0", "#f2cc0c", "#2e9e4a")

ICON_PATH = None; WINDOWS_ICO_PATH = None; WINDOW_TITLE = "CrowdGPT"; _cleanup_icon = []

def _render_svg_to_png(svg_path, size: int = 256):
    svg_path = Path(svg_path)
    if not svg_path.exists(): return None
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False); tmp.close(); out = tmp.name
    def _ok():
        try: return os.path.getsize(out) > 100
        except Exception: return False
    try:
        import cairosvg; cairosvg.svg2png(url=str(svg_path), write_to=out, output_width=size, output_height=size)
        if _ok(): return out
    except Exception: pass
    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPM
        drawing = svg2rlg(str(svg_path))
        if drawing is not None:
            sw, sh = float(drawing.width or 0), float(drawing.height or 0)
            if sw > 0 and sh > 0:
                scale = size / max(sw, sh); drawing.scale(scale, scale)
                drawing.width = sw * scale; drawing.height = sh * scale
            renderPM.drawToFile(drawing, out, fmt='PNG')
            if _ok(): return out
    except Exception: pass
    for mod in ("PySide6", "PyQt5"):
        try:
            if mod == "PySide6":
                from PySide6.QtSvg import QSvgRenderer
                from PySide6.QtGui import QImage, QPainter
                from PySide6.QtCore import QByteArray
            else:
                from PyQt5.QtSvg import QSvgRenderer
                from PyQt5.QtGui import QImage, QPainter
                from PyQt5.QtCore import QByteArray
            renderer = QSvgRenderer(QByteArray(svg_path.read_bytes()))
            if not renderer.isValid(): continue
            img = QImage(size, size, QImage.Format_ARGB32); img.fill(0)
            painter = QPainter(img); renderer.render(painter); painter.end()
            if img.save(out, "PNG") and _ok(): return out
        except Exception: pass
    try: os.unlink(out)
    except Exception: pass
    return None

def _png_to_ico(png_path: str, sizes=(256, 128, 64, 48, 32, 16)):
    try: from PIL import Image
    except ImportError: return None
    try:
        img = Image.open(png_path).convert("RGBA")
        tmp = tempfile.NamedTemporaryFile(suffix='.ico', delete=False); tmp.close()
        img.save(tmp.name, format="ICO", sizes=[(s, s) for s in sizes])
        return tmp.name
    except Exception: return None

def _generate_fallback_ico():
    try:
        from PIL import Image, ImageDraw
        tmp = tempfile.NamedTemporaryFile(suffix='.ico', delete=False); tmp.close()
        img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((20, 20, 236, 236), radius=40, fill=(245, 158, 11, 255))
        d.ellipse((78, 78, 178, 178), fill=(255, 255, 255, 255))
        img.save(tmp.name, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
        return tmp.name
    except Exception:
        return None

def _embedded_ico():
    try:
        tmp = tempfile.NamedTemporaryFile(suffix='.ico', delete=False); tmp.write(base64.b64decode(_EMBEDDED_ICO_B64)); tmp.close()
        return tmp.name
    except Exception: return None

def _ico_pngs(data: bytes) -> dict:
    """{size: png_bytes} for every PNG-compressed image inside an ICO."""
    out = {}
    try:
        n = struct.unpack_from("<H", data, 4)[0]
        for i in range(n):
            w, h, _c, _r, _pl, _bpp, size, off = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
            blob = data[off:off + size]
            if blob[:8] == b"\x89PNG\r\n\x1a\n": out[w or 256] = blob
    except Exception: pass
    return out

def _embedded_png(size: int = 256):
    try:
        blob = _ico_pngs(base64.b64decode(_EMBEDDED_ICO_B64)).get(size)
        if not blob: return None
        tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False); tmp.write(blob); tmp.close()
        _cleanup_icon.append(tmp.name); return tmp.name
    except Exception: return None

def _cleanup_icon_files():
    for p in _cleanup_icon:
        try: os.unlink(p)
        except Exception: pass

atexit.register(_cleanup_icon_files)

def _find_best_icon():
    base = Path(__file__).parent
    for ico in [base / "icon.ico", base / "docs" / "icon.ico"]:
        if ico.is_file(): return str(ico), str(ico)
    emb = _embedded_ico()          # v2.9: multi-size (16..256) icon rendered natively from the SVG -> crisp everywhere
    if emb:
        _cleanup_icon.append(emb); return emb, emb
    for svg in [base / "docs" / "logo-app.svg", base / "logo-app.svg"]:
        if svg.is_file():
            rendered = _render_svg_to_png(svg, 256)
            if rendered:
                png_path = Path(rendered); _cleanup_icon.append(rendered); raster = str(png_path); ico_path = None
                if sys.platform == "win32":
                    ico_path = _png_to_ico(raster)
                    if ico_path: _cleanup_icon.append(ico_path)
                return raster, ico_path
            if sys.platform != "win32": return str(svg), None
            break
    for png in [base / "icon.png", base / "docs" / "logo-app.png"]:
        if png.is_file():
            raster = str(png); ico_path = None
            if sys.platform == "win32":
                ico_path = _png_to_ico(raster)
                if ico_path: _cleanup_icon.append(ico_path)
            return raster, ico_path
    if sys.platform == "win32":
        fallback = _embedded_ico() or _generate_fallback_ico()
        if fallback:
            _cleanup_icon.append(fallback)
            return fallback, fallback
    return None, None

def set_windows_icon(window_title: str, ico_path: str):
    if sys.platform != "win32" or not ico_path: return
    ico_path = os.path.abspath(ico_path)
    if not os.path.exists(ico_path) or not ico_path.lower().endswith(".ico"): return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes   = [ctypes.c_wchar_p, ctypes.c_wchar_p]; user32.FindWindowW.restype = ctypes.c_void_p
    user32.LoadImageW.argtypes    = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    user32.LoadImageW.restype     = ctypes.c_void_p
    user32.SendMessageW.argtypes  = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    user32.SendMessageW.restype   = ctypes.c_void_p
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]; user32.GetSystemMetrics.restype = ctypes.c_int
    hwnd = user32.FindWindowW(None, window_title)
    if not hwnd: return
    IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON, ICON_SMALL, ICON_BIG = 1, 0x0010, 0x0080, 0, 1
    SM_CXSMICON, SM_CYSMICON = 49, 50
    cx = user32.GetSystemMetrics(SM_CXSMICON) or 16
    cy = user32.GetSystemMetrics(SM_CYSMICON) or 16
    bx = user32.GetSystemMetrics(11) or 32          # SM_CXICON
    by = user32.GetSystemMetrics(12) or 32          # SM_CYICON
    try:                                            # per-monitor DPI (Win10 1607+): ask for the size this window really needs
        user32.GetDpiForWindow.argtypes = [ctypes.c_void_p]; user32.GetDpiForWindow.restype = ctypes.c_uint
        user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, ctypes.c_uint]; user32.GetSystemMetricsForDpi.restype = ctypes.c_int
        dpi = user32.GetDpiForWindow(hwnd) or 96
        cx = cy = user32.GetSystemMetricsForDpi(SM_CXSMICON, dpi) or cx
        bx = by = user32.GetSystemMetricsForDpi(11, dpi) or bx
    except Exception: pass
    hicon_small = user32.LoadImageW(None, ico_path, IMAGE_ICON, cx, cy, LR_LOADFROMFILE)
    hicon_big   = user32.LoadImageW(None, ico_path, IMAGE_ICON, bx, by, LR_LOADFROMFILE)
    if hicon_small: user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
    if hicon_big: user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)

def _wait_for_window(title: str, timeout: float = 5.0) -> bool:
    if sys.platform != "win32": return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]; user32.FindWindowW.restype = ctypes.c_void_p
    deadline = time.time() + timeout
    while time.time() < deadline:
        if user32.FindWindowW(None, title): return True
        time.sleep(0.1)
    return False



# ── CROWDGPT-FREEZE-FIX v2 ─────────────────────────────────────────────────
# The WinForms message loop lives in .NET, but every pywebview event handler and
# every js_api call re-enters Python on the UI thread. The GIL is process-wide,
# so a worker thread sitting inside torch.cuda.is_available(), a cold cuBLAS/PTX
# JIT, torch_directml enumeration or `import bitsandbytes` stalls that re-entry
# and Windows paints "Not responding" — moving the work to a thread does not
# help. All of it now runs in a CHILD process and the verdict is cached on disk,
# so this process never touches a driver while the window is pumping.
CROWDGPT_FREEZE_FIX = 2

_GUI_MODE = False
_WARMUP = {"active": False}
_BACKEND_CACHE = {"available": None, "gpus": None, "preferred": None, "busy": False}
_BACKEND_LOCK = threading.Lock()
_HW_PROBE = {"data": None, "stamp": 0.0, "exit": None}   # exit: return code of the last probe child, or "timeout"
_ICON_HANDLES = {}
_ICON_STATE = {"applied": False}
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")


def _hw_cache_file():
    return CHECKPOINT_DIR / "hw_probe.json"


def _hw_cache_key():
    ver = getattr(torch, "version", None)
    raw = "|".join((
        str(getattr(torch, "__version__", "?")),
        str(getattr(ver, "hip", "") or ""),
        str(getattr(ver, "cuda", "") or ""),
        sys.platform, platform.machine(), str(sys.executable), CLIENT_VERSION,
        os.environ.get("HSA_OVERRIDE_GFX_VERSION", ""),
    ))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _hw_cache_load():
    try:
        j = json.loads(_hw_cache_file().read_text(encoding="utf-8"))
        if j.get("key") != _hw_cache_key():
            return None
        if time.time() - float(j.get("at", 0)) > 7 * 24 * 3600:
            return None
        d = j.get("data")
        return d if isinstance(d, dict) and d.get("available") else None
    except Exception:
        return None


def _hw_cache_save(data):
    try:
        _write_private(_hw_cache_file(), json.dumps(
            {"key": _hw_cache_key(), "at": time.time(), "data": data}))
    except Exception:
        pass


_HW_PROBE_SRC = r"""
import json, os, sys
cfg = {}
try:
    cfg = json.loads(sys.argv[1])
except Exception:
    pass
for k, v in (cfg.get("env") or {}).items():
    os.environ[k] = v
out = {"available": {"cpu": True}, "gpus": [], "preferred": "cpu",
       "bnb": False, "bnb8": False, "bf16": False, "cc": "", "warmed": False,
       "torch": "", "hip": "", "error": None}
usable = []
try:
    import torch
    out["torch"] = str(getattr(torch, "__version__", ""))
    hip = bool(getattr(torch.version, "hip", None))
    out["hip"] = str(getattr(torch.version, "hip", "") or "")
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    out["available"]["cuda"] = bool(cuda_ok and not hip)
    out["available"]["rocm"] = bool(cuda_ok and hip)
    try:
        out["available"]["mps"] = bool(hasattr(torch.backends, "mps")
                                       and torch.backends.mps.is_available())
    except Exception:
        out["available"]["mps"] = False
    try:
        out["available"]["xpu"] = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    except Exception:
        out["available"]["xpu"] = False
    try:
        import torch_directml
        out["available"]["directml"] = bool(torch_directml.is_available())
    except Exception:
        out["available"]["directml"] = False
    for b in ("cuda", "rocm", "mps", "xpu", "directml", "cpu"):
        if out["available"].get(b):
            out["preferred"] = b
            break
    if cuda_ok:
        try:
            arch = [str(a) for a in torch.cuda.get_arch_list()]
        except Exception:
            arch = []
        try:
            n = int(torch.cuda.device_count())
        except Exception:
            n = 0
        for i in range(n):
            try:
                p = torch.cuda.get_device_properties(i)
                need, ok = "rocm", True
                if hip:
                    # Same rule as _rocm_arch_supported(): ROCm can segfault on a chip the build lacks.
                    gfx = str(getattr(p, "gcnArchName", "") or "").split(":")[0].strip().lower()
                    have = [a.split(":")[0].strip().lower() for a in arch if a.strip()]
                    need = gfx or "rocm"
                    ok = (not gfx) or (not have) or any(a.endswith("-generic") for a in have) or (gfx in have)
                else:
                    mj, mn = torch.cuda.get_device_capability(i)
                    need = "sm_%d%d" % (mj, mn)
                    ok = ((not arch) or (need in arch) or (need + "a" in arch)
                          or any(a.startswith("sm_%d" % mj) and a[3:].isdigit() for a in arch)
                          or any(a.startswith("compute_%d" % mj) and a[8:].isdigit() for a in arch))
                out["gpus"].append({"idx": i, "name": str(p.name),
                                    "vram_gb": round(int(p.total_memory) / (1024 ** 3), 1),
                                    "arch_ok": bool(ok), "arch_needed": need})
            except Exception:
                pass
        usable = [g["idx"] for g in out["gpus"] if g["arch_ok"]]
        if hip and not usable and out["preferred"] == "rocm":
            out["preferred"] = next(b for b in ("mps", "xpu", "directml", "cpu") if out["available"].get(b))
        try:
            out["bf16"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            pass
        if not hip and out["gpus"]:
            try:
                mj, mn = torch.cuda.get_device_capability(0)
                out["cc"] = "sm_%d%d" % (mj, mn)
            except Exception:
                pass
    if cfg.get("bnb") and (out["available"]["cuda"] or (out["available"]["rocm"] and usable)):
        try:
            import bitsandbytes as bnb
            out["bnb"] = True
            if hasattr(bnb, "optim") and hasattr(bnb.optim, "AdamW8bit") and cuda_ok:
                p = torch.nn.Parameter(torch.ones(8, device="cuda:%d" % usable[0] if hip else "cuda"))
                before = p.detach().clone()
                o = bnb.optim.AdamW8bit([p], lr=0.1)
                p.grad = torch.ones_like(p)
                o.step()
                out["bnb8"] = bool(not torch.allclose(before, p.detach()))
        except Exception:
            out["bnb"] = False
    if cfg.get("warm") and cuda_ok:
        try:
            idx = int(cfg.get("gpu") or 0)
            if idx >= max(1, len(out["gpus"])):
                idx = 0
            if hip and idx not in usable:
                idx = usable[0] if usable else None
            if idx is None:
                raise RuntimeError("no GPU this build has code for")
            with torch.cuda.device(idx):
                a = torch.zeros(64, 64, device="cuda")
                for _ in range(3):
                    a = (a @ a) * 0.0 + 1.0
                float(a.sum().item())
                del a
            torch.cuda.empty_cache()
            out["warmed"] = True
        except Exception:
            out["warmed"] = False
except Exception as exc:
    out["error"] = "%s: %s" % (type(exc).__name__, exc)
sys.stdout.write("@@HW@@" + json.dumps(out) + "\n")
sys.stdout.flush()
"""


def _child_python():
    """Interpreter for helper processes. Under pythonw.exe sys.executable is pythonw.exe, whose child has no usable
    stdout: the hardware probe printed nothing, failed, and the client fell back to probing CUDA INSIDE the GUI
    process (GIL held for seconds = "Not responding"). Always use the console python.exe, hidden."""
    exe = sys.executable or "python"
    if sys.platform == "win32" and os.path.basename(exe).lower() == "pythonw.exe":
        cand = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.exists(cand): return cand
    return exe

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _hw_probe_subprocess(timeout_s=None, warm=False, gpu=None):
    """Run the probe in a CHILD process. communicate() releases the GIL, so the
    window keeps painting for the whole cold-driver / PTX-JIT wait. A child that
    gives no answer leaves its return code (or "timeout") in _HW_PROBE["exit"]."""
    if getattr(sys, "frozen", False):
        return None
    try:
        timeout_s = float(timeout_s if timeout_s is not None
                          else os.environ.get("CROWDGPT_HW_PROBE_TIMEOUT", "180"))
    except (TypeError, ValueError):
        timeout_s = 180.0
    cfg = {"warm": bool(warm),
           "bnb": os.environ.get("CROWDGPT_DISABLE_BNB") != "1",
           "gpu": gpu if gpu is not None else (_load_saved_gpu_idx() or 0),
           "env": {"PYTORCH_CUDA_ALLOC_CONF":
                       os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
                   "CROWDGPT_DISABLE_BNB": os.environ.get("CROWDGPT_DISABLE_BNB", "0")}}
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Same interpreter environment as the parent. An isolated `-I` child cannot see a
    # bitsandbytes installed in the user site or reached through PYTHONPATH, so the probe
    # answered bnb=False while the training process could import it: the capability header
    # advertised adamw8bit, the coordinator targeted an 8bit pool, and the cohort check
    # aborted after the 2 GB download. Keep -I only as a fallback for a child that cannot
    # start at all without isolation.
    for extra in ([], ["-I"]):
        try:
            proc = subprocess.Popen(
                [_child_python()] + extra + ["-c", _HW_PROBE_SRC, json.dumps(cfg)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL, cwd=str(tempfile.gettempdir()), env=env,
                creationflags=_NO_WINDOW)
        except Exception as e:
            log.warning(f"[hw] probe could not start: {e}")
            return None
        try:
            raw, _ = proc.communicate(timeout=timeout_s)
            _HW_PROBE["exit"] = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                proc.kill(); proc.communicate(timeout=5)
            except Exception:
                pass
            _HW_PROBE["exit"] = "timeout"
            log.warning(f"[hw] probe timed out after {timeout_s:.0f}s")
            return None
        except Exception as e:
            try: proc.kill()
            except Exception: pass
            log.warning(f"[hw] probe failed: {e}")
            return None
        for line in (raw or b"").decode("utf-8", "replace").splitlines():
            if line.startswith("@@HW@@"):
                try:
                    d = json.loads(line[6:])
                    if isinstance(d, dict) and d.get("available"):
                        return d
                except Exception:
                    pass
        if extra:
            continue
        return None
    return None


def _hw_probe_inline_fallback():
    """Only used when a child process cannot be spawned (frozen build, no
    interpreter). Correctness beats smoothness on that rare path."""
    avail = _get_available_backends_inline()
    gpus = _get_gpu_list_inline()
    no_rocm_gpu = bool(gpus) and not any(g["arch_ok"] for g in gpus)   # ROCm can segfault on those
    return {"available": avail, "gpus": gpus,
            "preferred": next((b for b in _HW_ORDER if avail.get(b) and not (b == "rocm" and no_rocm_gpu)), "cpu"),
            "bnb": None, "bnb8": None, "bf16": False, "cc": "",
            "error": "child probe unavailable; probed inline"}


def hw_probe(refresh=False, warm=False, publish=None):
    """Cached verdict, else a child-process probe. Safe from any thread."""
    with _BACKEND_LOCK:
        already = _BACKEND_CACHE["busy"]
        if not already:
            _BACKEND_CACHE["busy"] = True
    if already:
        # An in-flight probe (usually the UI warm-up) owns the answer. Wait for it instead
        # of returning None: the first task used to be built while the probe was pending,
        # so the bnb capability came from an inline import that could disagree with the
        # probe and abort the round after the weight download.
        deadline = time.time() + 120.0
        while _BACKEND_CACHE["busy"] and time.time() < deadline:
            time.sleep(0.1)
        return _HW_PROBE.get("data")
    try:
        data = _HW_PROBE.get("data")
        if data is None:
            data = _hw_cache_load()
        if data is None or refresh:
            got = _hw_probe_subprocess(warm=warm)
            if got is not None:
                data = got
                _hw_cache_save(data)
            elif data is None:
                data = _hw_probe_inline_fallback()
        if data is None:
            data = _hw_probe_inline_fallback()
        _HW_PROBE["data"] = data
        _HW_PROBE["stamp"] = time.time()
        _BACKEND_CACHE.update(available=dict(data.get("available") or {"cpu": True}),
                              gpus=list(data.get("gpus") or []),
                              preferred=data.get("preferred") or "cpu")
        if publish is not None:
            try:
                publish(data)
            except Exception as e:
                log.warning(f"[hw] publish failed: {e}")
        return data
    finally:
        with _BACKEND_LOCK:
            _BACKEND_CACHE["busy"] = False


def _publish_backends(api, data):
    honor = os.environ.get("CROWDGPT_HONOR_SAVED_BACKEND") == "1"
    idle = api.thread is None or not api.thread.is_alive()
    sel = api.selected_backend
    pref = data.get("preferred") or "cpu"
    tb = train_backend
    if sel in ("", None, "auto"):
        api.selected_backend = (str(tb).strip().lower() if (not idle and tb) else pref)
    elif not honor and idle and sel == getattr(api, "_initial_backend", sel):
        if sel == "cpu" and pref != "cpu":
            api.selected_backend = pref
        elif sel == "directml" and pref in ("cuda", "rocm", "mps", "xpu"):
            api.selected_backend = pref
    api.emit('backends', {'available': data.get("available") or {"cpu": True},
                          'current': api.selected_backend, 'probing': False})
    api.emit('gpus', _gpus_event(data.get("gpus") or []))


def _probe_backends_now(api=None):
    """Child-process probe. Name kept so older call sites keep working."""
    return hw_probe(refresh=os.environ.get("CROWDGPT_HW_PROBE") == "refresh",
                    warm=True,
                    publish=(lambda d: _publish_backends(api, d)) if api is not None else None)


def probe_backends_async(api=None):
    threading.Thread(target=_probe_backends_now, args=(api,),
                     daemon=True, name="hw-probe").start()


def _get_available_backends_inline():
    backends = {}
    backends['cuda'] = torch.cuda.is_available() and not (hasattr(torch.version, 'hip') and torch.version.hip)
    backends['rocm'] = hasattr(torch.version, 'hip') and torch.version.hip and torch.cuda.is_available()
    backends['mps'] = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    backends['xpu'] = _xpu_available()
    try:
        import torch_directml
        backends['directml'] = torch_directml.is_available()
    except ImportError:
        backends['directml'] = False
    backends['cpu'] = True
    return backends


def _get_gpu_list_inline():
    try:
        if not torch.cuda.is_available():
            return []
        n = torch.cuda.device_count()
    except Exception:
        return []
    out = []
    for idx in range(n):
        try:
            props = torch.cuda.get_device_properties(idx)
            arch_ok, arch_needed, _ = _check_arch_compat(idx)
            out.append({"idx": idx, "name": str(props.name),
                        "vram_gb": round(int(props.total_memory) / (1024 ** 3), 1),
                        "arch_ok": arch_ok, "arch_needed": arch_needed})
        except Exception as e:
            log.warning(f"[gpu] probe {idx} failed: {e}")
    return out


def _own_process_hwnds():
    """Visible top-level windows of THIS process. No caption matching."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pid = kernel32.GetCurrentProcessId()
    out = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    user32.EnumWindows.argtypes = [EnumWindowsProc, ctypes.c_void_p]
    user32.EnumWindows.restype = ctypes.c_bool
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.GetWindowThreadProcessId.restype = ctypes.c_uint
    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user32.IsWindowVisible.restype = ctypes.c_bool

    def _cb(hwnd, lparam):
        try:
            owner = ctypes.c_uint(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid and user32.IsWindowVisible(hwnd):
                out.append(hwnd)
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(EnumWindowsProc(_cb), None)
    except Exception:
        pass
    return out


def _window_hwnd(window=None):
    if sys.platform != "win32":
        return None
    native = getattr(window, "native", None)
    for getter in (lambda: int(native.Handle.ToInt64()),
                   lambda: int(native.Handle),
                   lambda: int(native)):
        try:
            h = getter()
            if h:
                return h
        except Exception:
            continue
    hwnds = _own_process_hwnds()
    if not hwnds:
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    titled = []
    for h in hwnds:
        try:
            buf = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(h, buf, 512)
            if buf.value:
                if WINDOW_TITLE.lower() in buf.value.lower():
                    return h
                titled.append(h)
        except Exception:
            continue
    return titled[0] if titled else hwnds[0]


def set_windows_icon_hwnd(hwnd, ico_path):
    """WM_SETICON on a known HWND. Handles cached so retries do not leak."""
    if sys.platform != "win32" or not hwnd or not ico_path:
        return False
    ico_path = os.path.abspath(ico_path)
    if not os.path.exists(ico_path) or not ico_path.lower().endswith(".ico"):
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.LoadImageW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    user32.LoadImageW.restype = ctypes.c_void_p
    user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                    ctypes.c_void_p, ctypes.c_void_p]
    user32.SendMessageW.restype = ctypes.c_void_p
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON, ICON_SMALL, ICON_BIG = 1, 0x0010, 0x0080, 0, 1
    SM_CXSMICON, SM_CYSMICON, SM_CXICON, SM_CYICON = 49, 50, 11, 12
    cx = user32.GetSystemMetrics(SM_CXSMICON) or 16
    cy = user32.GetSystemMetrics(SM_CYSMICON) or 16
    bx = user32.GetSystemMetrics(SM_CXICON) or 32
    by = user32.GetSystemMetrics(SM_CYICON) or 32
    try:
        user32.GetDpiForWindow.argtypes = [ctypes.c_void_p]
        user32.GetDpiForWindow.restype = ctypes.c_uint
        user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, ctypes.c_uint]
        user32.GetSystemMetricsForDpi.restype = ctypes.c_int
        dpi = user32.GetDpiForWindow(hwnd) or 96
        cx = user32.GetSystemMetricsForDpi(SM_CXSMICON, dpi) or cx
        cy = user32.GetSystemMetricsForDpi(SM_CYSMICON, dpi) or cy
        bx = user32.GetSystemMetricsForDpi(SM_CXICON, dpi) or bx
        by = user32.GetSystemMetricsForDpi(SM_CYICON, dpi) or by
    except Exception:
        pass

    def _handle(w, h):
        key = (ico_path, int(w), int(h))
        got = _ICON_HANDLES.get(key)
        if got:
            return got
        made = user32.LoadImageW(None, ico_path, IMAGE_ICON, int(w), int(h), LR_LOADFROMFILE)
        if made:
            _ICON_HANDLES[key] = made
        return made

    hs, hb = _handle(cx, cy), _handle(bx, by)
    ok = False
    if hs:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hs); ok = True
    if hb:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hb); ok = True
    if ok:
        try:
            SWP = 0x1 | 0x2 | 0x4 | 0x20   # NOSIZE|NOMOVE|NOZORDER|FRAMECHANGED
            user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            user32.SetWindowPos.restype = ctypes.c_bool
            user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP)
        except Exception:
            pass
    return ok


def apply_windows_icon(window=None, ico_path=None):
    if sys.platform != "win32":
        return False
    path = ico_path or WINDOWS_ICO_PATH
    if not path:
        return False
    hwnd = _window_hwnd(window)
    if not hwnd:
        return False
    try:
        ok = set_windows_icon_hwnd(hwnd, path)
    except Exception as e:
        log.warning(f"[icon] WM_SETICON failed: {e}")
        return False
    if ok and not _ICON_STATE["applied"]:
        _ICON_STATE["applied"] = True
        log.info(f"[icon] applied to HWND 0x{int(hwnd):X} from {os.path.basename(path)}")
    return ok
# ── end CROWDGPT-FREEZE-FIX v2 helpers ─────────────────────────────────────


def get_available_backends():
    """GUI: serve the child-process verdict, never touch a driver on this thread.
    CLI / --doctor / --headless: probe inline (no window to stall)."""
    if _GUI_MODE:
        d = _HW_PROBE.get("data") or _hw_cache_load()
        if d and d.get("available"):
            return dict(d["available"])
        return {"cpu": True}
    return _get_available_backends_inline()


def _xpu_available():
    """Intel Arc / DC GPU. Modern PyTorch (>=2.4) supports XPU natively via
    torch.xpu; IPEX (`intel_extension_for_pytorch`) is deprecated and NOT
    installed by the current XPU wheel. The old import-gate silently disabled
    XPU on every modern Arc install."""
    try:
        return hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    except Exception:
        return False

def get_best_default_backend():
    avail = get_available_backends()
    for bk in ['cuda', 'rocm', 'mps', 'xpu', 'directml', 'cpu']:
        if bk == 'rocm' and avail.get(bk) and _rocm_skip_note(): continue
        if avail.get(bk): return bk
    return 'cpu'

def _pick_rocm_device(preferred_idx=None):
    candidates, lacking = [], []
    for idx in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(idx)
            if not _check_arch_compat(idx)[0]:
                lacking.append(idx); continue   # ROCm can segfault on it: never select it
            candidates.append((idx, str(props.name), int(props.total_memory)))
        except Exception: pass
    if not candidates: raise RuntimeError(_rocm_skip_note() or "ROCm reports no usable GPU")
    if preferred_idx in lacking:
        log.warning(f"[ROCM-FIX] cuda:{preferred_idx} is not in this PyTorch build; using another GPU")
    if preferred_idx is not None:
        for idx, name, total in candidates:
            if idx == preferred_idx:
                torch.cuda.set_device(idx)
                log.info(f"[ROCM-FIX] Selected cuda:{idx} (user choice): {name} ({total / 1024**3:.1f} GB VRAM)")
                return torch.device(f"cuda:{idx}")
    preferred = [g for g in candidates if "radeon rx" in g[1].lower()]
    idx, name, total = max(preferred or candidates, key=lambda g: g[2])
    torch.cuda.set_device(idx)
    log.info(f"[ROCM-FIX] Selected cuda:{idx}: {name} ({total / 1024**3:.1f} GB VRAM)")
    return torch.device(f"cuda:{idx}")

def _rocm_arch_supported(gfx, archs):
    """Whether a ROCm build of PyTorch has code for the chip whose gcnArchName is `gfx`
    (e.g. "gfx90c:xnack-"); `archs` is torch.cuda.get_arch_list(). Feature suffixes are
    ignored. An unknown chip or list, or a list with generic targets (gfx9-generic and
    the like, which cover several chips), does not block."""
    want = str(gfx or "").split(":")[0].strip().lower()
    have = [str(a).split(":")[0].strip().lower() for a in (archs or []) if str(a).strip()]
    if not want or not have or any(a.endswith("-generic") for a in have):
        return True
    return want in have


def _rocm_skip_note():
    """Why ROCm is left out, or None. Only when this is a ROCm build and it has code for none of the GPUs."""
    if not getattr(getattr(torch, "version", None), "hip", None):
        return None
    gpus = get_gpu_list()
    if not gpus or any(g.get("arch_ok", True) for g in gpus):
        return None
    try:
        have = [str(a).split(":")[0] for a in torch.cuda.get_arch_list()]
    except Exception:
        have = []
    names = ", ".join(f"{g['name']} ({g['arch_needed']})" for g in gpus)
    return (f"ROCm left out: this PyTorch build has no code for {names}, only for {', '.join(have) or 'other chips'}. "
            "ROCm can crash on such a chip, so CrowdGPT won't train on it. HSA_OVERRIDE_GFX_VERSION can map it "
            "to a chip the build has, see docs/ROCM_TUNING.md.")


def _check_arch_compat(device_idx):
    """Returns (compatible, arch_needed, arch_have).

    ROCm: the gfx target against the build's list (_rocm_arch_supported). A chip the build
    lacks can segfault on its first tensor instead of raising, so it has to be caught here.

    CUDA compatibility rules:
      1. Exact sm_XY match → runs natively.
      2. Any sm_X* with same major X in the wheel → runs natively (minor version fwd-compat
         within same major: sm_89 GPU runs sm_90 kernels? No — it runs sm_8X kernels.
         Actually a sm_89 GPU runs any sm_8X wheel binary, and JIT-compiles any compute_8X PTX.)
      3. Any compute_X* PTX in the wheel → runs via JIT (small startup cost).
      4. Otherwise: no path from this wheel → incompatible (this is the RTX 50-series case:
         sm_120 GPU, wheel has only sm_75..sm_90, no compute_12X PTX)."""
    if getattr(torch.version, "hip", None):
        try:
            gfx = str(getattr(torch.cuda.get_device_properties(device_idx), "gcnArchName", "") or "")
        except Exception:
            return True, "rocm", []
        try:
            arch_have = [str(a) for a in torch.cuda.get_arch_list()]
        except Exception:
            arch_have = []
        return _rocm_arch_supported(gfx, arch_have), (gfx.split(":")[0] or "rocm"), arch_have
    try:
        major, minor = torch.cuda.get_device_capability(device_idx)
    except Exception:
        return True, "?", []
    arch_needed = f"sm_{major}{minor}"
    try:
        arch_have = list(torch.cuda.get_arch_list())
    except Exception:
        arch_have = []
    if not arch_have:
        # Cannot determine — fail open (don't block training on older torch builds
        # that don't expose get_arch_list). Worst case: user sees the runtime
        # cudaErrorNoKernelImageForDevice instead of a pre-flight message.
        return True, arch_needed, []

    # 1. Exact match
    if arch_needed in arch_have or f"{arch_needed}a" in arch_have:
        return True, arch_needed, arch_have

    # 2. Any sm_X* in wheel with SAME MAJOR (Ada sm_89 gets sm_80/sm_86/sm_89, not sm_90)
    same_major_sm = any(
        h.startswith(f"sm_{major}") and h[3:].isdigit() for h in arch_have
    )
    if same_major_sm:
        return True, arch_needed, arch_have

    # 3. Any compute_X* PTX in wheel with SAME MAJOR (JIT path)
    same_major_ptx = any(
        h.startswith(f"compute_{major}") and h[8:].isdigit() for h in arch_have
    )
    if same_major_ptx:
        return True, arch_needed, arch_have

    # 4. No compatible path — this is the real "wrong wheel" case
    return False, arch_needed, arch_have


def get_gpu_list():
    """[{idx, name, vram_gb, arch_ok, arch_needed}, ...] — cached in GUI mode."""
    if _GUI_MODE:
        d = _HW_PROBE.get("data") or _hw_cache_load()
        return list((d or {}).get("gpus") or [])
    return _get_gpu_list_inline()


def _gpu_devices(backend=None):
    """[(index, name, uuid hex or "")] of the devices --gpu counts: CUDA/ROCm, or XPU with --backend xpu or no CUDA."""
    for ns in ((getattr(torch, "xpu", None),) if backend == "xpu" else (torch.cuda, getattr(torch, "xpu", None))):
        try:
            if ns is None or not ns.is_available(): continue
            n = int(ns.device_count())
        except Exception: continue
        out = []
        for i in range(n):
            try:
                p = ns.get_device_properties(i)
                out.append((i, str(p.name), re.sub(r"[^0-9a-f]", "", str(getattr(p, "uuid", "") or "").lower())))
            except Exception: out.append((i, f"device {i}", ""))
        return out
    return []


def _gpu_worker_id(base, key):
    """The install's id plus 8 hex of sha256(id|key): 25 characters for the usual 16-character id, never over the
    coordinator's 32-character [A-Za-z0-9_-] limit (a longer id is cut first, so the suffix always survives)."""
    return f"{base[:23]}-{hashlib.sha256(f'{base}|{key}'.encode()).hexdigest()[:8]}"


def _pin_gpu(idx, backend=None):
    """--gpu N / CROWDGPT_GPU=N: this process trains on device N only, as a device of its own. The coordinator keys a
    training client on account + X-Client-Device, so two GPUs running from one install were ONE client to it. Each
    worker's id is derived from the install's, keyed by the card's UUID when torch reports a usable one (the id
    follows the card, not its slot), else by the index. Raises RuntimeError naming the visible devices when N is
    not one of them."""
    global _GPU_PIN, DEVICE_ID, _GPU_TAG, _PART_SUFFIX
    devs = _gpu_devices(backend)
    if not any(i == idx for i, _n, _u in devs):
        seen = ", ".join(f"{i} = {n}" for i, n, _u in devs) or "none (no CUDA, ROCm or XPU device is visible)"
        raise RuntimeError(f"--gpu {idx}: there is no GPU {idx}. Available: {seen}")
    uuids = [u for _i, _n, u in devs]; u = uuids[idx]
    key = f"uuid:{u}" if u.strip("0") and uuids.count(u) == 1 else f"index:{idx}"   # blank or shared UUIDs: index
    DEVICE_ID = _gpu_worker_id(_load_or_create_device_id(), key)
    _GPU_PIN, _GPU_TAG = idx, DEVICE_ID.rsplit("-", 1)[1]
    _PART_SUFFIX = f".gpu-{_GPU_TAG}.part"
    _state_dir().mkdir(parents=True, exist_ok=True)
    log.info(f"[device] GPU {idx} ({devs[idx][1]}): id={DEVICE_ID[:8]}…-{_GPU_TAG} (by {key.split(':')[0]}), files in {_state_dir().name}/")
    return DEVICE_ID


def _parse_gpus_spec(spec):
    """Parse --gpus / CROWDGPT_GPUS value ('all' or comma-separated non-negative ints)."""
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("--gpus requires 'all' or comma-separated GPU indices (e.g. '0,1')")
    if raw.lower() == "all":
        return "all"
    out = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            raise ValueError(f"--gpus {spec!r}: empty device index")
        try:
            idx = int(p)
        except ValueError as err:
            raise ValueError(f"--gpus {spec!r}: {p!r} is not a GPU index") from err
        if idx < 0:
            raise ValueError(f"--gpus {spec!r}: GPU indices must be 0 or more")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError("--gpus requires at least one GPU index")
    return out


def _pin_multi_gpus(spec, backend=None):
    """--gpus SPEC / CROWDGPT_GPUS: train across multiple local GPUs inside ONE client and ONE
    pool slot via micro-batch parallelism over TARGET_ACCUM_STEPS. Preserves the single base
    DEVICE_ID so the whole machine is cross-checked against an independent external peer."""
    global _GPU_PIN, _MULTI_GPU_INDICES
    parsed = _parse_gpus_spec(spec)
    devs = _gpu_devices(backend)
    avail = {i: (n, u) for i, n, u in devs}
    if not avail:
        raise RuntimeError(f"--gpus {spec}: no CUDA, ROCm or XPU device is visible")
    if parsed == "all":
        indices = [i for i, _n, _u in devs]
    else:
        missing = [i for i in parsed if i not in avail]
        if missing:
            seen = ", ".join(f"{i} = {n}" for i, n, _u in devs)
            raise RuntimeError(f"--gpus {spec}: GPU {missing[0]} not found. Available: {seen}")
        indices = list(parsed)
    _MULTI_GPU_INDICES = indices
    _GPU_PIN = indices[0]
    names = ", ".join(f"{i}={avail[i][0]}" for i in indices)
    log.info(f"[device] Multi-GPU single-slot mode ({len(indices)} GPU(s)): {names} (primary={indices[0]})")
    return list(indices)


def _multi_gpu_heterogeneous():
    """True when --gpus spans multiple CUDA compute capabilities (force fp32 for numeric alignment)."""
    if len(_MULTI_GPU_INDICES) < 2 or train_backend != "CUDA":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        caps = {torch.cuda.get_device_capability(i) for i in _MULTI_GPU_INDICES}
        return len(caps) > 1
    except Exception:
        return False


def _load_saved_gpu_idx():
    if _GPU_PIN is not None: return _GPU_PIN   # --gpu wins over the window's saved choice, for this process only
    try:
        if GPU_SELECTION_FILE.exists():
            v = json.loads(GPU_SELECTION_FILE.read_text()).get("index")
            if v is not None:
                return int(v)
    except Exception:
        pass
    return None


def _save_saved_gpu_idx(idx, indices=()):
    """`index` alone is what every client reads; `indices` is added when several GPUs are ticked."""
    try:
        data = {"index": int(idx)}
        if len(indices) > 1: data["indices"] = [int(i) for i in indices]
        GPU_SELECTION_FILE.write_text(json.dumps(data))
    except Exception:
        pass


def _load_saved_gpus():
    """Every GPU to train on: the ones named by --gpu/--gpus, else the ones ticked in the window."""
    if _GPU_PIN is not None: return list(_MULTI_GPU_INDICES) or [_GPU_PIN]
    try:
        several = sorted({int(i) for i in json.loads(GPU_SELECTION_FILE.read_text()).get("indices") or []})
        if len(several) > 1: return several
    except Exception: pass
    one = _load_saved_gpu_idx()
    return [] if one is None else [one]


def _gpus_event(gpus):
    """The page's 'gpus' event: the cards found, the ones ticked, and the first of those."""
    known = [g["idx"] for g in gpus]
    picked = [i for i in _load_saved_gpus() if i in known] or known[:1]
    return {'list': gpus, 'current': picked[0] if picked else 0, 'selected': picked}


def _use_ticked_gpus():
    """Several GPUs ticked in the window turn on the --gpus engine, with the card the model was set up on first.
    Cards that are gone or that this PyTorch build can't use are left out. --gpu and --gpus are not touched."""
    global _MULTI_GPU_INDICES
    if _GPU_PIN is not None: return
    _MULTI_GPU_INDICES = []
    if train_backend not in ("CUDA", "ROCM"): return
    first = train_device.index or 0
    usable = [i for i in _load_saved_gpus() if i < torch.cuda.device_count() and _check_arch_compat(i)[0]]
    if first in usable and len(usable) > 1:
        _MULTI_GPU_INDICES = [first] + [i for i in usable if i != first]


def _pick_cuda_device(preferred_idx=None):
    try:
        n = torch.cuda.device_count()
    except Exception:
        n = 0
    if n == 0:
        raise RuntimeError("CUDA reports no devices")
    idx = preferred_idx if (preferred_idx is not None and 0 <= preferred_idx < n) else 0
    try:
        torch.cuda.set_device(idx)
        name = torch.cuda.get_device_name(idx)
        log.info(f"[CUDA] Selected cuda:{idx}: {name}")
    except Exception:
        log.info(f"[CUDA] Selected cuda:{idx}")
    return torch.device(f"cuda:{idx}")


_arch_warned = set()
def _check_arch_and_warn(emit, device_idx):
    """Returns True if compatible. Logs a once-per-session warning with the fix if not."""
    compat, needed, have = _check_arch_compat(device_idx)
    if compat:
        return True
    if device_idx not in _arch_warned:
        _arch_warned.add(device_idx)
        try:
            name = torch.cuda.get_device_name(device_idx)
        except Exception:
            name = f"cuda:{device_idx}"
        have_s = ", ".join(have) if have else "(none)"
        if getattr(torch.version, "hip", None):
            emit('log', f"❌ GPU {device_idx} ({name}) is {needed}, which installed PyTorch has no code for. It has: {have_s}")
            emit('log', "   ROCm can crash on such a chip. HSA_OVERRIDE_GFX_VERSION can map it to a chip the build has "
                        "(docs/ROCM_TUNING.md); otherwise pick another GPU, or the CPU (slow).")
            return False
        emit('log', f"❌ GPU {device_idx} ({name}) requires {needed} but installed PyTorch only has: {have_s}")
        emit('log', f"   This is the classic RTX 50-series / Blackwell issue — PyTorch wheel was built for older GPUs.")
        emit('log', f"   Windows fix (cmd): \"%LOCALAPPDATA%\\CrowdGPT\\.venv\\Scripts\\pip.exe\" install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130")
        emit('log', f"   Linux fix: pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130")
        emit('log', f"   Or: pick a different GPU from the selector, or switch backend to CPU (slow).")
    return False



_DIRECTML_DEVICE_NAME = ""   # marketing name of the picked DirectML device, for _accel_name()

def _pick_directml_device(dml):
    global _DIRECTML_DEVICE_NAME
    _DIRECTML_DEVICE_NAME = ""   # never keep a previous pick's name if this one fails
    try:
        devices = [(i, str(dml.device_name(i))) for i in range(dml.device_count())]
        if devices:
            preferred = [gpu for gpu in devices if "radeon rx" in gpu[1].lower()]
            idx, name = (preferred or devices)[0]
            _DIRECTML_DEVICE_NAME = name
            log.info(f"[AMD-AUTO] DirectML device {idx}: {name}")
            return dml.device(idx)
    except Exception: pass
    return dml.device(0)

def _pick_xpu_device():
    if _GPU_PIN is None: return torch.device('xpu')   # unpinned: the current device, as before
    torch.xpu.set_device(_GPU_PIN)
    return torch.device(f"xpu:{_GPU_PIN}")

def detect_training_backend(force=None):
    saved_gpu = _load_saved_gpu_idx()
    if force and force != "auto":
        n = force.lower()
        if n == "cpu": return torch.device('cpu'), "CPU"
        if n == "cuda" and torch.cuda.is_available() and not getattr(torch.version, "hip", None):
            return _pick_cuda_device(saved_gpu), "CUDA"
        if n == "rocm" and hasattr(torch.version, 'hip') and torch.version.hip and torch.cuda.is_available():
            return _pick_rocm_device(saved_gpu), "ROCM"
        if n == "mps" and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): return torch.device('mps'), "MPS"
        if n == "xpu" and _xpu_available():
            return _pick_xpu_device(), "XPU"
        if n == "directml":
            try:
                import torch_directml
                if torch_directml.is_available(): return _pick_directml_device(torch_directml), "DIRECTML"
            except ImportError: pass
    if torch.cuda.is_available() and not (hasattr(torch.version, 'hip') and torch.version.hip):
        return _pick_cuda_device(saved_gpu), "CUDA"
    if hasattr(torch.version, 'hip') and torch.version.hip and torch.cuda.is_available():
        note = _rocm_skip_note()
        if note is None:
            return _pick_rocm_device(saved_gpu), "ROCM"
        log.warning(note)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): return torch.device('mps'), "MPS"
    if _xpu_available():
        return _pick_xpu_device(), "XPU"
    try:
        import torch_directml
        if torch_directml.is_available(): return _pick_directml_device(torch_directml), "DIRECTML"
    except ImportError: pass
    return torch.device('cpu'), "CPU"

def install_hard_vram_cap(device, safety_gb=SAFETY_MARGIN_GB):
    if device is not None and device.type == "mps":
        # torch's default MPS limit is 1.7x Metal's recommended working set (above physical RAM on
        # most Macs), so an oversized batch swaps instead of raising the OOM that the degrade ladder catches.
        try:
            torch.mps.set_per_process_memory_fraction(1.0)
            return torch.mps.recommended_max_memory() / 1024**3
        except Exception as e:
            log.warning("MPS memory cap not set: %s", e); return None
    if device is None or device.type != "cuda": return None
    try:
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx); total = int(props.total_memory)
        mx250_trial = (_LOW_VRAM_INDEX == idx or (os.environ.get("CROWDGPT_MX250_RESERVE075") == "1"
                                                 and "MX250" in props.name.upper()))
        if mx250_trial:
            safety_gb = LOW_VRAM_RESERVE_GB
        cap_bytes = max(int(MIN_HEADROOM_GB * 1024**3), total - int(safety_gb * 1024**3))
        frac = max(0.05, min(1.0, cap_bytes / total))
        torch.cuda.set_per_process_memory_fraction(frac, idx)
        if mx250_trial:
            log.info("MX250: CUDA limit %.0f MiB (768 MiB reserve)", cap_bytes / 1024**2)
        return cap_bytes / 1024**3
    except Exception: return None

UMA_VRAM_SHARE_DEFAULT = 0.75

def _uma_ram_ceiling_gb(idx, total_bytes):
    """System-RAM ceiling for a unified-memory GPU, or None for discrete cards.

    On an APU the VRAM pool *is* system RAM, so `mem_get_info` reports the whole
    machine as free VRAM. Measured on a 30.5 GB Strix Halo (gfx1150): the naive
    budget was 30.34 GB of 32 GB and `recommend_batch_size` picked 16, leaving
    nothing for the compositor. Cap the budget by a share of physical RAM.
    """
    integrated = False
    try: integrated = bool(getattr(torch.cuda.get_device_properties(idx), "is_integrated", False))
    except Exception: pass
    try:
        import psutil
        total_ram = float(psutil.virtual_memory().total)
    except Exception: return None
    if not integrated:
        # Only treat a card as unified-memory when torch says so, or it is a known gfx115x APU.
        # A size heuristic (VRAM >= 0.9 x RAM) wrongly capped discrete cards on low-RAM PCs.
        try: integrated = str(torch.cuda.get_device_properties(idx).gcnArchName or "").startswith("gfx115")
        except Exception: pass
    if not integrated: return None
    share = UMA_VRAM_SHARE_DEFAULT
    try: share = float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)
    except Exception: pass
    share = max(0.4, min(1.0, share))
    return total_ram * share / 1024**3

def _cuda_budget_gb(idx):
    """(GB a CUDA/ROCm card can give to training, whether that memory is shared with the system)."""
    fb, tb = torch.cuda.mem_get_info(idx)
    total_gb = tb / 1024**3; free_gb = fb / 1024**3
    usable = max(0.25, min(total_gb, free_gb) - SAFETY_MARGIN_GB - ALLOCATOR_RESERVE_GB)
    ceiling = _uma_ram_ceiling_gb(idx, tb)
    if ceiling is not None: usable = max(0.25, min(usable, ceiling - SAFETY_MARGIN_GB))
    return round(usable, 2), ceiling is not None

def _xpu_budget_gb(idx):
    total = int(torch.xpu.get_device_properties(idx).total_memory); free = total
    try: free, _t = torch.xpu.mem_get_info(idx)
    except Exception: pass
    total_gb, free_gb = total / 1024**3, int(free) / 1024**3
    return round(max(0.25, min(total_gb, free_gb) - SAFETY_MARGIN_GB - ALLOCATOR_RESERVE_GB), 2)

@contextmanager
def _card_budget(device):
    """Plan a model for another card of this computer with that card's own free VRAM (and the same VRAM limit).
    memory_config describes the first card; its budget is back when the block ends."""
    first = memory_config.get("ram_gb")
    try:
        own = _xpu_budget_gb(device.index) if device.type == "xpu" else _cuda_budget_gb(device.index)[0]
        cap = float(memory_config.get("cap_gb") or 0.0)
        memory_config["ram_gb"] = min(own, cap) if cap > 0 else own
    except Exception as e: log.warning(f"[VRAM] could not read the memory of {device}: {e}; using the first card's budget")
    try: yield
    finally: memory_config["ram_gb"] = first

def auto_detect_vram_budget():
    global train_backend
    if train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
        try:
            idx = train_device.index if train_device is not None and train_device.index is not None else 0
            usable, unified = _cuda_budget_gb(idx)
            memory_config.update({"ram_gb": usable, "is_auto_detected": True, "unified": unified}); return
        except Exception: pass
    if train_backend == "MPS":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()
            total_gb = int(out) / 1024**3
            share = UMA_VRAM_SHARE_DEFAULT
            try: share = max(0.4, min(1.0, float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)))
            except ValueError: pass
            ceiling_gb = total_gb * share
            # Metal's recommended working set is the most the GPU can hold without paging (~78% of RAM).
            try: ceiling_gb = min(ceiling_gb, torch.mps.recommended_max_memory() / 1024**3)
            except Exception as e: log.warning("MPS recommended_max_memory unavailable: %s", e)
            usable = max(0.5, ceiling_gb - SAFETY_MARGIN_GB)
            memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True}); return
        except Exception: pass
    if train_backend == "XPU":
        try:
            idx = train_device.index if train_device is not None and train_device.index is not None else 0
            memory_config.update({"ram_gb": _xpu_budget_gb(idx), "is_auto_detected": True}); return
        except Exception: pass
    if train_backend == "DIRECTML": memory_config.update({"ram_gb": 1.5, "is_auto_detected": True}); return
    try:
        import psutil
        usable = max(0.5, psutil.virtual_memory().available / 1024**3 - SAFETY_MARGIN_GB)
        memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True})
    except Exception: pass

def apply_vram_override(user_gb=0.0):
    if "auto_gb" not in memory_config: return
    auto = float(memory_config["auto_gb"]); cap, src = 0.0, ""
    try:
        if user_gb and float(user_gb) > 0: cap, src = float(user_gb), "UI"
        else:
            v = os.environ.get("CROWDGPT_VRAM_GB", "").strip()
            if v: src = "CROWDGPT_VRAM_GB"
            else:
                v = os.environ.get("CROWDBPT_VRAM_GB", "").strip()
                if v: src = "CROWDBPT_VRAM_GB (deprecated)"
            if v and float(v) > 0: cap = float(v)
    except ValueError: pass
    new = min(auto, cap) if cap > 0 else auto
    memory_config["ram_gb"] = round(new, 2); memory_config["cap_gb"] = cap
    if cap > 0: memory_config["is_auto_detected"] = False

def has_bitsandbytes():
    """`import bitsandbytes` loads native CUDA libs and holds the GIL for
    seconds; in GUI mode the child process already answered this."""
    d = _HW_PROBE.get("data")
    if d is not None and isinstance(d.get("bnb"), bool):
        return bool(d["bnb"])
    if _GUI_MODE:
        # No verdict yet: report the conservative answer instead of importing here, so the
        # header cannot claim 8bit in one environment and the probe deny it in another.
        return False
    try:
        import bitsandbytes
        return True
    except Exception:
        return False


_BNB_SELFTEST = None

def _bnb_optimizer_works():
    """Import is not enough on ROCm: AdamW8bit must actually update a tensor.
    The child process runs that self-test; only fall back inline without it."""
    global _BNB_SELFTEST
    if _BNB_SELFTEST is not None:
        return _BNB_SELFTEST
    if os.environ.get("CROWDGPT_DISABLE_BNB") == "1":
        _BNB_SELFTEST = False; return False
    d = _HW_PROBE.get("data")
    if d is not None and isinstance(d.get("bnb8"), bool):
        _BNB_SELFTEST = bool(d["bnb8"])
        return _BNB_SELFTEST
    if _GUI_MODE:
        # The child probe owns this verdict; until it lands, do not run a CUDA self-test in
        # the window process and do not cache an answer that may contradict the probe.
        return False
    try:
        import bitsandbytes as bnb
        if not hasattr(bnb, "optim") or not hasattr(bnb.optim, "AdamW8bit"):
            _BNB_SELFTEST = False; return False
        if not torch.cuda.is_available():
            _BNB_SELFTEST = False; return False
        if getattr(torch.version, "hip", None):
            try: current = torch.cuda.current_device()
            except Exception: current = 0
            if not _check_arch_compat(current)[0]:
                _BNB_SELFTEST = False; return False
        p = torch.nn.Parameter(torch.ones(8, device="cuda"))
        before = p.detach().clone()
        opt = bnb.optim.AdamW8bit([p], lr=0.1)
        p.grad = torch.ones_like(p)
        opt.step()
        _BNB_SELFTEST = not torch.allclose(before, p.detach())
    except Exception:
        _BNB_SELFTEST = False
    return bool(_BNB_SELFTEST)


def _optimizer_8bit_available(backend):
    if backend not in ("CUDA", "ROCM"):
        return False
    # Both backends go through the same verdict: an importable bitsandbytes whose AdamW8bit
    # actually updates a tensor. Import-only on CUDA is what let the header claim 8bit while
    # the probe (or the first real step) disagreed.
    return _bnb_optimizer_works()

def _rocm_profile():
    if train_backend != "ROCM":
        return {}
    info = {"gfx": "", "arch_supported": None, "bf16": False, "bnb8": False,
            "budget_gb": memory_config.get("ram_gb")}
    try:
        props = torch.cuda.get_device_properties(0)
        info["gfx"] = str(getattr(props, "gcnArchName", "") or "")
        archs = [str(a) for a in torch.cuda.get_arch_list()]
        gfx_base = info["gfx"].split(":")[0]
        info["arch_supported"] = _rocm_arch_supported(gfx_base, archs)
    except Exception:
        pass
    try: info["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception: pass
    info["bf16_emulated"] = bool(info["bf16"] and _bf16_emulated_rocm())
    info["bnb8"] = bool(_bnb_optimizer_works())
    return info

_ROCM_BLAS_APPLIED = False

def _rocm_prefer_rocblas(gfx):
    """Whether a ROCm GPU should prefer rocBLAS over PyTorch's default hipBLASLt.

    Measured on Radeon PRO W7800 (gfx1100, ROCm 7.2.4, torch 2.10.0): hipBLASLt
    falls back to ~2 TFLOPS on fp32 GEMMs (4096x1536x2560: 15.50 ms vs 1.78 ms
    with rocBLAS, 8.7x; live fp32 training 530 vs 2,232 tok/s, 4.2x) and is also
    slower in bf16 (live 4,925 vs 5,397 tok/s, +9.6%).
    """
    base = str(gfx or "").split(":", 1)[0].strip().lower()
    return base == "gfx1100"

def _rocm_blas_setter():
    cuda_be = getattr(getattr(torch, "backends", None), "cuda", None)
    setter = getattr(cuda_be, "preferred_blas_library", None)
    return setter if callable(setter) else None

def _reset_rocm_blas():
    global _ROCM_BLAS_APPLIED
    if not _ROCM_BLAS_APPLIED:
        return
    setter = _rocm_blas_setter()
    if setter is not None:
        try:
            setter("default")
        except Exception:
            return
    _ROCM_BLAS_APPLIED = False

def _configure_rocm_blas(device=None, emit=None):
    """Select rocBLAS on ROCm targets where hipBLASLt regresses, unless overridden.

    Honours an explicit ``CROWDGPT_ROCM_BLAS`` (``default``, ``rocblas``, ``hipblaslt``)
    or ``TORCH_BLAS_PREFER_HIPBLASLT`` env var, and resets any earlier override when
    switching away from a matching ROCm device. Returns the applied library name
    (``"cublas"`` or ``"cublaslt"``), or ``None`` when leaving PyTorch's default.
    """
    global _ROCM_BLAS_APPLIED
    if train_backend != "ROCM":
        _reset_rocm_blas()
        return None
    override = (os.environ.get("CROWDGPT_ROCM_BLAS") or "").strip().lower()
    target = None
    forced = False
    if override in ("default", "0", "off", "false", "no"):
        _reset_rocm_blas()
        return None
    elif override in ("rocblas", "cublas", "1", "on", "true", "yes"):
        target = "cublas"
        forced = True
    elif override in ("hipblaslt", "cublaslt"):
        target = "cublaslt"
        forced = True
    elif override:
        if emit:
            emit('log', f"ROCm BLAS: ignoring unknown CROWDGPT_ROCM_BLAS={override!r} "
                        "(expected default, rocblas, or hipblaslt)")
        override = ""
    if not forced and (os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") or "").strip() != "":
        _reset_rocm_blas()
        return None
    idx = getattr(device, "index", None) if device is not None else None
    if idx is None:
        try:
            idx = torch.cuda.current_device()
        except Exception:
            idx = 0
    try:
        gfx = str(getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "") or "")
    except Exception:
        if not forced:
            _reset_rocm_blas()
            return None
        gfx = ""
    if not forced:
        if not _rocm_prefer_rocblas(gfx):
            _reset_rocm_blas()
            return None
        target = "cublas"
    setter = _rocm_blas_setter()
    if setter is None:
        return None
    try:
        setter(target)
    except Exception:
        return None
    _ROCM_BLAS_APPLIED = True
    if emit:
        arch = gfx.split(":", 1)[0].strip() or "ROCm"
        label = "rocBLAS" if target == "cublas" else "hipBLASLt"
        if forced:
            emit('log', f"ROCm BLAS: preferring {label} on {arch} (forced via CROWDGPT_ROCM_BLAS)")
        else:
            emit('log', f"ROCm BLAS: preferring {label} on {arch} "
                        "(set CROWDGPT_ROCM_BLAS=default or TORCH_BLAS_PREFER_HIPBLASLT=1 to override)")
    return target

def _engram_gpu_enabled(backend, device, bs, sl, u8):
    if os.environ.get("CROWDGPT_ENGRAM_GPU") != "1":
        return False
    if backend != "ROCM" or device is None or getattr(device, "type", None) != "cuda":
        return False
    try:
        spare = memory_config["ram_gb"] * 1024 ** 3 - estimate_vram_bytes(bs, sl, u8)
        return spare > 2.0 * 1024 ** 3
    except Exception:
        return False

def _bytes_per_block_params():
    return (DIM * 2 + DIM * (N_HEADS * HEAD_DIM) + DIM * (N_KV_HEADS * HEAD_DIM)
            + DIM * (N_KV_HEADS * HEAD_DIM) + DIM * DIM + DIM * 2
            + DIM * MLP_HIDDEN + DIM * MLP_HIDDEN + MLP_HIDDEN * DIM)

def estimate_vram_bytes(bs, sl, u8):
    per_block = _bytes_per_block_params(); head_params = VOCAB_SIZE * DIM
    head_bytes  = head_params * (4 + 4 + (2 if u8 else 8))
    blocks = N_LAYERS * per_block; opt_state_per_param = 2 if u8 else 8
    block_bytes = blocks * (4 + 4 + opt_state_per_param)
    act = N_LAYERS * bs * sl * DIM * 4 + bs * sl * (DIM * 12 + MLP_HIDDEN * 3) * 4; loss = bs * LOSS_CHUNK * VOCAB_SIZE * 4
    workspace = int(ALLOCATOR_RESERVE_GB * 1024**3)
    return int(head_bytes + block_bytes + act + loss + workspace)

def _checkpoint_extra_bytes(bs, sl):
    """Extra activation memory if checkpointing is disabled.

    Checkpointing retains one block input per layer plus one layer's transient
    working set. Without it every layer's working set stays live until backward.
    The loss term is not included: the loss head has its own switch (`use_loss_ckpt`).
    """
    per_layer = bs * sl * (DIM * 12 + MLP_HIDDEN * 3) * 4
    return max(0, (N_LAYERS - 1) * per_layer)

def _can_disable_checkpoint(bs, sl, u8, budget_gb, margin=1.25):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8)
    return spare > margin * _checkpoint_extra_bytes(bs, sl)

def _initial_use_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8):
    """Activation checkpointing for a freshly built model.

    efa77ee made this VRAM-aware; the line that applied it was lost in merge a459833, so every
    model since has recomputed every block. Only a fully resident model is a candidate (all
    blocks and the head on the accelerator, engram table on the host, so nothing else is
    spending the same spare VRAM), and only when the conservative estimate leaves room for
    every layer's activations. If it is ever wrong, the first rung of `_train_step_safe`'s OOM
    ladder turns checkpointing back on and retries the same batch.
    """
    if is_cpu or int(gpu_layers) < N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_checkpoint(bs, sl, u8, memory_config["ram_gb"])
    except Exception: return True

def _loss_head_extra_bytes(bs, sl):
    """Conservative extra memory for skipping loss-head checkpointing.

    Without the fused head (`_fused_head_loss`), all `sl // loss_chunk` chunks' logits/log-softmax
    tensors stay live until `lo.backward()` (~`bs * sl * VOCAB_SIZE * 4` bytes worst case;
    measured +0.90 GB peak on M1 Max at bs=2, sl=2048).
    """
    return max(0, int(bs) * int(sl) * VOCAB_SIZE * 4)

def _can_disable_loss_checkpoint(bs, sl, u8, budget_gb, margin=1.25):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8)
    return spare > margin * _loss_head_extra_bytes(bs, sl)

def _initial_use_loss_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8):
    """Decoupled loss-head memory saving: True runs the fused head (`_fused_head_loss`, one
    chunk of logits live); False lets 24–32 GB unified-memory Macs and 16–24 GB fp32 cards
    keep every chunk's logits for a slightly faster head even when the 24 transformer
    blocks still need checkpointing.
    """
    if is_cpu or int(gpu_layers) < N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_loss_checkpoint(bs, sl, u8, memory_config["ram_gb"])
    except Exception: return True

def recommend_batch_size(sl=MAX_SEQ_LEN, force_mode=None):
    """force_mode: None = native (8bit if available, else 32); "adamw8bit" = force 8bit (2 bytes/param);
    "adamw32" = force fp32 (8 bytes/param). Forcing matters because 8bit<->fp32 changes the VRAM
    estimate by ~6 bytes per param on the optimizer state, which can be the difference between
    fitting and OOMing at model build."""
    if force_mode == "adamw8bit":
        u8 = True
    elif force_mode == "adamw32":
        u8 = False
    else:
        u8 = _optimizer_8bit_available(train_backend)
    budget_gb = float(memory_config["ram_gb"])
    rocm_cap = 0
    if train_backend == "ROCM":
        try:
            frac = float(os.environ.get("CROWDGPT_ROCM_VRAM_FRACTION", "0.85"))
            # On unified memory the budget already came from the UMA ceiling
            # (total RAM x CROWDGPT_UMA_VRAM_SHARE, 0.75 by default), so applying the
            # ROCm fraction on top charges the share twice: 0.75 x 0.85 = 0.64 of RAM.
            # Measured on a 30.5 GB Strix Halo: 21.9 GB budget became 18.6 GB, which
            # rejected batch 32 by 0.19 GB while the run peaked at 13.2 GB.
            if 0.5 <= frac <= 1.0 and not memory_config.get("unified"):
                budget_gb *= frac
        except (TypeError, ValueError): pass
        raw_cap = os.environ.get("CROWDGPT_ROCM_BATCH", "").strip()
        if raw_cap:
            try: rocm_cap = max(1, min(8, int(raw_cap)))
            except ValueError: rocm_cap = 0
    budget = int(budget_gb * 1024**3); best = 1
    for bs in ALLOWED_BATCH_SIZES:
        if estimate_vram_bytes(bs, sl, u8) <= budget: best = bs
        else: break
    if rocm_cap: best = min(best, rocm_cap)
    if train_backend == "CPU": best = min(best, 2)
    return best

def estimate_vram_bytes_v17(bs, sl=4096, u8=True, model_cfg=None):
    """Conservative VRAM estimate for Crowd-v1.7 (6+8x2+6, 661M core, 65k vocab, 4096 ctx)."""
    cfg = model_cfg if isinstance(model_cfg, dict) else {}
    dim = int(cfg.get("dim", 1536))
    vocab = int(cfg.get("vocabSize", 65536))
    d_ff = int(cfg.get("mlpHidden", 4352))
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    n_loops = int(cfg.get("numLoops", 2))
    n_phys = n_entry + n_core + n_exit
    n_eff = int(cfg.get("effectiveLayers", n_entry + n_core * n_loops + n_exit))
    ce_chunk = max(32, int(cfg.get("chunkedCeTokens", 1024)))
    # Core weights + gradients + optimizer state (~661M params at default 6+8x2+6, d_ff=4352)
    head_params = vocab * dim
    per_block = dim * d_ff * 3 + dim * dim * 4
    total_core = head_params + n_phys * per_block + (dim * d_ff * 3 + dim * dim * 2)  # +MTP/engram proj
    param_bytes = total_core * (4 + 4 + (2 if u8 else 8))
    # Activations with checkpointing at sl=4096 (28 effective boundaries + 1 recomputed layer)
    act = n_eff * bs * sl * dim * 4 + bs * sl * (dim * 14 + d_ff * 3) * 4
    # Chunked CE logits buffer is bounded by min(bs * sl, ce_chunk) tokens
    loss = min(bs * sl, ce_chunk) * vocab * 4
    workspace = int(ALLOCATOR_RESERVE_GB * 1024**3)
    return int(param_bytes + act + loss + workspace)

def recommend_batch_size_v17(sl=4096, force_mode=None, model_cfg=None):
    """Batch size recommendation sized for Crowd-v1.7 (default 4096 context)."""
    if force_mode == "adamw8bit":
        u8 = True
    elif force_mode == "adamw32":
        u8 = False
    else:
        u8 = _optimizer_8bit_available(train_backend)
    budget_gb = float(memory_config["ram_gb"])
    rocm_cap = 0
    if train_backend == "ROCM":
        try:
            frac = float(os.environ.get("CROWDGPT_ROCM_VRAM_FRACTION", "0.85"))
            if 0.5 <= frac <= 1.0 and not memory_config.get("unified"):
                budget_gb *= frac
        except (TypeError, ValueError): pass
        raw_cap = os.environ.get("CROWDGPT_ROCM_BATCH", "").strip()
        if raw_cap:
            try: rocm_cap = max(1, min(8, int(raw_cap)))
            except ValueError: rocm_cap = 0
    budget = int(budget_gb * 1024**3); best = 1
    for bs in ALLOWED_BATCH_SIZES:
        if estimate_vram_bytes_v17(bs, sl, u8, model_cfg=model_cfg) <= budget: best = bs
        else: break
    if rocm_cap: best = min(best, rocm_cap)
    if train_backend == "CPU": best = min(best, 2)
    return best

def _predict_optim(backend, force_mode=None):
    """Returns the effective optimizer name. force_mode overrides native preference.
    - force_mode=None → native (8bit if available, else 32)
    - force_mode="adamw32" → fp32 always
    - force_mode="adamw8bit" → 8bit if available, else gracefully 32 (caller is expected to have already aborted)"""
    if force_mode == "adamw32": return "adamw32"
    if force_mode == "adamw8bit":
        return "adamw8bit" if _optimizer_8bit_available(backend) else "adamw32"
    # native
    return "adamw8bit" if _optimizer_8bit_available(backend) else "adamw32"

def _detect_optim_capability():
    """Returns (native, can_fp32, can_8bit). can_fp32 is always True (every backend supports fp32 AdamW).
    can_8bit is True only on CUDA/ROCm with a bitsandbytes that ships AdamW8bit."""
    native = _predict_optim(train_backend)
    can_8bit = (native == "adamw8bit")
    return native, True, can_8bit

def _http_detail(response, limit=180):
    """Return a short, redacted error detail for a coordinator response."""
    detail = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            detail = str(body.get("detail") or body.get("message") or body.get("status") or "")
        else:
            detail = str(body)
    except Exception:
        try: detail = response.text or ""
        except Exception: detail = ""
        if re.match(r"\s*<(?:!doctype|html)", detail, re.I):  # proxy error page: keep only its title
            title = re.search(r"<title[^>]*>(.*?)</title>", detail, re.I | re.S)
            detail = _html_unescape(title.group(1)) if title else ""
    detail = re.sub(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}", "<id>", detail)
    detail = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", detail)
    detail = " ".join(detail.split())
    return detail[:limit]

def _clear_saved_token_if_matches(h):
    """Delete the saved session only when this request actually used it."""
    auth = (h or {}).get("Authorization", "")
    if not auth.startswith("Bearer "): return
    token = auth[7:].strip()
    if not token: return
    try:
        saved = json.loads(AUTH_TOKEN_FILE.read_text()).get("token")
    except Exception:
        return
    if saved and saved == token:
        try: AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except OSError: pass

def _accel_name():
    """Name of the device this client trains on (the X-Client-Gpu-Name value)."""
    gpu = "UNKNOWN"
    try:
        if train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            dev_idx = train_device.index if (train_device is not None and train_device.index is not None) else 0
            gpu = torch.cuda.get_device_name(dev_idx)
        elif train_backend == "XPU" and hasattr(torch, "xpu"):
            dev_idx = train_device.index if (train_device is not None and train_device.index is not None) else 0
            gpu = torch.xpu.get_device_name(dev_idx)
        elif train_backend == "DIRECTML":
            # The real card name, not "DIRECTML": the server buckets the public
            # network page's hardware rows by the reported name's family.
            gpu = _DIRECTML_DEVICE_NAME or "DIRECTML"
        elif train_backend: gpu = str(train_backend)
    except Exception: pass
    return gpu

# ---- measured training throughput (X-Client-Tokens-Per-Sec) ----
# The coordinator sizes a pool's micro-steps from the members' memory budget, which on an
# iGPU/APU, a Mac or a CPU is most of system RAM, so such a machine was handed hours of
# training against a 75-minute pool deadline and its work was thrown away. Reporting the
# tokens/s this machine actually trained at lets the coordinator shorten that pool's task.
THROUGHPUT_FILE = CHECKPOINT_DIR / "throughput.json"
THROUGHPUT_MIN_TRAIN_S = 120.0   # shorter runs are mostly warm-up (allocator, kernels, first data)
THROUGHPUT_EMA = 0.5             # weight of the newest task in the running estimate
_THROUGHPUT_LOCK = threading.Lock()

def _throughput_key(backend=None, gpu=None):
    """One estimate per device: a GPU switch or a CPU run must not inherit another device's rate."""
    b = (backend or train_backend or 'UNKNOWN').upper()
    if b == "DIRECTML": return "DIRECTML"   # backend only: the reported name is display text and used to be the literal "DIRECTML" (see _reported_tokens_per_sec)
    base = f"{b}|{gpu or _accel_name()}"
    if len(_MULTI_GPU_INDICES) >= 2:
        return f"{base}|x{len(_MULTI_GPU_INDICES)}"
    return base

def _load_throughput():
    try:
        data = json.loads(THROUGHPUT_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("devices"), dict): return data
    except Exception: pass
    return {"devices": {}}

def _record_throughput(key, mode, tokens, seconds):
    """Fold one task's training throughput (tokens trained / training wall-clock, so no weight
    download and no upload) into the per-device, per-precision estimate and persist it.
    Returns the new estimate, or None when the run was too short to say anything."""
    try: tokens, seconds = int(tokens), float(seconds)
    except (TypeError, ValueError): return None
    if tokens <= 0 or not math.isfinite(seconds) or seconds < THROUGHPUT_MIN_TRAIN_S: return None
    rate = tokens / seconds
    try:
        with _THROUGHPUT_LOCK:
            data = _load_throughput()
            dev = data["devices"].get(key)
            if not isinstance(dev, dict): dev = data["devices"][key] = {}
            cur = dev.get(mode)
            prev = cur.get("tok_s") if isinstance(cur, dict) else None
            if isinstance(prev, (int, float)) and math.isfinite(prev) and prev > 0:
                rate = THROUGHPUT_EMA * rate + (1.0 - THROUGHPUT_EMA) * prev
            dev[mode] = {"tok_s": round(rate, 1), "at": int(time.time())}
            tmp = THROUGHPUT_FILE.with_name(f"{THROUGHPUT_FILE.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
            os.replace(str(tmp), str(THROUGHPUT_FILE))
    except Exception as e:
        log.warning(f"[throughput] could not save {THROUGHPUT_FILE}: {e}")
    return rate

def _reported_tokens_per_sec_by_precision(key=None):
    """Per-precision measured training throughput for this device (e.g. {'bf16': ..., 'fp32': ...})."""
    devices = _load_throughput()["devices"]
    want = key or _throughput_key()
    dev = devices.get(want)
    if dev is None and want.split("|")[0].upper() == "DIRECTML":
        # installs from before the DirectML name was reported recorded under "DIRECTML|DIRECTML" (or the marketing name): adopt it instead of starting cold
        for k in sorted(devices):
            if k.startswith("DIRECTML|"):
                dev = devices[k]
                break
    if not isinstance(dev, dict): return {}
    out = {}
    for m, entry in dev.items():
        if not isinstance(entry, dict): continue
        r = entry.get("tok_s")
        if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r > 0:
            out[str(m)] = float(r)
    return out

def _reported_tokens_per_sec(key=None, mode=None):
    """This device's legacy estimate for X-Client-Tokens-Per-Sec, or None until measured.

    When the device trains in fp32 the bf16 estimates are skipped: a card that moved to fp32
    because bf16 is emulated there (ROCm gfx10xx, ~5x slower -- docs/ROCM-GFX10XX-PRECISION.md)
    would otherwise be pinned to the bf16 rate measured before the switch forever (#338: a PRO
    V620 reported 325 tok/s to the coordinator while training at 1,685), and the coordinator
    kept sizing its pools for the emulated rate.

    Otherwise the slower of the estimates for legacy coordinators that only read
    X-Client-Tokens-Per-Sec; coordinators that know a pool's precision before sizing can read
    X-Client-Tokens-Per-Sec-Bf16 and X-Client-Tokens-Per-Sec-Fp32 instead."""
    rates = _reported_tokens_per_sec_by_precision(key)
    if mode == "fp32":
        return rates.get("fp32")
    return min(rates.values()) if rates else None

SUPPORTED_MODEL_VERSIONS = ("v1.6", "v1.7")

_HAS_FLA_DELTANET = False
_FLA_DELTANET_FAILED = False
_fla_chunk_gated_delta_rule = None
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gated_delta_rule  # type: ignore
    _HAS_FLA_DELTANET = True
except Exception:
    _HAS_FLA_DELTANET = False


def _v17_parse_version_tuple(ver):
    parts = []
    for tok in str(ver or "").split("."):
        num = ""
        for ch in tok:
            if ch.isdigit():
                num += ch
            else:
                break
        if num:
            parts.append(int(num))
    return tuple(parts)


def _v17_fla_compatible_for_device(device=None):
    """True when fused fla-core Triton Gated DeltaNet is safe on ``device``.

    On NVIDIA Blackwell (sm_100+ / sm_120+), Triton < 3.7.1 raises illegal memory access
    inside ``chunk_gated_delta_rule``; those setups automatically stay on pure-PyTorch.
    """
    global _FLA_DELTANET_FAILED
    dev = train_device if device is None else device
    if not _HAS_FLA_DELTANET or _FLA_DELTANET_FAILED or dev is None or getattr(dev, "type", None) != "cuda":
        return False
    if os.environ.get("CROWD_V1_7_DISABLE_FLA", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if getattr(torch.version, "hip", None) is None:
        try:
            cc_major, _ = torch.cuda.get_device_capability(dev)
            if cc_major >= 10:
                import triton  # type: ignore
                if _v17_parse_version_tuple(getattr(triton, "__version__", "0.0.0")) < (3, 7, 1):
                    _FLA_DELTANET_FAILED = True
                    return False
        except Exception:
            _FLA_DELTANET_FAILED = True
            return False
    return True


def _detect_deltanet_kernel(device=None):
    """Advertised as X-Client-DeltaNet-Kernel so v1.7 matchmaking pairs identical kernels."""
    return "fla" if _v17_fla_compatible_for_device(device) else "torch"


def _is_v17_model_cfg(cfg):
    if not isinstance(cfg, dict):
        return False
    return (
        str(cfg.get("architecture") or "") == "CrowdV17"
        or str(cfg.get("modelVersion") or "").strip().lower() in ("v1.7", "1.7")
    )


def _hardware_headers(force_mode=None):
    try: bs = recommend_batch_size(MAX_SEQ_LEN, force_mode=force_mode)
    except Exception: bs = 1
    try: bs_v17 = recommend_batch_size_v17(4096, force_mode=force_mode)
    except Exception: bs_v17 = 1
    gpu = _accel_name()
    try:
        _ua, _ad = _pick_autocast(train_backend); autocast_str = "bf16" if _ua else "fp32"
    except Exception: autocast_str = "fp32"
    native, can_fp32, can_8bit = _detect_optim_capability()
    if _multi_gpu_heterogeneous():
        autocast_str = "fp32"
    global _LAST_AUTOCAST
    if train_backend: _LAST_AUTOCAST = autocast_str   # shown in the overview's GPU box

    # NEW in v2.5: report CUDA compute capability so the coordinator can pool
    # same-arch GPUs together in bf16 and fall back to fp32 only for mixed pools.
    # Only populated for CUDA — ROCm/XPU/MPS/DirectML/CPU leave this empty so the
    # server's name-based inference produces consistent values across old and new
    # clients (all ROCm clients resolve to "gfx_unknown", etc.).
    _cc = ""
    if train_backend == "CUDA" and torch.cuda.is_available():
        try:
            _dev_idx = train_device.index if (train_device is not None and train_device.index is not None) else 0
            _cap = torch.cuda.get_device_capability(_dev_idx)
            _cc = f"sm_{_cap[0]}{_cap[1]}"
        except Exception:
            _cc = ""

    headers = {
        "X-Client-Backend":   (train_backend or "UNKNOWN").upper(),
        "X-Client-Batch-Size": str(bs),
        "X-Client-Batch-Size-Declared": str(int(_BS_STATE["declared"] or bs)),
        "X-Client-Oom-Downscales": str(int(_BS_STATE["downscales"])),
        "X-Client-Vram-Gb":   f"{memory_config.get('ram_gb', 0.0):.2f}",
        "X-Client-Gpu-Name":  gpu,
        "X-Client-Autocast":  autocast_str,
        "X-Client-Optim":     native,
        "X-Client-Optim-Can-Fp32": "1" if can_fp32 else "0",
        "X-Client-Optim-Can-8bit": "1" if can_8bit else "0",
        "X-Client-Engram":    "1" if ENGRAM_ACTIVE else "0",
        # Tells the coordinator this client can ship a sparse base block. A deployment that
        # requires sparse refuses clients that do not advertise it, at /fl/task time, rather
        # than after a 1.3 GB upload it would throw away.
        "X-Client-Delta-Codec": CODEC_CAPABILITY,
        "X-Client-Engram-Codec": ENGRAM_CODEC_CAPABILITY,
        # Tells the coordinator this client honors crossCheck.targetLr (so mixed rolling-upgrade
        # cohorts with older clients automatically stay on 1e-4 instead of failing cross-check).
        "X-Client-Target-Lr": "1",
        # Tells the coordinator this client honors crossCheck.targetWarmupSteps (linear warmup
        # across the first N optimizer steps of each cold-start pool).
        "X-Client-Target-Warmup": "1",
        # Tells the coordinator whether this client runs compiled blocks or eager fallback
        # (DirectML / unsupported torch / compile failure) so strict matchmaking groups like peers.
        "X-Client-Compiled": "1" if _predict_compiled() else "0",
        # Dormant Crowd-v1.7 readiness: ignored on v1.6 servers; lets v1.7 servers verify
        # client support and pair fla-core vs pure-PyTorch DeltaNet cohorts cleanly.
        "X-Client-Model-Versions": ",".join(SUPPORTED_MODEL_VERSIONS),
        "X-Client-DeltaNet-Kernel": _detect_deltanet_kernel(),
        "X-Client-Batch-Size-V17": str(bs_v17),
        "X-Client-Batch-Size-Declared-V17": str(int(_BS_STATE.get("declared_v17") or bs_v17)),
        "X-Client-Device":    DEVICE_ID,
        "X-Client-Compute-Cap": _cc,   # NEW
        "X-Client-Version":   CLIENT_VERSION,
    }
    # Measured on this device's own finished tasks; absent until the first one, so a fresh
    # install keeps today's memory-based sizing. Per-precision headers are sent alongside the
    # legacy header so coordinators can size bf16 and fp32 pools independently.
    by_prec = _reported_tokens_per_sec_by_precision(_throughput_key(gpu=gpu))
    tok_s = (by_prec.get("fp32") if autocast_str == "fp32"
             else (min(by_prec.values()) if by_prec else None))
    if tok_s: headers["X-Client-Tokens-Per-Sec"] = f"{tok_s:.0f}"
    if "bf16" in by_prec: headers["X-Client-Tokens-Per-Sec-Bf16"] = f"{by_prec['bf16']:.0f}"
    if "fp32" in by_prec: headers["X-Client-Tokens-Per-Sec-Fp32"] = f"{by_prec['fp32']:.0f}"
    return headers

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

def _doctor_session_probe():
    """Read the saved session without ever returning the token for display."""
    result = {"present": False, "username": None, "server": None, "remember": None, "error": None}
    try:
        data = json.loads(AUTH_TOKEN_FILE.read_text(encoding="utf-8"))
        token = data.get("token") if isinstance(data, dict) else None
        if isinstance(token, str) and token.strip():
            result.update({
                "present": True,
                "username": data.get("username"),
                "server": data.get("server"),
                "remember": data.get("remember"),
            })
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
        "expires": None,
        "client_present": None,
        "html_present": None,
        "client_matches": None,
        "html_matches": None,
        "error": None,
    }
    try:
        response = requests.get(VERSION_URL, timeout=5)
        response.raise_for_status()
        signature = requests.get(VERSION_SIG_URL, timeout=5)
        signature.raise_for_status()
        manifest = _parse_manifest(response.content)
        result["checked"] = True
        result["remote_version"] = manifest.get("version")
        result["expires"] = manifest.get("expires")
        result["signature"] = bool(_verify_manifest(response.content, signature.text.strip()))
        local_py = _doctor_sha256_local(Path(__file__).resolve())
        local_html = _doctor_sha256_local(Path(__file__).resolve().parent / "client.html")
        result["client_present"] = local_py is not None
        result["html_present"] = local_html is not None
        result["client_matches"] = bool(local_py and local_py == manifest.get("sha256_clientpy"))
        result["html_matches"] = bool(local_html and local_html == manifest.get("sha256_clienthtml"))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result

# certifi does not read the macOS keychain or Windows store, so a TLS-inspecting
# corporate proxy breaks every HTTPS call until the user points requests at its CA.
_TLS_HINT = ("Certificate check failed; a TLS-inspecting proxy (for example a corporate network) "
             "is likely. Set REQUESTS_CA_BUNDLE and SSL_CERT_FILE to a PEM bundle that includes "
             "its root CA, then rerun")


def _doctor_http_probe(url, headers=None, timeout=3.0):
    started = time.time()
    try:
        with requests.get(url, headers=headers or {}, timeout=timeout, stream=True, allow_redirects=not headers) as response:
            status = response.status_code
        return {
            "ok": 200 <= status < 400,
            "status": status,
            "ms": int((time.time() - started) * 1000),
            "error": None,
        }
    except requests.exceptions.SSLError as exc:
        return {"ok": False, "status": None, "ms": int((time.time() - started) * 1000),
                "error": f"{type(exc).__name__}: {exc}. {_TLS_HINT}", "tls": True}
    except Exception as exc:
        return {"ok": False, "status": None, "ms": int((time.time() - started) * 1000), "error": f"{type(exc).__name__}: {exc}"}

def _doctor_gpu_child_test(device):
    """CUDA/ROCm: the matmul and the 8-bit optimizer test run in the hardware-probe child. A GPU the
    driver can't run may segfault instead of raising (ROCm on a chip the build lacks), and the
    report still has to be printed. "bnb8" is the child's 8-bit verdict, for the optimizer line."""
    started = time.time()
    data = _hw_probe_subprocess(warm=True, gpu=device.index or 0)
    elapsed = int((time.time() - started) * 1000)
    if data is None:
        rc = _HW_PROBE.get("exit")
        if isinstance(rc, int) and rc < 0:
            try: how = f"crashed with {signal.Signals(-rc).name}"
            except ValueError: how = f"was killed by signal {-rc}"
        elif rc == "timeout":
            how = "did not finish in time"
        else:
            how = f"ended without an answer (exit code {rc})"
        return {"status": "fail", "detail": f"the GPU test {how}; it ran in a separate process", "ms": None, "bnb8": False}
    bnb8 = bool(data.get("bnb8"))
    if data.get("warmed"):
        return {"status": "ok", "detail": f"matmul on {device} in a separate process ({elapsed} ms with its start)",
                "ms": elapsed, "bnb8": bnb8}
    return {"status": "fail", "detail": data.get("error") or f"the matmul on {device} did not run", "ms": None, "bnb8": bnb8}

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
        if device.type == "cuda": torch.cuda.synchronize(device)
        elif device.type == "mps" and hasattr(torch, "mps"): torch.mps.synchronize()
        elif device.type == "xpu" and hasattr(torch, "xpu"): torch.xpu.synchronize()
        elapsed = int((time.time() - started) * 1000)
        del left, right
        return {"status": "ok", "detail": f"8x8 matmul on {device} ({elapsed} ms)", "ms": elapsed}
    except Exception as exc:
        return {"status": "fail", "detail": f"{type(exc).__name__}: {exc}", "ms": None}

def _doctor_add(checks, category, name, status, detail):
    checks.append({"category": category, "name": name, "status": status, "detail": str(detail)})

def _doctor_summary(checks):
    counts = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
    for check in checks:
        counts[check["status"]] = counts.get(check["status"], 0) + 1
    return counts

def _doctor_render_text(report):
    lines = ["CrowdGPT doctor", ""]
    category = None
    for check in report["checks"]:
        if check["category"] != category:
            category = check["category"]
            if len(lines) > 2: lines.append("")
            lines.append(f"{category}:")
        lines.append(f"  [{check['status']}] {check['name']}: {check['detail']}")
    summary = report["summary"]
    lines.extend([
        "",
        f"Summary: {summary['ok']} ok, {summary['warn']} warning(s), {summary['fail']} failure(s), {summary['info']} info",
    ])
    lines.append("No blocking problems found." if summary["fail"] == 0 else "Doctor found blocking problems. See [fail] entries above.")
    return "\n".join(lines)

def _doctor_collect_report(args):
    checks = []
    client_path = Path(__file__).resolve()
    _doctor_add(checks, "Client", "version", "ok", f"{CLIENT_VERSION} at {client_path}")
    _doctor_add(checks, "Client", "python", "ok", f"{platform.python_version()} ({platform.python_implementation()})")
    _doctor_add(checks, "Client", "platform", "ok", f"{platform.system()} {platform.release()} {platform.machine()}")

    cpu_count = os.cpu_count() or 0
    ram_gb = None
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / 1024**3
    except Exception:
        try:
            if hasattr(os, "sysconf"):
                ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
        except Exception:
            ram_gb = None
    if cpu_count:
        _doctor_add(checks, "System", "cpu", "ok", f"{cpu_count} logical core(s)")
    else:
        _doctor_add(checks, "System", "cpu", "warn", "could not determine logical CPU count")
    _doctor_add(checks, "System", "ram", "ok" if ram_gb else "warn", f"{ram_gb:.1f} GB" if ram_gb else "could not determine total RAM")

    checkpoint = CHECKPOINT_DIR.resolve()
    checkpoint_parent = next(path for path in (checkpoint, *checkpoint.parents) if path.exists())
    checkpoint_writable = checkpoint_parent.is_dir() and os.access(checkpoint_parent, os.W_OK | os.X_OK)
    checkpoint_error = f"check access to {checkpoint_parent}"
    _doctor_add(checks, "Storage", "checkpoint", "ok" if checkpoint_writable else "fail",
                f"{CHECKPOINT_DIR} is writable" if checkpoint_writable else f"{CHECKPOINT_DIR} is not writable ({checkpoint_error})")
    try:
        usage = shutil.disk_usage(checkpoint_parent)
        _doctor_add(checks, "Storage", "disk", "ok", f"{usage.free / 1024**3:.1f} GB free of {usage.total / 1024**3:.1f} GB")
    except Exception as exc:
        _doctor_add(checks, "Storage", "disk", "warn", f"could not read disk usage: {type(exc).__name__}: {exc}")

    required_packages = ["torch", "numpy", "requests", "transformers", "huggingface_hub", "safetensors"]
    optional_packages = ["rich", "psutil", "pywebview", "bitsandbytes", "sentencepiece", "tiktoken", "torch-directml"]
    package_versions = {}
    for name in required_packages:
        version = _doctor_package_version(name)
        package_versions[name] = version
        _doctor_add(checks, "Packages", name, "ok" if version else "fail", version or "not installed")
    for name in optional_packages:
        version = _doctor_package_version(name)
        package_versions[name] = version
        _doctor_add(checks, "Packages", name, "ok" if version else "info", version or "not installed (optional)")

    available = get_available_backends()
    available_names = [name for name, present in available.items() if present]
    _doctor_add(checks, "Backend", "available", "ok" if available_names else "fail", ", ".join(available_names) or "none")
    requested = (getattr(args, "backend", None) or "auto").lower()
    if requested == "auto":
        selected = get_best_default_backend()
        _doctor_add(checks, "Backend", "requested", "ok", f"auto -> {selected}")
    elif available.get(requested):
        selected = requested
        _doctor_add(checks, "Backend", "requested", "ok", f"{requested} is available")
    else:
        selected = get_best_default_backend()
        _doctor_add(checks, "Backend", "requested", "fail", f"{requested} requested but not available; best fallback is {selected}")
    rocm_note = _rocm_skip_note() if available.get("rocm") else None
    if rocm_note:
        _doctor_add(checks, "Backend", "gpu-arch", "fail", rocm_note)
        if selected == "rocm":
            selected = next((b for b in ("mps", "xpu", "directml", "cpu") if available.get(b)), "cpu")

    device = None
    gpu_index = 0
    gpus = []
    if selected in ("cuda", "rocm"):
        gpus = get_gpu_list()
        if gpus:
            saved = _load_saved_gpu_idx()
            gpu_index = saved if any(g["idx"] == saved for g in gpus) else gpus[0]["idx"]
            chosen = next(g for g in gpus if g["idx"] == gpu_index)
            if not chosen["arch_ok"]:
                compatible = [g for g in gpus if g["arch_ok"]]
                _doctor_add(checks, "Backend", "gpu-arch", "fail",
                            f"{chosen['name']} needs {chosen['arch_needed']} but this build supports a different architecture")
                if compatible: gpu_index = compatible[0]["idx"]
            else:
                _doctor_add(checks, "Backend", "gpu-arch", "ok", f"{chosen['name']} is supported")
            for gpu in gpus:
                _doctor_add(checks, "Backend", f"gpu-{gpu['idx']}", "ok" if gpu["arch_ok"] else "warn",
                            f"{gpu['name']} ({gpu['vram_gb']:.1f} GB, {gpu['arch_needed']})")
        else:
            _doctor_add(checks, "Backend", "gpu", "warn", "no CUDA/ROCm GPU details reported")
        device = torch.device(f"cuda:{gpu_index}")
    elif selected == "mps":
        device = torch.device("mps")
    elif selected == "xpu":
        device = torch.device("xpu")
    elif selected == "cpu":
        device = torch.device("cpu")

    global train_backend, train_device, _BNB_SELFTEST
    old_backend, old_device = train_backend, train_device
    try:
        train_backend, train_device = selected.upper(), device
        auto_detect_vram_budget()
        memory_config["auto_gb"] = memory_config["ram_gb"]
        apply_vram_override(getattr(args, "vram_gb", 0.0) or 0.0)
    except Exception as exc:
        _doctor_add(checks, "Backend", "memory", "warn", f"could not estimate memory budget: {type(exc).__name__}: {exc}")
    finally:
        train_backend, train_device = old_backend, old_device

    _doctor_add(checks, "Backend", "selected", "ok" if selected in available_names else "fail", f"{selected} on {device or 'directml'}")
    _doctor_add(checks, "Backend", "budget", "ok", f"{memory_config.get('ram_gb', 0.0):.2f} GB")
    batch_size = None
    try:
        batch_size = recommend_batch_size(MAX_SEQ_LEN)
        _doctor_add(checks, "Backend", "batch-size", "ok" if batch_size else "warn", f"{batch_size} sequences of {MAX_SEQ_LEN} tokens")
    except Exception as exc:
        _doctor_add(checks, "Backend", "batch-size", "warn", f"could not estimate: {type(exc).__name__}: {exc}")
    self_test = _doctor_self_test(device, selected.upper())
    if self_test.get("bnb8") is not None:
        _BNB_SELFTEST = bool(self_test["bnb8"])   # the child's verdict: no 8-bit test in this process
    _doctor_add(checks, "Backend", "optimizer", "ok", _predict_optim(selected.upper()))

    session, token = _doctor_session_probe()
    if session["present"]:
        _doctor_add(checks, "Session", "saved", "ok", f"{session['username'] or 'unknown user'} on {session['server'] or 'unknown server'}")
    else:
        _doctor_add(checks, "Session", "saved", "info", session["error"] or "no saved session; use --login, --register or --user/--password")

    update = _doctor_update_probe()
    if not update["checked"]:
        _doctor_add(checks, "Updates", "manifest", "warn", f"could not fetch update manifest: {update['error']}")
    else:
        signature_status = "ok" if update["signature"] else "fail"
        _doctor_add(checks, "Updates", "signature", signature_status, "signed manifest verified" if update["signature"] else "signature did not verify")
        _doctor_add(checks, "Updates", "version", "ok", f"local {CLIENT_VERSION}, remote {update['remote_version'] or 'unknown'}")
        if update["expires"]:
            try:
                expired = datetime.date.fromisoformat(update["expires"]) < datetime.date.today()
                _doctor_add(checks, "Updates", "expiry", "warn" if expired else "ok",
                            f"manifest expires {update['expires']}" + (" (expired)" if expired else ""))
            except ValueError:
                _doctor_add(checks, "Updates", "expiry", "warn", f"unparseable expiry {update['expires']}")
        if update["client_present"] is False:
            _doctor_add(checks, "Updates", "client.py", "fail", "working file is missing")
        elif update["client_matches"] is False:
            _doctor_add(checks, "Updates", "client.py", "warn", "working file differs from the signed release manifest")
        elif update["client_matches"] is True:
            _doctor_add(checks, "Updates", "client.py", "ok", "matches the signed release manifest")
        if update["html_present"] is False:
            _doctor_add(checks, "Updates", "client.html", "warn", "working file is missing")
        elif update["html_matches"] is False:
            _doctor_add(checks, "Updates", "client.html", "warn", "working file differs from the signed release manifest")
        elif update["html_matches"] is True:
            _doctor_add(checks, "Updates", "client.html", "ok", "matches the signed release manifest")

    hf = _doctor_http_probe(f"https://huggingface.co/api/models/{HF_MODEL_REPO_ID}")
    _doctor_add(checks, "Network", "hugging-face", "ok" if hf["ok"] else ("fail" if hf.get("tls") else "warn"),
                f"HTTP {hf['status']} in {hf['ms']} ms" if hf["status"] else hf["error"])
    target = args.server.rstrip("/")
    saved_server = str(session.get("server") or "").rstrip("/")
    headers = {"Authorization": f"Bearer {token}"} if token and saved_server == target else {}
    coordinator = _doctor_http_probe(target + "/fl/round_status", headers, timeout=5.0)
    if coordinator["ok"]:
        coordinator_detail = f"HTTP {coordinator['status']} in {coordinator['ms']} ms"
    elif coordinator["status"] in (401, 403):
        auth_detail = "saved session was rejected" if headers else "no matching saved session was sent"
        coordinator_detail = f"reachable, HTTP {coordinator['status']} ({auth_detail})"
    else:
        coordinator_detail = f"HTTP {coordinator['status']} in {coordinator['ms']} ms" if coordinator["status"] else coordinator["error"]
    _doctor_add(checks, "Network", "coordinator",
                "ok" if coordinator["ok"] else ("fail" if coordinator.get("tls") else "warn"), coordinator_detail)

    _doctor_add(checks, "Self-test", "matmul", self_test["status"], self_test["detail"])

    report = {
        "schema": "crowdgpt.doctor.v1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "client": {
            "version": CLIENT_VERSION,
            "path": str(client_path),
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "system": {"cpu_count": cpu_count, "ram_gb": round(ram_gb, 1) if ram_gb else None},
        "packages": package_versions,
        "backend": {
            "available": available,
            "requested": requested,
            "selected": selected,
            "device": str(device) if device is not None else "directml",
            "gpus": gpus,
            "memory_budget_gb": memory_config.get("ram_gb"),
            "batch_size": batch_size,
            "optimizer": _predict_optim(selected.upper()),
        },
        "session": session,
        "update": update,
        "network": {"hugging_face": hf, "coordinator": coordinator},
        "self_test": self_test,
        "checks": checks,
    }
    report["summary"] = _doctor_summary(checks)
    return report

def run_doctor(args):
    report = _doctor_collect_report(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_doctor_render_text(report))
    return 0 if report["summary"]["fail"] == 0 else 1

def _placement_budget_gb():
    return max(0.25, float(memory_config["ram_gb"]) - PLACEMENT_SAFETY_GB)

def _cohort_predegrade(cc_bs, bs_est):
    try: return bool(cc_bs and int(cc_bs) > int(bs_est))
    except (TypeError, ValueError): return False

def _optim_offload_mode():
    v = (os.environ.get("CROWDGPT_OPTIM_OFFLOAD", "auto") or "auto").strip().lower()
    return v if v in ("auto", "0", "1") else "auto"

def _optim_offload_host_bytes():
    """Upper bound for the host RAM the offload optimizer allocates if every dense parameter
    ends up on the GPU: fp32 master copy + grad buffer + two Adam moments = 16 bytes/param."""
    return (VOCAB_SIZE * DIM + N_LAYERS * _bytes_per_block_params()) * 16

def _offload_placement_gain(device, backend_name, bs, sl, act_bytes):
    """(standard plan, offload plan) as (head_on_gpu, gpu_layers), or None if offload keeps
    nothing extra on the GPU. Both plans use fp32 AdamW (offload is only used with adamw32)."""
    budget = _placement_budget_gb()
    std = _plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes)[:2]
    off = _plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes, offload=True)[:2]
    if (off[0], off[1]) <= (std[0], std[1]): return None
    return std, off

def _cgroup_memory_headroom(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Find the tightest visible memory limit in the process's cgroup v2 hierarchy."""
    current = root
    try:
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                relative = Path(line[3:].lstrip("/"))
                if ".." not in relative.parts and (root / relative).is_dir():
                    current = root / relative
                break
    except OSError:
        pass

    available = None
    for group in (current, *current.parents):
        try:
            limit = int((group / "memory.max").read_text().strip())
            used = int((group / "memory.current").read_text().strip())
        except (OSError, ValueError):
            pass
        else:
            inactive = 0
            try:
                for line in (group / "memory.stat").read_text().splitlines():
                    if line.startswith("inactive_file "):
                        inactive = max(0, int(line.split()[1]))
                        break
            except (OSError, ValueError, IndexError):
                pass
            headroom = max(0, min(limit, limit - used + inactive))
            available = headroom if available is None else min(available, headroom)
        if group == root:
            break
    return available


def _available_training_ram():
    """Available host RAM, bounded by the cgroup's reclaimable headroom on Linux."""
    import psutil

    available = int(psutil.virtual_memory().available)
    if not sys.platform.startswith("linux"):
        return available
    headroom = _cgroup_memory_headroom()
    return available if headroom is None else min(available, headroom)

def _host_ram_reserve_bytes():
    try:
        gb = float(os.environ.get("CROWDGPT_HOST_RAM_RESERVE_GB", "") or HOST_RAM_RESERVE_GB)
    except ValueError:
        gb = HOST_RAM_RESERVE_GB
    return int(max(0.0, gb) * 1024 ** 3)

def _host_ram_guard_enabled():
    return (os.environ.get("CROWDGPT_HOST_RAM_GUARD", "1") or "1").strip().lower() not in ("0", "false", "no", "off")

def _dense_param_count():
    return VOCAB_SIZE * DIM + N_LAYERS * _bytes_per_block_params()

def _host_ram_footprint_bytes(head_on_gpu, gpu_layers, *, optim_offload=False,
                              engram_on_gpu=False, engram_active=None, unified=False):
    """Total live host RAM (bytes) once grads + optimizer moments exist, for a placement.

    Counts what the VRAM planner does not: fp32 weights/grads/Adam moments of every
    CPU-resident dense parameter (16 B/param; the CPU optimizer bucket is always fp32
    AdamW), the offload optimizer's pinned host copies for GPU-resident parameters
    (also 16 B/param), the bf16 flat weights held for the whole round, and the engram
    table + moments in the worst case (every row touched, 8 B/param). On unified-memory
    backends (MPS/DirectML) GPU-resident parameters live in the same RAM, so they are
    counted too. Approximate by design: a guardrail, not an accounting ledger.
    """
    if engram_active is None: engram_active = ENGRAM_ACTIVE
    per_block = _bytes_per_block_params(); head_params = VOCAB_SIZE * DIM
    gpu_layers = max(0, min(N_LAYERS, int(gpu_layers)))
    resident = gpu_layers * per_block + (head_params if head_on_gpu else 0)
    cpu_params = _dense_param_count() - resident
    total = EXPECTED_MODEL_BYTES + cpu_params * 16
    if engram_active: total += EXPECTED_ENGRAM_BYTES
    if optim_offload or unified: total += resident * 16
    if engram_active and not engram_on_gpu:
        total += EXPECTED_ENGRAM_SIZE * (4 + 8)  # fp32 table + two fp32 moments (worst case)
    return total

def _host_ram_allocated_now_bytes(head_on_gpu, gpu_layers, *, engram_on_gpu=False,
                                  engram_active=None, unified=False):
    """Host bytes already live at model-build time: flat bf16 weights, CPU-resident
    fp32 weights, the CPU engram table (and, unified, the resident weights)."""
    if engram_active is None: engram_active = ENGRAM_ACTIVE
    per_block = _bytes_per_block_params(); head_params = VOCAB_SIZE * DIM
    gpu_layers = max(0, min(N_LAYERS, int(gpu_layers)))
    resident = gpu_layers * per_block + (head_params if head_on_gpu else 0)
    total = EXPECTED_MODEL_BYTES + (_dense_param_count() - resident) * 4
    if engram_active:
        total += EXPECTED_ENGRAM_BYTES
        if not engram_on_gpu: total += EXPECTED_ENGRAM_SIZE * 4
    if unified: total += resident * 4
    return total

def _host_ram_fits(total_bytes, allocated_now=0, avail=None):
    """True when a total host footprint leaves the reserve free. `allocated_now` is the
    part of the footprint already taken out of `avail` (weights/flats built so far), so
    only the rest must still fit. Fail-open: an unmeasurable system keeps legacy behavior."""
    if not _host_ram_guard_enabled(): return True
    try:
        if avail is None: avail = _available_training_ram()
    except Exception:
        return True
    return total_bytes - allocated_now <= avail - _host_ram_reserve_bytes()

def _model_on_unified_memory(model):
    dev_type = getattr(getattr(model, "main_device", None), "type", None)
    return getattr(model, "backend_name", None) in ("MPS", "DIRECTML") or dev_type in ("mps", "privateuseone")

def _model_host_ram_bytes(model, head_on_gpu=None, gpu_layers=None, engram_on_gpu=None):
    return _host_ram_footprint_bytes(
        model.head_on_gpu if head_on_gpu is None else head_on_gpu,
        model.gpu_layers if gpu_layers is None else gpu_layers,
        optim_offload=bool(getattr(model, "optim_offload", False)),
        engram_on_gpu=(bool(getattr(model, "engram_on_gpu", False))
                       if engram_on_gpu is None else engram_on_gpu),
        unified=_model_on_unified_memory(model))

def _ladder_host_ram_ok(model, head_on_gpu, gpu_layers, emit, engram_on_gpu=None):
    """False when moving to this placement would need more host RAM than is available
    beyond the reserve. Fail-open on any measurement/shape error (legacy behavior)."""
    if not _host_ram_guard_enabled(): return True
    try:
        delta = (_model_host_ram_bytes(model, head_on_gpu, gpu_layers, engram_on_gpu)
                 - _model_host_ram_bytes(model))
        return delta <= _available_training_ram() - _host_ram_reserve_bytes()
    except Exception:
        return True


def _optim_offload_ok(backend_name, device, optim_mode, emit=None):
    """Rung 0 is only used where it was validated: CUDA, fp32 AdamW, stock backprop."""
    if _optim_offload_mode() == "0": return False
    if backend_name != "CUDA" or device is None or device.type != "cuda": return False
    if _predict_optim(backend_name, force_mode=optim_mode) != "adamw32": return False
    if _paradigm_name() not in ("", "backprop"): return False
    try:
        avail = _available_training_ram()
    except Exception:
        avail = 0
    need = _optim_offload_host_bytes()
    if ENGRAM_ACTIVE: need += EXPECTED_ENGRAM_SIZE * 8  # worst-case engram moments (_EngramAdam)
    need += int(OFFLOAD_HOST_MARGIN_GB * 1024 ** 3)
    if avail < need:
        if emit: emit('log', f"[OFFLOAD] skipped: {avail / 1024**3:.1f} GB system RAM available, needs ~{need / 1024**3:.1f} GB")
        return False
    return True

def _placement_fixed_bytes(bs, sl, lc, cd):
    """GPU bytes every placement needs whatever stays resident: activations, two streamed blocks,
    the loss chunk's logits and the allocator reserve."""
    return (N_LAYERS * bs * sl * DIM * 4 + bs * sl * (DIM * 12 + MLP_HIDDEN * 3) * 4
            + _bytes_per_block_params() * cd * 2 + bs * lc * VOCAB_SIZE * 4 * 3
            + int(ALLOCATOR_RESERVE_GB * 1024 ** 3))

def _min_round_vram_gb(bs=2, sl=MAX_SEQ_LEN, act_bytes=4):
    """The smallest GPU footprint a round can get down to: every block and the head streamed, loss
    chunk 32. The defaults are an fp32 pool at the usual cohort batch, since a pool can force fp32."""
    return (_placement_fixed_bytes(bs, sl, 32, act_bytes) + VOCAB_SIZE * DIM * act_bytes * 2) / 1024 ** 3

def _plan_placement(device, backend_name, budget_gb, bs=1, sl=MAX_SEQ_LEN,
                    u8=False, loss_chunk=LOSS_CHUNK, act_bytes=None, offload=False):
    if backend_name == "ROCM":
        try: rocm_chunk = max(64, min(512, int(os.environ.get("CROWDGPT_ROCM_LOSS_CHUNK", "128"))))
        except ValueError: rocm_chunk = 128
        loss_chunk = min(loss_chunk, rocm_chunk)
    if device is None or device.type == "cpu": return False, 0, loss_chunk
    GB = 1024 ** 3
    cd = act_bytes if act_bytes is not None else (2 if device.type in ("cuda", "xpu") else 4)
    budget = int(max(0.0, budget_gb) * GB); per_block = _bytes_per_block_params(); head_params = VOCAB_SIZE * DIM
    opt_b = 0 if offload else (2 if u8 else 8)   # offload: Adam state lives in host RAM
    def fixed_cost(lc): return _placement_fixed_bytes(bs, sl, lc, cd)
    blk_res = per_block * (4 + 4 + opt_b); head_res = head_params * (4 + 4 + opt_b); head_stream = head_params * cd * 2
    lc = loss_chunk
    while lc > 32 and budget - fixed_cost(lc) <= head_stream: lc //= 2
    fixed = fixed_cost(lc); remaining = budget - fixed; head_gpu, n = False, 0
    if remaining > head_stream:
        n = int((remaining - head_stream) // blk_res); n = max(0, min(N_LAYERS, n))
        if n == N_LAYERS and remaining >= N_LAYERS * blk_res + head_res:
            head_gpu = True
        elif remaining >= head_res + blk_res:
            # Keeping the head on the GPU is cheaper than offloading it and
            # copying it back every step; stream the blocks that do not fit.
            n = max(0, min(N_LAYERS - 1, int((remaining - head_res) // blk_res)))
            head_gpu = True
    if backend_name == "DIRECTML": head_gpu, n = False, min(n, 2)
    return head_gpu, n, lc

def precompute_freqs(dim, sl, dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    f = torch.einsum("i,j->ij", torch.arange(sl, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos()[None, None, :, :].to(dev), e.sin()[None, None, :, :].to(dev)

def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)
def _is_directml(t):
    try: return t.device.type == 'privateuseone'
    except Exception: return False
def _is_directml_device(d):
    try: return d.type == 'privateuseone'
    except Exception: return False

def _is_accel_error(msg):
    m = msg.lower()
    return any(k in m for k in ("privateuse1", "unbox expects", "not implemented for", "not supported", "unsupported data type", "bfloat16", "internal assert", "dml", "scatter", "compilegraph", "out of memory", "allocation", "device_type", "not implemented for unique"))

def _sdpa_supports_gqa():
    """torch>=2.5 exposes enable_gqa on SDPA; older builds reject the kwarg."""
    try: return "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")
    except Exception: return False

_SDPA_GQA = _sdpa_supports_gqa()
_MX250_ATTN_DEVICE = None
# Low-VRAM CUDA mode (the path first tested on the GeForce MX250): 64-query attention tiles, the tied
# vocabulary weight in RAM, chunked CPU AdamW and paged Engram moments (mx250_*.py modules).
LOW_VRAM_GB = 2.0             # the "VRAM <= 2 GB" choice turns the mode on
LOW_VRAM_AUTO_MAX_GB = 4.5    # a cohort OOM on a CUDA card up to this size switches to the mode
LOW_VRAM_RESERVE_GB = 0.75    # CUDA reserve in the mode (the stock reserve leaves too little on 2 GiB)
_LOW_VRAM_INDEX = None        # CUDA device index the mode was set up for

def _low_vram_env():
    v = os.environ.get("CROWDGPT_LOW_VRAM", "").strip().lower()
    if v in ("1", "true", "yes", "on"): return True
    if v in ("0", "false", "no", "off"): return False
    return None

def _low_vram_reason(vram_gb, device_name):
    """Why the low-VRAM mode should run on this CUDA device, or None. CROWDGPT_LOW_VRAM=0 always wins."""
    env = _low_vram_env()
    if env is False: return None
    if env: return "CROWDGPT_LOW_VRAM=1"
    if os.environ.get("CROWDGPT_MX250_ATTN64") == "1": return "CROWDGPT_MX250_ATTN64=1"
    try: gb = float(vram_gb or 0)
    except (TypeError, ValueError): gb = 0.0
    if 0 < gb <= LOW_VRAM_GB: return f"VRAM <= {LOW_VRAM_GB:g} GB selected"
    if "MX250" in str(device_name or "").upper(): return "GeForce MX250 detected"
    return None

def _low_vram_fallback_ok():
    """True when a cohort OOM should switch this client to the low-VRAM mode for the next round:
    CUDA, mode not yet active, not disabled, and a card small enough that the OOM is not just another app."""
    if train_backend != "CUDA" or _MX250_ATTN_DEVICE is not None or _low_vram_env() is False: return False
    try:
        idx = train_device.index if train_device.index is not None else torch.cuda.current_device()
        total = int(torch.cuda.get_device_properties(idx).total_memory)
    except Exception: return False
    return total <= LOW_VRAM_AUTO_MAX_GB * 1024**3

# ---------------------------------------------------------------------------
# Attention kernels, picked once per device instead of on every forward.
#
# The old forward re-decided the kernel on every call (MX250? DirectML? ROCm and
# which env flag? try SDPA, fall back on error). That is cheap in eager mode,
# but the try/except, env reads and lazy imports split a torch.compile graph
# into pieces. Now the decision happens at model build (`_select_attention`),
# the forward looks up one kernel and calls it, and the kernel that ran is
# logged.
#
# CROWDGPT_ATTN picks the policy:
#   auto     (default) the same order the old inline dispatch tried, checked
#            once on a small batch; the fleet keeps its numerics
#   fastest  time every candidate that passes the check and keep the quickest
#   legacy   the old inline dispatch, verbatim
#   sdpa | sdpa_expanded | chunked | sdpa_chunkbwd | flash_metal | mlx_metal   force one kernel (checked, then auto order)
# ---------------------------------------------------------------------------

def _expand_kv_heads(t, nh):
    """[B, nkv, T, D] -> [B, nh, T, D] by repeating each KV head nh/nkv times."""
    B, nkv, T, D = t.shape
    if nkv == nh: return t
    return t.unsqueeze(2).expand(B, nkv, nh // nkv, T, D).reshape(B, nh, T, D)

def _attn_sdpa(q, k, v):
    # SDPA can broadcast grouped KV heads, so keep K/V unexpanded on torch>=2.5.
    if _SDPA_GQA and k.size(1) != q.size(1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    nh = q.size(1)
    return F.scaled_dot_product_attention(q, _expand_kv_heads(k, nh), _expand_kv_heads(v, nh), is_causal=True)

def _attn_sdpa_expanded(q, k, v):
    nh = q.size(1)
    return F.scaled_dot_product_attention(q, _expand_kv_heads(k, nh), _expand_kv_heads(v, nh), is_causal=True)

_ATTN_BWD_CHUNK = 512   # query rows per backward step; 256: 79 ms, 512: 56, 1024: 61 (M1 Max)

class _SdpaChunkedBackward(torch.autograd.Function):
    """SDPA's causal forward with a backward that recomputes the probabilities per query chunk.

    MPS, M1 Max, bs 2, seq 2048, 16/4 heads, hd 96: SDPA's forward is 7 ms but its
    backward 77 ms, and it keeps ~800 MiB per block for that backward. This keeps q, k,
    v and the output (294 MiB per compiled block) and recomputes each chunk's
    probabilities against only the keys it can see, skipping the masked half: 56 ms
    forward+backward. Grouped KV heads are folded into the row axis instead of copied.
    """

    @staticmethod
    def forward(ctx, q, k, v, cs):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        ctx.save_for_backward(q, k, v, o); ctx.cs = cs
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o = ctx.saved_tensors; cs = ctx.cs
        B, H, T, D = q.shape; KV = k.size(1); R = H // KV; scale = 1.0 / math.sqrt(D)
        qg = q.reshape(B, KV, R, T, D); dog = do.reshape(B, KV, R, T, D)
        delta = (do * o).sum(-1, keepdim=True).reshape(B, KV, R, T, 1)
        dq = torch.empty_like(qg); dk = torch.zeros_like(k); dv = torch.zeros_like(v)
        for i in range(0, T, cs):
            e = min(i + cs, T); n = e - i
            qs = qg[:, :, :, i:e].reshape(B, KV, R * n, D)
            dos = dog[:, :, :, i:e].reshape(B, KV, R * n, D)
            ke, ve = k[:, :, :e], v[:, :, :e]
            s = (qs @ ke.transpose(-2, -1)).mul_(scale).view(B, KV, R, n, e)
            s.masked_fill_(~torch.ones(n, e, dtype=torch.bool, device=q.device).tril(i), float("-inf"))
            p = torch.softmax(s, -1).view(B, KV, R * n, e)
            dv[:, :, :e] += p.transpose(-2, -1) @ dos
            ds = dos @ ve.transpose(-2, -1)                     # dP, then dS in place
            ds.sub_(delta[:, :, :, i:e].reshape(B, KV, R * n, 1)).mul_(p).mul_(scale)
            dq[:, :, :, i:e] = (ds @ ke).view(B, KV, R, n, D)
            dk[:, :, :e] += ds.transpose(-2, -1) @ qs
        return dq.view_as(q), dk, dv, None

def _attn_sdpa_chunkbwd(q, k, v, cs=None):
    return _SdpaChunkedBackward.apply(q, k, v, cs or _ATTN_BWD_CHUNK)

# ---------------------------------------------------------------------------
# flash_metal: fused causal attention in Metal for MPS (fp32, head dim 96).
#
# Forward: per 32 queries, online softmax over 16-key blocks; saves the row
# log-sum-exp. Backward (FlashAttention-2 split, nothing T x T, no partials):
#   fm_dq    query-outer: recompute P from the log-sum-exp, dQ += dS K
#   fm_dkdv  key-outer, one query head per threadgroup; dK, dV summed over each
#            KV head's query heads afterwards
# M1 Max, bs 2, seq 2048, 16/4 heads: fwd 9.8 + dq 10.1 + dkdv 19.4 ms, about
# 40 ms fwd+bwd vs 58 for sdpa_chunkbwd and 85 for SDPA. Compiled, sdpa_chunkbwd's
# PyTorch backward is fused by inductor (44 ms) while this stays 40, so end to end
# it is +2-4% (1168 -> 1211 tok/s; 933 -> 952 at the 12 GB plan): opt-in for now,
# via CROWDGPT_ATTN=flash_metal, or CROWDGPT_ATTN=fastest when it wins the timing.
#
# The register file is the constraint: about 36 live 8x8 fp32 matrices per
# thread fit; more spill and run up to 9x slower. Hence K/V live in threadgroup
# memory in fm_dkdv, and every shape and stride is a compile-time constant (one
# library per layout, cached). Started from crowd_flash (mps/flash-attention-rope).
# ---------------------------------------------------------------------------

_FM_COMMON = r"""
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr uint D = 96, DP = 100, BQ = 32, BK = 16, NTHREADS = 128, BKV = 32;
constant constexpr uint T = %(T)du, H = %(H)du, KVH = %(KVH)du, R = H / KVH;
constant constexpr uint QSB = %(qsb)du, QSH = %(qsh)du, QST = %(qst)du;
constant constexpr uint KSB = %(ksb)du, KSH = %(ksh)du, KST = %(kst)du;
constant constexpr uint VSB = %(vsb)du, VSH = %(vsh)du, VST = %(vst)du;
constant constexpr uint GSB = %(gsb)du, GSH = %(gsh)du, GST = %(gst)du;
constant constexpr float SCALE = 0.10206207261596575f;   // 1 / sqrt(96)
typedef simdgroup_matrix<float, 8, 8> M8;
// Lane -> (row fr, columns fc and fc + 1) of an 8x8 simdgroup matrix's thread_elements().
#define FM_FRAG ushort qid = lane / 4, fr = (qid & 4) + (lane / 2) %% 4, fc = (qid & 2) * 2 + (lane %% 2) * 2;
"""

_FM_FWD = r"""
[[max_total_threads_per_threadgroup(128)]]
kernel void fm_fwd(device const float* q, device const float* k, device const float* v,
                   device float* o, device float* lse,
                   uint tg [[threadgroup_position_in_grid]], uint ltid [[thread_position_in_threadgroup]]) {
    threadgroup float Ks[BK][DP];
    threadgroup float Vs[BK][DP];
    const uint nqb = T / BQ;
    uint bh = tg / nqb, qb = tg % nqb, b = bh / H, h = bh % H, kvh = h / R;
    uint sg = ltid / 32, lane = ltid % 32, r0 = qb * BQ + sg * 8;
    FM_FRAG
    uint qi = r0 + fr;
    M8 Qt[D / 8], Ot[D / 8];
    for (uint d = 0; d < D / 8; d++) { simdgroup_load(Qt[d], q + b * QSB + h * QSH + r0 * QST + d * 8, QST); Ot[d] = M8(0); }
    float mrow = -INFINITY, lrow = 0;
    for (uint j0 = 0; j0 < qb * BQ + BQ; j0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < BK * D / 4; idx += NTHREADS) {
            uint r = idx / (D / 4), c4 = idx % (D / 4);
            ((threadgroup float4*)&Ks[r][c4 * 4])[0] = ((const device float4*)(k + b * KSB + kvh * KSH + (j0 + r) * KST))[c4];
            ((threadgroup float4*)&Vs[r][c4 * 4])[0] = ((const device float4*)(v + b * VSB + kvh * VSH + (j0 + r) * VST))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j0 > r0 + 7) continue;                   // the whole block is in this simdgroup's future
        M8 S0(0), S1(0);
        for (uint d = 0; d < D / 8; d++) {
            M8 K0; simdgroup_load(K0, &Ks[0][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qt[d], K0, S0);
            M8 K1; simdgroup_load(K1, &Ks[8][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S1, Qt[d], K1, S1);
        }
        thread auto& e0 = S0.thread_elements();
        thread auto& e1 = S1.thread_elements();
        float a0 = (j0 + fc     <= qi) ? e0[0] * SCALE : -INFINITY;
        float a1 = (j0 + fc + 1 <= qi) ? e0[1] * SCALE : -INFINITY;
        float c0 = (j0 + 8 + fc     <= qi) ? e1[0] * SCALE : -INFINITY;
        float c1 = (j0 + 8 + fc + 1 <= qi) ? e1[1] * SCALE : -INFINITY;
        float mx = max(max(a0, a1), max(c0, c1));
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 8));
        float mnew = max(mrow, mx), alpha = exp(mrow - mnew);
        a0 = exp(a0 - mnew); a1 = exp(a1 - mnew); c0 = exp(c0 - mnew); c1 = exp(c1 - mnew);
        float sm = a0 + a1 + c0 + c1; sm += simd_shuffle_xor(sm, 1); sm += simd_shuffle_xor(sm, 8);
        lrow = lrow * alpha + sm; mrow = mnew;
        e0[0] = a0; e0[1] = a1; e1[0] = c0; e1[1] = c1;
        for (uint d = 0; d < D / 8; d++) {
            thread auto& oe = Ot[d].thread_elements(); oe[0] *= alpha; oe[1] *= alpha;
            M8 V0; simdgroup_load(V0, &Vs[0][d * 8], DP);
            simdgroup_multiply_accumulate(Ot[d], S0, V0, Ot[d]);
            M8 V1; simdgroup_load(V1, &Vs[8][d * 8], DP);
            simdgroup_multiply_accumulate(Ot[d], S1, V1, Ot[d]);
        }
    }
    float inv = 1.0f / lrow;
    for (uint d = 0; d < D / 8; d++) {
        thread auto& oe = Ot[d].thread_elements(); oe[0] *= inv; oe[1] *= inv;
        simdgroup_store(Ot[d], o + ((b * T + r0) * H + h) * D + d * 8, H * D);   // [B, T, H, D]
    }
    if (fc == 0) lse[(b * H + h) * T + qi] = mrow + log(lrow);
}
"""

_FM_BWD = r"""
[[max_total_threads_per_threadgroup(128)]]
kernel void fm_dq(device const float* q, device const float* k, device const float* v,
                  device const float* dO, device const float* lse, device const float* delta, device float* dq,
                  uint tg [[threadgroup_position_in_grid]], uint ltid [[thread_position_in_threadgroup]]) {
    threadgroup float Ks[BK][DP];
    threadgroup float Vs[BK][DP];
    const uint nqb = T / BQ;
    uint bh = tg / nqb, qb = tg % nqb, b = bh / H, h = bh % H, kvh = h / R;
    uint sg = ltid / 32, lane = ltid % 32, r0 = qb * BQ + sg * 8;
    FM_FRAG
    float L = lse[(b * H + h) * T + r0 + fr], Dl = delta[(b * H + h) * T + r0 + fr];
    M8 Qt[D / 8], dOt[D / 8];
    for (uint d = 0; d < D / 8; d++) {
        simdgroup_load(Qt[d], q + b * QSB + h * QSH + r0 * QST + d * 8, QST);
        simdgroup_load(dOt[d], dO + b * GSB + h * GSH + r0 * GST + d * 8, GST);
    }
    M8 dQ[D / 8];
    for (uint d = 0; d < D / 8; d++) dQ[d] = M8(0);
    for (uint j0 = 0; j0 < qb * BQ + BQ; j0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < BK * D / 4; idx += NTHREADS) {
            uint r = idx / (D / 4), c4 = idx % (D / 4);
            ((threadgroup float4*)&Ks[r][c4 * 4])[0] = ((const device float4*)(k + b * KSB + kvh * KSH + (j0 + r) * KST))[c4];
            ((threadgroup float4*)&Vs[r][c4 * 4])[0] = ((const device float4*)(v + b * VSB + kvh * VSH + (j0 + r) * VST))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kt = 0; kt < BK / 8; kt++) {
            uint jb = j0 + kt * 8;
            if (jb > r0 + 7) break;
            M8 S(0);
            for (uint d = 0; d < D / 8; d++) {
                M8 Kt; simdgroup_load(Kt, &Ks[kt * 8][d * 8], DP, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S, Qt[d], Kt, S);
            }
            M8 dP(0);
            for (uint d = 0; d < D / 8; d++) {
                M8 Vt; simdgroup_load(Vt, &Vs[kt * 8][d * 8], DP, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(dP, dOt[d], Vt, dP);
            }
            thread auto& e = S.thread_elements();
            thread auto& g = dP.thread_elements();
            float p0 = (jb + fc     <= r0 + fr) ? exp(e[0] * SCALE - L) : 0.0f;
            float p1 = (jb + fc + 1 <= r0 + fr) ? exp(e[1] * SCALE - L) : 0.0f;
            e[0] = p0 * (g[0] - Dl) * SCALE; e[1] = p1 * (g[1] - Dl) * SCALE;   // S now holds dS
            for (uint d = 0; d < D / 8; d++) {
                M8 Kd; simdgroup_load(Kd, &Ks[kt * 8][d * 8], DP);
                simdgroup_multiply_accumulate(dQ[d], S, Kd, dQ[d]);
            }
        }
    }
    for (uint d = 0; d < D / 8; d++) simdgroup_store(dQ[d], dq + ((b * T + r0) * H + h) * D + d * 8, H * D);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void fm_dkdv(device const float* q, device const float* k, device const float* v,
                    device const float* dO, device const float* lse, device const float* delta,
                    device float* dk, device float* dv,
                    uint tg [[threadgroup_position_in_grid]], uint ltid [[thread_position_in_threadgroup]]) {
    threadgroup float Ks[BKV][DP];
    threadgroup float Vs[BKV][DP];
    threadgroup float Qs[8][DP];
    threadgroup float Gs[8][DP];
    threadgroup float Ls[8], Dls[8];
    const uint nkb = T / BKV;
    uint bh = tg / nkb, kb = tg % nkb, b = bh / H, h = bh % H, kvh = h / R;
    uint sg = ltid / 32, lane = ltid % 32, j0 = kb * BKV, js = j0 + sg * 8;
    FM_FRAG
    for (uint idx = ltid; idx < BKV * D / 4; idx += NTHREADS) {
        uint r = idx / (D / 4), c4 = idx % (D / 4);
        ((threadgroup float4*)&Ks[r][c4 * 4])[0] = ((const device float4*)(k + b * KSB + kvh * KSH + (j0 + r) * KST))[c4];
        ((threadgroup float4*)&Vs[r][c4 * 4])[0] = ((const device float4*)(v + b * VSB + kvh * VSH + (j0 + r) * VST))[c4];
    }
    M8 dK[D / 8], dV[D / 8];
    for (uint d = 0; d < D / 8; d++) { dK[d] = M8(0); dV[d] = M8(0); }
    for (uint i0 = j0; i0 < T; i0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < 8 * D / 4; idx += NTHREADS) {
            uint r = idx / (D / 4), c4 = idx % (D / 4);
            ((threadgroup float4*)&Qs[r][c4 * 4])[0] = ((const device float4*)(q + b * QSB + h * QSH + (i0 + r) * QST))[c4];
            ((threadgroup float4*)&Gs[r][c4 * 4])[0] = ((const device float4*)(dO + b * GSB + h * GSH + (i0 + r) * GST))[c4];
        }
        if (ltid < 8) { Ls[ltid] = lse[(b * H + h) * T + i0 + ltid]; Dls[ltid] = delta[(b * H + h) * T + i0 + ltid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i0 + 7 < js) continue;                   // every query of the block precedes every key
        M8 S(0), dP(0);                              // [keys x queries]
        for (uint d = 0; d < D / 8; d++) {
            M8 K8; simdgroup_load(K8, &Ks[sg * 8][d * 8], DP);
            M8 QT; simdgroup_load(QT, &Qs[0][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S, K8, QT, S);
        }
        for (uint d = 0; d < D / 8; d++) {
            M8 V8; simdgroup_load(V8, &Vs[sg * 8][d * 8], DP);
            M8 GT; simdgroup_load(GT, &Gs[0][d * 8], DP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(dP, V8, GT, dP);
        }
        thread auto& e = S.thread_elements();
        thread auto& g = dP.thread_elements();
        uint kj = js + fr;
        float p0 = (kj <= i0 + fc)     ? exp(e[0] * SCALE - Ls[fc])     : 0.0f;
        float p1 = (kj <= i0 + fc + 1) ? exp(e[1] * SCALE - Ls[fc + 1]) : 0.0f;
        e[0] = p0; e[1] = p1;                                                    // S now holds P^T
        g[0] = p0 * (g[0] - Dls[fc]) * SCALE; g[1] = p1 * (g[1] - Dls[fc + 1]) * SCALE;   // dP now dS^T
        for (uint d = 0; d < D / 8; d++) {
            M8 G; simdgroup_load(G, &Gs[0][d * 8], DP);
            simdgroup_multiply_accumulate(dV[d], S, G, dV[d]);
        }
        for (uint d = 0; d < D / 8; d++) {
            M8 Q; simdgroup_load(Q, &Qs[0][d * 8], DP);
            simdgroup_multiply_accumulate(dK[d], dP, Q, dK[d]);
        }
    }
    for (uint d = 0; d < D / 8; d++) {                // per query head: [B, H, T, D]
        simdgroup_store(dK[d], dk + ((b * H + h) * T + js) * D + d * 8, D);
        simdgroup_store(dV[d], dv + ((b * H + h) * T + js) * D + d * 8, D);
    }
}
"""

_FM_LIBS = {}

def _fm_ready(t):
    """A [B, H, T, 96] view the kernels can read: unit last stride, 16-byte-aligned rows."""
    if t.stride(-1) == 1 and t.storage_offset() % 4 == 0 and all(s % 4 == 0 for s in t.stride()[:3]):
        return t
    return t.contiguous()

def _fm_library(q, k, v, g=None):
    key = (q.shape[1], k.shape[1], q.shape[2], q.stride()[:3], k.stride()[:3], v.stride()[:3],
           None if g is None else g.stride()[:3])
    lib = _FM_LIBS.get(key)
    if lib is None:
        gs = (0, 0, 0) if g is None else g.stride()[:3]
        p = dict(T=q.shape[2], H=q.shape[1], KVH=k.shape[1],
                 qsb=q.stride(0), qsh=q.stride(1), qst=q.stride(2), ksb=k.stride(0), ksh=k.stride(1), kst=k.stride(2),
                 vsb=v.stride(0), vsh=v.stride(1), vst=v.stride(2), gsb=gs[0], gsh=gs[1], gst=gs[2])
        lib = _FM_LIBS[key] = torch.mps.compile_shader(_FM_COMMON % p + (_FM_FWD if g is None else _FM_BWD))
    return lib

def _fm_forward(q, k, v):
    """(o in [B, T, H, D] memory, lse [B, H, T]) for [B, H, T, D] q and [B, KVH, T, D] k, v."""
    q, k, v = _fm_ready(q), _fm_ready(k), _fm_ready(v)
    B, H, T, D = q.shape
    o = q.new_empty(B, T, H, D)
    lse = q.new_empty(B, H, T)
    _fm_library(q, k, v).fm_fwd(q, k, v, o, lse, threads=B * H * (T // 32) * 128, group_size=128)
    return o, lse

def _fm_backward(q, k, v, o, lse, do):
    """dq in [B, T, H, D] memory, dk and dv as [B, KVH, T, D]; o and do are [B, T, H, D]."""
    q, k, v = _fm_ready(q), _fm_ready(k), _fm_ready(v)
    B, H, T, D = q.shape
    KVH = k.shape[1]
    g = _fm_ready(do.transpose(1, 2))
    delta = (do * o).sum(-1).transpose(1, 2).contiguous()          # rowsum(dO * O): [B, H, T]
    dq = q.new_empty(B, T, H, D)
    dkh = q.new_empty(B, H, T, D)
    dvh = q.new_empty(B, H, T, D)
    lib = _fm_library(q, k, v, g)
    lib.fm_dq(q, k, v, g, lse, delta, dq, threads=B * H * (T // 32) * 128, group_size=128)
    lib.fm_dkdv(q, k, v, g, lse, delta, dkh, dvh, threads=B * H * (T // 32) * 128, group_size=128)
    if H == KVH: return dq, dkh, dvh
    return dq, dkh.view(B, KVH, H // KVH, T, D).sum(2), dvh.view(B, KVH, H // KVH, T, D).sum(2)

def _fm_register_ops():
    """Expose the kernels as custom ops: opaque to torch.compile, so compiled blocks keep one graph."""
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "flash_metal_fwd"):
        return True    # registered by another import of this file (the bench loads it under its own name)
    lib = torch.library

    @lib.custom_op("crowdgpt::flash_metal_fwd", mutates_args=())
    def _fwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _fm_forward(q, k, v)

    @_fwd_op.register_fake
    def _(q, k, v):
        B, H, T, D = q.shape
        return q.new_empty(B, T, H, D), q.new_empty(B, H, T)

    @lib.custom_op("crowdgpt::flash_metal_bwd", mutates_args=())
    def _bwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor,
                do: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _fm_backward(q, k, v, o, lse, do)

    @_bwd_op.register_fake
    def _(q, k, v, o, lse, do):
        B, H, T, D = q.shape
        return q.new_empty(B, T, H, D), k.new_empty(k.shape), v.new_empty(v.shape)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)

    def _backward(ctx, do, _dlse):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.crowdgpt.flash_metal_bwd(q, k, v, o, lse, do.contiguous())
        return dq.transpose(1, 2), dk, dv

    _fwd_op.register_autograd(_backward, setup_context=_setup)
    return True

try:
    _FLASH_METAL_OK = (hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader")
                       and hasattr(torch.library, "custom_op") and _fm_register_ops())
except Exception as _fm_exc:    # pragma: no cover - old torch or a registration clash: SDPA paths only
    log.debug(f"flash_metal unavailable: {_fm_exc}")
    _FLASH_METAL_OK = False

def _attn_flash_metal(q, k, v):
    """Fused Metal attention on MPS; any shape it does not cover takes the chunked-backward SDPA."""
    if (_FLASH_METAL_OK and q.device.type == "mps" and q.dtype == torch.float32 and k.dtype == torch.float32
            and v.dtype == torch.float32 and q.size(-1) == 96 and q.size(2) >= 32 and q.size(2) % 32 == 0
            and q.size(1) % k.size(1) == 0 and k.shape[2:] == q.shape[2:] and v.shape == k.shape):
        o, _ = torch.ops.crowdgpt.flash_metal_fwd(q, k, v)
        return o.transpose(1, 2)
    return _attn_sdpa_chunkbwd(q, k, v) if _SDPA_GQA else _attn_sdpa(q, k, v)

# ---------------------------------------------------------------------------
# mlx_metal: MLX's Metal attention kernels for MPS (fp32), vendored from ml-explore/mlx (MIT, Apple).
# Forward: MLX's steel attention kernel (32-query blocks over 4 simdgroups, 32-key tiles), saving the row
# log-sum-exp. Backward: MLX's blocked backward (sdpa_vjp_blocked): for each 512 x 512 block pair on or
# below the diagonal, S = Q K^T and dP = dO V^T as steel GEMMs, one kernel for P = exp(S*scale - lse) and
# dS = P (dP - delta) scale, then dQ = dS K, dK = dS^T Q, dV = P^T dO as steel GEMMs, and reduce kernels
# that accumulate them and sum dK/dV over the query heads sharing a KV head (no copied KV heads).
# M1 Max, bs 2, seq 2048, 16/4 heads, hd 96: ~26 ms forward+backward vs ~40 for flash_metal (its backward
# recomputes QK^T in both kernels and runs dK/dV once per query head); +10.8% tok/s end to end.
# Scratch: three [B*H, 512, 512] fp32 tiles during the backward (~96 MiB at that shape).
# Sources are compiled per shape with torch.mps.compile_shader (function constants and kernel parameters
# baked in). Default on MPS ahead of flash_metal when the head dim has an MLX tile; the setup check verifies
# it first, and any shape it does not cover takes flash_metal. Regenerate the sources with
# tools/gen_mlx_metal.py.
# ---------------------------------------------------------------------------
# --- BEGIN GENERATED: tools/gen_mlx_metal.py (do not edit by hand) ---
# Vendored from https://github.com/ml-explore/mlx at 4c6d207f4632606d12113efbb8cc4496fcf1b1c6, under this licence:
#
#   MIT License
#
#   Copyright © 2023 Apple Inc.
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
_MLX_COMMON = r'''
#include <metal_math>
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
inline uint16_t bfloat16_to_uint16(const bfloat16_t x) {
  return as_type<uint16_t>(x);
}
inline bfloat16_t uint16_to_bfloat16(const uint16_t x) {
  return as_type<bfloat16_t>(x);
}
#define instantiate_metal_math_funcs(itype, otype, ctype, mfast)               \
                                                                               \
  METAL_FUNC otype abs(itype x) {                                              \
    return static_cast<otype>(__metal_fabs(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype acos(itype x) {                                             \
    return static_cast<otype>(__metal_acos(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype acosh(itype x) {                                            \
    return static_cast<otype>(__metal_acosh(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype asin(itype x) {                                             \
    return static_cast<otype>(__metal_asin(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype asinh(itype x) {                                            \
    return static_cast<otype>(__metal_asinh(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype atan(itype y_over_x) {                                      \
    return static_cast<otype>(                                                 \
        __metal_atan(static_cast<ctype>(y_over_x), mfast));                    \
  }                                                                            \
  METAL_FUNC otype atan2(itype y, itype x) {                                   \
    return static_cast<otype>(                                                 \
        __metal_atan2(static_cast<ctype>(y), static_cast<ctype>(x), mfast));   \
  }                                                                            \
  METAL_FUNC otype atanh(itype x) {                                            \
    return static_cast<otype>(__metal_atanh(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype ceil(itype x) {                                             \
    return static_cast<otype>(__metal_ceil(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype cos(itype x) {                                              \
    return static_cast<otype>(__metal_cos(static_cast<ctype>(x), mfast));      \
  }                                                                            \
  METAL_FUNC otype cosh(itype x) {                                             \
    return static_cast<otype>(__metal_cosh(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype cospi(itype x) {                                            \
    return static_cast<otype>(__metal_cospi(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype divide(itype x, itype y) {                                  \
    return static_cast<otype>(                                                 \
        __metal_divide(static_cast<ctype>(x), static_cast<ctype>(y), mfast));  \
  }                                                                            \
  METAL_FUNC otype exp(itype x) {                                              \
    return static_cast<otype>(__metal_exp(static_cast<ctype>(x), mfast));      \
  }                                                                            \
  METAL_FUNC otype exp10(itype x) {                                            \
    return static_cast<otype>(__metal_exp10(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype exp2(itype x) {                                             \
    return static_cast<otype>(__metal_exp2(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype fabs(itype x) {                                             \
    return static_cast<otype>(__metal_fabs(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype fdim(itype x, itype y) {                                    \
    ctype t = static_cast<ctype>(x - y);                                       \
    return static_cast<otype>(select(t, ctype(0), t < ctype(0) || x == y));    \
  }                                                                            \
  METAL_FUNC otype floor(itype x) {                                            \
    return static_cast<otype>(__metal_floor(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype fma(itype x, itype y, itype z) {                            \
    return static_cast<otype>(__metal_fma(                                     \
        static_cast<ctype>(x), static_cast<ctype>(y), static_cast<ctype>(z))); \
  }                                                                            \
  METAL_FUNC otype fmax(itype x, itype y) {                                    \
    return static_cast<otype>(                                                 \
        __metal_fmax(static_cast<ctype>(x), static_cast<ctype>(y), mfast));    \
  }                                                                            \
  METAL_FUNC otype fmax3(itype x, itype y, itype z) {                          \
    return static_cast<otype>(__metal_fmax3(                                   \
        static_cast<ctype>(x),                                                 \
        static_cast<ctype>(y),                                                 \
        static_cast<ctype>(z),                                                 \
        mfast));                                                               \
  }                                                                            \
  METAL_FUNC otype fmedian3(itype x, itype y, itype z) {                       \
    return static_cast<otype>(__metal_fmedian3(                                \
        static_cast<ctype>(x),                                                 \
        static_cast<ctype>(y),                                                 \
        static_cast<ctype>(z),                                                 \
        mfast));                                                               \
  }                                                                            \
  METAL_FUNC otype fmin(itype x, itype y) {                                    \
    return static_cast<otype>(                                                 \
        __metal_fmin(static_cast<ctype>(x), static_cast<ctype>(y), mfast));    \
  }                                                                            \
  METAL_FUNC otype fmin3(itype x, itype y, itype z) {                          \
    return static_cast<otype>(__metal_fmin3(                                   \
        static_cast<ctype>(x),                                                 \
        static_cast<ctype>(y),                                                 \
        static_cast<ctype>(z),                                                 \
        mfast));                                                               \
  }                                                                            \
  METAL_FUNC otype fmod(itype x, itype y) {                                    \
    return static_cast<otype>(                                                 \
        __metal_fmod(static_cast<ctype>(x), static_cast<ctype>(y), mfast));    \
  }                                                                            \
  METAL_FUNC otype fract(itype x) {                                            \
    return static_cast<otype>(__metal_fract(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype frexp(itype x, thread int& exp) {                           \
    return static_cast<otype>(__metal_frexp(static_cast<ctype>(x), &exp));     \
  }                                                                            \
  METAL_FUNC otype ldexp(itype x, int k) {                                     \
    return static_cast<otype>(__metal_ldexp(static_cast<ctype>(x), k, mfast)); \
  }                                                                            \
  METAL_FUNC otype log(itype x) {                                              \
    return static_cast<otype>(__metal_log(static_cast<ctype>(x), mfast));      \
  }                                                                            \
  METAL_FUNC otype log10(itype x) {                                            \
    return static_cast<otype>(__metal_log10(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype log2(itype x) {                                             \
    return static_cast<otype>(__metal_log2(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype max(itype x, itype y) {                                     \
    return static_cast<otype>(                                                 \
        __metal_fmax(static_cast<ctype>(x), static_cast<ctype>(y), mfast));    \
  }                                                                            \
  METAL_FUNC otype max3(itype x, itype y, itype z) {                           \
    return static_cast<otype>(__metal_fmax3(                                   \
        static_cast<ctype>(x),                                                 \
        static_cast<ctype>(y),                                                 \
        static_cast<ctype>(z),                                                 \
        mfast));                                                               \
  }                                                                            \
  METAL_FUNC otype median3(itype x, itype y, itype z) {                        \
    return static_cast<otype>(__metal_fmedian3(                                \
        static_cast<ctype>(x),                                                 \
        static_cast<ctype>(y),                                                 \
        static_cast<ctype>(z),                                                 \
        mfast));                                                               \
  }                                                                            \
  METAL_FUNC otype min(itype x, itype y) {                                     \
    return static_cast<otype>(                                                 \
        __metal_fmin(static_cast<ctype>(x), static_cast<ctype>(y), mfast));    \
  }                                                                            \
  METAL_FUNC otype min3(itype x, itype y, itype z) {                           \
    return static_cast<otype>(__metal_fmin3(                                   \
        static_cast<ctype>(x),                                                 \
        static_cast<ctype>(y),                                                 \
        static_cast<ctype>(z),                                                 \
        mfast));                                                               \
  }                                                                            \
  METAL_FUNC otype nextafter(itype x, itype y) {                               \
    return static_cast<otype>(                                                 \
        __metal_nextafter(static_cast<ctype>(x), static_cast<ctype>(y)));      \
  }                                                                            \
  METAL_FUNC otype pow(itype x, itype y) {                                     \
    return static_cast<otype>(                                                 \
        __metal_pow(static_cast<ctype>(x), static_cast<ctype>(y), mfast));     \
  }                                                                            \
  METAL_FUNC otype powr(itype x, itype y) {                                    \
    return static_cast<otype>(                                                 \
        __metal_powr(static_cast<ctype>(x), static_cast<ctype>(y), mfast));    \
  }                                                                            \
  METAL_FUNC otype rint(itype x) {                                             \
    return static_cast<otype>(__metal_rint(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype round(itype x) {                                            \
    return static_cast<otype>(__metal_round(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype rsqrt(itype x) {                                            \
    return static_cast<otype>(__metal_rsqrt(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype sin(itype x) {                                              \
    return static_cast<otype>(__metal_sin(static_cast<ctype>(x), mfast));      \
  }                                                                            \
  METAL_FUNC otype sinh(itype x) {                                             \
    return static_cast<otype>(__metal_sinh(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype sinpi(itype x) {                                            \
    return static_cast<otype>(__metal_sinpi(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype sqrt(itype x) {                                             \
    return static_cast<otype>(__metal_sqrt(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype tan(itype x) {                                              \
    return static_cast<otype>(__metal_tan(static_cast<ctype>(x), mfast));      \
  }                                                                            \
  METAL_FUNC otype tanh(itype x) {                                             \
    return static_cast<otype>(__metal_tanh(static_cast<ctype>(x), mfast));     \
  }                                                                            \
  METAL_FUNC otype tanpi(itype x) {                                            \
    return static_cast<otype>(__metal_tanpi(static_cast<ctype>(x), mfast));    \
  }                                                                            \
  METAL_FUNC otype trunc(itype x) {                                            \
    return static_cast<otype>(__metal_trunc(static_cast<ctype>(x), mfast));    \
  }
namespace metal {
instantiate_metal_math_funcs(
    bfloat16_t,
    bfloat16_t,
    float,
    __METAL_MAYBE_FAST_MATH__);
namespace fast {
instantiate_metal_math_funcs(
    bfloat16_t,
    bfloat16_t,
    float,
    __METAL_FAST_MATH__);
}
namespace precise {
instantiate_metal_math_funcs(
    bfloat16_t,
    bfloat16_t,
    float,
    __METAL_PRECISE_MATH__);
}
}
#define instantiate_metal_simd_comm_funcs(                                   \
    itype, otype, ctype, itype_to_ctype, ctype_to_otype)                     \
                                                                             \
  METAL_FUNC otype simd_broadcast(itype data, ushort broadcast_lane_id) {    \
    return ctype_to_otype(                                                   \
        __metal_simd_broadcast(itype_to_ctype(data), broadcast_lane_id));    \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle(itype data, ushort simd_lane_id) {           \
    return ctype_to_otype(                                                   \
        __metal_simd_shuffle(itype_to_ctype(data), simd_lane_id));           \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_and_fill_down(                               \
      itype data, itype filling_data, ushort delta, ushort modulo) {         \
    return ctype_to_otype(__metal_simd_shuffle_and_fill_down(                \
        itype_to_ctype(data), itype_to_ctype(filling_data), delta, modulo)); \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_and_fill_down(                               \
      itype data, itype filling_data, ushort delta) {                        \
    return ctype_to_otype(__metal_simd_shuffle_and_fill_down(                \
        itype_to_ctype(data),                                                \
        itype_to_ctype(filling_data),                                        \
        delta,                                                               \
        __metal_get_simdgroup_size(ushort())));                              \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_and_fill_up(                                 \
      itype data, itype filling_data, ushort delta, ushort modulo) {         \
    return ctype_to_otype(__metal_simd_shuffle_and_fill_up(                  \
        itype_to_ctype(data), itype_to_ctype(filling_data), delta, modulo)); \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_and_fill_up(                                 \
      itype data, itype filling_data, ushort delta) {                        \
    return ctype_to_otype(__metal_simd_shuffle_and_fill_up(                  \
        itype_to_ctype(data),                                                \
        itype_to_ctype(filling_data),                                        \
        delta,                                                               \
        __metal_get_simdgroup_size(ushort())));                              \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_down(itype data, ushort delta) {             \
    return ctype_to_otype(                                                   \
        __metal_simd_shuffle_down(itype_to_ctype(data), delta));             \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_rotate_down(itype data, ushort delta) {      \
    return ctype_to_otype(                                                   \
        __metal_simd_shuffle_rotate_down(itype_to_ctype(data), delta));      \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_rotate_up(itype data, ushort delta) {        \
    return ctype_to_otype(                                                   \
        __metal_simd_shuffle_rotate_up(itype_to_ctype(data), delta));        \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_up(itype data, ushort delta) {               \
    return ctype_to_otype(                                                   \
        __metal_simd_shuffle_up(itype_to_ctype(data), delta));               \
  }                                                                          \
                                                                             \
  METAL_FUNC otype simd_shuffle_xor(itype data, ushort mask) {               \
    return ctype_to_otype(                                                   \
        __metal_simd_shuffle_xor(itype_to_ctype(data), mask));               \
  }
#define instantiate_metal_simd_reduction_funcs(itype, otype, ctype)            \
                                                                               \
  METAL_FUNC otype simd_max(itype data) {                                      \
    return static_cast<otype>(__metal_simd_max(static_cast<ctype>(data)));     \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_min(itype data) {                                      \
    return static_cast<otype>(__metal_simd_min(static_cast<ctype>(data)));     \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_prefix_exclusive_product(itype data) {                 \
    return static_cast<otype>(                                                 \
        __metal_simd_prefix_exclusive_product(static_cast<ctype>(data)));      \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_prefix_exclusive_sum(itype data) {                     \
    return static_cast<otype>(                                                 \
        __metal_simd_prefix_exclusive_sum(static_cast<ctype>(data)));          \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_prefix_inclusive_product(itype data) {                 \
    return static_cast<otype>(                                                 \
        __metal_simd_prefix_inclusive_product(static_cast<ctype>(data)));      \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_prefix_inclusive_sum(itype data) {                     \
    return static_cast<otype>(                                                 \
        __metal_simd_prefix_inclusive_sum(static_cast<ctype>(data)));          \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_product(itype data) {                                  \
    return static_cast<otype>(__metal_simd_product(static_cast<ctype>(data))); \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_sum(itype data) {                                      \
    return static_cast<otype>(__metal_simd_sum(static_cast<ctype>(data)));     \
  }                                                                            \
                                                                               \
  METAL_FUNC otype simd_xor(itype data) {                                      \
    return static_cast<otype>(__metal_simd_xor(static_cast<ctype>(data)));     \
  }
namespace metal {
instantiate_metal_simd_comm_funcs(
    bfloat16_t,
    bfloat16_t,
    uint16_t,
    bfloat16_to_uint16,
    uint16_to_bfloat16);
instantiate_metal_simd_reduction_funcs(bfloat16_t, bfloat16_t, float);
}
#include <metal_stdlib>
using namespace metal;
template <typename T>
struct complex_t;
template <typename T>
static constexpr constant bool is_complex_v = false;
template <typename T>
static constexpr constant bool is_complex_v<complex_t<T>> = true;
template <typename From, typename To>
static constexpr constant bool is_lane_convertible_v =
    is_convertible_v<From, To> ||
    (is_same_v<To, bfloat16_t> && is_convertible_v<From, float>) ||
    (is_same_v<From, bfloat16_t> && is_convertible_v<float, To>);
template <typename T>
struct complex_t {
  using value_type = T;
  T real;
  T imag;
  constexpr complex_t(T real, T imag) thread : real(real), imag(imag) {};
  constexpr complex_t() thread : real(0), imag(0) {};
  constexpr complex_t() threadgroup : real(0), imag(0) {};
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(U x) thread : real(static_cast<T>(x)),
                                    imag(static_cast<T>(0)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(U x) threadgroup : real(static_cast<T>(x)),
                                         imag(static_cast<T>(0)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(U x) device : real(static_cast<T>(x)),
                                    imag(static_cast<T>(0)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(U x) constant : real(static_cast<T>(x)),
                                      imag(static_cast<T>(0)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_same_v<U, T> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(complex_t<U> x) thread : real(static_cast<T>(x.real)),
                                               imag(static_cast<T>(x.imag)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_same_v<U, T> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(complex_t<U> x) threadgroup
      : real(static_cast<T>(x.real)),
        imag(static_cast<T>(x.imag)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_same_v<U, T> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(complex_t<U> x) device : real(static_cast<T>(x.real)),
                                               imag(static_cast<T>(x.imag)) {}
  template <
      typename U,
      typename = typename enable_if<
          !is_same_v<U, T> && is_lane_convertible_v<U, T>>::type>
  constexpr complex_t(complex_t<U> x) constant : real(static_cast<T>(x.real)),
                                                 imag(static_cast<T>(x.imag)) {}
  constexpr complex_t(vec<T, 2> v) thread : real(v.x), imag(v.y) {};
  constexpr complex_t(vec<T, 2> v) threadgroup : real(v.x), imag(v.y) {};
  constexpr complex_t(vec<T, 2> v) device : real(v.x), imag(v.y) {};
  constexpr complex_t(vec<T, 2> v) constant : real(v.x), imag(v.y) {};
  constexpr operator vec<T, 2>() const thread {
    return vec<T, 2>(real, imag);
  }
  constexpr operator vec<T, 2>() const threadgroup {
    return vec<T, 2>(real, imag);
  }
  constexpr operator vec<T, 2>() const device {
    return vec<T, 2>(real, imag);
  }
  constexpr operator vec<T, 2>() const constant {
    return vec<T, 2>(real, imag);
  }
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<T, U>>::type>
  constexpr operator U() const thread {
    return static_cast<U>(real);
  }
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<T, U>>::type>
  constexpr operator U() const threadgroup {
    return static_cast<U>(real);
  }
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<T, U>>::type>
  constexpr operator U() const device {
    return static_cast<U>(real);
  }
  template <
      typename U,
      typename = typename enable_if<
          !is_complex_v<U> && is_lane_convertible_v<T, U>>::type>
  constexpr operator U() const constant {
    return static_cast<U>(real);
  }
};
using complex32_t = complex_t<half>;
using complex64_t = complex_t<float>;
static_assert(sizeof(complex32_t) == 2 * sizeof(half));
static_assert(sizeof(complex64_t) == 2 * sizeof(float));
static_assert(sizeof(complex_t<bfloat16_t>) == 2 * sizeof(bfloat16_t));
template <typename T>
constexpr complex_t<T> operator-(complex_t<T> x) {
  return {-x.real, -x.imag};
}
template <typename T>
constexpr bool operator>=(complex_t<T> a, complex_t<T> b) {
  return (a.real > b.real) || (a.real == b.real && a.imag >= b.imag);
}
template <typename T>
constexpr bool operator>(complex_t<T> a, complex_t<T> b) {
  return (a.real > b.real) || (a.real == b.real && a.imag > b.imag);
}
template <typename T>
constexpr bool operator<=(complex_t<T> a, complex_t<T> b) {
  return operator>=(b, a);
}
template <typename T>
constexpr bool operator<(complex_t<T> a, complex_t<T> b) {
  return operator>(b, a);
}
template <typename T>
constexpr bool operator==(complex_t<T> a, complex_t<T> b) {
  return a.real == b.real && a.imag == b.imag;
}
template <typename T>
constexpr complex_t<T> operator+(complex_t<T> a, complex_t<T> b) {
  return {a.real + b.real, a.imag + b.imag};
}
template <typename T>
constexpr thread complex_t<T>& operator+=(
    thread complex_t<T>& a,
    complex_t<T> b) {
  a.real += b.real;
  a.imag += b.imag;
  return a;
}
template <typename T>
constexpr threadgroup complex_t<T>& operator+=(
    threadgroup complex_t<T>& a,
    complex_t<T> b) {
  a.real += b.real;
  a.imag += b.imag;
  return a;
}
template <typename T>
constexpr device complex_t<T>& operator+=(
    device complex_t<T>& a,
    complex_t<T> b) {
  a.real += b.real;
  a.imag += b.imag;
  return a;
}
template <
    typename T,
    typename U,
    enable_if_t<!is_complex_v<U> && is_lane_convertible_v<U, T>, bool> = true>
constexpr complex_t<T> operator+(U a, complex_t<T> b) {
  return {static_cast<T>(a) + b.real, b.imag};
}
template <
    typename T,
    typename U,
    enable_if_t<!is_complex_v<U> && is_lane_convertible_v<U, T>, bool> = true>
constexpr complex_t<T> operator+(complex_t<T> a, U b) {
  return {a.real + static_cast<T>(b), a.imag};
}
template <typename T>
constexpr complex_t<T> operator-(complex_t<T> a, complex_t<T> b) {
  return {a.real - b.real, a.imag - b.imag};
}
template <
    typename T,
    typename U,
    enable_if_t<!is_complex_v<U> && is_lane_convertible_v<U, T>, bool> = true>
constexpr complex_t<T> operator-(U a, complex_t<T> b) {
  return {static_cast<T>(a) - b.real, -b.imag};
}
template <
    typename T,
    typename U,
    enable_if_t<!is_complex_v<U> && is_lane_convertible_v<U, T>, bool> = true>
constexpr complex_t<T> operator-(complex_t<T> a, U b) {
  return {a.real - static_cast<T>(b), a.imag};
}
template <typename T>
constexpr complex_t<T> operator*(complex_t<T> a, complex_t<T> b) {
  return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}
template <typename T>
constexpr complex_t<T> operator/(complex_t<T> a, complex_t<T> b) {
  float ar = a.real, ai = a.imag;
  float br = b.real, bi = b.imag;
  if (abs(br) >= abs(bi)) {
    auto ratio = bi / br;
    auto denom = br + bi * ratio;
    return {
        static_cast<T>((ar + ai * ratio) / denom),
        static_cast<T>((ai - ar * ratio) / denom)};
  }
  auto ratio = br / bi;
  auto denom = bi + br * ratio;
  return {
      static_cast<T>((ar * ratio + ai) / denom),
      static_cast<T>((ai * ratio - ar) / denom)};
}
template <
    typename T,
    typename U,
    enable_if_t<!is_complex_v<U> && is_lane_convertible_v<U, T>, bool> = true>
constexpr complex_t<T> operator/(U a, complex_t<T> b) {
  return complex_t<T>(a) / b;
}
template <typename T>
constexpr complex_t<T> operator%(complex_t<T> a, complex_t<T> b) {
  auto real = a.real - (b.real * static_cast<int64_t>(a.real / b.real));
  auto imag = a.imag - (b.imag * static_cast<int64_t>(a.imag / b.imag));
  if (real != 0 && (real < 0 != b.real < 0)) {
    real += b.real;
  }
  if (imag != 0 && (imag < 0 != b.imag < 0)) {
    imag += b.imag;
  }
  return {real, imag};
}
static_assert(
    (complex_t<half>{1.0h, 2.0h} * complex_t<half>{3.0h, 4.0h}).real == -5.0h);
static_assert(
    (complex_t<bfloat16_t>{bfloat16_t(1.0f), bfloat16_t(2.0f)} *
     complex_t<bfloat16_t>{bfloat16_t(3.0f), bfloat16_t(4.0f)})
        .real == bfloat16_t(-5.0f));
#if defined __METAL__ || defined MLX_METAL_JIT
#define MTL_CONST constant
#else
#define MTL_CONST
#endif
static MTL_CONST constexpr int MAX_REDUCE_SPECIALIZED_DIMS = 4;
static MTL_CONST constexpr int REDUCE_N_READS = 4;
static MTL_CONST constexpr int REDUCE_N_WRITES = 4;
static MTL_CONST constexpr int SOFTMAX_N_READS = 4;
static MTL_CONST constexpr int RMS_N_READS = 4;
static MTL_CONST constexpr int RMS_LOOPED_LIMIT = 4096;
static MTL_CONST constexpr int CROSS_ENTROPY_N_READS = 4;
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 320)
#include <metal_logging>
namespace mlx {
using os_log = metal::os_log;
}
#else
namespace mlx {
struct os_log {
  constexpr os_log(constant char*, constant char*) constant {}
  template <typename... Args>
  void log_debug(constant char*, Args...) const thread {}
  template <typename... Args>
  void log_debug(constant char*, Args...) const constant {}
};
}
#endif
typedef half float16_t;
template <typename U>
struct WorkPerThread {
  static_assert(sizeof(U) <= 8, "Type too large");
  static constexpr int constant n = 8 / sizeof(U);
};
template <typename U>
struct Limits {
  static const constant U max = metal::numeric_limits<U>::max();
  static const constant U min = metal::numeric_limits<U>::min();
  static const constant U finite_max = metal::numeric_limits<U>::max();
  static const constant U finite_min = metal::numeric_limits<U>::min();
};
#define instantiate_default_limit(type)                                      \
  template <>                                                                \
  struct Limits<type> {                                                      \
    static constexpr constant type max = metal::numeric_limits<type>::max(); \
    static constexpr constant type min = metal::numeric_limits<type>::min(); \
    static constexpr constant type finite_max =                              \
        metal::numeric_limits<type>::max();                                  \
    static constexpr constant type finite_min =                              \
        metal::numeric_limits<type>::min();                                  \
  };
instantiate_default_limit(uint8_t);
instantiate_default_limit(uint16_t);
instantiate_default_limit(uint32_t);
instantiate_default_limit(uint64_t);
instantiate_default_limit(int8_t);
instantiate_default_limit(int16_t);
instantiate_default_limit(int32_t);
instantiate_default_limit(int64_t);
#define instantiate_float_limit(type)             \
  template <>                                     \
  struct Limits<type> {                           \
    static constexpr constant type max =          \
        metal::numeric_limits<type>::infinity();  \
    static constexpr constant type min =          \
        -metal::numeric_limits<type>::infinity(); \
    static constexpr constant type finite_max =   \
        metal::numeric_limits<type>::max();       \
    static constexpr constant type finite_min =   \
        -metal::numeric_limits<type>::max();      \
  };
instantiate_float_limit(half);
instantiate_float_limit(float);
instantiate_float_limit(bfloat16_t);
template <>
struct Limits<bool> {
  static constexpr constant bool max = true;
  static constexpr constant bool min = false;
};
template <typename T>
struct Limits<complex_t<T>> {
  inline static constexpr constant complex_t<T> max = complex_t<T>(
      metal::numeric_limits<T>::infinity(),
      metal::numeric_limits<T>::infinity());
  inline static constexpr constant complex_t<T> min = complex_t<T>(
      -metal::numeric_limits<T>::infinity(),
      -metal::numeric_limits<T>::infinity());
};
#define MLX_MTL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc(
    IdxT elem,
    constant const int* shape,
    constant const int64_t* strides,
    int ndim) {
  IdxT loc = 0;
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    loc += (elem % shape[i]) * IdxT(strides[i]);
    elem /= shape[i];
  }
  return loc;
}
template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc(
    uint3 elem,
    constant const int* shape,
    constant const int64_t* strides,
    int ndim) {
  IdxT loc =
      elem.x * IdxT(strides[ndim - 1]) + elem.y * IdxT(strides[ndim - 2]);
  for (int d = ndim - 3; d >= 0; --d) {
    loc += (elem.z % shape[d]) * IdxT(strides[d]);
    elem.z /= shape[d];
  }
  return loc;
}
template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc_1(uint elem, constant const int64_t& stride) {
  return elem * IdxT(stride);
}
template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc_2(uint2 elem, constant const int64_t strides[2]) {
  return elem.x * IdxT(strides[1]) + elem.y * IdxT(strides[0]);
}
template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc_3(uint3 elem, constant const int64_t strides[3]) {
  return elem.x * IdxT(strides[2]) + elem.y * IdxT(strides[1]) +
      elem.z * IdxT(strides[0]);
}
template <typename IdxT = int64_t>
METAL_FUNC vec<IdxT, 2> elem_to_loc_2_nd(
    uint3 elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    int ndim) {
  vec<IdxT, 2> loc = {
      IdxT(
          elem.x * IdxT(a_strides[ndim - 1]) +
          IdxT(elem.y) * IdxT(a_strides[ndim - 2])),
      IdxT(
          elem.x * IdxT(b_strides[ndim - 1]) +
          elem.y * IdxT(b_strides[ndim - 2]))};
  for (int d = ndim - 3; d >= 0; --d) {
    uint l = elem.z % shape[d];
    loc.x += l * IdxT(a_strides[d]);
    loc.y += l * IdxT(b_strides[d]);
    elem.z /= shape[d];
  }
  return loc;
}
template <typename IdxT = int64_t>
METAL_FUNC vec<IdxT, 3> elem_to_loc_3_nd(
    uint3 elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    constant const int64_t* c_strides,
    int ndim) {
  vec<IdxT, 3> loc = {
      IdxT(elem.x * IdxT(a_strides[ndim - 1])) +
          IdxT(elem.y * IdxT(a_strides[ndim - 2])),
      IdxT(elem.x * IdxT(b_strides[ndim - 1])) +
          IdxT(elem.y * IdxT(b_strides[ndim - 2])),
      IdxT(elem.x * IdxT(c_strides[ndim - 1])) +
          IdxT(elem.y * IdxT(c_strides[ndim - 2]))};
  for (int d = ndim - 3; d >= 0; --d) {
    uint l = elem.z % shape[d];
    loc.x += l * IdxT(a_strides[d]);
    loc.y += l * IdxT(b_strides[d]);
    loc.z += l * IdxT(c_strides[d]);
    elem.z /= shape[d];
  }
  return loc;
}
template <int DIM, typename OffsetT = size_t, bool General = true>
struct LoopedElemToLoc {
  int dim;
  LoopedElemToLoc<DIM - 1, OffsetT, General> inner_looper;
  OffsetT offset{0};
  int index{0};
  LoopedElemToLoc(int dim) thread : dim(dim), inner_looper(dim - 1) {}
  void next(const constant int* shape, const constant int64_t* strides) thread {
    if (dim == 0) {
      return;
    }
    index++;
    offset += OffsetT(strides[dim - 1]);
    if (index >= shape[dim - 1]) {
      index = 0;
      inner_looper.next(shape, strides);
      offset = inner_looper.offset;
    }
  }
  void next(int n, const constant int* shape, const constant int64_t* strides)
      thread {
    if (dim == 0) {
      return;
    }
    index += n;
    offset += n * OffsetT(strides[dim - 1]);
    if (index >= shape[dim - 1]) {
      int extra = index - shape[dim - 1];
      if (extra >= shape[dim - 1]) {
        inner_looper.next(1 + extra / shape[dim - 1], shape, strides);
        extra = extra % shape[dim - 1];
      } else {
        inner_looper.next(shape, strides);
      }
      index = 0;
      offset = inner_looper.offset;
      if (extra > 0) {
        next(extra, shape, strides);
      }
    }
  }
  OffsetT location() thread {
    return offset;
  }
};
template <typename OffsetT>
struct LoopedElemToLoc<1, OffsetT, true> {
  int dim;
  OffsetT offset{0};
  uint index{0};
  LoopedElemToLoc(int dim) thread : dim(dim) {}
  void next(const constant int* shape, const constant int64_t* strides) thread {
    index++;
    if (dim > 1) {
      offset = elem_to_loc<OffsetT>(index, shape, strides, dim);
    } else {
      offset += OffsetT(strides[0]);
    }
  }
  void next(int n, const constant int* shape, const constant int64_t* strides)
      thread {
    index += n;
    if (dim > 1) {
      offset = elem_to_loc<OffsetT>(index, shape, strides, dim);
    } else {
      offset = index * OffsetT(strides[0]);
    }
  }
  OffsetT location() thread {
    return offset;
  }
};
template <typename OffsetT>
struct LoopedElemToLoc<1, OffsetT, false> {
  OffsetT offset{0};
  LoopedElemToLoc(int) thread {}
  void next(const constant int*, const constant int64_t* strides) thread {
    offset += OffsetT(strides[0]);
  }
  void next(int n, const constant int*, const constant int64_t* strides)
      thread {
    offset += n * OffsetT(strides[0]);
  }
  OffsetT location() thread {
    return offset;
  }
};
template <typename T, typename U>
inline T ceildiv(T N, U M) {
  return (N + M - 1) / M;
}
inline float log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == Limits<float>::max) {
    return Limits<float>::max;
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return x * (metal::log(xp1) / (xp1 - 1.0f));
}
inline bfloat16_t log1p(bfloat16_t x) {
  float xp1 = 1.0f + static_cast<float>(x);
  if (xp1 == Limits<float>::max) {
    return Limits<bfloat16_t>::max;
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return bfloat16_t(x * (metal::log(xp1) / (xp1 - 1.0f)));
}
inline complex64_t log1p(complex64_t in) {
  float x = in.real;
  float y = in.imag;
  float zabs = metal::precise::sqrt(x * x + y * y);
  float theta = metal::atan2(y, x + 1);
  if (zabs < 0.5f) {
    float r = x * (2 + x) + y * y;
    if (r == 0) {
      return {x, theta};
    }
    return {0.5f * log1p(r), theta};
  } else {
    auto z0 = metal::sqrt((x + 1) * (x + 1) + y * y);
    return {metal::log(z0), theta};
  }
}
inline float hypot(float x, float y) {
  if (metal::isinf(x) || metal::isinf(y)) {
    return metal::numeric_limits<float>::infinity();
  }
  if (metal::isnan(x) || metal::isnan(y)) {
    return metal::numeric_limits<float>::quiet_NaN();
  }
  float a = metal::fmax(metal::fabs(x), metal::fabs(y));
  float b = metal::fmin(metal::fabs(x), metal::fabs(y));
  if (a == 0.0f) {
    return 0.0f;
  }
  float r = (b / a) * (b / a);
  float sqrt_1_plus_r = metal::precise::sqrt(1.0f + r);
  float h1 = metal::sqrt(2.0f) * a;
  float h2 = a + a * r / 2.0f;
  float h3 = a * sqrt_1_plus_r;
  bool is_h1 = (a == b);
  bool is_h2 = ((sqrt_1_plus_r == 1.0f) && (r > 0.0f));
  return metal::select(metal::select(h3, h2, is_h2), h1, is_h1);
}
inline uint64_t simd_shuffle_down(uint64_t data, uint16_t delta) {
  return as_type<uint64_t>(
      metal::simd_shuffle_down(as_type<uint2>(data), delta));
}
inline int64_t simd_shuffle_down(int64_t data, uint16_t delta) {
  return as_type<int64_t>(
      metal::simd_shuffle_down(as_type<uint2>(data), delta));
}
inline bool simd_shuffle_down(bool data, uint16_t delta) {
  return simd_shuffle_down(static_cast<uint32_t>(data), delta);
}
inline complex64_t simd_shuffle_down(complex64_t data, uint16_t delta) {
  return complex64_t(
      simd_shuffle_down(data.real, delta), simd_shuffle_down(data.imag, delta));
}
inline uint64_t simd_shuffle_up(uint64_t data, uint16_t delta) {
  return as_type<uint64_t>(metal::simd_shuffle_up(as_type<uint2>(data), delta));
}
inline int64_t simd_shuffle_up(int64_t data, uint16_t delta) {
  return as_type<int64_t>(metal::simd_shuffle_up(as_type<uint2>(data), delta));
}
inline bool simd_shuffle_up(bool data, uint16_t delta) {
  return simd_shuffle_up(static_cast<uint32_t>(data), delta);
}
inline complex64_t simd_shuffle_up(complex64_t data, uint16_t delta) {
  return complex64_t(
      simd_shuffle_up(data.real, delta), simd_shuffle_up(data.imag, delta));
}
inline uint64_t
simd_shuffle_and_fill_up(uint64_t data, uint64_t filling, uint16_t delta) {
  return as_type<uint64_t>(metal::simd_shuffle_and_fill_up(
      as_type<uint2>(data), as_type<uint2>(filling), delta));
}
inline int64_t
simd_shuffle_and_fill_up(int64_t data, int64_t filling, uint16_t delta) {
  return as_type<int64_t>(metal::simd_shuffle_and_fill_up(
      as_type<uint2>(data), as_type<uint2>(filling), delta));
}
inline bool simd_shuffle_and_fill_up(bool data, bool filling, uint16_t delta) {
  return simd_shuffle_and_fill_up(
      static_cast<uint32_t>(data), static_cast<uint32_t>(filling), delta);
}
inline complex64_t simd_shuffle_and_fill_up(
    complex64_t data,
    complex64_t filling,
    uint16_t delta) {
  return complex64_t(
      simd_shuffle_and_fill_up(data.real, filling.real, delta),
      simd_shuffle_and_fill_up(data.imag, filling.imag, delta));
}
inline uint64_t simd_shuffle(uint64_t data, uint16_t lane) {
  return as_type<uint64_t>(metal::simd_shuffle(as_type<uint2>(data), lane));
}
inline int64_t simd_shuffle(int64_t data, uint16_t lane) {
  return as_type<int64_t>(metal::simd_shuffle(as_type<uint2>(data), lane));
}
inline bool simd_shuffle(bool data, uint16_t lane) {
  return simd_shuffle(static_cast<uint32_t>(data), lane);
}
inline complex64_t simd_shuffle(complex64_t data, uint16_t lane) {
  return complex64_t(
      simd_shuffle(data.real, lane), simd_shuffle(data.imag, lane));
}
template <bool condition, typename T, typename U>
struct ConditionalType {
  using type = U;
};
template <typename T, typename U>
struct ConditionalType<true, T, U> {
  using type = T;
};
template <typename U, typename T>
inline U cast_to(T val) {
  return static_cast<U>(val);
}
template <>
inline bool cast_to<bool, float>(float val) {
  return (as_type<uint32_t>(val) & 0x7FFFFFFF) != 0;
}
template <>
inline bool cast_to<bool, bfloat16_t>(bfloat16_t val) {
  return (as_type<uint16_t>(val) & 0x7FFF) != 0;
}
template <>
inline bool cast_to<bool, complex64_t>(complex64_t val) {
  return cast_to<bool, float>(val.real) || cast_to<bool, float>(val.imag);
}
template <int BM>
METAL_FUNC bool schedule_row_tile(
    const device int32_t* offsets,
    const int num_groups,
    const int M,
    const int tile,
    const uint simd_lane_id,
    thread int& row,
    thread int& group,
    thread short& rows) {
  int tiles_before = 0;
  for (int e = 0; e < num_groups; e += 32) {
    const int g = e + simd_lane_id;
    int start = M;
    int end = M;
    if (g < num_groups) {
      start = offsets[g];
      end = g + 1 < num_groups ? offsets[g + 1] : M;
    }
    const int n = (end - start + BM - 1) / BM;
    const int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    const ushort owner_lane = ushort(simd_sum(int(tiles_through <= tile)));
    if (owner_lane < 32) {
      group = e + owner_lane;
      row = simd_shuffle(start, owner_lane) +
          (tile - simd_shuffle(tiles_through - n, owner_lane)) * BM;
      rows = short(min(BM, simd_shuffle(end, owner_lane) - row));
      return true;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
  }
  return false;
}
'''
_MLX_ATTN = r'''
#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")
namespace mlx {
namespace steel {
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short alignment = 1,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct BlockLoader {
  STEEL_CONST short n_rows = (BROWS + TROWS - 1) / TROWS;
  STEEL_CONST short vec_size = n_reads;
  const int src_ld;
  const int tile_stride;
  const short thread_idx;
  const short bi;
  const short bj;
  threadgroup T* dst;
  const device T* src;
  struct alignas(alignment * sizeof(T)) ReadVector {
    uint8_t v[sizeof(T) * vec_size];
  };
  METAL_FUNC BlockLoader(
      const device T* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? BCOLS : BROWS* src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size*(thread_idx % TCOLS)),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * src_ld + bj) {}
  template <typename UnaryOp>
  METAL_FUNC void apply_inplace_op(thread const UnaryOp& op) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = op.apply(dst[i * dst_ld + j]);
      }
    }
  }
  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      *((threadgroup ReadVector*)(&dst[i * dst_ld])) =
          *((const device ReadVector*)(&src[i * src_ld]));
    }
  }
  METAL_FUNC void load_safe(short2 src_tile_dim) const thread {
    src_tile_dim = src_tile_dim - short2(bj, bi);
    if (src_tile_dim.x <= 0 || src_tile_dim.y <= 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BROWS; i += TROWS) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
          dst[i * dst_ld + j] = T(0);
        }
      }
      return;
    }
    bool tmp_idx[vec_size];
    T tmp_val[vec_size];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_idx[j] = (i < src_tile_dim.y) && (j < src_tile_dim.x);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = src[(tmp_idx[j] ? i * src_ld + j : 0)];
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = tmp_idx[j] ? tmp_val[j] : T(0);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = tmp_val[j];
      }
    }
  }
  METAL_FUNC void next() thread {
    src += tile_stride;
  }
};
template <int R, int C>
struct CShape {
  STEEL_CONST int kRows = R;
  STEEL_CONST int kCols = C;
};
template <
    typename T,
    short BROWS,
    short BCOLS,
    short kDstStrRow,
    short kDstStrCol,
    short reduction_dim,
    short tgp_size,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct BlockLoaderT {
  STEEL_CONST short n_rows = (BROWS + TROWS - 1) / TROWS;
  STEEL_CONST short vec_size = n_reads;
  const int src_ld;
  const int tile_stride;
  const short thread_idx;
  const short bi;
  const short bj;
  threadgroup T* dst;
  const device T* src;
  METAL_FUNC BlockLoaderT(
      const device T* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? BCOLS : BROWS* src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size*(thread_idx % TCOLS)),
        dst(dst_ + bi * kDstStrRow + bj * kDstStrCol),
        src(src_ + bi * src_ld + bj) {}
  template <typename UnaryOp>
  METAL_FUNC void apply_inplace_op(thread const UnaryOp& op) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * kDstStrRow + j * kDstStrCol] =
            op.apply(dst[i * kDstStrRow + j * kDstStrCol]);
      }
    }
  }
  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * kDstStrRow + j * kDstStrCol] = src[i * src_ld + j];
      }
    }
  }
  METAL_FUNC void load_safe(short2 src_tile_dim) const thread {
    src_tile_dim = src_tile_dim - short2(bj, bi);
    if (src_tile_dim.x <= 0 || src_tile_dim.y <= 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BROWS; i += TROWS) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
          dst[i * kDstStrRow + j * kDstStrCol] = T(0);
        }
      }
      return;
    }
    bool tmp_idx[vec_size];
    T tmp_val[vec_size];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_idx[j] = (i < src_tile_dim.y) && (j < src_tile_dim.x);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = src[(tmp_idx[j] ? i * src_ld + j : 0)];
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = tmp_idx[j] ? tmp_val[j] : T(0);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * kDstStrRow + j * kDstStrCol] = tmp_val[j];
      }
    }
  }
  METAL_FUNC void next() thread {
    src += tile_stride;
  }
};
}
}
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include <metal_stdlib>
METAL_FUNC ulong2 elem_to_loc_broadcast(
    uint elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    int ndim) {
  ulong loc_a{0};
  ulong loc_b{0};
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    int pos_in_dim = (elem % shape[i]);
    elem /= shape[i];
    loc_a += pos_in_dim * a_strides[i];
    loc_b += pos_in_dim * b_strides[i];
  }
  return ulong2(loc_a, loc_b);
}
METAL_FUNC ulong3 elem_to_loc_broadcast(
    uint elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    constant const int64_t* c_strides,
    int ndim) {
  ulong loc_a{0};
  ulong loc_b{0};
  ulong loc_c{0};
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    int pos_in_dim = (elem % shape[i]);
    elem /= shape[i];
    loc_a += pos_in_dim * a_strides[i];
    loc_b += pos_in_dim * b_strides[i];
    loc_c += pos_in_dim * c_strides[i];
  }
  return ulong3(loc_a, loc_b, loc_c);
}
namespace mlx {
namespace steel {
template <typename OutT, typename InT>
struct TransformNone {
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }
  static METAL_FUNC OutT apply(InT x, OutT) {
    return static_cast<OutT>(x);
  }
};
template <typename OutT, typename InT>
struct TransformAdd {
  TransformAdd(const float, const float) thread {}
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }
  static METAL_FUNC OutT apply(InT x, OutT c) {
    return static_cast<OutT>(x) + c;
  }
};
template <typename OutT, typename InT>
struct TransformAxpby {
  const float alpha;
  const float beta;
  TransformAxpby(const float alpha_, const float beta_) thread : alpha(alpha_),
                                                                 beta(beta_) {}
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }
  METAL_FUNC OutT apply(InT x, OutT c) const thread {
    return static_cast<OutT>(x * alpha + (beta * c));
  }
};
template <typename T>
struct AccumHelper {
  typedef float accum_type;
};
struct BlockSwizzle {
  static METAL_FUNC int2
  swizzle(uint3 tid [[threadgroup_position_in_grid]], const int swizzle_log) {
    const int tid_x = (tid.x) >> swizzle_log;
    const int tid_y =
        ((tid.y) << swizzle_log) + ((tid.x) & ((1 << swizzle_log) - 1));
    return int2(tid_x, tid_y);
  }
};
}
}
#include <metal_stdlib>
#include <metal_stdlib>
#pragma METAL internals : enable
namespace metal {
template <typename T>
struct is_empty : metal::bool_constant<__is_empty(T)> {};
#ifdef __cpp_variable_templates
template <typename T>
constexpr constant bool is_empty_v = is_empty<T>::value;
#endif
template <typename... Ts>
struct make_void {
  typedef void type;
};
template <typename... Ts>
using void_t = typename make_void<Ts...>::type;
template <class T>
struct is_static : metal::bool_constant<is_empty<remove_cv_t<T>>::value> {};
template <typename T>
struct pointer_element {};
template <typename T>
struct pointer_element<thread T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<device T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<constant T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<threadgroup T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;
}
#pragma METAL internals : disable
#pragma METAL internals : enable
namespace mlx {
namespace steel {
template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;
  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};
template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;
template <class T>
struct is_integral : bool_constant<metal::is_integral<T>::value> {};
template <class T, T v>
struct is_integral<integral_constant<T, v>>
    : bool_constant<metal::is_integral<T>::value> {};
template <typename T>
constexpr constant bool is_integral_v = is_integral<T>::value;
template <int val>
using Int = integral_constant<int, val>;
#define integral_const_binop(__op__, __operator__)                            \
  template <typename T, T tv, typename U, U uv>                               \
  METAL_FUNC constexpr auto __operator__(                                     \
      integral_constant<T, tv>, integral_constant<U, uv>) {                   \
    return integral_constant<const decltype(tv __op__ uv), (tv __op__ uv)>{}; \
  }
integral_const_binop(+, operator+);
integral_const_binop(-, operator-);
integral_const_binop(*, operator*);
integral_const_binop(/, operator/);
integral_const_binop(==, operator==);
integral_const_binop(!=, operator!=);
integral_const_binop(<, operator<);
integral_const_binop(>, operator>);
integral_const_binop(<=, operator<=);
integral_const_binop(>=, operator>=);
integral_const_binop(&&, operator&&);
integral_const_binop(||, operator||);
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(true_type, T) {
  return true_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(T, true_type) {
  return true_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(false_type, T) {
  return false_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(T, false_type) {
  return false_type{};
}
template <typename F>
void dispatch_bool(bool v, F f) {
  if (v) {
    f(true_type{});
  } else {
    f(false_type{});
  }
}
template <int start, int stop, int step, typename F>
constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}
#undef integral_const_binop
template <typename T>
METAL_FUNC constexpr T sum(T x) {
  return x;
}
template <typename T, typename... Us>
METAL_FUNC constexpr auto sum(T x, Us... us) {
  return x + sum(us...);
}
}
}
#pragma METAL internals : disable
using namespace metal;
namespace mlx {
namespace steel {
template <typename RInt, typename CInt>
struct Shape2D {
  RInt r;
  CInt c;
  Shape2D(RInt r_, CInt c_) thread : r(r_), c(c_) {}
};
template <typename Shape, typename Layout>
struct Layout2D {
  Shape shape;
  Layout layout;
};
template <typename T, int kFragRows_, int kFragCols_>
struct BaseMMAFrag {
  static_assert(
      kFragRows_ == 8,
      "Only 8 x 8 fragment matrices are currently supported");
  static_assert(
      kFragCols_ == 8,
      "Only 8 x 8 fragment matrices are currently supported");
};
template <typename T>
struct BaseMMAFrag<T, 8, 8> {
  STEEL_CONST int kFragRows = 8;
  STEEL_CONST int kFragCols = 8;
  STEEL_CONST int kElemsPerFrag = (kFragRows * kFragCols) / 32;
  STEEL_CONST int kElemRows = 1;
  STEEL_CONST int kElemCols = 2;
  static_assert(
      kElemRows * kElemCols == kElemsPerFrag,
      "MMAFrag shape is not consistent with MMAFrag size");
  typedef metal::simdgroup_matrix<T, kFragRows, kFragCols> mat_type;
  typedef metal::vec<T, kElemsPerFrag> frag_type;
  typedef metal::vec<T, kElemRows> row_frag_type;
  typedef metal::vec<T, kElemCols> col_frag_type;
  template <typename U>
  using dtype_mat_t = typename metal::simdgroup_matrix<U, kFragRows, kFragCols>;
  template <typename U>
  using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;
  METAL_FUNC static constexpr short2 get_coord(
      ushort simd_lane_id [[thread_index_in_simdgroup]]) {
    const short qid = simd_lane_id / 4;
    const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
    const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
    return short2{fn, fm};
  }
  template <typename SrcPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  load(thread frag_type& dst, SrcPtrType src, StrX str_x, StrY str_y) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * kElemCols + j] = static_cast<T>(src[i * str_x + j * str_y]);
      }
    }
  }
  template <
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void load_safe(
      thread frag_type& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    src += off_x * str_x + off_y * str_y;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[i * kElemCols + j] = static_cast<T>(src[0]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
        src += str_y;
      }
      src -= kElemCols * str_y;
      src += str_x;
    }
  }
  template <typename DstPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  store(const thread frag_type& src, DstPtrType dst, StrX str_x, StrY str_y) {
    using U = pointer_element_t<DstPtrType>;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * str_x + j * str_y] = static_cast<U>(src[i * kElemCols + j]);
      }
    }
  }
  template <
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void store_safe(
      const thread frag_type& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    using U = pointer_element_t<DstPtrType>;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[(off_x + i) * str_x + (off_y + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }
  template <typename Atype, typename Btype, typename Ctype>
  METAL_FUNC static constexpr void mma(
      thread frag_type& D,
      thread dtype_frag_t<Atype>& A,
      thread dtype_frag_t<Btype>& B,
      thread dtype_frag_t<Ctype>& C) {
    mat_type D_mat;
    dtype_mat_t<Atype> A_mat;
    dtype_mat_t<Btype> B_mat;
    dtype_mat_t<Ctype> C_mat;
    reinterpret_cast<thread dtype_frag_t<Atype>&>(A_mat.thread_elements()) = A;
    reinterpret_cast<thread dtype_frag_t<Btype>&>(B_mat.thread_elements()) = B;
    reinterpret_cast<thread dtype_frag_t<Ctype>&>(C_mat.thread_elements()) = C;
    mma(D_mat, A_mat, B_mat, C_mat);
    D = reinterpret_cast<thread frag_type&>(D_mat.thread_elements());
  }
  template <typename Atype, typename Btype, typename Ctype>
  METAL_FUNC static constexpr void mma(
      thread mat_type& D,
      thread dtype_mat_t<Atype>& A,
      thread dtype_mat_t<Btype>& B,
      thread dtype_mat_t<Ctype>& C) {
    simdgroup_multiply_accumulate(D, A, B, C);
  }
  template <typename Op>
  METAL_FUNC static constexpr void row_reduce(
      thread const frag_type& inp_vals,
      thread T* reduced_vals) {
    T thr_reduce = Op::apply(inp_vals.x, inp_vals.y);
    T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
    qgr_reduce = Op::apply(thr_reduce, qgr_reduce);
    T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
    sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);
    reduced_vals[0] = Op::apply(reduced_vals[0], sgr_reduce);
  }
  template <typename Op>
  METAL_FUNC static constexpr void row_bin_op(
      thread frag_type& inp_vals,
      thread T* row_vals) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        inp_vals[i * kElemCols + j] =
            Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
      }
    }
  }
};
template <
    typename T,
    int kTileRows_,
    int kTileCols_,
    class MMAFrag_ = BaseMMAFrag<T, 8, 8>>
struct MMATile {
  using MMAFrag_t = MMAFrag_;
  using elem_type = T;
  STEEL_CONST int kFragRows = MMAFrag_t::kFragRows;
  STEEL_CONST int kFragCols = MMAFrag_t::kFragCols;
  STEEL_CONST int kElemsPerFrag = MMAFrag_t::kElemsPerFrag;
  STEEL_CONST int kTileRows = kTileRows_;
  STEEL_CONST int kTileCols = kTileCols_;
  STEEL_CONST int kRows = kTileRows * kFragRows;
  STEEL_CONST int kCols = kTileCols * kFragCols;
  STEEL_CONST int kNumFrags = kTileRows * kTileCols;
  STEEL_CONST int kElemsPerTile = kNumFrags * kElemsPerFrag;
  STEEL_CONST int kRowsPerThread = kTileRows * MMAFrag_t::kElemRows;
  STEEL_CONST int kColsPerThread = kTileCols * MMAFrag_t::kElemCols;
  typedef typename MMAFrag_t::mat_type mat_type;
  typedef typename MMAFrag_t::frag_type frag_type;
  frag_type val_frags[kNumFrags];
  METAL_FUNC MMATile() thread {}
  METAL_FUNC constexpr void clear() thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }
  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
      thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC mat_type mat_at(const short i, const short j) thread {
    mat_type val_mat;
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < kElemsPerFrag; ++ii) {
      val_mat.thread_elements()[ii] = frag_at(i, j)[ii];
    }
    return val_mat;
  }
  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }
  METAL_FUNC const thread elem_type* elems() const thread {
    return reinterpret_cast<const thread elem_type*>(val_frags);
  }
  template <typename Op>
  METAL_FUNC void row_reduce(thread T vals[kRowsPerThread]) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::template row_reduce<Op>(
            frag_at(i, j), &vals[i * MMAFrag_t::kElemRows]);
      }
    }
  }
  template <typename Op>
  METAL_FUNC void row_bin_op(thread T vals[kRowsPerThread]) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::template row_bin_op<Op>(
            frag_at(i, j), &vals[i * MMAFrag_t::kElemRows]);
      }
    }
  }
  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(
                src[(i * kFragRows) * w_x * str_x +
                    (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }
  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void store(threadgroup U* dst) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(
                dst[(i * kFragRows) * w_x * str_x +
                    (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(src[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(dst[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void load_safe(
      const device U* src,
      const int ld,
      const short2 src_tile_dims) thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load_safe(
            frag_at(i, j),
            src,
            ld,
            Int<1>{},
            src_tile_dims.y,
            src_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void store_safe(
      device U* dst,
      const int ld,
      const short2 dst_tile_dims) const thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store_safe(
            frag_at(i, j),
            dst,
            ld,
            Int<1>{},
            dst_tile_dims.y,
            dst_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
};
template <
    typename Dtype,
    typename Atype,
    typename Btype,
    typename Ctype,
    int M,
    int N,
    int K,
    class MMAFragD,
    class MMAFragA,
    class MMAFragB,
    class MMAFragC>
METAL_FUNC void tile_matmad(
    thread MMATile<Dtype, M, N, MMAFragD>& D,
    thread MMATile<Atype, M, K, MMAFragA>& A,
    thread MMATile<Btype, K, N, MMAFragB>& B,
    thread MMATile<Ctype, M, N, MMAFragC>& C) {
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < M; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < N; ++n) {
      short m_serp = m;
      short n_serp = (m % 2) ? (N - 1 - n) : n;
      STEEL_PRAGMA_UNROLL
      for (short k = 0; k < K; ++k) {
        MMAFragD::mma(
            D.frag_at(m_serp, n_serp),
            A.frag_at(m_serp, k),
            B.frag_at(k, n_serp),
            C.frag_at(m_serp, n_serp));
      }
    }
  }
}
template <
    typename T,
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    short lda_tgp,
    short ldb_tgp,
    typename AccumType = float,
    typename Epilogue = TransformNone<U, AccumType>>
struct BlockMMA {
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  STEEL_CONST short TM_stride = kFragSize * WM;
  STEEL_CONST short TN_stride = kFragSize * WN;
  STEEL_CONST short TM = BM / TM_stride;
  STEEL_CONST short TN = BN / TN_stride;
  STEEL_CONST short A_str_m = transpose_a ? 1 : lda_tgp;
  STEEL_CONST short A_str_k = transpose_a ? lda_tgp : 1;
  STEEL_CONST short B_str_k = transpose_b ? 1 : ldb_tgp;
  STEEL_CONST short B_str_n = transpose_b ? ldb_tgp : 1;
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;
  MMATile<AccumType, TM, 1, MMAFrag_acc_t> Atile;
  MMATile<AccumType, 1, TN, MMAFrag_acc_t> Btile;
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile;
  short sm;
  short sn;
  short As_offset;
  short Bs_offset;
  METAL_FUNC BlockMMA(
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread {
    short tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);
    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;
    As_offset = (tm + sm) * A_str_m + (sn)*A_str_k;
    Bs_offset = (sm)*B_str_k + (tn + sn) * B_str_n;
    sm += tm;
    sn += tn;
  }
  METAL_FUNC void mma(const threadgroup T* As, const threadgroup T* Bs) thread {
    As += As_offset;
    Bs += Bs_offset;
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);
      Atile.template load<T, WM, 1, A_str_m, A_str_k>(As);
      simdgroup_barrier(mem_flags::mem_none);
      Btile.template load<T, 1, WN, B_str_k, B_str_n>(Bs);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Ctile, Atile, Btile, Ctile);
      As += tile_stride_a;
      Bs += tile_stride_b;
    }
  }
  METAL_FUNC void store_result(device U* D, const int ldd) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }
    D += sm * ldd + sn;
    Ctile.template store<U, WM, WN>(D, ldd);
  }
  METAL_FUNC void
  store_result_safe(device U* D, const int ldd, short2 dst_tile_dims) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    Ctile.template store_safe<U, WM, WN>(D, ldd, dst_tile_dims);
  }
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = epilogue_op.apply(Ctile.elems()[i]);
    }
  }
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue(
      const device U* C,
      const int ldc,
      const int fdc,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (sm)*ldc + (sn)*fdc;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile)::kElemsPerFrag; k++) {
          accum[k] = epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
        }
      }
    }
  }
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue_safe(
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (sm)*ldc + (sn)*fdc;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
        U c_elems[kelems] = {0};
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          if ((j * TN_stride + k) < dst_tile_dims.x) {
            c_elems[k] = C[offset_c + k * fdc];
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          accum[k] = epilogue_op.apply(accum[k], c_elems[k]);
        }
      }
    }
  }
  METAL_FUNC void store_result(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      thread const Epilogue& epilogue_op) const thread {
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread const auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        int offset_d = (i * TM_stride) * ldd + (j * TN_stride);
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          D[offset_d + k] = epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
        }
      }
    }
  }
  METAL_FUNC void store_result_safe(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const Epilogue& epilogue_op) const thread {
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < TN; j++) {
          thread const auto& accum = Ctile.frag_at(i, j);
          int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
          int offset_d = (i * TM_stride) * ldd + (j * TN_stride);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < kelems; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[offset_d + k] =
                  epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
            }
          }
        }
      }
    }
  }
};
}
}
namespace mlx {
namespace steel {
struct AttnParams {
  int B;
  int H;
  int D;
  int qL;
  int kL;
  int gqa_factor;
  float scale;
  int NQ;
  int NK;
  int NQ_aligned;
  int NK_aligned;
  int qL_rem;
  int kL_rem;
  int qL_off;
  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t O_strides[3];
};
struct AttnMaskParams {
  int64_t M_strides[3];
};
}
}
namespace mlx {
namespace steel {
struct GEMMParams {
  const int M;
  const int N;
  const int K;
  const int lda;
  const int ldb;
  const int ldd;
  const int tiles_n;
  const int tiles_m;
  const int64_t batch_stride_a;
  const int64_t batch_stride_b;
  const int64_t batch_stride_d;
  const int swizzle_log;
  const int gemm_k_iterations_aligned;
  const int batch_ndim;
};
struct GEMMSpiltKParams {
  const int M;
  const int N;
  const int K;
  const int lda;
  const int ldb;
  const int ldc;
  const int tiles_n;
  const int tiles_m;
  const int split_k_partitions;
  const int split_k_partition_stride;
  const int split_k_partition_size;
  const int swizzle_log;
  const int gemm_k_iterations_aligned;
};
struct GEMMAddMMParams {
  const int ldc;
  const int fdc;
  const int64_t batch_stride_c;
  const float alpha;
  const float beta;
};
}
}
using namespace metal;
namespace mlx {
namespace steel {
template <bool M_aligned, bool N_aligned, bool K_aligned>
struct LoopAlignment {};
template <
    typename T,
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    bool MN_aligned,
    bool K_aligned,
    typename AccumType = typename AccumHelper<T>::accum_type,
    typename Epilogue = TransformNone<U, AccumType>>
struct GEMMKernel {
  STEEL_CONST short tgp_padding_a = 16 / sizeof(T);
  STEEL_CONST short tgp_padding_b = 16 / sizeof(T);
  STEEL_CONST short tgp_mem_size_a =
      transpose_a ? BK * (BM + tgp_padding_a) : BM * (BK + tgp_padding_a);
  STEEL_CONST short tgp_mem_size_b =
      transpose_b ? BN * (BK + tgp_padding_b) : BK * (BN + tgp_padding_b);
  STEEL_CONST short tgp_mem_size = tgp_mem_size_a + tgp_mem_size_b;
  STEEL_CONST short tgp_size = WM * WN * 32;
  using loader_a_t = BlockLoader<
      T,
      transpose_a ? BK : BM,
      transpose_a ? BM : BK,
      transpose_a ? BM + tgp_padding_a : BK + tgp_padding_a,
      !transpose_a,
      tgp_size>;
  using loader_b_t = BlockLoader<
      T,
      transpose_b ? BN : BK,
      transpose_b ? BK : BN,
      transpose_b ? BK + tgp_padding_b : BN + tgp_padding_b,
      transpose_b,
      tgp_size>;
  using mma_t = BlockMMA<
      T,
      U,
      BM,
      BN,
      BK,
      WM,
      WN,
      transpose_a,
      transpose_b,
      transpose_a ? BM + tgp_padding_a : BK + tgp_padding_a,
      transpose_b ? BK + tgp_padding_b : BN + tgp_padding_b,
      AccumType,
      Epilogue>;
  template <bool M_aligned, bool N_aligned, bool K_aligned_>
  static METAL_FUNC void gemm_loop(
      threadgroup T* As [[threadgroup(0)]],
      threadgroup T* Bs [[threadgroup(1)]],
      const int gemm_k_iterations,
      thread loader_a_t& loader_a,
      thread loader_b_t& loader_b,
      thread mma_t& mma_op,
      thread const short& tgp_bm,
      thread const short& tgp_bn,
      thread const short& lbk,
      LoopAlignment<M_aligned, N_aligned, K_aligned_> l = {}) {
    (void)l;
    short2 tile_dims_A = transpose_a ? short2(tgp_bm, BK) : short2(BK, tgp_bm);
    short2 tile_dims_B = transpose_b ? short2(BK, tgp_bn) : short2(tgp_bn, BK);
    for (int k = 0; k < gemm_k_iterations; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (M_aligned) {
        loader_a.load_unsafe();
      } else {
        loader_a.load_safe(tile_dims_A);
      }
      if (N_aligned) {
        loader_b.load_unsafe();
      } else {
        loader_b.load_safe(tile_dims_B);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    if (!K_aligned_) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      short2 tile_dims_A_last =
          transpose_a ? short2(tgp_bm, lbk) : short2(lbk, tgp_bm);
      short2 tile_dims_B_last =
          transpose_b ? short2(lbk, tgp_bn) : short2(tgp_bn, lbk);
      loader_a.load_safe(tile_dims_A_last);
      loader_b.load_safe(tile_dims_B_last);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
    }
  }
  static METAL_FUNC void run(
      const device T* A [[buffer(0)]],
      const device T* B [[buffer(1)]],
      device U* D [[buffer(2)]],
      const constant GEMMParams* params [[buffer(3)]],
      threadgroup T* As [[threadgroup(0)]],
      threadgroup T* Bs [[threadgroup(1)]],
      uint simd_lane_id [[thread_index_in_simdgroup]],
      uint simd_group_id [[simdgroup_index_in_threadgroup]],
      uint3 tid [[threadgroup_position_in_grid]],
      uint3 lid [[thread_position_in_threadgroup]]) {
    (void)lid;
    const int tid_y = ((tid.y) << params->swizzle_log) +
        ((tid.x) & ((1 << params->swizzle_log) - 1));
    const int tid_x = (tid.x) >> params->swizzle_log;
    if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
      return;
    }
    threadgroup_barrier(mem_flags::mem_none);
    const int c_row = tid_y * BM;
    const int c_col = tid_x * BN;
    const size_t c_row_long = size_t(c_row);
    const size_t c_col_long = size_t(c_col);
    A += transpose_a ? c_row_long : c_row_long * params->lda;
    B += transpose_b ? c_col_long * params->ldb : c_col_long;
    D += c_row_long * params->ldd + c_col_long;
    thread loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
    thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);
    thread mma_t mma_op(simd_group_id, simd_lane_id);
    int gemm_k_iterations = params->gemm_k_iterations_aligned;
    if (MN_aligned) {
      for (int k = 0; k < gemm_k_iterations; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_a.load_unsafe();
        loader_b.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(As, Bs);
        loader_a.next();
        loader_b.next();
      }
      threadgroup_barrier(mem_flags::mem_none);
      if (!K_aligned) {
        int lbk = params->K - params->gemm_k_iterations_aligned * BK;
        short2 tile_dims_A = transpose_a ? short2(BM, lbk) : short2(lbk, BM);
        short2 tile_dims_B = transpose_b ? short2(lbk, BN) : short2(BN, lbk);
        loader_a.load_safe(tile_dims_A);
        loader_b.load_safe(tile_dims_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(As, Bs);
      }
      mma_op.store_result(D, params->ldd);
      return;
    }
    else {
      short tgp_bm = min(BM, params->M - c_row);
      short tgp_bn = min(BN, params->N - c_col);
      short leftover_bk = params->K - params->gemm_k_iterations_aligned * BK;
      if (tgp_bm == BM && tgp_bn == BN) {
        gemm_loop<true, true, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result(D, params->ldd);
        return;
      } else if (tgp_bn == BN) {
        gemm_loop<false, true, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
        return;
      } else if (tgp_bm == BM) {
        gemm_loop<true, false, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
        return;
      } else {
        gemm_loop<false, false, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
        return;
      }
    }
  }
};
}
}
using namespace mlx::steel;
MLXA_PRELUDE
constant constexpr bool align_Q = true;
constant constexpr bool align_K = true;
constant constexpr bool has_mask = false;
constant constexpr bool do_causal = true;
constant constexpr bool has_sinks = false;
constant constexpr bool save_lse = true;
constant constexpr int window_size = 0;
constant bool has_window = window_size > 0;
METAL_FUNC bool window_masked(int r, int c) {
  return (do_causal && r < c) ||
      (has_window &&
       ((r - c) >= window_size || (!do_causal && (c - r) >= window_size)));
}
struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};
struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};
struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};
struct SubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x - y;
  }
};
struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};
struct DivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x / y;
  }
};
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int BV,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    device float* lse [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  (void)lid;
  const constant AttnParams* params = &MLXA_PARAMS;
  const constant AttnMaskParams* mask_params = nullptr; const device MaskType* mask = nullptr;
  const device T* sinks = nullptr;
  ulong3 tidl{tid.x, tid.y, tid.z};
  Q += tidl.z * params->Q_strides[0] +
      tidl.y * params->Q_strides[1] +
      tidl.x * BQ * params->Q_strides[2];
  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] +
      kv_head_idx * params->K_strides[1];
  V += tidl.z * params->V_strides[0] +
      kv_head_idx * params->V_strides[1];
  O += tidl.z * params->O_strides[0] +
      tidl.y * params->O_strides[1] +
      tidl.x * BQ * params->O_strides[2];
  if (save_lse) {
    lse += tidl.z * params->H * params->qL +
        tidl.y * params->qL +
        tidl.x * BQ;
  }
  if (has_mask) {
    mask += tidl.z * mask_params->M_strides[0] +
        tidl.y * mask_params->M_strides[1];
  }
  int kb_lim = params->NK;
  int kb_min_causal = params->NK;
  int kb_start = 0;
  int kb_win_lo = 0;
  int kb_win_hi = params->NK;
  const int q_max = (tid.x + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);
  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
    kb_min_causal = (q_min / BK);
  } else if (has_window) {
    int k_max = q_max + window_size - 1;
    kb_lim = (k_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
  }
  if (has_window) {
    int k_min = max(0, q_min - window_size + 1);
    kb_start = k_min / BK;
    K += kb_start * BK * params->K_strides[2];
    V += kb_start * BK * params->V_strides[2];
    auto common_k_min = max(0, q_max - window_size);
    auto common_k_max = q_min + window_size;
    kb_win_lo = (common_k_min + BK - 1) / BK;
    kb_win_hi = common_k_max / BK;
  }
  constexpr short padQ = 16 / sizeof(T);
  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);
  constexpr short LDQ_tgp = BD + padQ;
  constexpr short LDK_tgp = BK + padK;
  constexpr short LDV_tgp = BV + padV;
  constexpr short tgp_mem_0 = (BK + padK) * (BD);
  constexpr short tgp_mem_1 = BK * (BV + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;
  constexpr bool q_in_registers = (WN == 2) && (BK == 32 || sizeof(T) == 4);
  constexpr short q_tgp_mem_s = q_in_registers ? 1 : BQ * (BD + padQ);
  threadgroup T Q_smem[q_tgp_mem_s];
  threadgroup T KV_smem[tgp_mem_s];
  threadgroup T* Qs = Q_smem;
  threadgroup T* Ks = KV_smem;
  threadgroup T* Vs = KV_smem;
  using QBlockLoader = BlockLoaderT<
       T,
       BQ,
       BD,
       LDQ_tgp,
       1,
       1,
       WM * WN * 32>;
  using KBlockLoader = BlockLoaderT<
       T,
       BK,
       BD,
       1,
       LDK_tgp,
       0,
       WM * WN * 32>;
  using VBlockLoader = BlockLoaderT<
       T,
       BK,
       BV,
       LDV_tgp,
       1,
       0,
       WM * WN * 32>;
  QBlockLoader loader_q(
      Q, params->Q_strides[2], Qs, simd_group_id, simd_lane_id);
  KBlockLoader loader_k(
      K, params->K_strides[2], Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(
      V, params->V_strides[2], Vs, simd_group_id, simd_lane_id);
  const AccumType scale = params->scale * M_LOG2E_F;
  constexpr short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  using MMAInType = metal::conditional_t<WN == 2, T, AccumType>;
  using MMAFrag_in_t = BaseMMAFrag<MMAInType, kFragSize, kFragSize>;
  static_assert(WN == 1 || WN == 2, "WN must be 1 or 2");
  static_assert(
      BD % WN == 0 && BV % WN == 0,
      "The head dims must split evenly across WN");
  constexpr int kNWarps = WM;
  static_assert(
      BQ >= (kNWarps * kFragSize) && BQ % (kNWarps * kFragSize) == 0,
      "Each simdgroup must host atleast 1 simdgroup matrix along Q sequence.");
  constexpr int TQ = BQ / (kNWarps * kFragSize);
  constexpr int TK = BK / kFragSize;
  constexpr int TD = BD / kFragSize;
  constexpr int TDh = TD / WN;
  constexpr int BDh = BD / WN;
  constexpr int TVh = BV / (kFragSize * WN);
  constexpr int BVh = BV / WN;
  static_assert(TQ == 1, "Check TQ");
  MMATile<MMAInType, TQ, 1, MMAFrag_in_t> Qtile;
  MMATile<MMAInType, 1, TK, MMAFrag_in_t> Ktile;
  MMATile<AccumType, TQ, TK, MMAFrag_acc_t> Stile;
  MMATile<MMAInType, 1, 1, MMAFrag_in_t> Vtile;
  MMATile<AccumType, TQ, TVh, MMAFrag_acc_t> Otile;
  MMATile<MMAInType, 1, 1, MMAFrag_in_t> Qtiles[q_in_registers ? TDh : 1];
  Otile.clear();
  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short row_group = simd_group_id / WN;
  const short d_half = simd_group_id % WN;
  const short tm = kFragSize * TQ * row_group;
  const short Qs_offset = (tm + sm) * LDQ_tgp + d_half * BDh + sn;
  const short Ks_offset = d_half * BDh * LDK_tgp + sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + d_half * BVh + sn;
  constexpr short Qs_tile_stride = kFragSize;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (!q_in_registers) {
    if (!align_Q && int(tid.x) == (params->NQ_aligned)) {
      loader_q.load_safe(short2(BD, params->qL_rem));
    } else {
      loader_q.load_unsafe();
    }
  } else {
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDh; dd++) {
      const device T* q_src = Q + (tm + sm) * params->Q_strides[2] +
          d_half * BDh + dd * kFragSize + sn;
      if (!align_Q && int(tid.x) == (params->NQ_aligned)) {
        MMAFrag_in_t::load_safe(
            Qtiles[dd].frag_at(0, 0),
            q_src,
            params->Q_strides[2],
            Int<1>{},
            params->qL_rem - (tm + sm),
            BDh - (dd * kFragSize + sn),
            Int<0>{},
            Int<0>{});
      } else {
        MMAFrag_in_t::load(
            Qtiles[dd].frag_at(0, 0), q_src, params->Q_strides[2], Int<1>{});
      }
    }
  }
  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;
  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT] = {0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }
  if (has_sinks) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = M_LOG2E_F * static_cast<AccumType>(sinks[tidl.y]);
      sum_score[i] = 1;
    }
  }
  for (int kb = kb_start; kb < kb_lim; kb++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == (params->NK_aligned)) {
      loader_k.load_safe(short2(BD, params->kL_rem));
    } else {
      loader_k.load_unsafe();
    }
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDh; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      if constexpr (!q_in_registers) {
        Qtile.template load<T, 1, 1, LDQ_tgp, 1>(
            &Qs[Qs_offset + dd * Qs_tile_stride]);
      }
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(
          &Ks[Ks_offset + dd * Ks_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      if constexpr (!q_in_registers) {
        tile_matmad(Stile, Qtile, Ktile, Stile);
      } else {
        tile_matmad(Stile, Qtiles[dd], Ktile, Stile);
      }
    }
    if constexpr (WN == 2) {
      constexpr int s_xchg_stride = decltype(Stile)::kElemsPerTile * 32;
      constexpr int s_xchg_size = WM * WN * s_xchg_stride;
      static_assert(
          s_xchg_size * sizeof(AccumType) <= tgp_mem_s * sizeof(T),
          "The score exchange must fit in KV_smem");
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup AccumType* s_xchg =
          reinterpret_cast<threadgroup AccumType*>(KV_smem);
      threadgroup AccumType* slot =
          s_xchg + (row_group * WN + d_half) * s_xchg_stride;
      const short base = short(simd_lane_id) * decltype(Stile)::kElemsPerTile;
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        slot[base + ii] = Stile.elems()[ii];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const threadgroup AccumType* peer =
          s_xchg + (row_group * WN + 1 - d_half) * s_xchg_stride;
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] += peer[base + ii];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }
    if (!align_K && kb == (params->NK_aligned)) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          short col_pos = sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            if ((col_pos + jj) >= params->kL_rem) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }
    const bool is_causal_masked = do_causal && (kb >= kb_min_causal);
    const bool is_win_lo_masked = has_window && (kb < kb_win_lo);
    const bool is_win_hi_masked = has_window && !do_causal && (kb >= kb_win_hi);
    if (is_causal_masked || is_win_lo_masked || is_win_hi_masked) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos =
            tid.x * BQ + params->qL_off + tm + sm + (i * stile_t::kFragRows);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            if (has_window) {
              if (window_masked(row_pos, (col_pos + jj))) {
                Stile.frag_at(i, j)[jj] = neg_inf;
              }
            } else if (do_causal) {
              if (row_pos < (col_pos + jj)) {
                Stile.frag_at(i, j)[jj] = neg_inf;
              }
            }
          }
        }
      }
    }
    if (has_mask) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;
      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using melem_t = typename metal::conditional_t<is_bool, bool, selem_t>;
      using MMAFrag_mask_t = BaseMMAFrag<melem_t, kFragSize, kFragSize>;
      using frag_t = typename MMAFrag_mask_t::frag_type;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos = tid.x * BQ + tm + sm + (i * stile_t::kFragRows);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          frag_t mfrag;
          MMAFrag_mask_t::load_safe(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              params->qL,
              params->kL,
              row_pos,
              col_pos);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              Stile.frag_at(i, j)[jj] =
                  mfrag[jj] ? Stile.frag_at(i, j)[jj] : neg_inf;
            } else {
              Stile.frag_at(i, j)[jj] += M_LOG2E_F * selem_t(mfrag[jj]);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == (params->NK_aligned)) {
      loader_v.load_safe(short2(BV, params->kL_rem));
    } else {
      loader_v.load_unsafe();
    }
    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = new_max[i];
    }
    AccumType sum_score_tmp[kRowsPT] = {0};
    Stile.template row_reduce<SumOp>(sum_score_tmp);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    }
    Otile.template row_bin_op<MulOp>(factor);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TVh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          if constexpr (BD >= 128) {
            simdgroup_barrier(mem_flags::mem_none);
          }
          const short kk = ik * kFragSize;
          const short dd = id * kFragSize;
          Vtile.template load<T, 1, 1, LDV_tgp, 1>(
              &Vs[Vs_offset + kk * LDV_tgp + dd]);
          if constexpr (BD >= 128) {
            simdgroup_barrier(mem_flags::mem_none);
          }
          MMAFrag_acc_t::mma(
              Otile.frag_at(iq, id),
              Stile.frag_at(iq, ik),
              Vtile.frag_at(0, 0),
              Otile.frag_at(iq, id));
        }
      }
    }
    loader_k.next();
    loader_v.next();
  }
  Otile.template row_bin_op<DivOp>(sum_score);
  threadgroup_barrier(mem_flags::mem_none);
  if (save_lse && sn == 0) {
    using stile_t = decltype(Stile);
    const bool is_last_q = int(tid.x) == (params->NQ_aligned);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const short r = tm + sm + i * stile_t::kFragRows;
      if (align_Q || !is_last_q || r < params->qL_rem) {
        lse[r] = M_LN2_F * (max_score[i] + metal::log2(sum_score[i]));
      }
    }
  }
  O += (tm + sm) * params->O_strides[2] + d_half * BVh + sn;
  if (!align_Q && int(tid.x) == (params->NQ_aligned)) {
    auto dst_tile_dims = short2(BVh - sn, params->qL_rem - (tm + sm));
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    Otile.template store_safe<T, 1, 1>(O, params->O_strides[2], dst_tile_dims);
  } else {
    Otile.template store<T, 1, 1>(O, params->O_strides[2]);
  }
}
'''
_MLX_GEMM = r'''
#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")
namespace mlx {
namespace steel {
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short alignment = 1,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct BlockLoader {
  STEEL_CONST short n_rows = (BROWS + TROWS - 1) / TROWS;
  STEEL_CONST short vec_size = n_reads;
  const int src_ld;
  const int tile_stride;
  const short thread_idx;
  const short bi;
  const short bj;
  threadgroup T* dst;
  const device T* src;
  struct alignas(alignment * sizeof(T)) ReadVector {
    uint8_t v[sizeof(T) * vec_size];
  };
  METAL_FUNC BlockLoader(
      const device T* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? BCOLS : BROWS* src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size*(thread_idx % TCOLS)),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * src_ld + bj) {}
  template <typename UnaryOp>
  METAL_FUNC void apply_inplace_op(thread const UnaryOp& op) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = op.apply(dst[i * dst_ld + j]);
      }
    }
  }
  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      *((threadgroup ReadVector*)(&dst[i * dst_ld])) =
          *((const device ReadVector*)(&src[i * src_ld]));
    }
  }
  METAL_FUNC void load_safe(short2 src_tile_dim) const thread {
    src_tile_dim = src_tile_dim - short2(bj, bi);
    if (src_tile_dim.x <= 0 || src_tile_dim.y <= 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BROWS; i += TROWS) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
          dst[i * dst_ld + j] = T(0);
        }
      }
      return;
    }
    bool tmp_idx[vec_size];
    T tmp_val[vec_size];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_idx[j] = (i < src_tile_dim.y) && (j < src_tile_dim.x);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = src[(tmp_idx[j] ? i * src_ld + j : 0)];
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = tmp_idx[j] ? tmp_val[j] : T(0);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = tmp_val[j];
      }
    }
  }
  METAL_FUNC void next() thread {
    src += tile_stride;
  }
};
}
}
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include <metal_stdlib>
METAL_FUNC ulong2 elem_to_loc_broadcast(
    uint elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    int ndim) {
  ulong loc_a{0};
  ulong loc_b{0};
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    int pos_in_dim = (elem % shape[i]);
    elem /= shape[i];
    loc_a += pos_in_dim * a_strides[i];
    loc_b += pos_in_dim * b_strides[i];
  }
  return ulong2(loc_a, loc_b);
}
METAL_FUNC ulong3 elem_to_loc_broadcast(
    uint elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    constant const int64_t* c_strides,
    int ndim) {
  ulong loc_a{0};
  ulong loc_b{0};
  ulong loc_c{0};
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    int pos_in_dim = (elem % shape[i]);
    elem /= shape[i];
    loc_a += pos_in_dim * a_strides[i];
    loc_b += pos_in_dim * b_strides[i];
    loc_c += pos_in_dim * c_strides[i];
  }
  return ulong3(loc_a, loc_b, loc_c);
}
namespace mlx {
namespace steel {
template <typename OutT, typename InT>
struct TransformNone {
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }
  static METAL_FUNC OutT apply(InT x, OutT) {
    return static_cast<OutT>(x);
  }
};
template <typename OutT, typename InT>
struct TransformAdd {
  TransformAdd(const float, const float) thread {}
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }
  static METAL_FUNC OutT apply(InT x, OutT c) {
    return static_cast<OutT>(x + static_cast<InT>(c));
  }
};
template <typename OutT, typename InT>
struct TransformAxpby {
  const float alpha;
  const float beta;
  TransformAxpby(const float alpha_, const float beta_) thread : alpha(alpha_),
                                                                 beta(beta_) {}
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }
  METAL_FUNC OutT apply(InT x, OutT c) const thread {
    return static_cast<OutT>(
        x * static_cast<InT>(alpha) +
        static_cast<InT>(beta) * static_cast<InT>(c));
  }
};
template <typename T>
struct AccumHelper {
  typedef float accum_type;
};
struct BlockSwizzle {
  static METAL_FUNC int2
  swizzle(uint3 tid [[threadgroup_position_in_grid]], const int swizzle_log) {
    const int tid_x = (tid.x) >> swizzle_log;
    const int tid_y =
        ((tid.y) << swizzle_log) + ((tid.x) & ((1 << swizzle_log) - 1));
    return int2(tid_x, tid_y);
  }
};
}
}
#include <metal_stdlib>
#include <metal_stdlib>
#pragma METAL internals : enable
namespace metal {
template <typename T>
struct is_empty : metal::bool_constant<__is_empty(T)> {};
#ifdef __cpp_variable_templates
template <typename T>
constexpr constant bool is_empty_v = is_empty<T>::value;
#endif
template <typename... Ts>
struct make_void {
  typedef void type;
};
template <typename... Ts>
using void_t = typename make_void<Ts...>::type;
template <class T>
struct is_static : metal::bool_constant<is_empty<remove_cv_t<T>>::value> {};
template <typename T>
struct pointer_element {};
template <typename T>
struct pointer_element<thread T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<device T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<constant T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<threadgroup T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;
}
#pragma METAL internals : disable
#pragma METAL internals : enable
namespace mlx {
namespace steel {
template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;
  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};
template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;
template <class T>
struct is_integral : bool_constant<metal::is_integral<T>::value> {};
template <class T, T v>
struct is_integral<integral_constant<T, v>>
    : bool_constant<metal::is_integral<T>::value> {};
template <typename T>
constexpr constant bool is_integral_v = is_integral<T>::value;
template <int val>
using Int = integral_constant<int, val>;
#define integral_const_binop(__op__, __operator__)                            \
  template <typename T, T tv, typename U, U uv>                               \
  METAL_FUNC constexpr auto __operator__(                                     \
      integral_constant<T, tv>, integral_constant<U, uv>) {                   \
    return integral_constant<const decltype(tv __op__ uv), (tv __op__ uv)>{}; \
  }
integral_const_binop(+, operator+);
integral_const_binop(-, operator-);
integral_const_binop(*, operator*);
integral_const_binop(/, operator/);
integral_const_binop(==, operator==);
integral_const_binop(!=, operator!=);
integral_const_binop(<, operator<);
integral_const_binop(>, operator>);
integral_const_binop(<=, operator<=);
integral_const_binop(>=, operator>=);
integral_const_binop(&&, operator&&);
integral_const_binop(||, operator||);
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(true_type, T) {
  return true_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(T, true_type) {
  return true_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(false_type, T) {
  return false_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(T, false_type) {
  return false_type{};
}
template <typename F>
void dispatch_bool(bool v, F f) {
  if (v) {
    f(true_type{});
  } else {
    f(false_type{});
  }
}
template <int start, int stop, int step, typename F>
constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}
#undef integral_const_binop
template <typename T>
METAL_FUNC constexpr T sum(T x) {
  return x;
}
template <typename T, typename... Us>
METAL_FUNC constexpr auto sum(T x, Us... us) {
  return x + sum(us...);
}
}
}
#pragma METAL internals : disable
using namespace metal;
namespace mlx {
namespace steel {
template <typename T, int kFragRows_, int kFragCols_>
struct BaseMMAFrag {
  static_assert(
      kFragRows_ == 8,
      "Only 8 x 8 fragment matrices are currently supported");
  static_assert(
      kFragCols_ == 8,
      "Only 8 x 8 fragment matrices are currently supported");
};
template <typename T>
struct BaseMMAFrag<T, 8, 8> {
  STEEL_CONST int kFragRows = 8;
  STEEL_CONST int kFragCols = 8;
  STEEL_CONST int kElemsPerFrag = (kFragRows * kFragCols) / 32;
  STEEL_CONST int kElemRows = 1;
  STEEL_CONST int kElemCols = 2;
  static_assert(
      kElemRows * kElemCols == kElemsPerFrag,
      "MMAFrag shape is not consistent with MMAFrag size");
  typedef metal::simdgroup_matrix<T, kFragRows, kFragCols> mat_type;
  typedef metal::vec<T, kElemsPerFrag> frag_type;
  METAL_FUNC static constexpr short2 get_coord(
      ushort simd_lane_id [[thread_index_in_simdgroup]]) {
    const short qid = simd_lane_id / 4;
    const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
    const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
    return short2{fn, fm};
  }
  template <typename SrcPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  load(thread frag_type& dst, SrcPtrType src, StrX str_x, StrY str_y) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * kElemCols + j] = static_cast<T>(src[i * str_x + j * str_y]);
      }
    }
  }
  template <
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void load_safe(
      thread frag_type& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[(off_x + i) * str_x + (off_y + j) * str_y]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }
  template <typename DstPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  store(const thread frag_type& src, DstPtrType dst, StrX str_x, StrY str_y) {
    using U = pointer_element_t<DstPtrType>;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * str_x + j * str_y] = static_cast<U>(src[i * kElemCols + j]);
      }
    }
  }
  template <
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void store_safe(
      const thread frag_type& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    using U = pointer_element_t<DstPtrType>;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[(off_x + i) * str_x + (off_y + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }
  template <
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename StartX,
      typename StopX,
      typename StartY,
      typename StopY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void store_slice(
      const thread frag_type& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      StartX start_x,
      StopX stop_x,
      StartY start_y,
      StopY stop_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    using U = pointer_element_t<DstPtrType>;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < stop_x && (off_x + i) >= start_x &&
            (off_y + j) < stop_y && (off_y + j) >= start_y) {
          dst[(off_x + i) * str_x + (off_y + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }
  METAL_FUNC static constexpr void mma(
      thread frag_type& D,
      thread frag_type& A,
      thread frag_type& B,
      thread frag_type& C) {
    mat_type D_mat;
    mat_type A_mat;
    mat_type B_mat;
    mat_type C_mat;
    reinterpret_cast<thread frag_type&>(A_mat.thread_elements()) = A;
    reinterpret_cast<thread frag_type&>(B_mat.thread_elements()) = B;
    reinterpret_cast<thread frag_type&>(C_mat.thread_elements()) = C;
    mma(D_mat, A_mat, B_mat, C_mat);
    D = reinterpret_cast<thread frag_type&>(D_mat.thread_elements());
  }
  METAL_FUNC static constexpr void mma(
      thread mat_type& D,
      thread mat_type& A,
      thread mat_type& B,
      thread mat_type& C) {
    simdgroup_multiply_accumulate(D, A, B, C);
  }
};
template <
    typename T,
    int kTileRows_,
    int kTileCols_,
    class MMAFrag_ = BaseMMAFrag<T, 8, 8>>
struct MMATile {
  using MMAFrag_t = MMAFrag_;
  using elem_type = T;
  STEEL_CONST int kFragRows = MMAFrag_t::kFragRows;
  STEEL_CONST int kFragCols = MMAFrag_t::kFragCols;
  STEEL_CONST int kElemsPerFrag = MMAFrag_t::kElemsPerFrag;
  STEEL_CONST int kTileRows = kTileRows_;
  STEEL_CONST int kTileCols = kTileCols_;
  STEEL_CONST int kRows = kTileRows * kFragRows;
  STEEL_CONST int kCols = kTileCols * kFragCols;
  STEEL_CONST int kNumFrags = kTileRows * kTileCols;
  STEEL_CONST int kElemsPerTile = kNumFrags * kElemsPerFrag;
  typedef typename MMAFrag_t::mat_type mat_type;
  typedef typename MMAFrag_t::frag_type frag_type;
  frag_type val_frags[kNumFrags] = {frag_type(0)};
  METAL_FUNC MMATile() thread {}
  METAL_FUNC constexpr void clear() thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }
  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
      thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC mat_type mat_at(const short i, const short j) thread {
    mat_type val_mat;
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < kElemsPerFrag; ++ii) {
      val_mat.thread_elements()[ii] = frag_at(i, j)[ii];
    }
    return val_mat;
  }
  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }
  METAL_FUNC const thread elem_type* elems() const thread {
    return reinterpret_cast<const thread elem_type*>(val_frags);
  }
  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(
                src[(i * kFragRows) * w_x * str_x +
                    (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }
  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void store(threadgroup U* dst) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(
                dst[(i * kFragRows) * w_x * str_x +
                    (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(src[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(dst[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void load_safe(
      const device U* src,
      const int ld,
      const short2 src_tile_dims) thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load_safe(
            frag_at(i, j),
            src,
            ld,
            Int<1>{},
            src_tile_dims.y,
            src_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void store_safe(
      device U* dst,
      const int ld,
      const short2 dst_tile_dims) const thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store_safe(
            frag_at(i, j),
            dst,
            ld,
            Int<1>{},
            dst_tile_dims.y,
            dst_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
  template <typename U, int w_x, int w_y>
  METAL_FUNC void store_slice(
      device U* dst,
      const int ld,
      const short2 start,
      const short2 stop) const thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store_slice(
            frag_at(i, j),
            dst,
            ld,
            Int<1>{},
            start.y,
            stop.y,
            start.x,
            stop.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
};
template <typename T, typename U, int M, int N, int K>
METAL_FUNC void tile_matmad(
    thread MMATile<T, M, N>& D,
    thread MMATile<U, M, K>& A,
    thread MMATile<U, K, N>& B,
    thread MMATile<T, M, N>& C) {
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < M; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < N; ++n) {
      short n_serp = (m % 2) ? (N - 1 - n) : n;
      STEEL_PRAGMA_UNROLL
      for (short k = 0; k < K; ++k) {
        MMATile<T, M, N>::MMAFrag_t::mma(
            D.frag_at(m, n_serp),
            A.frag_at(m, k),
            B.frag_at(k, n_serp),
            C.frag_at(m, n_serp));
      }
    }
  }
}
template <typename InT>
struct TransformNone<complex64_t, InT> {
  static METAL_FUNC complex64_t apply(complex64_t x) {
    return x;
  }
  static METAL_FUNC complex64_t apply(complex64_t x, complex64_t) {
    return x;
  }
};
template <
    typename T,
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    short lda_tgp,
    short ldb_tgp,
    typename AccumType = float,
    typename Epilogue = TransformNone<U, AccumType>>
struct BlockMMA {
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  STEEL_CONST short TM_stride = kFragSize * WM;
  STEEL_CONST short TN_stride = kFragSize * WN;
  STEEL_CONST short TM = BM / (kFragSize * WM);
  STEEL_CONST short TN = BN / (kFragSize * WN);
  STEEL_CONST short A_str_m = transpose_a ? 1 : lda_tgp;
  STEEL_CONST short A_str_k = transpose_a ? lda_tgp : 1;
  STEEL_CONST short B_str_k = transpose_b ? 1 : ldb_tgp;
  STEEL_CONST short B_str_n = transpose_b ? ldb_tgp : 1;
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;
  MMATile<AccumType, TM, 1, MMAFrag_acc_t> Atile;
  MMATile<AccumType, 1, TN, MMAFrag_acc_t> Btile;
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile;
  short sm;
  short sn;
  short As_offset;
  short Bs_offset;
  METAL_FUNC BlockMMA(
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread {
    short tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);
    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;
    As_offset = (tm + sm) * A_str_m + (sn)*A_str_k;
    Bs_offset = (sm)*B_str_k + (tn + sn) * B_str_n;
    sm += tm;
    sn += tn;
  }
  template <typename TB = T>
  METAL_FUNC void mma(const threadgroup T* As, const threadgroup TB* Bs)
      thread {
    As += As_offset;
    Bs += Bs_offset;
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);
      Atile.template load<T, WM, 1, A_str_m, A_str_k>(As);
      simdgroup_barrier(mem_flags::mem_none);
      Btile.template load<TB, 1, WN, B_str_k, B_str_n>(Bs);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Ctile, Atile, Btile, Ctile);
      As += tile_stride_a;
      Bs += tile_stride_b;
    }
  }
  METAL_FUNC void store_result(device U* D, const int ldd) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }
    D += sm * ldd + sn;
    Ctile.template store<U, WM, WN>(D, ldd);
  }
  METAL_FUNC void store_result_slice(
      device U* D,
      const int ldd,
      short2 start,
      short2 stop) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }
    D += sm * ldd + sn;
    start -= short2(sn, sm);
    stop -= short2(sn, sm);
    if (stop.y <= 0 || stop.x <= 0) {
      return;
    }
    Ctile.template store_slice<U, WM, WN>(D, ldd, start, stop);
  }
  METAL_FUNC void
  store_result_safe(device U* D, const int ldd, short2 dst_tile_dims) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    Ctile.template store_safe<U, WM, WN>(D, ldd, dst_tile_dims);
  }
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = epilogue_op.apply(Ctile.elems()[i]);
    }
  }
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue(
      const device U* C,
      const int ldc,
      const int fdc,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (sm)*ldc + (sn)*fdc;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile)::kElemsPerFrag; k++) {
          accum[k] = epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
        }
      }
    }
  }
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue_safe(
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (sm)*ldc + (sn)*fdc;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
        U c_elems[kelems] = {0};
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          if ((j * TN_stride + k) < dst_tile_dims.x) {
            c_elems[k] = C[offset_c + k * fdc];
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          accum[k] = epilogue_op.apply(accum[k], c_elems[k]);
        }
      }
    }
  }
  METAL_FUNC void store_result(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      thread const Epilogue& epilogue_op) const thread {
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread const auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        int offset_d = (i * TM_stride) * ldd + (j * TN_stride);
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          D[offset_d + k] = epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
        }
      }
    }
  }
  METAL_FUNC void store_result_safe(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const Epilogue& epilogue_op) const thread {
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < TN; j++) {
          thread const auto& accum = Ctile.frag_at(i, j);
          int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
          int offset_d = (i * TM_stride) * ldd + (j * TN_stride);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < kelems; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[offset_d + k] =
                  epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
            }
          }
        }
      }
    }
  }
};
template <
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    short lda_tgp,
    short ldb_tgp,
    typename AccumType,
    typename Epilogue>
struct BlockMMA<
    complex64_t,
    U,
    BM,
    BN,
    BK,
    WM,
    WN,
    transpose_a,
    transpose_b,
    lda_tgp,
    ldb_tgp,
    AccumType,
    Epilogue> {
  static_assert(
      metal::is_same_v<AccumType, float>,
      "BlockMMA<complex64_t,...> expects float accumulators");
  static_assert(
      metal::is_same_v<U, complex64_t>,
      "For complex BlockMMA, U must be complex64_t; use a different epilogue for projections");
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  STEEL_CONST short TM_stride = kFragSize * WM;
  STEEL_CONST short TN_stride = kFragSize * WN;
  STEEL_CONST short TM = BM / (kFragSize * WM);
  STEEL_CONST short TN = BN / (kFragSize * WN);
  STEEL_CONST short A_str_m = transpose_a ? 1 : lda_tgp;
  STEEL_CONST short A_str_k = transpose_a ? lda_tgp : 1;
  STEEL_CONST short B_str_k = transpose_b ? 1 : ldb_tgp;
  STEEL_CONST short B_str_n = transpose_b ? ldb_tgp : 1;
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;
  STEEL_CONST short A_str_m_f = A_str_m * 2;
  STEEL_CONST short A_str_k_f = A_str_k * 2;
  STEEL_CONST short B_str_k_f = B_str_k * 2;
  STEEL_CONST short B_str_n_f = B_str_n * 2;
  STEEL_CONST short tile_stride_a_f = tile_stride_a * 2;
  STEEL_CONST short tile_stride_b_f = tile_stride_b * 2;
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile_r;
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile_i;
  short sm, sn;
  short As_offset, Bs_offset;
  METAL_FUNC BlockMMA(
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread {
    short tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);
    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;
    As_offset = (tm + sm) * A_str_m + (sn)*A_str_k;
    Bs_offset = (sm)*B_str_k + (tn + sn) * B_str_n;
    sm += tm;
    sn += tn;
  }
  METAL_FUNC void mma(
      const threadgroup complex64_t* As,
      const threadgroup complex64_t* Bs) thread {
    As += As_offset;
    Bs += Bs_offset;
    threadgroup const float* As_f =
        reinterpret_cast<threadgroup const float*>(As);
    threadgroup const float* Bs_f =
        reinterpret_cast<threadgroup const float*>(Bs);
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);
      MMATile<AccumType, TM, 1, MMAFrag_acc_t> Ar, Ai;
      Ar.template load<float, WM, 1, A_str_m_f, A_str_k_f>(As_f + 0);
      Ai.template load<float, WM, 1, A_str_m_f, A_str_k_f>(As_f + 1);
      simdgroup_barrier(mem_flags::mem_none);
      MMATile<AccumType, 1, TN, MMAFrag_acc_t> Br, Bi;
      Br.template load<float, 1, WN, B_str_k_f, B_str_n_f>(Bs_f + 0);
      Bi.template load<float, 1, WN, B_str_k_f, B_str_n_f>(Bs_f + 1);
      simdgroup_barrier(mem_flags::mem_none);
      MMATile<AccumType, TM, TN, MMAFrag_acc_t> P, Q, R;
      tile_matmad(P, Ar, Br, P);
      tile_matmad(Q, Ai, Bi, Q);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(Ar)::kElemsPerTile; ++i)
        Ar.elems()[i] += Ai.elems()[i];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(Br)::kElemsPerTile; ++i)
        Br.elems()[i] += Bi.elems()[i];
      tile_matmad(R, Ar, Br, R);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(Ctile_r)::kElemsPerTile; ++i) {
        const auto p = P.elems()[i];
        const auto q = Q.elems()[i];
        const auto r = R.elems()[i];
        Ctile_r.elems()[i] += (p - q);
        Ctile_i.elems()[i] += (r - p - q);
      }
      As_f += tile_stride_a_f;
      Bs_f += tile_stride_b_f;
    }
  }
  METAL_FUNC void store_result(device U* D, const int ldd) thread {
    D += sm * ldd + sn;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread const auto& r = Ctile_r.frag_at(i, j);
        thread const auto& im = Ctile_i.frag_at(i, j);
        int off = (i * TM_stride) * ldd + (j * TN_stride);
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; k++) {
          D[off + k] = Epilogue::apply(complex64_t(r[k], im[k]));
        }
      }
    }
  }
  METAL_FUNC void store_result_slice(
      device U* D,
      const int ldd,
      short2 start,
      short2 stop) thread {
    D += sm * ldd + sn;
    start -= short2(sn, sm);
    stop -= short2(sn, sm);
    if (stop.y <= 0 || stop.x <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; ++i) {
      const int row = i * TM_stride;
      if (row >= start.y && row < stop.y) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < TN; ++j) {
          const int off = row * ldd + (j * TN_stride);
          thread const auto& r = Ctile_r.frag_at(i, j);
          thread const auto& im = Ctile_i.frag_at(i, j);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; ++k) {
            const int col = j * TN_stride + k;
            if (col >= start.x && col < stop.x) {
              D[off + k] = Epilogue::apply(complex64_t(r[k], im[k]));
            }
          }
        }
      }
    }
  }
  METAL_FUNC void
  store_result_safe(device U* D, const int ldd, short2 dst_tile_dims) thread {
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < TN; j++) {
          int off = (i * TM_stride) * ldd + (j * TN_stride);
          thread const auto& r = Ctile_r.frag_at(i, j);
          thread const auto& im = Ctile_i.frag_at(i, j);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[off + k] = Epilogue::apply(complex64_t(r[k], im[k]));
            }
          }
        }
      }
    }
  }
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile_r)::kElemsPerTile; i++) {
      complex64_t out = epilogue_op.apply(
          complex64_t(Ctile_r.elems()[i], Ctile_i.elems()[i]));
      Ctile_r.elems()[i] = out.real;
      Ctile_i.elems()[i] = out.imag;
    }
  }
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue(
      const device U* C,
      const int ldc,
      const int fdc,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (sm)*ldc + (sn)*fdc;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& r = Ctile_r.frag_at(i, j);
        thread auto& im = Ctile_i.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; k++) {
          complex64_t out = epilogue_op.apply(
              complex64_t(r[k], im[k]), C[offset_c + k * fdc]);
          r[k] = out.real;
          im[k] = out.imag;
        }
      }
    }
  }
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue_safe(
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (sm)*ldc + (sn)*fdc;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& r = Ctile_r.frag_at(i, j);
        thread auto& im = Ctile_i.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        constexpr short kelems = decltype(Ctile_r)::kElemsPerFrag;
        complex64_t tmp[kelems];
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          if ((j * TN_stride + k) < dst_tile_dims.x &&
              (i * TM_stride) < dst_tile_dims.y) {
            tmp[k] = C[offset_c + k * fdc];
          } else {
            tmp[k] = complex64_t(0.0f, 0.0f);
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          complex64_t out = epilogue_op.apply(complex64_t(r[k], im[k]), tmp[k]);
          r[k] = out.real;
          im[k] = out.imag;
        }
      }
    }
  }
  METAL_FUNC void store_result(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      thread const Epilogue& epilogue_op) const thread {
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    constexpr short kelems = decltype(Ctile_r)::kElemsPerFrag;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread const auto& r = Ctile_r.frag_at(i, j);
        thread const auto& im = Ctile_i.frag_at(i, j);
        int off_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        int off_d = (i * TM_stride) * ldd + (j * TN_stride);
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          D[off_d + k] =
              epilogue_op.apply(complex64_t(r[k], im[k]), C[off_c + k * fdc]);
        }
      }
    }
  }
  METAL_FUNC void store_result_safe(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const Epilogue& epilogue_op) const thread {
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    constexpr short kelems = decltype(Ctile_r)::kElemsPerFrag;
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < TN; j++) {
          thread const auto& r = Ctile_r.frag_at(i, j);
          thread const auto& im = Ctile_i.frag_at(i, j);
          int off_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
          int off_d = (i * TM_stride) * ldd + (j * TN_stride);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < kelems; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[off_d + k] = epilogue_op.apply(
                  complex64_t(r[k], im[k]), C[off_c + k * fdc]);
            }
          }
        }
      }
    }
  }
};
}
}
namespace mlx {
namespace steel {
struct GEMMParams {
  const int M;
  const int N;
  const int K;
  const int lda;
  const int ldb;
  const int ldd;
  const int tiles_n;
  const int tiles_m;
  const int64_t batch_stride_a;
  const int64_t batch_stride_b;
  const int64_t batch_stride_d;
  const int swizzle_log;
  const int gemm_k_iterations_aligned;
  const int batch_ndim;
};
struct GEMMSpiltKParams {
  const int M;
  const int N;
  const int K;
  const int lda;
  const int ldb;
  const int ldc;
  const int tiles_n;
  const int tiles_m;
  const int split_k_partitions;
  const int split_k_partition_stride;
  const int split_k_partition_size;
  const int swizzle_log;
  const int gemm_k_iterations_aligned;
};
struct GEMMAddMMParams {
  const int ldc;
  const int fdc;
  const int64_t batch_stride_c;
  const float alpha;
  const float beta;
};
}
}
using namespace metal;
namespace mlx {
namespace steel {
template <bool M_aligned, bool N_aligned, bool K_aligned>
struct LoopAlignment {};
template <
    typename T,
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    bool MN_aligned,
    bool K_aligned,
    typename AccumType = typename AccumHelper<T>::accum_type,
    typename Epilogue = TransformNone<U, AccumType>>
struct GEMMKernel {
  STEEL_CONST short tgp_padding_a = 16 / sizeof(T);
  STEEL_CONST short tgp_padding_b = 16 / sizeof(T);
  STEEL_CONST short tgp_mem_size_a =
      transpose_a ? BK * (BM + tgp_padding_a) : BM * (BK + tgp_padding_a);
  STEEL_CONST short tgp_mem_size_b =
      transpose_b ? BN * (BK + tgp_padding_b) : BK * (BN + tgp_padding_b);
  STEEL_CONST short tgp_mem_size = tgp_mem_size_a + tgp_mem_size_b;
  STEEL_CONST short tgp_size = WM * WN * 32;
  using loader_a_t = BlockLoader<
      T,
      transpose_a ? BK : BM,
      transpose_a ? BM : BK,
      transpose_a ? BM + tgp_padding_a : BK + tgp_padding_a,
      !transpose_a,
      tgp_size>;
  using loader_b_t = BlockLoader<
      T,
      transpose_b ? BN : BK,
      transpose_b ? BK : BN,
      transpose_b ? BK + tgp_padding_b : BN + tgp_padding_b,
      transpose_b,
      tgp_size>;
  using mma_t = BlockMMA<
      T,
      U,
      BM,
      BN,
      BK,
      WM,
      WN,
      transpose_a,
      transpose_b,
      transpose_a ? BM + tgp_padding_a : BK + tgp_padding_a,
      transpose_b ? BK + tgp_padding_b : BN + tgp_padding_b,
      AccumType,
      Epilogue>;
  template <bool M_aligned, bool N_aligned, bool K_aligned_>
  static METAL_FUNC void gemm_loop(
      threadgroup T* As [[threadgroup(0)]],
      threadgroup T* Bs [[threadgroup(1)]],
      const int gemm_k_iterations,
      thread loader_a_t& loader_a,
      thread loader_b_t& loader_b,
      thread mma_t& mma_op,
      thread const short& tgp_bm,
      thread const short& tgp_bn,
      thread const short& lbk,
      LoopAlignment<M_aligned, N_aligned, K_aligned_> l = {}) {
    (void)l;
    short2 tile_dims_A = transpose_a ? short2(tgp_bm, BK) : short2(BK, tgp_bm);
    short2 tile_dims_B = transpose_b ? short2(BK, tgp_bn) : short2(tgp_bn, BK);
    for (int k = 0; k < gemm_k_iterations; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (M_aligned) {
        loader_a.load_unsafe();
      } else {
        loader_a.load_safe(tile_dims_A);
      }
      if (N_aligned) {
        loader_b.load_unsafe();
      } else {
        loader_b.load_safe(tile_dims_B);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    if (!K_aligned_) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      short2 tile_dims_A_last =
          transpose_a ? short2(tgp_bm, lbk) : short2(lbk, tgp_bm);
      short2 tile_dims_B_last =
          transpose_b ? short2(lbk, tgp_bn) : short2(tgp_bn, lbk);
      loader_a.load_safe(tile_dims_A_last);
      loader_b.load_safe(tile_dims_B_last);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
    }
  }
  static METAL_FUNC void run(
      const device T* A [[buffer(0)]],
      const device T* B [[buffer(1)]],
      device U* D [[buffer(2)]],
      const constant GEMMParams* params [[buffer(3)]],
      threadgroup T* As [[threadgroup(0)]],
      threadgroup T* Bs [[threadgroup(1)]],
      uint simd_lane_id [[thread_index_in_simdgroup]],
      uint simd_group_id [[simdgroup_index_in_threadgroup]],
      uint3 tid [[threadgroup_position_in_grid]],
      uint3 lid [[thread_position_in_threadgroup]]) {
    (void)lid;
    const int tid_y = ((tid.y) << params->swizzle_log) +
        ((tid.x) & ((1 << params->swizzle_log) - 1));
    const int tid_x = (tid.x) >> params->swizzle_log;
    if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
      return;
    }
    threadgroup_barrier(mem_flags::mem_none);
    const int c_row = tid_y * BM;
    const int c_col = tid_x * BN;
    const size_t c_row_long = size_t(c_row);
    const size_t c_col_long = size_t(c_col);
    A += transpose_a ? c_row_long : c_row_long * params->lda;
    B += transpose_b ? c_col_long * params->ldb : c_col_long;
    D += c_row_long * params->ldd + c_col_long;
    thread loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
    thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);
    thread mma_t mma_op(simd_group_id, simd_lane_id);
    int gemm_k_iterations = params->gemm_k_iterations_aligned;
    if (MN_aligned) {
      for (int k = 0; k < gemm_k_iterations; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_a.load_unsafe();
        loader_b.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(As, Bs);
        loader_a.next();
        loader_b.next();
      }
      threadgroup_barrier(mem_flags::mem_none);
      if (!K_aligned) {
        int lbk = params->K - params->gemm_k_iterations_aligned * BK;
        short2 tile_dims_A = transpose_a ? short2(BM, lbk) : short2(lbk, BM);
        short2 tile_dims_B = transpose_b ? short2(lbk, BN) : short2(BN, lbk);
        loader_a.load_safe(tile_dims_A);
        loader_b.load_safe(tile_dims_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(As, Bs);
      }
      mma_op.store_result(D, params->ldd);
      return;
    }
    else {
      short tgp_bm = min(BM, params->M - c_row);
      short tgp_bn = min(BN, params->N - c_col);
      short leftover_bk = params->K - params->gemm_k_iterations_aligned * BK;
      if (tgp_bm == BM && tgp_bn == BN) {
        gemm_loop<true, true, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result(D, params->ldd);
        return;
      } else if (tgp_bn == BN) {
        gemm_loop<false, true, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
        return;
      } else if (tgp_bm == BM) {
        gemm_loop<true, false, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
        return;
      } else {
        gemm_loop<false, false, K_aligned>(
            As,
            Bs,
            gemm_k_iterations,
            loader_a,
            loader_b,
            mma_op,
            tgp_bm,
            tgp_bn,
            leftover_bk);
        mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
        return;
      }
    }
  }
};
}
}
using namespace mlx::steel;
MLXG_PRELUDE
constant constexpr bool has_batch = MLXG_HAS_BATCH;
constant constexpr bool use_out_source = MLXG_USE_OUT_SOURCE;
constant constexpr bool do_axpby = MLXG_DO_AXPBY;
constant constexpr bool align_M = MLXG_ALIGN_M;
constant constexpr bool align_N = MLXG_ALIGN_N;
constant constexpr bool align_K = MLXG_ALIGN_K;
template <
    typename T,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]] void gemm(
    const device T* A [[buffer(0)]],
    const device T* B [[buffer(1)]],
    device T* D [[buffer(2)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  (void)lid;
  const constant GEMMParams* params = &MLXG_PARAMS;
  const constant int* batch_shape = MLXG_BSHAPE; const constant int64_t* batch_strides = MLXG_BSTRIDES;
  const device T* C = nullptr; const constant GEMMAddMMParams* addmm_params = nullptr;
  using gemm_kernel = GEMMKernel<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      transpose_a,
      transpose_b,
      true,
      true,
      AccumType>;
  using loader_a_t = typename gemm_kernel::loader_a_t;
  using loader_b_t = typename gemm_kernel::loader_b_t;
  using mma_t = typename gemm_kernel::mma_t;
  const int tid_y = ((tid.y) << params->swizzle_log) +
      ((tid.x) & ((1 << params->swizzle_log) - 1));
  const int tid_x = (tid.x) >> params->swizzle_log;
  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
    return;
  }
  if (has_batch) {
    const constant auto* A_bstrides = batch_strides;
    const constant auto* B_bstrides = batch_strides + params->batch_ndim;
    ulong2 batch_offsets = elem_to_loc_broadcast(
        tid.z, batch_shape, A_bstrides, B_bstrides, params->batch_ndim);
    A += batch_offsets.x;
    B += batch_offsets.y;
    if (use_out_source) {
      const constant auto* C_bstrides = B_bstrides + params->batch_ndim;
      C += elem_to_loc<int64_t>(
          tid.z, batch_shape, C_bstrides, params->batch_ndim);
    }
  } else {
    A += params->batch_stride_a * tid.z;
    B += params->batch_stride_b * tid.z;
    if (use_out_source) {
      C += addmm_params->batch_stride_c * tid.z;
    }
  }
  D += params->batch_stride_d * tid.z;
  threadgroup T As[gemm_kernel::tgp_mem_size_a];
  threadgroup T Bs[gemm_kernel::tgp_mem_size_b];
  threadgroup_barrier(mem_flags::mem_none);
  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  const size_t c_row_long = size_t(c_row);
  const size_t c_col_long = size_t(c_col);
  A += transpose_a ? c_row_long : c_row_long * params->lda;
  B += transpose_b ? c_col_long * params->ldb : c_col_long;
  D += c_row_long * params->ldd + c_col_long;
  if (use_out_source) {
    C += c_row_long * addmm_params->ldc + c_col_long * addmm_params->fdc;
  }
  thread mma_t mma_op(simd_group_id, simd_lane_id);
  thread loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
  thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);
  const short tgp_bm = align_M ? BM : short(min(BM, params->M - c_row));
  const short tgp_bn = align_N ? BN : short(min(BN, params->N - c_col));
  int gemm_k_iterations = params->gemm_k_iterations_aligned;
  if (!align_K) {
    const int k_last = params->gemm_k_iterations_aligned * BK;
    const int k_remain = params->K - k_last;
    const size_t k_jump_a =
        transpose_a ? params->lda * size_t(k_last) : size_t(k_last);
    const size_t k_jump_b =
        transpose_b ? size_t(k_last) : params->ldb * size_t(k_last);
    loader_a.src += k_jump_a;
    loader_b.src += k_jump_b;
    const short2 tile_dims_A =
        transpose_a ? short2(tgp_bm, k_remain) : short2(k_remain, tgp_bm);
    const short2 tile_dims_B =
        transpose_b ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);
    loader_a.load_safe(tile_dims_A);
    loader_b.load_safe(tile_dims_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(As, Bs);
    loader_a.src -= k_jump_a;
    loader_b.src -= k_jump_b;
  }
  const TransformAdd<AccumType, AccumType> epilogue_op_add(
      addmm_params->alpha, addmm_params->beta);
  const TransformAxpby<AccumType, AccumType> epilogue_op_axpby(
      addmm_params->alpha, addmm_params->beta);
  if (align_M && align_N) {
    for (int k = 0; k < gemm_k_iterations; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_unsafe();
      loader_b.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    threadgroup_barrier(mem_flags::mem_none);
    if (use_out_source) {
      if (do_axpby) {
        mma_op.apply_epilogue(
            C, addmm_params->ldc, addmm_params->fdc, epilogue_op_axpby);
      } else {
        mma_op.apply_epilogue(
            C, addmm_params->ldc, addmm_params->fdc, epilogue_op_add);
      }
    }
    return mma_op.store_result(D, params->ldd);
  }
  else {
    const int leftover_bk = 0;
    if ((align_M || tgp_bm == BM) && (align_N || tgp_bn == BN)) {
      gemm_kernel::gemm_loop(
          As,
          Bs,
          gemm_k_iterations,
          loader_a,
          loader_b,
          mma_op,
          tgp_bm,
          tgp_bn,
          leftover_bk,
          LoopAlignment<true, true, true>{});
      if (use_out_source) {
        if (do_axpby) {
          mma_op.apply_epilogue(
              C, addmm_params->ldc, addmm_params->fdc, epilogue_op_axpby);
        } else {
          mma_op.apply_epilogue(
              C, addmm_params->ldc, addmm_params->fdc, epilogue_op_add);
        }
      }
      return mma_op.store_result(D, params->ldd);
    } else if (align_N || tgp_bn == BN) {
      gemm_kernel::gemm_loop(
          As,
          Bs,
          gemm_k_iterations,
          loader_a,
          loader_b,
          mma_op,
          tgp_bm,
          tgp_bn,
          leftover_bk,
          LoopAlignment<false, true, true>{});
      if (use_out_source) {
        if (do_axpby) {
          mma_op.apply_epilogue_safe(
              C,
              addmm_params->ldc,
              addmm_params->fdc,
              short2(tgp_bn, tgp_bm),
              epilogue_op_axpby);
        } else {
          mma_op.apply_epilogue_safe(
              C,
              addmm_params->ldc,
              addmm_params->fdc,
              short2(tgp_bn, tgp_bm),
              epilogue_op_add);
        }
      }
      return mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
    } else if (align_M || tgp_bm == BM) {
      gemm_kernel::gemm_loop(
          As,
          Bs,
          gemm_k_iterations,
          loader_a,
          loader_b,
          mma_op,
          tgp_bm,
          tgp_bn,
          leftover_bk,
          LoopAlignment<true, false, true>{});
      if (use_out_source) {
        if (do_axpby) {
          mma_op.apply_epilogue_safe(
              C,
              addmm_params->ldc,
              addmm_params->fdc,
              short2(tgp_bn, tgp_bm),
              epilogue_op_axpby);
        } else {
          mma_op.apply_epilogue_safe(
              C,
              addmm_params->ldc,
              addmm_params->fdc,
              short2(tgp_bn, tgp_bm),
              epilogue_op_add);
        }
      }
      return mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
    } else {
      gemm_kernel::gemm_loop(
          As,
          Bs,
          gemm_k_iterations,
          loader_a,
          loader_b,
          mma_op,
          tgp_bm,
          tgp_bn,
          leftover_bk,
          LoopAlignment<false, false, true>{});
      if (use_out_source) {
        if (do_axpby) {
          mma_op.apply_epilogue_safe(
              C,
              addmm_params->ldc,
              addmm_params->fdc,
              short2(tgp_bn, tgp_bm),
              epilogue_op_axpby);
        } else {
          mma_op.apply_epilogue_safe(
              C,
              addmm_params->ldc,
              addmm_params->fdc,
              short2(tgp_bn, tgp_bm),
              epilogue_op_add);
        }
      }
      return mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
    }
  }
}
'''
_MLX_VJP = r'''
using namespace metal;
template <typename InT, int Dv>
[[kernel]] void sdpa_vjp_odo(
    const device InT* o [[buffer(0)]],
    const device InT* cot_o [[buffer(1)]],
    device float* odo [[buffer(2)]],
    constant int& qL [[buffer(3)]],
    uint3 tpg [[thread_position_in_grid]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  const uint bh = tpg.z;
  const int i = int(tpg.y);
  if (i >= qL) {
    return;
  }
  const size_t row = (size_t)bh * qL + i;
  auto o_i = o + row * Dv;
  auto co_i = cot_o + row * Dv;
  float acc = 0.0f;
  for (int d = int(simd_lane_id); d < Dv; d += 32) {
    acc += float(o_i[d]) * float(co_i[d]);
  }
  acc = simd_sum(acc);
  if (simd_lane_id == 0) {
    odo[row] = acc;
  }
}
struct SDPAVJPTileParams {
  int bq;
  int bk;
  int qL;
  int i0;
  int j0;
  float scale;
  int diag_off;
  int causal;
};
template <typename T, typename DsT>
[[kernel]] void sdpa_vjp_ds(
    const device float* S [[buffer(0)]],
    const device T* dP [[buffer(1)]],
    const device float* lse [[buffer(2)]],
    const device float* odo [[buffer(3)]],
    device DsT* dS [[buffer(4)]],
    device T* P [[buffer(5)]],
    const constant SDPAVJPTileParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  int col = int(gid.x);
  int row = int(gid.y);
  int bh = int(gid.z);
  if (row >= p.bq || col >= p.bk) {
    return;
  }
  size_t sbase = (size_t(bh) * size_t(p.bq) + size_t(row)) * size_t(p.bk);
  size_t qi = size_t(bh) * size_t(p.qL) + size_t(p.i0 + row);
  float l = lse[qi];
  float dlt = odo[qi];
  bool dead = (l < 0.0f) && metal::isinf(l);
  int lim = p.i0 + row + p.diag_off;
  float pv;
  if (dead || (p.causal != 0 && (p.j0 + col) > lim)) {
    pv = 0.0f;
  } else {
    pv = metal::fast::exp(S[sbase + col] * p.scale - l);
  }
  float dsv = pv * (static_cast<float>(dP[sbase + col]) - dlt) * p.scale;
  dS[sbase + col] = static_cast<DsT>(dsv);
  P[sbase + col] = static_cast<T>(pv);
}
template <typename SrcT, typename T, bool Accum>
[[kernel]] void sdpa_vjp_reduce(
    const device SrcT* src [[buffer(0)]],
    device float* acc [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& rows [[buffer(3)]],
    const constant int& dim [[buffer(4)]],
    const constant int& group [[buffer(5)]],
    const constant int& acc_rows [[buffer(6)]],
    const constant int& row_off [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) {
  int c = int(gid.x);
  int row = int(gid.y);
  int bh = int(gid.z);
  if (c >= dim || row >= rows) {
    return;
  }
  size_t sbase = size_t(bh) * size_t(group) * size_t(rows) * size_t(dim);
  float sum = 0.0f;
  for (int g = 0; g < group; ++g) {
    size_t si = sbase +
        (size_t(g) * size_t(rows) + size_t(row)) * size_t(dim) + size_t(c);
    sum += static_cast<float>(src[si]);
  }
  size_t ai =
      (size_t(bh) * size_t(acc_rows) + size_t(row_off + row)) * size_t(dim) +
      size_t(c);
  float total = Accum ? acc[ai] + sum : sum;
  acc[ai] = total;
  out[ai] = static_cast<T>(total);
}
instantiate_kernel("sdpa_vjp_ds", sdpa_vjp_ds, float, float);
instantiate_kernel("sdpa_vjp_reduce_add", sdpa_vjp_reduce, float, float, true);
instantiate_kernel("sdpa_vjp_reduce_set", sdpa_vjp_reduce, float, float, false);
'''
# --- END GENERATED: tools/gen_mlx_metal.py ---

_MX_TILE = {64: 32, 72: 32, 80: 32, 96: 32, 128: 16}   # head dim -> keys per forward tile (MLX's instantiations)
_MX_BLOCK = 512                                         # backward block rows; fastest of 256..2048 on M1 Max
_MX_G = (64, 64, 16, 2, 2)                              # GEMM tiles bm, bn, bk, wm, wn: MLX's fp32 pick on M1/M2 Max
_MX_LIBS = {}


def _mx_tf(x): return "true" if x else "false"


def _mx_forward(q, k, v):
    """q [B,H,T,D], k/v [B,KVH,T,D] (unit last stride) -> o [B,T,H,D] memory, lse [B,H,T] (natural log)."""
    q, k, v = _fm_ready(q), _fm_ready(k), _fm_ready(v); B, H, T, D = q.shape; KVH = k.shape[1]; BK = _MX_TILE[D]
    key = ("attn", B, H, KVH, T, D, q.stride()[:3], k.stride()[:3], v.stride()[:3])
    lib = _MX_LIBS.get(key)
    if lib is None:
        s3 = lambda t: "{%d, %d, %d}" % tuple(t)
        pre = ("constant constexpr mlx::steel::AttnParams MLXA_PARAMS = {%d, %d, %d, %d, %d, %d, %.17gf, %d, %d, %d, %d, 0, 0, 0, %s, %s, %s, %s};"
               % (B, H, D, T, T, H // KVH, 1 / math.sqrt(D), T // 32, T // BK, T // 32, T // BK,
                  s3(q.stride()[:3]), s3(k.stride()[:3]), s3(v.stride()[:3]), s3((T * H * D, D, H * D))))
        inst = f"attention<float, 32, {BK}, {D}, {D}, 4, 1, float, float>"
        lib = _MX_LIBS[key] = torch.mps.compile_shader(
            _MLX_COMMON + _MLX_ATTN.replace("MLXA_PRELUDE", pre)
            + f'\ntemplate [[host_name("mx_attn")]] [[kernel]] decltype({inst}) {inst};\n')
    o = q.new_empty(B, T, H, D); lse = q.new_empty(B, H, T)
    lib.mx_attn(q, k, v, o, lse, threads=(T, H * 4, B), group_size=(32, 4, 1))
    return o, lse


def _mx_gemm(a, b, out, M, N, K, ta, tb, lda, ldb, bshape, astr, bstr):
    """out[i] = op(a[i]) @ op(b[i]) over the batch ``bshape`` (row-major; astr/bstr are per-dimension element
    strides), out dense [batch, M, N]. a, b and out may be views: the kernel starts at their first element."""
    bm, bn, bk, wm, wn = _MX_G
    tn, tm, nb = -(-N // bn), -(-M // bm), math.prod(bshape)
    key = ("gemm", M, N, K, ta, tb, lda, ldb, tuple(bshape), tuple(astr), tuple(bstr))
    lib = _MX_LIBS.get(key)
    if lib is None:
        ints = lambda xs: ", ".join(str(int(x)) for x in xs)
        pre = ("constant constexpr mlx::steel::GEMMParams MLXG_PARAMS = {%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, 0, %d, %d};\n"
               % (M, N, K, lda, ldb, N, tn, tm, astr[-1], bstr[-1], M * N, K // bk, len(bshape))
               + f"constant int MLXG_BSHAPE[] = {{{ints(bshape)}}};\n"
               + f"constant int64_t MLXG_BSTRIDES[] = {{{ints(list(astr) + list(bstr))}}};")
        src = (_MLX_GEMM.replace("MLXG_PRELUDE", pre).replace("MLXG_HAS_BATCH", _mx_tf(len(bshape) > 1))
               .replace("MLXG_USE_OUT_SOURCE", "false").replace("MLXG_DO_AXPBY", "false")
               .replace("MLXG_ALIGN_M", _mx_tf(M % bm == 0)).replace("MLXG_ALIGN_N", _mx_tf(N % bn == 0))
               .replace("MLXG_ALIGN_K", _mx_tf(K % bk == 0)))
        inst = f"gemm<float, {bm}, {bn}, {bk}, {wm}, {wn}, {_mx_tf(ta)}, {_mx_tf(tb)}, float>"
        lib = _MX_LIBS[key] = torch.mps.compile_shader(
            _MLX_COMMON + src + f'\ntemplate [[host_name("mx_gemm")]] [[kernel]] decltype({inst}) {inst};\n')
    lib.mx_gemm(a, b, out, threads=(tn * 32, tm * wn, nb * wm), group_size=(32, wn, wm))


def _mx_vjp_lib():
    lib = _MX_LIBS.get("vjp")
    if lib is None: lib = _MX_LIBS["vjp"] = torch.mps.compile_shader(_MLX_COMMON + _MLX_VJP)
    return lib


def _mx_tile_params(bq, bk, T, i0, j0, scale, device):
    """struct SDPAVJPTileParams {int bq, bk, qL, i0, j0; float scale; int diag_off, causal;} as a device buffer."""
    key = ("tp", bq, bk, T, i0, j0, scale, str(device))
    t = _MX_LIBS.get(key)
    if t is None:
        raw = struct.pack("<5if2i", bq, bk, T, i0, j0, scale, 0, 1)
        t = _MX_LIBS[key] = torch.frombuffer(bytearray(raw), dtype=torch.int32).to(device)
    return t


def _mx_backward(q, k, v, o, lse, do):
    """q [B,H,T,D], k/v [B,KVH,T,D], o/do [B,T,H,D], lse [B,H,T] -> dq [B,H,T,D], dk/dv [B,KVH,T,D]."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, T, D = q.shape; KVH = k.shape[1]; G = H // KVH; BH = B * H; scale = 1 / math.sqrt(D)
    g = do.transpose(1, 2).contiguous()                                        # dO as [B, H, T, D]
    delta = (do * o).sum(-1).transpose(1, 2).contiguous()                      # rowsum(dO * O): [B, H, T]
    bl = min(_MX_BLOCK, T); ss = bl * bl
    s_buf, dp_buf, p_buf = (q.new_empty(BH, bl, bl) for _ in range(3))
    dq_t, dk_t, dv_t = (q.new_empty(BH, bl, D) for _ in range(3))
    dq = q.new_empty(B, H, T, D); dk = q.new_empty(B, KVH, T, D); dv = q.new_empty(B, KVH, T, D)
    bshape = (B, KVH, G)                                                        # one batch entry per query head
    q_bs = (H * T * D, G * T * D, T * D); k_bs = (KVH * T * D, T * D, 0); t_bs = (H * ss, G * ss, ss)
    lib = _mx_vjp_lib()

    def reduce(src, acc, group, off, nbh, add):                                # acc[rows off..] (+)= sum_group src
        (lib.sdpa_vjp_reduce_add if add else lib.sdpa_vjp_reduce_set)(
            src, acc, acc, bl, D, group, T, off, threads=(D, bl, nbh), group_size=(min(D, 32), 8, 1))

    for j0 in range(0, T, bl):
        k_sl, v_sl = k[:, :, j0:j0 + bl], v[:, :, j0:j0 + bl]
        kv_accum = False
        for i0 in range(j0, T, bl):                                             # blocks on or below the diagonal
            q_sl, g_sl = q[:, :, i0:i0 + bl], g[:, :, i0:i0 + bl]
            _mx_gemm(q_sl, k_sl, s_buf, bl, bl, D, False, True, D, D, bshape, q_bs, k_bs)       # S = Q K^T
            _mx_gemm(g_sl, v_sl, dp_buf, bl, bl, D, False, True, D, D, bshape, q_bs, k_bs)      # dP = dO V^T
            lib.sdpa_vjp_ds(s_buf, dp_buf, lse, delta, dp_buf, p_buf,                           # dS over dP; P
                            _mx_tile_params(bl, bl, T, i0, j0, scale, q.device),
                            threads=(bl, bl, BH), group_size=(32, 8, 1))
            _mx_gemm(dp_buf, k_sl, dq_t, bl, D, bl, False, False, bl, D, bshape, t_bs, k_bs)    # dQ = dS K
            _mx_gemm(dp_buf, q_sl, dk_t, bl, D, bl, True, False, bl, D, bshape, t_bs, q_bs)     # dK = dS^T Q
            _mx_gemm(p_buf, g_sl, dv_t, bl, D, bl, True, False, bl, D, bshape, t_bs, q_bs)      # dV = P^T dO
            reduce(dq_t, dq, 1, i0, BH, j0 != 0)
            reduce(dk_t, dk, G, j0, B * KVH, kv_accum)
            reduce(dv_t, dv, G, j0, B * KVH, kv_accum)
            kv_accum = True
    return dq, dk, dv


def _mx_register_ops():
    """Expose the kernels as custom ops: opaque to torch.compile, so compiled blocks keep one graph."""
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "mlx_metal_fwd"):
        return True    # registered by another import of this file (the bench loads it under its own name)
    lib = torch.library

    @lib.custom_op("crowdgpt::mlx_metal_fwd", mutates_args=())
    def _fwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _mx_forward(q, k, v)

    @_fwd_op.register_fake
    def _(q, k, v):
        B, H, T, D = q.shape
        return q.new_empty(B, T, H, D), q.new_empty(B, H, T)

    @lib.custom_op("crowdgpt::mlx_metal_bwd", mutates_args=())
    def _bwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor,
                do: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _mx_backward(q, k, v, o, lse, do)

    @_bwd_op.register_fake
    def _(q, k, v, o, lse, do):
        return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)

    def _backward(ctx, do, _dlse):
        q, k, v, o, lse = ctx.saved_tensors
        return torch.ops.crowdgpt.mlx_metal_bwd(q, k, v, o, lse, do.contiguous())

    _fwd_op.register_autograd(_backward, setup_context=_setup)
    return True

try:
    _MLX_METAL_OK = (hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader")
                     and hasattr(torch.library, "custom_op") and _mx_register_ops())
except Exception as _mx_exc:    # pragma: no cover - old torch or a registration clash: flash_metal and SDPA only
    log.debug(f"mlx_metal unavailable: {_mx_exc}")
    _MLX_METAL_OK = False

def _attn_mlx_metal(q, k, v):
    """MLX's Metal attention on MPS; any shape it does not cover takes flash_metal (and its fallback)."""
    T = q.size(2)
    if (_MLX_METAL_OK and q.device.type == "mps" and q.dtype == torch.float32 and k.dtype == torch.float32
            and v.dtype == torch.float32 and q.size(-1) in _MX_TILE and T >= 32 and T % 32 == 0
            and T % min(_MX_BLOCK, T) == 0 and q.size(1) % k.size(1) == 0 and k.shape[2:] == q.shape[2:]
            and v.shape == k.shape):
        o, _ = torch.ops.crowdgpt.mlx_metal_fwd(q, k, v)
        return o.transpose(1, 2)
    return _attn_flash_metal(q, k, v)


def _attn_chunked(q, k, v, cs=None):
    """Causal attention in query chunks with an fp32 softmax.

    ``cs`` is the query-chunk size in rows; it defaults to ``_rocm_chunk_cs()``.
    64 everywhere except RDNA2 (gfx103x), where a larger chunk wins: it amortizes
    a backward that is launch-bound [dominated by launching many small GPU
    kernels rather than doing math], and the chunk's score block must fit RDNA2's
    Infinity Cache [its large on-die L3]. cs=64 was tuned on Apple MPS and a
    2 GB MX250. Exact for any cs.
    """
    if cs is None: cs = _rocm_chunk_cs()
    nh = q.size(1); k = _expand_kv_heads(k, nh); v = _expand_kv_heads(v, nh)
    T = q.size(2); chunks = []
    for i in range(0, T, cs):
        e = min(i + cs, T)
        aw = (q[:, :, i:e, :] @ k[:, :, :e, :].transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
        ri = torch.arange(i, e, device=q.device).unsqueeze(1); ci = torch.arange(e, device=q.device).unsqueeze(0)
        aw = aw.masked_fill(~(ci <= ri).unsqueeze(0).unsqueeze(0), float('-inf'))
        chunks.append(F.softmax(aw, dim=-1, dtype=torch.float32).to(q.dtype) @ v[:, :, :e, :])
    return torch.cat(chunks, dim=2)

def _attn_sdpa_host(q, k, v):
    """DirectML: run SDPA on the CPU and bring the result back."""
    return _attn_sdpa(q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu()).to(q.device)

def _attn_mx250(q, k, v):
    """MX250 64-row tiled kernel (verified at setup); fp32 only, SDPA otherwise."""
    if q.dtype == torch.float32:
        if not _SDPA_GQA: k, v = _expand_kv_heads(k, q.size(1)), _expand_kv_heads(v, q.size(1))
        from mx250_tiled import tiled_attention
        return tiled_attention(q, k, v)
    return _attn_sdpa(q, k, v)

def _attn_legacy(q, k, v):
    """The pre-selection inline dispatch, kept verbatim for CROWDGPT_ATTN=legacy."""
    nh = q.size(1); gqa = _SDPA_GQA and k.size(1) != nh
    if not gqa: k, v = _expand_kv_heads(k, nh), _expand_kv_heads(v, nh)
    gk = {"enable_gqa": True} if gqa else {}
    if _MX250_ATTN_DEVICE == q.device and q.dtype == torch.float32:
        from mx250_tiled import tiled_attention
        return tiled_attention(q, k, v)
    if _is_directml(q):
        return F.scaled_dot_product_attention(q.contiguous().cpu(), k.contiguous().cpu(), v.contiguous().cpu(), is_causal=True, **gk).to(q.device)
    if q.device.type == 'cuda' and getattr(torch.version, 'hip', None):
        if os.environ.get('CROWDGPT_ROCM_SDPA', _rocm_sdpa_default()) != '0':
            try: return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, **gk)
            except RuntimeError as exc:
                if _is_oom(exc): raise
        return _attn_chunked(q, k, v)
    try: return F.scaled_dot_product_attention(q, k, v, is_causal=True, **gk)
    except (TypeError, NotImplementedError, RuntimeError) as exc:
        if not gqa or _is_oom(exc): raise
        return _attn_sdpa_expanded(q, k, v)

_ATTN_KERNELS = {
    "sdpa": _attn_sdpa, "sdpa_expanded": _attn_sdpa_expanded, "chunked": _attn_chunked,
    "sdpa_host": _attn_sdpa_host, "mx250": _attn_mx250, "legacy": _attn_legacy,
    "sdpa_chunkbwd": _attn_sdpa_chunkbwd, "flash_metal": _attn_flash_metal, "mlx_metal": _attn_mlx_metal,
}
_ATTN_FORCEABLE = ("sdpa", "sdpa_expanded", "chunked", "sdpa_chunkbwd", "flash_metal", "mlx_metal")
_ATTN_CHOICE = {}    # (device.type, device.index) -> kernel name
_ATTN_REPORT = {}    # same key -> what _select_attention measured, for logs and the bench

try: _torch_is_compiling = torch.compiler.is_compiling
except AttributeError:            # torch < 2.3: nothing can be compiling
    def _torch_is_compiling(): return False

def _attn_key(device):
    # The model selects on torch.device("mps"), but its tensors report mps:0.
    index = device.index if device.index is not None or device.type == "cpu" else 0
    return (device.type, index)

_APPLE_CHIP = None

def _apple_chip_name():
    """The Mac's chip, e.g. "Apple M1 Max"; "" when unknown. Asked once."""
    global _APPLE_CHIP
    if _APPLE_CHIP is not None: return _APPLE_CHIP
    _APPLE_CHIP = ""
    if sys.platform != "darwin": return _APPLE_CHIP
    try:
        _APPLE_CHIP = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                     timeout=5).stdout.strip()
    except Exception:
        pass
    return _APPLE_CHIP

def _attn_default_order(device):
    """The kernels the old inline dispatch tried on ``device``, in its order."""
    if _MX250_ATTN_DEVICE is not None and device == _MX250_ATTN_DEVICE: return ["mx250"]
    if _is_directml_device(device): return ["sdpa_host"]
    if device.type == 'cuda' and getattr(torch.version, 'hip', None):
        if os.environ.get('CROWDGPT_ROCM_SDPA', _rocm_sdpa_default()) != '0': return ["sdpa", "chunked"]
        # Chunked-preferred, SDPA kept as a fallback: the win is measured on gfx1030,
        # so a part that fails the setup check drops to SDPA instead of erroring.
        # Default on gfx1030 only (the measured part); the other RDNA2 dies reach
        # this line through CROWDGPT_ROCM_SDPA=0. gfx115x is chunked-only.
        if _rocm_gfx().startswith("gfx103"): return ["chunked", "sdpa"]
        return ["chunked"]
    # MPS: SDPA's own backward is 77 ms of 84 per block; same forward, chunked backward.
    # flash_metal goes first where its shader compiles: +3.7% over sdpa_chunkbwd end to end
    # (M1 Max, production shape). The setup check still verifies it before training uses it.
    if device.type == 'mps':
        order = ["sdpa_chunkbwd", "sdpa", "sdpa_expanded"] if _SDPA_GQA else ["sdpa", "sdpa_expanded"]
        if _FLASH_METAL_OK and HEAD_DIM == 96: order = ["flash_metal"] + order
        # mlx_metal ahead of it on Max/Ultra GPUs: +11.5% over flash_metal end to end (M1 Max, production shape,
        # 4 rounds). Its GEMM tiles are MLX's pick for that class; other chips can opt in (CROWDGPT_ATTN=mlx_metal
        # or fastest) until they're measured.
        if _MLX_METAL_OK and HEAD_DIM in _MX_TILE and _apple_chip_name().endswith(("Max", "Ultra")):
            order = ["mlx_metal"] + order
        return order
    return ["sdpa", "sdpa_expanded"]

def _attention_kernel(device):
    """The kernel name for ``device``; the default order's first entry until selected."""
    key = _attn_key(device)
    name = _ATTN_CHOICE.get(key)
    if name is None:
        name = _ATTN_CHOICE[key] = _attn_default_order(device)[0]
    return name

def _attn_demote(device, failed, exc):
    """A kernel raised at a shape the setup check did not cover: move down the order."""
    order = _attn_default_order(device)
    rest = order[order.index(failed) + 1:] if failed in order else [n for n in order if n != failed]
    if not rest: return None
    _ATTN_CHOICE[_attn_key(device)] = rest[0]
    log.warning(f"[ATTN] {failed} failed on {device} ({type(exc).__name__}: {exc}); using {rest[0]} from now on")
    return rest[0]

def _device_sync(device):
    try:
        if device.type == "cuda": torch.cuda.synchronize(device)
        elif device.type == "mps": torch.mps.synchronize()
        elif device.type == "xpu": torch.xpu.synchronize(device)
    except Exception: pass

def _attn_probe(name, device, sl, dtype, timed=False, reps=3):
    """Run ``name`` forward+backward on one sequence; check it against an fp32 CPU reference.

    Returns seconds per fwd+bwd when ``timed`` else 0.0. Raises when the kernel
    fails or its output disagrees with the reference.
    """
    fn = _ATTN_KERNELS[name]
    g = torch.Generator().manual_seed(1234)
    tc = min(int(sl), 256)                    # correctness on a short sequence
    q0 = torch.randn(1, N_HEADS, tc, HEAD_DIM, generator=g)
    k0 = torch.randn(1, N_KV_HEADS, tc, HEAD_DIM, generator=g)
    v0 = torch.randn(1, N_KV_HEADS, tc, HEAD_DIM, generator=g)
    ref = _attn_sdpa_expanded(q0, k0, v0)
    q, k, v = (t.to(device, dtype=dtype) for t in (q0, k0, v0))
    out = fn(q, k, v).float().cpu()
    tol = 2e-3 if dtype == torch.float32 else 6e-2
    err = (out - ref).abs().max().item()
    if not math.isfinite(err) or err > tol:
        raise ValueError(f"max |diff| {err:.3g} vs the fp32 reference (tolerance {tol:g})")
    # Gradients too, at a length past one 512-row backward block (blocked backwards fail across blocks).
    tg = min(int(sl), 640)
    qkv0 = [torch.randn(1, h, tg, HEAD_DIM, generator=g) for h in (N_HEADS, N_KV_HEADS, N_KV_HEADS)]
    go = torch.randn(1, N_HEADS, tg, HEAD_DIM, generator=g)
    ref_in = [t.clone().requires_grad_(True) for t in qkv0]
    ref_g = torch.autograd.grad(_attn_sdpa_expanded(*ref_in), ref_in, go)
    dev_in = [t.to(device, dtype=dtype).requires_grad_(True) for t in qkv0]
    dev_g = torch.autograd.grad(fn(*dev_in), dev_in, go.to(device, dtype=dtype))
    gtol = 1e-3 if dtype == torch.float32 else 3e-2
    for gname, a, b in zip(("dq", "dk", "dv"), dev_g, ref_g):
        rel = ((a.float().cpu() - b).norm() / b.norm()).item()
        if not math.isfinite(rel) or rel > gtol:
            raise ValueError(f"{gname} gradient off by {rel:.3g} (relative) vs the fp32 reference at {tg} tokens (tolerance {gtol:g})")
    # Then the training length, forward and backward, which is where kernels fail.
    # Inputs come from a private CPU generator: the global RNG (cohort seeds) is untouched.
    full = [torch.randn(1, h, sl, HEAD_DIM, generator=g).to(device, dtype=dtype) for h in (N_HEADS, N_KV_HEADS, N_KV_HEADS)]
    def once():
        qf, kf, vf = (t.detach().requires_grad_(True) for t in full)
        o = fn(qf, kf, vf)
        torch.autograd.grad(o.float().sum(), (qf, kf, vf))
    once(); _device_sync(device)
    if not timed: return 0.0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); once(); _device_sync(device); times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]

def _select_attention(device, sl=MAX_SEQ_LEN, autocast=(False, None), emit=None):
    """Pick the attention kernel for ``device`` once, before training. Returns its name."""
    if device is None: device = torch.device("cpu")
    key = _attn_key(device)
    if key in _ATTN_REPORT: return _ATTN_CHOICE[key]
    say = (lambda m: emit('log', m)) if emit else log.info
    mode = (os.environ.get("CROWDGPT_ATTN") or "auto").strip().lower()
    order = _attn_default_order(device)
    dtype = autocast[1] if autocast and autocast[0] and autocast[1] is not None else torch.float32
    report = {"policy": mode, "device": str(device), "dtype": str(dtype), "tried": {}}
    if mode == "legacy" or order[0] in ("mx250", "sdpa_host"):
        # MX250 runs its own self-test at setup; DirectML has a single path.
        name = "legacy" if mode == "legacy" else order[0]
        _ATTN_CHOICE[key] = name; report["kernel"] = name; _ATTN_REPORT[key] = report
        say(f"⚡ Attention kernel: {name} ({mode})")
        return name
    if mode == "fastest": candidates = list(dict.fromkeys(order + list(_ATTN_FORCEABLE)))
    elif mode in _ATTN_FORCEABLE: candidates = list(dict.fromkeys([mode] + order))
    else:
        if mode != "auto": say(f"⚠️ CROWDGPT_ATTN={mode!r} is not a known policy; using auto")
        mode = report["policy"] = "auto"; candidates = order
    timed = mode == "fastest"; passed = {}
    for name in candidates:
        try:
            passed[name] = _attn_probe(name, device, sl, dtype, timed=timed)
            report["tried"][name] = round(passed[name], 5) if timed else "ok"
            if not timed: break
        except Exception as exc:
            report["tried"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
            _clear_accel_cache(device)
    if passed:
        name = min(passed, key=passed.get) if timed else next(iter(passed))
    else:
        name = order[0]    # nothing passed the check: keep the old behaviour and its runtime fallback
        say(f"⚠️ No attention kernel passed the setup check on {device}; keeping {name}")
    _ATTN_CHOICE[key] = name; report["kernel"] = name; _ATTN_REPORT[key] = report
    if timed:
        cells = ", ".join(f"{n} {t * 1000:.1f} ms" if isinstance(t, float) else f"{n} failed"
                          for n, t in report["tried"].items())
        say(f"⚡ Attention kernel: {name} (fastest of {cells}; fwd+bwd, 1 x {sl} tokens)")
    else:
        say(f"⚡ Attention kernel: {name} ({mode})")
    return name

def _reset_attention_choice():
    _ATTN_CHOICE.clear(); _ATTN_REPORT.clear()

class GroupedQueryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.nh = N_HEADS; self.nkv = N_KV_HEADS; self.nrep = N_HEADS // N_KV_HEADS
        self.wq = nn.Linear(DIM, N_HEADS * HEAD_DIM, bias=False)
        self.wk = nn.Linear(DIM, N_KV_HEADS * HEAD_DIM, bias=False)
        self.wv = nn.Linear(DIM, N_KV_HEADS * HEAD_DIM, bias=False)
        self.wo = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, cos, sin, use_chunked=True):
        B, T, C = x.size()
        q = self.wq(x).view(B, T, self.nh, HEAD_DIM).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, HEAD_DIM).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, HEAD_DIM).transpose(1, 2)
        ct, st = cos[:, :, :T, :], sin[:, :, :T, :]
        q = q * ct + rotate_half(q) * st
        k = k * ct + rotate_half(k) * st
        if q.dtype != v.dtype or k.dtype != v.dtype: q, k = q.to(v.dtype), k.to(v.dtype)
        name = _attention_kernel(q.device)
        if _torch_is_compiling():
            # Inside a compiled block: one straight-line call, no try/except to break the graph.
            o = _ATTN_KERNELS[name](q, k, v)
        else:
            try: o = _ATTN_KERNELS[name](q, k, v)
            except (TypeError, NotImplementedError, RuntimeError) as exc:
                if _is_oom(exc) or name == "legacy": raise
                nxt = _attn_demote(q.device, name, exc)
                if nxt is None: raise
                o = _ATTN_KERNELS[nxt](q, k, v)
        return self.wo(o.transpose(1, 2).contiguous().view(B, T, C))

    def _chunked_attn(self, q, k, v, T, cs=None):
        return _attn_chunked(q, k, v, cs)

_ROCM_SDPA_DEFAULT = None
_ROCM_GFX = None
_ROCM_CHUNK_CS = None

def _rocm_gfx():
    """Device 0's ROCm target, bare and lower-cased ("gfx1030"), or "" if there
    is no ROCm GPU. gcnArchName carries a feature suffix ("gfx1030:sramecc+:
    xnack-"); the suffix is stripped so callers can match the target exactly."""
    global _ROCM_GFX
    if _ROCM_GFX is None:
        try: _ROCM_GFX = str(torch.cuda.get_device_properties(0).gcnArchName or "").split(":")[0].strip().lower()
        except Exception: _ROCM_GFX = ""
    return _ROCM_GFX

def _rocm_chunk_cs():
    """Chunk size for `_attn_chunked` on this ROCm part (64 off ROCm).

    The kernel is exact for any cs; cs only trades kernel-launch count against
    wasted causal-diagonal work and the per-chunk score block [B, H, cs, S] fp32
    (64 MiB at cs=256, bs=2, sl=2048). RDNA2's Infinity Cache [its large on-die
    L3] is the binding constraint: cs=256's block fits the 128 MB (gfx1030) but
    spills the 32 MB (gfx1032, RX 6600 XT) and 16 MB (gfx1034, RX 6500 XT), where
    cs=128's 32 MiB block fits. Measured on gfx1030 (PRO V620, bs=2, sl=2048,
    fp32): chunked cs=256 is +15% end to end over the SDPA `math` backend [the
    naive fallback that materializes the full S×S score matrix] (1685 -> 1940
    tok/s); cs=64 - the historical default, tuned on Apple MPS and a 2 GB MX250 -
    is launch-bound and a regression there. Only gfx1030 is measured; the other
    dies are cache-size heuristics. `CROWDGPT_ATTN_CHUNK` overrides.
    """
    global _ROCM_CHUNK_CS
    if _ROCM_CHUNK_CS is not None: return _ROCM_CHUNK_CS
    cs = 0
    try: cs = int(os.environ.get("CROWDGPT_ATTN_CHUNK", "0") or 0)
    except ValueError: cs = 0
    if cs <= 0:
        gfx = _rocm_gfx()
        if gfx.startswith(("gfx1030", "gfx1031")): cs = 256    # Navi 21 (gfx1030): 128 MB, measured; Navi 22 (gfx1031): 96 MB
        elif gfx.startswith("gfx103"): cs = 128                # smaller-cache RDNA2 (32 MB gfx1032 down to 16 MB gfx1034)
        else: cs = 64
    _ROCM_CHUNK_CS = cs
    return cs

def _rocm_sdpa_default():
    """Whether to try SDPA before the manual chunked attention on ROCm.

    gfx115x (Strix Halo / RDNA3.5 APUs) has no enabled AOTriton [Triton-compiled
    fused-attention kernels] flash or memory-efficient backend, so SDPA falls
    back to the `math` kernel [the naive, unfused path]. Measured on a Radeon
    890M (gfx1150), bs4 sl512: 4.79 s/step with SDPA vs 4.09 s/step with the
    chunked kernel, and 16.8 ms vs 6.3 ms for the attention op alone. RDNA2
    gfx1030 - the one measured part - also prefers the chunked kernel, keeping
    SDPA as a fallback (see `_attn_default_order`); the other RDNA2 dies opt in
    through `CROWDGPT_ROCM_SDPA=0` until someone measures them. Other ROCm parts
    keep SDPA. `CROWDGPT_ROCM_SDPA` overrides either way.
    """
    global _ROCM_SDPA_DEFAULT
    if _ROCM_SDPA_DEFAULT is not None: return _ROCM_SDPA_DEFAULT
    val = "1"
    gfx = _rocm_gfx()
    if gfx.startswith("gfx115"): val = "0"
    elif gfx == "gfx1030": val = "0"   # the measured RDNA2 part: chunked first, SDPA as fallback
    _ROCM_SDPA_DEFAULT = val
    return val

class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(DIM, MLP_HIDDEN, bias=False); self.w2 = nn.Linear(DIM, MLP_HIDDEN, bias=False); self.w3 = nn.Linear(MLP_HIDDEN, DIM, bias=False)
    def forward(self, x): return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(DIM); self.attn = GroupedQueryAttention()
        self.ln_2 = nn.LayerNorm(DIM); self.mlp = SwiGLU()
    def forward(self, x, cos, sin, use_chunked=True):
        x = x + self.attn(self.ln_1(x), cos, sin, use_chunked)
        return x + self.mlp(self.ln_2(x))

class EngramMemory(nn.Module):
    def __init__(self, bn, device, table_device=None):
        super().__init__()
        self.device = device
        self.table_device = torch.device(table_device or 'cpu')
        rows = ENG_NUM_BUCKETS if ENGRAM_ACTIVE else 1
        self.table = nn.Embedding(rows, DIM, sparse=True).to(self.table_device)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
    def forward(self, idx):
        if self.table.num_embeddings <= 1:
            return torch.zeros(idx.shape[0], idx.shape[1], DIM, device=self.device, dtype=torch.float32)
        idx_dev = idx.detach().to(self.table.weight.device)
        px = torch.cat([torch.zeros_like(idx_dev[:, :1]), idx_dev[:, :-1]], dim=1)
        hi = (px * 1000003 + idx_dev) % ENG_NUM_BUCKETS
        uq, inv = torch.unique(hi.reshape(-1), return_inverse=True)
        cr = self.table(uq)
        # Same values as cr[inv], whose backward on the CPU adds from several threads in any order,
        # so a row hit three or more times came out different from run to run.
        out = F.embedding(inv, cr).view(idx.shape[0], idx.shape[1], DIM)
        return out.to(self.device)

def _streamed_block_params(block, dev, dtype):
    if dtype is not None:
        return {n: (p.to(dev, dtype=dtype) if p.dim() > 1 else p.to(dev)) for n, p in block.named_parameters()}
    return {n: p.to(dev) for n, p in block.named_parameters()}

def _streamed_block(block, dev, dtype, x, cos, sin, use_chunked):
    params = _streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))

def _streamed_block_cached(block, params, dev, dtype, x, cos, sin, use_chunked):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))

# ---------------------------------------------------------------------------
# Default-on torch.compile of the resident transformer blocks.
#
# Resident blocks on the training device are compiled automatically on supported
# backends (CUDA/ROCm/MPS/CPU); DirectML and older PyTorch fall back to eager.
# Streamed blocks (weights copied in from RAM per step) stay eager: functional_call
# swaps their parameters each call, which a compiled graph would have to re-guard.
# The head, loss and engram are not compiled. CROWDGPT_COMPILE_BACKEND picks the
# backend (default inductor; aot_eager checks the plumbing without generating
# kernels). nn.Module.compile keeps parameter names, so checkpoints and delta
# layout are unchanged.
# ---------------------------------------------------------------------------

_COMPILE_RUNTIME_OK = None   # None = untested, True = compiled ok, False = eager fallback

def _compile_requested(device=None):
    """Block compilation is always on, on every supported device (no opt-in flag).

    Measured +17% tokens/s on an M1 Max (bs 2, seq 2048, MPS, inductor). A failure
    at the warm-up leaves the blocks eager, so a device that cannot compile still
    trains.
    """
    return True

def _predict_compiled(device=None):
    """Whether this client is expected to run compiled blocks (for X-Client-Compiled)."""
    dev = train_device if device is None else device
    if _COMPILE_RUNTIME_OK is False:
        return False
    if not _compile_requested(dev):
        return False
    if dev is not None and _is_directml_device(dev):
        return False
    if dev is not None and _inductor_skip_reason(dev):
        return False
    nn_mod = getattr(nn, "Module", None)
    if nn_mod is None or not hasattr(nn_mod, "compile"):
        return False
    return True

def _compile_backend():
    return (os.environ.get("CROWDGPT_COMPILE_BACKEND") or "inductor").strip()

def _inductor_skip_reason(dev, autocast=(False, None)):
    """Why inductor would leave the blocks eager on this CUDA device, or None.

    Triton needs compute capability 7.0+. Below 8.0, inductor skips bf16 graphs with only a
    warning, so a warm-up under bf16 autocast passes and the blocks still run eager (dynamo then
    keeps that code eager for the rest of the process, fp32 calls included).
    """
    if getattr(dev, "type", None) != "cuda" or getattr(torch.version, "hip", None) or _compile_backend() != "inductor":
        return None
    try: major, minor = torch.cuda.get_device_capability(dev)
    except Exception: return None
    if major < 7:
        return f"Triton needs CUDA compute capability 7.0+, this GPU is {major}.{minor}"
    if autocast and autocast[0] and autocast[1] is torch.bfloat16 and major < 8:
        return f"inductor does not compile bf16 below compute capability 8.0, this GPU is {major}.{minor}"
    return None

def _set_block_compiled(block, on, backend="inductor"):
    if on: block.compile(backend=backend, dynamic=False)
    else: block._compiled_call_impl = None

def _resident_block_ids(model):
    if model.main_device is None or model.main_device.type == "cpu": return list(range(len(model.blocks)))
    return sorted(i for i in model.gpu_layer_set if i < len(model.blocks))

def _apply_block_compile(model, bs, sl, autocast=(False, None), emit=None):
    """Compile the resident blocks and warm one up so a failure shows now, not mid-round.

    Returns True when the blocks run compiled. Any failure leaves them eager.
    """
    global _COMPILE_RUNTIME_OK
    say = (lambda m: emit('log', m)) if emit else log.info
    model._compiled_blocks = set(); model._compile_status = "off"
    dev = model.main_device if model.main_device is not None else torch.device("cpu")
    if not _compile_requested(dev):
        _COMPILE_RUNTIME_OK = False; return False
    if _is_directml_device(dev):
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "unsupported (DirectML)"; say("⚙️ torch.compile skipped: DirectML is not supported"); return False
    if not hasattr(nn.Module, "compile"):
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "unsupported (torch too old)"; say(f"⚙️ torch.compile skipped: torch {torch.__version__} has no nn.Module.compile"); return False
    reason = _inductor_skip_reason(dev, autocast)
    if reason:
        _COMPILE_RUNTIME_OK = False
        model._compile_status = f"unsupported ({reason})"; say(f"⚙️ torch.compile skipped: {reason}; the blocks run eager"); return False
    ids = _resident_block_ids(model)
    if not ids:
        _COMPILE_RUNTIME_OK = False
        model._compile_status = "no resident blocks"; say("⚙️ torch.compile skipped: every block is streamed from RAM"); return False
    backend = _compile_backend()
    if (
        getattr(model, "_is_crowd_v17", False)
        and backend == "inductor"
        and getattr(dev, "type", None) == "cuda"
        and getattr(torch.version, "hip", None)
        and os.environ.get("CROWDGPT_V17_ROCM_COMPILE", "0").strip().lower() not in ("1", "true", "yes")
    ):
        # On ROCm (verified on gfx1201 / torch 2.9.1+rocm7.2), inductor codegen for fused
        # CrowdV17 blocks stalls for >10 min in LLVM/Triton compilation while eager + fla-core
        # already runs at full speed (~45 ms/block). Leave _COMPILE_RUNTIME_OK untouched so all
        # ROCm peers stay aligned in matchmaking; v1.6 SotaGPT is unaffected.
        model._compile_status = "off (CrowdV17 ROCm eager)"
        say("⚙️ torch.compile skipped for CrowdV17 on ROCm (running eager; set CROWDGPT_V17_ROCM_COMPILE=1 to force)")
        return False
    if backend == "inductor" and dev.type == "cuda":
        # Inductor on CUDA/ROCm generates Triton kernels; without Triton the warm-up
        # below runs codegen subprocesses and allocates heavily before failing. Probe
        # cheaply and stay eager instead (CPU/MPS inductor does not need Triton).
        try:
            import triton  # noqa: F401
        except ImportError:
            _COMPILE_RUNTIME_OK = False
            model._compile_status = "off (no triton)"
            say("⚙️ torch.compile skipped: no working Triton installation; running eager"); return False
    try:
        for i in ids: _set_block_compiled(model.blocks[i], True, backend)
        model._compiled_blocks = set(ids)
        t0 = time.perf_counter()
        if getattr(model, "_is_crowd_v17", False):
            # Warm both a Full-GQA block and (if resident) a Gated DeltaNet block so
            # any compile failure on either block type surfaces before step 0.
            warm_ids = []
            for want_dn in (False, True):
                for bi in ids:
                    if bool(getattr(model.blocks[bi], "use_deltanet", False)) == want_dn:
                        warm_ids.append(bi)
                        break
            for bi in (warm_ids or [ids[0]]):
                _warm_compiled_block(model, bi, bs, sl, autocast)
        else:
            _warm_compiled_block(model, ids[0], bs, sl, autocast)
        _COMPILE_RUNTIME_OK = True
        model._compile_status = f"on ({backend})"
        say(f"⚙️ torch.compile ({backend}): {len(ids)}/{len(model.blocks)} blocks compiled, "
            f"first compile took {time.perf_counter() - t0:.1f} s")
        return True
    except Exception as exc:
        if _is_oom(exc):
            _clear_accel_cache(dev)
            _COMPILE_RUNTIME_OK = True
            model._compile_status = f"on ({backend}, warm-up skipped)"
            say(f"⚙️ torch.compile ({backend}): warm-up ran out of memory; compiling on the first step instead")
            return True
        for i in ids: _set_block_compiled(model.blocks[i], False)
        _COMPILE_RUNTIME_OK = False
        model._compiled_blocks = set(); model._compile_status = f"failed ({type(exc).__name__})"
        say(f"⚠️ torch.compile ({backend}) failed, running eager: {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}")
        return False

def _warm_compiled_block(model, i, bs, sl, autocast):
    """One forward+backward through block ``i`` without touching any .grad."""
    block = model.blocks[i]; dev = model.main_device
    if dev.type == 'cpu': cos, sin = model.freqs_cos_cpu, model.freqs_sin_cpu
    else: cos, sin = model.freqs_cos_main, model.freqs_sin_main
    g = torch.Generator().manual_seed(1234)    # leave the global RNG (cohort seeds) untouched
    dim = int(getattr(model, "hidden_size", DIM))
    x = torch.randn(int(bs), int(sl), dim, generator=g).to(dev).requires_grad_(True)
    params = [p for p in block.parameters() if p.requires_grad]
    use_ac = bool(autocast and autocast[0] and autocast[1] is not None)
    if getattr(model, "_is_crowd_v17", False):
        lp = 0 if getattr(block, "is_core", False) else -1
        if use_ac:
            with torch.autocast(device_type=dev.type, dtype=autocast[1]):
                out, _ = block(x, cos, sin, lp, None, False)
        else:
            out, _ = block(x, cos, sin, lp, None, False)
    elif use_ac:
        with torch.autocast(device_type=dev.type, dtype=autocast[1]): out = block(x, cos, sin, True)
    else: out = block(x, cos, sin, True)
    torch.autograd.grad(out.float().sum(), [x] + params)
    _device_sync(dev)

class SotaGPT(nn.Module):
    def __init__(self, bn, device, gpu_layers=None, bs=1, sl=MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False):
        super().__init__()
        self.main_device = device; self.accel_device = device; self.cpu_device  = torch.device('cpu'); self.backend_name = bn
        is_cpu = (device is None) or (device.type == 'cpu')
        if gpu_layers is None:
            u8 = u8_override if u8_override is not None else (
                has_bitsandbytes() and device is not None and device.type in ('cuda',))
            head_gpu, gpu_layers, self.loss_chunk_hint = _plan_placement(
                device, bn, _placement_budget_gb(), bs=bs, sl=sl,
                u8=u8, act_bytes=act_bytes_override, offload=optim_offload,
            )
        else:
            head_gpu = int(gpu_layers) >= N_LAYERS; self.loss_chunk_hint = LOSS_CHUNK
        self.gpu_layers = 0 if is_cpu else max(0, min(N_LAYERS, int(gpu_layers)))
        self.gpu_layer_set = set(range(self.gpu_layers))
        self.head_on_gpu = bool(head_gpu) and not is_cpu and not bool(force_head_cpu)
        self.optim_offload = bool(optim_offload) and not is_cpu   # read by _build_optimizers
        _u8 = u8_override if u8_override is not None else (
            has_bitsandbytes() and device is not None and device.type in ('cuda', 'rocm'))
        # Caching streamed parameter copies removes the duplicate H2D copy that
        # checkpoint recompute would otherwise repeat. It costs ~849 MB on the
        # default model, so only do it when the budget leaves real headroom.
        self.cache_streamed_params = False
        if not is_cpu and self.gpu_layers < N_LAYERS:
            try:
                spare = memory_config["ram_gb"] * 1024 ** 3 - estimate_vram_bytes(bs, sl, _u8)
                self.cache_streamed_params = spare > 2.5 * 1024 ** 3
            except Exception:
                self.cache_streamed_params = False
        _eng_u8 = u8_override if u8_override is not None else _optimizer_8bit_available(bn)
        self.engram_on_gpu = _engram_gpu_enabled(bn, device, bs, sl, _eng_u8) if ENGRAM_ACTIVE else False
        self.engram_device = device if self.engram_on_gpu else self.cpu_device
        self.use_ckpt = _initial_use_ckpt(is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8)
        self.use_loss_ckpt = False if not self.use_ckpt else _initial_use_loss_ckpt(is_cpu, self.gpu_layers, self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8)
        if not self.use_ckpt:
            log.info(f"[VRAM] activation checkpointing off: the {memory_config['ram_gb']:.1f} GB budget leaves room "
                     f"for every layer's activations at bs {bs}, seq {sl}")
        elif not self.use_loss_ckpt:
            log.info(f"[VRAM] loss-head checkpointing off: the {memory_config['ram_gb']:.1f} GB budget leaves room "
                     f"for un-checkpointed loss head at bs {bs}, seq {sl} (blocks stay checkpointed)")
        self.wte = nn.Embedding(VOCAB_SIZE, DIM); self.engram = EngramMemory(bn, device, table_device=self.engram_device)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(DIM); self.lm_head = nn.Linear(DIM, VOCAB_SIZE, bias=False)
        if MODEL_CONFIG["weightTying"]: self.wte.weight = self.lm_head.weight
        cm_main, sm_main = precompute_freqs(HEAD_DIM, MAX_SEQ_LEN, device)
        self.register_buffer("freqs_cos_main", cm_main); self.register_buffer("freqs_sin_main", sm_main)
        cm_cpu, sm_cpu = precompute_freqs(HEAD_DIM, MAX_SEQ_LEN, self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu); self.register_buffer("freqs_sin_cpu", sm_cpu)
        for i, block in enumerate(self.blocks): block.to(device if i in self.gpu_layer_set else self.cpu_device)
        self._place_head(); self.engram.table.to(self.engram_device)

    def _place_head(self):
        head_dev = self.main_device if self.head_on_gpu else self.cpu_device
        self.wte.to(head_dev); self.lm_head.to(head_dev); self.ln_f.to(self.main_device)

    def set_gpu_layers(self, n):
        n = max(0, min(N_LAYERS, int(n)))
        if self.main_device.type == 'cpu': n = 0
        self.gpu_layers = n; self.gpu_layer_set = set(range(n))
        if n < N_LAYERS: self.head_on_gpu = False
        for i, blk in enumerate(self.blocks): blk.to(self.main_device if i < n else self.cpu_device)
        self._place_head(); self._refresh_compiled_blocks()

    def _refresh_compiled_blocks(self, keep=None):
        """Blocks that left the resident set go back to eager (they are streamed now)."""
        comp = getattr(self, "_compiled_blocks", None)
        if not comp: return
        keep = set(_resident_block_ids(self)) if keep is None else set(keep)
        for i in sorted(comp - keep):
            _set_block_compiled(self.blocks[i], False); comp.discard(i)

    def force_head_cpu(self): self.head_on_gpu = False; self._place_head()

    def to_cpu_only(self):
        self.gpu_layers = 0; self.gpu_layer_set = set(); self.head_on_gpu = False; self.main_device = self.cpu_device
        self._refresh_compiled_blocks(keep=())   # a CPU fallback runs eager: no C++ toolchain assumed
        for blk in self.blocks: blk.to(self.cpu_device)
        self.engram_on_gpu = False; self.engram_device = self.cpu_device; self.engram.table_device = self.cpu_device
        self._place_head(); self.engram.table.to(self.cpu_device); self.engram.device = self.cpu_device

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        if w.device != self.main_device: return w.to(self.main_device, dtype=dtype) if dtype is not None else w.to(self.main_device)
        if dtype is not None and w.dtype != dtype: return w.to(dtype)
        return w

    def embed(self, idx, head_w=None):
        """Token (+ engram) embedding. Split out so a paradigm can run the trunk in pieces."""
        dev = self.main_device; wdev = self.wte.weight.device
        # Only reuse the on-device head copy when it carries the weight's own dtype.
        # In a bf16 cohort head_w is a bf16 cast of the tied weight, so embedding
        # from it rounds the ids and sends the embedding gradient back through a
        # bf16 cast, while a GPU-head peer embeds from the fp32 wte.weight. That
        # made pre-degraded (CPU-head) clients look like cross-check outliers.
        if (head_w is not None and not self.head_on_gpu and head_w.device == dev
                and head_w.dtype == self.wte.weight.dtype):
            x = F.embedding(idx.to(dev), head_w)
            if x.dtype != torch.float32: x = x.float()
        else:
            sparse_input = (_MX250_ATTN_DEVICE is not None and dev == _MX250_ATTN_DEVICE
                            and wdev.type == "cpu" and head_w is self.wte.weight)
            x = F.embedding(idx.to(wdev), self.wte.weight, sparse=sparse_input)
            if x.device != dev: x = x.to(dev)
        if ENGRAM_ACTIVE:
            eng = self.engram(idx)
            if eng.dtype != x.dtype: eng = eng.to(x.dtype)
            x = x + eng
        return x

    def run_blocks(self, x, start=0, stop=None, use_chunked=True, use_ckpt=True, stream_dtype=None):
        """Blocks ``[start, stop)``. The SOLO/MOSAIC paradigms train a slice at a time."""
        dev = self.main_device
        stop = len(self.blocks) if stop is None else min(int(stop), len(self.blocks))
        if dev.type == 'cpu': cos, sin = self.freqs_cos_cpu, self.freqs_sin_cpu
        else: cos, sin = self.freqs_cos_main, self.freqs_sin_main
        for i in range(max(0, int(start)), stop):
            block = self.blocks[i]
            if dev.type == 'cpu' or i in self.gpu_layer_set:
                if use_ckpt: x = checkpoint(block, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
                else: x = block(x, cos, sin, use_chunked)
            else:
                if getattr(self, 'cache_streamed_params', False):
                    params = _streamed_block_params(block, dev, stream_dtype)
                    x = checkpoint(_streamed_block_cached, block, params, dev, stream_dtype, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
                else:
                    x = checkpoint(_streamed_block, block, dev, stream_dtype, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False)
        return x

    def forward_features(self, idx, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
        x = self.embed(idx, head_w=head_w)
        return self.ln_f(self.run_blocks(x, use_chunked=use_chunked, use_ckpt=use_ckpt, stream_dtype=stream_dtype))

    def forward(self, idx, use_chunked=True, use_ckpt=True): return F.linear(self.forward_features(idx, use_chunked, use_ckpt), self.head_weight())

    def load_base_weights(self, fw):
        ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw; o = 0
        lora = _lora_layers(self)
        for n, p in self.named_parameters():
            if _is_server_param(n, lora):
                s = 1
                for d in p.shape: s *= int(d)
                src = ft[o:o + s].view(p.shape)
                if p.device.type == 'privateuseone':
                    src = src.to(device='cpu', dtype=p.dtype).contiguous(); src = src.to(device=p.device)
                elif p.device.type != 'cpu':
                    src = src.to(device=p.device, dtype=p.dtype)
                # copy_ converts directly into an existing CPU parameter. A separate
                # FP32 conversion of the tied vocabulary weight costs ~889 MiB here.
                p.data.copy_(src); o += s


# ===========================================================================
# Dormant Crowd-v1.7 Model Implementation (6 + 8x2 + 6, d_ff=4352, 65k vocab)
#
# Activated ONLY when the coordinator serves `modelVersion == "v1.7"` (or
# `modelConfig.architecture == "CrowdV17"`). Completely dormant on v1.6.
#
# Preserves 100% exact HF CrowdV17ForCausalLM parameter order (285 core tensors,
# 661,049,233 core params + 683,593 x 512 Engram table) and deterministic math,
# with four pure-systems speed optimizations:
#   1. Exact pure-matmul block triangular inversion + combined [w, u] RHS matmul
#      + cached causal masks in pure-PyTorch DeltaNet (torch.compile-safe)
#   2. Fused QKV+G / alpha+beta / Full-GQA QKV / SwiGLU gate+up GEMMs (exact HF
#      parameter names & flat offsets preserved)
#   3. Budget-aware selective activation checkpointing (N out of 28 effective blocks)
#   4. Un-checkpointed chunked cross-entropy when VRAM headroom allows
# ===========================================================================

_V17_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")

try:
    _v17_dynamo_disable = torch._dynamo.disable
except Exception:
    def _v17_dynamo_disable(fn):
        return fn


@_v17_dynamo_disable
def _v17_run_fla_gated_delta_rule(q, k, v, g, beta):
    """Fused fla-core Triton chunk_gated_delta_rule with automatic safe fallback."""
    global _FLA_DELTANET_FAILED
    if not _v17_fla_compatible_for_device(q.device):
        return None
    try:
        out, _ = _fla_chunk_gated_delta_rule(
            q, k, v, g, beta,
            scale=1.0,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
        )
        return out
    except Exception:
        _FLA_DELTANET_FAILED = True
        return None


class _v17_RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x, scale_mod=None):
        w = self.weight if scale_mod is None else (self.weight * (1.0 + scale_mod.reshape(-1)))
        if _V17_HAS_FUSED_RMS_NORM and x.device.type != "privateuseone":
            return F.rms_norm(x, (x.shape[-1],), w.to(x.dtype), self.eps)
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * w.to(x.dtype)


def _v17_build_rope_tables(max_seq, head_dim, base=50000.0, device=None):
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, int(head_dim), 2, dtype=torch.float32, device=device) / float(head_dim)))
    t = torch.arange(int(max_seq), dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def _v17_apply_rope(x, cos, sin, pos_offset=0):
    t = x.shape[2]
    c = cos[:, :, pos_offset:pos_offset + t, :].to(x.dtype)
    s = sin[:, :, pos_offset:pos_offset + t, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def _v17_invert_unit_lower_tri(a_mat):
    """Exact recursive block inversion for power-of-2 unit lower-triangular matrices.

    For ``L = [[L11, 0], [L21, L22]]``, ``L^{-1} = [[L11^{-1}, 0], [-L22^{-1} L21 L11^{-1}, L22^{-1}]]``.
    6 pure batched matmuls for cs=64 with zero ``solve_triangular`` graph breaks and
    float32 parity (~6e-8 max diff vs ``torch.linalg.solve_triangular``).
    """
    cs = a_mat.shape[-1]
    if cs <= 1:
        return a_mat
    if (cs & (cs - 1)) != 0:
        eye = torch.eye(cs, device=a_mat.device, dtype=a_mat.dtype)
        return torch.linalg.solve_triangular(a_mat, eye.expand_as(a_mat), upper=False, unitriangular=True)
    orig_shape = a_mat.shape
    a_flat = a_mat.reshape(-1, cs, cs)
    n_batch = a_flat.shape[0]
    n2 = cs // 2
    # Zero-copy diagonal block extraction (no multi-axis integer indexing: DirectML/MPS/XPU-safe)
    blocks = a_flat.view(n_batch, n2, 2, n2, 2).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
    # 2x2 unit lower-triangular inverse: [[1, 0], [c, 1]]^{-1} = [[1, 0], [-c, 1]]
    inv_2 = blocks.clone()
    inv_2[..., 1, 0] = -blocks[..., 1, 0]
    inv = inv_2
    bsz = 2
    while bsz < cs:
        nb = cs // (2 * bsz)
        d0 = inv[:, 0::2]
        d1 = inv[:, 1::2]
        a_view = a_flat.view(n_batch, nb, 2, bsz, nb, 2, bsz)
        l21 = a_view[:, :, 1, :, :, 0, :].diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
        off = -torch.matmul(torch.matmul(d1, l21), d0)
        z = torch.zeros_like(d0)
        top = torch.cat((d0, z), dim=-1)
        bot = torch.cat((off, d1), dim=-1)
        inv = torch.cat((top, bot), dim=-2)
        bsz *= 2
    return inv.squeeze(1).reshape(orig_shape)


class _v17_StreamedCrossEntropyZ(torch.autograd.Function):
    """Streamed CPU-weight FP32 Cross-Entropy + Z-loss for 2 GiB low-VRAM GPUs (MX250).

    Streams ``rows`` vocab rows from CPU RAM to GPU per block (~3 MiB peak VRAM) while
    computing exact CE + Z-loss and exact input/weight gradients.
    """
    @staticmethod
    def forward(ctx, hidden, weight, targets, z_weight, rows):
        x = hidden.reshape(-1, hidden.shape[-1])
        y = targets.reshape(-1).to(x.device)
        n = len(y)
        valid = (y != -100)
        valid_f = valid.to(torch.float32)
        valid_count = int(valid.sum().item())
        indices = torch.arange(n, device=x.device)
        acc_dtype = torch.float32 if x.device.type in ("mps", "privateuseone") else torch.float64
        log_z = torch.full((n,), -torch.inf, dtype=acc_dtype, device=x.device)
        selected = torch.zeros(n, dtype=torch.float32, device=x.device)
        for start in range(0, len(weight), rows):
            block = weight[start:start + rows].to(device=x.device, dtype=x.dtype)
            scores = F.linear(x, block).float()
            local = y - start
            in_block = valid & (local >= 0) & (local < len(block))
            selected = torch.where(in_block, scores[indices, local.clamp(0, len(block) - 1)], selected)
            log_z = torch.logaddexp(log_z, torch.logsumexp(scores, dim=1).to(acc_dtype))
            del block, scores
        log_z_f = log_z.float()
        ctx.rows = int(rows)
        ctx.z_weight = float(z_weight)
        ctx.valid_count = valid_count
        ctx.save_for_backward(hidden, weight, y, log_z_f)
        if valid_count <= 0:
            return torch.zeros((), dtype=torch.float32, device=x.device)
        ce_sum = ((log_z_f - selected) * valid_f).sum()
        if z_weight > 0.0:
            ce_sum = ce_sum + float(z_weight) * (log_z_f.pow(2) * valid_f).sum()
        return ce_sum / float(valid_count)

    @staticmethod
    def backward(ctx, grad_loss):
        hidden, weight, y, log_z = ctx.saved_tensors
        x = hidden.reshape(-1, hidden.shape[-1])
        n = len(y)
        valid = (y != -100)
        valid_f = valid.to(torch.float32)
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        if ctx.valid_count <= 0:
            return (dx.reshape_as(hidden) if dx is not None else None), dw, None, None, None
        indices = torch.arange(n, device=x.device)
        scale = (grad_loss.float() / float(ctx.valid_count)) * valid_f
        p_mult = 1.0 + 2.0 * ctx.z_weight * log_z if ctx.z_weight > 0.0 else None
        for start in range(0, len(weight), ctx.rows):
            block = weight[start:start + ctx.rows].to(device=x.device, dtype=x.dtype)
            ds = F.linear(x, block).float().sub_(log_z[:, None]).exp_()
            if p_mult is not None:
                ds.mul_(p_mult[:, None])
            local = y - start
            in_block = valid & (local >= 0) & (local < len(block))
            ds[indices, local.clamp(0, len(block) - 1)] -= in_block.to(torch.float32)
            ds.mul_(scale[:, None])
            ds_cast = ds.to(x.dtype)
            if dx is not None:
                dx.addmm_(ds_cast, block)
            if dw is not None:
                dw[start:start + len(block)].copy_((ds_cast.T @ x).to(weight.device, dtype=weight.dtype))
            del block, ds, ds_cast
        return (dx.reshape_as(hidden) if dx is not None else None), dw, None, None, None


def _v17_ce_z_chunk(h_chunk, weight, t_chunk, z_weight):
    logits = _head_linear(h_chunk.to(weight.dtype), weight)
    logits_f = logits.float()
    loss = F.cross_entropy(logits_f, t_chunk, ignore_index=-100, reduction="sum")
    if z_weight > 0.0:
        valid = (t_chunk != -100).to(torch.float32)
        z = logits_f.logsumexp(dim=-1).pow(2)
        loss = loss + z_weight * (z * valid).sum()
    return loss


def _v17_chunked_cross_entropy(h, weight, targets, z_weight=0.0, chunk_tokens=1024, use_checkpoint=True):
    """Exact Cross-Entropy (+ optional Z-loss) over token chunks without full [B, T, V] logits."""
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)
    step = max(32, int(chunk_tokens))
    total = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n_tok, step):
        end = min(start + step, n_tok)
        hc = h_flat[start:end]
        tc = t_flat[start:end]
        if use_checkpoint and h.requires_grad:
            c_loss = checkpoint(_v17_ce_z_chunk, hc, weight, tc, float(z_weight), use_reentrant=False, preserve_rng_state=False)
        else:
            c_loss = _v17_ce_z_chunk(hc, weight, tc, float(z_weight))
        total = total + c_loss.float()
    return torch.where(valid_count > 0, total / denom, torch.zeros_like(total))


class _v17_LoopConditioner(nn.Module):
    def __init__(self, max_loops, hidden_size, eps=1e-6):
        super().__init__()
        self.loop_emb = nn.Parameter(torch.zeros(int(max_loops), 1, 1, int(hidden_size)))
        self.loop_norm = _v17_RMSNorm(hidden_size, eps=eps)
        self.loop_alpha = nn.Parameter(torch.full((int(max_loops),), 0.8))


class _v17_ExitMTPHead(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.norm_h = _v17_RMSNorm(hidden_size, eps=eps)
        self.norm_e = _v17_RMSNorm(hidden_size, eps=eps)
        self.proj = nn.Linear(2 * int(hidden_size), int(hidden_size), bias=False)
        self.out_norm = _v17_RMSNorm(hidden_size, eps=eps)

    def forward(self, h, next_emb):
        fused = torch.cat((self.norm_h(h), self.norm_e(next_emb)), dim=-1)
        return self.out_norm(h + self.proj(fused))


class _v17_CompactEngramTable(nn.Module):
    """Causal 2/3-gram Engram table (sparse CPU-offloadable table + GPU norm/proj/gate)."""

    def __init__(self, buckets, engram_dim, hidden_size, eps=1e-6, device=None, table_device=None):
        super().__init__()
        self.buckets = int(buckets)
        self.engram_dim = int(engram_dim)
        self.hidden_size = int(hidden_size)
        self.device = device or torch.device("cpu")
        self.table_device = torch.device(table_device or "cpu")
        rows = self.buckets if (ENGRAM_ACTIVE and self.buckets > 0) else 1
        self.table = nn.Embedding(rows, self.engram_dim, sparse=True)
        if self.table.weight.device != self.table_device and self.table.weight.device.type != "meta":
            self.table = self.table.to(self.table_device)
        self.norm = _v17_RMSNorm(self.engram_dim, eps=eps)
        self.proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            nn.init.normal_(self.table.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.gate)

    def forward(self, input_ids, target_dtype):
        if self.table.num_embeddings <= 1 or self.buckets <= 0:
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], self.hidden_size,
                               device=self.device, dtype=target_dtype)
        tdev = self.table.weight.device
        ids_i64 = input_ids.detach().to(device=tdev, dtype=torch.int64)
        bsz, seqlen = ids_i64.shape
        prefix = torch.zeros((bsz, 2), dtype=torch.int64, device=tdev)
        full = torch.cat((prefix, ids_i64), dim=1)
        prev1 = full[:, 1:-1]
        prev2 = full[:, :-2]
        h2 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761)) % self.buckets
        h3 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) % self.buckets
        both = torch.cat((h2.reshape(-1), h3.reshape(-1)), dim=0)
        uq, inv = torch.unique(both, return_inverse=True)
        cr = self.table(uq)
        n = bsz * seqlen
        # Same values as cr[inv], whose CPU backward adds repeated rows across threads in
        # arbitrary order; F.embedding accumulates in a fixed deterministic order (see #367).
        gathered = F.embedding(inv, cr)
        e = 0.5 * (gathered[:n] + gathered[n:]).view(bsz, seqlen, self.engram_dim)
        e = e.to(device=self.device, dtype=target_dtype)
        return torch.tanh(self.gate).to(target_dtype) * self.proj(self.norm(e))


class _v17_GatedDeltaNetAttention(nn.Module):
    """Exact Chunkwise-Parallel Gated DeltaNet with fused GEMMs and pure-matmul block inverse."""

    def __init__(self, cfg, deltanet_kernel="auto"):
        super().__init__()
        d = int(cfg["dim"])
        self.num_heads = int(cfg["nHeads"])
        self.head_dim = int(cfg["headDim"])
        self.inner_dim = self.num_heads * self.head_dim
        self.chunk_size = max(16, int(cfg.get("deltanetChunkSize", 64)))
        self.deltanet_kernel = str(deltanet_kernel or "auto").strip().lower()

        self.q_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(d, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(d, self.num_heads, bias=True)
        self.o_norm = _v17_RMSNorm(self.head_dim, eps=float(cfg.get("rmsNormEps", 1e-6)))
        self.proj = nn.Linear(self.inner_dim, d, bias=False)

        with torch.no_grad():
            nn.init.constant_(self.alpha_proj.bias, 2.8)
            nn.init.constant_(self.beta_proj.bias, -1.6)
        self._mask_cache = {}

    def _get_masks(self, cs, device):
        key = (int(cs), device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        # Float 0/1 masks instead of bool torch.where: faster and universally safe on DirectML/MPS/XPU
        strict_lower = torch.tril(torch.ones((cs, cs), dtype=torch.float32, device=device), diagonal=-1)
        causal_mask = torch.tril(torch.ones((cs, cs), dtype=torch.float32, device=device), diagonal=0)
        eye = torch.eye(cs, device=device, dtype=torch.float32)
        res = (strict_lower, causal_mask, eye)
        if not _torch_is_compiling():
            self._mask_cache[key] = res
        return res

    def forward(self, h):
        b, t, _ = h.shape
        nh, hd = self.num_heads, self.head_dim
        orig_dtype = h.dtype

        # Fused QKV+G and alpha+beta GEMMs (skip temp weight concat on DirectML / 2 GiB low-VRAM)
        low_mem = (h.device.type == "privateuseone") or (_MX250_ATTN_DEVICE is not None and h.device == _MX250_ATTN_DEVICE)
        if low_mem:
            q_raw, k_raw, v_raw, g_raw = self.q_proj(h), self.k_proj(h), self.v_proj(h), self.g_proj(h)
            a_raw, b_raw = self.alpha_proj(h), self.beta_proj(h)
        else:
            qkvg_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight), dim=0)
            q_raw, k_raw, v_raw, g_raw = F.linear(h, qkvg_w).split(self.inner_dim, dim=-1)
            ab_w = torch.cat((self.alpha_proj.weight, self.beta_proj.weight), dim=0)
            ab_b = torch.cat((self.alpha_proj.bias, self.beta_proj.bias), dim=0)
            a_raw, b_raw = F.linear(h, ab_w, ab_b).split(nh, dim=-1)

        # Optional fused fla-core Triton path:
        # - deltanet_kernel == "fla" (explicit cohort target): STRICT — never silently fall back
        #   to pure-PyTorch mid-round (would diverge from fla cohort peers on cross-check).
        # - deltanet_kernel == "auto" (non-cohort / solo): try fla, fall back to pure-PyTorch.
        # - deltanet_kernel == "torch": always run deterministic pure-PyTorch.
        strict_fla = (self.deltanet_kernel == "fla")
        want_fla = (self.deltanet_kernel in ("fla", "auto"))
        fla_dtype = (
            torch.get_autocast_dtype("cuda")
            if (h.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else orig_dtype
        )
        if want_fla and fla_dtype in (torch.bfloat16, torch.float16) and _v17_fla_compatible_for_device(h.device):
            q_f = F.normalize(q_raw.view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            k_f = F.normalize(k_raw.view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            v_f = v_raw.view(b, t, nh, hd).to(fla_dtype).contiguous()
            g_f = F.logsigmoid(a_raw.float()).clamp_min(-8.0).contiguous()
            beta_f = torch.sigmoid(b_raw.float()).to(fla_dtype).contiguous()
            o_fla = _v17_run_fla_gated_delta_rule(q_f, k_f, v_f, g_f, beta_f)
            if o_fla is not None:
                g_out_f = F.silu(g_raw.view(b, t, nh, hd))
                out_f = self.o_norm(o_fla.to(orig_dtype)) * g_out_f.to(orig_dtype)
                return self.proj(out_f.reshape(b, t, self.inner_dim))
            if strict_fla:
                raise CohortKernelAbort("fla-core DeltaNet kernel failed inside a 'fla' cohort; aborting round to preserve cross-check parity (rejoining next round as 'torch').")
        elif strict_fla:
            if fla_dtype in (torch.bfloat16, torch.float16):
                global _FLA_DELTANET_FAILED
                _FLA_DELTANET_FAILED = True
            raise CohortKernelAbort(f"Cohort requires 'fla' DeltaNet kernel, but fla is unavailable/incompatible for dtype={fla_dtype} on {h.device}; rejoining next round as 'torch'.")

        # Universal deterministic pure-PyTorch chunkwise WY recurrence (FP32 internal state)
        q = F.normalize(q_raw.view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = v_raw.view(b, t, nh, hd).transpose(1, 2).float()
        g_out = F.silu(g_raw.view(b, t, nh, hd).transpose(1, 2))
        log_alpha = F.logsigmoid(a_raw.transpose(1, 2).float()).clamp_min(-8.0)
        beta = torch.sigmoid(b_raw.transpose(1, 2).float())

        cs = min(self.chunk_size, t)
        pad = (cs - (t % cs)) % cs
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            beta = F.pad(beta, (0, pad))

        t_pad = q.shape[2]
        n_chunks = t_pad // cs
        q = q.view(b, nh, n_chunks, cs, hd)
        k = k.view(b, nh, n_chunks, cs, hd)
        v = v.view(b, nh, n_chunks, cs, hd)
        la = log_alpha.view(b, nh, n_chunks, cs)
        bt = beta.view(b, nh, n_chunks, cs)

        g_cum = la.cumsum(dim=-1)
        g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(-20.0, 20.0)
        strict_lower, causal_mask, eye = self._get_masks(cs, h.device)
        g_diff_exp = g_diff.exp()
        decay_strict = g_diff_exp * strict_lower
        decay_causal = g_diff_exp * causal_mask

        kk = torch.matmul(k, k.transpose(-1, -2))
        a_mat = eye + bt.unsqueeze(-1) * decay_strict * kk

        # Exact pure-matmul block inverse + single combined [w, u] batched GEMM
        a_inv = _v17_invert_unit_lower_tri(a_mat)
        rhs_w = (bt * g_cum.exp()).unsqueeze(-1) * k
        rhs_u = bt.unsqueeze(-1) * v
        wu = torch.matmul(a_inv, torch.cat((rhs_w, rhs_u), dim=-1))
        w_all, u_all = wu.split(hd, dim=-1)

        qk_causal = torch.matmul(q, k.transpose(-1, -2)) * decay_causal
        q_scaled = q * g_cum.exp().unsqueeze(-1)
        g_end = g_cum[..., -1:]
        k_decay_end = k * (g_end - g_cum).clamp(-20.0, 20.0).exp().unsqueeze(-1)
        chunk_decay = g_end.squeeze(-1).exp()

        state = torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
        outs = []
        for idx in range(n_chunks):
            u_adj = u_all[:, :, idx] - torch.matmul(w_all[:, :, idx], state)
            o_chunk = torch.matmul(q_scaled[:, :, idx], state) + torch.matmul(qk_causal[:, :, idx], u_adj)
            outs.append(o_chunk)
            state = state * chunk_decay[:, :, idx, None, None] + torch.matmul(
                k_decay_end[:, :, idx].transpose(-1, -2), u_adj
            )

        out = torch.cat(outs, dim=2)[:, :, :t, :]
        out = self.o_norm(out.to(orig_dtype)) * g_out.to(orig_dtype)
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, self.inner_dim))


class _v17_Block(nn.Module):
    """Hybrid Crowd-v1.7 block (Full GQA + Value Residual OR Gated DeltaNet) with fused GEMMs."""

    def __init__(self, cfg, is_core=False, accept_value_residual=False, use_deltanet=False, deltanet_kernel="auto"):
        super().__init__()
        d = int(cfg["dim"])
        h_mlp = int(cfg.get("mlpHidden", 4352))
        eps = float(cfg.get("rmsNormEps", 1e-6))
        self.is_core = bool(is_core)
        self.use_deltanet = bool(use_deltanet)
        self.num_heads = int(cfg["nHeads"])
        self.num_kv_heads = int(cfg["nKvHeads"])
        self.head_dim = int(cfg["headDim"])
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.mlp_hidden = h_mlp
        self.accept_value_residual = bool(accept_value_residual and cfg.get("useValueResidual", True) and not self.use_deltanet)

        # Register parameters/submodules in exact HF CrowdV17Block order!
        self.norm1 = _v17_RMSNorm(d, eps=eps)
        self.norm2 = _v17_RMSNorm(d, eps=eps)

        if self.is_core and cfg.get("useLoopFilm", True):
            max_loops = int(cfg.get("maxLoops", 3))
            self.loop_film_attn = nn.Parameter(torch.zeros(max_loops, 1, 1, d))
            self.loop_film_mlp = nn.Parameter(torch.zeros(max_loops, 1, 1, d))
        else:
            self.loop_film_attn = None
            self.loop_film_mlp = None

        if self.use_deltanet:
            self.deltanet = _v17_GatedDeltaNetAttention(cfg, deltanet_kernel=deltanet_kernel)
            self.q_proj = self.k_proj = self.v_proj = self.o_proj = None
            self.q_norm = self.k_norm = None
            self.v_res_alpha = None
        else:
            self.deltanet = None
            self.q_proj = nn.Linear(d, self.q_dim, bias=False)
            self.k_proj = nn.Linear(d, self.kv_dim, bias=False)
            self.v_proj = nn.Linear(d, self.kv_dim, bias=False)
            self.o_proj = nn.Linear(self.q_dim, d, bias=False)
            self.q_norm = _v17_RMSNorm(self.head_dim, eps=eps) if cfg.get("qkNorm", True) else None
            self.k_norm = _v17_RMSNorm(self.head_dim, eps=eps) if cfg.get("qkNorm", True) else None
            self.v_res_alpha = nn.Parameter(torch.tensor(0.5)) if self.accept_value_residual else None

        self.gate_proj = nn.Linear(d, h_mlp, bias=False)
        self.up_proj = nn.Linear(d, h_mlp, bias=False)
        self.down_proj = nn.Linear(h_mlp, d, bias=False)

    def forward(self, x, cos, sin, loop_idx=-1, v0=None, return_v=False):
        s1 = self.loop_film_attn[loop_idx] if (self.loop_film_attn is not None and loop_idx >= 0) else None
        h = self.norm1(x, scale_mod=s1)
        v_raw = None

        if self.use_deltanet:
            x = x + self.deltanet(h)
        else:
            b, t, _ = h.shape
            low_mem = (h.device.type == "privateuseone") or (_MX250_ATTN_DEVICE is not None and h.device == _MX250_ATTN_DEVICE)
            if low_mem:
                q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
            else:
                qkv_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
                q, k, v = F.linear(h, qkv_w).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.q_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)
            q = _v17_apply_rope(q, cos, sin, pos_offset=0)
            k = _v17_apply_rope(k, cos, sin, pos_offset=0)
            if return_v:
                v_raw = v
            if self.v_res_alpha is not None and v0 is not None:
                lam = torch.sigmoid(self.v_res_alpha).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            if q.dtype != v.dtype or k.dtype != v.dtype:
                q, k = q.to(v.dtype), k.to(v.dtype)
            # Reuse CrowdGPT's tuned attention dispatcher (Flash/SDPA/MLX Metal/ROCm/DirectML)
            name = _attention_kernel(q.device)
            if _torch_is_compiling():
                attn = _ATTN_KERNELS[name](q, k, v)
            else:
                try:
                    attn = _ATTN_KERNELS[name](q, k, v)
                except (TypeError, NotImplementedError, RuntimeError) as exc:
                    if _is_oom(exc) or name == "legacy":
                        raise
                    nxt = _attn_demote(q.device, name, exc)
                    if nxt is None:
                        raise
                    attn = _ATTN_KERNELS[nxt](q, k, v)
            x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, t, self.q_dim))

        s2 = self.loop_film_mlp[loop_idx] if (self.loop_film_mlp is not None and loop_idx >= 0) else None
        h2 = self.norm2(x, scale_mod=s2)
        low_mem = (h2.device.type == "privateuseone") or (_MX250_ATTN_DEVICE is not None and h2.device == _MX250_ATTN_DEVICE)
        if low_mem:
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        else:
            # Fused SwiGLU gate+up GEMM (1 matmul instead of 2)
            gu_w = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            gate, up = F.linear(h2, gu_w).split(self.mlp_hidden, dim=-1)
            x = x + self.down_proj(F.silu(gate) * up)
        return x, v_raw


def _v17_streamed_block(block, dev, dtype, x, cos, sin, loop_idx, v0, return_v):
    params = _streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))
    return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))


def _v17_streamed_block_cached(block, params, dev, dtype, x, cos, sin, loop_idx, v0, return_v):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))
    return torch.func.functional_call(block, params, (x, cos, sin, loop_idx, v0, return_v))


def _v17_plan_placement(cfg, device, backend_name, budget_gb, bs=1, sl=4096,
                        u8=False, loss_chunk=1024, act_bytes=None, offload=False):
    """VRAM placement planner for Crowd-v1.7 (20 physical blocks + 65k tied embedding)."""
    n_phys = int(cfg.get("numEntryLayers", 6)) + int(cfg.get("numCoreLayers", 8)) + int(cfg.get("numExitLayers", 6))
    n_eff = int(cfg.get("effectiveLayers") or (
        int(cfg.get("numEntryLayers", 6))
        + int(cfg.get("numCoreLayers", 8)) * int(cfg.get("numLoops", 2))
        + int(cfg.get("numExitLayers", 6))
    ))
    lc = int(cfg.get("chunkedCeTokens", loss_chunk) or loss_chunk)
    if backend_name == "ROCM":
        lc = min(lc, 512)
    if device is None or device.type == "cpu":
        return False, 0, min(lc, 256)
    GB = 1024 ** 3
    d = int(cfg["dim"]); h_mlp = int(cfg.get("mlpHidden", 4352)); vocab = int(cfg["vocabSize"])
    cd = act_bytes if act_bytes is not None else (2 if device.type in ("cuda", "xpu") else 4)
    budget = int(max(0.0, float(budget_gb)) * GB)
    opt_b = 0 if offload else (2 if u8 else 8)
    per_block = d * h_mlp * 3 + d * d * 4  # ~29.5M params/block average
    head_params = vocab * d                # ~100.7M params (2.3x smaller than v1.6)
    extra_params = d * d * 2 + d * int(cfg.get("engramDim", 512))  # mtp_head + engram.proj
    blk_res = per_block * (4 + 4 + opt_b)
    head_res = head_params * (4 + 4 + opt_b)
    extra_res = extra_params * (4 + 4 + opt_b)
    head_stream = head_params * cd * 2

    def fixed_cost(chunk_tok):
        return (
            n_eff * bs * sl * d * cd
            + bs * sl * (d * 10 + h_mlp * 2) * cd
            + per_block * cd * 2
            + extra_res
            + chunk_tok * vocab * 4 * 2
            + int(ALLOCATOR_RESERVE_GB * GB)
        )

    while lc > 128 and budget - fixed_cost(lc) <= head_stream:
        lc //= 2
    remaining = budget - fixed_cost(lc)
    head_gpu, n = False, 0
    if remaining > head_stream:
        n = max(0, min(n_phys, int((remaining - head_stream) // blk_res)))
        if n == n_phys and remaining >= n_phys * blk_res + head_res:
            head_gpu = True
        elif remaining >= head_res + blk_res:
            n = max(0, min(n_phys - 1, int((remaining - head_res) // blk_res)))
            head_gpu = True
    if backend_name == "DIRECTML":
        head_gpu, n = False, min(n, 2)
    return head_gpu, n, lc


def _v17_initial_ckpt_plan(cfg, is_cpu, gpu_layers, n_phys, n_eff, head_on_gpu, engram_on_gpu,
                           bs, sl, u8, act_bytes, offload, budget_gb):
    """Budget-aware selective activation checkpointing + un-checkpointed CE decision.

    Returns ``(ckpt_blocks, use_loss_ckpt)`` where ``ckpt_blocks`` in ``[0, n_eff]`` is how
    many effective blocks use activation checkpointing (0 = no recomputation on 24GB+,
    partial on 12-16GB, n_eff = full checkpointing on <=8GB/streamed).
    """
    if is_cpu or int(gpu_layers) < n_phys or not head_on_gpu or engram_on_gpu:
        return n_eff, True
    try:
        GB = 1024 ** 3
        d = int(cfg["dim"]); h_mlp = int(cfg.get("mlpHidden", 4352)); vocab = int(cfg["vocabSize"])
        cd = int(act_bytes or 2)
        opt_b = 0 if offload else (2 if u8 else 8)
        # Total resident core weights + grads + optimizer + reserve
        total_core = 661_049_233 if (d == 1536 and vocab == 65536) else (
            vocab * d + n_phys * (d * h_mlp * 3 + d * d * 4) + d * d * 2
        )
        base_bytes = (
            total_core * (4 + 4 + opt_b)
            + n_eff * bs * sl * d * cd
            + int(ALLOCATOR_RESERVE_GB * GB)
        )
        spare = int(max(0.0, float(budget_gb)) * GB) - base_bytes
        if spare <= 0:
            return n_eff, True
        # First check un-checkpointed CE (both main CE + training-only MTP CE hold logits and
        # backward buffers live simultaneously when loss_ckpt=False).
        ce_mult = 2.5 if float(cfg.get("mtpWeight", 0.2) or 0.0) > 0.0 else 1.5
        ce_extra = int(ce_mult * bs * sl * vocab * 4)
        use_loss_ckpt = spare <= ce_extra
        if not use_loss_ckpt:
            spare -= ce_extra
        # Then budget how many effective blocks can skip recomputation. CrowdV17's 4096-ctx
        # fused QKV/SwiGLU + FP32 Gated DeltaNet intermediates use ~2.5x the base estimate.
        per_eff_block = int(2.5 * bs * sl * (10 * d + 2 * h_mlp) * cd)
        unckpt = max(0, min(n_eff, int(spare // max(1, per_eff_block))))
        ckpt_blocks = max(0, n_eff - unckpt)
        return ckpt_blocks, use_loss_ckpt
    except Exception:
        return n_eff, True


class CrowdV17(nn.Module):
    """Dormant Crowd-v1.7 model (6 + 8x2 + 6, d_ff=4352, Gated DeltaNet, 2/3-gram Engram on layer 2, MTP)."""

    _is_crowd_v17 = True

    def __init__(self, bn, device, model_cfg=None, gpu_layers=None, bs=1, sl=4096,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False,
                 optim_offload=False, deltanet_kernel=None):
        super().__init__()
        cfg = dict(model_cfg or {})
        cfg.setdefault("vocabSize", 65536)
        cfg.setdefault("dim", 1536)
        cfg.setdefault("numEntryLayers", 6)
        cfg.setdefault("numCoreLayers", 8)
        cfg.setdefault("numExitLayers", 6)
        cfg.setdefault("numLoops", 2)
        cfg.setdefault("maxLoops", 3)
        cfg.setdefault("nHeads", 16)
        cfg.setdefault("nKvHeads", 4)
        cfg.setdefault("headDim", 96)
        cfg.setdefault("maxSeqLen", 4096)
        cfg.setdefault("mlpHidden", 4352)
        cfg.setdefault("ropeTheta", 50000.0)
        cfg.setdefault("rmsNormEps", 1e-6)
        cfg.setdefault("qkNorm", True)
        cfg.setdefault("useLoopFilm", True)
        cfg.setdefault("useValueResidual", True)
        cfg.setdefault("useDeltanet", True)
        cfg.setdefault("deltanetFullEvery", 4)
        cfg.setdefault("deltanetChunkSize", 64)
        cfg.setdefault("mtpWeight", 0.2)
        cfg.setdefault("zLossWeight", 1e-4)
        cfg.setdefault("chunkedCeTokens", 1024)
        cfg.setdefault("engramBuckets", 683593)
        cfg.setdefault("engramDim", 512)
        cfg.setdefault("engramLayer", 2)
        cfg.setdefault("weightTying", True)

        self.model_cfg = cfg
        self.vocab_size = int(cfg["vocabSize"])
        self.hidden_size = int(cfg["dim"])
        self.num_entry_layers = int(cfg["numEntryLayers"])
        self.num_core_layers = int(cfg["numCoreLayers"])
        self.num_exit_layers = int(cfg["numExitLayers"])
        self.num_loops = max(1, min(int(cfg["numLoops"]), int(cfg["maxLoops"])))
        self.max_loops = int(cfg["maxLoops"])
        self.n_layers = self.num_entry_layers + self.num_core_layers + self.num_exit_layers
        self.effective_layers = self.num_entry_layers + self.num_core_layers * self.num_loops + self.num_exit_layers
        self.engram_layer = max(1, min(self.num_entry_layers, int(cfg.get("engramLayer", 2))))
        self.mtp_weight = float(cfg.get("mtpWeight", 0.2))
        self.z_loss_weight = float(cfg.get("zLossWeight", 1e-4))
        self.chunked_ce_tokens = int(cfg.get("chunkedCeTokens", 1024))
        self.deltanet_kernel = str(deltanet_kernel or _detect_deltanet_kernel(device)).strip().lower()

        self.main_device = device
        self.accel_device = device
        self.cpu_device = torch.device("cpu")
        self.backend_name = bn
        is_cpu = (device is None) or (device.type == "cpu")

        _u8 = u8_override if u8_override is not None else (
            has_bitsandbytes() and device is not None and device.type in ("cuda",))
        if gpu_layers is None:
            head_gpu, gpu_layers, self.loss_chunk_hint = _v17_plan_placement(
                cfg, device, bn, _placement_budget_gb(), bs=bs, sl=sl,
                u8=_u8, act_bytes=act_bytes_override, offload=optim_offload,
            )
        else:
            head_gpu = int(gpu_layers) >= self.n_layers
            self.loss_chunk_hint = self.chunked_ce_tokens

        self.gpu_layers = 0 if is_cpu else max(0, min(self.n_layers, int(gpu_layers)))
        self.gpu_layer_set = set(range(self.gpu_layers))
        self.head_on_gpu = bool(head_gpu) and not is_cpu and not bool(force_head_cpu)
        self.optim_offload = bool(optim_offload) and not is_cpu
        self.cache_streamed_params = False
        _eng_u8 = u8_override if u8_override is not None else _optimizer_8bit_available(bn)
        self.engram_on_gpu = _engram_gpu_enabled(bn, device, bs, sl, _eng_u8) if ENGRAM_ACTIVE else False
        self.engram_device = device if self.engram_on_gpu else self.cpu_device

        self.ckpt_blocks, self.use_loss_ckpt = _v17_initial_ckpt_plan(
            cfg, is_cpu, self.gpu_layers, self.n_layers, self.effective_layers,
            self.head_on_gpu, self.engram_on_gpu, bs, sl, _u8,
            act_bytes_override if act_bytes_override is not None else (2 if not is_cpu else 4),
            self.optim_offload, memory_config.get("ram_gb", 0.0),
        )
        self.use_ckpt = self.ckpt_blocks > 0
        if not is_cpu:
            log.info(f"[CrowdV17] 6+8x2+6 (20 phys -> {self.effective_layers} eff), d_ff={cfg['mlpHidden']}, "
                     f"engram_layer={self.engram_layer}, deltanet={self.deltanet_kernel}, "
                     f"resident={self.gpu_layers}/{self.n_layers}, head_gpu={self.head_on_gpu}, "
                     f"ckpt={self.ckpt_blocks}/{self.effective_layers}, loss_ckpt={self.use_loss_ckpt}")

        # Exact HF CrowdV17ForCausalLM module registration order (285 core tensors, 661,049,233 params):
        # 1. Leading tied token embedding (strictly index 0!)
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        # 2. Entry, 3:1 Hybrid Core, and Exit blocks
        dn_every = max(1, int(cfg.get("deltanetFullEvery", 4)))
        use_dn = bool(cfg.get("useDeltanet", True))
        self.entry_blocks = nn.ModuleList([
            _v17_Block(cfg, is_core=False, accept_value_residual=(i > 0), use_deltanet=False,
                       deltanet_kernel=self.deltanet_kernel)
            for i in range(self.num_entry_layers)
        ])
        self.core_blocks = nn.ModuleList([
            _v17_Block(cfg, is_core=True, accept_value_residual=True,
                       use_deltanet=(use_dn and ((i + 1) % dn_every != 0)),
                       deltanet_kernel=self.deltanet_kernel)
            for i in range(self.num_core_layers)
        ])
        self.exit_blocks = nn.ModuleList([
            _v17_Block(cfg, is_core=False, accept_value_residual=True, use_deltanet=False,
                       deltanet_kernel=self.deltanet_kernel)
            for _ in range(self.num_exit_layers)
        ])
        # 3. Loop conditioner
        eps = float(cfg.get("rmsNormEps", 1e-6))
        self.loop_cond = _v17_LoopConditioner(self.max_loops, self.hidden_size, eps=eps)
        # 4. Final RMSNorm, tied LM head, training-only MTP head
        self.norm = _v17_RMSNorm(self.hidden_size, eps=eps)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        if cfg.get("weightTying", True):
            self.lm_head.weight = self.embed_tokens.weight
        self.mtp_head = _v17_ExitMTPHead(self.hidden_size, eps=eps) if self.mtp_weight > 0.0 else None
        # 5. Active 2/3-gram Engram table (table CPU-offloadable; gate/norm/proj in core)
        eng_buckets = int(cfg.get("engramBuckets", 683593))
        eng_dim = int(cfg.get("engramDim", 512))
        self.engram = (
            _v17_CompactEngramTable(eng_buckets, eng_dim, self.hidden_size, eps=eps,
                                    device=device or self.cpu_device, table_device=self.engram_device)
            if eng_buckets > 0 else None
        )

        # RoPE tables (interleaved even/odd, base=50000)
        rope_max = max(int(sl), int(cfg.get("maxSeqLen", 4096)))
        rope_base = float(cfg.get("ropeTheta", 50000.0))
        hd = int(cfg["headDim"])
        cm_main, sm_main = _v17_build_rope_tables(rope_max, hd, base=rope_base, device=device or self.cpu_device)
        self.register_buffer("freqs_cos_main", cm_main, persistent=False)
        self.register_buffer("freqs_sin_main", sm_main, persistent=False)
        cm_cpu, sm_cpu = _v17_build_rope_tables(rope_max, hd, base=rope_base, device=self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu, persistent=False)
        self.register_buffer("freqs_sin_cpu", sm_cpu, persistent=False)

        self._place_modules()

    @property
    def wte(self):
        """Alias for embed_tokens (non-module property) so _EMB_SHARED projection works without duplicating params."""
        return self.embed_tokens

    @property
    def blocks(self):
        """Flat view of all 20 physical blocks for residency, DegradeLadder, and torch.compile."""
        return list(self.entry_blocks) + list(self.core_blocks) + list(self.exit_blocks)

    def _place_modules(self):
        if self.main_device is not None and self.main_device.type == "meta":
            return
        dev = self.main_device or self.cpu_device
        for i, blk in enumerate(self.blocks):
            blk.to(dev if i in self.gpu_layer_set else self.cpu_device)
        self.loop_cond.to(dev)
        self.norm.to(dev)
        if self.mtp_head is not None:
            self.mtp_head.to(dev)
        if self.engram is not None:
            self.engram.device = dev
            self.engram.norm.to(dev)
            self.engram.proj.to(dev)
            self.engram.gate.data = self.engram.gate.data.to(dev)
            self.engram.table.to(self.engram_device)
        self._place_head()

    def _place_head(self):
        head_dev = (self.main_device or self.cpu_device) if self.head_on_gpu else self.cpu_device
        self.embed_tokens.to(head_dev)
        self.lm_head.to(head_dev)
        if self.model_cfg.get("weightTying", True):
            self.lm_head.weight = self.embed_tokens.weight

    def set_deltanet_kernel(self, kernel):
        k = str(kernel or "torch").strip().lower()
        self.deltanet_kernel = k
        for blk in self.core_blocks:
            if blk.deltanet is not None:
                blk.deltanet.deltanet_kernel = k

    def set_gpu_layers(self, n):
        n = max(0, min(self.n_layers, int(n)))
        if self.main_device is None or self.main_device.type == "cpu":
            n = 0
        self.gpu_layers = n
        self.gpu_layer_set = set(range(n))
        if n < self.n_layers:
            self.head_on_gpu = False
            self.ckpt_blocks = self.effective_layers
            self.use_ckpt = True
            self.use_loss_ckpt = True
        self._place_modules()
        self._refresh_compiled_blocks()

    def _refresh_compiled_blocks(self, keep=None):
        comp = getattr(self, "_compiled_blocks", None)
        if not comp:
            return
        keep = set(_resident_block_ids(self)) if keep is None else set(keep)
        blks = self.blocks
        for i in sorted(comp - keep):
            _set_block_compiled(blks[i], False)
            comp.discard(i)

    def force_head_cpu(self):
        self.head_on_gpu = False
        self.ckpt_blocks = self.effective_layers
        self.use_ckpt = True
        self.use_loss_ckpt = True
        self._place_head()

    def to_cpu_only(self):
        self.gpu_layers = 0
        self.gpu_layer_set = set()
        self.head_on_gpu = False
        self.main_device = self.cpu_device
        self.ckpt_blocks = self.effective_layers
        self.use_ckpt = True
        self.use_loss_ckpt = True
        self._refresh_compiled_blocks(keep=())
        self.engram_on_gpu = False
        self.engram_device = self.cpu_device
        if self.engram is not None:
            self.engram.table_device = self.cpu_device
        self._place_modules()

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        dev = self.main_device or self.cpu_device
        if w.device != dev:
            return w.to(dev, dtype=dtype) if dtype is not None else w.to(dev)
        if dtype is not None and w.dtype != dtype:
            return w.to(dtype)
        return w

    def embed_only(self, idx, head_w=None):
        dev = self.main_device or self.cpu_device
        wdev = self.embed_tokens.weight.device
        if (head_w is not None and not self.head_on_gpu and head_w.device == dev
                and head_w.dtype == self.embed_tokens.weight.dtype):
            x = F.embedding(idx.to(dev), head_w)
            if x.dtype != torch.float32:
                x = x.float()
            return x
        sparse_input = (_MX250_ATTN_DEVICE is not None and dev == _MX250_ATTN_DEVICE
                        and wdev.type == "cpu" and head_w is self.embed_tokens.weight)
        x = F.embedding(idx.to(wdev), self.embed_tokens.weight, sparse=sparse_input)
        return x.to(dev) if x.device != dev else x

    def _run_block(self, phys_idx, eff_idx, blk, x, cos, sin, loop_idx, v0, return_v,
                   ckpt_limit, stream_dtype):
        dev = self.main_device or self.cpu_device
        want_ckpt = (eff_idx < ckpt_limit) and self.training and (not return_v)
        if dev.type == "cpu" or phys_idx in self.gpu_layer_set:
            if want_ckpt:
                def _fn(inp, v0_in):
                    out, _ = blk(inp, cos, sin, loop_idx, v0_in, False)
                    return out
                if v0 is not None:
                    return checkpoint(_fn, x, v0, use_reentrant=False, preserve_rng_state=False), None
                def _fn0(inp):
                    out, _ = blk(inp, cos, sin, loop_idx, None, False)
                    return out
                return checkpoint(_fn0, x, use_reentrant=False, preserve_rng_state=False), None
            return blk(x, cos, sin, loop_idx, v0, return_v)
        # Streamed block (from CPU RAM)
        if getattr(self, "cache_streamed_params", False):
            params = _streamed_block_params(blk, dev, stream_dtype)
            if return_v:
                return _v17_streamed_block_cached(blk, params, dev, stream_dtype, x, cos, sin, loop_idx, v0, True)
            def _sfn(inp, v0_in):
                out, _ = _v17_streamed_block_cached(blk, params, dev, stream_dtype, inp, cos, sin, loop_idx, v0_in, False)
                return out
            if v0 is not None:
                return checkpoint(_sfn, x, v0, use_reentrant=False, preserve_rng_state=False), None
            def _sfn0(inp):
                out, _ = _v17_streamed_block_cached(blk, params, dev, stream_dtype, inp, cos, sin, loop_idx, None, False)
                return out
            return checkpoint(_sfn0, x, use_reentrant=False, preserve_rng_state=False), None
        if return_v:
            return _v17_streamed_block(blk, dev, stream_dtype, x, cos, sin, loop_idx, v0, True)
        def _ufn(inp, v0_in):
            out, _ = _v17_streamed_block(blk, dev, stream_dtype, inp, cos, sin, loop_idx, v0_in, False)
            return out
        if v0 is not None:
            return checkpoint(_ufn, x, v0, use_reentrant=False, preserve_rng_state=False), None
        def _ufn0(inp):
            out, _ = _v17_streamed_block(blk, dev, stream_dtype, inp, cos, sin, loop_idx, None, False)
            return out
        return checkpoint(_ufn0, x, use_reentrant=False, preserve_rng_state=False), None

    def forward_features(self, idx, use_chunked=True, use_ckpt=None, stream_dtype=None, head_w=None):
        dev = self.main_device or self.cpu_device
        if dev.type == "cpu":
            cos, sin = self.freqs_cos_cpu, self.freqs_sin_cpu
        else:
            cos, sin = self.freqs_cos_main, self.freqs_sin_main
        if use_ckpt is False:
            ckpt_limit = 0
        elif use_ckpt is True:
            ckpt_limit = self.ckpt_blocks if self.ckpt_blocks > 0 else self.effective_layers
        else:
            ckpt_limit = self.ckpt_blocks

        x = self.embed_only(idx, head_w=head_w)
        v0 = None
        eff_idx = 0
        use_vres = bool(self.model_cfg.get("useValueResidual", True))
        engram_after_idx = self.engram_layer - 1  # strictly after 2nd entry block (idx == 1) when engramLayer == 2

        # 1. Entry blocks (6 Full-GQA blocks; Engram injected strictly after engram_layer)
        for i, blk in enumerate(self.entry_blocks):
            x, v_out = self._run_block(
                i, eff_idx, blk, x, cos, sin, -1, v0, (i == 0 and use_vres), ckpt_limit, stream_dtype
            )
            eff_idx += 1
            if i == 0 and v_out is not None:
                v0 = v_out
            if i == engram_after_idx and self.engram is not None and ENGRAM_ACTIVE:
                x = x + self.engram(idx, x.dtype)

        # 2. Shared recursive 3:1 DeltaNet + GQA core (8 blocks x 2 loops = 16 eff layers)
        x_entry = x
        core_base = self.num_entry_layers
        for lp in range(self.num_loops):
            alpha = torch.sigmoid(self.loop_cond.loop_alpha[lp]).to(x.dtype)
            if lp > 0:
                x = self.loop_cond.loop_norm(alpha * x + (1.0 - alpha) * x_entry)
            x = x + self.loop_cond.loop_emb[lp].to(x.dtype)
            for ci, blk in enumerate(self.core_blocks):
                x, _ = self._run_block(
                    core_base + ci, eff_idx, blk, x, cos, sin, lp, v0, False, ckpt_limit, stream_dtype
                )
                eff_idx += 1

        # 3. Exit blocks (6 Full-GQA blocks)
        exit_base = self.num_entry_layers + self.num_core_layers
        for ei, blk in enumerate(self.exit_blocks):
            x, _ = self._run_block(
                exit_base + ei, eff_idx, blk, x, cos, sin, -1, v0, False, ckpt_limit, stream_dtype
            )
            eff_idx += 1

        return self.norm(x)

    def forward_loss(self, x, y, sl=None, stream_dtype=None, loss_chunk=None):
        """Full Crowd-v1.7 training forward: main CE + Z-loss + native ExitMTPHead (t+2) loss."""
        z_w = self.z_loss_weight if self.training else 0.0
        # 2 GiB low-VRAM CUDA (MX250) path: keep tied vocab weight in CPU RAM and stream rows
        host_weight = self.lm_head.weight if _MX250_ATTN_DEVICE is not None else None
        if (host_weight is not None and self.main_device == _MX250_ATTN_DEVICE
                and stream_dtype is None and host_weight.device.type == "cpu"
                and host_weight.dtype == torch.float32
                and self.embed_tokens.weight is host_weight):
            if not getattr(self, "_mx250_stream_reported", False):
                log.info("MX250 CrowdV17 vocabulary streaming active: up to 512 rows per block, %.0f MiB head weight in RAM",
                         host_weight.numel() * host_weight.element_size() / 1024**2)
                self._mx250_stream_reported = True
            xe = self.forward_features(x, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=host_weight)
            from mx250_budget import choose_rows, gpu_available, BudgetError
            try:
                rows = choose_rows(gpu_available(xe.device), 512, 16 * (xe.numel() // xe.size(-1) + xe.size(-1)))
            except BudgetError as exc:
                raise CohortAbort(str(exc)) from exc
            lo = _v17_StreamedCrossEntropyZ.apply(xe, host_weight, y, z_w, rows)
            if self.training and self.mtp_head is not None and self.mtp_weight > 0.0 and x.shape[1] > 1:
                h_mtp = xe[:, :-1, :]
                next_tok_emb = self.embed_only(x[:, 1:], head_w=host_weight).to(xe.dtype)
                mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
                mtp_lo = _v17_StreamedCrossEntropyZ.apply(mtp_hidden, host_weight, y[:, 1:].contiguous(), 0.0, rows)
                lo = lo + self.mtp_weight * mtp_lo
            return lo, xe, host_weight

        w = self.head_weight(stream_dtype)
        xe = self.forward_features(x, use_chunked=True, use_ckpt=None, stream_dtype=stream_dtype, head_w=w)
        y_dev = y.to(xe.device)
        ce_chunk = int(loss_chunk or self.chunked_ce_tokens)
        if ce_chunk < 128:
            ce_chunk = max(32, ce_chunk)
        loss_ckpt = bool(getattr(self, "use_loss_ckpt", True))
        lo = _v17_chunked_cross_entropy(xe, w, y_dev, z_weight=z_w, chunk_tokens=ce_chunk, use_checkpoint=loss_ckpt)
        # Native training-only Multi-Token Prediction (t+2):
        # CrowdGPT passes (x=seq[:-1], y=seq[1:]) of length T; position i predicts y[:, i] (t+1),
        # so MTP at i in 0..T-2 pairs xe[:, :-1] with embed(x[:, 1:]) to predict y[:, 1:] (t+2).
        if self.training and self.mtp_head is not None and self.mtp_weight > 0.0 and x.shape[1] > 1:
            h_mtp = xe[:, :-1, :]
            next_tok_emb = self.embed_only(x[:, 1:], head_w=w).to(xe.dtype)
            mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
            mtp_targets = y_dev[:, 1:].contiguous()
            mtp_lo = _v17_chunked_cross_entropy(
                mtp_hidden, w, mtp_targets, z_weight=0.0, chunk_tokens=ce_chunk, use_checkpoint=loss_ckpt
            )
            lo = lo + self.mtp_weight * mtp_lo
        return lo, xe, w

    def forward(self, idx, use_chunked=True, use_ckpt=None):
        return F.linear(self.forward_features(idx, use_chunked=use_chunked, use_ckpt=use_ckpt), self.head_weight())

    def core_named_parameters(self):
        seen = set()
        out = []
        for n, p in self.named_parameters():
            if n == "engram.table.weight" or id(p) in seen:
                continue
            seen.add(id(p))
            out.append((n, p))
        return out

    def load_base_weights(self, fw):
        ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw
        o = 0
        lora = _lora_layers(self)
        for n, p in self.named_parameters():
            if _is_server_param(n, lora):
                s = p.numel()
                src = ft[o:o + s].view(p.shape)
                if p.device.type == "privateuseone":
                    src = src.to(device="cpu", dtype=p.dtype).contiguous().to(device=p.device)
                elif p.device.type != "cpu":
                    src = src.to(device=p.device, dtype=p.dtype)
                p.data.copy_(src)
                o += s
        if o != ft.numel():
            raise RuntimeError(f"CrowdV17 weight size mismatch: loaded {o:,}, expected {ft.numel():,}")

def _fetch_with_retry(url, headers=None, timeout=60, retries=5):
    for a in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True); r.raise_for_status(); return r
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, ChunkedEncodingError, http.client.IncompleteRead):
            if a < retries - 1: time.sleep(2 ** (a + 1))
            else: raise

class StreamingShardDataset:
    STEPS_PER_SUBCHUNK = 500
    COHORT_MAX_SLICE = 64 * 1024 * 1024   # held in RAM for the whole task
    def __init__(self, repo_id, ci, ss=10 * 1024 * 1024, tps=65, slot=0, at=None, cohort_mode=False, steps=0, bs=0, token_bytes=4):
        self.repo_id = repo_id; self.ci = ci; self.sub_size = ss; self.tps = tps; self.auth_token = at; self.slot = int(slot)
        self.token_bytes = 2 if int(token_bytes or 4) == 2 else 4
        self.cohort_mode = cohort_mode; self._fmt = "chunk_{:04d}.bin"; self.chunk_size = self._discover(ci)
        # A cohort reads one slice for the whole task, so it is sized to the task (steps x bs windows) when that needs more than the server's slice
        if cohort_mode: self.sub_size = ss = self.cohort_slice_bytes(ss, self.chunk_size, tps, steps, bs, token_bytes=self.token_bytes)
        self.off = (slot % max(1, self.chunk_size // ss)) * ss; self.data = None; self.n = 0; self.steps_used = 0   # whole sub-chunks only, never past the end of the file
        self._pos = 0; self._perm = None
        self._pft = None; self._pfr = None; self._lock = threading.Lock(); self._load(self.off); self._prefetch(self.off + ss)

    @classmethod
    def cohort_slice_bytes(cls, ss, chunk, tps, steps, bs, token_bytes=4):
        """Bytes for a cohort slice: steps x bs windows of tps tokens, rounded up to a whole MiB.

        Never below the server's slice (a 566-step bs-2 task keeps its 10 MiB, at the same offset),
        never above COHORT_MAX_SLICE (past that the reading order wraps into a fresh pass), never
        past the chunk. Every input comes from the task, so every member computes the same size.
        """
        mib = 1024 * 1024
        tb = 2 if int(token_bytes or 4) == 2 else 4
        try: need = max(0, int(steps)) * max(0, int(bs)) * int(tps) * tb
        except (TypeError, ValueError): need = 0
        need = -(-need // mib) * mib
        return max(1, min(int(chunk), max(int(ss), min(need, cls.COHORT_MAX_SLICE))))

    def _url(self): return f"https://huggingface.co/datasets/{self.repo_id}/resolve/main/chunks/" + self._fmt.format(self.ci)

    def _discover(self, idx):
        last = "no response"
        for fmt in ("chunk_{:04d}.bin", "chunk_{:d}.bin"):
            url = f"https://huggingface.co/datasets/{self.repo_id}/resolve/main/chunks/" + fmt.format(idx)
            for _ in range(2):
                try:
                    r = requests.head(url, allow_redirects=True, timeout=30)
                    if r.status_code == 200:
                        sz = int(r.headers.get('content-length', 0))
                        if sz > 0: self._fmt = fmt; return sz
                        last = f"{url}: empty content-length"
                    else:
                        last = f"{url}: HTTP {r.status_code}"
                except requests.RequestException as e:
                    last = f"{url}: {e}"
                    time.sleep(1)
                log.warning("Data chunk lookup failed: %s", last)
        raise RuntimeError(f"No chunk {idx} ({last})")

    def _slice(self, off):
        end = min(off + self.sub_size, self.chunk_size) - 1
        return _fetch_with_retry(self._url(), headers={'Range': f'bytes={off}-{end}'}, timeout=120).content

    def _set(self, raw):
        tb = 2 if int(getattr(self, "token_bytes", 4) or 4) == 2 else 4
        dt = np.uint16 if tb == 2 else np.uint32
        usable = (len(raw) // tb) * tb
        tk = np.frombuffer(raw[:usable], dtype=dt); self.data = tk; self.n = len(tk) // self.tps; self.steps_used = 0; self._perm = None

    def _load(self, off): self._set(self._slice(off)); self.off = off

    def _prefetch(self, off):
        if off >= self.chunk_size or self.cohort_mode: return   # a cohort never advances: the next slice would be downloaded for nothing
        with self._lock: self._pfr = None
        def w():
            try:
                r = self._slice(off)
                with self._lock: self._pfr = (off, r)
            except Exception: pass
        self._pft = threading.Thread(target=w, daemon=True); self._pft.start()

    def needs_new_subchunk(self, bs=1):
        """Should we move to the next slice of this chunk?

        A cohort never advances: every pool member must read the identical bytes, or the
        cross-check compares two different shards and its distance means nothing.

        Outside a cohort, advance once this slice has been traversed once. A fixed 500 steps
        was right while every slice was 10 MiB -- 2 619 392 tokens, 639 steps at bs=2 x 2048 --
        but the coordinator now sizes the slice to the pool's own step budget, so a 500-step
        cut would abandon the tail of a bigger slice (and, before, over-read a small one).
        """
        if self.n == 0: return True
        if self.cohort_mode: return False
        cover = max(1, int(self.n) // max(1, int(bs)))   # windows in the slice / windows per step
        return self.steps_used >= cover

    def advance(self, srv=None, fmt="bf16"):
        no = self.off + self.sub_size
        if no < self.chunk_size:
            if self._pft: self._pft.join(timeout=120); self._pft = None
            with self._lock:
                r = self._pfr; self._pfr = None
            if r and r[0] == no: self.off = no; self._set(r[1])
            else: self._load(no)
            self._prefetch(no + self.sub_size); return True
        self._req(srv, fmt); self.chunk_size = self._discover(self.ci); self.off = 0; self._load(0); self._prefetch(self.sub_size); return True

    def _req(self, srv, fmt="bf16"):
        if not srv or self.cohort_mode: return False
        try:
            h = {"Authorization": f"Bearer {self.auth_token}"} if self.auth_token else {}
            r = requests.get(f"{srv}/fl/task?format={fmt}&skip_weights=true", headers={**h, **_hardware_headers()}, timeout=30)
            if r.status_code != 200: return False
            ct = (r.headers.get("content-type") or "").lower()
            if "json" in ct: md = r.json()
            else:
                raw = r.content
                if len(raw) < 4: return False
                ml = struct.unpack('<I', raw[:4])[0]
                if len(raw) < 4 + ml: return False
                md = json.loads(raw[4:4 + ml].decode())
            ni = md.get("datasetConfig", {}).get("chunkIdx", self.ci)
            if ni != self.ci: self.ci = ni; return True
        except Exception: pass
        return False

    def _cohort_windows(self, pos, bs):
        """Entries pos..pos+bs-1 of the cohort's reading order over the slice's windows.

        Each pass over the slice is a fresh permutation, so a task sees every window once before
        any repeats (drawing with replacement left ~34% of a 566-step task's windows as repeats).
        Seeded from the slot -- the cohort seed -- and the pass number through the legacy
        RandomState, whose stream numpy keeps stable across versions: members on different numpy
        builds must still pick the same windows in the same order.
        """
        out = np.empty(bs, dtype=np.int64)
        for i in range(bs):
            ep, j = divmod(pos + i, self.n)
            if self._perm is None or self._perm[0] != ep:
                self._perm = (ep, np.random.RandomState([self.slot & 0xFFFFFFFF, ep & 0xFFFFFFFF]).permutation(self.n))
            out[i] = self._perm[1][j]
        return out

    def get_batch(self, bs, seed=None, step=None):
        """bs windows as (inputs, targets).

        Outside a cohort the windows are drawn at random from `seed`. In a cohort `seed` is unused:
        micro-step k takes entries k*bs.. of the cohort's reading order (`_cohort_windows`), so two
        members with the same seed and bs read identical batches. Pass `step` so a unit resumed from
        a checkpoint continues at its own step; without it each call takes the next bs entries.
        """
        if self.data is None or self.n == 0: self.advance()
        self.steps_used += 1
        if self.cohort_mode:
            p = self._pos if step is None else int(step) * bs; self._pos = p + bs
            s = self._cohort_windows(p, bs) * self.tps
        else: rng = np.random.RandomState(seed); s = rng.randint(0, self.n, size=bs) * self.tps
        inp = np.stack([self.data[x:x + self.tps - 1] for x in s]); tgt = np.stack([self.data[x + 1:x + self.tps] for x in s])
        return torch.tensor(inp.astype(np.int64, copy=False), dtype=torch.long), torch.tensor(tgt.astype(np.int64, copy=False), dtype=torch.long)

def do_login(srv, u, p):
    try:
        r = requests.post(f"{srv}/auth/login", json={"username": u, "password": p}, timeout=30)
        if r.status_code == 200: return r.json().get("token"), None
        return None, "invalid_credentials"
    except Exception: return None, "network"

def _register_error_code(r):
    """Map coordinator responses to stable codes the GUI and CLI can share."""
    detail = ""
    try:
        body = r.json()
        if isinstance(body, dict):
            detail = " ".join(str(body.get(k, "")) for k in ("detail", "error", "code", "message")).lower()
    except Exception:
        pass
    if "username" in detail and any(w in detail for w in ("exist", "taken", "already")): return "username_taken"
    if "email" in detail and any(w in detail for w in ("exist", "taken", "already", "registered")): return "email_taken"
    if "password" in detail and any(w in detail for w in ("weak", "short", "6", "length")): return "weak_password"
    if r.status_code == 429: return "rate_limited"
    if r.status_code == 409: return "account_conflict"
    if r.status_code == 400: return "invalid_input"
    if r.status_code >= 500: return "server_error"
    return "register_failed"

def do_register(srv, u, email, p):
    try:
        r = requests.post(f"{srv}/auth/register", json={"username": u, "password": p, "email": email}, timeout=30)
        if r.status_code == 200:
            try:
                tok = r.json().get("token")
            except Exception:
                return None, "server_error"
            return (tok, None) if tok else (None, "register_failed")
        return None, _register_error_code(r)
    except Exception: return None, "network"

ROUND_UPLOAD_RESERVE_MIN = 3


def _round_at_upload_cutoff(status):
    try:
        remaining_hours = float(status["max_round_hours"]) - float(status["round_elapsed_hours"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    # Allow for rounding when the coordinator reports decimal hours (3.6 microseconds).
    return math.isfinite(remaining_hours) and remaining_hours <= ROUND_UPLOAD_RESERVE_MIN / 60 + 1e-9


class HeartbeatManager:
    def __init__(self, srv, h, cr, se, emit):
        self.srv = srv; self.h = h; self.cr = cr
        self.stop_training = threading.Event(); self.shutdown = threading.Event()
        self.se = se; self.emit = emit; self.tid = None
        self.rejected = None   # reason text once the coordinator blocks this client; run_single_round_wrapper raises it
        self._lock = threading.Lock()
        self._closed = False        # set by close(): from then on a refusal can no longer change this round
        self._handed_over = False   # set by commit(): this round's delta file now belongs to the uploader
        self._t = threading.Thread(target=self._r, daemon=True)
    JOIN_TIMEOUT = 3.0
    def start(self): self._t.start()
    def stop(self): self.shutdown.set()
    def should_stop(self): return self.stop_training.is_set()
    def _end_round(self, reason):
        with self._lock:
            if self._closed or self._handed_over or self.stop_training.is_set():
                return
            self.stop_training.set()
        self.emit("round_note", reason)
        self.emit("log", reason)
    def _reject(self, reason):
        """Heartbeat thread: record a refusal, unless the round was already closed (then the next round's
        wait_for_round reports it). A refusal after the hand-over is still recorded. Returns whether it was."""
        with self._lock:
            if self._closed: return False
            self.rejected = reason; self.stop_training.set(); return True
    def commit(self):
        """Main thread, before handing the delta to the uploader: True (and the file is the uploader's from now on)
        if no refusal was recorded yet, False if one was (the caller discards the delta). This does not stop
        refusals from being recorded: one arriving later still ends the client, it just doesn't touch the upload."""
        with self._lock:
            if self.rejected is None: self._handed_over = True
            return self.rejected is None
    def close(self):
        """Main thread, end of round: stop polling, let an in-flight check finish, then close the round.
        Returns the refusal recorded before closing. A check still running after JOIN_TIMEOUT can't record anything."""
        self.shutdown.set()
        if self._t.is_alive() and self._t is not threading.current_thread(): self._t.join(self.JOIN_TIMEOUT)
        with self._lock:
            self._closed = True; return self.rejected
    def _log_refusal(self, detail):
        tail = ("Stopping; the delta already handed to the uploader is left to finish." if self._handed_over
                else "Stopping without upload.")
        self.emit('log', f"⛔ coordinator refused this client during the round: {detail}. {tail}")
    def _r(self):
        while not self.shutdown.is_set() and not self.se.is_set():
            try:
                tid = self.tid
                r = _get_with_failover(self.srv, "/fl/heartbeat", headers=self.h, timeout=30,
                                       params={"taskId": tid} if tid else None,
                                       emit=self.emit, se=self.se)
                try: hj = r.json() if r.status_code == 200 else {}
                except ValueError: hj = {}
                if not isinstance(hj, dict): hj = {}
                blocked = hj.get("status") == "blocked"
                if tid and hj.get("task") == "gone":
                    self._end_round(f"The coordinator closed task {tid}.")
                if blocked:
                    # Record the block at once: the reason lookup below may fail or hang, and until the refusal is
                    # recorded commit() would still hand this round's delta to the uploader.
                    detail = "client blocked by the coordinator"
                    recorded = self._reject(f"coordinator rejected: {detail}")
                    try:   # heartbeat says only "blocked"; round_status carries the reason
                        r = requests.get(f"{self.srv}/fl/round_status", headers=self.h, timeout=30)
                        if r.status_code == 403 and _http_detail(r) and self._reject(f"coordinator rejected: HTTP 403 — {_http_detail(r)}"):
                            detail = _http_detail(r)
                    except Exception: pass
                    if recorded: self._log_refusal(detail)
                    return
                r = requests.get(f"{self.srv}/fl/round_status", headers=self.h, timeout=30)
                if r.status_code == 403:
                    detail = _http_detail(r) or "forbidden"
                    if self._reject(f"coordinator rejected: HTTP 403 — {detail}"): self._log_refusal(detail)
                    return
                if r.status_code == 200:
                    st = r.json()
                    if st.get("current_round", self.cr) != self.cr:
                        self._end_round(f"The coordinator moved on from round {self.cr}.")
                    elif _round_at_upload_cutoff(st):
                        self._end_round(f"Round {self.cr} reached the {ROUND_UPLOAD_RESERVE_MIN}-minute upload cutoff.")
            except KeyboardInterrupt:
                return  # Stop requested: _get_with_failover raises this once se is set
            except Exception: pass
            self.shutdown.wait(timeout=15)

def _sleep_unless_stopped(se, seconds, stop_after=None, hb=None):
    """Sleep in 1 s slices so a Stop request (or a round cut-off via hb) wakes the wait at once
    instead of after a fixed 5-10 s pause. True if a stop is now requested."""
    for _ in range(int(seconds)):
        if (se is not None and se.is_set()) or (stop_after is not None and stop_after.is_set()) or (hb is not None and hb.should_stop()):
            return True
        time.sleep(1)
    return (se is not None and se.is_set()) or (stop_after is not None and stop_after.is_set()) or (hb is not None and hb.should_stop())

def wait_for_round(srv, h, se, emit, stop_after=None):
    overlay_on = False
    last_error = None
    last_cutoff_round = None
    next_error_log = 0.0
    def show_wait():
        nonlocal overlay_on
        if not overlay_on: emit('overlay_show', {'title_key': 'wait_coord', 'subtitle_key': 'wait_coord_sub', 'indeterminate': True}); overlay_on = True
    def hide():
        nonlocal overlay_on
        if overlay_on: emit('overlay_hide', {}); overlay_on = False
    while not se.is_set() and not (stop_after is not None and stop_after.is_set()):
        try:
            r = _get_with_failover(srv, "/fl/round_status", headers=h, timeout=30,
                                   emit=emit, se=se)
            if r.status_code == 200:
                last_error = None
                st = r.json()
                if not (st.get("is_aggregating") or st.get("in_cooldown")):
                    if not _round_at_upload_cutoff(st):
                        hide()
                        return st
                    round_number = st.get("current_round", "—")
                    if round_number != last_cutoff_round:
                        emit("log", f"Round {round_number} reached the upload cutoff. Waiting for the next round.")
                        last_cutoff_round = round_number
                emit('status', 'waiting'); show_wait()
                for _ in range(30):
                    if se.is_set() or (stop_after is not None and stop_after.is_set()): hide(); return None
                    time.sleep(1)
            elif r.status_code == 403:
                detail = _http_detail(r); hide()
                emit('log', f"⛔ coordinator refused the round status request (403): {detail or 'forbidden'}")
                raise CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            else:
                now = time.time()
                detail = _http_detail(r)
                key = (r.status_code, detail)
                if key != last_error or now >= next_error_log:
                    msg = f"[wait] coordinator status HTTP {r.status_code}"
                    if detail: msg += f": {detail}"
                    emit('log', msg + " — retrying in 10s")
                    next_error_log = now + 30
                last_error = key
                _sleep_unless_stopped(se, 10, stop_after=stop_after)
        except CoordinatorRejected: raise
        except Exception as exc:
            now = time.time()
            detail = f"{type(exc).__name__}: {exc}"[:180]
            key = ("exception", detail)
            if key != last_error or now >= next_error_log:
                emit('log', f"[wait] coordinator status request failed: {detail} — retrying in 10s")
                next_error_log = now + 30
            last_error = key
            _sleep_unless_stopped(se, 10, stop_after=stop_after)
    hide(); return None

def _auth_really_rejected(srv, h, emit=None):
    """A 401 on /fl/* can come from a proxy, a tunnel hiccup or a stale node, and used to log the user out and delete the
    saved session. Only three 401s in a row from the primary /auth/me count as a real rejection; a 200, a network
    error or a 5xx/429 means the session is fine."""
    token = ((h or {}).get("Authorization") or "")
    if not token.startswith("Bearer "): return True
    base = str(srv or DEFAULT_SERVER).rstrip("/")
    for i in range(3):
        try:
            r = requests.get(f"{base}/auth/me", headers={"Authorization": token}, timeout=15)
        except Exception:
            return False
        if r.status_code != 401: return False
        if i < 2: time.sleep(3)
    return True

def _wait_auth_rejected(se, emit, state=[0.0, 30.0]):
    """The coordinator really refuses this session (three 401s from /auth/me). The user is never logged out for it:
    the saved session stays on disk and the dashboard stays up; the client keeps asking, backing off from 30 s to 5 min,
    so it resumes by itself once the server accepts the token again. Only the Logout button signs out."""
    now = time.time()
    if now - state[0] > 600: state[1] = 30.0           # a quiet spell resets the backoff
    state[0] = now
    emit('status', 'waiting')
    emit('log', f"⚠️ The server is not accepting your session right now (401). Staying signed in and retrying in {int(state[1])}s. "
                "If this persists, press Logout and sign in again.")
    se.wait(state[1]); state[1] = min(300.0, state[1] * 2)

def fetch_task_metadata(srv, h, se, emit, hb=None, stop_after=None):
    bad_4xx = 0
    while not se.is_set() and not (stop_after is not None and stop_after.is_set()) and (not hb or not hb.should_stop()):
        try:
            r = _get_with_failover(srv, "/fl/task?format=bf16&skip_weights=true",
                                   headers={**(h or {}), **_hardware_headers()},
                                   timeout=30, emit=emit, se=se)
            if r.status_code == 401:
                if not _auth_really_rejected(srv, h, emit):
                    emit('log', "⚠️ HTTP 401 on the task request, but your session is still valid on the server (proxy hiccup?). Retrying...")
                    se.wait(10); continue
                _wait_auth_rejected(se, emit); continue
            if r.status_code == 403:
                detail = _http_detail(r)
                emit('log', f"⛔ coordinator rejected the task request (403): {detail or 'forbidden'}")
                emit('login_error', {'code': 'forbidden'})
                raise CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            if r.status_code == 426:
                detail = _http_detail(r)
                emit('log', f"⬆️ update required by the coordinator: {detail or 'install a newer client'}")
                raise CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            if r.headers.get("X-Status") == "wait":
                pool_fill = r.headers.get("X-Pool-Fill"); pool_size_hdr = r.headers.get("X-Pool-Size")
                if pool_fill:
                    msg = f"⏳ Pool matchmaking {pool_fill}"
                    if pool_size_hdr: msg += f"/{pool_size_hdr}"
                    emit('log', msg + " (waiting for peers)")
                else:
                    emit('log', f"⏳ {_http_detail(r) or 'waiting for available work'}")
                try: r.close()
                except Exception: pass
                for _ in range(10):
                    if se.is_set() or (hb and hb.should_stop()) or (stop_after is not None and stop_after.is_set()): return None
                    time.sleep(1)
                continue
            if r.status_code == 200:
                bad_4xx = 0
                ct = (r.headers.get("content-type") or "").lower()
                if "json" in ct:
                    md = r.json()
                    if md.get("status") == "wait":
                        fill = md.get("poolFill"); total = md.get("poolSize")
                        if fill and total: emit('log', f"⏳ Pool matchmaking {fill}/{total} (waiting for peers)")
                        elif md.get("message"): emit('log', f"⏳ {md.get('message')}")
                        for _ in range(10):
                            if se.is_set() or (hb and hb.should_stop()) or (stop_after is not None and stop_after.is_set()): return None
                            time.sleep(1)
                        continue
                    return md
                raw = r.content
                if len(raw) >= 4:
                    ml = struct.unpack('<I', raw[:4])[0]
                    if len(raw) >= 4 + ml: return json.loads(raw[4:4 + ml].decode())
                raise RuntimeError("Invalid task metadata response")
            if r.status_code in (429, 503, 504):
                detail = _http_detail(r)
                emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} — retrying in 10s")
                _sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb); continue
            if 400 <= r.status_code < 500:
                bad_4xx += 1
                detail = _http_detail(r)
                emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} (attempt {bad_4xx}/3)")
                if bad_4xx >= 3:
                    return None
                _sleep_unless_stopped(se, 5, stop_after=stop_after, hb=hb); continue
            detail = _http_detail(r)
            emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} — retrying in 10s")
            _sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb)
        except (AuthRejected, CoordinatorRejected): raise
        except Exception as e:
            if se.is_set() or (hb and hb.should_stop()) or (stop_after is not None and stop_after.is_set()): return None
            emit('log', f"Task metadata fetch failed: {e}"); _sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb)
    return None

def _weight_cache_path(revision, filename):
    rev = str(revision or "main").strip().replace("/", "_").replace("\\", "_")
    d = CHECKPOINT_DIR / "hf_weights" / rev; d.mkdir(parents=True, exist_ok=True); return d / filename

# The background prefetch and the next round can download the same blob; they must not
# append to one .part file together, and cleanup must not delete a partial that is in use.
_DOWNLOAD_LOCKS = {}
_DOWNLOAD_LOCKS_GUARD = threading.Lock()


@contextmanager
def _cross_process_lock(lock_path, stop_evt=None, poll_s=0.2):
    """Advisory cross-process file lock so two local --gpu workers never download the same
    2 GB weight blob concurrently. Uses os.open (not builtins.open) and honors stop_evt."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        if sys.platform == "win32" and msvcrt is not None:
            if os.fstat(fd).st_size == 0:
                try:
                    os.write(fd, b"0")
                except OSError:
                    pass
            while True:
                if stop_evt is not None and stop_evt.is_set():
                    raise KeyboardInterrupt("Stop requested")
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                except OSError:
                    if stop_evt is not None:
                        if stop_evt.wait(poll_s):
                            raise KeyboardInterrupt("Stop requested")
                    else:
                        time.sleep(poll_s)
        else:
            try:
                import fcntl
            except ImportError:
                fcntl = None
            if fcntl is not None:
                while True:
                    if stop_evt is not None and stop_evt.is_set():
                        raise KeyboardInterrupt("Stop requested")
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                        break
                    except BlockingIOError:
                        if stop_evt is not None:
                            if stop_evt.wait(poll_s):
                                raise KeyboardInterrupt("Stop requested")
                        else:
                            time.sleep(poll_s)
        yield
    finally:
        if acquired:
            try:
                if sys.platform == "win32" and msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except Exception:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _download_file_with_progress(url, dest, emit, stop_evt, expected_size=None, label="file"):
    with _DOWNLOAD_LOCKS_GUARD: lock = _DOWNLOAD_LOCKS.setdefault(Path(dest), threading.Lock())
    with lock:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _cross_process_lock(dest.with_name(dest.name + ".lock"), stop_evt):
            expected = int(expected_size) if expected_size is not None else None
            if dest.exists():
                sz = dest.stat().st_size
                if expected is not None and sz == expected: return dest
                if expected is None and sz > 10_000_000: return dest
                try: dest.unlink()
                except Exception: pass
            # The lock above serialises processes sharing one cache so a second --gpu worker
            # reuses the finished blob instead of downloading 2 GB twice; each worker still
            # writes into its own .gpu-<tag>.part for crash-safe resumption.
            tmp = dest.with_suffix(dest.suffix + _PART_SUFFIX)
            last_err = None
            for attempt in range(3):
                if stop_evt.is_set(): raise KeyboardInterrupt("Stop requested")
                try: done = tmp.stat().st_size if tmp.exists() else 0
                except OSError: done = 0
                if expected is not None and done > expected:
                    # Stale/oversized fragment; a Range request would be unsatisfiable.
                    try: tmp.unlink()
                    except Exception: pass
                    done = 0
                if expected is not None and done == expected:
                    os.replace(tmp, dest); return dest
                try:
                    hdrs = {"Range": f"bytes={done}-"} if done > 0 else {}
                    r = requests.get(url, headers=hdrs, stream=True, timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT), allow_redirects=True)
                    if r.status_code == 416:
                        if expected is not None and done >= expected:
                            os.replace(tmp, dest); return dest
                        try: tmp.unlink()
                        except Exception: pass
                        done = 0
                        r.raise_for_status()
                    if r.status_code not in (200, 206): r.raise_for_status()
                    append = r.status_code == 206 and done > 0
                    if not append: done = 0  # server ignored Range (or we had nothing): rewrite
                    remaining = int(r.headers.get("content-length", 0) or 0)
                    total = expected if expected is not None else done + remaining
                    last_emit = 0.0
                    with open(tmp, "ab" if append else "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if stop_evt.is_set(): raise KeyboardInterrupt("Stop requested")
                            if not chunk: continue
                            f.write(chunk); done += len(chunk); now = time.time()
                            if now - last_emit > 0.25: emit("overlay_progress", {"done": done, "total": total}); last_emit = now
                    if expected is not None and done != expected: raise RuntimeError(f"Size mismatch for {label}: got {done}, expected {expected}")
                    os.replace(tmp, dest); return dest
                except KeyboardInterrupt:
                    # Keep the partial file so a later run can resume from it.
                    raise
                except Exception as e:
                    last_err = e
                    if attempt < 2: emit("log", f"Download retry {attempt + 1} for {label}: {e}"); time.sleep(5 * (attempt + 1))
            raise RuntimeError(f"Failed to download {label}: {last_err}")

def _load_safetensors_flat(path, expected_numel, label="weights"):
    try: from safetensors.torch import load_file
    except ImportError as e: raise RuntimeError("Missing dependency: safetensors.") from e
    tensors = load_file(str(path))
    if "weights" in tensors: t = tensors["weights"]
    elif "flat" in tensors: t = tensors["flat"]
    elif len(tensors) == 1: t = next(iter(tensors.values()))
    else: raise RuntimeError(f"{label}: cannot identify tensor key.")
    t = t.contiguous().reshape(-1)
    if t.dtype not in (torch.bfloat16, torch.float32): t = t.to(torch.float32)
    del tensors; gc.collect()
    if t.numel() != int(expected_numel): raise RuntimeError(f"{label} size mismatch: got {t.numel()}, expected {expected_numel}.")
    return t

def fetch_task(srv, h, prec, se, emit, hb=None):
    while not se.is_set() and (not hb or not hb.should_stop()):
        try:
            emit('status', 'downloading')
            emit('overlay_show', {'title_key': 'dl_weights', 'indeterminate': False})
            req_headers = {**(h or {}), **_hardware_headers()}
            r = _get_with_failover(srv, f"/fl/task?format={prec}", headers=req_headers,
                                   timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT),
                                   emit=emit, se=se, stream=True)
            if r.status_code == 401:
                r.close()
                if not _auth_really_rejected(srv, h, emit):
                    emit('overlay_hide', {})
                    emit('log', "⚠️ HTTP 401 on the weights download, but your session is still valid on the server (proxy hiccup?). Retrying...")
                    se.wait(10); continue
                emit('overlay_hide', {}); _wait_auth_rejected(se, emit); continue
            if r.status_code == 403:
                detail = _http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"⛔ coordinator rejected the task request (403): {detail or 'forbidden'}")
                emit('login_error', {'code': 'forbidden'})
                raise CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            if r.status_code == 426:
                detail = _http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"⬆️ update required by the coordinator: {detail or 'update the client'}")
                raise CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            if r.status_code != 200:
                detail = _http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"[wait] /fl/task HTTP {r.status_code}" + (f": {detail}" if detail else "") + " — retrying in 10s")
                time.sleep(10); continue
            if r.headers.get("X-Status") == "wait":
                pool_fill = r.headers.get("X-Pool-Fill")
                pool_size_hdr = r.headers.get("X-Pool-Size")
                r.close(); emit('overlay_hide', {})
                if pool_fill:
                    msg = f"⏳ Pool matchmaking {pool_fill}"
                    if pool_size_hdr: msg += f"/{pool_size_hdr}"
                    emit('log', msg + " (waiting for peers)")
                for _ in range(10):
                    if se.is_set() or (hb and hb.should_stop()): return None, None
                    time.sleep(1)
                continue
            cl_total = int(r.headers.get('content-length', 0) or 0)
            total = cl_total if cl_total > 0 else EXPECTED_WEIGHT_BYTES
            # One buffer, no list + join + full-payload slice: the inline
            # payload is ~1.9 GiB, and the old path held two copies at once.
            buf = bytearray(); done = 0; last = 0.0
            for chunk in r.iter_content(chunk_size=512 * 1024):
                if not chunk: continue
                if se.is_set() or (hb and hb.should_stop()):
                    r.close()
                    # A heartbeat "task gone / round ended" is not a user stop. Raising
                    # KeyboardInterrupt here made the caller set stop_event and go idle until
                    # Start was pressed again — which is what parked clients for hours when a
                    # round ended mid-download. Only se means the user asked to stop; a round
                    # that ended just returns None, and the caller starts the next cycle.
                    if se.is_set(): raise KeyboardInterrupt("Stop requested")
                    emit('log', "Round ended while downloading weights; asking for the next task.")
                    return None, None
                buf.extend(chunk); done += len(chunk)
                now = time.time()
                if now - last > 0.25:
                    emit('overlay_progress', {'done': done, 'total': total}); last = now
            r.close()
            emit('overlay_progress', {'done': done, 'total': total}); emit('overlay_hide', {}); emit('status', 'preparing')
            if len(buf) < 4:
                emit('log', f"/fl/task returned only {len(buf)} bytes; retrying"); time.sleep(5); continue
            ml = struct.unpack('<I', buf[:4])[0]
            if 4 + ml > len(buf):
                emit('log', f"Truncated header; retrying"); time.sleep(5); continue
            md = json.loads(bytes(buf[4:4 + ml]).decode()); wb = memoryview(buf)[4 + ml:]
            emit('log', f"/fl/task inline: metadata OK, weights={len(wb):,} bytes")
            if len(wb) < EXPECTED_WEIGHT_BYTES:
                emit('log', f"⚠️ inline truncated at {len(wb):,}; retrying"); time.sleep(10); continue
            return md, wb
        except (AuthRejected, CoordinatorRejected):
            raise
        except KeyboardInterrupt:
            raise
        except Exception as e:
            emit('overlay_hide', {})
            if se.is_set() or (hb and hb.should_stop()): return None, None
            emit('log', f"Task fetch failed: {e}")
            time.sleep(15)
    return None, None      # stop requested or the round already ended: the caller unpacks (metadata, weights)


# =================== LOSS / TRAINING ===================

def _hf_head_identity(url):
    """(content_id, size) of a Hugging Face file WITHOUT following the CDN redirect.
    HF answers the resolve URL with X-Linked-Etag (= sha256 of the LFS file) and X-Linked-Size, so this
    is a tiny request that tells us whether the bytes changed, whatever the commit sha says."""
    try:
        r = requests.head(url, allow_redirects=False, timeout=15)
        cid = r.headers.get("X-Linked-Etag") or r.headers.get("ETag") or ""
        cid = re.sub(r"[^0-9A-Za-z]", "", cid.replace("W/", ""))[:64] or None
        sz = r.headers.get("X-Linked-Size") or (r.headers.get("Content-Length") if r.status_code == 200 else None)
        return cid, (int(sz) if sz and str(sz).isdigit() else None)
    except Exception: return None, None

def _weight_blob_path(role, cid, size, revision):
    d = CHECKPOINT_DIR / "hf_weights" / "blobs"; d.mkdir(parents=True, exist_ok=True)
    key = cid or ("rev-" + re.sub(r"[^0-9A-Za-z]", "", str(revision or "main"))[:40])
    return d / f"{role}__{key}__{int(size or 0)}.safetensors"

def _require_hf_url(url, label):
    """The coordinator names the weight URLs. Only https://huggingface.co is accepted, so a wrong or
    hostile coordinator cannot point the client at another host (one on the user's LAN, say)."""
    from urllib.parse import urlsplit
    try: u = urlsplit(str(url)); ok = u.scheme == "https" and u.hostname == "huggingface.co" and u.port in (None, 443) and not u.username
    except ValueError: ok = False
    if not ok: raise RuntimeError(f"{label}: weight URL is not on https://huggingface.co, refused: {str(url)[:120]}")
    return url

def fetch_weights_from_hf(md, se, emit):
    wcfg = md.get("weights") or {}
    if wcfg.get("source") != "huggingface": raise RuntimeError("Task metadata does not advertise Hugging Face weights.")
    repo_id = wcfg.get("repo") or HF_MODEL_REPO_ID
    revision = wcfg.get("revision") or "main"; files = wcfg.get("files") or {}
    model_info = files.get("model") or {}; engram_info = files.get("engram") or {}
    model_url = model_info.get("url") or f"https://huggingface.co/{repo_id}/resolve/{revision}/model_bf16.safetensors"
    engram_url = engram_info.get("url") or f"https://huggingface.co/{repo_id}/resolve/{revision}/engram_bf16.safetensors"
    _require_hf_url(model_url, "model_bf16.safetensors")
    if ENGRAM_ACTIVE: _require_hf_url(engram_url, "engram_bf16.safetensors")
    # SHA-256 published by the coordinator (from the HF LFS listing); None/absent -> not verified
    expected_sha = {"model": (model_info.get("sha256") or "").lower() or None,
                    "engram": (engram_info.get("sha256") or "").lower() or None}
    jobs = []     # (role, url, path, size, label, cached)
    for role, url, info, label, active in (("model", model_url, model_info, "model_bf16.safetensors", True),
                                           ("engram", engram_url, engram_info, "engram_bf16.safetensors", bool(ENGRAM_ACTIVE))):
        if not active: continue
        cid, hsize = _hf_head_identity(url)
        size = info.get("size") or hsize
        if not size:
            try: size = int(requests.head(url, allow_redirects=True, timeout=30).headers.get("content-length", 0) or 0) or None
            except Exception: pass
        path = _weight_blob_path(role, cid, size, revision)
        cached = path.exists() and ((size is not None and path.stat().st_size == int(size)) or (size is None and path.stat().st_size > 10_000_000))
        jobs.append((role, url, path, size, label, cached, cid))
    need = [j for j in jobs if not j[5]]
    if need:
        emit("status", "downloading"); emit("overlay_show", {"title_key": "dl_weights", "indeterminate": False})
        emit("log", f"Downloading {', '.join(j[4] for j in need)} from Hugging Face...")
        for role, url, path, size, label, cached, cid in need:
            _download_file_with_progress(url, path, emit, se, expected_size=size, label=label)
            want = expected_sha.get(role)
            if want:
                got = _sha256_file(path)
                if got != str(want).lower():
                    try: path.unlink()
                    except OSError: pass
                    raise RuntimeError(f"{label} SHA-256 mismatch: expected {want}, got {got}")
    hits = sum(1 for j in jobs if j[5])
    emit("log", f"Weight cache: {hits}/{len(jobs)} hit ({100 * hits // max(1, len(jobs))}%)")
    for role, url, path, size, label, cached, cid in jobs:
        if cached:
            emit("log", f"♻️ {label} unchanged on Hugging Face ({(cid or 'rev ' + str(revision))[:10]}…): using cached copy, no download")
        try: os.utime(path, None)            # mark as the one in use for pruning
        except Exception: pass
    emit("overlay_hide", {}); emit("status", "preparing")
    paths = {j[0]: j[2] for j in jobs}
    exp_model = int(md.get("modelSize") or EXPECTED_MODEL_SIZE)
    exp_engram = int(md.get("engramParams") or EXPECTED_ENGRAM_SIZE)
    iw = _load_safetensors_flat(paths["model"], exp_model, "model weights")
    ie = _load_safetensors_flat(paths["engram"], exp_engram, "engram weights") if ENGRAM_ACTIVE else None
    try:
        for p in CHECKPOINT_DIR.rglob("*" + _PART_SUFFIX):
            if _PART_SUFFIX == ".part" and re.search(r"\.gpu-[0-9a-f]{8}\.part$", p.name): continue   # a --gpu worker's
            busy = _DOWNLOAD_LOCKS.get(p.with_name(p.name[:-len(_PART_SUFFIX)]))
            if busy is not None and busy.locked(): continue   # another thread is still downloading it
            try: p.unlink()
            except Exception: pass
    except Exception: pass
    return iw, ie

def prefetch_latest_hf_weights(se=None, emit=None, repo_id=None):
    """Warm the content-addressed cache for the model repo's latest revision.

    Runs after an upload has been handed off. It never asks the coordinator for
    a task, so it cannot reserve a pool slot that this client will not train.
    """
    try:
        if os.environ.get("CROWDGPT_PREFETCH", "1") == "0": return
        if se is not None and not _wait_for_upload(se): return     # let the delta upload finish first
        repo = repo_id or HF_MODEL_REPO_ID
        r = requests.get(f"https://huggingface.co/api/models/{repo}", timeout=15)
        if not r.ok: return
        revision = r.json().get("sha")
        if not revision: return
        for role, fn, active in (("model", "model_bf16.safetensors", True),
                                 ("engram", "engram_bf16.safetensors", bool(ENGRAM_ACTIVE))):
            if not active or (se is not None and se.is_set()): continue
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{fn}"
            cid, size = _hf_head_identity(url)
            path = _weight_blob_path(role, cid, size, revision)
            if path.exists() and (size is None or path.stat().st_size == int(size)): continue
            _download_file_with_progress(url, path, emit or (lambda *a, **k: None), se,
                                         expected_size=size, label=fn)
    except Exception as e:
        log.debug(f"prefetch skipped: {e}")

def _splitk_grad_x(g, w, k_step=16384, force=False):
    """``g @ w`` summed over K slices instead of one long reduction.

    The head's input gradient is (chunk x 151 669) @ (151 669 x 1536): a tiny
    output over a K of 151 669. Measured on an M1 Max, that single GEMM runs at
    0.78 TFLOPS while the same FLOPs in slices of at most 32k run at 6.1-6.5,
    worth ~2 s of a 6.8 s step. Splitting adds fp32 summation-order noise only
    (max |diff| 3e-2 on values of magnitude ~400). Other devices keep one GEMM.
    """
    if not force and (g.device.type != "mps" or w.shape[0] <= k_step):
        return g @ w
    acc = torch.zeros(*g.shape[:-1], w.shape[1], dtype=g.dtype, device=g.device)
    for k in range(0, w.shape[0], k_step):
        acc += g[..., k:k + k_step] @ w[k:k + k_step]
    return acc


class _SplitKLinear(torch.autograd.Function):
    """F.linear whose input gradient goes through ``_splitk_grad_x``."""
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = _splitk_grad_x(g, w) if ctx.needs_input_grad[0] else None
        gw = g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return gx, gw


def _head_linear(x, w):
    """The vocab projection: split-K on MPS, plain F.linear everywhere else."""
    return _SplitKLinear.apply(x, w) if x.device.type == "mps" else F.linear(x, w)


def _chunk_ce(xs, w, ys, pos_step=64):
    """Cross-entropy without materialising the whole logits chunk in fp32.

    The fp32 upcast is the peak-memory hotspot ([B, chunk, vocab] doubles in
    size), so project a slice of positions at a time and accumulate the fp32
    sum. The final divide reproduces cross_entropy(reduction='mean') numerics.
    """
    B, T, _ = xs.shape
    total = torch.zeros((), dtype=torch.float32, device=xs.device)
    for i in range(0, T, pos_step):
        logits = _head_linear(xs[:, i:i + pos_step].to(w.dtype), w)
        total = total + F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE).float(),
            ys[:, i:i + pos_step].reshape(-1),
            reduction="sum",
        )
    return total / (B * T)


def _fused_head_pass(xe, w, y, loss_chunk, need_x, need_w):
    """The vocab head's loss, and optionally its gradients, in one pass over the chunks.

    Same value as `_chunk_ce` summed over `loss_chunk` slices and divided by the chunk
    count. For each chunk the fp32 logits become their own gradient in place
    (softmax - onehot, scaled by that chunk's share of the loss), feed the input and
    weight gradients, and are freed: one projection per chunk, one chunk of logits live.
    """
    B, T, _ = xe.shape
    nc = max(1, math.ceil(T / loss_chunk))
    total = torch.zeros((), dtype=torch.float32, device=xe.device)
    gx = torch.empty_like(xe) if need_x else None
    gw = torch.zeros_like(w) if need_w else None
    for i in range(0, T, loss_chunk):
        xs = xe[:, i:i + loss_chunk].to(w.dtype)
        n = xs.shape[0] * xs.shape[1]
        x2 = xs.reshape(n, -1)
        y2 = y[:, i:i + loss_chunk].reshape(-1)
        valid = y2 != -100                      # F.cross_entropy's ignore_index
        tgt = y2.clamp_min(0).unsqueeze(1)
        # log_softmax rather than logsumexp: 3.8 vs 9.2 ms per [512, 151 669] on an M1 Max.
        logp = torch.log_softmax(F.linear(x2, w).float(), dim=-1)
        total = total - (logp.gather(1, tgt).squeeze(1) * valid).sum() / n
        if not (need_x or need_w):
            continue
        grad = logp.exp_()
        grad.scatter_add_(1, tgt, -valid.to(grad.dtype).unsqueeze(1))
        grad.mul_((valid.to(grad.dtype) / (n * nc)).unsqueeze(1))
        grad = grad.to(w.dtype)
        if need_x: gx[:, i:i + loss_chunk] = _splitk_grad_x(grad, w).reshape(xs.shape).to(xe.dtype)
        if need_w: gw.addmm_(grad.t(), x2)
        del logp, grad
    return total / nc, gx, gw


class _FusedHeadCE(torch.autograd.Function):
    """Vocab projection + cross-entropy whose gradients are computed in forward."""
    @staticmethod
    def forward(ctx, xe, w, y, loss_chunk):
        lo, ctx.gx, ctx.gw = _fused_head_pass(xe, w, y, loss_chunk, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return lo

    @staticmethod
    def backward(ctx, g):
        gx, gw = ctx.gx, ctx.gw
        ctx.gx = ctx.gw = None                  # hand the buffers over instead of holding them
        if gx is not None: gx.mul_(g)
        if gw is not None: gw.mul_(g)
        return gx, gw, None, None


def _fused_head_loss(xe, w, y, loss_chunk):
    """The head loss; with autograd on, its gradients are already computed when it returns."""
    if torch.is_grad_enabled() and (xe.requires_grad or w.requires_grad):
        return _FusedHeadCE.apply(xe, w, y, loss_chunk)
    return _fused_head_pass(xe, w, y, loss_chunk, False, False)[0]

def _fwl(m, x, y, sl, ua, ad, ls=1.0, preview=False, loss_chunk=LOSS_CHUNK):
    sd = ad if ua else None; nc = max(1, math.ceil(sl / loss_chunk))
    ckpt = bool(getattr(m, 'use_ckpt', True))
    loss_ckpt = bool(getattr(m, 'use_loss_ckpt', ckpt))
    def compute():
        if getattr(m, "_is_crowd_v17", False):
            return m.forward_loss(x, y, sl=sl, stream_dtype=sd, loss_chunk=loss_chunk)
        # Only read lm_head when the MX250 path is enabled; other models need not have one.
        host_weight = m.lm_head.weight if _MX250_ATTN_DEVICE is not None else None
        if (host_weight is not None and m.main_device == _MX250_ATTN_DEVICE
                and not ua and host_weight.device.type == "cpu" and host_weight.dtype == torch.float32
                and m.wte.weight is host_weight and sl == x.shape[1] and sl % loss_chunk == 0
                and y.min().item() >= 0 and y.max().item() < len(host_weight)):
            from mx250_head import StreamedCrossEntropy
            if not getattr(m, "_mx250_stream_reported", False):
                log.info("MX250 vocabulary streaming active: up to 512 rows per block, %.0f MiB head weight in RAM",
                         host_weight.numel() * host_weight.element_size() / 1024**2)
                m._mx250_stream_reported = True
            xe = m.forward_features(x, use_chunked=True, use_ckpt=ckpt, stream_dtype=None, head_w=host_weight)
            from mx250_budget import choose_rows, gpu_available, BudgetError
            try:
                rows = choose_rows(gpu_available(xe.device), 512, 16 * (xe.numel() // xe.size(-1) + xe.size(-1)))
            except BudgetError as exc:
                raise CohortAbort(str(exc)) from exc
            if rows != getattr(m, "_mx250_last_rows", None):
                log.info("MX250 vocabulary block now %d rows", rows)
                m._mx250_last_rows = rows
            lo = StreamedCrossEntropy.apply(xe, host_weight, y, rows)
            return lo, xe, host_weight
        w = m.head_weight(sd)
        xe = m.forward_features(x, use_chunked=True, use_ckpt=ckpt, stream_dtype=sd, head_w=w)
        y_dev = y.to(xe.device)
        # When memory is tight, the fused head keeps one chunk of logits live by computing
        # its gradients in forward (M1 Max, bs 2: 979 ms / 2.99 GiB, against 1160 ms /
        # 3.83 GiB for checkpointed chunks). With room to spare, plain chunks are faster
        # still (924 ms) but keep every chunk's logits until backward (6.83 GiB).
        if loss_ckpt: return _fused_head_loss(xe, w, y_dev, loss_chunk), xe, w
        lo = sum(_chunk_ce(xe[:, i:i + loss_chunk, :], w, y_dev[:, i:i + loss_chunk], pos_step=loss_chunk)
                 for i in range(0, sl, loss_chunk)) / nc
        return lo, xe, w
    if ua:
        with torch.autocast(device_type=m.main_device.type, dtype=ad): lo, xe, w = compute()
    else: lo, xe, w = compute()
    cards = []
    if preview:
        try:
            with torch.no_grad():
                B, T, C = xe.shape
                items = [(b, T - 1) for b in range(min(B, 3))]
                for offset in (24, 48, 72):
                    p = T - offset - 1
                    if p >= 9: items.append((0, p))
                items = items[:6]
                _pver = "v1.7" if getattr(m, "_is_crowd_v17", False) else "v1.6"
                for b, p in items:
                    if p < 9 or p >= T: continue
                    start = max(0, p - 9); ctx_ids = x[b, start:p + 1].tolist(); target_id = int(y[b, p].item())
                    hidden = xe[b, p, :].unsqueeze(0).to(w.device, dtype=w.dtype); logits = F.linear(hidden, w).float()
                    probs = torch.softmax(logits[0], dim=-1); prob, pred = torch.max(probs, dim=0); pred_id = int(pred.item())
                    cards.append({'context': decode_ids(ctx_ids, model_version=_pver), 'target': decode_one(target_id, model_version=_pver), 'pred': decode_one(pred_id, model_version=_pver), 'match': bool(pred_id == target_id), 'prob': safe_float(prob.item()), 'target_id': int(target_id), 'pred_id': int(pred_id)})
        except Exception: cards = []
    return lo * ls, cards

# Batch-size state shared between the sizing call, the OOM ladder and the
# request headers. An OOM downscale is legitimate on a small card, but the
# server keys a peer's identity off the batch size it declared, so a silent
# halving used to look like a different machine and the delta got flagged as a
# cross-check outlier. Declared is what we sized for; downscales count the
# reductions, so the coordinator can tell "small card" from "claiming to be big".
_BS_STATE = {"declared": 0, "declared_v17": 0, "downscales": 0}

_OOM_MARKERS = ("out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
                "cublas_status_not_initialized", "cusolver_status_alloc_failed")

def _is_oom(e):
    """Allocation failures count as OOM, including cuBLAS/cuDNN handle creation: when the GPU is full they fail
    with CUBLAS_STATUS_ALLOC_FAILED instead of 'out of memory' and used to skip the VRAM ladder entirely."""
    if isinstance(e, torch.cuda.OutOfMemoryError): return True
    if isinstance(e, RuntimeError):
        m = str(e).lower()
        return any(k in m for k in _OOM_MARKERS)
    return False

def _clear_accel_cache(device):
    try:
        if device is not None and device.type == 'cuda': torch.cuda.empty_cache()
        elif device is not None and device.type == 'xpu': torch.xpu.empty_cache()
        elif device is not None and device.type == 'mps': torch.mps.empty_cache()
    except Exception: pass
    gc.collect()

def _oom_rung_changes_placement(stage):
    """Rungs 4/5 only shrink the loss chunk; rebuilding Adam would lose its moments."""
    return int(stage) not in (4, 5)

class DegradeLadder:
    def __init__(self, model, on_step_down=None, *, allow_cpu_fallback=True):
        self.allow_cpu_fallback = allow_cpu_fallback
        self.model = model; self.stage = 0
        base_chunk = getattr(model, 'loss_chunk_hint', LOSS_CHUNK)
        self.loss_chunk = min(base_chunk, 128) if model.backend_name == "ROCM" else base_chunk
        self.on_step_down = on_step_down
    def step_down(self, emit) -> bool:
        m = self.model
        while True:
            self.stage += 1; s = self.stage
            if s == 1:
                if not m.head_on_gpu: continue
                if not _ladder_host_ram_ok(m, False, m.gpu_layers, emit):
                    emit('log', "   host-RAM guard: rung 1 would exceed the RAM reserve; skipping"); continue
                emit('log', "🔻 VRAM rung 1: head weights → system RAM"); m.force_head_cpu()
            elif s == 2:
                if m.gpu_layers <= 0: continue
                cur, nxt = m.gpu_layers, m.gpu_layers // 2
                n_total_blocks = len(getattr(m, "blocks", ())) or N_LAYERS
                if not _ladder_host_ram_ok(m, bool(m.head_on_gpu) and nxt >= n_total_blocks, nxt, emit):
                    emit('log', "   host-RAM guard: rung 2 would exceed the RAM reserve; skipping"); continue
                emit('log', f"🔻 VRAM rung 2: resident blocks {cur} → {nxt}"); m.set_gpu_layers(nxt)
            elif s == 3:
                if m.gpu_layers <= 0: continue
                if not _ladder_host_ram_ok(m, False, 0, emit):
                    emit('log', "   host-RAM guard: rung 3 would exceed the RAM reserve; skipping"); continue
                emit('log', "🔻 VRAM rung 3: all blocks streamed"); m.set_gpu_layers(0)
            elif s == 4:
                old, new = self.loss_chunk, max(32, self.loss_chunk // 2)
                if new == old: continue
                self.loss_chunk = new; emit('log', f"🔻 VRAM rung 4: LOSS_CHUNK {old} → {new}")
            elif s == 5:
                old, new = self.loss_chunk, max(16, self.loss_chunk // 2)
                if new == old: continue
                self.loss_chunk = new; emit('log', f"🔻 VRAM rung 5: LOSS_CHUNK {old} → {new}")
            elif s == 6:
                if m.main_device.type == 'cpu': return False
                if not self.allow_cpu_fallback:
                    raise CohortMemoryAbort("GPU memory exhausted. This cohort cannot switch to CPU during a round.")
                if not _ladder_host_ram_ok(m, False, 0, emit, engram_on_gpu=False):
                    emit('log', "   host-RAM guard: rung 6 (CPU-only) would exceed the RAM reserve; skipping"); continue
                emit('log', "🔻 VRAM rung 6: hard fallback — CPU-only"); m.to_cpu_only(); self.loss_chunk = 16
            else: return False
            break
        if self.on_step_down is not None:
            try: self.on_step_down(self)
            except CohortAbort: raise
            except Exception: pass
        _clear_accel_cache(m.accel_device); return True

def _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    while True:
        try:
            lo, cards = _fwl(model, x, y, sl, ua, ad, ls, preview=preview, loss_chunk=ladder.loss_chunk)
            if not getattr(model, "_is_crowd_v17", False):
                lo = _add_mtp(model, lo, x, y, loss_scale=ls)
            lo.backward()
            if getattr(model, "_mx250_stream_reported", False) and not getattr(model, "_mx250_micro_reported", False):
                emit("log", "MX250 first micro-step OK: forward and backward completed.")
                model._mx250_micro_reported = True
            return lo, cards
        except RuntimeError as e:
            if not _is_oom(e): raise
            emit('log', f"💥 OOM detected: {str(e).splitlines()[0]}"); _clear_accel_cache(model.accel_device)
            if _MX250_ATTN_DEVICE is not None:
                import traceback
                for frame in traceback.extract_tb(e.__traceback__)[-8:]:
                    emit('log', f"MX250 OOM location: {Path(frame.filename).name}:{frame.lineno} {frame.name}: {frame.line or ''}")
                raise CohortAbort("MX250: CUDA memory exhausted; stopping this round before an incomplete update.") from e
            # Checkpointing is the cheapest rung: restore it before giving up GPU
            # residency or lowering the batch size.
            if getattr(model, "_is_crowd_v17", False):
                eff = int(getattr(model, "effective_layers", 28))
                if int(getattr(model, "ckpt_blocks", eff)) < eff or not getattr(model, "use_loss_ckpt", True):
                    model.ckpt_blocks = eff
                    model.use_ckpt = True
                    model.use_loss_ckpt = True
                    for p in model.parameters(): p.grad = None
                    emit('log', f"   re-enabled full CrowdV17 checkpointing ({eff}/{eff} blocks + loss); retrying same batch")
                    continue
            if not getattr(model, 'use_ckpt', True) or not getattr(model, 'use_loss_ckpt', True):
                model.use_ckpt = True
                model.use_loss_ckpt = True
                for p in model.parameters(): p.grad = None
                emit('log', "   re-enabled activation checkpointing; retrying same batch")
                continue
            # A backward that died mid-flight can leave partially written grads. Drop every
            # parameter's grad (including sparse engram rows) before retrying; optimizers keep
            # their Adam moments, so no rebuild is needed. This also discards grads accumulated
            # earlier in the window — correctness beats reusing a contaminated accumulator.
            for p in model.parameters(): p.grad = None
            if not ladder.step_down(emit): emit('log', "💀 OOM even at CPU-only"); raise
            emit('log', f"   retrying same batch at ladder stage {ladder.stage}")

def _sha256_hex(data): return hashlib.sha256(data).hexdigest()

def _sha256_file(path, piece=8 * 1024 * 1024):
    hs = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(piece), b''): hs.update(b)
    return hs.hexdigest()

def orchestrator_urls(default=None):
    """The primary URL plus CROWDGPT_ORCHESTRATORS (comma-separated), in order, without duplicates."""
    urls = [str(default or DEFAULT_SERVER).rstrip("/")]
    for item in (os.environ.get("CROWDGPT_ORCHESTRATORS") or "").split(","):
        item = item.strip().rstrip("/")
        if item and item not in urls: urls.append(item)
    return urls

def _failover_url(url, urls):
    """The URL that follows `url` in the ring of orchestrators, or `url` itself when no base matches."""
    for i, base in enumerate(urls):
        if url.startswith(base):
            rest = url[len(base):]
            return urls[(i + 1) % len(urls)] + rest
    return url

def _post_json_with_retry(url, payload, h, emit, se, timeout=60, retries=4, max_total_wait_s=7200, srv=None, quiet=(), budget_s=None):
    # With budget_s set (e.g. /fl/submit/init), transient server/proxy statuses and network errors
    # are waited out until the budget is spent. With budget_s=None (default, and _finalize_chunked_upload's
    # single-shot probe), only 429/503 wait inline so 5xx/409 still surface to the caller's own logic.
    last_err = None; real_attempts = 0; total_waited = 0.0; transient_waits = 0
    limit_s = budget_s if budget_s is not None else max_total_wait_s
    transient_codes = (409, 429, 500, 502, 503, 504, 524) if budget_s is not None else (429, 503)
    urls = orchestrator_urls(srv)
    current = url
    while True:
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        try:
            r = requests.post(current, json=payload, headers=h, timeout=timeout)
            if r.status_code in transient_codes:
                wait_s = None
                _ra = r.headers.get("Retry-After") if getattr(r, "headers", None) else None
                if _ra is not None:
                    try: wait_s = max(1, int(_ra))
                    except (TypeError, ValueError): wait_s = None
                if wait_s is None: wait_s = min(60, 5 * 2 ** transient_waits)
                if total_waited + wait_s > limit_s: return r
                emit("log", f"⏳ {r.status_code} {current}; waiting {wait_s}s")
                if se.wait(min(wait_s, 3600)): raise KeyboardInterrupt("Stop requested")
                total_waited += wait_s; transient_waits += 1; continue
            if 400 <= r.status_code < 500:
                # A refused submit explains itself in the body, and raise_for_status() throws
                # that away: the operator then sees only "400 Client Error: Bad Request" and
                # cannot tell which server-side check failed. Cost of not doing this: a full
                # night where every round was discarded as "Invalid sparse delta" with no
                # visible reason.
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = None
                if r.status_code not in quiet:   # statuses the caller explains itself
                    emit("log", f"❌ {r.status_code} refused by {current}: "
                                f"{detail if detail is not None else r.text[:300]}")
                if r.status_code not in (408, 425):
                    return r  # The caller needs the coordinator's rejection and its response body.
            r.raise_for_status(); return r
        except KeyboardInterrupt: raise
        except Exception as e:
            last_err = e; real_attempts += 1
            if budget_s is None and real_attempts >= retries: break
            if budget_s is not None and total_waited >= budget_s: break
            wait_s = min(60, 2 ** real_attempts) if budget_s is not None else min(20, 2 ** real_attempts)
            nxt = _failover_url(current, urls)
            if nxt != current:
                emit("log", f"POST retry {real_attempts}/{retries} on {nxt}: {e}"); current = nxt
            else:
                emit("log", f"POST retry {real_attempts}/{retries}: {e}")
            if se.wait(min(wait_s, 3600)):
                raise KeyboardInterrupt("Stop requested")
            total_waited += wait_s
    raise RuntimeError(f"POST {url} failed: {last_err}")

def _get_with_failover(srv, path, *, headers=None, timeout=30, emit=None, se=None,
                       stream=False, params=None, retries=4):
    """GET through the rotating orchestrator list.

    A connection error or timeout moves to the next base URL; an HTTP response
    (including 4xx/5xx) is returned unchanged so the caller keeps its existing
    refusal handling. This is what lets a client waiting on a dead node move to
    a live one instead of polling the dead address forever.
    """
    urls = orchestrator_urls(srv)
    current = urls[0]
    last = None
    for attempt in range(max(1, int(retries))):
        if se is not None and se.is_set():
            raise KeyboardInterrupt("Stop requested")
        try:
            return requests.get(f"{current}{path}", headers=headers, timeout=timeout,
                                params=params, stream=stream)
        except Exception as exc:
            last = exc
            nxt = _failover_url(current, urls)
            if nxt != current:
                if emit is not None:
                    emit('log', f"GET retry {attempt + 1}/{retries} on {nxt}: {exc}")
                current = nxt
            elif emit is not None:
                emit('log', f"GET retry {attempt + 1}/{retries}: {exc}")
            if se is not None and se.is_set():
                raise KeyboardInterrupt("Stop requested")
            time.sleep(min(2, 2 ** attempt))
    raise RuntimeError(f"GET {path} failed on every orchestrator: {last}")

def _release_task_on_coordinator(srv, h, tid, emit=None, se=None):
    """Return an incompatible assignment. Only a confirmed release counts as success."""
    if not srv or not tid:
        return False
    urls = orchestrator_urls(srv)
    for attempt in range(3):
        if attempt:
            delay = 2 ** (attempt - 1)
            if se is None:
                time.sleep(delay)
            elif se.wait(delay):
                return False
        if se is not None and se.is_set():
            return False
        current = urls[attempt % len(urls)]
        try:
            r = requests.post(
                f"{current}/fl/task/release",
                params={"taskId": tid},
                headers=h,
                timeout=5,
            )
            if r.status_code == 200:
                body = r.json()
                if isinstance(body, dict) and isinstance(body.get("released"), bool):
                    if emit is not None:
                        emit('log', f"↩️ Task {tid}: " + ("released." if body["released"] else "no longer assigned."))
                    return body["released"]
                reason = "invalid release response"
            elif r.status_code == 409:
                # The coordinator already has our delta.
                return False
            else:
                reason = f"HTTP {r.status_code}"
                if r.status_code not in (408, 429) and r.status_code < 500:
                    break
        except Exception as exc:
            # A timeout or non-JSON proxy response can follow a successful POST.
            # Repeating the same task ID cannot release a newer assignment.
            reason = type(exc).__name__
    if emit is not None:
        emit('log', f"⚠️ Could not confirm release of task {tid} ({reason}).")
    return False

def _await_async_finalize(srv, h, upload_id, task_id, emit, se):
    """Poll /fl/submit/status on the node that took the chunks until the async finalize lands.

    Only that node knows the upload, so polling deliberately does not fail over.
    Returns the terminal response (200 result, or the stored refusal)."""
    deadline = time.monotonic() + SUBMIT_TRANSIENT_BUDGET_S
    told = False
    while True:
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        try:
            r = requests.get(f"{srv}/fl/submit/status", headers=h,
                             params={"uploadId": upload_id, "taskId": task_id}, timeout=30)
        except Exception as e:
            if time.monotonic() >= deadline: raise
            emit("log", f"Finalize poll retry: {e}")
            if se.wait(5): raise KeyboardInterrupt("Stop requested")
            continue
        if r.status_code == 202:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Async finalize still running after {SUBMIT_TRANSIENT_BUDGET_S}s")
            if not told:
                emit("log", "⏳ Server is finishing the upload in the background; waiting for its result...")
                told = True
            if se.wait(5): raise KeyboardInterrupt("Stop requested")
            continue
        return r

def _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size):
    total = os.path.getsize(delta_path); chunks = max(1, math.ceil(total / chunk_size)); checksum = _sha256_file(delta_path)
    init_payload = {**meta, "totalBytes": total, "chunkSize": chunk_size, "chunks": chunks, "checksum": checksum}
    emit("log", f"Initializing chunked upload: {chunks} chunks, {total / (1024 * 1024):.1f} MB total")
    r = _post_json_with_retry(f"{srv}/fl/submit/init", init_payload, h, emit, se, timeout=60, retries=4, srv=srv, budget_s=SUBMIT_TRANSIENT_BUDGET_S)
    if r.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
    if not 200 <= r.status_code < 300: return r
    j = r.json(); upload_id = j.get("uploadId")
    if not upload_id: raise RuntimeError("Server did not return uploadId")
    for idx in range(chunks):
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        start = idx * chunk_size; end = min(total, start + chunk_size)
        with open(delta_path, 'rb') as f: f.seek(start); part = f.read(end - start)
        part_sha = _sha256_hex(part); attempt = 0; chunk_deadline = time.monotonic() + SUBMIT_TRANSIENT_BUDGET_S
        while True:
            try:
                rr = requests.post(f"{srv}/fl/submit/chunk?uploadId={upload_id}&index={idx}", data=io.BytesIO(part), headers={**h, "Content-Type": "application/octet-stream", "X-Chunk-Sha256": part_sha}, timeout=300)
                if rr.status_code == 413: raise RuntimeError("CHUNK_TOO_LARGE")
                rr.raise_for_status(); break
            except KeyboardInterrupt: raise
            except Exception as e:
                if "CHUNK_TOO_LARGE" in str(e): raise
                if getattr(e, "response", None) is not None and e.response.status_code == 429:
                    try: retry_after = max(1, int(e.response.headers.get("Retry-After", "60")))
                    except (TypeError, ValueError): retry_after = 60
                    emit("log", f"⏳ Server rate-limited chunk {idx+1}/{chunks}; waiting {retry_after}s"); time.sleep(min(retry_after, 3600)); continue
                attempt += 1
                if se.is_set() or time.monotonic() >= chunk_deadline: raise
                emit("log", f"Chunk {idx + 1}/{chunks} retry {attempt}: {e}"); time.sleep(min(30, 2 ** attempt))
        emit("overlay_progress", {"done": end, "total": total}); emit("log", f"  ✓ chunk {idx + 1}/{chunks} ({end / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    emit("log", "Finalizing chunked upload...")
    return _finalize_chunked_upload(srv, h, upload_id, emit, se, task_id=meta.get("taskId"))

def _finalize_chunked_upload(srv, h, upload_id, emit, se, clock=time.monotonic, task_id=None):
    """POST /fl/submit/finalize. Asks for async finalize (202 + poll /fl/submit/status) when
    supported; older synchronous coordinators ignore the flag and answer directly. Once an
    attempt has gone unanswered (5xx, timeout, dropped connection), the coordinator may still
    be working on it: a 409 then means "wait", and a 404 means it no longer knows the upload,
    so neither is reported as a lost round."""
    url = f"{srv}/fl/submit/finalize"
    payload = {"uploadId": upload_id, "async": True}
    if task_id is not None:
        payload["taskId"] = task_id
    unanswered = 0; deadline = None; told = False
    while True:
        try:
            r = _post_json_with_retry(url, payload, h, emit, se, timeout=900, retries=1, srv=srv,
                                      quiet=(404, 409) if unanswered else ())
        except KeyboardInterrupt: raise
        except Exception as e:
            unanswered += 1
            if deadline is None: deadline = clock() + FINALIZE_PENDING_WAIT_S
            if clock() >= deadline:
                raise UploadUnconfirmed(f"no answer to finalize for {FINALIZE_PENDING_WAIT_S // 60} min (last: {e})")
            emit("log", f"Finalize retry {unanswered}: {e}")
            if se.wait(min(FINALIZE_PENDING_POLL_S, 2 ** unanswered)): raise KeyboardInterrupt("Stop requested")
            continue
        if r.status_code == 202:
            return _await_async_finalize(srv, h, upload_id, task_id, emit, se)
        if unanswered and r.status_code == 409:
            if clock() >= deadline:
                raise UploadUnconfirmed(f"the server was still finalizing it after {FINALIZE_PENDING_WAIT_S // 60} min")
            if not told:
                emit("log", f"⏳ The server is still finalizing this upload from the attempt that timed out; "
                            f"checking every {FINALIZE_PENDING_POLL_S}s for up to {FINALIZE_PENDING_WAIT_S // 60} min")
                told = True
            if se.wait(FINALIZE_PENDING_POLL_S): raise KeyboardInterrupt("Stop requested")
            continue
        if unanswered and r.status_code == 404:
            raise UploadUnconfirmed("the coordinator no longer knows this upload: the attempt that timed out "
                                    "most likely finished it, unless the server restarted in between")
        return r

def chunked_submit_delta(srv, h, delta_path, meta, emit, se):
    chunk_size = UPLOAD_CHUNK_BYTES
    while True:
        try: return _chunked_submit_once(srv, h, delta_path, meta, emit, se, chunk_size)
        except UploadUnconfirmed: raise
        except Exception as e:
            msg = str(e)
            if ("CHUNK_TOO_LARGE" in msg or "413" in msg) and chunk_size > 8 * 1024 * 1024:
                chunk_size = max(8 * 1024 * 1024, chunk_size // 2)
                emit("log", f"Chunk too large. Reducing to {chunk_size / (1024 * 1024):.0f} MB and retrying."); continue
            raise

_MTP = {"loaded": False, "cfg": None}


def _mtp_config():
    """``CROWDGPT_MTP_TOKENS`` resolved once. None keeps the stock path untouched."""
    if not _MTP["loaded"]:
        try:
            import crowd_mtp
            _MTP["cfg"] = crowd_mtp.config_from_env()
        except Exception as exc:
            # A broken import must not stop a volunteer training next-token only.
            print(f"⚠️ MTP disabled ({exc})", flush=True)
            _MTP["cfg"] = None
        _MTP["loaded"] = True
    return _MTP["cfg"]


def _attach_mtp(model, emit=None):
    """Give the trunk extra prediction depths when the run asked for them."""
    cfg = _mtp_config()
    if cfg is None: return None
    try:
        import crowd_mtp
        info = crowd_mtp.attach(model, cfg)
    except Exception as exc:
        if emit: emit('log', f"⚠️ MTP could not attach ({exc}); training next-token only")
        return None
    if emit: emit('log', f"🔮 MTP active: {info['depths']} extra depth(s), weight {info['weight']}")
    return cfg


def _add_mtp(model, loss, x, y, loss_scale=1.0):
    """Fold the multi-token term into the step's loss (no-op when unattached).

    Only the whole-trunk path can use it: a MOSAIC/SOLO slice has no readout of
    its own, which is the same reason its local objective is auxiliary-head
    based. Deliberately not wrapped in a bare except — a broken auxiliary loss
    should fail the step loudly rather than silently train something else.
    """
    cfg = _mtp_config()
    if cfg is None: return loss
    import crowd_mtp
    return loss + crowd_mtp.mtp_loss(model, x, y, cfg) * float(loss_scale)


def _build_model(bn, device, iw, ie, emit, bs=1, sl=MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False,
                 autocast=None, model_cfg=None, deltanet_kernel=None):
    # autocast: what the round trains with (None = this backend's native choice). The compile
    # warm-up must use it: a cohort that forces fp32 would otherwise warm up a bf16 graph.
    # Before the weights land on the device, so the check has memory to spare. Cached per device.
    _select_attention(device, sl, _pick_autocast(bn), emit)
    if _is_v17_model_cfg(model_cfg):
        model = CrowdV17(bn, device, model_cfg=model_cfg, gpu_layers=None, bs=bs, sl=sl,
                         u8_override=u8_override, act_bytes_override=act_bytes_override,
                         force_head_cpu=force_head_cpu, optim_offload=optim_offload,
                         deltanet_kernel=deltanet_kernel)
    else:
        model = SotaGPT(bn, device, gpu_layers=None, bs=bs, sl=sl,
                        u8_override=u8_override, act_bytes_override=act_bytes_override,
                        force_head_cpu=force_head_cpu, optim_offload=optim_offload)
    if getattr(model, "engram", None) is not None:
        model.engram.table.to(model.engram_device)
    model.load_base_weights(iw)
    if ENGRAM_ACTIVE and ie is not None and getattr(model, "engram", None) is not None:
        model.engram.table.weight.data.copy_(ie.view(model.engram.table.weight.shape))
        model.engram.table.to(model.engram_device)
    if not getattr(model, "_is_crowd_v17", False):
        _attach_paradigm(model, emit)
        _attach_mtp(model, emit)
    model.train()
    _apply_block_compile(model, bs, sl, _pick_autocast(bn) if autocast is None else autocast, emit)
    return model

def _paradigm_name():
    """The v2 paradigm this run selected, or "" for the stock backprop path."""
    return (os.environ.get("CROWDGPT_PARADIGM", "") or "").strip().lower()


def _attach_paradigm(model, emit=None):
    """Prepare ``model`` for the selected paradigm. Returns the object, or None.

    Selection is by env/CLI only, so an unset ``CROWDGPT_PARADIGM`` leaves the
    stock backprop round completely unchanged — that is the default path and it
    must stay bit-identical for the existing fleet.
    """
    name = _paradigm_name()
    if not name or name == "backprop":
        return None
    try:
        import crowd_paradigm as cp
        par = cp.select(
            name,
            solo_modules=int(os.environ.get("CROWDGPT_SOLO_MODULES", "2") or 2),
            relora_rank=int(os.environ.get("CROWDGPT_RELORA_RANK", "8") or 8),
            mosaic_slices=int(os.environ.get("CROWDGPT_MOSAIC_SLICES", "2") or 2),
            mosaic_local_steps=int(os.environ.get("CROWDGPT_MOSAIC_LOCAL_STEPS") or cp.ParadigmConfig.mosaic_local_steps),
            dust_population=int(os.environ.get("CROWDGPT_DUST_POPULATION", "16") or 16),
            dust_sigma=float(os.environ.get("CROWDGPT_DUST_SIGMA", "0.01") or 0.01),
        )
        info = par.attach(model)
    except Exception as exc:
        if emit: emit('log', f"⚠️ paradigm {name!r} could not attach ({exc}); staying on backprop")
        return None
    model.paradigm_obj = par
    if emit: emit('log', f"🧠 paradigm {name} active: {info}")
    return par


def _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit):
    """One step through the attached paradigm, with the same OOM ladder as backprop.

    The paradigm owns credit assignment, so this is the seam where a foreign
    method plugs into the round loop: ``_fwl``'s single whole-trunk backward is
    only the backprop case.
    """
    par = getattr(model, "paradigm_obj", None)
    if par is None: return _train_step_safe(model, x, y, sl, ua, ad, ls, False, ladder, emit)
    chunk = getattr(ladder, "loss_chunk", LOSS_CHUNK)
    while True:
        try:
            if ua:
                with torch.autocast(device_type=model.main_device.type, dtype=ad):
                    loss = par.step(model, x, y, loss_scale=ls, loss_chunk=chunk)
            else:
                loss = par.step(model, x, y, loss_scale=ls, loss_chunk=chunk)
            return torch.tensor(float(loss)), []
        except RuntimeError as e:
            if not _is_oom(e): raise
            if emit: emit('log', f"💥 OOM in paradigm {par.name}; walking the degrade ladder")
            _clear_accel_cache(model.accel_device)
            for prm in model.parameters(): prm.grad = None
            if not getattr(model, 'use_ckpt', True):
                model.use_ckpt = True; continue
            if not ladder.step_down(emit): raise


def _train_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    """Dispatch one step: paradigm-driven when one is attached, else backprop."""
    if getattr(model, "paradigm_obj", None) is not None:
        return _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit)
    return _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit)


@torch.no_grad()
def _sync_replica_weights(primary, replicas):
    """Broadcast primary model weights to secondary local GPU replicas."""
    src_params = list(primary.parameters())
    devs = set()
    for rep in replicas:
        for sp, rp in zip(src_params, rep.parameters()):
            rp.data.copy_(sp.data, non_blocking=True)
            if rp.device.type in ("cuda", "xpu"):
                devs.add(rp.device)
    for dev in devs:
        try:
            if dev.type == "cuda": torch.cuda.synchronize(dev)
            elif dev.type == "xpu": torch.xpu.synchronize(dev)
        except Exception:
            pass


@torch.no_grad()
def _reduce_replica_grads(primary, replicas):
    """Sum gradients accumulated on secondary local GPU replicas onto the primary model
    (handling both dense parameters and sparse engram tables), then clear replica grads."""
    prim_params = list(primary.parameters())
    for rep in replicas:
        dev = getattr(rep, "main_device", None)
        try:
            if dev is not None and dev.type == "cuda": torch.cuda.synchronize(dev)
            elif dev is not None and dev.type == "xpu": torch.xpu.synchronize(dev)
        except Exception:
            pass
        for pp, rp in zip(prim_params, rep.parameters()):
            rg = rp.grad
            if rg is None:
                continue
            rg_t = rg.to(pp.device)
            if rg_t.is_sparse or (pp.grad is not None and pp.grad.is_sparse):
                if pp.grad is None:
                    pp.grad = rg_t.coalesce()
                else:
                    pp.grad = (pp.grad + rg_t).coalesce()
            else:
                if pp.grad is None:
                    pp.grad = rg_t.clone() if rg_t is rg else rg_t
                else:
                    pp.grad.add_(rg_t)
            rp.grad = None


def _partition_microbatches(batches, num_workers):
    """Round-robin split of micro-batches across `num_workers` devices."""
    buckets = [[] for _ in range(max(1, int(num_workers)))]
    for pos, item in enumerate(batches):
        buckets[pos % len(buckets)].append(item)
    return buckets


class _MultiGpuMicrobatchRunner:
    """Runs the micro-batches of one optimizer accumulation window in parallel across multiple
    local GPUs inside ONE client and ONE pool slot.

    Each GPU processes a disjoint subset of the `TARGET_ACCUM_STEPS` micro-batches on identical
    weights, then gradients are summed onto the primary GPU before the single AdamW step. This
    produces the same update as a single-GPU peer while utilizing all local GPUs at once and
    preserving independent external cross-checking.
    """
    def __init__(self, primary, primary_ladder, gpu_indices, bn, bs, sl,
                 u8_override, act_bytes_override, force_head_cpu, emit):
        from concurrent.futures import ThreadPoolExecutor
        self.primary = primary
        self.replicas = []
        self._workers = [(primary, primary_ladder)]
        self._pool = None
        dev_type = primary.main_device.type
        for idx in gpu_indices[1:]:
            if bn in ("CUDA", "ROCM") and not _check_arch_and_warn(emit, idx):
                emit('log', f"[MULTI-GPU] skipping GPU {idx} (incompatible arch)")
                continue
            try:
                if _host_ram_guard_enabled():
                    # Conservative: upper-bounds a replica by the primary's footprint
                    # minus the shared flat weights (replicas have no optimizer of their own).
                    _flats = EXPECTED_MODEL_BYTES + (EXPECTED_ENGRAM_BYTES if ENGRAM_ACTIVE else 0)
                    _need = _model_host_ram_bytes(primary) - _flats + _host_ram_reserve_bytes()
                    if _available_training_ram() < _need:
                        emit('log', f"[MULTI-GPU] low host RAM — stopping replica setup before GPU {idx} (needs ~{_need / 1024**3:.1f} GiB available)")
                        break
            except Exception:
                pass
            dev = torch.device(f"{dev_type}:{idx}")
            try:
                install_hard_vram_cap(dev, SAFETY_MARGIN_GB)
                _clear_accel_cache(dev)
                with _card_budget(dev):
                    if getattr(primary, "_is_crowd_v17", False):
                        rep = CrowdV17(
                            bn, dev, model_cfg=getattr(primary, "model_cfg", None),
                            gpu_layers=None, bs=bs, sl=sl,
                            u8_override=u8_override, act_bytes_override=act_bytes_override,
                            force_head_cpu=force_head_cpu, optim_offload=False,
                            deltanet_kernel=getattr(primary, "deltanet_kernel", None),
                        )
                    else:
                        rep = SotaGPT(
                            bn, dev, gpu_layers=None, bs=bs, sl=sl,
                            u8_override=u8_override, act_bytes_override=act_bytes_override,
                            force_head_cpu=force_head_cpu, optim_offload=False,
                        )
                if getattr(rep, "engram", None) is not None:
                    rep.engram.table.to(rep.engram_device)
                _sync_replica_weights(primary, [rep])
                rep.train()
                self.replicas.append(rep)
                self._workers.append((rep, DegradeLadder(rep, allow_cpu_fallback=primary_ladder.allow_cpu_fallback)))
            except Exception as e:
                emit('log', f"[MULTI-GPU] could not initialize replica on {dev}: {e}; continuing without it")
                _clear_accel_cache(dev)
        if self.replicas:
            self._pool = ThreadPoolExecutor(max_workers=len(self._workers), thread_name_prefix="crowdgpt-mgpu")
            used = [getattr(m.main_device, "index", 0) for m, _ in self._workers]
            emit('log', f"[MULTI-GPU] micro-batch parallelism active across {len(self._workers)} GPUs ({used}) in 1 pool slot")

    @property
    def active(self):
        return bool(self.replicas) and self._pool is not None

    def sync(self):
        if self.replicas:
            _sync_replica_weights(self.primary, self.replicas)

    def run_window(self, batches, sl, ua, ad, ls, emit, step_fn=None):
        """Execute `batches` = [(mi, x, y, want_preview), ...] in parallel across all GPUs,
        reduce grads onto primary, and return [(mi, loss_scalar, numel, cards), ...] sorted by mi."""
        if not batches:
            return []
        fn = step_fn or _train_step
        buckets = _partition_microbatches(batches, len(self._workers))

        def _worker(w_idx, items):
            if not items:
                return []
            m, lad = self._workers[w_idx]
            dev = getattr(m, "main_device", None)
            if dev is not None and dev.type == "cuda" and dev.index is not None:
                try: torch.cuda.set_device(dev.index)
                except Exception: pass
            elif dev is not None and dev.type == "xpu" and dev.index is not None:
                try: torch.xpu.set_device(dev.index)
                except Exception: pass
            if w_idx > 0:
                for p in m.parameters():
                    p.grad = None
            out = []
            for mi, xb, yb, want_prev in items:
                lo, cards = fn(m, xb, yb, sl, ua, ad, ls, want_prev, lad, emit)
                out.append((mi, float(lo.item()), int(xb.numel()), cards))
                del lo
            return out

        futs = [self._pool.submit(_worker, idx, b) for idx, b in enumerate(buckets) if b]
        merged = []
        err = None
        for f in futs:
            try:
                merged.extend(f.result())
            except Exception as e:
                if err is None:
                    err = e
        if err is not None:
            for m, _ in self._workers:
                for p in m.parameters():
                    p.grad = None
            raise err
        _reduce_replica_grads(self.primary, self.replicas)
        merged.sort(key=lambda item: item[0])
        return merged

    def close(self):
        if self._pool is not None:
            try: self._pool.shutdown(wait=True, cancel_futures=True)
            except Exception: pass
            self._pool = None
        devs = [getattr(r, "main_device", None) for r in self.replicas]
        self.replicas.clear()
        self._workers = self._workers[:1]
        for dev in devs:
            _clear_accel_cache(dev)


def _match_grad_layout(opt, args, kwargs):
    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is not None and not p.grad.is_sparse and p.grad.stride() != p.stride():
                p.grad = torch.empty_like(p).copy_(p.grad)

def _ram_adamw(params, **kw):
    """torch.optim.AdamW for weights in RAM, with the same result on Intel and AMD processors.

    The default one takes its square roots from MKL, which on AMD is off by one bit for about one
    value in six. The fused one uses the processor's own instruction, and is faster. It reads the
    gradient in memory order without checking the layout, hence the hook.
    """
    try:   # on a copy, because AdamW fills the groups in before it can refuse
        opt = torch.optim.AdamW([dict(p) if isinstance(p, dict) else p for p in params], fused=True, **kw)
    except (RuntimeError, TypeError):   # PyTorch before 2.4 has no fused AdamW for the CPU
        return torch.optim.AdamW(params, **kw)
    opt.register_step_pre_hook(_match_grad_layout)
    return opt

class _OffloadAdamW:
    """AdamW for GPU-resident parameters with the optimizer state in host RAM (rung 0).

    Grads accumulate and are clipped on the GPU exactly as before. step() copies them into
    (pinned) host buffers, runs torch.optim.AdamW on fp32 host master copies and copies the
    updated weights back. Same hyperparameters and update rule as the on-device AdamW; only the
    VRAM cost changes (weights + grads on the GPU, 8 instead of 16 bytes per parameter).
    """
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01):
        raw = list(params)
        self.pinned = True
        self.params, self.host, self._gbuf = [], [], []
        self._by_id = {}
        host_groups = []
        if raw and isinstance(raw[0], dict):
            for grp in raw:
                h_params = []
                for p in grp["params"]:
                    h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                    g = self._host_like(torch.zeros_like(h))
                    h.requires_grad_(True)
                    self._by_id[id(p)] = len(self.params)
                    self.params.append(p); self.host.append(h); self._gbuf.append(g)
                    h_params.append(h)
                if h_params:
                    host_groups.append({**grp, "params": h_params})
        else:
            for p in raw:
                h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                g = self._host_like(torch.zeros_like(h))
                h.requires_grad_(True)
                self._by_id[id(p)] = len(self.params)
                self.params.append(p); self.host.append(h); self._gbuf.append(g)
            host_groups = self.host
        self.device = self.params[0].device if self.params else None
        self.opt = _ram_adamw(host_groups, lr=lr, betas=betas, weight_decay=weight_decay)
        self.param_groups = self.opt.param_groups

    @torch.no_grad()
    def sync_param(self, param):
        """Copy an in-place GPU parameter mutation (e.g. `_wte_project_step`) back to the host master."""
        idx = self._by_id.get(id(param))
        if idx is not None:
            self.host[idx].copy_(param.detach().to("cpu", dtype=torch.float32))

    def _host_like(self, t):
        if not self.pinned: return t
        try: return t.pin_memory()
        except RuntimeError:
            self.pinned = False   # page-locked RAM refused: plain RAM works, copies are just slower
            return t

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none: p.grad = None
            elif p.grad is not None: p.grad.zero_()

    @torch.no_grad()
    def step(self):
        for p, h, g in zip(self.params, self.host, self._gbuf):
            # A param without a grad is skipped by AdamW, as on the device.
            if p.grad is None: h.grad = None
            else: g.copy_(p.grad, non_blocking=True); h.grad = g
        if self.device is not None: torch.cuda.synchronize(self.device)
        self.opt.step()
        for p, h in zip(self.params, self.host):
            p.copy_(h, non_blocking=True)
        if self.device is not None: torch.cuda.synchronize(self.device)

    def state_dict(self): return self.opt.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state):
        for p, h in zip(self.params, self.host): h.copy_(p.detach().to("cpu", dtype=torch.float32))
        self.opt.load_state_dict(state)

class _MultiOpt:
    def __init__(self, opts): self.opts = [o for o in opts if o is not None]
    def zero_grad(self, set_to_none=True):
        for o in self.opts: o.zero_grad(set_to_none=set_to_none)
    def step(self):
        for o in self.opts: o.step()
    def sync_param(self, param):
        for o in self.opts:
            if hasattr(o, "sync_param"): o.sync_param(param)

    # Optimizer.load_state_dict maps state to parameters by position and checks only the
    # group sizes, so record each child's type and parameter shapes and refuse a change.
    def _layout(self):
        return [(type(o).__qualname__, [tuple(p.shape) for g in o.param_groups for p in g["params"]])
                for o in self.opts]
    def state_dict(self): return {"layout": self._layout(), "optimizers": [o.state_dict() for o in self.opts]}
    def check_state_dict(self, state):
        saved, now = state["layout"], self._layout()
        if saved != now:
            count = lambda layout: [(kind, len(shapes)) for kind, shapes in layout]
            raise ValueError(f"optimizer layout changed: saved {count(saved)}, now {count(now)}")
        if len(state["optimizers"]) != len(now):
            raise ValueError(f"checkpoint has optimizer state for {len(state['optimizers'])} of {len(now)} optimizers")
    def load_state_dict(self, state):
        self.check_state_dict(state)
        for o, s in zip(self.opts, state["optimizers"]): o.load_state_dict(s)

def _env_float_client(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip(): return float(default)
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0 else float(default)
    except (TypeError, ValueError):
        return float(default)

class _EngramAdam:
    """Adam for the sparse engram table, with state only for the rows it has touched.

    torch.optim.SparseAdam allocates two dense float32 tensors the size of the table on its
    first step (`exp_avg`, `exp_avg_sq`): 2 x 1.4 GB for 227,865 x 1536. A task touches
    about 10% of the rows, and the optimizer is rebuilt for every task, so that is 2.8 GB
    of resident memory per task for the 280 MB of state any row will ever read.

    The update and the step counter are the same as SparseAdam's; the moments are kept in a
    compact (rows_seen, dim) buffer plus a row -> slot array, so the footprint follows the
    work instead of the size of the n-gram vocabulary. Rows never touched have m = v = 0,
    and Adam on a zero gradient leaves the parameter unchanged, so storing only touched
    rows is exact, not an approximation.
    """
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, self.betas, self.eps = float(lr), betas, float(eps)
        self.t = 0
        self.n = 0
        self.slot_of_row = None
        self.m = None
        self.v = None

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none or p.grad is None:
                p.grad = None
            elif p.grad.is_sparse:
                p.grad._values().zero_()
            else:
                p.grad.zero_()

    def _ensure_capacity(self, need, dim, device, max_rows=None):
        limit = int(max_rows) if max_rows is not None else None
        if self.m is None:
            cap = max(need, 1024)
            if limit is not None:
                cap = min(limit, cap)
            self.m = torch.zeros((cap, dim), dtype=torch.float32, device=device)
            self.v = torch.zeros((cap, dim), dtype=torch.float32, device=device)
            return
        if need <= self.m.shape[0]:
            return
        cap = max(need, int(self.m.shape[0]) * 2)
        if limit is not None:
            cap = min(limit, cap)
        m = torch.zeros((cap, dim), dtype=torch.float32, device=device)
        v = torch.zeros((cap, dim), dtype=torch.float32, device=device)
        m[:self.n] = self.m[:self.n]
        v[:self.n] = self.v[:self.n]
        self.m, self.v = m, v

    @staticmethod
    def _sqrt_(t):
        """In-place square root, right to the last bit on every processor (see _ram_adamw)."""
        if t.device.type != "cpu": return t.sqrt_()
        a = t.numpy(); np.sqrt(a, out=a)
        return t

    @torch.no_grad()
    def step(self):
        if getattr(self, "_mx250_page_mode", False):
            from mx250_engram_pages import step
            return step(self)
        b1, b2 = self.betas
        self.t += 1
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        lr = self.lr / bc1
        for p in self.params:
            g = p.grad
            if g is None:
                continue
            if not g.is_sparse:
                raise RuntimeError("engram optimizer got a dense gradient; the table must stay sparse=True")
            g = g.coalesce()
            rows = g.indices().reshape(-1)
            if rows.numel() == 0:
                continue
            vals = g.values().to(torch.float32)
            dev = p.device
            if self.slot_of_row is None or self.slot_of_row.numel() != p.shape[0]:
                self.slot_of_row = torch.full((p.shape[0],), -1, dtype=torch.int64, device=dev)
            slots = self.slot_of_row[rows]
            fresh = slots < 0
            if bool(fresh.any()):
                new_rows = rows[fresh]
                start, count = self.n, int(new_rows.numel())
                self._ensure_capacity(start + count, p.shape[1], dev, max_rows=p.shape[0])
                self.slot_of_row[new_rows] = torch.arange(start, start + count, dtype=torch.int64, device=dev)
                self.n = start + count
                slots = self.slot_of_row[rows]
            # Coalesced rows are unique. Tiles update disjoint rows with the same step count.
            if _MX250_ATTN_DEVICE is not None:
                from mx250_budget import host_available, gpu_available, choose_rows, BudgetError
                available = host_available() if dev.type == "cpu" else gpu_available(dev)
                try:
                    block_rows = choose_rows(available, 1024, 8 * 4 * p.shape[1])
                except BudgetError as exc:
                    raise CohortAbort(str(exc)) from exc
            else:
                block_rows = len(rows)
            for start in range(0, len(rows), block_rows):
                pick = slice(start, start + block_rows)
                batch_slots, batch_rows, batch_vals = slots[pick], rows[pick], vals[pick]
                m = self.m[batch_slots]
                v = self.v[batch_slots]
                m.mul_(b1).add_(batch_vals, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(batch_vals, batch_vals, value=1.0 - b2)
                self.m[batch_slots] = m
                self.v[batch_slots] = v
                denom = self._sqrt_(v / bc2).add_(self.eps)
                p.data.index_copy_(0, batch_rows, (p.data[batch_rows] - (m / denom) * lr).to(p.dtype))

    def state_dict(self):
        pages = getattr(self, "_engram_pages", None)
        m, v = pages.state(self.n) if pages is not None else (self.m, self.v)
        return {"t": self.t, "n": self.n, "slot_of_row": self.slot_of_row,
                "exp_avg": m, "exp_avg_sq": v}

    def load_state_dict(self, sd):
        # A unit checkpoint written by the SparseAdam build has a torch optimizer dict here;
        # starting the moments over is harmless (they are per task anyway) and cheaper than
        # translating it.
        if not isinstance(sd, dict) or "t" not in sd:
            return
        dev = self.params[0].device if self.params else None
        self.t, self.n = int(sd["t"]), int(sd["n"])
        slot = sd.get("slot_of_row")
        m, v = sd.get("exp_avg"), sd.get("exp_avg_sq")
        if dev is not None:
            if isinstance(slot, torch.Tensor): slot = slot.to(dev)
            if isinstance(m, torch.Tensor): m = m.to(dev)
            if isinstance(v, torch.Tensor): v = v.to(dev)
        self._engram_pages = None
        self.slot_of_row, self.m, self.v = slot, m, v


def _build_optimizers(model, lr=1e-4, force_mode=None, force_lr=False):
    """force_mode: None = native, "adamw8bit" = force 8bit, "adamw32" = force fp32.
    force_lr: True when a cross-checked cohort receives an explicit server `targetLr`
    (prevents a local `CROWDGPT_CLIENT_*LR` env var from diverging from cohort peers).
    Both must be preserved across OOM-driven rebuilds (_on_step_down) or a client will
    silently flip back to native/1e-4 after a VRAM step-down and fail cross-check."""
    if force_lr:
        base_lr = float(lr)
        eng_lr = float(lr)
    else:
        base_lr = _env_float_client("CROWDGPT_CLIENT_LR", lr)
        eng_lr = _env_float_client("CROWDGPT_CLIENT_ENGRAM_LR", lr)
    eng = getattr(model, "engram", None)
    ep = list(eng.table.parameters()) if (eng is not None and hasattr(eng, "table")) else (list(eng.parameters()) if eng is not None else [])
    # Exclude 1D parameters (LayerNorm/RMSNorm weights/biases, gates), token embeddings
    # (wte/embed_tokens/lm_head), and v1.7 Loop-FiLM/DeltaNet gate projections from weight decay:
    # decaying norm gains toward 0 and shrinking unseen vocab rows destabilizes scale & drift.
    groups = {}
    for n, p in model.named_parameters():
        if n == 'engram.table' or n.startswith('engram.table.'): continue
        no_decay = (
            (p.dim() < 2)
            or n.endswith('wte.weight')
            or n.endswith('embed_tokens.weight')
            or n.endswith('lm_head.weight')
            or ('loop_film' in n)
            or ('loop_emb' in n)
            or ('alpha_proj' in n)
            or ('beta_proj' in n)
        )
        bucket = groups.setdefault(p.device.type, ([], []))
        bucket[1 if no_decay else 0].append(p)
    use_8bit = (_predict_optim(train_backend, force_mode=force_mode) == "adamw8bit"); opts = []
    offload = bool(getattr(model, "optim_offload", False)) and not use_8bit
    for dev_type, (decay_ps, nodecay_ps) in groups.items():
        pgs = []
        if decay_ps: pgs.append({"params": decay_ps, "weight_decay": 0.01})
        if nodecay_ps: pgs.append({"params": nodecay_ps, "weight_decay": 0.0})
        if not pgs: continue
        o = None
        if dev_type == 'cuda' and offload:
            o = _OffloadAdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        elif dev_type == 'cuda' and use_8bit:
            try:
                import bitsandbytes as bnb
                o = bnb.optim.AdamW8bit(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
            except Exception: o = None
        elif dev_type == 'cpu':
            o = _ram_adamw(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        if o is None: o = torch.optim.AdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01, **({} if dev_type == 'cuda' else {"foreach": False}))
        opts.append(o)
    ob = _MultiOpt(opts)
    try: oe = _EngramAdam(ep, lr=eng_lr)
    except Exception: oe = torch.optim.AdamW(ep, lr=eng_lr, weight_decay=0.0)
    return ob, oe

def _clip_base_grads(model, max_norm=None):
    """Clip only dense base-model grads; engram rows are sparse and coalesce in SparseAdam.

    Returns the total norm before clipping (a 0-d tensor), which `_NonFiniteGuard` reads.
    """
    clip = _env_float_client("CROWDGPT_CLIENT_GRAD_CLIP", 1.0) if max_norm is None else float(max_norm)
    return torch.nn.utils.clip_grad_norm_(
        [p for n, p in model.named_parameters() if p.requires_grad and not (n == 'engram.table' or n.startswith('engram.table.'))],
        clip,
    )

def _engram_grads_finite(model):
    """True when all present engram gradients (sparse or dense) are finite."""
    eng = getattr(model, "engram", None)
    if eng is None: return True
    for p in getattr(eng, "table", eng).parameters():
        g = p.grad
        if g is None: continue
        vals = g._values() if g.is_sparse else g
        if getattr(model, "_mx250_stream_reported", False) and g.is_sparse and vals.device.type == "cpu":
            if any(not bool(torch.isfinite(block).all()) for block in vals.split(128, dim=0)):
                return False
            continue
        if vals.numel() > 0 and not bool(torch.isfinite(vals).all()):
            return False
    return True

@torch.no_grad()
def _rescale_partial_grads(model, accum_target, accum_count):
    """Rescale gradients accumulated with `loss_scale = 1/accum_target` when only
    `accum_count < accum_target` micro-steps ran, so gradient clipping sees the true mean."""
    if accum_count <= 0 or accum_count >= accum_target:
        return
    factor = float(accum_target) / float(accum_count)
    for p in model.parameters():
        g = p.grad
        if g is None: continue
        if g.is_sparse:
            g._values().mul_(factor)
        else:
            g.mul_(factor)

NONFINITE_STEP_LIMIT = 3

# --- shared-mode projection ---------------------------------------------------------------
# Measured 2026-11-27 -> 2026-12-04: the wte delta is 90.8% rank-1 and ~80% a constant shift
# that every one of the 151 669 rows receives, which grew ||wte|| from 536 to 970 for 0.24 nat
# of held-out gain while the trunk tensors stayed high-rank. Adam has no restoring force on
# that one direction, so it accumulates. This keeps CROWDGPT_EMB_SHARED of each step's shared
# component and leaves the per-token part untouched: dW <- dW - (1-beta) * mean_rows(dW).
# It is a linear projector with ||P|| = 1 (beta on one direction, 1 elsewhere), applied to the
# step, never to the weights, so enabling it cannot move the model on its own.
_EMB_SHARED = 0.1
try:
    _EMB_SHARED = min(1.0, max(0.0, float(os.environ.get("CROWDGPT_EMB_SHARED", "0.1"))))
except (TypeError, ValueError):
    pass
# Grace period: the projection starts at EMB_SHARED_AT (UTC), about 6 h after the release, so
# the fleet can update first. The switch is keyed to the task's server-side `createdAt`, which
# every member of a pool receives identically; a local clock would let two members of one pool
# straddle the switch and submit one projected and one plain delta.
_EMB_SHARED_AT = os.environ.get("CROWDGPT_EMB_SHARED_AT", "2026-12-05T18:00:00Z")


def _emb_shared_beta(created_ms, override=None):
    """beta for this task, or 1.0 before the switch, when disabled, or when the task has no timestamp."""
    beta = _EMB_SHARED
    if override is not None and not os.environ.get("CROWDGPT_EMB_SHARED"):
        try:
            beta = min(1.0, max(0.0, float(override)))
        except (TypeError, ValueError):
            pass
    if beta >= 1.0:
        return 1.0
    try:
        t0 = datetime.datetime.fromisoformat(
            _EMB_SHARED_AT.replace("Z", "+00:00")).timestamp() * 1000.0
        if created_ms is None or float(created_ms) < t0:
            return 1.0
    except (TypeError, ValueError):
        return 1.0
    return beta


def _wte_row_mean(model, rows=8192):
    """Mean over the rows of wte.weight, chunked so no 0.9 GB temporary is built.

    Accumulated in fp64 where the device supports it: MPS has no float64, and a
    151 669-row sum in fp32 would lose the low bits the projection is meant to keep.
    """
    wte = getattr(model, "wte", None)
    if wte is None:
        return None
    w = wte.weight.detach()
    acc_dtype = torch.float32 if w.device.type == "mps" else torch.float64
    acc = torch.zeros(w.shape[1], dtype=acc_dtype, device=w.device)
    for i in range(0, w.shape[0], rows):
        acc += w[i:i + rows].float().sum(0).to(acc_dtype)
    return acc / w.shape[0]


def _wte_project_step(model, m0, beta):
    """Apply only `beta` of the step's shared component; the rest of the step is unchanged."""
    if m0 is None or beta >= 1.0:
        return
    wte = getattr(model, "wte", None)
    if wte is None:
        return
    w = wte.weight
    dm = (_wte_row_mean(model) - m0) * (1.0 - beta)
    w.data.sub_(dm.to(w.dtype))

def _warmup_lr_scale(opt_step_idx, warmup_steps):
    """Linear LR warmup factor in `(0, 1]` for cold-start AdamW pools.

    `opt_step_idx` is 0-based (number of optimizer steps already applied in this task).
    Returns `1.0` whenever `warmup_steps <= 0`.
    """
    ws = int(warmup_steps or 0)
    if ws <= 0:
        return 1.0
    return min(1.0, (max(0, int(opt_step_idx)) + 1) / float(ws))

def _set_optimizers_lr(ob, oe, base_lr, eng_lr):
    """Apply scalar learning rates to `_MultiOpt` (AdamW / AdamW8bit / _OffloadAdamW) and engram opt."""
    if ob is not None:
        for opt in getattr(ob, "opts", ()) or ():
            for g in getattr(opt, "param_groups", ()) or ():
                g["lr"] = float(base_lr)
    if oe is not None:
        if hasattr(oe, "lr"):
            oe.lr = float(eng_lr)
        for g in getattr(oe, "param_groups", ()) or ():
            g["lr"] = float(eng_lr)

class _NonFiniteGuard:
    """Never let NaN/Inf reach the weights, and never upload them.

    The coordinator answers a delta containing NaN or Inf by banning the whole sending subnet
    for 24 hours (`ban_subnet(..., "submitted NaN/Inf delta")`), so one overflow on one machine
    locks out everyone behind the same /24 or CGNAT. Before this guard a single non-finite
    micro-batch was clipped to NaN, stepped into every weight, trained on for the rest of the
    task and uploaded. The clipped norm is already computed, so checking it costs one sync per
    optimizer step: a non-finite step is skipped (grads dropped, Adam moments untouched), and
    after NONFINITE_STEP_LIMIT of them the task is abandoned instead of burning the rest of it.
    """
    def __init__(self, limit=NONFINITE_STEP_LIMIT, warmup_steps=0, base_lr=None, eng_lr=None):
        self.limit = int(limit); self.skipped = 0; self.applied = 0
        self.warmup_steps = max(0, int(warmup_steps or 0))
        self.base_lr = float(base_lr) if base_lr is not None else None
        self.eng_lr = float(eng_lr) if eng_lr is not None else self.base_lr

    def step(self, model, ob, oe, emit=None, micro_step=0, emb_shared=None):
        """Clip and step both optimizers if the gradients are finite. False → abandon the task."""
        active = getattr(model, "_mx250_stream_reported", False)
        if active:
            import mx250_budget as budget
            def phase(label):
                torch.cuda.synchronize(model.main_device)
                log.info("MX250 Update %d: %s", micro_step, label)
            phase("memory planning")
            try:
                disk, chunk = budget.plan_update(ob, oe, model.main_device)
            except budget.BudgetError as exc:
                raise CohortAbort(str(exc)) from exc
            phase("gradient norm")
        gn = _clip_base_grads(model)
        if (gn is None or bool(torch.isfinite(gn))) and _engram_grads_finite(model):
            if self.warmup_steps > 0 and self.base_lr is not None:
                scale = _warmup_lr_scale(self.applied, self.warmup_steps)
                _set_optimizers_lr(ob, oe, self.base_lr * scale, self.eng_lr * scale)
            beta = _EMB_SHARED if emb_shared is None else emb_shared
            if active: phase("gradients checked, row mean before update")
            _m0 = _wte_row_mean(model) if beta < 1.0 else None
            if active:
                for opt in ob.opts:
                    if budget.is_cpu_adam(opt):
                        phase("CPU AdamW")
                        budget.step_cpu(opt, disk, chunk)
                    else:
                        phase(type(opt).__name__ + " " + str(opt.param_groups[0]["params"][0].device))
                        opt.step()
                phase("base update done")
            else:
                ob.step()
            ob.zero_grad(set_to_none=True)
            if beta < 1.0:
                _wte_project_step(model, _m0, beta)
                wte = getattr(model, "wte", None)
                if wte is not None and hasattr(ob, "sync_param"):
                    ob.sync_param(wte.weight)
            if active:
                phase("Engram update")
            oe.step(); oe.zero_grad(set_to_none=True)
            if active:
                phase("weight update complete")
            self.applied += 1
            return True
        self.skipped += 1
        ob.zero_grad(set_to_none=True); oe.zero_grad(set_to_none=True)
        if emit: emit('log', f"⚠️ Non-finite gradients at micro-step {micro_step}: optimizer step skipped "
                             f"({self.skipped}/{self.limit})")
        return self.skipped < self.limit

def _weights_finite(model, chunk=1 << 24):
    """True when every parameter, engram table included, is finite. Chunked, so the CPU-resident
    engram table never needs a 350 MB boolean temporary."""
    for p in model.parameters():
        flat = p.detach().reshape(-1)
        for i in range(0, flat.numel(), chunk):
            if not bool(torch.isfinite(flat[i:i + chunk]).all()): return False
    return True

def _rss_gb():
    """Resident set of this process in GB, or 0.0 where it cannot be measured.
    psutil first so Windows/macOS report too; the /proc fallback is Linux-only."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 ** 3)
    except Exception:
        pass
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0

def _trim_heap():
    """Hand freed memory back to the OS.

    Every task allocates and drops about 2.5 GB (the flat base weights plus the engram
    copy) and the engram optimizer holds two full-size moment tensors. Python's free()
    returns those blocks to the allocator, not to the system, so without this the
    process keeps the high-water mark of the biggest task it ever ran. On Windows that
    is the difference between 12 GB and 30 GB, because the CRT heap never coalesces.
    """
    gc.collect()
    try:
        if sys.platform == "win32":
            # _heapmin merges free blocks inside the CRT heap and releases whole pages;
            # SetProcessWorkingSetSize(-1, -1) then pushes what is still resident into the
            # standby list. Together they are the Windows equivalent of malloc_trim.
            ctypes.CDLL("msvcrt")._heapmin()
            k32 = ctypes.WinDLL("kernel32")
            k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1),
                                         ctypes.c_size_t(-1))
        elif sys.platform == "darwin":
            # macOS has no malloc_trim; this asks every malloc zone to return free pages.
            ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief(None, 0)
        else:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError): pass  # no trim call on this libc (e.g. musl); gc already ran

def _bf16_from_bytes(buf, offset, nbytes):
    a = np.frombuffer(buf, dtype=np.int16, count=nbytes // 2, offset=offset).copy()
    return torch.from_numpy(a).view(torch.bfloat16)

# ---------------------------------------------------------------------------
# Upload layout
#
# The server merges one flat vector of exactly ``model_size`` values in
# base-model order, and it sends the same vector back for the next round. Two
# paradigms add client-side tensors -- ReLoRA's rank-r factors and the
# SOLO/MOSAIC local heads -- so walking ``named_parameters()`` blindly both
# shifts every offset after them and, for ReLoRA, renames the base weight to
# ``<module>.base.weight``. A real round under those paradigms therefore died in
# the writer with "The size of tensor a (256) must match the size of tensor b
# (192)" (relora) or "a (32) must match b (0)" (solo/mosaic): the tensors ran
# past the reference vector. The helpers below keep the wire format
# byte-identical to the stock model: local tensors are skipped, and a ReLoRA
# adapter is folded into the weight position it actually updates, so the server
# needs no new layout to merge another round.
_LOCAL_ONLY_PREFIXES = ('engram.table.', 'solo_heads.', 'mtp_projs.')

def _lora_layers(model):
    """Map dotted module path -> LoRALinear wrapper (empty when ReLoRA is off)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, _LoRALinear):
            out[name] = mod
    return out

def _is_server_param(name, lora_paths):
    """True when ``name`` occupies a slot in the server's flat vector."""
    if name == 'engram.table' or name.startswith(_LOCAL_ONLY_PREFIXES):
        return False
    parent, _, leaf = name.rpartition('.')
    return not (parent in lora_paths and leaf in ('A', 'B'))

# Sparse-delta state, kept for the life of the process: the error-feedback
# residual is only correct if it survives between rounds (that is the whole point).
_SPARSE = {"feedback": None, "cfg": None, "key": ("unset",), "residual": None}


def _spk2_residual(total):
    """Flat fp16 error-feedback buffer, allocated once and kept for the process.

    fp16 rather than bf16: the residual holds small numbers (a fraction of one round's
    delta) and fp16 has three more mantissa bits exactly where they are needed, at the same
    2 bytes. It is flat, not a per-parameter dict, because the chunk-wise codec rewrites
    arbitrary 4096-position windows of the flat vector — windows that straddle parameters,
    which a name-keyed dict cannot address.
    """
    r = _SPARSE.get("residual")
    if r is None or r.size != total:
        _SPARSE["residual"] = r = np.zeros(int(total), dtype=np.float16)
        print(f"🔻 Sparse error feedback: {r.size * 2 / 1024 ** 3:.2f} GB fp16 residual")
    return r


def _sparse_reset_feedback():
    """Drop the residual at the start of every task.

    Each task starts from a fresh server base and a fresh chunk, so the unsent part of the
    previous task's delta is relative to another base and unrelated data. Carrying it into
    this task adds a stale, client-specific vector to every upload: two honest members on
    the same seed and chunk then ship decorrelated deltas, which is exactly the duo-gate
    false flag (same tokens, same steps, cos ~0.07). The codec encodes a task once, so
    there is no second round in which the residual could legitimately correct anything.
    """
    r = _SPARSE.get("residual")
    if r is not None: r.fill(0)
    try:
        import crowd_sparse
        _SPARSE["feedback"] = crowd_sparse.ErrorFeedback()
    except Exception:
        _SPARSE["feedback"] = None


def _sparse_config(frac=None):
    """Resolve the sparse codec; ``None`` means "do not use it".

    ``frac`` is the sparsity the coordinator asked for.  ``None`` means "no fraction specified":
    if the operator set CROWDGPT_DELTA_CODEC the env decides, otherwise the library default
    applies — *not* "no sparse", which would make a client silently ship dense and be refused.
    """
    key = None if frac is None else round(float(frac), 6)
    if _SPARSE["cfg"] is not None and _SPARSE["key"] == (key,):
        return _SPARSE["cfg"]
    try:
        import crowd_sparse
    except ImportError:
        # An install that predates the module: say it once, plainly, instead of a traceback in the
        # middle of a submit. Returning None makes the caller fall back to a dense delta, which the
        # coordinator will refuse with 426 and a reason — visible, not fatal.
        if not _SPARSE.get("_reported"):
            _SPARSE["_reported"] = True
            log.error("crowd_sparse.py is missing next to client.py: this install cannot produce "
                      "sparse deltas. Run the updater, or copy crowd_sparse.py from the repository.")
        return None
    if key is not None:
        try: cfg = crowd_sparse.SparseConfig(frac=key, error_feedback=True)
        except (TypeError, ValueError): cfg = crowd_sparse.SparseConfig()
    elif os.environ.get("CROWDGPT_DELTA_CODEC"):
        cfg = crowd_sparse.config_from_env()
    else:
        cfg = crowd_sparse.SparseConfig()
    if cfg is not None:
        if _SPARSE["feedback"] is None:
            _SPARSE["feedback"] = crowd_sparse.ErrorFeedback()
        print(f"🔻 Sparse deltas: top {cfg.frac:.2%} of coordinates, "
              f"error feedback {'on' if cfg.error_feedback else 'off'}"
              f"{' (set by the server)' if key is not None else ''}")
    _SPARSE["cfg"] = cfg; _SPARSE["key"] = (key,)
    return cfg


def _sparse_base_block(model, iw_bf16, cfg, feedback):
    """Encode the server-visible delta as top-|value| entries (see `crowd_sparse`).

    Returns ``(block_bytes, stats)``. Every entry carries a **global** index into
    the flat server vector so the server can `index_add_` straight into the weights
    it already holds: it never builds a dense 1.3 GB delta on the receive side.
    With ``cfg.error_feedback`` the dropped mass goes back into ``feedback`` and is
    added to this tensor's next delta, which is what keeps the codec unbiased instead
    of merely small.
    """
    import crowd_sparse
    lora = _lora_layers(model)
    o = 0; pairs = []
    total_abs = sent_abs = 0.0; coords = 0; emitted = 0
    for n, p in model.named_parameters():
        if not _is_server_param(n, lora): continue
        s = p.numel(); flat = p.detach().reshape(-1)
        cur = flat.to('cpu', torch.float32)
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None:
                cur = cur + mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        d = cur - iw_bf16[o:o + s].float()
        if cfg.error_feedback: d = feedback.correct(n, d)
        idx, val = crowd_sparse.select(d, cfg)
        if cfg.error_feedback:
            kept = torch.zeros(s, dtype=torch.float32); kept[idx] = val
            feedback.keep(n, d - kept)
        total_abs += float(d.abs().sum()); sent_abs += float(val.abs().sum())
        coords += s; emitted += int(idx.numel())
        pairs.append((idx + o, val))
        o += s
    if o != iw_bf16.numel():
        raise RuntimeError(f"delta size mismatch: {o} vs {iw_bf16.numel()}")
    stats = {"emitted": emitted, "coords": coords,
             "mass": total_abs, "massSent": sent_abs,
             "feedbackBytes": feedback.bytes()}
    return crowd_sparse.encode_block(pairs, o), stats


def _spk2_base_block(model, iw_bf16, cfg, residual):
    """Encode the flat delta as SPK2: chunk-wise top-k + 2-bit, the SparseLoCo config.

    One pass in `named_parameters()` order — the order the coordinator's flat vector uses.
    The writer aligns its 4096-parameter chunks to that vector and raises unless the pieces
    add up to `iw.numel()`, so a layout regression fails loudly here instead of shipping a
    delta whose coordinates belong to other weights.

    ``residual`` is the flat fp16 error-feedback buffer; the writer adds it before selection
    and rewrites it as `delta - dequantized`, which is the paper's line 15 (`e ← e + Δ − Δ̂`).
    """
    import crowd_sparse
    if not hasattr(crowd_sparse, "SPK2Writer"):
        # A 4.7-era module sitting next to a 4.8 client. Every container is decodable by the
        # coordinator from its magic, so SK1 is always accepted: degrade instead of losing the
        # whole round to an AttributeError.
        log.warning("crowd_sparse.py has no SPK2Writer (an older copy of the module) — sending "
                    "SK1 instead of SK2. Copy crowd_sparse.py from the repository for the 2-bit "
                    "codec.")
        return _sparse_base_block(model, iw_bf16, cfg, _SPARSE["feedback"])
    lora = _lora_layers(model)
    total = int(iw_bf16.numel())
    w = crowd_sparse.SPK2Writer(total, cfg.frac, residual=residual)
    o = 0
    for n, p in model.named_parameters():
        if not _is_server_param(n, lora): continue
        s = p.numel()
        cur = p.detach().reshape(-1).to('cpu', torch.float32)
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None:
                cur = cur + mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        w.feed((cur - iw_bf16[o:o + s].float()).numpy())
        o += s
    if o != total:
        raise RuntimeError(f"delta size mismatch: {o} vs {total}")
    block = w.finish()                       # must run first: it emits the trailing partial chunk
    stats = {"emitted": w.entries, "coords": total, "chunks": w.n_chunks,
             "mass": w.mass_in, "massSent": w.mass_sent,
             "quantErr": getattr(w, "quant_error", None)}   # None from an older crowd_sparse.py
    return block, stats


def _write_delta_file_sparse(path, header_bytes, block, engram_arrays, level=6, piece=64 * 1024 * 1024):
    """Same container as the dense path (gzip of header + base + engram tail), but the
    base block is a sparse entry list. The header declares `baseBytes`, so the server
    finds the engram tail after the entries instead of after `model_size * 2` bytes."""
    with open(path, 'wb') as f, gzip.GzipFile(fileobj=f, mode='wb', compresslevel=level) as gz:
        gz.write(header_bytes); gz.write(block)
        for a in engram_arrays:
            mv = memoryview(np.ascontiguousarray(a)).cast('B')
            for i in range(0, len(mv), piece): gz.write(mv[i:i + piece])
    return os.path.getsize(path)

def _write_base_delta_bf16(gz, model, iw_bf16, piece=16 * 1024 * 1024):
    o = 0
    lora = _lora_layers(model)
    for n, p in model.named_parameters():
        if not _is_server_param(n, lora): continue
        s = p.numel(); flat = p.detach().reshape(-1)
        extra = None
        if n.endswith('.base.weight'):
            mod = lora.get(n[:-len('.base.weight')])
            if mod is not None: extra = mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        for i in range(0, s, piece):
            cur = flat[i:i + piece].to('cpu', torch.float32)
            if extra is not None: cur = cur + extra[i:i + cur.numel()]
            d = (cur - iw_bf16[o + i:o + i + cur.numel()].float()).to(torch.bfloat16)
            gz.write(memoryview(d.view(torch.int16).numpy()).cast('B'))
        flat = cur = d = None; p.data = torch.empty(0, dtype=p.dtype, device=p.device); o += s
    if o != iw_bf16.numel(): raise RuntimeError(f"delta size mismatch: {o} vs {iw_bf16.numel()}")

def _select_rows_by_mass(masses, max_frac=0.10, mass_frac=0.995):
    """Tensor-free core of the engram row selection.

    Chooses the smallest prefix of rows sorted by update mass that covers
    ``mass_frac`` of the total, capped at ``max_frac`` of the table. Returns
    ``(indices, covered, omitted)``; the omitted fraction bounds the per-lookup
    L1 error when a token hits a dropped row, because each row's update norm is
    at most the omitted mass.
    """
    n = len(masses)
    if n == 0: return [], 0.0, 0.0
    total = float(sum(masses))
    if not math.isfinite(total) or total <= 0.0: return [], 0.0, 0.0
    max_frac = min(1.0, max(0.0, float(max_frac)))
    mass_frac = min(1.0, max(0.0, float(mass_frac)))
    budget = max(1, int(math.floor(n * max_frac)))
    order = sorted(range(n), key=lambda i: -masses[i])  # stable: equal masses keep row order
    target = total * mass_frac
    need = budget; running = 0.0
    for k, i in enumerate(order[:budget], 1):
        running += masses[i]
        if running >= target: need = k; break
    keep = min(n, budget, max(1, need))
    selected = [i for i in order[:keep] if masses[i] > 1e-8]
    if not selected: return [], 0.0, 0.0
    covered = float(sum(masses[i] for i in selected)) / total
    return selected, covered, max(0.0, 1.0 - covered)

def _engram_select_rows(row_mass, max_frac=0.10, mass_frac=0.995):
    n = int(row_mass.numel())
    if n == 0: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    idx, covered, omitted = _select_rows_by_mass(row_mass.tolist(), max_frac=max_frac, mass_frac=mass_frac)
    if not idx: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    return torch.tensor(idx, dtype=torch.long, device=row_mass.device), covered, omitted

def _engram_q4_row_bytes(dim):
    """Wire size in bytes of one row-major q4 engram row of width ``dim``."""
    dim = int(dim)
    if dim <= 0:
        raise ValueError(f"Invalid engram dim: {dim}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    return n_blocks * 2 + packed_bytes


def _engram_q4_encode_rows(rows_f32, chunk=4096):
    """Encode ``(n_rows, dim)`` float32 engram deltas into row-major q4 uint8 matrix.

    Wire contract shared with coordinator `_decode_engram_q4_rows`:
    Each row stores ``n_blocks`` little-endian float16 block scales (`<f2`, group size 128)
    followed by ``(dim + 1) // 2`` packed uint8 nibble bytes (low nibble = even col,
    high nibble = odd col, ``nibble = q + 8`` for ``q in [-7, +7]``).
    """
    t = rows_f32 if isinstance(rows_f32, torch.Tensor) else torch.as_tensor(rows_f32)
    if t.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    n_rows, dim = int(t.shape[0]), int(t.shape[1])
    row_bytes = _engram_q4_row_bytes(dim)
    if n_rows == 0:
        return np.empty((0, row_bytes), dtype=np.uint8)
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    pad_dim = n_blocks * ENGRAM_Q4_BLOCK
    scale_len = n_blocks * 2
    out = np.empty((n_rows, row_bytes), dtype=np.uint8)
    for start in range(0, n_rows, chunk):
        end = min(n_rows, start + chunk)
        blk = t[start:end].detach().to(device="cpu", dtype=torch.float32)
        m = end - start
        if pad_dim > dim:
            padded = torch.zeros((m, pad_dim), dtype=torch.float32)
            padded[:, :dim] = blk
        else:
            padded = blk
        grouped = padded.view(m, n_blocks, ENGRAM_Q4_BLOCK)
        max_abs = grouped.abs().amax(dim=2)
        scales_f16 = (max_abs / float(ENGRAM_Q4_LEVELS)).clamp(max=65504.0).to(torch.float16)
        scales_eff = scales_f16.float()
        inv = torch.where(scales_eff > 0.0, 1.0 / scales_eff.clamp_min(1e-30), torch.zeros_like(scales_eff))
        if dim == pad_dim:
            q = torch.round(grouped * inv.unsqueeze(2)).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS).view(m, dim)
        else:
            inv_col = inv.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim]
            q = torch.round(blk * inv_col).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS)
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        if dim % 2 == 1:
            u_pad = torch.full((m, dim + 1), 8, dtype=torch.uint8)
            u_pad[:, :dim] = u
            u = u_pad
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).numpy()
        scale_bytes = scales_f16.numpy().astype("<f2", copy=False).view(np.uint8).reshape(m, scale_len)
        out[start:end, :scale_len] = scale_bytes
        out[start:end, scale_len:] = packed
    return out


def _engram_sparse_delta(table, iew_bf16, frac=None, chunk=32768, codec="bf16"):
    """Upload the rows that actually moved, not a fixed slice of the table.

    Two separate things, and confusing them is what makes the tuning arbitrary:

    * **which rows** — the mass criterion (`CROWDGPT_ENGRAM_DELTA_MASS`, default 0.995):
      sort by update mass and keep the smallest prefix covering that share. That is the
      "every important change is kept" guarantee, and it is what makes the upload shrink
      when the round is concentrated.
    * **how many at most** — the byte budget (`CROWDGPT_ENGRAM_DELTA_MAX_FRAC`, default
      0.10). It is a *ceiling*, not a target, and lowering it is not free: measured on a
      power-law row-mass distribution — what an engram actually looks like — 2% of the rows
      covers only 81.8% of the mass and 1% covers 77.8%. The cumulative mass of a power law
      never ends, so any cap below what 99.5% needs silently discards real update mass while
      still reporting success.

    So the honest lever is not fewer rows but cheaper ones: a row is 1536 bf16 values =
    3072 B, and with ``codec="q4"`` (per-128-block symmetric 4-bit + fp16 scales) the same
    row shrinks to 792 B (3.88x smaller raw, ~2.2-3.8x smaller gzipped, cos ~0.994).
    """
    codec = str(codec or "bf16").strip().lower()
    if codec not in ("bf16", "q4"):
        codec = "bf16"
    n = table.shape[0]; dim = int(table.shape[1]); rn = torch.empty(n, device=table.device)
    ref = iew_bf16.to(table.device) if iew_bf16.device != table.device else iew_bf16
    for i in range(0, n, chunk): rn[i:i + chunk] = (table[i:i + chunk] - ref[i:i + chunk].float()).abs().sum(dim=1)
    max_frac = frac
    if max_frac is None:
        try: max_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MAX_FRAC", "0.10"))
        except (TypeError, ValueError): max_frac = 0.10
    try: mass_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MASS", "0.995"))
    except (TypeError, ValueError): mass_frac = 0.995
    ai, covered, omitted = _engram_select_rows(rn, max_frac=max_frac, mass_frac=mass_frac)
    if len(ai) == 0:
        empty_vals = np.empty((0, _engram_q4_row_bytes(dim)), dtype=np.uint8) if codec == "q4" else np.array([], dtype=np.uint16)
        return np.array([], dtype=np.uint32), empty_vals
    try:
        _med = float(rn.median()); _mean = float(rn.mean())
        _near = float((rn <= 2.0 * _med).float().mean()) if _med > 0 else 0.0
    except Exception:
        _med = _mean = _near = 0.0
    _row_b = _engram_q4_row_bytes(dim) if codec == "q4" else dim * 2
    _mb = len(ai) * _row_b / (1024 * 1024)
    log.info(f"[ENGRAM] {len(ai):,} rows ({len(ai) / max(1, n):.2%} of table, {_mb:.1f} MB {codec}) "
             f"cover {covered:.2%} of update mass"
             + (f" [cap {max_frac:.0%} cut {omitted:.2%}]" if omitted > 1e-4 else "")
             + f" | row mass median {_med:.3g}, mean/median "
               f"{(_mean / _med if _med else 0.0):.2f}, {_near:.0%} of rows within 2x median")
    idx_np = ai.detach().cpu().numpy().astype(np.uint32)
    if codec == "q4":
        row_bytes = _engram_q4_row_bytes(dim)
        sv = np.empty((len(ai), row_bytes), dtype=np.uint8)
        for s in range(0, len(ai), 4096):
            e = min(len(ai), s + 4096)
            sub = ai[s:e]
            sv[s:e] = _engram_q4_encode_rows(table[sub] - ref[sub].float(), chunk=4096)
        return idx_np, sv
    sv = (table[ai] - ref[ai].float()).to(torch.bfloat16).view(torch.int16).detach().cpu().numpy().view(np.uint16)
    return idx_np, sv

def _ngd1_frame(n, scales_f16, packed_bits):
    """One NGD1 frame: magic, (count, block) header, fp16 block scales, sign bits, zlib.

    ``bitorder="little"`` packing and the 1024-param block size are a wire contract with the
    coordinator's decoder; change both sides together. Kept free of numpy so the layout is
    testable without the training stack.
    """
    return zlib.compress(b"NGD1" + struct.pack("<QI", n, 1024) + scales_f16 + packed_bits, 6)

def _ngd1_compress(values):
    """1-bit signs + per-1024 fp16 mean-abs scale + zlib (server-compatible)."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    n = int(arr.size)
    nb = max(1, (n + 1023) // 1024)
    padded = np.zeros(nb * 1024, dtype=np.float32)
    padded[:n] = arr
    matrix = padded.reshape(nb, 1024)
    # The last block is zero-padded: divide by its real length or its scale comes out short.
    counts = np.full(nb, 1024, dtype=np.float64)
    counts[-1] = n - (nb - 1) * 1024
    scales = (np.abs(matrix).sum(axis=1) / counts).astype(np.float16)
    bits = (matrix >= 0).astype(np.uint8)
    packed = np.packbits(bits.reshape(-1), bitorder="little").tobytes()
    return _ngd1_frame(n, scales.tobytes(), packed)

def _write_delta_file_ngd1(path, header_bytes, model, iw_bf16, piece=4_000_000):
    """Framed 1-bit container (NGD2). Only used when no engram tail is present."""
    frames = []
    total = 0
    lora = _lora_layers(model)
    for name, p in model.named_parameters():
        if not _is_server_param(name, lora): continue
        flat = p.detach().reshape(-1); size = flat.numel()
        extra = None
        if name.endswith('.base.weight'):
            mod = lora.get(name[:-len('.base.weight')])
            if mod is not None: extra = mod.delta_weight().detach().reshape(-1).to('cpu', torch.float32)
        for i in range(0, size, piece):
            cur = flat[i:i + piece].to('cpu', torch.float32)
            if extra is not None: cur = cur + extra[i:i + cur.numel()]
            delta = (cur - iw_bf16[total:total + cur.numel()].float()).numpy()
            frames.append(_ngd1_compress(delta))
            total += int(cur.numel())
            del cur, delta
        flat = None
        p.data = torch.empty(0, dtype=p.dtype, device=p.device)
    if total != iw_bf16.numel():
        raise RuntimeError(f"ngd1 delta size mismatch: {total} vs {iw_bf16.numel()}")
    with open(path, 'wb') as f:
        f.write(header_bytes)
        f.write(b"NGD2" + struct.pack("<QI", total, len(frames)))
        for frame in frames:
            f.write(struct.pack("<I", len(frame)))
            f.write(frame)
    return os.path.getsize(path)

def _write_delta_file(path, header_bytes, model, iw_bf16, engram_arrays, level=6, piece=64 * 1024 * 1024):
    with open(path, 'wb') as f, gzip.GzipFile(fileobj=f, mode='wb', compresslevel=level) as gz:
        gz.write(header_bytes); _write_base_delta_bf16(gz, model, iw_bf16)
        for a in engram_arrays:
            mv = memoryview(np.ascontiguousarray(a)).cast('B')
            for i in range(0, len(mv), piece): gz.write(mv[i:i + piece])
    return os.path.getsize(path)

def _bf16_emulated_rocm():
    """True on ROCm GPUs where bf16 is software-emulated rather than native: RDNA1/RDNA2
    (gfx10xx — gfx1010..gfx1036) has no bf16 arithmetic in the ISA, so rocBLAS emulates the
    GEMMs and every bf16 elementwise op pays convert overhead. Measured on gfx1030 (PRO V620,
    ROCm 6.4, bs=2 sl=2048 full-model fwd+bwd+adamw32): emulated-bf16 autocast runs 332 tok/s
    vs 1596 tok/s for fp32 — 4.8x slower; raw GEMM 9.6-11.0 TFLOPS bf16 vs 15.8-19.3 fp32.
    The family-wide claim is inferred from the ISA (no RDNA1/2 part has native bf16; RDNA3 is
    gfx11xx and CDNA2+ is gfx90a/gfx94x, both native), not measured on every variant. fp32 is
    the faster, equally-valid path on gfx10xx, so autocast-bf16 is skipped there by default.
    CROWDGPT_AUTOCAST=bf16 forces bf16 anyway; CROWDGPT_AUTOCAST=fp32 forces fp32 everywhere."""
    try:
        gfx = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "").split(":")[0]
    except Exception:
        return False
    return gfx.startswith("gfx10")

def _pick_autocast(backend):
    if backend in ("DIRECTML", "CPU"): return False, None
    force = (os.environ.get("CROWDGPT_AUTOCAST") or "auto").strip().lower()
    if force == "fp32": return False, None
    try:
        if backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            # ROCm gfx10xx (RDNA1/2): bf16 "works" but is emulated and pathologically slow;
            # prefer fp32 unless bf16 is explicitly forced via CROWDGPT_AUTOCAST.
            skip = backend == "ROCM" and force != "bf16" and _bf16_emulated_rocm()
            if not skip and torch.cuda.is_bf16_supported(): return True, torch.bfloat16
        if backend == "XPU" and hasattr(torch, "xpu") and torch.xpu.is_bf16_supported(): return True, torch.bfloat16
    except Exception: pass
    return False, None

def _cpu_calibration_batch(x, y, full_sl):
    try: limit = int(os.environ.get("CROWDGPT_CPU_CAL_TOKENS", "32"))
    except (TypeError, ValueError): limit = 32
    limit = max(8, min(128, limit)); step_sl = max(1, min(int(full_sl), int(x.shape[1]), int(y.shape[1]), limit))
    return x[:, :step_sl].contiguous(), y[:, :step_sl].contiguous(), step_sl

def _cohort_optimizer(target, emit):
    if target in ("adamw_fp32", "adamw32"):
        if _predict_optim(train_backend) == "adamw8bit":
            emit('log', "[COHORT] pool forces fp32 (client native=adamw8bit, downgrading)")
        return "adamw32"
    if target in ("adamw8bit", "adamw8"):
        if not _optimizer_8bit_available(train_backend):
            raise CohortAbort(f"This task requires AdamW8bit. The selected {train_backend} backend cannot run it.")
        return "adamw8bit"
    if target and target != "any":
        emit('log', f"[COHORT] unknown targetOptimizer={target!r} — using native")
    return None

DEFAULT_CLIENT_LR = 1e-4
MAX_TARGET_LR = 1e-2
MAX_TARGET_WARMUP_STEPS = 32

def _parse_target_warmup_steps(md, default=0, emit=None):
    """Parse and validate `crossCheck.targetWarmupSteps` from task metadata.

    Returns `(warmup_steps, from_server)`. Missing (legacy coordinator) or invalid
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetWarmupSteps")
    if raw is None:
        return int(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    try:
        if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
            raise ValueError("non-integer")
        val = int(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    if val < 0 or val > MAX_TARGET_WARMUP_STEPS:
        if emit is not None:
            emit('log', f"[COHORT] ignoring out-of-range targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    return val, True

def _parse_target_lr(md, default=DEFAULT_CLIENT_LR, emit=None):
    """Parse and validate `crossCheck.targetLr` from task metadata.

    Returns `(lr, from_server)`. Missing (legacy coordinator) or out-of-range
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetLr")
    if raw is None:
        return float(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    try:
        val = float(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    if not math.isfinite(val) or val <= 0.0 or val > MAX_TARGET_LR:
        if emit is not None:
            emit('log', f"[COHORT] ignoring out-of-range targetLr={raw!r} — using {default:g}")
        return float(default), False
    return val, True

def _parse_task_meta(md, emit):
    mc = md.get("modelConfig") or {}
    tid = md.get("taskId"); gs = md.get("globalStep"); sl = int(mc.get("maxSeqLen") or MAX_SEQ_LEN); cc_cfg = md.get("crossCheck") or {}
    # The coordinator's codec instruction, recorded before the cohort checks below so it
    # applies even in a solo/power pool. It is what makes 100 volunteers go sparse without a
    # per-machine env var; `_effective_codec()` still lets a local CROWDGPT_DELTA_CODEC win.
    _srv_codec = str(cc_cfg.get("targetDeltaCodec") or "").strip().lower() or None
    _srv_engram_codec = str(cc_cfg.get("targetEngramCodec") or "").strip().lower() or None
    if (_srv_codec != _SERVER_CODEC.get("codec")
            or cc_cfg.get("targetSparseFrac") != _SERVER_CODEC.get("frac")
            or _srv_engram_codec != _SERVER_CODEC.get("engram_codec")):
        _SERVER_CODEC["codec"] = _srv_codec
        _SERVER_CODEC["frac"] = cc_cfg.get("targetSparseFrac")
        _SERVER_CODEC["engram_codec"] = _srv_engram_codec
        if _srv_codec or _srv_engram_codec:
            emit('log', f"[CODEC] server asks for {_srv_codec or 'default'}"
                        + (f" at {cc_cfg.get('targetSparseFrac'):.1%}" if cc_cfg.get("targetSparseFrac") else "")
                        + (f", engram {_srv_engram_codec}" if _srv_engram_codec else ""))
    cohort_mode = bool(cc_cfg.get("enabled", False))
    cc_seed = cc_cfg.get("targetSeed") if cohort_mode else None
    cc_steps = cc_cfg.get("targetLocalSteps") if cohort_mode else None
    cc_bs = cc_cfg.get("targetBatchSize") if cohort_mode else None
    cc_accum = cc_cfg.get("targetAccumSteps") if cohort_mode else None
    cc_autocast = cc_cfg.get("targetAutocast") if cohort_mode else None
    cc_optim = (cc_cfg.get("targetOptimizer") if cohort_mode else None) or "any"
    if cohort_mode and (cc_seed is None or cc_steps is None or cc_bs is None or cc_accum is None or cc_autocast is None):
        emit('log', "⚠️ Cross-check metadata incomplete; disabling cohort mode for this round")
        cohort_mode = False; cc_seed = cc_steps = cc_bs = cc_accum = cc_autocast = None
    _cc_lr, _cc_lr_from_srv = _parse_target_lr(md, emit=None)
    _cc_warmup, _ = _parse_target_warmup_steps(md, emit=None)
    if cohort_mode: emit('log', f"[COHORT] ENABLED: seed={cc_seed} steps={cc_steps} bs_target={cc_bs} accum={cc_accum} autocast={cc_autocast} optim={cc_optim} lr={_cc_lr:g} warmup={_cc_warmup}")
    else: emit('log', "[COHORT] disabled (server will use Krum for this shard)")
    return tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim

# ---- v3.1: background uploader (max 1 upload in flight; training continues meanwhile) ----
_upload_lock = threading.Lock()
_upload_thread = None
# Set only while the single background uploader runs, so the upload function
# keeps its existing call signature (and its tests stay honest).
_upload_timing = None
# Task id of the delta the uploader is working on. The coordinator re-serves a task to a client until that
# client's delta has landed, so without this guard a client would retrain the very same task while uploading it.
_inflight_task_id = None
# Uploads are aborted only on a real hard shutdown, never by pause/Stop: a
# paused training loop must not kill a POST that already owns a finished round.
_UPLOAD_ABORT = threading.Event()

def _upload_active():
    t = _upload_thread
    return bool(t is not None and t.is_alive())

def _wait_for_upload(se, emit=None, poll=0.5, hb=None):
    """Block until the in-flight upload (if any) finishes. Returns False if stopped (or refused, via hb) first."""
    announced = False
    while _upload_active():
        # A training pause must not cancel an upload, and neither must this wait: returning
        # False only abandons the not-yet-started delta/upload, never the running one. Only a
        # coordinator refusal (hb) or a full Stop (se) makes that delta not worth writing.
        if se is not None and se.is_set(): return False
        if hb is not None and hb.rejected is not None: return False
        if emit is not None and not announced:
            emit('log', "⏳ Previous upload still in progress; this round's delta will upload right after it."); emit('status', 'waiting'); announced = True
        time.sleep(poll)
    return True

def _bg_emit(emit):
    """The uploader must not touch the live training UI: no overlay, no status changes."""
    def _e(ev, *a, **k):
        if ev in ('overlay_show', 'overlay_progress', 'overlay_hide', 'status'): return
        return emit(ev, *a, **k)
    return _e

def _submit_delta_background(srv, h, delta_path, delta_size, meta, emit, se, hb=None, timing=None):
    global _upload_thread, _inflight_task_id
    # Only one upload at a time: if the previous one is still running, hold this (already written) delta until it is done.
    # The previous upload itself is never cancelled here. A refusal (hb) before the hand-over discards this delta.
    if not _wait_for_upload(se, emit, hb=hb) or (hb is not None and not hb.commit()):
        emit('log', "Coordinator refused this client; delta discarded, no upload." if hb is not None and hb.rejected is not None
             else "Stopped while waiting to upload; delta discarded.")
        try: os.unlink(delta_path)
        except OSError: pass
        if timing is not None: timing.finish(ok=False, error="upload_not_started")
        return False
    with _upload_lock:
        _tid_up = (meta or {}).get("taskId")
        def _run():
            global _upload_timing, _inflight_task_id
            ok = False
            _upload_timing = timing
            try:
                ok = _upload_delta_file(srv, h, delta_path, delta_size, meta, _bg_emit(emit), _UPLOAD_ABORT)
            except BaseException as e:
                try: emit('log', f"Upload failed: {e}")
                except Exception: pass
                try: os.unlink(delta_path)
                except OSError: pass
            finally:
                _upload_timing = None
                if _inflight_task_id == _tid_up: _inflight_task_id = None
                if timing is not None: timing.finish(ok=ok, error=None if ok else "upload_failed")
        _inflight_task_id = _tid_up
        _upload_thread = threading.Thread(target=_run, daemon=True, name="crowdgpt-upload")
        _upload_thread.start()
    return True

def _join_upload(se=None, timeout=None):
    """Wait for the background upload at shutdown / before a restart.

    ``se`` is accepted for call-site compatibility but deliberately does not
    abort the wait: on quit it is already set, and returning early can kill a
    half-written POST and leak the delta file. ``timeout=None`` waits as long as
    the upload takes (callers pass a cap only when the user is quitting).
    """
    t = _upload_thread
    if t is None: return
    end = None if timeout is None else time.time() + timeout
    while t.is_alive():
        if end is not None and time.time() > end: return
        t.join(0.5)

def _upload_delta_file(srv, h, delta_path, delta_size, meta, emit, se):
    """Upload one finished delta file and delete it. Runs in the background uploader thread."""
    global _upload_timing
    upload_size_mb = delta_size / (1024 * 1024)
    emit('log', f"⬆️ Uploading {upload_size_mb:.1f} MB delta to server (in background)...")
    r = None
    accepted = False
    started = time.monotonic()
    timing = _upload_timing
    try:
        if delta_size <= MAX_DIRECT_UPLOAD_BYTES:
            r = None
            for attempt in range(3):
                try:
                    with open(delta_path, 'rb') as f: body = f.read()
                    _hdr = {"Content-Type": "application/octet-stream", **h}
                    if meta.get("deltaCodec", "off") != "ngd1":
                        _hdr["Content-Encoding"] = "gzip"
                    r = requests.post(f"{srv}/fl/submit", headers=_hdr, data=io.BytesIO(body), timeout=600); body = None
                    if r.status_code in (413, 429, 500, 502, 503, 504, 524):
                        r = chunked_submit_delta(srv, h, delta_path, meta, emit, se)
                    break
                except UploadUnconfirmed: raise   # it may be in: sending it again would count it twice
                except Exception as e:
                    body = None
                    if attempt == 2:
                        emit('log', f"Direct submit failed: {e}; trying chunked upload")
                        r = chunked_submit_delta(srv, h, delta_path, meta, emit, se)
                    else:
                        time.sleep(2 ** attempt)
        else: r = chunked_submit_delta(srv, h, delta_path, meta, emit, se)
        if r is not None and r.status_code == 200:
            try: j = r.json()
            except Exception: j = {}
            if j.get("duplicate") and j.get("reason") == "already_submitted":
                # An earlier attempt landed and was counted; this response is a
                # replay of that outcome after the first response was lost.
                emit("log", "✅ Submitted successfully! (server already had this delta; an earlier attempt landed)")
                accepted = True
            elif j.get("duplicate"): emit("log", f"⏭️ Not counted by server ({j.get('reason','duplicate')})")
            else:
                emit("log", "✅ Submitted successfully!")
                accepted = True
        elif r is not None:
            code = r.status_code; detail = _http_detail(r)
            if code == 401:
                if _auth_really_rejected(srv, h, emit):
                    emit("log", f"❌ Round lost — the server refused your session during the upload (HTTP 401): {detail}. You stay signed in.")
                else:
                    emit("log", f"❌ Round lost — upload got HTTP 401 but your session is still valid (proxy hiccup?): {detail}")
            elif code == 403:
                emit("log", f"❌ Round lost — coordinator rejected the upload (HTTP 403): {detail or 'forbidden'}")
            elif code == 426:
                emit("log", f"❌ Round lost — client update required (HTTP 426): {detail or 'update the client'}")
            else:
                emit("log", f"❌ Round lost — submit failed (HTTP {code}): {detail}")
        if r is not None and r.status_code == 200:
            emit("task_end", {"taskId": meta.get("taskId"), "result": "submitted" if accepted else "not_counted",
                              "detail": "" if accepted else j.get("reason", "duplicate")})
        else:
            emit("task_end", {"taskId": meta.get("taskId"), "result": "lost",
                              "detail": f"HTTP {r.status_code}: {_http_detail(r)}" if r is not None else "no response"})
    except UploadUnconfirmed as e:
        emit("log", f"⚠️ Upload not confirmed: {e}. It may still have counted.")
        emit("task_end", {"taskId": (meta or {}).get("taskId"), "result": "not_counted", "detail": str(e)[:160]})
    except Exception as e:
        emit("log", f"Upload failed: {e}")
        emit("task_end", {"taskId": (meta or {}).get("taskId"), "result": "lost", "detail": str(e)[:160]})
    finally:
        try: os.unlink(delta_path)
        except OSError: pass
        gc.collect()
        if timing is not None:
            timing.phase(
                "upload",
                time.monotonic() - started,
                bytes=delta_size,
                tokens=int(meta.get("tokensProcessed") or 0),
                ok=accepted,
            )
    return accepted

def _activity_pause_enabled():
    return os.environ.get("CROWDGPT_ACTIVITY_PAUSE", "1").strip().lower() not in ("0", "false", "no", "off")

def _activity_env_float(name, default, minv):
    try:
        v = float((os.environ.get(name, "") or "").strip() or default)
    except (TypeError, ValueError):
        v = float(default)
    return max(v, minv)

def _current_accel_index():
    try:
        td = globals().get("train_device")
        if td is not None and getattr(td, "index", None) is not None:
            return int(td.index)
    except Exception:
        pass
    try:
        return int(torch.cuda.current_device())
    except Exception:
        return 0

class UserActivityMonitor:
    """Best-effort watchdog: pauses training when the user starts another heavy task (a game,
    a render, …) so the client stops competing for GPU / CPU / RAM.

    Any one of these, when it lasts about two minutes, sets the training stop event — the same path as the
    red Stop button — so the current round stops and the user can press Start to resume.
      - VRAM: another process holds accelerator memory beyond this client's own reservation
      - CPU : total CPU is busy while this client is not the main consumer
      - RAM : free system RAM stays below a floor (2 GB; on a Mac 0.5 GB, because the GPU shares the RAM and a
              round itself takes most of it). Below 0.5 GB it pauses at once.

    Disable with CROWDGPT_ACTIVITY_PAUSE=0. Tunables: CROWDGPT_ACTIVITY_PAUSE_INTERVAL (seconds),
    CROWDGPT_ACTIVITY_PAUSE_CPU (%), CROWDGPT_ACTIVITY_PAUSE_RAM (GB), CROWDGPT_ACTIVITY_PAUSE_VRAM (GB).
    """
    def __init__(self, stop_event, emit):
        self.stop_event = stop_event
        self.emit = emit
        self.interval_s = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_INTERVAL", 6.0, 2.0)
        self.cpu_busy_pct = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_CPU", 98.0, 50.0)
        self.ram_floor_gb = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_RAM",
                                                RAM_CRITICAL_GB if sys.platform == "darwin" else HOST_RAM_RESERVE_GB, 0.25)
        self.vram_other_gb = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_VRAM", 8.0, 0.25)
        # consecutive busy samples before pausing (default 20 x 6 s = ~2 min), so a short CPU spike does not stop training
        self.samples_needed = int(_activity_env_float("CROWDGPT_ACTIVITY_PAUSE_SAMPLES", 20, 1))
        self._vram_base = None
        self._stop = threading.Event()
        self._proc = None
        self._busy_streak = 0
        self._fired = False
        self._t = threading.Thread(target=self._run, daemon=True, name="activity-monitor")
        try:
            import psutil
            self._proc = psutil.Process()
        except Exception:
            self._proc = None

    def start(self):
        if not self._t.is_alive():
            self._t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self.interval_s):
            if self.stop_event.is_set():
                self._busy_streak = 0
                continue
            reasons, ram_critical = self._detect()
            if reasons:
                self._busy_streak += 1
                if (ram_critical or self._busy_streak >= self.samples_needed) and not self._fired:
                    self._fired = True
                    self.stop_event.set()
                    try:
                        self.emit("log", "🛑 Paused: " + "; ".join(reasons) + ". Press Start after freeing resources.")
                    except Exception: pass
                    try:
                        self.emit('stopped', {})
                    except Exception: pass
            else:
                self._busy_streak = 0

    def _detect(self):
        reasons = []
        try:
            avail = _available_training_ram() / 1024**3
            # The low-VRAM mode keeps the vocabulary and optimizer state in RAM on purpose and plans each
            # update against free RAM itself, so the floor would stop every round on a small laptop.
            if _MX250_ATTN_DEVICE is None and avail < self.ram_floor_gb:
                reasons.append(f"RAM low: {avail:.1f} GiB available")
                if avail < RAM_CRITICAL_GB: return reasons, True
        except Exception:
            pass
        try:
            import psutil
            total = psutil.cpu_percent(interval=None) or 0.0
            if total > self.cpu_busy_pct:
                own = self._proc.cpu_percent(interval=None) if self._proc is not None else 0.0
                own = (own or 0.0) / max(1, psutil.cpu_count()) * 100.0
                if own < total * 0.5:
                    reasons.append(f"CPU busy: {total:.0f}% total vs {own:.0f}% ours")
        except Exception:
            pass
        try:
            if torch.cuda.is_available():
                idx = _current_accel_index()
                free, total = torch.cuda.mem_get_info(idx)
                other = (total - free) - int(torch.cuda.memory_reserved(idx))
                # "other" always contains the CUDA context and the desktop (browser, compositor), which are there before
                # any game starts. Only growth since this monitor started counts as another app taking the GPU.
                if self._vram_base is None or other < self._vram_base: self._vram_base = other
                grown = other - self._vram_base
                if grown > self.vram_other_gb * 1024**3:
                    reasons.append(f"VRAM taken by another app: +{grown / 1024**3:.1f} GB")
        except Exception:
            pass
        return reasons, False

def run_single_round_wrapper(srv, at, se, emit, stop_after=None):
    global train_device, train_backend, _FLA_DELTANET_FAILED
    timing = TimingRecorder.from_env()
    round_started = time.monotonic()
    timing_handoff = False
    h = {"Authorization": f"Bearer {at}"} if at else {}
    if DEVICE_ID: h["X-Client-Device"] = DEVICE_ID
    h["X-Client-Version"] = CLIENT_VERSION   # the server version-gates /fl/submit too
    h["X-Client-Engram-Codec"] = ENGRAM_CODEC_CAPABILITY
    h["X-Client-Model-Versions"] = ",".join(SUPPORTED_MODEL_VERSIONS)
    h["X-Client-DeltaNet-Kernel"] = _detect_deltanet_kernel()
    emit('status', 'waiting'); rs = wait_for_round(srv, h, se, emit, stop_after=stop_after)
    if not rs:
        timing.finish(ok=False, error="no_round")
        return
    emit("round_note", "")
    cr = rs["current_round"]; timing.set_round(cr)
    timing.phase("queue", time.monotonic() - round_started)
    hb = HeartbeatManager(srv, h, cr, se, emit); hb.start()
    model = ob = oe = x = y = lo = iw = ie = iew = ds = ladder = multi_runner = None
    micro_step = 0; lval = 10.0; tt = 0; tid = ""; tried_cpu_fallback = False
    cohort_mode = False; cc_seed = cc_steps = cc_bs = cc_accum = cc_autocast = None; cc_optim = "any"
    cc_lr = DEFAULT_CLIENT_LR; cc_lr_from_srv = False
    cc_warmup = 0; cc_warmup_from_srv = False
    optim_mode = None
    round_loss_sum = 0.0; round_loss_sq_sum = 0.0; round_loss_count = 0
    last_step_loss = None
    exc_type = None; exc_text = ""
    try:
        emit('log', "Fetching task metadata..."); md = fetch_task_metadata(srv, h, se, emit, hb=hb, stop_after=stop_after)
        if md is None: return
        tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim = _parse_task_meta(md, emit)
        cc_lr, cc_lr_from_srv = _parse_target_lr(md, emit=emit)
        cc_warmup, cc_warmup_from_srv = _parse_target_warmup_steps(md, emit=emit)
        if not tid: return
        if tid == _inflight_task_id and _upload_active():
            emit('log', f"⏳ Task {tid} is the one whose delta is still uploading; waiting for it to land before taking new work.")
            _wait_for_upload(se)
            return
        # Older coordinators can reissue a task after a lost release. Reject it
        # before fetching the same weights again, using the normal release path.
        if (cohort_mode and _FLA_DELTANET_FAILED and _is_v17_model_cfg(md.get("modelConfig"))
                and (md.get("crossCheck") or {}).get("targetDeltaNetKernel") == "fla"):
            raise CohortKernelAbort(f"Task {tid} still requires FLA after a kernel failure. Requesting a Torch task.")
        hb.tid = tid; iw = ie = None
        _sparse_reset_feedback()

        # Fail fast if selected GPU has no matching kernels in installed PyTorch
        if train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            _dev_idx = train_device.index if (train_device is not None and train_device.index is not None) else 0
            if not _check_arch_and_warn(emit, _dev_idx):
                raise ArchIncompatible(f"GPU {_dev_idx} has no matching kernels in installed PyTorch")

        optim_mode = _cohort_optimizer(cc_optim, emit)
        _weights_t0 = time.monotonic()
        if USE_HF_WEIGHTS:
            wcfg = md.get("weights") or {}
            if wcfg.get("source") == "huggingface":
                try:
                    emit('log', "Checking weights on Hugging Face..."); iw, ie = fetch_weights_from_hf(md, se, emit)
                    prune_hf_cache(log_fn=lambda m: emit('log', m))
                except (KeyboardInterrupt, AuthRejected): raise
                except Exception as e:
                    emit('log', f"Hugging Face weight download failed: {e}"); emit('log', "Falling back to coordinator weight stream..."); iw = ie = None
        if iw is None or (ENGRAM_ACTIVE and ie is None):
            emit('log', "Downloading weights from coordinator...")
            md, wb = fetch_task(srv, h, "bf16", se, emit, hb=hb)
            if md is None: return
            tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim = _parse_task_meta(md, emit)
            cc_lr, cc_lr_from_srv = _parse_target_lr(md, emit=emit)
            cc_warmup, cc_warmup_from_srv = _parse_target_warmup_steps(md, emit=emit)
            hb.tid = tid
            if not tid: emit('log', "Coordinator task metadata missing taskId."); return
            optim_mode = _cohort_optimizer(cc_optim, emit)
            exp_model = int(md.get("modelSize") or EXPECTED_MODEL_SIZE)
            exp_engram = int(md.get("engramParams") or EXPECTED_ENGRAM_SIZE)
            bbl = exp_model * 2; ebl = exp_engram * 2
            needed = bbl + (ebl if ENGRAM_ACTIVE else 0)
            if len(wb) < needed: raise RuntimeError(f"Incomplete coordinator payload: got {len(wb)}, expected {needed}")
            iw = _bf16_from_bytes(wb, 0, bbl); ie = _bf16_from_bytes(wb, bbl, ebl) if ENGRAM_ACTIVE else None
            del wb; gc.collect()

        _weight_bytes = int(iw.numel() * 2) if iw is not None else 0
        if ie is not None:
            _weight_bytes += int(ie.numel() * 2)
        timing.phase("weights", time.monotonic() - _weights_t0, bytes=_weight_bytes)

        # Resolve autocast BEFORE model build so the VRAM planner sees the
        # ACTUAL activation dtype, not the client's native one.
        _ua, _ad = _pick_autocast(train_backend)
        if cohort_mode and cc_autocast and cc_autocast != "any":
            wants_bf16 = (cc_autocast == "bf16")
            if wants_bf16 and not _ua:
                emit('log', f"[COHORT] cannot reach bf16 on {train_backend} — aborting round"); return
            elif not wants_bf16 and _ua:
                emit('log', f"[COHORT] server requires fp32 — disabling autocast"); _ua, _ad = False, None
        ua, ad = _ua, _ad

        # Planner overrides from the ACTUAL (post-cohort) plan.
        _u8_override = True if optim_mode == "adamw8bit" else (False if optim_mode == "adamw32" else None)
        _act_bytes_override = 2 if ua else 4

        emit('task', _task_event(md, tid, cc_steps, cr))
        emit('status', 'preparing'); emit('log', "Preparing model...")
        global _ACTIVE_PREVIEW_VERSION
        model_cfg = md.get("modelConfig") or None
        is_v17 = _is_v17_model_cfg(model_cfg)
        _ACTIVE_PREVIEW_VERSION = "v1.7" if is_v17 else "v1.6"
        if is_v17:
            start_v17_tokenizer_loader()
        cc_dn_kernel = ((md.get("crossCheck") or {}).get("targetDeltaNetKernel") if cohort_mode else "auto") if is_v17 else None
        if is_v17 and cohort_mode and cc_dn_kernel == "fla" and (not ua or not _v17_fla_compatible_for_device(train_device)):
            if ua:
                _FLA_DELTANET_FAILED = True
            raise CohortKernelAbort("server assigned 'fla' DeltaNet kernel, but fla is unavailable on this device/dtype; rejoining next round as 'torch'.")
        _beta_step = _emb_shared_beta(md.get("createdAt"), override=(model_cfg or {}).get("embShared"))
        dc = md.get("datasetConfig", {}); sc = md.get("shardConfig", {}); slot = sc.get("slot", 0)
        if cohort_mode: slot = int(cc_seed or 0)   # same for every pool member (identical shard), different for every pool
        ds = StreamingShardDataset(dc.get("repoId", DATASET_REPO_ID), dc.get("chunkIdx", 0), dc.get("subChunkSize", 10 * 1024 * 1024), dc.get("tokensPerSample", sl + 1), slot, at, cohort_mode=cohort_mode,
                                   steps=cc_steps or 0, bs=cc_bs or 0,
                                   token_bytes=int(dc.get("tokenBytes", 2 if is_v17 else 4) or (2 if is_v17 else 4)))   # the pool's targets, not a local bs: every member must size the slice alike
        if cohort_mode: emit('log', f"[COHORT] chunk {ds.ci}: reading bytes {ds.off:,}-{min(ds.off + ds.sub_size, ds.chunk_size) - 1:,} of {ds.chunk_size:,} ({ds.n:,} windows for {cc_steps} steps x bs {cc_bs}, none repeated until all are read; same slice and order for all members)")

        _bs_est = (recommend_batch_size_v17(sl, force_mode=optim_mode, model_cfg=model_cfg)
                   if is_v17 else recommend_batch_size(sl, force_mode=optim_mode))
        _BS_STATE["declared"] = int(_bs_est)
        if is_v17:
            _BS_STATE["declared_v17"] = int(_bs_est)
        _BS_STATE["downscales"] = 0
        bs = _bs_est
        predegrade = False
        if cohort_mode and cc_bs and int(cc_bs) > 0:
            predegrade = _cohort_predegrade(cc_bs, _bs_est)
            if predegrade:
                emit('log', f"[COHORT] target bs={cc_bs} exceeds local estimate (bs={_bs_est}); pre-degrading the head placement")
            bs = int(cc_bs)

        offload = False
        if _optim_offload_ok(train_backend, train_device, optim_mode, emit):
            gain = _offload_placement_gain(train_device, train_backend, bs, sl, _act_bytes_override)
            if _optim_offload_mode() == "1" or gain:
                offload = True
                if gain:
                    (sh, sn), (oh, on) = gain
                    emit('log', f"[OFFLOAD] optimizer state → host RAM: {on}/{N_LAYERS} blocks{' + head' if oh else ''} on GPU "
                                f"instead of {sn}/{N_LAYERS}{' + head' if sh else ''}")

        model = None
        while bs >= 1:
            try:
                _clear_accel_cache(train_device)
                model = _build_model(
                    train_backend, train_device, iw, ie, emit, bs=bs, sl=sl,
                    u8_override=_u8_override, act_bytes_override=_act_bytes_override,
                    force_head_cpu=predegrade, optim_offload=offload, autocast=(ua, ad),
                    model_cfg=model_cfg, deltanet_kernel=cc_dn_kernel,
                )
                break
            except RuntimeError as e:
                if not _is_oom(e): raise
                if model: del model; model = None
                _clear_accel_cache(train_device)
                if offload:
                    offload = False; emit('log', "[OFFLOAD] model build OOM; retrying with the standard placement"); continue
                if bs == 1 or (cohort_mode and cc_bs and bs <= int(cc_bs)):
                    emit('log', f"Model build OOM at bs={bs}; skipping this round (try a lower --vram-gb)"); break
                _BS_STATE["downscales"] += 1
                bs = max(1, bs // 2); emit('log', f"Model build OOM → bs={bs}")
        if model is None:
            if cohort_mode:
                raise CohortMemoryAbort(f"Insufficient memory to build the model at cohort batch size {bs}.")
            return
        if cohort_mode and cc_bs and bs < int(cc_bs):
            raise CohortMemoryAbort(f"Insufficient memory for the required cohort batch size {cc_bs}.")
        # Release the model-build transient (CPU-side construction copies freed by the
        # device moves) before measuring, or the guard reads the spike, not steady state.
        _trim_heap()
        _host_total = _model_host_ram_bytes(model)
        _host_now = _host_ram_allocated_now_bytes(
            model.head_on_gpu, model.gpu_layers,
            engram_on_gpu=bool(getattr(model, "engram_on_gpu", False)),
            unified=_model_on_unified_memory(model))
        try: _host_avail = _available_training_ram()
        except Exception: _host_avail = None
        if _host_avail is not None and not _host_ram_fits(_host_total, allocated_now=_host_now, avail=_host_avail):
            emit('log', f"⚠️ Host RAM guard: estimated need ~{(_host_total - _host_now) / 1024**3:.1f} GiB more "
                        f"(~{_host_total / 1024**3:.1f} GiB total), available {_host_avail / 1024**3:.1f} GiB with a "
                        f"{_host_ram_reserve_bytes() / 1024**3:.1f} GiB reserve; continuing because the model is already built.")
            _trim_heap()

        iew = ie.view(model.engram.table.weight.shape) if (ENGRAM_ACTIVE and ie is not None) else None; ie = None; _trim_heap()
        mbt = bs * sl; as_ = int(cc_accum) if (cohort_mode and cc_accum) else max(1, round(131072 / mbt))
        _force_lr = bool(cohort_mode and cc_lr_from_srv)
        if _force_lr and (os.environ.get("CROWDGPT_CLIENT_LR") or os.environ.get("CROWDGPT_CLIENT_ENGRAM_LR")):
            emit('log', f"[COHORT] honoring server targetLr={cc_lr:g} (ignoring local CROWDGPT_CLIENT_*LR override)")
        ls = 1.0 / as_; ob, oe = _build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr)
        # Capture peak LRs BEFORE UnitCheckpoint.load (which may restore a mid-warmup lr into param_groups)
        _peak_base_lr = (ob.opts[0].param_groups[0]["lr"]
                         if getattr(ob, "opts", None) and getattr(ob.opts[0], "param_groups", None)
                         else cc_lr)
        _peak_eng_lr = (float(oe.lr) if hasattr(oe, "lr")
                        else (oe.param_groups[0]["lr"] if getattr(oe, "param_groups", None) else _peak_base_lr))
        if any(isinstance(o, _OffloadAdamW) and not o.pinned for o in ob.opts):
            emit('log', "[OFFLOAD] page-locked RAM unavailable; using plain RAM (slower optimizer step)")
        uck = UnitCheckpoint.from_env(tid)
        _resumed = uck.load(model, [ob, oe])
        if _resumed:
            micro_step = int(_resumed.get("micro_step", 0))
            tt = int(_resumed.get("tokens", 0))
            round_loss_sum = float(_resumed.get("loss_sum", 0.0))
            round_loss_sq_sum = float(_resumed.get("loss_sq", 0.0))
            round_loss_count = int(_resumed.get("loss_count", 0))
            emit('log', f"♻️ Resumed unit {tid} at step {micro_step} from {uck.path.name}")

        def _on_step_down(_ladder):
            nonlocal ob, oe
            if not _oom_rung_changes_placement(_ladder.stage):
                emit('log', "   reduced loss chunk; keeping optimizer state")
                return
            # Preserve optim_mode and targetLr: flipping back to native/1e-4 mid-round would
            # submit a delta trained with wrong hyperparameters, silently failing cross-check
            ob, oe = _build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr); emit('log', "   rebuilt optimizers for new placement")

        ladder = DegradeLadder(model, on_step_down=_on_step_down, allow_cpu_fallback=not cohort_mode)
        if (len(_MULTI_GPU_INDICES) >= 2 and getattr(model, "paradigm_obj", None) is None
                and as_ >= 2 and train_backend in ("CUDA", "ROCM", "XPU")):
            multi_runner = _MultiGpuMicrobatchRunner(
                model, ladder, _MULTI_GPU_INDICES, train_backend, bs, sl,
                _u8_override, _act_bytes_override, predegrade, emit,
            )
            if not multi_runner.active:
                multi_runner.close(); multi_runner = None
        nfg = _NonFiniteGuard(warmup_steps=cc_warmup, base_lr=_peak_base_lr, eng_lr=_peak_eng_lr)
        if _resumed:
            nfg.applied = int(_resumed.get("opt_steps", 0))
        def _abandon_nonfinite():
            emit('log', f"Training produced non-finite gradients {nfg.skipped} times; abandoning this task "
                        f"without uploading (a NaN/Inf delta gets the whole subnet banned for 24 h).")
            uck.clear()
        emit('log', f"Backend: {train_backend} | autocast: {ua} | bs={bs} | accum={as_} | lr={_peak_base_lr:g} | warmup={cc_warmup} | dtype={'bf16' if ua else 'fp32'} | engram={'on' if ENGRAM_ACTIVE else 'off'} | optim={_predict_optim(train_backend, force_mode=optim_mode)}{'+offload' if getattr(model, 'optim_offload', False) else ''}")
        cs_ = time.time(); _train_t0 = time.monotonic(); _train_tt0 = tt; target_micro_steps = 100
        if cohort_mode: target_micro_steps = int(cc_steps); emit('status', 'training')
        else:
            CAL_MAX_MICRO = max(CAL_MIN_MICRO, min(as_, CAL_MAX_MICRO_HARD))
            if model.main_device.type == 'cpu': CAL_MAX_MICRO = 1
            emit('status', 'calibrating'); ob.zero_grad(set_to_none=True); cal_count = 0
            while (micro_step < CAL_MAX_MICRO) and ((time.time() - cs_) < CAL_TIME_BUDGET):
                if hb.should_stop() or se.is_set(): return
                if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                x, y = ds.get_batch(bs, seed=(abs(hash("cal")) % 10000) + micro_step)
                step_x, step_y, step_sl = _cpu_calibration_batch(x, y, sl) if model.main_device.type == 'cpu' else (x, y, sl)
                want_preview = ((micro_step + 1) % PREVIEW_EVERY == 0) if train_backend == 'ROCM' else ((micro_step == 0) or ((micro_step + 1) % PREVIEW_EVERY == 0))
                lo, cards = _train_step(model, step_x, step_y, step_sl, ua, ad, ls, preview=want_preview, ladder=ladder, emit=emit)
                lval = float(lo.item()); micro_step += 1; cal_count += 1
                _unscaled = lval * as_
                if math.isfinite(_unscaled):   # a NaN would poison the mean the coordinator is sent
                    last_step_loss = _unscaled
                    round_loss_sum += _unscaled; round_loss_sq_sum += _unscaled * _unscaled; round_loss_count += 1
                if cards: emit('model_preview', {'step': micro_step, 'cards': cards})
                elapsed_cal = max(0.001, time.time() - cs_); current_tps = (tt + step_x.numel()) / elapsed_cal
                if micro_step >= CAL_MIN_MICRO:
                    eta_elapsed = elapsed_cal * (sl / max(1, step_sl)) if model.main_device.type == 'cpu' and step_sl < sl else elapsed_cal
                    sps_micro = eta_elapsed / micro_step; rh = max(0.1, rs.get("max_round_hours", 2.0) - rs.get("round_elapsed_hours", 0))
                    remaining = max(60, (rh * 3600) - eta_elapsed - (UPLOAD_BUFFER_MIN * 60))
                    target_micro_steps = micro_step + int(remaining / sps_micro)
                emit('cal_stats', {'step': micro_step, 'total': target_micro_steps, 'loss': safe_float(lval * as_, 10.0), 'tps': safe_float(current_tps), 'time_left': safe_float((remaining if micro_step >= CAL_MIN_MICRO else 0) / 60.0)})
                tt += step_x.numel(); del lo, x, y, step_x, step_y
            if hb.should_stop() or se.is_set(): return
            if cal_count > 0:
                _rescale_partial_grads(model, as_, cal_count)
                if not nfg.step(model, ob, oe, emit, micro_step, _beta_step): _abandon_nonfinite(); return
                uck.maybe_save(model, [ob, oe], micro_step=micro_step, tt=tt,
                               loss_sum=round_loss_sum, loss_sq=round_loss_sq_sum,
                               loss_count=round_loss_count, opt_steps=nfg.applied); gc.collect()

        if se.is_set(): return
        if cohort_mode: dl = float('inf'); target_micro_steps = int(cc_steps)
        else:
            rh = max(0.1, rs.get("max_round_hours", 2.0) - rs.get("round_elapsed_hours", 0))
            eta_elapsed = time.time() - cs_
            if model.main_device.type == 'cpu': eta_elapsed *= (sl / max(1, min(sl, int(os.environ.get("CROWDGPT_CPU_CAL_TOKENS", "32")))))
            remaining = max(60, (rh * 3600) - eta_elapsed - (UPLOAD_BUFFER_MIN * 60)); dl = time.time() + remaining
            target_micro_steps = micro_step + int(remaining / max(eta_elapsed / max(1, micro_step), 0.001)) if micro_step > 0 else 1000
        emit('status', 'training'); last_stats_emit = 0.0

        cc_step_cap = int(cc_steps) if cohort_mode else 0
        def _outer_continue(): return (not hb.should_stop()) and (not se.is_set()) and ((micro_step < cc_step_cap) if cohort_mode else (time.time() < dl))
        def _inner_continue(): return (not hb.should_stop()) and (not se.is_set()) and ((micro_step < cc_step_cap) if cohort_mode else (time.time() < dl))

        def _record_step(raw_lo, numel, cards):
            nonlocal tt, accum_count, micro_step, als, round_loss_sum, round_loss_sq_sum, round_loss_count, last_step_loss, target_micro_steps, last_stats_emit
            lval = float(raw_lo) * as_
            tt += numel; accum_count += 1; micro_step += 1
            if math.isfinite(lval):   # a NaN would poison the mean the coordinator is sent
                als += lval; round_loss_sum += lval; round_loss_sq_sum += lval * lval; round_loss_count += 1
                last_step_loss = lval
            if cards: emit('model_preview', {'step': micro_step, 'cards': cards})
            elapsed_total = time.time() - cs_
            rem_time = (max(0, int(cc_steps) - micro_step) * max(1e-6, elapsed_total / max(1, micro_step))) if cohort_mode else max(1, dl - time.time())
            if not cohort_mode and micro_step > 5:
                target_micro_steps = max(target_micro_steps, micro_step + int(rem_time / max(elapsed_total / micro_step, 0.001)))
            at_cohort_end = cohort_mode and micro_step >= int(cc_steps)
            if time.time() - last_stats_emit > 0.25 or at_cohort_end or (not cohort_mode and time.time() >= dl):
                last_stats_emit = time.time()
                emit('stats', {'step': micro_step, 'target': target_micro_steps, 'loss': safe_float(als / max(1, accum_count), 10.0), 'tps': safe_float(tt / max(elapsed_total, 1)), 'global_step': gs, 'round': cr, 'time_left': safe_float(max(0, rem_time / 60))})

        while _outer_continue():
            ob.zero_grad(set_to_none=True); als = 0.0; accum_count = 0
            if multi_runner is not None and multi_runner.active:
                window_batches = []
                for mi in range(as_):
                    step_num = micro_step + mi
                    if hb.should_stop() or se.is_set(): break
                    if cohort_mode:
                        if step_num >= cc_step_cap: break
                    elif time.time() >= dl:
                        break
                    if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                    sd = None if cohort_mode else (abs(hash("t")) % 10000) + step_num * 1000 + mi
                    x_b, y_b = ds.get_batch(bs, seed=sd, step=step_num)
                    want_preview = (model.main_device.type != 'cpu') and ((step_num == 0) or ((step_num + 1) % PREVIEW_EVERY == 0))
                    window_batches.append((mi, x_b, y_b, want_preview))
                if not window_batches:
                    break
                try:
                    window_results = multi_runner.run_window(window_batches, sl, ua, ad, ls, emit)
                finally:
                    del window_batches
                for _mi, raw_lo, numel, cards in window_results:
                    _record_step(raw_lo, numel, cards)
            else:
                for mi in range(as_):
                    if not _inner_continue(): break
                    if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                    sd = None if cohort_mode else (abs(hash("t")) % 10000) + micro_step * 1000 + mi   # a cohort's order comes from its seed (the slot) and the step
                    x, y = ds.get_batch(bs, seed=sd, step=micro_step)
                    want_preview = (model.main_device.type != 'cpu') and ((micro_step == 0) or ((micro_step + 1) % PREVIEW_EVERY == 0))
                    lo, cards = _train_step(model, x, y, sl, ua, ad, ls, preview=want_preview, ladder=ladder, emit=emit)
                    _record_step(lo.item(), x.numel(), cards)
                    del lo, x, y
            if hb.should_stop() or se.is_set() or accum_count == 0: break
            _rescale_partial_grads(model, as_, accum_count)
            if not nfg.step(model, ob, oe, emit, micro_step, _beta_step): _abandon_nonfinite(); return
            if multi_runner is not None and multi_runner.active:
                multi_runner.sync()
            uck.maybe_save(model, [ob, oe], micro_step=micro_step, tt=tt,
                           loss_sum=round_loss_sum, loss_sq=round_loss_sq_sum,
                           loss_count=round_loss_count, opt_steps=nfg.applied)

        _train_s = time.monotonic() - _train_t0
        timing.phase("train", _train_s, tokens=tt, steps=micro_step)
        # Also when the round ended or the pool timed out mid-task: those tokens were trained at
        # this device's real speed, and a slow device cut off at the deadline is exactly the one
        # whose next pool needs fewer steps. Not after a Stop/activity pause (another app may have
        # been competing for the device) nor for runs under THROUGHPUT_MIN_TRAIN_S.
        _tps = None if se.is_set() else _record_throughput(
            _throughput_key(), "bf16" if ua else "fp32", tt - _train_tt0, _train_s)
        if _tps:
            _mode = "bf16" if ua else "fp32"
            _by_prec = _reported_tokens_per_sec_by_precision()
            _legacy = (_by_prec.get("fp32") if _mode == "fp32"
                       else (min(_by_prec.values()) if _by_prec else None))
            _rep = f"{(_legacy or _tps):,.0f} tok/s"
            _parts = [f"{p}={_by_prec[p]:,.0f}" for p in ("bf16", "fp32") if p in _by_prec]
            if _parts: _rep += f" ({', '.join(_parts)})"
            emit('log', f"[THROUGHPUT] {(tt - _train_tt0) / _train_s:,.0f} tok/s this task ({_mode}); "
                        f"reporting {_rep} to the coordinator")

        if se.is_set():
            emit('log', "Training interrupted. Partial progress was not submitted.")
            return
        if hb.should_stop():
            emit('log', f"Round {cr} ended before local training finished. Partial progress was not submitted.")
            return
        hb.tid = None
        if cohort_mode and int(micro_step) != int(cc_steps): emit('log', f"[COHORT] only completed {micro_step}/{cc_steps} steps; aborting upload"); return
        if round_loss_count > 0:
            fl = round_loss_sum / round_loss_count
            _var = max(0.0, round_loss_sq_sum / round_loss_count - fl * fl)
            fl_std = math.sqrt(_var)
        else:
            fl = float(last_step_loss) if last_step_loss is not None else 10.0
            fl_std = 0.0
        _last_str = f"{last_step_loss:.4f}" if last_step_loss is not None else "n/a"
        emit('log', f"Done: {micro_step} micro-steps, loss {fl:.4f} ± {fl_std:.4f} "
                    f"(mean of {round_loss_count}, last {_last_str})")
        if nfg.skipped: emit('log', f"   {nfg.skipped} optimizer step(s) skipped for non-finite gradients")
        if not _weights_finite(model):
            emit('log', "The trained weights contain NaN/Inf; discarding this task without uploading "
                        "(the coordinator bans the whole subnet for 24 h on a non-finite delta).")
            uck.clear(); return
        emit('status', 'uploading')
        for _o in (ob, oe):
            try: _o.zero_grad(set_to_none=True)
            except Exception: pass
        if multi_runner is not None:
            try: multi_runner.close()
            except Exception: pass
            multi_runner = None
        ob = oe = ladder = None
        for _p in model.parameters(): _p.grad = None
        _clear_accel_cache(train_device); _trim_heap()

        _engram_codec = _effective_engram_codec()
        if ENGRAM_ACTIVE and iew is not None:
            si, sv = _engram_sparse_delta(model.engram.table.weight.data, iew, codec=_engram_codec)
            if len(si) > 0: emit('log', f"[ENGRAM] uploading {len(si):,} sparse row updates ({_engram_codec})")
        else: si, sv = np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
        iew = None; has_engram = bool(len(si) > 0); engram_sparse_count = int(len(si))

        submit_extra = {
            "paradigm": _paradigm_name() or "backprop",
            "deltaSchema": "embproj1" if _beta_step < 1.0 else "plain",
            "dilocoInner": int(os.environ.get("CROWDGPT_DILOCO_INNER", "0") or 0),
            "optimizerSteps": int(nfg.applied),
            "accum": int(as_),
            "crossCheckUsed": cohort_mode,
            "actualSeed": int(cc_seed) if (cohort_mode and cc_seed is not None) else None,
            "actualSteps": int(micro_step),
            "actualBatchSize": int(bs),
            "declaredBatchSize": int(_BS_STATE["declared"] or bs),
            "oomDownscales": int(_BS_STATE["downscales"]),
            "lastLoss": float(last_step_loss) if last_step_loss is not None else None,
            "lossStd": float(fl_std),
            "lossSamples": int(round_loss_count),
        }
        _codec_want = _effective_codec()
        # A local CROWDGPT_DELTA_CODEC decides everything, including the fraction; otherwise the
        # server's sparsity applies. Passing None here is "no fraction given", not "no sparse".
        _frac = None if os.environ.get("CROWDGPT_DELTA_CODEC") else _SERVER_CODEC.get("frac")
        _sparse_cfg = _sparse_config(_frac) if _codec_want == "sparse" else None
        _codec = ("sparse" if _sparse_cfg is not None
                  else ("ngd1" if (_codec_want == "ngd1" and not has_engram) else "off"))
        _block = None; _sparse_stats = None; _base_meta = {}
        if _codec == "sparse":
            # Built before the header: the server needs `baseBytes` to find the engram tail,
            # and the length is only known once the entries exist.
            if SPARSE_CONTAINER == "sk2":
                _block, _sparse_stats = _spk2_base_block(model, iw, _sparse_cfg,
                                                         _spk2_residual(int(iw.numel())))
            else:
                _block, _sparse_stats = _sparse_base_block(model, iw, _sparse_cfg,
                                                           _SPARSE["feedback"])
            _base_meta = {"baseCodec": "sparse", "baseBytes": len(_block),
                          "baseCount": _sparse_stats["emitted"]}
        pl = json.dumps({"taskId": tid, "loss": fl, "localSteps": micro_step, "tokensProcessed": tt, "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": has_engram, "engramSparseCount": engram_sparse_count, "engramCodec": _engram_codec, "deltaCodec": _codec, **_base_meta, **submit_extra}).encode()
        delta_fd, delta_path = tempfile.mkstemp(prefix="delta-", suffix=".gz", dir=str(_state_dir())); os.close(delta_fd)
        try:
            if _codec == "sparse":
                delta_size = _write_delta_file_sparse(delta_path, struct.pack('<I', len(pl)) + pl,
                                                      _block, (si, sv))
                _m = (_sparse_stats["massSent"] / _sparse_stats["mass"]) if _sparse_stats["mass"] > 0 else 0.0
                _res = _sparse_stats.get("feedbackBytes"); _qe = _sparse_stats.get("quantErr")
                emit('log', f"[CODEC] {SPARSE_CONTAINER} {_sparse_cfg.frac:.1%}: "
                            f"{_sparse_stats['emitted']:,}/{_sparse_stats['coords']:,} entries "
                            f"({_m:.1%} of |delta|), {delta_size / (1024 * 1024):.1f} MB"
                            + (f", 2-bit error {_qe:.1%} of sent values" if _qe is not None else "")
                            + (f", residual {_res / (1024 * 1024):.0f} MB" if _res is not None else ""))
            elif _codec == "ngd1":
                delta_size = _write_delta_file_ngd1(delta_path, struct.pack('<I', len(pl)) + pl, model, iw)
                emit('log', f"[CODEC] ngd1 payload {delta_size / (1024 * 1024):.1f} MB")
            else:
                delta_size = _write_delta_file(delta_path, struct.pack('<I', len(pl)) + pl, model, iw, (si, sv))
        except BaseException:
            try: os.unlink(delta_path)
            except OSError: pass
            raise
        finally: iw = None; model = None; del si, sv, pl, _block; _clear_accel_cache(train_device)
        
        upload_size_mb = delta_size / (1024 * 1024); meta = {"taskId": tid, "loss": fl, "localSteps": micro_step, "tokensProcessed": tt, "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": has_engram, "engramSparseCount": engram_sparse_count, "engramCodec": _engram_codec, "deltaCodec": _codec, **_base_meta, **submit_extra}
        timing_handoff = _submit_delta_background(srv, h, delta_path, delta_size, meta, emit, se, hb=hb, timing=timing)   # discards the delta if refused
        uck.clear()
        threading.Thread(target=prefetch_latest_hf_weights, args=(se, emit, (md.get("weights") or {}).get("repo")), daemon=True).start()
        if not timing_handoff:
            timing.finish(ok=False, error="upload_not_started")
    except KeyboardInterrupt:
        exc_type = KeyboardInterrupt
        if not se.is_set() and hb.should_stop():
            return False   # A coordinator cutoff ends this attempt, not the training session.
        raise
    except CohortKernelAbort as e:
        exc_type = type(e); exc_text = f"{type(e).__name__}: {e}"[:200]
        if tid:
            _release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
        raise
    except BaseException as e:
        exc_type = type(e); exc_text = f"{type(e).__name__}: {e}"[:200] if isinstance(e, Exception) else ""; raise
    finally:
        if multi_runner is not None:
            try: multi_runner.close()
            except Exception: pass
            multi_runner = None
        rejected = hb.close(); model = ob = oe = x = y = lo = iw = ie = iew = ds = ladder = None
        # Trim only once the model and both optimizers are unreachable: the engram optimizer
        # owns two full-size moment tensors (2.8 GB for a 350M-parameter table), and trimming
        # while it was still referenced left that memory resident for the next task to inherit.
        _rss_before = _rss_gb()
        _trim_heap()
        if _rss_before >= 1.0:
            log.info(f"[MEM] task end: rss {_rss_before:.1f} → {_rss_gb():.1f} GB after trim")
        emit("overlay_hide", {})
        _clear_accel_cache(train_device)
        try: prune_hf_cache()
        except Exception: pass
        if not timing_handoff:
            timing.finish(ok=False, error=(exc_type.__name__ if exc_type else "aborted"))
        # The heartbeat thread can't raise into this thread: turn the refusal recorded before close() into the
        # exception the GUI/CLI loops handle (stop, keep the session, CLI exit 7). A user stop (se) and a login
        # error still win. A KeyboardInterrupt without se is fetch_task aborting its download for hb.should_stop().
        # Another round error is named in the message and stays chained as __context__.
        if rejected is not None and not se.is_set():
            if exc_type is None or issubclass(exc_type, KeyboardInterrupt) or (issubclass(exc_type, Exception) and not issubclass(exc_type, (AuthRejected, CoordinatorRejected))):
                raise CoordinatorRejected(rejected + (f" (the round had also failed: {exc_text})" if exc_text else ""), status=403)

def _gpu_preflight(vram_gb, se, emit):
    """Run before taking a task. Re-measures free VRAM; while the GPU is occupied by another process, wait instead of
    taking a task, downloading ~2 GB of weights and failing (a full GPU cannot even create a cuBLAS handle).
    Also refreshes the auto placement budget, which was measured once at Start and stayed tiny after the other
    process exited. The floor is the smallest placement a round can use (_min_round_vram_gb) plus SAFETY_MARGIN_GB,
    the margin the auto budget keeps below free memory: with less free, the round would join a pool and abort at
    its first step, and the pool's other member would lose its round too. Cards whose total memory can't hold that
    floor keep 1.0 GB, and the MX250 path keeps 1.0 GB.
    CROWDGPT_MIN_FREE_VRAM_GB sets the floor (0 disables). Returns False only if stopped."""
    if train_backend not in ("CUDA", "ROCM"): return True
    try:
        if not torch.cuda.is_available(): return True
        raw = os.environ.get("CROWDGPT_MIN_FREE_VRAM_GB")
        need = float(raw) if raw else 1.0
    except Exception: return True
    if need <= 0: return True
    model_floor = None if (raw or _MX250_ATTN_DEVICE is not None) else _min_round_vram_gb() + SAFETY_MARGIN_GB
    waited = False; last_log = 0.0
    while not se.is_set():
        try:
            idx = train_device.index if train_device is not None and train_device.index is not None else 0
            _clear_accel_cache(train_device)
            free, total = torch.cuda.mem_get_info(idx)
        except Exception: return True
        free_gb = free / 1024**3
        if model_floor is not None and model_floor <= total / 1024**3:
            need = max(need, model_floor)
        if free_gb >= need:
            if waited: emit('log', f"✅ GPU memory is free again ({free_gb:.1f} GB) — resuming.")
            if "auto_gb" in memory_config:
                before = memory_config.get("ram_gb")
                try:
                    auto_detect_vram_budget(); memory_config["auto_gb"] = memory_config["ram_gb"]; apply_vram_override(vram_gb)
                    if before != memory_config.get("ram_gb"):
                        emit('log', f"Placement budget updated: {before} → {memory_config['ram_gb']:.2f} GB")
                except Exception: pass
            return True
        waited = True
        if time.monotonic() - last_log > 120 or last_log == 0.0:
            last_log = time.monotonic()
            emit('log', f"⏸️ Only {free_gb:.1f} GB of GPU memory is free, a round needs {need:.1f} GB ({(total - free) / 1024**3:.1f} of {total / 1024**3:.1f} GB in use "
                        f"by other programs — a game, another AI app, or an old CrowdGPT window still running). "
                        f"Waiting for it to free up; check `nvidia-smi`. Set CROWDGPT_MIN_FREE_VRAM_GB=0 to try anyway.")
            emit('status', 'waiting')
        for _ in range(15):
            if se.is_set(): break
            time.sleep(1)
    return False

def _do_backend_setup(selected_backend, vram_gb, emit):
    global train_device, train_backend
    train_device, train_backend = detect_training_backend(selected_backend)
    emit('meta', {'backend': train_backend}); emit('log', f"Backend: {train_backend} ({train_device})")
    note = _rocm_skip_note() if train_backend != "ROCM" else None
    if note: emit('log', f"⚠️ {note}")
    _use_ticked_gpus()
    auto_detect_vram_budget(); memory_config["auto_gb"] = memory_config["ram_gb"]; apply_vram_override(vram_gb)
    global _MX250_ATTN_DEVICE, _LOW_VRAM_INDEX
    _MX250_ATTN_DEVICE = None; _LOW_VRAM_INDEX = None
    low_vram = None
    if train_backend == "CUDA":
        low_vram = _low_vram_reason(vram_gb, torch.cuda.get_device_name(train_device))
        if low_vram:
            _LOW_VRAM_INDEX = train_device.index if train_device.index is not None else torch.cuda.current_device()
    emit('log', f"Placement budget: {memory_config['ram_gb']:.2f} GB"); install_hard_vram_cap(train_device, SAFETY_MARGIN_GB)
    _reset_attention_choice()      # a new backend gets a fresh kernel pick at model build
    if low_vram:
        emit('log', f"Low-VRAM mode on ({low_vram}); set CROWDGPT_LOW_VRAM=0 to turn it off.")
        _ensure_extra_modules(_MX250_MODULES)      # the four mx250_*.py modules, pinned by the signed release
        from mx250_tiled import verify
        device = torch.device("cuda", train_device.index if train_device.index is not None else torch.cuda.current_device())
        phase = "attention-64"
        try:
            verify(device)
            phase = "vocabulary"
            from mx250_head import verify as verify_head
            verify_head(device)
            phase = "CPU AdamW"
            from mx250_budget import verify as verify_cpu_adam
            verify_cpu_adam()
            phase = "Engram file pages"
            from mx250_engram_pages import verify as verify_pages
            verify_pages(_EngramAdam)
            emit("log", "MX250 Engram file-page test OK: four updates matched the reference.")
            emit("log", "MX250 CPU AdamW test OK: three updates in RAM and on file matched PyTorch.")
        except Exception as exc:
            emit('log', f"MX250 self-test {phase} failed: {exc}")
            raise
        _MX250_ATTN_DEVICE = device
        torch.cuda.empty_cache()
        emit('log', "MX250 attention-64 test OK: output and Q/K/V gradients checked.")
        emit('log', "MX250 vocabulary test OK: loss and tied-weight gradients checked.")
    if train_backend == "ROCM":
        prof = _rocm_profile()
        emit('log', "ROCm profile: gfx=%s arch_supported=%s bf16=%s%s bnb8=%s budget=%.2f GB" % (
            prof.get("gfx") or "?", prof.get("arch_supported"), prof.get("bf16"),
            " (emulated - preferring fp32)" if prof.get("bf16_emulated") else "",
            prof.get("bnb8"), memory_config["ram_gb"]))
    _configure_rocm_blas(train_device, emit=emit)

def _check_updates_between_rounds(emit, stop=None, resume=lambda: True):
    """Install a newer release and restart. The task that just ended is usually still uploading, and a restart
    would kill that upload: the training loops pass `stop` (true once the user wants to stop), and a release that
    is ready to install then waits for the upload. Without `stop` a running upload leaves the update for later.
    `resume` says, right before the restart, whether the new client starts training by itself."""
    try:
        mode = _update_mode()
        if mode in ("off", "pending"): return
        if mode == "ask" and not _UPDATE_APPROVED.is_set():
            _offer_update(emit); return
        if _upload_active():
            version = _newer_release()[0] if stop is not None else None
            if not version: return
            emit('log', f"🔄 Version {version} is ready: restarting as soon as the upload finishes."); emit('status', 'waiting')
            while _upload_active() and not stop(): time.sleep(0.5)
            if stop(): return
        if check_for_update(): emit('log', "🔄 Updated to a new version — restarting..."); emit('status', 'idle'); time.sleep(2); _restart_self(resume_training=resume())
    except Exception: pass

def _idle_update_start(api, every=1800.0, first=60.0):
    """While the window is open and nothing trains, look for a newer release now and then and show the update notice.
    It never restarts by itself: the user may have stopped training to do something else, and the window would pop up
    over it. During training the check between tasks does the update."""
    def run():
        time.sleep(first)
        while True:
            try:
                busy = _upload_active() or (api.thread is not None and api.thread.is_alive())
                if not busy and _update_mode() in ("ask", "auto"): _offer_update(api.emit)
            except Exception: pass
            time.sleep(every)
    threading.Thread(target=run, daemon=True, name="crowdgpt-idle-update").start()

class PywebviewSink:
    """Delivers Api events to the desktop window: a bounded queue drained by one thread once the page has loaded."""
    def __init__(self, window, ready_event):
        self.window, self._ready = window, ready_event
        self._queue = queue.Queue(maxsize=2048)
        self._stuck = []     # evaluate_js calls that never returned
        threading.Thread(target=self._pump, daemon=True, name="ui-emit").start()

    def _eval(self, script, timeout=20.0):
        """evaluate_js with a deadline. One call that never returns (a web view that is reloading or has lost its
        surface) used to wedge the only pump thread for good: the page then never got another event, so a login
        button stayed frozen while training carried on in the background."""
        self._stuck = [t for t in self._stuck if t.is_alive()]
        if len(self._stuck) >= 4: return False        # the view is not answering: drop instead of piling up threads
        box = {}
        def _run():
            try: self.window.evaluate_js(script)
            except Exception as e: box["e"] = e
        th = threading.Thread(target=_run, daemon=True, name="ui-eval"); th.start(); th.join(timeout)
        if th.is_alive():
            self._stuck.append(th); log.warning(f"[ui] evaluate_js did not return within {timeout:.0f}s; skipping this event"); return False
        if "e" in box: log.warning(f"Emit failed: {box['e']}"); return False
        return True


    def send(self, ev, data):
        try: script = f"window.handleEvent({json.dumps(ev)}, {json.dumps(data)});"
        except Exception: return
        try: self._queue.put_nowait(script)
        except queue.Full: pass

    def _pump(self):
        self._ready.wait()
        time.sleep(0.1)
        while True:
            script = self._queue.get()
            self._eval(script)



def _task_event(md, tid, steps, rnd):
    """What the overview shows about a task, from its metadata. peerGpus comes only from
    coordinators that send it (the GPU names of the other pool members)."""
    sc = md.get("shardConfig") or {}
    dc = md.get("datasetConfig") or {}
    peers = sc.get("peerGpus")
    return {"taskId": tid, "pool": sc.get("shardId"), "chunk": dc.get("chunkIdx"), "steps": steps, "round": rnd,
            "epoch": dc.get("epoch"), "poolSize": sc.get("total"),
            "peers": [str(p)[:64] for p in peers][:8] if isinstance(peers, list) else None}

DASH_FETCH_RETRY_S = 30    # first wait after a failed crowd_dash.py download; doubles up to 15 min

def _dash_start(api):
    """Start the overview dashboard (crowd_dash.py) for the desktop window: a local journal of this
    client's tasks plus public coordinator data, pushed to the page as one 'dash' event.
    Optional: CROWDGPT_DASH=0 turns it off, and any failure leaves the client as it was."""
    if os.environ.get("CROWDGPT_DASH", "1").strip().lower() in {"0", "false", "no", "off"}: return
    def go():
        try:
            import crowd_dash
            api._dash = crowd_dash.Dash(CHECKPOINT_DIR, push=api.emit, server_fn=lambda: api.server_url,
                                        user_fn=lambda: api.username)
            api._dash.start()
        except Exception as e:
            api._dash = None; log.warning(f"[dash] overview data disabled: {e}")
    def fetch():           # an update brings client.py/client.html, not this
        wait = DASH_FETCH_RETRY_S
        while True:
            try: _ensure_extra_modules(["crowd_dash.py"]); break
            except Exception as e:
                log.warning(f"[dash] no overview data yet, trying again in {wait} s: {e}")
                time.sleep(wait); wait = min(wait * 2, 900)
        go()
    def refresh():         # a copy from an older release: the page that came with the update expects the new one
        try:
            if not _extra_module_outdated("crowd_dash.py"): return
            _ensure_extra_modules(["crowd_dash.py"], refresh=True)
        except Exception as e:
            log.warning(f"[dash] could not update crowd_dash.py: {e}"); return
        old = api._dash
        if old is not None: old.stop(); old._thread.join(30)      # it still journals events until it is replaced
        sys.modules.pop("crowd_dash", None); go()
    try:
        import crowd_dash  # noqa: F401
    except ImportError:    # fetch it from the signed release without holding up the window
        threading.Thread(target=fetch, daemon=True, name="dash-fetch").start()
    else:
        go()
        if not (api.no_update or _update_mode() == "off"):
            threading.Thread(target=refresh, daemon=True, name="dash-refresh").start()
    try: _gpu_live_start(api)
    except Exception as e: log.warning(f"[dash] GPU box readings disabled: {e}")

_LAST_AUTOCAST = None   # "bf16"/"fp32" as last reported to the coordinator, once a backend is set up

def _xpu_temp_c(idx, drm_root=Path("/sys/class/drm")):
    """Temperature of Intel GPU `idx` from the hwmon its i915/xe driver exposes at
    /sys/class/drm/cardN/device/hwmon (tempN_input in millidegrees; the companion tempN_label is
    optional -- i915 exposes none, only xe does), or None. Linux only in practice -- Windows/macOS
    have no such tree, so the glob finds nothing. Cards are the Intel-vendor (0x8086) DRM cards
    in numeric card order; None when `idx` is not among them."""
    try:
        cards = []
        for card in drm_root.glob("card[0-9]*"):
            if not card.name[4:].isdigit(): continue       # skip connectors like card0-DP-1
            try:
                if (card / "device/vendor").read_text().strip().lower() == "0x8086": cards.append(card)
            except Exception: pass
        cards.sort(key=lambda card: int(card.name[4:]))
        if not 0 <= int(idx) < len(cards): return None
        import crowd_dash
        for hwmon in sorted((cards[int(idx)] / "device/hwmon").glob("hwmon*")):
            pairs = []
            for input_file in sorted(hwmon.glob("temp*_input")):
                try:
                    label_file = input_file.with_name(input_file.name.replace("_input", "_label"))
                    label = label_file.read_text().strip() if label_file.exists() else ""
                    pairs.append((label, int(input_file.read_text().strip())))
                except Exception: pass
            r = crowd_dash.parse_hwmon_temp(pairs)
            if r: return r["temp_c"]
    except Exception: pass
    return None

def _torch_context_ready(backend_mod):
    """True when torch already holds a context on that backend, so reading its memory adds none.
    torch.cuda/xpu.mem_get_info initializes the backend on its first call and keeps that context, and the
    VRAM it takes, for the life of the process; the GPU box is polled every 5 s even while nothing trains.
    False when the check is missing or raises: dashes beat an idle window holding a card."""
    try: return bool(backend_mod.is_initialized())
    except Exception: return False

def _effective_live_backend(selected):
    """Resolve 'auto'/empty to the active training backend or the probed preferred backend."""
    b = str(selected or "").strip().lower()
    if b and b != "auto":
        return b
    tb = train_backend
    if tb:
        return str(tb).strip().lower()
    return str(_BACKEND_CACHE.get("preferred") or "").strip().lower()

def _gpu_live_reading(backend, idx, several=()):
    """For the overview's GPU box: precision, plus memory in use and temperature of the GPU we train on.
    With `several` GPUs, "gpus" has those two for each of them. NVIDIA: nvidia-smi, which needs no CUDA
    context. ROCm: memory from torch.cuda.mem_get_info only once torch already holds a context on that
    backend (i.e. after the first task's _do_backend_setup), so an idle window never creates one;
    temperature from rocm-smi where that tool exists (Linux/Docker) is always read; the Windows ROCm
    install ships no rocm-smi, so temperature stays unknown there. XPU: torch.xpu.mem_get_info only once
    torch already holds a context on that backend (i.e. after the first task's _do_backend_setup), so an
    idle window never creates one; temperature from the driver hwmon on Linux is always read. MPS:
    unified memory -- torch.mps.driver_allocated_memory over physical RAM; no temperature (macOS exposes
    none without root). None if nothing is known."""
    out = {"precision": _LAST_AUTOCAST} if _LAST_AUTOCAST else {}
    backend = _effective_live_backend(backend)
    if backend == "cuda" and shutil.which("nvidia-smi"):
        def uuid_of(i):
            try: return str(torch.cuda.get_device_properties(int(i)).uuid) if torch.cuda.is_available() else None
            except Exception: return None
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                               creationflags=_NO_WINDOW)
            if r.returncode == 0:
                import crowd_dash
                read = lambda i: crowd_dash.parse_gpu_query(r.stdout, uuid=uuid_of(i), index=int(i)) or {}
                out.update(read(idx))
                if len(several) > 1: out["gpus"] = [{"idx": i, **read(i)} for i in several]
        except Exception: pass
    elif backend == "rocm":
        def read(i):
            try:
                if not _torch_context_ready(torch.cuda): return {}
                free, total = torch.cuda.mem_get_info(int(i))
                if total: return {"used_gb": round((total - free) / 1024**3, 1), "total_gb": round(total / 1024**3, 1)}
            except Exception: pass
            return {}
        # rocm-smi lists physical GPUs in its own order; HIP_VISIBLE_DEVICES remaps torch's indices
        # without remapping that list, so on remapped multi-card hosts the temp can name another card
        # (memory still comes from torch at the requested index). Mapping by unique ID would need
        # `rocm-smi --showuniqueid`, not available on the Windows ROCm install either way.
        temps = {}
        if shutil.which("rocm-smi"):
            try:
                r = subprocess.run(["rocm-smi", "--showtemp"], capture_output=True, text=True, timeout=5,
                                   creationflags=_NO_WINDOW)
                if r.returncode == 0:
                    import crowd_dash
                    temps = {i: crowd_dash.parse_rocm_temp(r.stdout, index=int(i)) or {} for i in {idx, *several}}
            except Exception: pass
        out.update({**read(idx), **temps.get(idx, {})})
        if len(several) > 1: out["gpus"] = [{"idx": i, **read(i), **temps.get(i, {})} for i in several]
    elif backend == "xpu":
        def read(i):
            out_i = {}
            try:
                if _torch_context_ready(torch.xpu):
                    free, total = torch.xpu.mem_get_info(int(i))
                    if isinstance(free, (int, float)) and isinstance(total, (int, float)) and total:
                        out_i = {"used_gb": round((total - free) / 1024**3, 1), "total_gb": round(total / 1024**3, 1)}
            except Exception: pass
            temp = _xpu_temp_c(i)
            if temp is not None: out_i["temp_c"] = temp
            return out_i
        out.update(read(idx))
        if len(several) > 1: out["gpus"] = [{"idx": i, **read(i)} for i in several]
    elif backend == "mps":
        # Unified memory: this process's Metal-driver allocations (cached pools included) over physical
        # RAM, the hw.memsize total auto_detect_vram_budget already trusts.
        try:
            used = torch.mps.driver_allocated_memory()
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5,
                               creationflags=_NO_WINDOW)
            total = int(r.stdout.strip()) if r.returncode == 0 else None
            if isinstance(used, (int, float)) and total:
                out.update({"used_gb": round(used / 1024**3, 1), "total_gb": round(total / 1024**3, 1)})
        except Exception: pass
    return out or None

def _gpu_live_start(api, every=5.0):
    """Send the GPU box its reading every few seconds while the window is open."""
    def run():
        while True:
            try:
                now = _gpus_event(_BACKEND_CACHE.get("gpus") or [])
                r = _gpu_live_reading(api.selected_backend, now["current"], now["selected"])
                if r: api.emit('gpu_live', r)
            except Exception: pass
            time.sleep(every)
    threading.Thread(target=run, daemon=True, name="crowdgpt-gpu-live").start()

def _dash_observe(api, ev, data):
    d = getattr(api, "_dash", None)
    if d is None or ev == "dash": return
    d.observe(ev, data)

class Api:
    def __init__(self):
        self._window = None; self.stop_event = threading.Event(); self.thread = None; self._activity_monitor = None
        self.stop_after_current_event = threading.Event()
        self._hw_changed = False   # GPU/backend picked mid-run; _rs applies it before the next round
        self.auth_token = None; self.username = None; self.server_url = DEFAULT_SERVER
        self._lp = 0.0
        self._ui_ready = threading.Event()
        # v2.5: a saved session is used ONLY if "Remember me" was ticked, or if we just restarted because of an update
        # while training. A normal start without "Remember me" forgets the token and shows the login screen.
        self._saved = None
        self._resume = os.environ.pop("CROWDGPT_RESUME_TRAINING", "") == "1"
        try:
            if AUTH_TOKEN_FILE.exists():
                j = json.loads(AUTH_TOKEN_FILE.read_text())
                if j.get("token") and (j.get("remember") or self._resume):
                    self._saved = {"token": j["token"], "username": j.get("username"), "server": j.get("server"), "remember": bool(j.get("remember"))}
                else:
                    AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception: pass
        self._backend_file = CHECKPOINT_DIR / "selected_backend.json"; saved = None
        try:
            if self._backend_file.exists(): saved = json.loads(self._backend_file.read_text()).get("backend")
        except Exception: pass
        # Lazy: no accelerator probing on the UI thread. The verdict comes from a
        # child process (hw_probe) plus a disk cache, so the window paints instantly.
        self.selected_backend = saved or "auto"
        self._initial_backend = self.selected_backend
        self._vram_file = CHECKPOINT_DIR / "selected_vram.json"; self.vram_gb = 0.0
        try:
            if self._vram_file.exists(): self.vram_gb = max(0.0, float(json.loads(self._vram_file.read_text()).get("vram_gb", 0) or 0))
        except Exception: pass

    _sinks = ()  # class default: an Api built with __new__ (tests) has no sinks
    max_rounds = 0  # the web entry point sets it from --rounds; 0 = no cap
    no_update = False  # the web entry point sets it from --no-update
    no_tokenizer = False  # the web and window entry points set it from --no-tokenizer

    def _add_sink(self, sink):
        self._sinks = [*self._sinks, sink]  # copy-on-write: emit() iterates a stable snapshot

    def emit(self, ev, data):
        if not self._sinks: return
        if ev in ('log', 'status'):
            _FILE_EVENTS.info("[%s] %s", ev, data)
            try: print(f"[EMIT {ev}] {data}", flush=True)
            except Exception: pass
        if ev == 'preview_loss':
            n = time.time()
            if n - self._lp < 0.4: return
            self._lp = n
        if ev == 'stats':
            n = time.time()
            if n - getattr(self, "_last_stats_emit", 0.0) < 0.10: return
            self._last_stats_emit = n
        try: data = sanitize_for_json(data)
        except Exception: return
        _dash_observe(self, ev, data)
        for sink in self._sinks:
            try: sink.send(ev, data)
            except Exception as e: log.warning(f"Emit to {type(sink).__name__} failed: {e}")

    def _mark_ui_ready(self):
        if self._ui_ready.is_set():
            # The page loaded AGAIN (a reload, a recovered web view): it starts on the login screen, so put the
            # session back instead of leaving a login form over a client that is still signed in and training.
            # The first 8 s are the normal double notification (loaded event + fallback timer), not a reload.
            if time.time() - getattr(self, "_ui_ready_at", 0.0) > 8.0 and (self.auth_token or self.username):
                try:
                    self.emit('login_success', {'username': self.username or 'anonymous', 'autologin': True})
                    self.get_backends()
                    if self.thread is not None and self.thread.is_alive(): self.emit('started', {})
                except Exception as e: log.warning(f"[ui] could not restore the session after a page reload: {e}")
            return
        self._ui_ready_at = time.time()
        self._ui_ready.set()
        log.info("[ui] page loaded; starting emit pump and training thread")
        try: self.get_update_policy()
        except Exception: pass
        saved, resume = self._saved, self._resume
        try:
            if saved and saved.get("token"):                       # remember-me ticked, or update-resume
                self.auth_token = saved["token"]; self.username = saved.get("username")
                if saved.get("server"): self.server_url = saved["server"]
                self.emit('login_success', {'username': self.username or 'restored', 'autologin': True})
            elif resume:                                            # update-resume of an anonymous session
                self.auth_token = None; self.username = "anonymous"
                self.emit('login_success', {'username': 'anonymous', 'autologin': True})
            else:
                return                                              # normal start: login screen, nothing runs
            if resume and (self.thread is None or not self.thread.is_alive()):
                self.emit('log', "🔄 Updated — resuming training"); self.start()
        except Exception as e: log.warning(f"[auth] auto-login failed: {e}")

    def get_backends(self):
        """Non-blocking. Serve the cache; a cold cache is filled by a child process."""
        cached = _BACKEND_CACHE.get("available")
        probing = cached is None
        self.emit('backends', {'available': cached or {"cpu": True},
                               'current': self.selected_backend, 'probing': probing})
        self.emit('vram', {'current': self.vram_gb})
        self.emit('gpus', _gpus_event(_BACKEND_CACHE.get("gpus") or []))
        if probing:
            probe_backends_async(self)

    def set_gpu(self, idx):
        """One GPU index, or a list of them to train on together."""
        try:
            picked = sorted({int(i) for i in (idx if isinstance(idx, (list, tuple)) else [idx])})
        except (TypeError, ValueError):
            picked = []
        if not picked:
            self.get_backends(); return
        names = ", ".join(map(str, picked))
        if _GPU_PIN is not None:   # a --web --gpu worker: its GPU is its identity, and the saved choice is the window's
            if _MULTI_GPU_INDICES: self.emit('log', f"The GPUs were set by --gpus ({', '.join(map(str, _MULTI_GPU_INDICES))}); restart without it to pick them here.")
            else: self.emit('log', f"This worker is pinned to GPU {_GPU_PIN} by --gpu; start another worker for GPU {names}.")
            self.get_backends(); return
        if len(picked) > 1: _save_saved_gpu_idx(picked[0], picked)
        else: _save_saved_gpu_idx(picked[0])
        busy = self.thread is not None and self.thread.is_alive()
        if busy: self._hw_changed = True   # _rs sets the device up again before the next round
        self.emit('log', f"GPU{'s' if len(picked) > 1 else ''} → {names}" + (" (applies from the next round)" if busy else ""))
        self.get_backends()

    def set_vram(self, gb):
        try: gb = max(0.0, float(gb))
        except (TypeError, ValueError): gb = 0.0
        self.vram_gb = gb
        try: self._vram_file.write_text(json.dumps({"vram_gb": gb}))
        except Exception: pass
        apply_vram_override(gb); busy = self.thread is not None and self.thread.is_alive()
        self.emit('log', f"VRAM limit: {'Auto' if gb <= 0 else f'{gb:g} GB'}" + (" (applies from the next round)" if busy else ""))

    def set_backend(self, backend_name):
        self.selected_backend = backend_name
        try: self._backend_file.write_text(json.dumps({"backend": backend_name}))
        except Exception: pass
        self.get_backends()
        if self.thread and self.thread.is_alive():
            self._hw_changed = True   # the current round finishes on the old backend
            self.emit('log', f"Backend → {backend_name} (applies from the next round)")

    def login(self, s, u, p, remember=False):
        self.server_url = s or self.server_url
        threading.Thread(target=self._do_login, args=(u, p, bool(remember)), daemon=True).start()

    def _do_login(self, u, p, remember=False):
        tok, err = do_login(self.server_url, u, p)
        if tok:
            self.auth_token = tok; self.username = u
            try: _save_auth_token(self.server_url, u, tok, remember)
            except Exception: pass
            self.emit('login_success', {'username': u})
        else: self.emit('login_error', {'code': err or 'login_failed'})

    def register(self, s, u, email, p, remember=False):
        self.server_url = s or self.server_url
        threading.Thread(target=self._do_register, args=(u, email, p, bool(remember)), daemon=True).start()

    def _do_register(self, u, email, p, remember=False):
        tok, err = do_register(self.server_url, u, email, p)
        if tok:
            self.auth_token = tok; self.username = u
            try: _save_auth_token(self.server_url, u, tok, remember)
            except Exception: pass
            self.emit('login_success', {'username': u})
        else: self.emit('login_error', {'code': _GUI_REGISTER_CODES.get(err, err or 'register_failed')})

    def login_anon(self):
        self.auth_token = None; self.username = "anonymous"
        try: AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception: pass
        self.emit('login_success', {'username': 'anonymous'})

    def _stop_activity_monitor(self):
        m = getattr(self, '_activity_monitor', None)
        if m is not None:
            try: m.stop()
            except Exception: pass
            self._activity_monitor = None

    def start(self):
        if self.thread and self.thread.is_alive():
            if self.stop_event.is_set():
                self.emit('log', "Previous run is still shutting down — press Start again in a moment."); self.emit('start_refused', {})
            return
        self._stop_activity_monitor()
        self.stop_event.clear()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is None: _sac = self.stop_after_current_event = threading.Event()
        _sac.clear()
        if _activity_pause_enabled():
            self._activity_monitor = UserActivityMonitor(self.stop_event, self.emit)
            self._activity_monitor.start()
        self.thread = threading.Thread(target=self._rs, daemon=True)
        self.thread.start()
        self.emit('started', {})

    def stop(self):
        self.stop_event.set()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None: _sac.clear()
        self._stop_activity_monitor()
        self.emit('stopped', {})
    def stop_after_current(self):
        """Toggle 'stop after the current task': set/clear the deferred flag the
        round loop checks between tasks. Never touches stop_event, so the
        current round trains and uploads normally."""
        ev = getattr(self, "stop_after_current_event", None)
        if ev is None:
            self.stop_after_current_event = ev = threading.Event()
        if not (getattr(self, "thread", None) is not None and self.thread.is_alive()):
            self.emit('log', "Stop after current task: nothing is running.")
            return
        if ev.is_set():
            ev.clear()
            self.emit('log', "▶ Stop-after-current cancelled; training continues.")
            self.emit('stop_after_current', {'pending': False})
        else:
            ev.set()
            self.emit('log', "⏹ Stop after current task armed: training stops when the current task finishes. Click again to cancel.")
            self.emit('stop_after_current', {'pending': True})
    def set_ui_pref(self, key, value):
        """Called by the desktop page when the theme, custom CSS or tab icon changes."""
        _save_ui_pref(key, value)

    # ---- update consent ----
    def get_update_policy(self):
        self.emit('update_policy', {"mode": "off" if self.no_update else _update_mode(),
                                    "current": CLIENT_VERSION, "managed": self.no_update})

    def set_update_policy(self, mode):
        if self.no_update:
            return
        saved = _save_update_mode(mode)
        if not saved: return
        self.emit('log', f"Update policy: {saved}")
        self.emit('update_policy', {"mode": _update_mode(), "current": CLIENT_VERSION})
        if saved != "off" and not (self.thread is not None and self.thread.is_alive()):
            threading.Thread(target=lambda: self._check_updates_between_rounds(), daemon=True, name="update-check").start()

    def update_now(self):
        """'Update now' from the notice: idle -> install and restart; training -> install at the end of the round."""
        if self.no_update:
            return
        training = self.thread is not None and self.thread.is_alive()
        if training:
            _UPDATE_APPROVED.set()
            self.emit('log', "Update approved: it installs when the current round ends."); return
        def _run():
            try:
                for _ in range(600):                      # never restart over an in-flight upload
                    if not _upload_active(): break
                    time.sleep(1)
                if check_for_update():
                    self.emit('log', "🔄 Updated to a new version, restarting..."); time.sleep(1.5); _restart_self(resume_training=False)
                else: self.emit('log', "No update was installed (none available, or it failed signature verification).")
            except Exception as e: self.emit('log', f"Update failed: {e}")
        threading.Thread(target=_run, daemon=True, name="update-now").start()

    def open_github(self, url=None):
        import webbrowser
        u = str(url or GITHUB_URL)
        if u != GITHUB_URL and not u.startswith(GITHUB_URL + "/"): u = GITHUB_URL
        try: webbrowser.open(u)
        except Exception as e: log.warning(f"[ui] could not open browser: {e}")

    def open_install_folder(self):
        folder = str(Path(__file__).resolve().parent)
        try:
            if os.name == "nt": os.startfile(folder)
            elif sys.platform == "darwin": subprocess.Popen(["open", folder])
            else: subprocess.Popen(["xdg-open", folder])
        except Exception as e: log.warning(f"[ui] could not open install folder: {e}")

    def logout(self):
        self.stop_event.set()                                      # stops training after the current step; a new login can't start until it has ended
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None: _sac.clear()
        self._stop_activity_monitor()
        self.auth_token = None; self.username = None
        try: AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception: pass
        self.emit('log', "Logged out.")
        self.emit('logged_out', {})
    def _check_updates_between_rounds(self):
        if self.no_update: return
        training = getattr(self, "thread", None) is threading.current_thread()
        _check_updates_between_rounds(self.emit, (lambda: self.stop_event.is_set() or self.stop_after_current_event.is_set()) if training else None,
                                      resume=lambda: self.thread is not None and self.thread.is_alive())

    def _round_cap_reached(self, round_count):
        if not self.max_rounds or round_count < self.max_rounds: return False
        self.emit('log', f"Reached {self.max_rounds} rounds."); return True

    def _rs(self):
        sac = getattr(self, "stop_after_current_event", None)
        if sac is None: sac = self.stop_after_current_event = threading.Event()
        pending = lambda: sac.is_set()
        if not self.no_tokenizer: start_tokenizer_loader()
        if _GUI_MODE and _HW_PROBE.get("data") is None:
            hw_probe(warm=True)
        self._hw_changed = False
        try: _do_backend_setup(self.selected_backend, self.vram_gb, self.emit)
        except Exception as e:
            self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return
        round_count = 0; fails = 0
        while not self.stop_event.is_set():
            if pending(): self.emit('log', "⏹ Stopping as requested (stop after current task)."); break
            if self._hw_changed:   # GPU or backend picked during the last round: switch between rounds
                self._hw_changed = False
                try: _do_backend_setup(self.selected_backend, self.vram_gb, self.emit)
                except Exception as e:
                    self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return
            if not _gpu_preflight(self.vram_gb, self.stop_event, self.emit): break
            if pending(): self.emit('log', "⏹ Stopping as requested (stop after current task)."); break
            round_count += 1; apply_vram_override(self.vram_gb)
            self.emit('log', f"{'='*40}\nStarting Round Cycle #{round_count}\n{'='*40}")
            try: run_single_round_wrapper(self.server_url, self.auth_token, self.stop_event, self.emit, stop_after=sac)
            except AuthRejected:
                self.auth_token = None; self.emit('status', 'idle'); self.emit('log', "🔒 Session expired — please log in again.")
                try: AUTH_TOKEN_FILE.unlink(missing_ok=True)
                except Exception: pass
                self.emit('logged_out', {}); break
            except CoordinatorRejected as e:
                if e.status == 426:
                    self.emit('log', f"⛔ This client version is no longer accepted ({e}). Training stopped — checking for an update; if none installs, update the client and press Start again.")
                    self._check_updates_between_rounds()       # installs and restarts if a signed update exists
                else:                                          # 403: the reason may be temporary (e.g. a timed subnet block)
                    self.emit('log', f"⛔ The coordinator refused to hand out work ({e}). Training stopped — press Start again once this is resolved.")
                self.emit('status', 'idle'); return            # idle last: Start must not be re-enabled while the check runs
            except CohortMemoryAbort as e:
                if not _low_vram_fallback_ok():
                    self.emit('log', f"Training stopped: {e} Choose another backend or retry when compatible work is available.")
                    self.emit('status', 'idle')
                    return
                self.emit('log', f"⚠️ {e} Switching to the low-VRAM mode (VRAM ≤ {LOW_VRAM_GB:g} GB) from the next round.")
                self.set_vram(LOW_VRAM_GB); self.emit('vram', {'current': self.vram_gb})
                self._hw_changed = True; fails += 1
            except CohortKernelAbort as e:
                self.emit('log', f"⚠️ {e}")
                self._hw_changed = True; fails += 1
            except CohortAbort as e:
                self.emit('log', f"Training stopped: {e} Choose another backend or retry when compatible work is available.")
                self.emit('status', 'idle')
                return
            except ArchIncompatible as e:
                self.emit('status', 'idle'); self.emit('log', f"⛔ Cannot train: {e}. Fix the PyTorch/GPU mismatch above, or pick a different GPU/backend, then press Start again."); break
            except KeyboardInterrupt: self.stop_event.set(); break
            except Exception as e:
                import traceback; tb = traceback.format_exc()
                for ln in tb.splitlines()[-14:]: self.emit('log', ln)
                self.emit('log', f"Round failed: {e}")
                fails += 1
            else: fails = 0
            if self.stop_event.is_set(): break
            if pending(): self.emit('log', "⏹ Stopping after the current task (as requested)."); break
            if self._round_cap_reached(round_count): break
            wait_s = 10 if not fails else min(10 * 2 ** (fails - 1), 300)     # back off on repeated failures: each retry re-downloads the weights
            self._check_updates_between_rounds(); self.emit('status', 'waiting')
            self.emit('log', f"✅ Round complete. Auto-relaunching next round in {wait_s}s..." if not fails
                      else f"⚠️ Round failed ({fails} in a row). Retrying in {wait_s}s...")
            for _ in range(wait_s):
                if self.stop_event.is_set() or pending(): break
                time.sleep(1)
        monitor = getattr(self, "_activity_monitor", None)
        paused = monitor is not None and monitor._fired        # it sets stop_event too, and has logged its reason
        by_user = not paused and (self.stop_event.is_set() or pending())
        self.emit('status', 'idle'); self.emit('log', "👋 Training stopped by user." if by_user else "👋 Training stopped.")

def _apply_gtk_icon_list():
    """GTK backend only: give the WM every real size so it never has to scale one big image."""
    try:
        if "gtk" not in getattr(getattr(webview, "guilib", None), "__name__", ""): return
        import gi; gi.require_version("Gtk", "3.0"); gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import Gtk, GdkPixbuf, GLib
        pix = []
        for _s, blob in sorted(_ico_pngs(base64.b64decode(_EMBEDDED_ICO_B64)).items()):
            try:
                ld = GdkPixbuf.PixbufLoader.new_with_type("png"); ld.write(blob); ld.close(); pix.append(ld.get_pixbuf())
            except Exception: pass
        if not pix: return
        def _set():
            try:
                Gtk.Window.set_default_icon_list(pix)
                for w in Gtk.Window.list_toplevels():
                    try: w.set_icon_list(pix)
                    except Exception: pass
            except Exception: pass
            return False
        GLib.idle_add(_set)
    except Exception: pass

def startup():
    try:
        scr = webview.screens[0]; aw, ah = scr.width, scr.height
        w = max(480, min(1040, int(aw * 0.80))); h = max(360, min(800, int(ah * 0.80)))
        w = max(320, min(w, aw - 16)); h = max(240, min(h, ah - 48))
        webview.windows[0].resize(w, h)
        webview.windows[0].move(max(0, (aw - w) // 2), max(0, (ah - h) // 2))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            apply_windows_icon(webview.windows[0] if webview.windows else None)
        except Exception as e:
            log.warning(f"[icon] {e}")
    else:
        threading.Thread(target=_apply_gtk_icon_list, daemon=True).start()


def _create_window_safe(title, html, kwargs):
    try: return webview.create_window(title, html=html, **kwargs)
    except TypeError:
        kwargs.pop("min_size", None); return webview.create_window(title, html=html, **kwargs)

def _start_icon_kwargs():
    """Hand the icon to pywebview on every platform, Windows included."""
    if not ICON_PATH or not os.path.exists(ICON_PATH):
        return {}
    path = WINDOWS_ICO_PATH if sys.platform == "win32" else ICON_PATH
    if not path or not os.path.exists(path):
        return {}
    if sys.platform != "win32" and path.lower().endswith(".ico"):
        try:
            import gi; gi.require_version("GdkPixbuf", "2.0")
            from gi.repository import GdkPixbuf
            GdkPixbuf.Pixbuf.new_from_file(path)
        except (ImportError, ValueError):
            pass                      # Qt reads every size inside the ICO
        except Exception:
            path = _embedded_png(256) or path
    return {"icon": path}


_TUI_STATUS = {
    "idle": ("Idle", "dim"),
    "waiting": ("Waiting for coordinator", "yellow"),
    "downloading": ("Downloading weights", "cyan"),
    "preparing": ("Preparing model", "cyan"),
    "calibrating": ("Calibrating", "magenta"),
    "training": ("Training", "bold green"),
    "uploading": ("Uploading delta", "blue"),
    "paused": ("Paused — press s to start", "bold yellow"),
    "stopped": ("Stopped", "red"),
    "error": ("Error", "bold red"),
}
_TUI_OVERLAY = {
    "wait_coord": "Waiting for coordinator",
    "dl_weights": "Downloading weights",
    "uploading": "Uploading delta",
}

def _num_or_none(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None

def _fmt_int(value):
    return f"{int(value):,}" if value else "0"

def _fmt_eta(minutes):
    value = _num_or_none(minutes)
    if value is None or value < 0:
        return "—"
    total = int(round(value * 60))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {mins:02d}m"
    if mins:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"

def _bar_text(percent, width):
    pct = max(0.0, min(100.0, float(percent or 0.0)))
    usable = max(8, width)
    filled = int(round(usable * pct / 100.0))
    bar = Text()
    bar.append("█" * filled, style="green")
    bar.append("░" * (usable - filled), style="grey37")
    return bar

def _area_chart(values, width, rows=6):
    """A compact filled loss chart that uses vertical terminal space."""
    if not values:
        return [Text("—", style="dim")]
    points = list(values)[-max(8, width):]
    low, high = min(points), max(points)
    span = (high - low) or 1.0
    flat = high == low
    blocks = " ▁▂▃▄▅▆▇█"
    chart = []
    for row in range(rows - 1, -1, -1):
        line = Text()
        for value in points:
            level = rows * 4 if flat else int(round((value - low) / span * rows * 8))
            cell = max(0, min(8, level - row * 8))
            line.append(blocks[cell], style="green" if cell else "grey19")
        chart.append(line)
    return chart

class _DashboardLogHandler(logging.Handler):
    def __init__(self, dashboard):
        super().__init__()
        self.dashboard = dashboard

    def emit(self, record):
        try:
            self.dashboard.add_log(record.getMessage(), record.levelname)
        except Exception:
            pass  # a display failure must never break training

class HeadlessRunControl:
    """Coordinates the TUI keys with the headless training loop."""

    def __init__(self, dashboard=None):
        self.dashboard = dashboard
        self.quit_event = threading.Event()
        self.pause_event = threading.Event()
        self.halt_event = threading.Event()
        self.stop_after_current_event = threading.Event()

    def request_quit(self, announce=True):
        if self.quit_event.is_set():
            return
        self.quit_event.set()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None: _sac.clear()
        self.halt_event.set()
        if announce:  # never log from a signal handler; logging can deadlock
            log.info("Stopping at the next safe step…")

    def toggle(self):
        if self.quit_event.is_set():
            return
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.halt_event.clear()
            if self.dashboard:
                self.dashboard.set_paused(False)
            log.info("Training started.")
        else:
            self.pause_event.set()
            self.halt_event.set()
            if self.dashboard:
                self.dashboard.set_paused(True)
            log.info("Training stopped at the next safe step. Press s to start again.")
    def toggle_stop_after_current(self):
        if self.quit_event.is_set():
            return
        ev = getattr(self, "stop_after_current_event", None)
        if ev is None:
            self.stop_after_current_event = ev = threading.Event()
        if ev.is_set():
            ev.clear()
            log.info("Stop-after-current cancelled; training continues.")
        else:
            ev.set()
            log.info("Stop after current task armed: will stop when the current task finishes. Press x again to cancel.")

    def wait_while_paused(self):
        while not self.quit_event.is_set() and self.pause_event.is_set():
            self.quit_event.wait(0.2)

class TerminalDashboard:
    """Full-screen terminal view over the same events as the GUI."""

    def __init__(self, console=None, refresh_per_second=8):
        if not _RICH_OK:
            raise RuntimeError("rich is not installed")
        self.console = console or Console()
        self.refresh_per_second = refresh_per_second
        self._live = None
        self._lock = threading.RLock()
        self._key_thread = None
        self._key_stop = threading.Event()
        self._on_toggle = None
        self._on_quit = None
        self._on_stop_after_current = None
        self.paused = False
        self._logs = deque(maxlen=300)
        self._losses = deque(maxlen=240)
        self._previews = []
        self._preview_step = 0
        self.username = "anonymous"
        self.server = DEFAULT_SERVER
        self.backend = "auto"
        self.device = ""
        self.status = "idle"
        self.round = 0
        self.step = 0
        self.target = 0
        self.loss = None
        self.best_loss = None
        self.tps = None
        self.time_left = None
        self.started_at = None
        self.overlay_title = ""
        self.overlay_done = 0
        self.overlay_total = 0
        self.overlay_indeterminate = False

    def update_context(self, **values):
        with self._lock:
            for key, value in values.items():
                if hasattr(self, key) and value is not None:
                    setattr(self, key, value)

    def set_paused(self, paused):
        with self._lock:
            self.paused = bool(paused)

    def add_log(self, message, level="INFO"):
        with self._lock:
            self._logs.append((time.time(), str(level).upper(), str(message)))

    def handle_event(self, event, data):
        payload = data if isinstance(data, dict) else {}
        with self._lock:
            if event == "log":
                self._logs.append((time.time(), "INFO", str(data)))
            elif event == "status":
                self.status = str(data).lower()
            elif event in ("stats", "cal_stats"):
                step = _num_or_none(payload.get("step"))
                target = _num_or_none(payload.get("target", payload.get("total")))
                loss = _num_or_none(payload.get("loss"))
                tps = _num_or_none(payload.get("tps"))
                time_left = _num_or_none(payload.get("time_left"))
                round_no = _num_or_none(payload.get("round"))
                if step is not None:
                    self.step = int(step)
                if target is not None:
                    self.target = int(target)
                if loss is not None and loss > 0:
                    self.loss = loss
                    self._losses.append(loss)
                    if self.best_loss is None or loss < self.best_loss:
                        self.best_loss = loss
                if tps is not None:
                    self.tps = tps
                if time_left is not None:
                    self.time_left = time_left
                if round_no is not None:
                    self.round = int(round_no)
            elif event == "model_preview":
                cards = payload.get("cards") or []
                self._previews = [dict(card) for card in cards if isinstance(card, dict)][:8]
                step = _num_or_none(payload.get("step"))
                if step is not None:
                    self._preview_step = int(step)
            elif event == "overlay_show":
                self.overlay_title = str(payload.get("title_key") or "")
                self.overlay_indeterminate = bool(payload.get("indeterminate"))
                self.overlay_done = 0
                self.overlay_total = 0
            elif event == "overlay_progress":
                self.overlay_done = _num_or_none(payload.get("done")) or 0
                self.overlay_total = _num_or_none(payload.get("total")) or 0
            elif event == "overlay_hide":
                self.overlay_title = ""
                self.overlay_done = 0
                self.overlay_total = 0
            elif event == "meta":
                self.backend = str(payload.get("backend") or self.backend)
            elif event == "login_success":
                self.username = str(payload.get("username") or self.username)
            elif event == "login_error":
                self.status = "error"
                self._logs.append((time.time(), "ERROR", f"Authentication failed: {payload.get('code', 'unknown')}"))
            elif event == "started":
                self.started_at = time.time()
            elif event == "stopped":
                self.status = "stopped"
            elif event == "backends":
                self.backend = str(payload.get("current") or self.backend)

    def emit(self, event, data):
        self.handle_event(event, data)
        if event in ("log", "status"):
            _FILE_EVENTS.info("[%s] %s", event, data)

    def snapshot(self):
        with self._lock:
            return {
                "username": self.username,
                "server": self.server,
                "backend": self.backend,
                "status": self.status,
                "paused": self.paused,
                "round": self.round,
                "step": self.step,
                "target": self.target,
                "loss": self.loss,
                "best_loss": self.best_loss,
                "tps": self.tps,
                "time_left": self.time_left,
                "losses": list(self._losses),
                "previews": list(self._previews),
                "logs": list(self._logs),
                "overlay_title": self.overlay_title,
                "overlay_done": self.overlay_done,
                "overlay_total": self.overlay_total,
            }

    def _header_panel(self, snap, width):
        status_key = "paused" if snap["paused"] else snap["status"]
        status_text, status_style = _TUI_STATUS.get(status_key, (status_key.title(), "white"))
        if snap["overlay_title"] and not snap["paused"]:
            overlay = _TUI_OVERLAY.get(snap["overlay_title"], snap["overlay_title"])
            if snap["overlay_total"] > 0:
                overlay += f" {100.0 * snap['overlay_done'] / snap['overlay_total']:.0f}%"
            status_text = overlay
        title = Text()
        title.append("CrowdGPT", style="bold cyan")
        title.append("  terminal trainer", style="dim")
        title.append(f"   {snap['username']}", style="bold")
        if width >= 100:
            title.append(f" · {snap['server']}", style="dim")
        if snap["backend"]:
            title.append(f" · {snap['backend']}", style="dim")
        row = Table.grid(expand=True)
        row.add_column(ratio=1)
        row.add_column(justify="right")
        row.add_row(title, Text(f"● {status_text}", style=status_style))
        return Panel(row, box=rich_box.ROUNDED, border_style="cyan", padding=(0, 1))

    def _training_panel(self, snap, width):
        target = snap["target"]
        step = snap["step"]
        pct = (100.0 * step / target) if target > 0 else 0.0
        step_line = Text()
        step_line.append("Step ", style="dim")
        step_line.append(_fmt_int(step), style="bold")
        step_line.append(f" / {_fmt_int(target)}", style="dim")
        step_line.append(f"   {pct:5.1f}%", style="bold green")
        if snap["round"]:
            step_line.append(f"   round {snap['round']}", style="dim")
        bar = _bar_text(pct, max(12, width - 8))
        metrics = Text()
        metrics.append("loss ", style="dim")
        metrics.append(f"{snap['loss']:.4f}" if snap["loss"] is not None else "—", style="bold yellow")
        if snap["best_loss"] is not None:
            metrics.append("   best ", style="dim")
            metrics.append(f"{snap['best_loss']:.4f}", style="yellow")
        metrics.append("   tps ", style="dim")
        metrics.append(f"{snap['tps']:.0f}" if snap["tps"] is not None else "—", style="cyan")
        metrics.append("   eta ", style="dim")
        metrics.append(_fmt_eta(snap["time_left"]), style="cyan")
        if target <= 0 and not snap["losses"]:
            body = Group(Text("Waiting for a training assignment…", style="dim italic"), bar)
        else:
            body = Group(step_line, bar, metrics)
        return Panel(body, title="Training", box=rich_box.ROUNDED, border_style="green", padding=(0, 1))

    def _graph_panel(self, snap, width, rows=6):
        losses = snap["losses"]
        if losses:
            chart = _area_chart(losses, max(16, width - 4), rows=rows)
            axis = Text()
            axis.append(f"min {min(losses):.4f}", style="dim")
            axis.append(f"   max {max(losses):.4f}", style="dim")
            axis.append(f"   latest {losses[-1]:.4f}", style="bold yellow")
            body = Group(*chart, axis)
        else:
            body = Text("Waiting for the first loss value…", style="dim italic")
        point_label = "point" if len(losses) == 1 else "points"
        return Panel(body, title=f"Loss history · {len(losses)} {point_label}", box=rich_box.ROUNDED, border_style="yellow", padding=(0, 1))

    @staticmethod
    def _clip(text, limit, *, tail=False):
        text = " ".join(str(text).split())
        if limit <= 0:
            return ""
        if len(text) <= limit:
            return text
        if tail and limit > 1:
            return "…" + text[-(limit - 1):]
        return text[: max(0, limit - 1)] + "…"

    def _predictions_panel(self, snap, wide, width):
        content_width = max(20, width - 4)
        context_limit = max(10, content_width - 31)
        lines = []
        limit = 8 if wide else 2
        for card in snap["previews"][:limit]:
            context = self._clip(card.get("context", ""), context_limit, tail=True)
            prediction = self._clip(card.get("pred", ""), 10)
            target = self._clip(card.get("target", ""), 10)
            match = bool(card.get("match"))
            prob = _num_or_none(card.get("prob"))
            line = Text(no_wrap=True, overflow="ellipsis")
            line.append("✓ " if match else "✗ ", style="bold green" if match else "bold red")
            line.append(context, style="white")
            line.append(" → ", style="dim")
            line.append(prediction, style="bold cyan" if match else "bold red")
            if not match:
                line.append(" ≠ ", style="dim")
                line.append(target, style="yellow")
            if prob is not None:
                line.append(f" {prob * 100:.1f}%", style="cyan")
            lines.append(line)
        if not lines:
            lines = [Text("Waiting for the first model prediction…", style="dim italic")]
        title = "Model predictions"
        if snap["previews"]:
            title += f" · step {_fmt_int(self._preview_step)}"
        return Panel(Group(*lines), title=title, box=rich_box.ROUNDED, border_style="magenta", padding=(0, 1))

    def _activity_panel(self, snap, wide, width):
        logs = snap["logs"]
        limit = 10 if wide else 2
        message_limit = max(12, width - 12)
        lines = []
        for timestamp, level, message in logs[-limit:]:
            line = Text(no_wrap=True, overflow="ellipsis")
            line.append(datetime.datetime.fromtimestamp(timestamp).strftime("%H:%M:%S "), style="dim")
            style = "red" if level in ("ERROR", "CRITICAL") else "yellow" if level == "WARNING" else "white"
            line.append(self._clip(message, message_limit, tail=True), style=style)
            lines.append(line)
        if not lines:
            lines = [Text("No activity yet.", style="dim italic")]
        return Panel(Group(*lines), title="Activity", box=rich_box.ROUNDED, border_style="blue", padding=(0, 1))

    def render(self):
        if not _RICH_OK:
            return Text("rich is not installed", style="red")
        try:
            snap = self.snapshot()
            width = self.console.width or 100
            height = self.console.height or 24
            wide = width >= 100 and height >= 28
            column_width = max(20, int(width * 0.5)) if wide else width
            panel_width = column_width - 4
            header = self._header_panel(snap, width)
            training = self._training_panel(snap, panel_width)
            graph_rows = (10 if height >= 36 else 8) if wide else 3
            graph = self._graph_panel(snap, panel_width, rows=graph_rows)
            predictions = self._predictions_panel(snap, wide, column_width)
            activity = self._activity_panel(snap, wide, column_width)
            idle = snap["status"] in ("idle", "stopped", "error")
            action = "start" if snap["paused"] or idle else "stop"
            footer = Text(f"[s] {action} training   [x] stop after current task   [q] quit   ·   Ctrl+C quit   ·   --no-tui for plain logs", style="dim")

            layout = Layout()
            layout.split_column(
                Layout(header, name="header", size=3),
                Layout(name="body"),
                Layout(footer, name="footer", size=1),
            )
            if wide:
                layout["body"].split_row(
                    Layout(name="left", ratio=1),
                    Layout(name="right", ratio=1),
                )
                layout["left"].split_column(
                    Layout(training, name="training", ratio=1),
                    Layout(graph, name="graph", ratio=2),
                )
                layout["right"].split_column(
                    Layout(predictions, name="predictions", ratio=1),
                    Layout(activity, name="activity", ratio=1),
                )
            else:
                layout["body"].split_column(
                    Layout(training, name="training", ratio=3),
                    Layout(graph, name="graph", ratio=2),
                    Layout(predictions, name="predictions", ratio=3),
                    Layout(activity, name="activity", ratio=2),
                )
            return layout
        except Exception as exc:
            return Panel(Text(f"Dashboard render error: {exc}", style="red"), title="CrowdGPT")

    def bind_controls(self, on_toggle, on_quit, on_stop_after_current=None):
        """Read single keys from the terminal without blocking Rich's refresh."""
        self._on_toggle = on_toggle
        self._on_quit = on_quit
        self._on_stop_after_current = on_stop_after_current
        try:
            if not sys.stdin or not sys.stdin.isatty():
                return False
        except Exception:
            return False
        if self._key_thread is not None and self._key_thread.is_alive():
            return True
        self._key_stop.clear()
        self._key_thread = threading.Thread(target=self._key_loop, name="crowdgpt-tui-keys", daemon=True)
        self._key_thread.start()
        return True

    def unbind_controls(self):
        self._key_stop.set()
        thread, self._key_thread = self._key_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)

    def _handle_key(self, key):
        key = (key or "").lower()
        if key in ("s", " "):
            if self._on_toggle:
                self._on_toggle()
        elif key == "x":
            if getattr(self, "_on_stop_after_current", None): self._on_stop_after_current()
        elif key in ("q", "\x03"):
            self._key_stop.set()
            if self._on_quit:
                self._on_quit()

    def _key_loop(self):
        try:
            if msvcrt is not None:
                self._key_loop_windows()
            elif _POSIX_KEYS:
                self._key_loop_posix()
            else:
                self.add_log("Keyboard controls are not supported on this platform.", "WARNING")
        except Exception as exc:
            self.add_log(f"Keyboard controls unavailable: {exc}", "WARNING")

    def _key_loop_windows(self):
        while not self._key_stop.is_set():
            if msvcrt.kbhit():
                self._handle_key(msvcrt.getwch())
            else:
                time.sleep(0.05)

    def _key_loop_posix(self):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self._key_stop.is_set():
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                data = os.read(fd, 1)
                if not data:
                    break
                self._handle_key(data.decode("utf-8", "ignore"))
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass  # terminal may already be closed during shutdown

    def start(self):
        if self._live is not None:
            return
        self._live = Live(
            get_renderable=self.render,
            console=self.console,
            refresh_per_second=self.refresh_per_second,
            screen=True,
            transient=False,
        )
        try:
            self._live.start(refresh=True)
        except Exception:
            try:
                self._live.stop()  # restore the alternate screen if start failed midway
            except Exception:
                pass
            self._live = None
            raise

    def stop(self):
        self.unbind_controls()
        live, self._live = self._live, None
        if live is not None:
            try:
                live.stop()
            except Exception:
                pass  # terminal may already be torn down or redirected
        with self._lock:
            losses = list(self._losses)
            step, target, loss = self.step, self.target, self.loss
            round_no = self.round
        if step or target or losses:
            summary = Text()
            summary.append(f"Round {round_no} · ", style="dim")
            summary.append(f"{_fmt_int(step)} / {_fmt_int(target)} steps", style="bold")
            if loss is not None:
                summary.append(f" · last loss {loss:.4f}", style="yellow")
            self.console.print(Panel(summary, title="CrowdGPT session summary", box=rich_box.ROUNDED, border_style="cyan"))

def _tui_enabled(args):
    if getattr(args, "no_tui", False):
        return False
    if not _RICH_OK:
        return False
    if getattr(args, "tui", False):
        return True
    if getattr(args, "debug", False):
        return False
    if os.environ.get("TERM", "").lower() in ("dumb", "unknown"):
        return False
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False

_HEADLESS_EXIT_MESSAGES = {
    2: "Authentication failed or no saved session. Run --login, pass --user/--password, or sign in with the desktop app.",
    3: "Backend setup failed.",
    5: "Could not fetch task metadata from the coordinator.",
    6: "The coordinator rejected this client's architecture.",
}

def render_client_html(template, server=None, *, updates_managed=False):
    """Fill the dashboard template with release metadata and the selected coordinator.
    updates_managed: a launcher owns updates (--no-update), so the page shows that instead of the update choices."""
    if server is not None:
        template = template.replace(f'value="{DEFAULT_SERVER}"', f'value="{_html_escape(server)}"')
    return template.replace("__LOGO__", LOGO_URI_LIGHT).replace("__LOGO_DARK__", LOGO_URI_DARK).replace("__VERSION__", CLIENT_VERSION).replace("__UPDATE_MODE__", "managed" if updates_managed else _update_mode())

# Stands in for localStorage in the desktop window, where pywebview's private mode drops it on exit: starts
# from the saved settings and sends changes to Api.set_ui_pref, one at a time so the last one wins.
# Other keys last as long as the page.
_UI_PREFS_SHIM = (
    "<script>(function(){var saved=%s,keys=%s,mem=new Map(Object.entries(saved)),queue=[],busy=false;"
    "function flush(){var api=window.pywebview&&window.pywebview.api;"
    "if(busy||!queue.length||!api||!api.set_ui_pref)return;"
    "busy=true;var c=queue.shift(),next=function(){busy=false;flush()};"
    "try{Promise.resolve(api.set_ui_pref(c[0],c[1])).then(next,next)}catch(e){next()}}"
    "function put(k,v){if(v===null)mem.delete(k);else mem.set(k,v);if(keys.indexOf(k)>=0){queue.push([k,v]);flush()}}"
    "var store={getItem:function(k){return mem.has(k)?mem.get(k):null},"
    "setItem:function(k,v){put(k,String(v))},removeItem:function(k){put(k,null)}};"
    "Object.defineProperty(window,'localStorage',{value:store,configurable:true});"
    "window.addEventListener('pywebviewready',flush)})();</script>"
)

def render_gui_html(html):
    """client.html for the desktop window: html has its placeholders filled already; the saved appearance
    settings go before the page's first script."""
    # "<" escaped: saved text can't close the script element
    shim = _UI_PREFS_SHIM % (json.dumps(_load_ui_prefs()).replace("<", "\\u003c"), json.dumps(sorted(UI_PREF_KEYS)))
    m = re.search(r"<script", html, re.IGNORECASE)
    at = m.start() if m else len(html)
    return html[:at] + shim + html[at:]

def _import_crowd_web():
    """Import the web UI module on demand: the updater ships only client.py and client.html."""
    try:
        import crowd_web
    except ImportError as err:
        raise RuntimeError("the web UI needs crowd_web.py next to client.py: reinstall or update CrowdGPT") from err
    return crowd_web


def parse_args():
    p = argparse.ArgumentParser(prog="client.py", description="CrowdGPT client. Runs GUI by default; use --headless for SSH/servers.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--headless", action="store_true", help="no window; train in the terminal")
    p.add_argument("--register", action="store_true", help="create an account, save the session, and exit")
    p.add_argument("--login", action="store_true", help="log in with --user, save the session, and exit")
    p.add_argument("--server", default=DEFAULT_SERVER, help="coordinator URL")
    p.add_argument("--user", default=None, help="username")
    p.add_argument("--email", default=None, help="email for --register (or env CROWDGPT_EMAIL)")
    p.add_argument("--password", default=None, help="password (or env CROWDGPT_PASSWORD)")
    p.add_argument("--token", default=None, help="auth token (or env CROWDGPT_TOKEN)")
    p.add_argument("--anon", action="store_true", help="train without an account")
    p.add_argument("--backend", default=None, choices=["auto", "cpu", "cuda", "rocm", "mps", "xpu", "directml"])
    p.add_argument("--vram-gb", type=float, default=0.0,
                   help="max VRAM to use in GB (0 = auto); 2 or less turns on the low-VRAM mode on CUDA")
    p.add_argument("--gpu", type=int, metavar="N", default=os.environ.get("CROWDGPT_GPU", "").strip() or None,
                   help="train on GPU N only (CUDA/ROCm/XPU index) as a device of its own, so one install can run "
                        "one process per GPU (or env CROWDGPT_GPU)")
    p.add_argument("--gpus", default=os.environ.get("CROWDGPT_GPUS", "").strip() or None, metavar="SPEC",
                   help="train across multiple local GPUs in ONE pool slot via micro-batch parallelism "
                        "(e.g. '0,1' or 'all', or env CROWDGPT_GPUS)")
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--no-tokenizer", action="store_true")
    p.add_argument("--no-update", action="store_true", help="skip update checks (or env CROWDGPT_NO_UPDATE=1)")
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--paradigm", default=os.environ.get("CROWDGPT_PARADIGM", ""),
                   choices=("", "backprop", "solo", "relora", "dust", "mosaic"),
                   help="v2 training paradigm (default backprop; per-paradigm knobs are env vars)")
    p.add_argument("--diloco-inner", type=int,
                   default=int(os.environ.get("CROWDGPT_DILOCO_INNER", "0") or 0),
                   help="DiLoCo inner steps per outer round (0 = sync every round, v1 behaviour)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--tui", action="store_true", help="force the full-screen terminal dashboard in headless mode")
    p.add_argument("--no-tui", action="store_true", help="use plain log lines instead of the dashboard")
    p.add_argument("--doctor", action="store_true", help="run read-only environment diagnostics and exit")
    p.add_argument("--json", action="store_true", help="with --doctor, print the report as JSON")
    p.add_argument("--web", action="store_true", help="serve the client UI over HTTP")
    p.add_argument("--no-browser", action="store_true", help="with --web on a desktop, don't open the browser")
    p.add_argument("--web-autostart", action=argparse.BooleanOptionalAction, default=None,
                   help="with --web, start training after login (or env CROWDGPT_WEB_AUTOSTART; default on with --headless)")
    p.add_argument("--web-host", default=None, help="web UI bind address (or env CROWDGPT_WEB_HOST; default 127.0.0.1)")
    p.add_argument("--web-port", type=int, default=None, help="web UI port (or env CROWDGPT_WEB_PORT; default 8765)")
    p.add_argument("--web-auth", default=None, help="web UI auth mode: auto, token or none (or env CROWDGPT_WEB_AUTH; default auto)")
    p.add_argument("--web-token", default=None, help="fixed web UI token, 16+ characters (or env CROWDGPT_WEB_TOKEN)")
    p.add_argument("--version", action="version", version=f"crowdgpt-client {CLIENT_VERSION}")
    args = p.parse_args()
    # The Docker entrypoint turns CROWDGPT_NO_UPDATE=1 into --no-update; read it here too for installs outside Docker.
    if _no_update_env(): args.no_update = True
    if getattr(args, "paradigm", ""): os.environ["CROWDGPT_PARADIGM"] = str(args.paradigm)
    os.environ["CROWDGPT_DILOCO_INNER"] = str(int(getattr(args, "diloco_inner", 0) or 0))
    if args.json and not args.doctor:
        p.error("--json requires --doctor")
    if args.gpu is not None and args.gpus is not None:
        p.error("--gpu and --gpus cannot be combined")
    if args.gpu is not None:
        if args.gpu < 0: p.error("--gpu must be 0 or more")
        if not (args.headless or args.web or args.doctor or args.register or args.login):
            p.error("--gpu (or CROWDGPT_GPU) needs --headless or --web; the window has its own GPU selector")
        if args.backend in ("cpu", "mps", "directml"): p.error(f"--gpu picks a CUDA, ROCm or XPU device, not --backend {args.backend}")
        # One web UI per worker: without --web-port or CROWDGPT_WEB_PORT, GPU N listens on 8765 + N.
        if args.web and args.web_port is None and not os.environ.get("CROWDGPT_WEB_PORT", "").strip(): args.web_port = 8765 + args.gpu
    if args.gpus is not None:
        try:
            _parse_gpus_spec(args.gpus)
        except ValueError as err:
            p.error(str(err))
        if not (args.headless or args.web or args.doctor or args.register or args.login):
            p.error("--gpus (or CROWDGPT_GPUS) needs --headless or --web")
        if args.backend in ("cpu", "mps", "directml"):
            p.error(f"--gpus picks CUDA, ROCm or XPU devices, not --backend {args.backend}")
    return args

def _headless_emit(verbose=False):
    _last = {"prog": 0.0, "last_stats": 0.0}
    def emit(ev, data):
        if ev == 'log': log.info(str(data))
        elif ev == 'status': log.info(f"[status] {data}")
        elif ev == 'stats':
            now = time.time()
            if now - _last["last_stats"] < 10.0: return
            _last["last_stats"] = now
            log.info(f"[train] step {data.get('step')}/{data.get('target')} loss={data.get('loss', 0):.4f} tps={data.get('tps', 0):.0f} left={data.get('time_left', 0):.0f}m")
        elif ev == 'cal_stats': log.info(f"[cal] step {data.get('step')}/{data.get('total')} loss={data.get('loss', 0):.4f}")
        elif ev == 'model_preview':
            for c in data.get('cards', []): log.info(f"[preview] {str(c.get('context', ''))[-40:]!r} → pred={c.get('pred')!r} target={c.get('target')!r} {'✓' if c.get('match') else '✗'}")
        elif ev == 'overlay_progress':
            now = time.time()
            if now - _last["prog"] < 5.0: return
            _last["prog"] = now
            done = data.get('done', 0) / (1024 * 1024); total = data.get('total', 0) / (1024 * 1024)
            pct = 100.0 * done / total if total > 0 else 0.0
            log.info(f"[progress] {pct:.1f}% ({done:.0f}/{total:.0f} MB)")
        elif verbose: log.debug(f"[{ev}] {data}")
    return emit

def _install_stop_signal_handlers(stop_event, on_stop=None):
    """First SIGINT/SIGTERM requests a graceful stop; a second one hard-exits.

    No logging from the handler: logging can block on locks held by the thread
    the signal interrupted, which is exactly how the old handler ended up
    ignoring repeated Ctrl-C presses.
    """
    seen = []
    def _on_signal(signum, frame):
        if seen:
            try: signal.signal(signum, signal.SIG_DFL)
            except (ValueError, OSError): pass
            os._exit(130)
        seen.append(signum)
        if on_stop is not None:
            try: on_stop()
            except Exception: pass
        stop_event.set()
    for sig_name in ("SIGINT", "SIGTERM"):
        s = getattr(signal, sig_name, None)
        if s is not None:
            try: signal.signal(s, _on_signal)
            except (ValueError, OSError): pass
    return _on_signal

def run_headless(args):
    dashboard = None
    if _tui_enabled(args):
        try:
            username = args.user
            if not username and AUTH_TOKEN_FILE.exists():
                try:
                    username = json.loads(AUTH_TOKEN_FILE.read_text()).get("username")
                except Exception:
                    username = None  # corrupt token file; normal auth handling will decide
            dashboard = TerminalDashboard()
            if getattr(getattr(dashboard, "console", None), "legacy_windows", False) and not getattr(args, "tui", False):
                log.warning("Legacy Windows console detected; using plain logs. Use Windows Terminal or enable VT processing for the dashboard.")
                dashboard = None
            if dashboard is not None:
                dashboard.update_context(username=username or "saved session", server=args.server)
                dashboard.start()
        except Exception as exc:
            log.warning(f"Terminal dashboard unavailable ({exc}); using plain logs.")
            dashboard = None
    if dashboard is None:
        return _run_headless(args, _headless_emit(verbose=args.debug))

    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    root.handlers = [_DashboardLogHandler(dashboard), *[h for h in old_handlers if isinstance(h, _ClientFileLog)]]
    root.setLevel(logging.DEBUG if args.debug else old_level)
    control = HeadlessRunControl(dashboard)
    rc = 1
    try:
        if not dashboard.bind_controls(control.toggle, control.request_quit, control.toggle_stop_after_current):
            log.info("Keyboard controls unavailable; use Ctrl+C to quit.")
        rc = _run_headless(args, dashboard.emit, dashboard, control)
        return rc
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)
        dashboard.stop()
        if rc:
            log.error(_HEADLESS_EXIT_MESSAGES.get(rc, f"Headless run failed (exit {rc})."))

def _run_headless(args, emit, dashboard=None, control=None):
    control = control or HeadlessRunControl(dashboard)
    password = args.password or os.environ.get("CROWDGPT_PASSWORD"); token = args.token or os.environ.get("CROWDGPT_TOKEN")
    if args.anon: auth_token = None
    elif token: auth_token = token
    elif args.user and password:
        auth_token, err = do_login(args.server, args.user, password)
        if not auth_token: log.error(f"[auth] login failed: {err}"); return 2
    elif args.user:
        log.error("[auth] --user requires --password or CROWDGPT_PASSWORD.")
        return 2
    else:
        auth_token = None
        try:
            if AUTH_TOKEN_FILE.exists():
                saved = json.loads(AUTH_TOKEN_FILE.read_text())
                saved_server = (saved.get("server") or "").rstrip("/")
                if saved_server and saved_server == args.server.rstrip("/"):
                    auth_token = saved.get("token")
        except Exception: pass
        if not auth_token:
            log.error("[auth] no saved session for this server; run --login, --register or pass --user/--password.")
            return 2

    selected = args.backend if args.backend and args.backend != "auto" else None
    if selected is None and _GPU_PIN is None:   # a --gpu worker ignores the window's saved backend: it trains on its GPU
        bf = CHECKPOINT_DIR / "selected_backend.json"
        try:
            if bf.exists():
                saved = json.loads(bf.read_text()).get("backend")
                if saved and get_available_backends().get(saved, False): selected = saved
        except Exception: pass
    if selected is None: selected = get_best_default_backend()

    try: _do_backend_setup(selected, args.vram_gb, emit)
    except Exception: return 3
    if dashboard: dashboard.update_context(backend=selected)

    if not args.no_tokenizer: _load_tokenizer_worker()
    stop_event = control.halt_event
    sac = getattr(control, "stop_after_current_event", None)
    if sac is None: sac = control.stop_after_current_event = threading.Event()
    _install_stop_signal_handlers(stop_event, lambda: control.request_quit(announce=False))

    if args.dry_run:
        try: md = fetch_task_metadata(args.server, {"Authorization": f"Bearer {auth_token}"} if auth_token else {}, stop_event, emit)
        except AuthRejected: return 2
        except CoordinatorRejected: return 7
        if md is None: return 5
        return 0

    max_rounds = args.rounds if args.rounds and args.rounds > 0 else 0; round_count = 0
    while not control.quit_event.is_set():
        if control.pause_event.is_set():
            control.wait_while_paused()
            if control.quit_event.is_set(): break
            continue
        if sac.is_set(): log.info("⏹ Stopping as requested (stop after current task)."); break
        if not _gpu_preflight(args.vram_gb, stop_event, emit): break
        round_count += 1; apply_vram_override(args.vram_gb)
        log.info(f"Round {round_count}" + (f"/{max_rounds}" if max_rounds else ""))
        try: run_single_round_wrapper(args.server, auth_token, stop_event, emit, stop_after=sac)
        except AuthRejected: return 2
        except CoordinatorRejected:
            _join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None)); return 7   # let an earlier round's upload finish; if the user quit, wait at most 15s (a second Ctrl+C force-quits)
        except CohortAbort as e:
            if isinstance(e, CohortKernelAbort):
                emit('log', f"⚠️ {e}")
                round_count -= 1
                stop_event.wait(timeout=10.0)
                continue
            if isinstance(e, CohortMemoryAbort) and _low_vram_fallback_ok():
                emit('log', f"⚠️ {e} Switching to the low-VRAM mode (VRAM ≤ {LOW_VRAM_GB:g} GB) for the next round.")
                args.vram_gb = LOW_VRAM_GB
                try: _do_backend_setup(selected, args.vram_gb, emit)
                except Exception: return 3
                round_count -= 1
                stop_event.wait(timeout=10.0)
                continue
            emit('log', f"Training stopped: {e}")
            _join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
            return 6
        except ArchIncompatible: return 6
        except KeyboardInterrupt:
            if control.quit_event.is_set():
                break
            if control.pause_event.is_set():
                control.wait_while_paused()
                if control.quit_event.is_set():
                    break
                continue
            control.request_quit()
            break
        except Exception as e:
            import traceback; log.error(f"Round failed: {e}"); log.error(traceback.format_exc()[-2000:])

        if control.quit_event.is_set(): break
        if sac.is_set(): log.info("⏹ Stopping after the current task (as requested)."); break
        if control.pause_event.is_set():
            control.wait_while_paused()
            if control.quit_event.is_set(): break
            continue
        if max_rounds and round_count >= max_rounds: break
        if not args.no_update: _check_updates_between_rounds(emit, lambda: stop_event.is_set() or sac.is_set())
        if control.quit_event.is_set(): break
        for _ in range(100):
            if stop_event.is_set() or sac.is_set(): break
            stop_event.wait(0.1)
    # normal end of the run: the last round's upload must finish however long it takes; on quit wait at most 15s
    _join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
    return 0

_STALL_FH = None

def _start_stall_watchdog(limit_s: float = 8.0):
    """If the whole Python process stops for `limit_s` seconds (what makes the Windows window say "Not responding":
    something holds the GIL, e.g. CUDA initialisation or a driver call), write every thread's stack to
    checkpoints/stall_trace.log. faulthandler's timer runs in C and needs no GIL, so it fires even then.
    A heartbeat thread re-arms it every second; CROWDGPT_STALL_TRACE=0 disables it."""
    global _STALL_FH
    if os.environ.get("CROWDGPT_STALL_TRACE", "1") == "0": return
    try:
        import faulthandler
        _state_dir().mkdir(parents=True, exist_ok=True)
        _STALL_FH = open(_state_dir() / "stall_trace.log", "a", buffering=1)
        def _beat():
            while True:
                try:
                    # Also armed during the startup warm-up: the child-process wait releases the GIL, so a
                    # dump there is a real stall, and it is exactly where the "Not responding" freeze happens.
                    faulthandler.dump_traceback_later(limit_s, repeat=False, file=_STALL_FH)
                except Exception: return
                time.sleep(1.0)
        threading.Thread(target=_beat, daemon=True, name="stall-watchdog").start()
    except Exception as e: log.warning(f"[ui] stall watchdog unavailable: {e}")

def _prewarm_gpu(api):
    """Warm the driver in a CHILD process. Doing it in-process — even on a worker
    thread — holds the GIL through CUDA init / PTX JIT and freezes the WinForms
    pump. The child fills the shared on-disk kernel cache, so this process's
    later CUDA init is fast. CROWDGPT_PREWARM_GPU=0 disables it."""
    if os.environ.get("CROWDGPT_PREWARM_GPU", "1") == "0":
        return
    if _GUI_MODE:
        hw_probe(warm=True)
        return
    try:
        if not torch.cuda.is_available():
            return
        dev, be = detect_training_backend(getattr(api, "selected_backend", None))
        if be not in ("CUDA", "ROCM"):
            return
        t0 = time.time()
        with torch.cuda.device(dev):
            a = torch.zeros(16, 16, device=dev); float((a @ a).sum().item()); del a
        torch.cuda.empty_cache()
        log.info(f"[gpu] ready in {time.time() - t0:.1f}s")
    except Exception as e:
        log.warning(f"[gpu] pre-warm skipped: {e}")


def _valid_client_html(text):
    """An HTML page carrying the placeholders the updater validates."""
    return "<html" in text[:500].lower() and all(p in text for p in ("__LOGO__", "__LOGO_DARK__", "__VERSION__"))

def _fetch_signed_client_html():
    """This release's client.html from main, only when the signed manifest pins this exact version.

    The page drives the client through its JS API, so a replacement must be verified the way the
    updater verifies one: against the sha256 in the signed manifest. Raises ValueError otherwise."""
    version, _hash_py, hash_html = _fetch_remote_version()
    if version != CLIENT_VERSION:
        raise ValueError(f"no signed client.html for {CLIENT_VERSION} (signed release: {version or 'unavailable'})")
    response = requests.get(HTML_URL, timeout=20); response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != hash_html:
        raise ValueError("client.html on main does not match the signed release")
    return response.content.decode("utf-8")

def _load_client_html_template():
    """client.html next to this file, restored from the signed release first if missing; None
    (logged) when it can't be loaded or lacks the placeholders the updater validates."""
    html_path = Path(__file__).resolve().parent / "client.html"
    tmp_html = html_path.with_name(html_path.name + ".new")

    try:
        if not html_path.is_file():
            downloaded_html = _fetch_signed_client_html()
            if not _valid_client_html(downloaded_html): raise ValueError("Downloaded client.html failed validation")
            try: tmp_html.write_text(downloaded_html, encoding="utf-8"); os.replace(str(tmp_html), str(html_path))
            finally:
                try: tmp_html.unlink(missing_ok=True)
                except OSError: pass
        html_template = html_path.read_text(encoding="utf-8")
        if not _valid_client_html(html_template): raise ValueError("Local client.html is invalid")
    except Exception as e:
        log.error(f"Could not load/download {html_path}: {e}"); return None
    return html_template

def _open_web_browser(args, url):
    """On a desktop, --web shows the UI in the default browser instead of the window."""
    if args.headless or args.no_browser: return
    try: opened = webbrowser.open(url)
    except webbrowser.Error: opened = False
    if not opened: log.warning(f"[web] couldn't open a browser; open {url}")

def _apply_cli_settings(api, args):
    """Server, round cap, update switch, backend and VRAM limit from the CLI. They win over the saved choices for this
    run only; an unset --backend or --vram-gb keeps the saved one."""
    api.server_url = args.server
    api.max_rounds = args.rounds if args.rounds and args.rounds > 0 else 0
    api.no_update = bool(args.no_update)
    api.no_tokenizer = bool(args.no_tokenizer)
    if args.backend: api.selected_backend = args.backend
    elif _GPU_PIN is not None: api.selected_backend = "auto"   # likewise: not a CPU/MPS choice saved by the window
    if args.vram_gb > 0: api.vram_gb = args.vram_gb

def run_web(args, stop_event=None):
    """Serve the client UI over HTTP until SIGINT/SIGTERM (or stop_event), then stop training, wait
    for it and its upload, and stop the server. CLI credentials log in; training starts only with autostart."""
    cw = _import_crowd_web()
    try: cfg, token = cw.prepare_web(args, os.environ, WEB_TOKEN_FILE)
    except ValueError as e: log.error(f"[web] {e}"); return 2
    html_template = _load_client_html_template()
    if html_template is None: return 4

    _load_hw_cache()
    api = Api(); _apply_cli_settings(api, args)
    if not args.no_tokenizer: start_tokenizer_loader()
    _start_stall_watchdog()
    server, open_url = cw.start_web(api, cfg, token, render_client_html(html_template, args.server, updates_managed=args.no_update),
                                    (cw.cli_credentials(args, os.environ), api._saved, do_login))
    _dash_start(api)                                             # the overview's data, as in the window
    _start_hw_warmup(api, not (args.no_update or args.headless))  # headless: main() already checked
    _open_web_browser(args, open_url)

    stop_event = stop_event or threading.Event()
    _install_stop_signal_handlers(stop_event)
    while not stop_event.wait(1.0): pass                       # a timeout keeps Ctrl+C responsive on Windows
    api.stop()                                                   # compose allows 2 min: 90 s + 15 s + the server
    if api.thread is not None: api.thread.join(timeout=90.0)
    _join_upload(timeout=15.0)
    server.stop()                                                # last, so browsers still see stopped/idle
    return 0

def _pick_runner(args):
    """--web serves the UI over HTTP (with or without --headless, no TUI); else headless or the window."""
    if args.web: return run_web
    return run_headless if args.headless else run_gui

_UI_STATE_JS = ("(function(){var l=document.getElementById('view-login');"
                "return (l&&l.classList.contains('active')?'L':'-')+'|'+"
                "((window.pywebview&&window.pywebview.api)?'B':'-');})()")

def _ui_session_gap(js_result, has_session):
    """What a live page needs when Python holds a signed-in session but the page may not know it.

    'restore': the page shows the login form although the client is signed in (the web view reset itself,
               e.g. WebKitGTK recovering its web process): replay the login event.
    'reload':  the same, and the pywebview bridge is gone too (the login button does nothing): reload the page.
    None:      nothing to do."""
    if not has_session or not isinstance(js_result, str) or not js_result.startswith("L"): return None
    return "restore" if js_result.endswith("B") else "reload"

def _start_ui_health_watchdog(window, html_getter, api):
    """Linux/WebKitGTK: the web process can die or lose its surface after hours (the window turns white and
    stays white). Probe the page every few seconds; two failed probes in a row reload it and restore the
    dashboard state. CROWDGPT_UI_WATCHDOG=0 disables it."""
    if not sys.platform.startswith("linux") or os.environ.get("CROWDGPT_UI_WATCHDOG", "1") == "0": return
    def _probe():
        box = {}
        def _run():
            try: box["r"] = window.evaluate_js("document.readyState + '|' + (document.body ? document.body.children.length : 0)")
            except Exception as e: box["e"] = e
        th = threading.Thread(target=_run, daemon=True); th.start(); th.join(10.0)
        r = box.get("r")
        return isinstance(r, str) and r.startswith("complete") and not r.endswith("|0")
    def _restore():
        try:
            window.load_html(html_getter())
            deadline = time.time() + 20
            while time.time() < deadline:
                time.sleep(1.0)
                if _probe(): break
            if getattr(api, "auth_token", None) or getattr(api, "username", None):
                # Qt (QtWebEngine): after load_html the pywebview bridge is not re-registered ("Registered new object
                # after initialization, existing clients won't be notified!"), so the page shows but its buttons do
                # nothing. Only a new process fixes that: restart and resume (the same path an update uses).
                box = {}
                def _bridge():
                    try: box["r"] = window.evaluate_js(_UI_STATE_JS)
                    except Exception: pass
                th = threading.Thread(target=_bridge, daemon=True); th.start(); th.join(10.0)
                if isinstance(box.get("r"), str) and box["r"].endswith("-"):
                    n = int(os.environ.get("CROWDGPT_UI_RESTARTS", "0") or 0)
                    if n < 2:
                        os.environ["CROWDGPT_UI_RESTARTS"] = str(n + 1)
                        try: api.emit('log', "[ui] the window lost its link to the client after the reload; restarting the client and resuming training.")
                        except Exception: pass
                        log.warning("[ui] pywebview bridge missing after reload; restarting the client with resume")
                        try: api.stop_event.set()
                        except Exception: pass
                        time.sleep(2.0)
                        _restart_self(resume_training=True)
                api.emit('login_success', {'username': api.username or 'anonymous', 'autologin': True})
            try: api.get_backends()
            except Exception: pass
            if api.thread is not None and api.thread.is_alive():
                api.emit('started', {})
        except Exception as e: log.warning(f"[ui] reload failed: {e}")
    def _loop():
        api._ui_ready.wait(); time.sleep(20.0)
        bad = reloads = gap = 0
        while reloads < 8:
            time.sleep(6.0)
            if _probe():
                bad = 0
                # The page is alive but may be sitting on the login form over a session that is still signed in and
                # training (it reset itself). Two checks in a row (about 12 s) before acting.
                box = {}
                def _state():
                    try: box["r"] = window.evaluate_js(_UI_STATE_JS)
                    except Exception: pass
                th = threading.Thread(target=_state, daemon=True); th.start(); th.join(10.0)
                has = bool(getattr(api, "auth_token", None) or getattr(api, "username", None))
                what = _ui_session_gap(box.get("r"), has)
                gap = gap + 1 if what else 0
                if gap >= 2:
                    gap = 0; reloads += 1
                    log.warning(f"[ui] page shows the login form while signed in ({what}); putting the session back ({reloads}/8)")
                    try: api.emit('log', "[ui] the window went back to the login form; restoring your session. Training was not interrupted.")
                    except Exception: pass
                    if what == "reload": _restore()
                    else:
                        try:
                            api.emit('login_success', {'username': api.username or 'anonymous', 'autologin': True})
                            api.get_backends()
                            if api.thread is not None and api.thread.is_alive(): api.emit('started', {})
                        except Exception as e: log.warning(f"[ui] restore failed: {e}")
                continue
            bad += 1
            if bad >= 4:
                reloads += 1; bad = 0
                log.warning(f"[ui] web view unresponsive/blank - reloading it ({reloads}/8)")
                try: api.emit('log', f"[ui] the window stopped responding; reloading it ({reloads}/8). Your session and training are kept.")
                except Exception: pass
                _restore()
    threading.Thread(target=_loop, daemon=True, name="ui-health").start()

def _load_hw_cache():
    """Fill the backend cache from the last hardware probe on disk, so the page lists backends at once."""
    cached = _hw_cache_load()
    if cached:
        _HW_PROBE["data"] = cached
        _BACKEND_CACHE.update(available=dict(cached.get("available") or {"cpu": True}),
                              gpus=list(cached.get("gpus") or []),
                              preferred=cached.get("preferred") or "cpu")

def _hw_warmup(api, check_updates):
    """Probe the hardware and check for an update. The heavy part is a CHILD
    process, so this thread only waits on a pipe (GIL released) and the UI stays live."""
    _WARMUP["active"] = True
    try:
        _probe_backends_now(api)
    except Exception as e:
        log.warning(f"[hw] startup probe skipped: {e}")
    try:
        if check_updates and not _upload_active():
            _m = _update_mode()
            if _m == "ask": _offer_update(api.emit)
            elif _m == "auto" and check_for_update():
                log.info("[update] new version staged; it applies at the next round boundary")
    except Exception:
        pass
    _WARMUP["active"] = False

def _start_hw_warmup(api, check_updates):
    threading.Thread(target=_hw_warmup, args=(api, check_updates), daemon=True, name="hw-warmup").start()

def _close_after_upload(api, window):
    """pywebview closing handler. The uploader is a daemon thread, so closing the window while a
    finished round uploads would kill it and lose the round: keep the window until the upload has
    landed, then close it. A second close quits at once."""
    closing = threading.Event()

    def drain():
        api.stop()
        api.emit('log', "Finishing the upload before closing. Close the window again to quit now.")
        _join_upload()
        window.destroy()

    def on_closing():
        if closing.is_set() or not _upload_active():
            return True
        closing.set()
        threading.Thread(target=drain, daemon=True, name="close-after-upload").start()
        return False
    return on_closing

def run_gui(args):
    global _GUI_MODE, ICON_PATH, WINDOWS_ICO_PATH
    if not _WEBVIEW_OK:
        log.error(f"GUI unavailable: {_WEBVIEW_ERR}"); return 4
    _GUI_MODE = True
    ICON_PATH, WINDOWS_ICO_PATH = _find_best_icon()
    # Every pywebview event re-enters Python on the UI thread. A 5 ms GIL slice
    # lets a Python-heavy worker monopolise it; 0.5 ms keeps the pump responsive
    # at no measurable cost to training (torch ops release the GIL anyway).
    try:
        sys.setswitchinterval(0.0005)
    except Exception:
        pass
    # Load triton before the window exists. Qt WebEngine pulls Mesa (libgallium / lavapipe) into the
    # process, and with it the system libLLVM.so. libtriton.so carries its own static LLVM; dlopen'd
    # after the system one, its static initialisers bind to the wrong LLVM and glibc aborts with
    # "free(): invalid pointer" the first time training imports triton. Loaded first, both coexist.
    if sys.platform.startswith("linux"):
        try:
            import triton  # noqa: F401
        except Exception:
            pass
    _load_hw_cache()
    api = Api()
    api.server_url = args.server
    api.no_update = bool(args.no_update)
    api.no_tokenizer = bool(getattr(args, "no_tokenizer", False))   # callers may pass a partial namespace
    _start_stall_watchdog()
    kwargs = {"js_api": api, "width": 1000, "height": 720, "min_size": (320, 240)}

    html_template = _load_client_html_template()
    if html_template is None: return 4

    html_out = render_client_html(html_template, args.server, updates_managed=args.no_update)
    # Private on purpose: pywebview builds window.pywebview.api by walking every public attribute of the
    # js_api object. A public Window led it into the native WinForms form, whose property reads from that
    # thread could wedge the start ("not responding", no "page loaded").
    window = _create_window_safe("CrowdGPT", render_gui_html(html_out), kwargs); api._window = window
    api._add_sink(PywebviewSink(window, api._ui_ready))
    _dash_start(api)
    if not args.no_update: _idle_update_start(api)
    _start_ui_health_watchdog(window, lambda: render_gui_html(html_out), api)

    def _on_loaded():
        try: startup()
        except Exception: pass
        api._mark_ui_ready()
        _start_hw_warmup(api, not args.no_update)

    subscribed = False
    for attr_chain in (("events", "loaded"), ("loaded",)):
        try:
            obj = window
            for a in attr_chain: obj = getattr(obj, a)
            obj += _on_loaded
            subscribed = True
            break
        except Exception: continue
    if not subscribed:
        log.warning("[ui] No 'loaded' event available; using fallback thread.")
        threading.Thread(target=lambda: (time.sleep(3.0), _on_loaded()), daemon=True).start()
    if sys.platform == "win32":
        def _icon_retry():
            for delay in (0.4, 1.2, 3.0):
                time.sleep(delay)
                try: apply_windows_icon(window)
                except Exception: pass
        threading.Thread(target=_icon_retry, daemon=True, name="icon-retry").start()
    icon_kwargs = _start_icon_kwargs()
    if icon_kwargs:
        # A TypeError from a partially-initialised start() must never lead to a
        # second start(): that wedges the message loop for good.
        try:
            import inspect
            if "icon" not in inspect.signature(webview.start).parameters:
                icon_kwargs = {}
        except Exception:
            icon_kwargs = {}
    try: window.events.closing += _close_after_upload(api, window)
    except AttributeError: pass                # a pywebview without the event closes at once, as before
    webview.start(debug=False, **icon_kwargs)
    return 0


# The desktop UI predates these codes; keep its generic registration message.
_GUI_REGISTER_CODES = {
    "account_conflict": "register_failed",
    "rate_limited": "register_failed",
    "server_error": "register_failed",
}

_REGISTER_ERRORS = {
    "network": "cannot reach the coordinator",
    "username_taken": "that username is already taken",
    "email_taken": "that email is already registered",
    "weak_password": "the password is too weak (use at least 6 characters)",
    "invalid_input": "the username, email, or password was rejected",
    "account_conflict": "that username or email is already registered",
    "rate_limited": "too many attempts; try again later",
    "server_error": "the coordinator had a server error",
    "register_failed": "the coordinator rejected the registration",
}

def run_register(args):
    username = (args.user or "").strip()
    email = (getattr(args, "email", None) or os.environ.get("CROWDGPT_EMAIL") or "").strip()
    password = args.password or os.environ.get("CROWDGPT_PASSWORD")
    if not username:
        log.error("Registration needs --user.")
        return 2
    if not email:
        log.error("Registration needs --email (or CROWDGPT_EMAIL).")
        return 2
    if "@" not in email:
        log.error("Registration email does not look valid.")
        return 2
    if password is None:
        if not sys.stdin.isatty():
            log.error("Registration needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.")
            return 2
        try:
            password = getpass.getpass("Password: ")
            confirm = getpass.getpass("Confirm password: ")
        except (EOFError, KeyboardInterrupt):
            log.error("Registration cancelled.")
            return 130
        if password != confirm:
            log.error("Passwords do not match.")
            return 2
    if len(password) < 6:
        log.error("Password must be at least 6 characters.")
        return 2
    try:
        token, err = do_register(args.server, username, email, password)
    except KeyboardInterrupt:
        log.error("Registration cancelled.")
        return 130
    if not token:
        log.error(f"Registration failed: {_REGISTER_ERRORS.get(err, err or 'unknown error')}.")
        return 1
    try:
        _save_auth_token(args.server, username, token, True)
    except Exception as exc:
        log.warning(f"Account created, but the session could not be saved: {exc}")
        print(f"Registered {username} on {args.server}. Log in with --user/--password next time.")
        return 0
    print(f"Registered {username} on {args.server}. Session saved for headless training.")
    return 0

def run_login(args):
    username = (args.user or "").strip()
    password = args.password or os.environ.get("CROWDGPT_PASSWORD")
    if not username:
        log.error("Login needs --user.")
        return 2
    if password is None:
        if not sys.stdin.isatty():
            log.error("Login needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.")
            return 2
        try:
            password = getpass.getpass("Password: ")
        except (EOFError, KeyboardInterrupt):
            log.error("Login cancelled.")
            return 130
    token, err = do_login(args.server, username, password)
    if not token:
        # do_login reports every non-200 reply as invalid_credentials, including 429 and 5xx.
        reason = "cannot reach the coordinator" if err == "network" else "the coordinator rejected the login"
        log.error(f"Login failed: {reason}.")
        return 1
    try:
        _save_auth_token(args.server, username, token, True)
    except Exception as exc:
        log.error(f"Logged in, but the session could not be saved: {exc}")
        return 1
    print(f"Logged in as {username} on {args.server}. Session saved for headless training.")
    return 0

if __name__ == "__main__":
    args = parse_args()
    if args.debug: logging.getLogger().setLevel(logging.DEBUG)

    if args.no_engram and ENGRAM_ACTIVE:
        os.environ["CROWDGPT_ENGRAM"] = "0"; ENGRAM_ACTIVE = False

    if args.gpu is not None and not (args.register or args.login):
        try: _pin_gpu(args.gpu, args.backend)
        except RuntimeError as e: log.error(f"[gpu] {e}"); sys.exit(2)
    elif args.gpus is not None and not (args.register or args.login):
        try: _pin_multi_gpus(args.gpus, args.backend)
        except (RuntimeError, ValueError) as e: log.error(f"[gpus] {e}"); sys.exit(2)

    if args.doctor:
        sys.exit(run_doctor(args))
    _configure_file_logging()
    if args.register:
        sys.exit(run_register(args))
    if args.login:
        sys.exit(run_login(args))
    if sys.platform == "win32":
        try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Vxtzq.CrowdGPT.1")
        except Exception: pass

    if not args.no_update and args.headless and _update_mode() == "auto":
        try:
            if check_for_update():
                _restart_self()
        except Exception:
            pass

    sys.exit(_pick_runner(args)(args))
