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

import base64
import hashlib
import io
import logging
import re
import shutil
import subprocess
import sys
import time

_DOCTOR_ONLY = __name__ == "__main__" and "--doctor" in sys.argv[1:]
if _DOCTOR_ONLY:
    sys.dont_write_bytecode = True
from pathlib import Path

# pythonw.exe (what CrowdGPT.pyw / the Start-Menu shortcut use) starts with sys.stdout/sys.stderr = None: every print() or
# logging StreamHandler would raise. Give them a sink.
for _n in ("stdout", "stderr"):
    if getattr(sys, _n, None) is None:
        try:
            setattr(sys, _n, open(os.devnull, "w", encoding="utf-8", errors="replace"))  # noqa: SIM115 - process stream
        except Exception:
            pass
import requests

log = logging.getLogger("client")
# crowdgpt.client reads its paths from here, so "next to client.py" keeps meaning what it did
# when the client was this one file.
CLIENT_FILE = Path(__file__)

CLIENT_VERSION = "4.50"
VERSION_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/docs/version.txt"
CLIENT_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/client.py"
HTML_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/client.html"
VERSION_SIG_URL = VERSION_URL + ".sig"

UPDATE_PUBKEYS = [
    "rVmzV5syTbiv3okEACObqUyZDNa1S5iWZHKpTJJs8kc=",
    "ZF5A5Wt9+Gwib8hlPYH0Uqxk+gdhmMadETKy+60NT5A=",
]

_ED_P = 2**255 - 19
_ED_L = 2**252 + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y, sign):
    if y >= _ED_P:
        return None
    x2 = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_P - 2, _ED_P) % _ED_P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_ED_P + 3) // 8, _ED_P)
    if (x * x - x2) % _ED_P:
        x = x * _ED_I % _ED_P
    if (x * x - x2) % _ED_P:
        return None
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
        if s & 1:
            r = _ed_add(r, p)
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
        if len(public_key) != 32 or len(signature) != 64:
            return False
        a, r = _ed_decode(public_key), _ed_decode(signature[:32])
        s = int.from_bytes(signature[32:], "little")
        if a is None or r is None or s >= _ED_L:
            return False
        h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _ED_L
        lhs, rhs = _ed_mul(s, _ED_G), _ed_add(r, _ed_mul(h, a))
        return (lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_P == 0 and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_P == 0
    except Exception:
        return False


# The client's code lives in the crowdgpt/client package next to this file. This file stays the
# entry point and keeps the trust root (release version, signed manifest, self-update), because it
# is what the installer and every already-installed updater fetch by name.
PACKAGE = "crowdgpt"
PACKAGE_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/"
# Which files make up a release is said by its signed manifest alone: besides client.py and
# client.html, one `file <path>: <sha256>` line for each. Its `root: <folder>/` lines name the folders
# the release owns whole: a file in one that the manifest does not list makes a build a development
# one. Nothing outside the listed files and those folders is looked at. This file names no path of
# the release.
# Never part of a release: Python's caches, the copies `--repair` keeps, unfinished writes.
_UNSIGNED = re.compile(r"(^|/)__pycache__/|\.(pyc|bak|new)$")


def _signed_path(p):
    """True when `p` can be a path of a release: relative, plain characters, no empty, "." or ".."
    part, not a cache, copy or unfinished write, and not client.py or client.html (those two have
    their own keys). A root is a folder and ends with "/"."""
    p = p[:-1] if isinstance(p, str) and p.endswith("/") else p
    return (
        isinstance(p, str)
        and re.fullmatch(r"[A-Za-z0-9_./-]+", p) is not None
        and all(s not in ("", ".", "..") for s in p.split("/"))
        and not _UNSIGNED.search(p)
        and p not in ("client.py", "client.html")
    )


def _signed_files_on_disk(base, roots):
    """The files in the folders `roots` (a manifest's `root:` lines) under `base`, as a manifest names them."""
    found = set()
    for r in roots:
        if (base / r).is_dir():
            found.update(f.relative_to(base).as_posix() for f in (base / r).rglob("*") if f.is_file())
    return {f for f in found if not _UNSIGNED.search(f)}


def _parse_version(v):
    try:
        return tuple(int(x) for x in str(v).strip().split("-")[0].split(".")[:4])
    except Exception:
        return (0,)


def _verify_manifest(manifest_bytes, sig_text, pubkeys=None):
    try:
        sig = base64.b64decode(str(sig_text).strip(), validate=True)
    except Exception:
        return False
    for k in UPDATE_PUBKEYS if pubkeys is None else pubkeys:
        try:
            if ed25519_verify(base64.b64decode(k), manifest_bytes, sig):
                return True
        except Exception:
            continue
    return False


def _parse_manifest(manifest_bytes):
    """{"version": ..., "<key>": "<value>" for each other line, "files": {path: sha256}, "roots": (path, ...)}.

    `files` holds the `file <path>: <sha256>` lines, paths in their own case; `roots` the `root:`
    lines, folders ending with "/". A path `_signed_path` refuses, a root that is not a folder, a path
    named twice or a malformed hash raises ValueError: the manifest is refused whole. Clients from
    before these lines read them as keys they do not know, and ignore them.
    """
    lines = [l.strip() for l in manifest_bytes.decode("utf-8").replace("\r\n", "\n").split("\n") if l.strip()]
    m, roots = {"version": lines[0], "files": {}}, []
    for l in lines[1:]:
        if ":" in l:
            k, v = l.split(":", 1)
            if k.startswith("file "):
                path, h = k[5:].strip(), v.strip().lower()
                if not _signed_path(path) or path in m["files"] or not _is_sha256(h):
                    raise ValueError(f"bad manifest line: {l}")
                m["files"][path] = h
            elif k.strip().lower() == "root":
                if not v.strip().endswith("/") or not _signed_path(v.strip()) or v.strip() in roots:
                    raise ValueError(f"bad manifest line: {l}")
                roots.append(v.strip())
            else:
                m[k.strip().lower()] = v.strip()
    m["roots"] = tuple(roots)
    return m


def _is_sha256(h):
    return isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)


# sha256 of each package file, as listed by the signed manifest that was read last, and its roots.
_REMOTE_EXTRA = {}
_REMOTE_ROOTS = []
# [manifest bytes, signature text] of that manifest; empty when the last read failed.
_REMOTE_MANIFEST = []


class _Release(tuple):
    """(version, client.py hash, client.html hash) of a signed release that also carries `manifest`, the
    (bytes, signature) it was read from: this read's own copy, which no other thread's read can change."""

    manifest = ()

    def __new__(cls, values, manifest=()):
        self = super().__new__(cls, values)
        self.manifest = tuple(manifest)
        return self


def _manifest_of(release):
    """The (bytes, signature) `release` was read from, if it holds one that names its own version, else None."""
    manifest = tuple(getattr(release, "manifest", ()) or ())
    try:
        if len(manifest) == 2 and _parse_manifest(manifest[0])["version"] == release[0]:
            return manifest
    except Exception:
        pass
    return None


def _fetch_remote_version():
    """The signed release as a `_Release`, or (None, None, None). The manifest that was read is also kept in
    `_REMOTE_MANIFEST` by one assignment at the end (a failed read empties it the same way); the list is never
    emptied while the network is being read. Whoever installs something takes `release.manifest`, not the list."""
    global _LAST_REFUSAL, _LAST_FAILURE
    _LAST_REFUSAL = ""
    _LAST_FAILURE = ""
    pair = []
    try:
        found = _read_release(pair)
        return _Release(found, pair) if found[0] else found
    finally:
        _REMOTE_MANIFEST[:] = pair


# Why the last read or download of a signed release was refused, in a plain phrase ("" when nothing was). A
# refusal is logged as `Update refused: <reason>` at WARNING; a network error is not a refusal and is logged
# at INFO. "Update now" reads this to tell "no newer release" from "refused".
_LAST_REFUSAL = ""
# Why the last read or download failed on the network (not a refusal): "Update now" says so instead of "up to date".
_LAST_FAILURE = ""


def _refuse(reason):
    global _LAST_REFUSAL
    _LAST_REFUSAL = reason
    log.warning(f"Update refused: {reason}")


# Held while client files are written: an update (`_apply_update`, and so `check_for_update`), a package install
# (`_install_package`) and a `--repair`. A second caller is refused at once ("an update is already in progress",
# INFO) and does nothing; it never waits, so no path can deadlock on it. Re-entrant on purpose: `check_for_update`
# and `_repair` hold it and call `_apply_update`, `_repair` calls `_install_package`.
def _new_update_lock():
    import threading  # not at the top: a start that finds its package in place needs no threads of its own

    return threading.RLock()


_UPDATE_LOCK = _new_update_lock()


def _take_update_lock():
    """True when this caller now holds `_UPDATE_LOCK` (release it); False, with a log line, when another one does."""
    global _LAST_REFUSAL
    if _UPDATE_LOCK.acquire(blocking=False):
        return True
    _LAST_REFUSAL = "an update or repair is already in progress"
    log.info("an update is already in progress; nothing done")
    return False


def _release_files(release):
    """(files, roots) of `release`: the package file list and root folders of the manifest it was read from. A
    release without a manifest (a plain tuple) takes the globals of the last read, as before. Reading the
    release's own manifest keeps a repair or an install on the release it fetched, whatever another read
    (the notice of 'ask', a check between rounds) does to `_REMOTE_EXTRA` and `_REMOTE_ROOTS` meanwhile."""
    manifest = _manifest_of(release) if release is not None else None
    if manifest is not None:
        try:
            m = _parse_manifest(manifest[0])
            return dict(m["files"]), list(m["roots"])
        except Exception:
            pass
    return dict(_REMOTE_EXTRA), list(_REMOTE_ROOTS)


def _read_release(pair):
    none = (None, None, None)
    if not UPDATE_PUBKEYS:
        _refuse("this client holds no update key, so no release can be verified")
        return none
    try:
        rv = requests.get(VERSION_URL, timeout=5)
        rv.raise_for_status()
        rs = requests.get(VERSION_SIG_URL, timeout=5)
        rs.raise_for_status()
    except Exception as e:
        global _LAST_FAILURE
        _LAST_FAILURE = "the release server could not be reached"
        log.info(f"Update check: the signed release could not be read ({e})")
        return none
    try:
        manifest = rv.content
        if not _verify_manifest(manifest, rs.text):
            _refuse("the signature of the release manifest does not verify with the keys in client.py")
            return none
        # m: the manifest as a dictionary, e.g.
        #   {"version": "4.23", "sha256_clientpy": "9f2c...e41a", "sha256_clienthtml": "07b1...c9d0",
        #    "files": {"crowdgpt/client/core/config.py": "5e3c...1b77", ...}}
        # An `expires:` line, which older releases carry, is not read: an old release cannot be
        # installed anyway (only a newer version is), and a date would stop updates, first installs and
        # --repair whenever no release is signed for a while.
        m = _parse_manifest(manifest)
        hash_py, hash_html = m.get("sha256_clientpy", "").lower(), m.get("sha256_clienthtml", "").lower()
        if not (_is_sha256(hash_py) and _is_sha256(hash_html)):
            _refuse("the release manifest does not give a sha256 for both client.py and client.html")
            return none
        # The package files this release is made of, e.g. {"crowdgpt/client/training/rounds.py": "9f2c...e41a"};
        # none in a release from before the package existed.
        _REMOTE_EXTRA.clear()
        _REMOTE_EXTRA.update(m["files"])
        _REMOTE_ROOTS[:] = m["roots"]
        pair[:] = [manifest, rs.text]
        return m["version"], hash_py, hash_html
    except Exception as e:
        _refuse(f"the release manifest could not be read ({e})")
        return none


def _download_new_client(expected_version, expected_hash_py=None, expected_hash_html=None):
    try:
        response = requests.get(CLIENT_URL, timeout=60)
        response.raise_for_status()
        code = response.text
        response = requests.get(HTML_URL, timeout=60)
        response.raise_for_status()
        html = response.text
    except Exception as e:
        global _LAST_FAILURE
        _LAST_FAILURE = "the new client.py or client.html could not be downloaded"
        log.info(f"Update check: could not download client update ({e})")
        return None
    if not (_is_sha256(expected_hash_py) and _is_sha256(expected_hash_html)):
        return _refuse("the release pins no valid sha256 for client.py and client.html")
    if hashlib.sha256(code.encode("utf-8")).hexdigest() != expected_hash_py:
        return _refuse("the downloaded client.py does not match the hash in the signed release")
    if hashlib.sha256(html.encode("utf-8")).hexdigest() != expected_hash_html:
        return _refuse("the downloaded client.html does not match the hash in the signed release")
    try:
        compile(code, "client.py", "exec")
    except Exception as e:
        return _refuse(f"the downloaded client.py does not compile ({e})")
    if not any(m in code for m in (f'CLIENT_VERSION = "{expected_version}"', f"CLIENT_VERSION = '{expected_version}'")):
        return _refuse(f"the downloaded client.py does not say it is version {expected_version}")
    if not html.lstrip().lower().startswith("<!doctype html") and "<html" not in html[:500].lower():
        return _refuse("the downloaded client.html is not an HTML page")
    if not all(ph in html for ph in ("__LOGO__", "__LOGO_DARK__", "__VERSION__")):
        return _refuse("the downloaded client.html lacks its __LOGO__, __LOGO_DARK__ or __VERSION__ placeholders")
    return code, html


_APPLY_ERROR = ""  # why the last `_apply_update` returned False


def _backup(path, backup):
    """Copy `path` to `backup`, dated now: the copy of an old file would otherwise look as old as the file, and
    the 24 h clean-up of stale copies (transfer/hf_cache.py) would take it during the next training round."""
    shutil.copy2(str(path), str(backup))
    try:
        os.utime(str(backup), None)
    except OSError:
        pass


def _apply_update(new_files, manifest=None):
    """Install client.py and client.html, one caller at a time: while another update or a repair is writing
    files, this returns False and changes nothing (see `_UPDATE_LOCK`). The details are in `_apply_update_locked`."""
    if not _take_update_lock():
        return False
    try:
        return _apply_update_locked(new_files, manifest)
    finally:
        _UPDATE_LOCK.release()


def _apply_update_locked(new_files, manifest=None):
    """Install client.py and client.html (the first two of `new_files`). `manifest` is (bytes, signature) of the
    release they were checked against, written as the handoff for the package; a third item of `new_files` can
    carry it, as `_newer_release` returns it. `manifest=None` is the caller's decision that there is no package
    handoff to write (nothing is read from `_REMOTE_MANIFEST`). An update whose handoff cannot be written is not
    installed, and the handoff that was there before stays."""
    global _APPLY_ERROR, _LAST_REFUSAL
    _APPLY_ERROR = ""
    if isinstance(new_files, tuple) and len(new_files) == 3 and isinstance(new_files[2], tuple):
        new_files, manifest = new_files[:2], new_files[2]
    if not isinstance(new_files, tuple) or len(new_files) < 2 or not all(isinstance(x, str) for x in new_files):
        return False
    base = Path(__file__).resolve().parent
    targets = {
        base / n: c
        for n, c in zip(("client.py", "client.html"), new_files)
        if _file_hash(base / n) != hashlib.sha256(c.encode("utf-8")).hexdigest()
    }  # a file that already is the new one stays: its .bak would be overwritten by itself
    backups, temps, replaced = {}, {}, []
    handoff = {}  # the handoff files as they were, to put back if this update fails after it touched them
    reached_handoff = False  # only then: a call that failed earlier must not undo what another call wrote
    for name in (PENDING_FILE, PENDING_FILE + ".sig"):
        try:
            handoff[name] = (base / name).read_bytes()
        except OSError:
            handoff[name] = None
    try:
        for target, content in targets.items():
            if target.exists():
                backup = target.with_name(target.name + ".bak")
                _backup(target, backup)
                backups[target] = backup
            tmp = target.with_name(target.name + ".new")
            tmp.write_bytes(content.encode("utf-8"))  # as signed: write_text would turn each LF into CRLF on Windows
            if target.exists():
                try:
                    os.chmod(str(tmp), target.stat().st_mode)
                except OSError:
                    pass
            temps[target] = tmp
        for target, tmp in temps.items():
            os.replace(str(tmp), str(target))
            replaced.append(target)
        if manifest:
            reached_handoff = True
            if not _keep_manifest(base, PENDING_FILE, manifest):
                raise OSError(f"the handoff {PENDING_FILE} could not be written")
        return True
    except Exception as e:
        _APPLY_ERROR = str(e)
        _LAST_REFUSAL = f"it could not be installed ({e})"
        log.error(f"Could not apply update: {e}; attempting rollback")
        for name, data in handoff.items() if reached_handoff else ():
            try:
                if data is None:
                    (base / name).unlink(missing_ok=True)
                else:
                    (base / name).write_bytes(data)
            except OSError:
                pass
        for target in reversed(replaced):
            try:
                b = backups.get(target)
                if b is not None and b.exists():
                    os.replace(str(b), str(target))
                elif target.exists():
                    target.unlink()
            except Exception:
                pass
        return False
    finally:
        for tmp in temps.values():
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass


def _newer_release():
    """(version, files) of a newer signed release, downloaded and checked but not installed, or (None, None).
    `files` is (client.py, client.html, manifest): the manifest and signature this very read verified, for the
    handoff. Without one that names the release's own version there is nothing to install."""
    release = _fetch_remote_version()
    remote, hash_py, hash_html = release
    if not remote or _parse_version(remote) <= _parse_version(CLIENT_VERSION):
        return None, None
    manifest = _manifest_of(release)
    if manifest is None:
        _refuse(f"the manifest of release {remote} does not name its own version")
        return None, None
    downloaded = _download_new_client(remote, hash_py, hash_html)
    return (remote, (*downloaded, manifest)) if downloaded else (None, None)


def check_for_update():
    """Install a newer signed release; True when one was installed (the caller restarts). Refused at once, doing
    nothing, while another update or a repair holds `_UPDATE_LOCK`."""
    if not _take_update_lock():
        return False
    try:
        _version, downloaded = _newer_release()
        return bool(downloaded and _apply_update(downloaded))
    finally:
        _UPDATE_LOCK.release()


# True while the update screen's worker thread may restart: it ends only its own thread with sys.exit, and
# the main thread, which holds the window, then shows the last message and leaves (see `finish` below).
_SCREEN_WORKER_RESTARTS = False


def _restart_self(resume_training=False):
    # resume_training=True only when an update lands WHILE training: the new process then logs back in and resumes by itself
    if resume_training:
        os.environ["CROWDGPT_RESUME_TRAINING"] = "1"
    else:
        os.environ.pop("CROWDGPT_RESUME_TRAINING", None)
    python = sys.executable
    script = str(Path(__file__).resolve())
    args = [python, script] + sys.argv[1:]
    if os.name == "nt":
        subprocess.Popen(args, close_fds=True, creationflags=0x00000008)
        # Terminate the old process tree at once: sys.exit on the main thread can leave the old Qt/WebView window
        # alive while the new process opens its own (double the RAM on every update), and in a thread (the
        # training loop, "Update now") it ends only that thread. The one exception is the update screen's worker:
        # it ends only its own thread and the main thread, which holds that window, shows the last message and leaves.
        if _SCREEN_WORKER_RESTARTS:
            sys.exit(0)
        os._exit(0)
    else:
        os.execv(python, args)


# The signed manifest the package was installed from is kept next to it; a checkout has its own in
# docs/. It is the only record of which release the files on disk are: `_ensure_package` reads it to
# decide whether the package belongs to this client.py, and crowdgpt/client/core/package_state.py to
# tell a release from a dev checkout. No version number in the package itself is read.
RELEASE_FILE = PACKAGE + "/release.txt"
_LOCAL_MANIFESTS = (RELEASE_FILE, "docs/version.txt")
# The handoff of an update: the signed manifest of the release `_apply_update` has just installed,
# written next to the new client.py before the restart and removed once RELEASE_FILE is kept. It
# tells the new client.py that it is a release, so a signed release online that looks older (a
# stale cached copy) is waited out instead of being taken for a development build.
PENDING_FILE = PACKAGE + "/release-pending.txt"


def _signed_manifest(base, name, version=CLIENT_VERSION):
    """The signed manifest `name` on disk, parsed, if it is of `version` (None: of any), else None.
    Never raises.

    A file counts only if its signature verifies with the keys embedded in this file.
    """
    try:
        raw = (base / name).read_bytes()
        # A git checkout that converts line ends hands over CRLF; what was signed has LF.
        for manifest in dict.fromkeys((raw, raw.replace(b"\r\n", b"\n"))):
            m = _parse_manifest(manifest)
            if version is not None and m["version"] != version:
                return None  # of another release: not worth verifying
            if _verify_manifest(manifest, (base / (name + ".sig")).read_text(encoding="ascii")):
                return m
    except Exception:
        pass
    return None


def _local_release(base):
    """The signed manifest of this client's version that the files on disk are, parsed, or None."""
    for name in _LOCAL_MANIFESTS:
        m = _signed_manifest(base, name)
        if m is not None:
            return m
    return None


def _keep_manifest(base, name, manifest=None):
    """Write a signed manifest and its signature as `name`: `manifest` is (bytes, signature), by default the one
    read last (`_REMOTE_MANIFEST`). Returns whether it was written; a caller that can do without ignores a False."""
    try:
        manifest, sig = tuple(_REMOTE_MANIFEST) if manifest is None else manifest
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        for target, data in ((name + ".sig", sig.strip().encode("ascii") + b"\n"), (name, manifest)):
            try:
                if (base / target).read_bytes() == data:
                    continue
            except OSError:
                pass
            tmp = base / (target + ".new")
            try:
                tmp.write_bytes(data)
                os.replace(tmp, base / target)
            finally:
                tmp.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def _save_release(base, release=None):
    """Keep the signed manifest the package was just checked against, as RELEASE_FILE and its signature.

    Only the manifest whose pins the install used is kept. A failure to write it is ignored: the
    client still starts, and the next start, finding no manifest of this version, checks the files
    against the signed release again (downloading only those that differ).
    """
    manifest = (_manifest_of(release) if release is not None else None) or tuple(_REMOTE_MANIFEST)
    try:
        if len(manifest) != 2:
            return
        m = _parse_manifest(manifest[0])
        if m["version"] != CLIENT_VERSION or m["files"] != _release_files(release)[0]:
            return
    except Exception:
        return
    _keep_manifest(base, RELEASE_FILE, manifest)
    if _signed_manifest(base, RELEASE_FILE) is not None:  # the handoff is done
        for name in (PENDING_FILE, PENDING_FILE + ".sig"):
            try:
                (base / name).unlink(missing_ok=True)
            except OSError:
                pass


# ---- update screen ----
# `_ensure_package` reports every step to `_package_progress`. A start that finds its package in
# place never gets there, so on a normal start nothing below runs: no import, no window, no port.
# When the package has to be fetched, the steps are printed on the terminal and, where the client
# shows an interface, on a screen in its place: the application window (desktop), or the address the
# web UI will listen on (--web). That screen is the page below, held in this file because nothing
# else is verified yet: it loads nothing from the network or the disk, and its status holds the
# progress and the version only (no path, no account, no error text), with no way to act on the client.
# The page speaks the language of the browser or the system (English, French, Spanish, German or
# Turkish; English otherwise, see `UPD_I18N` in the page). The status keeps its English `text` and
# `reason`, and names each of them with a message key (`key`, `reason_key`) that the page translates;
# a key the page does not know is shown in English.
_UPDATE = {
    "crowdgpt_update": 1,
    "version": CLIENT_VERSION,
    "state": "checking",
    "text": "",
    "key": "",
    "reason": "",
    "reason_key": "",
    "file": 0,
    "files": 0,
    "attempt": 0,
    "attempts": 0,
    "until": 0.0,
}
_UPDATE_SCREEN = {}
_UPDATE_STATUS_PATH = "/crowdgpt-update-status"
_UPDATE_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CrowdGPT</title><style>
:root{--bg:#fff;--card:#fff;--soft:#f0f0ee;--text:#141414;--dim:#46464b;--muted:#76767c;--border:#e7e7e3;--accent:#16a34a;--accent-dim:#15803d;--warn:#b45309;--err:#dc2626}
.dark{color-scheme:dark;--bg:#1a1a1e;--card:#242428;--soft:#2e2e33;--text:#e8e8ec;--dim:#b8b8be;--muted:#888890;--border:#3a3a40;--accent:#22c55e;--accent-dim:#4ade80;--warn:#fbbf24;--err:#f87171}
*{margin:0;padding:0;box-sizing:border-box}html,body{height:100%}
body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;display:flex;align-items:center;justify-content:center}
.card{width:min(440px,90vw);background:var(--card);border:1px solid var(--border);border-radius:8px;padding:24px 26px}
h1{font-size:18px;font-weight:600}h1 .app{color:var(--accent)}
#ver{font-size:12.5px;color:var(--muted);margin-bottom:16px}#status{color:var(--dim);margin-bottom:12px;min-height:21px}
.bar{height:10px;background:var(--soft);border:1px solid var(--border);border-radius:5px;overflow:hidden}
.fill{height:100%;width:0;background:linear-gradient(90deg,var(--accent-dim),var(--accent));transition:width .25s ease}
.bar.indet .fill{width:35%;transition:none;animation:indet 1.15s ease-in-out infinite}.bar.off{visibility:hidden}
@keyframes indet{0%{margin-left:-35%}100%{margin-left:100%}}
#count,#wait{margin-top:10px;font-family:'JetBrains Mono',ui-monospace,Menlo,monospace;font-size:11px;color:var(--muted);min-height:17px}
#wait{color:var(--warn)}#reason{margin-top:6px;font-size:12.5px;color:var(--muted)}.failed #status{color:var(--err)}
</style></head><body><div class="card"><h1><span id="h1a">Updating </span><span class="app">CrowdGPT</span><span id="h1b"></span></h1><div id="ver">&nbsp;</div>
<div id="status">Preparing the update.</div><div class="bar indet" id="bar"><div class="fill" id="fill"></div></div>
<div id="count"></div><div id="wait"></div><div id="reason"></div></div><script>
var UPD_LANGS=['en','fr','es','de','tr'];
var UPD_I18N={
title:{en:"Updating {app}",fr:"Mise à jour de {app}",es:"Actualizando {app}",de:"{app} wird aktualisiert",tr:"{app} güncelleniyor"},
preparing:{en:"Preparing the update.",fr:"Préparation de la mise à jour.",es:"Preparando la actualización.",de:"Update wird vorbereitet.",tr:"Güncelleme hazırlanıyor."},
version:{en:"Version {v}",fr:"Version {v}",es:"Versión {v}",de:"Version {v}",tr:"Sürüm {v}"},
file_of:{en:"File {file} of {files}",fr:"Fichier {file} sur {files}",es:"Archivo {file} de {files}",de:"Datei {file} von {files}",tr:"Dosya {file} / {files}"},
next_try:{en:"Next try in {time} (try {attempt} of {attempts})",fr:"Prochain essai dans {time} (essai {attempt} sur {attempts})",es:"Próximo intento en {time} (intento {attempt} de {attempts})",de:"Nächster Versuch in {time} (Versuch {attempt} von {attempts})",tr:"Sonraki deneme {time} içinde (deneme {attempt}/{attempts})"},
clock_s:{en:"{s} s",fr:"{s} s",es:"{s} s",de:"{s} s",tr:"{s} sn"},
clock_min:{en:"{m} min {s} s",fr:"{m} min {s} s",es:"{m} min {s} s",de:"{m} min {s} s",tr:"{m} dk {s} sn"},
lost:{en:"Waiting for CrowdGPT to answer.",fr:"En attente de la réponse de CrowdGPT.",es:"Esperando la respuesta de CrowdGPT.",de:"Warten auf Antwort von CrowdGPT.",tr:"CrowdGPT'nin yanıt vermesi bekleniyor."},
step_start:{en:"CrowdGPT is getting the files of version {v}.",fr:"CrowdGPT récupère les fichiers de la version {v}.",es:"CrowdGPT está obteniendo los archivos de la versión {v}.",de:"CrowdGPT holt die Dateien der Version {v}.",tr:"CrowdGPT, {v} sürümünün dosyalarını alıyor."},
step_checking:{en:"Checking the new version.",fr:"Vérification de la nouvelle version.",es:"Comprobando la nueva versión.",de:"Neue Version wird geprüft.",tr:"Yeni sürüm kontrol ediliyor."},
step_downloading:{en:"Downloading the update.",fr:"Téléchargement de la mise à jour.",es:"Descargando la actualización.",de:"Update wird heruntergeladen.",tr:"Güncelleme indiriliyor."},
step_writing:{en:"Saving the new files.",fr:"Enregistrement des nouveaux fichiers.",es:"Guardando los archivos nuevos.",de:"Neue Dateien werden gespeichert.",tr:"Yeni dosyalar kaydediliyor."},
step_accelerators:{en:"Installing optional GPU packages for Triton and FLA.",fr:"Installation des paquets GPU facultatifs pour Triton et FLA.",es:"Instalando paquetes opcionales de GPU para Triton y FLA.",de:"Optionale GPU-Pakete für Triton und FLA werden installiert.",tr:"Triton ve FLA için isteğe bağlı GPU paketleri yükleniyor."},
step_waiting:{en:"The update is not finished yet. CrowdGPT will try again by itself.",fr:"La mise à jour n'est pas encore terminée. CrowdGPT réessaiera automatiquement.",es:"La actualización aún no ha terminado. CrowdGPT volverá a intentarlo automáticamente.",de:"Das Update ist noch nicht abgeschlossen. CrowdGPT versucht es automatisch erneut.",tr:"Güncelleme henüz tamamlanmadı. CrowdGPT otomatik olarak yeniden deneyecek."},
step_restarting:{en:"A newer version is available. CrowdGPT is restarting.",fr:"Une version plus récente est disponible. CrowdGPT redémarre.",es:"Hay una versión más reciente. CrowdGPT se está reiniciando.",de:"Eine neuere Version ist verfügbar. CrowdGPT startet neu.",tr:"Daha yeni bir sürüm mevcut. CrowdGPT yeniden başlıyor."},
step_done:{en:"Update finished. CrowdGPT is starting.",fr:"Mise à jour terminée. CrowdGPT démarre.",es:"Actualización terminada. CrowdGPT se está iniciando.",de:"Update abgeschlossen. CrowdGPT startet.",tr:"Güncelleme tamamlandı. CrowdGPT başlıyor."},
step_failed:{en:"The update could not be finished. Start CrowdGPT again later; nothing needs to be repaired.",fr:"La mise à jour n'a pas pu être terminée. Relancez CrowdGPT plus tard ; rien n'a besoin d'être réparé.",es:"No se pudo terminar la actualización. Vuelve a iniciar CrowdGPT más tarde; no hace falta reparar nada.",de:"Das Update konnte nicht abgeschlossen werden. Starte CrowdGPT später erneut; es muss nichts repariert werden.",tr:"Güncelleme tamamlanamadı. CrowdGPT'yi daha sonra yeniden başlatın; herhangi bir onarım gerekmiyor."},
reason_write:{en:"CrowdGPT could not save the new files in its folder (disk full, or no permission to write).",fr:"CrowdGPT n'a pas pu enregistrer les nouveaux fichiers dans son dossier (disque plein ou pas d'autorisation d'écriture).",es:"CrowdGPT no pudo guardar los archivos nuevos en su carpeta (disco lleno o sin permiso de escritura).",de:"CrowdGPT konnte die neuen Dateien nicht in seinem Ordner speichern (Datenträger voll oder keine Schreibberechtigung).",tr:"CrowdGPT yeni dosyaları klasörüne kaydedemedi (disk dolu veya yazma izni yok)."},
reason_download:{en:"A file could not be downloaded. Please check the internet connection.",fr:"Un fichier n'a pas pu être téléchargé. Vérifiez votre connexion internet.",es:"No se pudo descargar un archivo. Comprueba la conexión a internet.",de:"Eine Datei konnte nicht heruntergeladen werden. Bitte prüfe die Internetverbindung.",tr:"Bir dosya indirilemedi. Lütfen internet bağlantısını kontrol edin."},
reason_read:{en:"The download server did not answer, or the new version is not published yet.",fr:"Le serveur de téléchargement n'a pas répondu ou la nouvelle version n'est pas encore publiée.",es:"El servidor de descargas no respondió o la nueva versión aún no está publicada.",de:"Der Download-Server hat nicht geantwortet, oder die neue Version ist noch nicht veröffentlicht.",tr:"İndirme sunucusu yanıt vermedi veya yeni sürüm henüz yayımlanmadı."},
reason_publishing:{en:"The new version is still being published. This usually takes a few minutes.",fr:"La nouvelle version est encore en cours de publication. Cela prend généralement quelques minutes.",es:"La nueva versión aún se está publicando. Suele tardar unos minutos.",de:"Die neue Version wird noch veröffentlicht. Das dauert meist ein paar Minuten.",tr:"Yeni sürüm hâlâ yayımlanıyor. Bu genellikle birkaç dakika sürer."}};
function updLang(list){for(var i=0;i<list.length;i++){var c=String(list[i]||'').toLowerCase().split(/[-_]/)[0];if(UPD_LANGS.indexOf(c)>=0)return c}return 'en'}
function updPick(){var n=typeof navigator==='undefined'?{}:navigator;return updLang(n.languages&&n.languages.length?Array.prototype.slice.call(n.languages):[n.language||''])}
(function(){var L=updPick(),th=null;try{th=localStorage.getItem('crowdgpt-theme')}catch(e){}
if(th==='dark'||(!th&&window.matchMedia&&matchMedia('(prefers-color-scheme: dark)').matches))document.documentElement.className='dark';
document.documentElement.lang=L;
var desktop='__DESKTOP__'==='1',last=null,lost=0;function el(i){return document.getElementById(i)}
function tr(k,p){var m=UPD_I18N[k],s=m?(m[L]||m.en):null;return s==null?null:s.replace(/[{]([a-z]+)[}]/g,function(a,n){return p&&n in p?p[n]:a})}
function say(k,p,fb){return tr(k,p)||fb||''}
function heading(){var a=say('title',0,'Updating {app}').split('{app}');el('h1a').textContent=a[0];el('h1b').textContent=a[1]||'';document.title=say('title',{app:'CrowdGPT'},'CrowdGPT')}
function clock(n){return n<60?say('clock_s',{s:n},n+' s'):say('clock_min',{m:Math.floor(n/60),s:(n%60<10?'0':'')+n%60},Math.floor(n/60)+' min '+n%60+' s')}
function nums(s){return{v:s.version,file:s.file,files:s.files,attempt:s.attempt,attempts:s.attempts}}
function words(s){return say(s.key,nums(s),s.text)}
function show(s){last=s;lost=0;var det=s.state==='downloading'&&s.files>0;
el('ver').textContent=say('version',nums(s),'Version '+s.version);el('status').textContent=words(s);
el('bar').className='bar'+(s.state==='failed'||s.state==='waiting'?' off':det?'':' indet');
el('fill').style.width=det?Math.round(100*s.file/s.files)+'%':'';el('count').textContent=det?say('file_of',nums(s),'File '+s.file+' of '+s.files):'';
el('wait').textContent=s.state==='waiting'?say('next_try',{time:clock(s.wait),attempt:s.attempt,attempts:s.attempts},'Next try in '+clock(s.wait)+' (try '+s.attempt+' of '+s.attempts+')'):'';
el('reason').textContent=say(s.reason_key,nums(s),s.reason);document.body.className=s.state}
function gone(){if(!last||last.state==='failed')return;lost++;var over=last.state==='done'||last.state==='restarting';
if(over||lost>3){el('status').textContent=over?words(last):say('lost',0,'Waiting for CrowdGPT to answer.');el('bar').className='bar indet';el('count').textContent=el('wait').textContent=el('reason').textContent=''}}
function tick(){var p;if(desktop){if(!(window.pywebview&&pywebview.api&&pywebview.api.status))return;p=pywebview.api.status()}
else p=fetch('__STATUS__',{cache:'no-store',credentials:'omit'}).then(function(r){return r.text()}).then(function(t){
var j=null;try{j=JSON.parse(t)}catch(e){}if(j&&j.crowdgpt_update)return j;location.reload();return null});
p.then(function(s){if(s)show(s)},gone)}
heading();el('status').textContent=say('preparing',0,'Preparing the update.');
setInterval(tick,1000);tick()})();</script></body></html>
""".replace("__STATUS__", _UPDATE_STATUS_PATH)


def _update_say(text):
    """A line for the terminal that shows before logging is configured, and never fails."""
    try:
        print(f"[{'repair' if 'repair' in _UPDATE_SCREEN else 'update'}] {text}", file=sys.stderr, flush=True)
    except Exception:
        pass
    try:
        (_UPDATE_SCREEN.get("repair") or str)(text)  # a repair asked from the dashboard shows the lines there too
    except Exception:
        pass


# The plain reasons, by the message key the page translates them with (`UPD_I18N` in the page).
_UPDATE_REASONS = {
    "reason_write": "CrowdGPT could not save the new files in its folder (disk full, or no permission to write).",
    "reason_download": "A file could not be downloaded. Please check the internet connection.",
    "reason_read": "The download server did not answer, or the new version is not published yet.",
    "reason_publishing": "The new version is still being published. This usually takes a few minutes.",
}


def _update_reason_key(message):
    """Why a try failed, as the key of one of `_UPDATE_REASONS`: never a path, an address or an error text."""
    m = str(message)
    if "could not write" in m:
        return "reason_write"
    if "could not download" in m:
        return "reason_download"
    if "could not be read" in m:
        return "reason_read"
    return "reason_publishing"


def _update_reason(message):
    """Why a try failed, in English words for the volunteer (the terminal and the status's `reason`)."""
    return _UPDATE_REASONS[_update_reason_key(message)]


def _update_status():
    """What the update screen shows: the step, the counts and the version."""
    s = dict(_UPDATE)
    until = s.pop("until")
    s["wait"] = max(0, int(round(until - time.monotonic()))) if s["state"] == "waiting" else 0
    return s


def _package_progress(event, **info):
    """Every step of `_ensure_package` is reported here, and only here.

    Events: start (a fetch is needed), checking (reading the signed release), downloading and
    verified (name=), writing (count=), waiting (seconds=, reason=: before a new try), restarting
    (version=: a newer release takes over), done (count=), failed (reason=: gave up).
    """
    try:
        names = list(_REMOTE_EXTRA)
        u = {"state": event, "reason": "", "reason_key": ""}
        line = None
        if event == "start":
            u.update(
                state="checking",
                attempt=0,
                key="step_start",
                text=f"CrowdGPT is getting the files of version {CLIENT_VERSION}.",
            )
            if "mode" in _UPDATE_SCREEN:
                line = ""  # the fetch behind the window starts a second time
        elif event == "checking":
            u.update(key="step_checking", text="Checking the new version.")
        elif event in ("downloading", "verified"):
            u.update(
                state="downloading",
                file=names.index(info["name"]) + 1,
                files=len(names),
                key="step_downloading",
                text="Downloading the update.",
            )
            line = ""  # one line every two seconds is enough for the terminal
            if event == "downloading" and time.monotonic() - _UPDATE_SCREEN.get("said", -9.0) >= 2.0:
                _UPDATE_SCREEN["said"] = time.monotonic()
                line = f"Downloading file {u['file']} of {u['files']}."
        elif event == "writing":
            u.update(key="step_writing", text="Saving the new files.")
            if not info.get("count", 1):
                line = ""
        elif event == "accelerators":
            u.update(key="step_accelerators", text="Installing optional GPU packages for Triton and FLA.")
        elif event == "waiting":
            u.update(
                attempt=_UPDATE["attempt"] + 1,
                attempts=len(_PACKAGE_RETRY_DELAYS),
                until=time.monotonic() + info["seconds"],
                reason=_update_reason(info.get("reason")),
                reason_key=_update_reason_key(info.get("reason")),
                key="step_waiting",
                text="The update is not finished yet. CrowdGPT will try again by itself.",
            )
            line = f"{u['reason']} Trying again in {info['seconds']} seconds (try {u['attempt']} of {u['attempts']})."
        elif event == "restarting":
            u.update(key="step_restarting", text="A newer version is available. CrowdGPT is restarting.")
        elif event == "done":
            u.update(key="step_done", text="Update finished. CrowdGPT is starting.")
            if "repair" in _UPDATE_SCREEN:
                line = ""  # `_repair` says what was restored, and nothing starts
        elif event == "failed":
            u.update(
                reason=_update_reason(info.get("reason")),
                reason_key=_update_reason_key(info.get("reason")),
                key="step_failed",
                text="The update could not be finished. Start CrowdGPT again later; nothing needs to be repaired.",
            )
            line = f"{u['text']} {u['reason']}"
        else:
            return
        _UPDATE.update(u)
        if line != "":
            _update_say(u["text"] if line is None else line)
        if event == "start" and "mode" not in _UPDATE_SCREEN:
            _update_screen_open()
        elif event in ("restarting", "done", "failed"):
            _UPDATE_SCREEN.pop("stop", lambda linger: None)(4.0 if event == "failed" else 2.0)
    except Exception as e:  # the display must never fail the fetch
        _update_say(f"(progress display: {type(e).__name__})")


def _cli_option(name, least):
    """The command-line option `name` as argparse will read it: its value (the next word, or what
    follows `=`), "" for a flag, None when absent. `least` is the length of the shortest prefix
    argparse accepts for it."""
    found, words = None, sys.argv[1:]
    for i, word in enumerate(words):
        key, eq, value = word.partition("=")
        if word.startswith("--") and len(key) >= least and name.startswith(key):
            found = value if eq else (words[i + 1] if i + 1 < len(words) else "")
    return found


def _update_screen_mode():
    """Where the client will show its interface: "desktop" (the window), "web" (--web), or None for
    the terminal-only runs (--headless without --web, --doctor, --repair, --version, --register,
    --login, --help), a client loaded as a module, and a Linux session without a display."""
    if __name__ != "__main__" or os.environ.get("CROWDGPT_UPDATE_SCREEN", "1") == "0":
        return None
    if "-h" in sys.argv[1:] or any(
        _cli_option(n, k) is not None
        for n, k in (
            ("--help", 5),
            ("--version", 4),
            ("--doctor", 4),
            ("--repair", 5),
            ("--register", 5),
            ("--login", 3),
        )
    ):
        return None
    if _cli_option("--web", 5) is not None:
        return "web"
    if _cli_option("--headless", 5) is not None:
        return None
    if sys.platform.startswith("linux") and not any(
        os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")
    ):
        return None
    return "desktop"


def _update_screen_address():
    """(host, port, allowed hosts) of the web UI, read without the package. This repeats the rules of
    crowdgpt/client/app/web_config.py (flag, then CROWDGPT_WEB_HOST / CROWDGPT_WEB_PORT, then
    127.0.0.1:8765), arguments.py (GPU N listens on 8765 + N) and web_hosts.py (Host names answered
    on one address; None means any): a change there must be made here too."""
    host = _cli_option("--web-host", 7) or os.environ.get("CROWDGPT_WEB_HOST", "").strip() or "127.0.0.1"
    port = _cli_option("--web-port", 7) or os.environ.get("CROWDGPT_WEB_PORT", "").strip()
    if not port:
        gpu = _cli_option("--gpu", 5) or os.environ.get("CROWDGPT_GPU", "").strip()
        port = 8765 + int(gpu) if gpu else 8765
    port = int(port)
    if not 1 <= port <= 65535:
        raise ValueError(f"web port must be 1-65535, got {port}")
    extra = {h.strip().lower() for h in os.environ.get("CROWDGPT_WEB_ALLOWED_HOSTS", "").split(",") if h.strip()}
    bind = host.strip("[]").lower()
    allowed = None if "*" in extra or bind in ("0.0.0.0", "::") else extra | {"localhost", "127.0.0.1", "::1", bind}
    return host, port, allowed


def _update_screen_serve(host, port, allowed=None):
    """Serve the update screen at the web UI's address until the returned stop(linger) is called,
    which frees the port for the web UI. GET only: the page, and its status as JSON. A busy port is
    tried again every few seconds and never stops the fetch. Standard library only."""
    import http.server
    import json
    import socket
    import threading
    from urllib.parse import urlsplit

    stop, seen = threading.Event(), [-9.0]

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout, server_version, sys_version = 10, "CrowdGPT", ""

        def log_message(self, *args):
            pass  # the address may carry the web UI's ?token=

        def do_GET(self):
            try:
                name = urlsplit("//" + self.headers.get("Host", "")).hostname
            except ValueError:
                name = None
            path = self.path.split("?", 1)[0]
            if allowed is not None and name not in allowed:
                code, kind, body = 400, "text/plain", b""
            elif path == _UPDATE_STATUS_PATH:
                seen[0] = time.monotonic()
                code, kind, body = 200, "application/json", json.dumps(_update_status()).encode()
            # Every other address answers with the page; only / says 200, so a health check or a
            # dashboard left open in a browser reads "not ready" rather than a wrong answer.
            else:
                code, kind, body = (200 if path == "/" else 503), "text/html; charset=utf-8", _UPDATE_HTML.encode()
            self.send_response(code)
            for k, v in (
                ("Content-Type", kind),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                ("X-Frame-Options", "DENY"),
                ("Referrer-Policy", "no-referrer"),
                (
                    "Content-Security-Policy",
                    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                ),
            ):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

    class Server(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        allow_reuse_address = os.name != "nt"  # on Windows the option would let two programs share the port

    def serve():
        told = False
        while not stop.is_set():
            try:
                server = Server((host.strip("[]"), port), Handler)
                break
            except OSError:
                if not told:
                    _update_say(f"the update page cannot be shown: port {port} is in use. The update continues.")
                    told = True
                stop.wait(3.0)
        else:
            return
        with server:
            _update_say(f"progress is also shown at http://{host}:{port}/")
            server.timeout = 0.2
            while not stop.is_set():
                server.handle_request()

    thread = threading.Thread(target=serve, name="update-screen", daemon=True)
    thread.start()

    def stop_serving(linger=0.0):
        if time.monotonic() - seen[0] < 5.0:
            threading.Event().wait(linger)  # let an open page read the last step
        stop.set()
        thread.join(10.0)

    return stop_serving


def _update_screen_open():
    """Show the update screen where the interface will be. Desktop: does not return when a window
    opened (the fetch runs behind it and the process then restarts or exits)."""
    _UPDATE_SCREEN["mode"] = mode = _update_screen_mode()
    if mode == "web":
        try:
            _UPDATE_SCREEN["stop"] = _update_screen_serve(*_update_screen_address())
        except Exception as e:
            _update_say(f"the update page cannot be shown ({type(e).__name__}: {e}). The update continues.")
    elif mode == "desktop":
        _update_screen_desktop()


def _update_screen_desktop():
    """The update screen in the application window. A GUI toolkit owns the main thread, so the
    fetch moves to a worker thread (a second `_ensure_package`, the caller's stays suspended), and
    as pywebview starts once per process the real window comes from a restart: the new process finds
    its package and starts normally. Closing the window stops the client; files are written whole
    or not at all, so the next start carries on. Returns only when no window can be shown."""
    try:
        import threading

        if sys.platform.startswith("linux") and os.environ.get("CROWDGPT_WEBKIT_GPU", "0") != "1":  # as webviewlib.py
            os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1")
            os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")
        import webview

        logging.getLogger("pywebview").setLevel(logging.CRITICAL)
        api = type("UpdateScreen", (), {"status": lambda self: _update_status()})()
        window = webview.create_window(
            "CrowdGPT", html=_UPDATE_HTML.replace("__DESKTOP__", "1"), js_api=api, width=540, height=380
        )
    except Exception as e:
        return _update_say(f"no window for the update ({type(e).__name__}); progress is shown here.")
    outcome, no_window = [], threading.Event()
    global _SCREEN_WORKER_RESTARTS
    _SCREEN_WORKER_RESTARTS = True

    def finish():
        if not outcome:
            _update_say("Update interrupted: the window was closed. It continues at the next start.")
            sys.exit(0)
        if outcome[0] is None:
            _restart_self(os.environ.get("CROWDGPT_RESUME_TRAINING") == "1")
        if isinstance(outcome[0], SystemExit):
            raise outcome[0]
        sys.exit(f"CrowdGPT: {outcome[0]}")

    def fetch():
        try:
            _ensure_package()
            outcome.append(None)
        except SystemExit as e:
            outcome.append(
                e
            )  # `_restart_self` on Windows (_SCREEN_WORKER_RESTARTS): the new process is started, the main thread leaves
        except BaseException as e:
            outcome.append(e)
            return  # the window keeps the final message until it is closed
        if no_window.is_set():
            return
        try:
            time.sleep(1.5)
            window.destroy()  # long enough to read the last line
        except Exception:
            try:
                finish()  # the window cannot be closed: leave from here
            finally:
                os._exit(0)

    worker = threading.Thread(target=fetch, name="package-fetch", daemon=True)
    worker.start()
    opened = False
    try:
        webview.start()
        opened = window.events.shown.is_set()
    except Exception:
        pass
    if not opened:  # no window was ever shown: that is not the volunteer closing it
        no_window.set()
        _update_say("the update window could not open; progress is shown here.")
        worker.join()
    finish()


# Seconds to wait before each new attempt when the package cannot be fetched. Together they outlast
# the few minutes during which the CDN may still serve a manifest and files of two different pushes.
_PACKAGE_RETRY_DELAYS = (5, 15, 30, 60, 120, 300)


def _ensure_package():
    """Make the package match this client.py when an update left it behind; otherwise touch nothing.

    An update is applied by the *previous* client, which delivers client.py and client.html and
    nothing else. So this file looks at its own package before importing it (`_must_fetch`):

      - a release: every file a signed manifest of this version lists is there with its hash, and its
        root folders hold no other file (`_local_release`: the one the last install kept, or docs/version.txt in a checkout),
        each with its hash. The package is imported; the network is not used.
      - an update to finish: the updater left the signed manifest of this version (PENDING_FILE), or
        there is no package at all (the first update from a single-file client). The files the
        signed release lists are fetched, each checked against its hash before any is written.
      - anything else is a development build: its files are used as they are, even with some
        missing or added, and nothing is fetched, replaced or refused. Dev mode
        (crowdgpt/client/core/package_state.py) says how they differ from the release.

    The previous client is gone by now, so a failed fetch must not need a repair by hand: it is tried
    again with growing pauses (files already checked are kept), and when it gives up nothing on disk
    is trusted that was not verified, so the next start simply repeats it.
    """
    base = Path(__file__).resolve().parent
    if not _must_fetch(base):
        return
    fetched = {}
    _package_progress("start")
    for delay in _PACKAGE_RETRY_DELAYS + (None,):
        try:
            return _install_package(base, fetched)
        except RuntimeError as e:
            if delay is None:
                _package_progress("failed", reason=str(e))
                raise RuntimeError(
                    f"{e}. CrowdGPT {CLIENT_VERSION} cannot start without its {PACKAGE}/client folder. Nothing "
                    f"needs to be repaired: start the client again later (when the network is back, or the "
                    f"release is fully published) and it will fetch the folder by itself."
                ) from e
            log.warning(f"{PACKAGE} package: {e}; trying again in {delay} s")
            _package_progress("waiting", seconds=delay, reason=str(e))
            time.sleep(delay)


def _release_matches(base, m):
    """True when every file the parsed manifest `m` lists has its hash, and its root folders hold no other file."""
    return (
        bool(m["files"])
        and not _signed_files_on_disk(base, m["roots"]) - set(m["files"])
        and all(_file_hash(base / f) == h for f, h in m["files"].items())
    )


def _must_fetch(base):
    """True for an update to finish, False for a release or a development build. See `_ensure_package`.
    Reads the disk only."""
    mine = _local_release(base)
    if mine is not None and _release_matches(base, mine):
        return False
    if _signed_manifest(base, PENDING_FILE) is not None:
        return True
    return not (base / PACKAGE / "client").is_dir()


def _install_package(base, fetched, release=None, backup=False):
    """One attempt of `_ensure_package`. `fetched` keeps the verified downloads between attempts.
    `_repair` passes the `release` it has just read (version, client.py hash, client.html hash) and
    `backup=True`: a file that is replaced then stays next to the new one as `<name>.bak`."""
    if not _take_update_lock():
        raise RuntimeError("an update is already in progress; trying again")
    try:
        return _install_package_locked(base, fetched, release, backup)
    finally:
        _UPDATE_LOCK.release()


def _install_package_locked(base, fetched, release, backup):
    if release is None:
        _package_progress("checking")
    release = release or _fetch_remote_version()
    remote, hash_py, hash_html = release
    if remote and _parse_version(remote) > _parse_version(CLIENT_VERSION):
        # A newer release was published before this one got its package: the files of this version
        # are no longer served. Take the entry point of that release, as the updater would have.
        manifest = _manifest_of(release)  # the one this read came with, for the handoff
        if manifest is None:
            raise RuntimeError(f"the signed release {remote} was read without its manifest; trying again")
        downloaded = _download_new_client(remote, hash_py, hash_html)
        if downloaded and _apply_update(downloaded, manifest):
            log.warning(
                f"release {remote} replaced {CLIENT_VERSION} before its package was fetched; restarting as {remote}"
            )
            _package_progress("restarting", version=remote)
            _restart_self(os.environ.get("CROWDGPT_RESUME_TRAINING") == "1")
        raise RuntimeError(f"the signed release is now version {remote} and its client.py could not be installed")
    if remote != CLIENT_VERSION:
        raise RuntimeError(
            f"the {PACKAGE}/client folder next to client.py is missing or is not version {CLIENT_VERSION}, and the "
            f"signed release "
            + (f"describes version {remote}" if remote else "could not be read (no network, or not published yet)")
        )
    extra, remote_roots = _release_files(
        release
    )  # this release's own list, not the globals another read may have rewritten
    if not extra:
        raise RuntimeError(
            f"the signed release {remote} lists no {PACKAGE} files (it was signed before the package existed)"
        )
    for name in set(fetched) - set(extra):
        del fetched[name]  # no longer part of the release
    for name, want in extra.items():
        target = base / name
        try:
            if hashlib.sha256(target.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == want:
                fetched.pop(name, None)
                continue
        except OSError:
            pass
        if name in fetched and hashlib.sha256(fetched[name]).hexdigest() == want:
            continue
        fetched.pop(name, None)
        _package_progress("downloading", name=name)
        try:
            # The bytes as served: the hash must not depend on the charset the server declares.
            r = requests.get(PACKAGE_URL + name, timeout=60)
            r.raise_for_status()
            code = r.content
        except Exception as e:
            raise RuntimeError(f"could not download {name}: {e}") from e
        if hashlib.sha256(code).hexdigest() != want:
            raise RuntimeError(f"{name} does not match the hash in the signed release")
        if name.endswith(".py"):
            try:
                compile(code, name, "exec")
            except Exception as e:
                raise RuntimeError(f"{name} does not compile: {e}") from e
        fetched[name] = code
        _package_progress("verified", name=name)
    # The manifest that says which release the files are (RELEASE_FILE) is written after all of
    # them: an interrupted run leaves no manifest of this version, and the next start repeats the
    # whole check. Each file is flushed to disk before it takes its name, so a power cut cannot
    # leave an empty module under a manifest that says the package is complete.
    _package_progress("writing", count=len(fetched))
    try:
        for name in fetched:
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            tmp = base / (name + ".new")
            with open(tmp, "wb") as f:
                f.write(fetched[name])
                f.flush()
                os.fsync(f.fileno())
            if backup and (base / name).is_file():
                _backup(base / name, base / (name + ".bak"))
            os.replace(tmp, base / name)
    except OSError as e:
        raise RuntimeError(f"could not write {name}: {e}") from e
    # A file of the previous release that this one no longer lists is removed, if it is still that
    # release's: anything else is someone's work and stays (a repair keeps it as <name>.bak).
    kept, roots = {}, set(remote_roots)
    for name in _LOCAL_MANIFESTS:
        m = _signed_manifest(base, name, version=None)
        if m is None:
            continue
        roots.update(m["roots"])
        for f, h in m["files"].items():
            kept.setdefault(f, set()).add(h)
    for name in sorted((_signed_files_on_disk(base, roots) | set(kept)) - set(extra)):
        try:
            if _file_hash(base / name) in kept.get(name, ()):
                (base / name).unlink()
            elif backup:
                bak = base / (name + ".bak")
                os.replace(base / name, bak)
                try:
                    os.utime(
                        str(bak), None
                    )  # a rename keeps the old date: dated now, or the 24 h clean-up would take someone's file
                except OSError:
                    pass
        except OSError:
            pass
    # A run that was killed between writing a file and renaming it left its temporary copy behind.
    for stale in (base / PACKAGE).rglob("*.new"):
        try:
            stale.unlink()
        except OSError:
            pass
    if fetched:
        log.info(f"installed {len(fetched)} {PACKAGE} file(s) from the signed release")
    handoff = not backup and _signed_manifest(base, PENDING_FILE) is not None
    _save_release(base, release)
    if handoff and __name__ == "__main__":
        _finish_gpu_update(base)
    _package_progress("done", count=len(fetched))


def _finish_gpu_update(base):
    """Best effort, only after the new signed package has been saved."""
    try:
        if (
            _DOCTOR_ONLY
            or "-h" in sys.argv[1:]
            or _cli_option("--help", 5) is not None
            or _cli_option("--backend", 4) not in (None, "auto", "cuda", "rocm")
            or _updates_turned_off(base)
            or not _is_release_install(base)
        ):
            return
        import crowdgpt.client.core.gpu_extras as gpu_extras  # noqa: PLR0402 - must not use from-import before _ensure_package

        gpu_extras.provision(base, _package_progress, _update_say)
    except Exception as exc:
        _update_say(f"Optional GPU setup failed ({type(exc).__name__}). Keeping the existing training environment.")


# ---- repair ----
# `python client.py --repair`, and the Repair button of the dashboard (crowdgpt/client/app/api_updates.py),
# put back every file that differs from the signed release. Outside an update this is the only code
# that replaces a differing file, and it runs only when the user asks for it: nothing at start-up
# calls it, so an edited checkout keeps running untouched (see core/package_state.py). The hashes come from
# the signed manifest read from the network at that moment, never from the copy kept on disk.
def _file_hash(path):
    """sha256 of a file as the manifest pins it (line ends of a Windows checkout do not count), or None."""
    try:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError:
        return None


def _repair(say=None):
    """Restore client.py, client.html and the package files that differ from the signed release, and
    set aside as `<name>.bak` any file in the release's root folders that it does not list.

    Returns (names of the restored files, newer). When the signed release is newer than this client,
    repairing means installing it: its client.py and client.html are put in place the way an update
    does, `newer` is its version, and its package is fetched by that client.py when it runs. Raises
    RuntimeError with a plain sentence when the repair is not possible or could not be finished.

    Every download is checked against its hash before any file is written; a file that is replaced
    stays next to the new one as `<name>.bak` (the copy of the previous repair is overwritten). A
    failed download is tried again with the pauses of `_ensure_package`. `say` receives each line
    that is printed. The caller decides what happens next: this function never restarts anything.
    """
    if not _take_update_lock():
        raise RuntimeError("an update is already in progress; nothing was changed")
    try:
        return _repair_locked(say)
    finally:
        _UPDATE_LOCK.release()


def _repair_locked(say):
    base = Path(__file__).resolve().parent
    _UPDATE_SCREEN["repair"] = say
    _UPDATE["attempt"] = 0
    try:
        had = {n: _file_hash(base / n) for n in ("client.py", "client.html")}
        fetched = {}
        for delay in _PACKAGE_RETRY_DELAYS + (None,):
            _update_say("Reading the signed release.")
            release = remote, hash_py, hash_html = _fetch_remote_version()
            if not remote:
                raise RuntimeError(
                    "the signed release could not be read (no network, or it is not published yet); nothing was changed"
                )
            newer = _parse_version(remote) > _parse_version(CLIENT_VERSION)
            if not newer and remote != CLIENT_VERSION:
                raise RuntimeError(
                    f"the signed release is version {remote} and this client is {CLIENT_VERSION}, an unreleased or "
                    f"development build that no release describes; nothing was changed"
                )
            extra, roots = _release_files(release)  # the file list of the release read just above
            for n in (*_signed_files_on_disk(base, roots), *extra):
                had.setdefault(n, _file_hash(base / n))
            if not newer and not extra:
                raise RuntimeError(
                    f"the signed release {remote} does not describe the {PACKAGE} folder (it was signed before "
                    f"that folder existed); nothing was changed"
                )
            if newer:
                _update_say(
                    f"The signed release is version {remote}, newer than this client ({CLIENT_VERSION}): "
                    f"repairing means installing version {remote}."
                )
            try:
                pins = {"client.py": hash_py, "client.html": hash_html, **extra}
                entry = None
                if newer or had["client.py"] != hash_py or had["client.html"] != hash_html:
                    entry = _download_new_client(remote, hash_py, hash_html)
                    if entry is None:
                        raise RuntimeError(
                            "could not download client.py and client.html as the signed release pins them"
                        )
                if not newer:
                    _install_package(base, fetched, release, backup=True)
                if entry:
                    manifest = _manifest_of(release)
                    if newer and manifest is None:
                        raise RuntimeError(f"the signed release {remote} was read without its manifest")
                    if not _apply_update(entry, manifest):
                        raise RuntimeError(
                            f"could not install client.py and client.html ({_APPLY_ERROR or 'see the log'})"
                        )
                if newer:
                    return [n for n in ("client.py", "client.html") if had[n] != pins[n]], remote
                # Restored, plus the files the release does not list (removed, or kept as <name>.bak).
                return [n for n in pins if had.get(n) != pins[n]] + sorted(set(had) - set(pins)), None
            except RuntimeError as e:
                if delay is None:
                    raise
                _package_progress("waiting", seconds=delay, reason=str(e))
                time.sleep(delay)
    finally:
        _UPDATE_SCREEN.pop("repair", None)


def _repair_cli():
    """`--repair`: plain lines on the terminal and the exit status (0: the files are the released ones).
    Training does not start. A client.py that was replaced is not run: the work is done, so the process
    ends and the next start uses the restored file. The one exception is a newer release, whose
    client.py takes over in a child process with the same arguments to restore its own package files."""
    try:
        restored, newer = _repair()
    except (Exception, KeyboardInterrupt) as e:
        restored, newer = e, None
    _UPDATE_SCREEN["repair"] = None  # the lines below belong to the repair as well
    if isinstance(restored, BaseException):
        _update_say(f"The repair was not done: {str(restored) or 'interrupted'}.")
        return 1
    if newer:
        _update_say(f"client.py and client.html of version {newer} are installed; it now restores its other files.")
        return subprocess.call([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:])
    if not restored:
        _update_say(f"Nothing to repair: every file matches the signed release {CLIENT_VERSION}.")
    else:
        _update_say(
            f"Repaired: {len(restored)} file(s) restored from the signed release {CLIENT_VERSION} ({', '.join(restored[:5])}"
            f"{', ...' if len(restored) > 5 else ''}). The previous copies are kept next to them as <name>.bak."
        )
    return 0


def _is_release_install(base):
    """True when client.py, client.html and every package file are those of a signed manifest of this version, and the
    manifest's root folders hold nothing else: the same judgement as `package_state._package_state` ("release"), made
    without the package, which may be what does not import. Anything else is a development build, or has nothing to
    compare with, and is left as it is."""
    mine = _local_release(base)
    return (
        mine is not None
        and _release_matches(base, mine)
        and _file_hash(base / "client.py") == mine.get("sha256_clientpy", "").lower()
        and _file_hash(base / "client.html") == mine.get("sha256_clienthtml", "").lower()
    )


def _fault_in_package(error, base):
    """True when `error` is a fault of the package of this install, which a newer release can fix. In this order:
    1. An ImportError (ModuleNotFoundError included) that names a module outside `crowdgpt`: a library that is
       missing or does not load (torch, pywebview, a graphics library). That is the machine's, whoever imports it.
    2. An ImportError that names a `crowdgpt` module, or a SyntaxError in a file of `crowdgpt/`: the package's own.
    3. Anything else: true when a frame of the traceback is in a file of `crowdgpt/`, i.e. package code was running
       (a library it calls may be what raised, with a message about the package's use of it). Frames of client.py
       and of libraries alone, as when `import torch` fails in client.py, are not.
    """
    root = str((base / PACKAGE).resolve()) + os.sep

    def inside(name):
        try:
            return bool(name) and str(Path(name).resolve()).startswith(root)
        except Exception:
            return False

    if isinstance(error, ImportError) and getattr(error, "name", None):
        return str(error.name).split(".")[0] == PACKAGE  # rules 1 and 2
    if isinstance(error, SyntaxError) and inside(getattr(error, "filename", None)):
        return True
    tb = error.__traceback__
    while tb is not None:
        if inside(tb.tb_frame.f_code.co_filename):
            return True
        tb = tb.tb_next
    return False


def _updates_turned_off(base):
    """True when the user or the launcher turned updates off, read the way `update_policy._update_mode` and the
    command line read it, but without the package: --no-update, CROWDGPT_NO_UPDATE=1, CROWDGPT_UPDATE_POLICY (a/off/never/no/0),
    else the saved choice in checkpoints/update_policy.json."""
    if "--no-update" in sys.argv[1:] or os.environ.get("CROWDGPT_NO_UPDATE", "").strip() == "1":
        return True
    off, others = {"a", "off", "never", "no", "0"}, {"b", "ask", "c", "auto", "yes", "1"}
    env = os.environ.get("CROWDGPT_UPDATE_POLICY", "").strip().lower()
    if env in off | others:
        return env in off  # the environment wins over the saved choice
    try:
        import json

        return (
            str(
                json.loads((base / "checkpoints" / "update_policy.json").read_text(encoding="utf-8")).get("mode", "")
            ).lower()
            in off
        )
    except Exception:
        return False


def _fix_broken_package(error):
    """The package this release came with does not import (`error`): look for a newer signed release and, if
    there is one, install its client.py and client.html with their handoff and restart into it, as `_install_package`
    does for a release that moved on. Returns when nothing is done, and the caller then raises `error` itself.

    Nothing is looked for, and the network is not used, unless all of these hold:
      - the error comes from the package of this install (`_fault_in_package`), not from torch or another library;
      - this is a release install (`_is_release_install`): a development build is never fetched or changed (see `_must_fetch`);
      - updates are not turned off (`_updates_turned_off`): --no-update, CROWDGPT_NO_UPDATE=1, an "off" in
        CROWDGPT_UPDATE_POLICY or in the saved choice. "ask" does not stop it: as with a newer release found by
        `_install_package`, a client that cannot start is no update to ask about.
    It cannot loop: the restart is only into a strictly newer version."""
    try:
        base = Path(__file__).resolve().parent
        if not _fault_in_package(error, base) or not _is_release_install(base):
            return
        if _updates_turned_off(base):
            return _update_say(
                f"The {PACKAGE} package does not import ({type(error).__name__}: {error}); updates are turned off, so no fix is looked for."
            )
        release = _fetch_remote_version()
        remote = release[0]
        if not remote:
            return _update_say(
                f"The {PACKAGE} package does not import ({type(error).__name__}: {error}); the signed release could not be read, so no fix was applied."
            )
        if _parse_version(remote) <= _parse_version(CLIENT_VERSION):
            return _update_say(
                f"The {PACKAGE} package does not import ({type(error).__name__}: {error}); the signed release is {remote}, not newer than {CLIENT_VERSION}, so no fix was applied."
            )
        manifest = _manifest_of(release)
        downloaded = _download_new_client(*release) if manifest is not None else None
        if not downloaded or not _apply_update(downloaded, manifest):
            return _update_say(
                f"The {PACKAGE} package does not import ({type(error).__name__}: {error}); release {remote} could not be installed ({_APPLY_ERROR or 'download or verification failed'}), so no fix was applied."
            )
        _update_say(
            f"The {PACKAGE} package of {CLIENT_VERSION} does not import ({type(error).__name__}: {error}); restarting as {remote}."
        )
        _restart_self(os.environ.get("CROWDGPT_RESUME_TRAINING") == "1")
    except Exception as e:
        _update_say(
            f"The {PACKAGE} package does not import ({type(error).__name__}: {error}); looking for a fix failed too ({type(e).__name__}: {e})."
        )


if (
    __name__ == "__main__"
    and _cli_option("--repair", 5) is not None
    and "-h" not in sys.argv[1:]
    and _cli_option("--help", 5) is None
):
    sys.exit(_repair_cli())  # before the package is imported: it may be too damaged to import
_ensure_package()
# The package checked above is the one to import, also when this file was loaded by path.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from crowdgpt.client.core import launcher as _launcher

    _launcher.bind(globals())
    from crowdgpt.client.core import gpu_extras

    if __name__ == "__main__" and not _DOCTOR_ONLY:
        try:
            gpu_extras.activate(CLIENT_FILE.resolve().parent)
        except Exception as exc:
            _update_say(f"Skipping optional GPU packages ({type(exc).__name__}).")
    from crowdgpt.client.app import webviewlib  # before torch, as in the single-file client

    try:
        import torch
    except ModuleNotFoundError as _torch_missing:
        if getattr(_torch_missing, "name", "") != "torch":
            raise
        from crowdgpt.client.core import torch_stub

        torch = torch_stub.install()
    if getattr(torch.version, "hip", None):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    for _stream_name in ("stdout", "stderr"):
        _stream = getattr(sys, _stream_name)
        if _stream is None:
            _stream = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - process stream
        elif getattr(_stream, "buffer", None) is not None:
            _stream = io.TextIOWrapper(_stream.buffer, encoding="utf-8", errors="replace")
        setattr(sys, _stream_name, _stream)
    del _stream_name, _stream
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    from crowdgpt.client.app import (
        account_cli,
        api_account,
        api_devices,
        api_training,
        api_updates,
        arguments,
        cli,
        dash,
        dash_glue,
        doctor,
        doctor_probes,
        doctor_report,
        event_sink,
        gui,
        headless,
        hw_warmup,
        icons,
        jsapi,
        logos,
        richlib,
        run_control,
        stall_watchdog,
        tui,
        tui_events,
        tui_keys,
        tui_labels,
        tui_panels,
        tui_text,
        ui_watchdog,
        update_policy,
        web_runner,
        webpage,
        webviewlib,
        win_icon,
    )
    from crowdgpt.client.core import (
        config,
        device_id,
        envvars,
        errors,
        filelog,
        jsonsafe,
        migration,
        package_state,
        phase_timing,
        profiler,
        storage,
        throughput,
        ui_prefs,
    )
    from crowdgpt.client.device import (
        accel,
        autopause,
        backend_setup,
        batch_sizing,
        burn_backend,
        device_state,
        gpu_pin,
        hardware,
        hwprobe,
        low_vram,
        memory_estimate,
        memory_probe,
        offload_plan,
        optim_capability,
        placement,
        rocm_blas,
        rs_release,
        vram_budget,
    )
    from crowdgpt.client.model import (
        attention,
        base_weights,
        block_runner,
        compiling,
        crowd_v17,
        embedding,
        engram,
        kernel_select,
        kernels,
        param_layout,
        residency,
        rotary,
        swiglu,
        tokenizer,
        transformer,
        transformer_block,
    )
    from crowdgpt.client.training import (
        adamw,
        cross_entropy,
        degrade_ladder,
        engram_adam,
        gradients,
        guard,
        head_projection,
        heap,
        learning_rate,
        loss_summary,
        model_build,
        mtp_hook,
        multigpu,
        offload_adamw,
        paradigm_hook,
        projection,
        round_autocast,
        rounds,
        saved_act_compress,
        task_meta,
        trainstep,
        unit_checkpoint,
        warmup,
    )
    from crowdgpt.client.transfer import (
        accounts,
        chunked_upload,
        client_headers,
        dataset,
        delta_codec,
        delta_encode,
        dense_delta,
        download,
        engram_delta,
        heartbeat,
        hf_cache,
        ngd1,
        round_wait,
        sparse_delta,
        task_fetch,
        transport,
        upload,
        weights,
    )

    if getattr(torch, "__crowdgpt_stub__", False) is True:
        # Keep the stub only in modules that imported it above; hide it from later library
        # detection (transformers checks find_spec("torch")) so tokenizer-only paths still work.
        for _mod_name in [name for name in sys.modules if name == "torch" or name.startswith("torch.")]:
            sys.modules.pop(_mod_name, None)

    package_state._note_package_state()  # dev mode: are these the files of the signed release?
except Exception as _import_error:
    # The files are the signed release's own, and they do not import here: only a newer release can fix that.
    if __name__ == "__main__":  # as the entry point only: not when a script or a test loads this file
        _fix_broken_package(_import_error)  # returns when there is nothing to do (or restarts into the fix)
    raise

# Every module of the package is imported above under its own name, so code that loads this file
# reaches the client's code as `client.<module>.<name>`, e.g. `client.rounds.run_single_round_wrapper`.

if __name__ == "__main__":
    cli.main()
