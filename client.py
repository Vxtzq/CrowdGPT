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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
# torch._inductor spawns one compile worker per core (up to 32) the first time anything in
# the process graph-compiles, and each worker carries its own copy of the torch runtime:
# 32 extra processes, about 0.2 GB of resident memory each, for a pool the client never
# asked for. One worker still answers any lazy compile; the other 31 are pure overhead.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import sys, io, re, base64, collections, datetime, hashlib, logging, shutil, subprocess, time, types
_DOCTOR_ONLY = __name__ == "__main__" and "--doctor" in sys.argv[1:]
if _DOCTOR_ONLY:
    sys.dont_write_bytecode = True
from pathlib import Path
# pythonw.exe (what CrowdGPT.pyw / the Start-Menu shortcut use) starts with sys.stdout/sys.stderr = None: every print() or
# logging StreamHandler would raise. Give them a sink.
for _n in ("stdout", "stderr"):
    if getattr(sys, _n, None) is None:
        try: setattr(sys, _n, open(os.devnull, "w", encoding="utf-8", errors="replace"))
        except Exception: pass
import requests

log = logging.getLogger("client")
# crowdgpt.client reads its paths from here, so "next to client.py" keeps meaning what it did
# when the client was this one file.
CLIENT_FILE = Path(__file__)

CLIENT_VERSION = "4.23"
VERSION_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/docs/version.txt"
CLIENT_URL  = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/client.py"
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


# The client's code lives in the crowdgpt/client package next to this file. This file stays the
# entry point and keeps the trust root (release version, signed manifest, self-update), because it
# is what the installer and every already-installed updater fetch by name.
PACKAGE = "crowdgpt"
PACKAGE_URL = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/"
PACKAGE_VERSION_FILE = "crowdgpt/client/__init__.py"
PACKAGE_FILES = (
    "crowdgpt/__init__.py", "crowdgpt/client/__init__.py",
    "crowdgpt/client/app/__init__.py", "crowdgpt/client/app/account_cli.py",
    "crowdgpt/client/app/api_account.py", "crowdgpt/client/app/api_devices.py",
    "crowdgpt/client/app/api_training.py", "crowdgpt/client/app/api_updates.py",
    "crowdgpt/client/app/arguments.py", "crowdgpt/client/app/cli.py",
    "crowdgpt/client/app/doctor.py", "crowdgpt/client/app/doctor_probes.py",
    "crowdgpt/client/app/doctor_report.py", "crowdgpt/client/app/event_sink.py",
    "crowdgpt/client/app/gui.py", "crowdgpt/client/app/headless.py",
    "crowdgpt/client/app/hw_warmup.py", "crowdgpt/client/app/icons.py",
    "crowdgpt/client/app/jsapi.py", "crowdgpt/client/app/logos.py",
    "crowdgpt/client/app/richlib.py", "crowdgpt/client/app/run_control.py",
    "crowdgpt/client/app/stall_watchdog.py", "crowdgpt/client/app/tui.py",
    "crowdgpt/client/app/tui_events.py", "crowdgpt/client/app/tui_keys.py",
    "crowdgpt/client/app/tui_labels.py", "crowdgpt/client/app/tui_panels.py",
    "crowdgpt/client/app/tui_text.py", "crowdgpt/client/app/ui_watchdog.py",
    "crowdgpt/client/app/update_policy.py", "crowdgpt/client/app/web.py",
    "crowdgpt/client/app/web_app.py", "crowdgpt/client/app/web_asgi.py",
    "crowdgpt/client/app/web_auth.py", "crowdgpt/client/app/web_config.py",
    "crowdgpt/client/app/web_hosts.py", "crowdgpt/client/app/web_login.py",
    "crowdgpt/client/app/web_runner.py", "crowdgpt/client/app/web_sink.py",
    "crowdgpt/client/app/webpage.py", "crowdgpt/client/app/webviewlib.py",
    "crowdgpt/client/app/win_icon.py", "crowdgpt/client/core/__init__.py",
    "crowdgpt/client/core/config.py", "crowdgpt/client/core/device_id.py",
    "crowdgpt/client/core/envvars.py", "crowdgpt/client/core/errors.py",
    "crowdgpt/client/core/filelog.py", "crowdgpt/client/core/jsonsafe.py",
    "crowdgpt/client/core/launcher.py", "crowdgpt/client/core/migration.py",
    "crowdgpt/client/core/phase_timing.py", "crowdgpt/client/core/profiler.py",
    "crowdgpt/client/core/storage.py", "crowdgpt/client/core/throughput.py",
    "crowdgpt/client/core/ui_prefs.py", "crowdgpt/client/device/__init__.py",
    "crowdgpt/client/device/accel.py", "crowdgpt/client/device/autopause.py",
    "crowdgpt/client/device/backend_setup.py", "crowdgpt/client/device/batch_sizing.py",
    "crowdgpt/client/device/device_state.py", "crowdgpt/client/device/gpu_pin.py",
    "crowdgpt/client/device/hardware.py", "crowdgpt/client/device/hwprobe.py",
    "crowdgpt/client/device/memory_estimate.py", "crowdgpt/client/device/memory_probe.py",
    "crowdgpt/client/device/offload_plan.py", "crowdgpt/client/device/optim_capability.py",
    "crowdgpt/client/device/placement.py", "crowdgpt/client/device/vram_budget.py",
    "crowdgpt/client/model/__init__.py", "crowdgpt/client/model/attention.py",
    "crowdgpt/client/model/base_weights.py", "crowdgpt/client/model/block_runner.py",
    "crowdgpt/client/model/compiling.py", "crowdgpt/client/model/embedding.py",
    "crowdgpt/client/model/engram.py", "crowdgpt/client/model/kernel_select.py",
    "crowdgpt/client/model/kernels.py", "crowdgpt/client/model/param_layout.py",
    "crowdgpt/client/model/residency.py", "crowdgpt/client/model/rotary.py",
    "crowdgpt/client/model/swiglu.py", "crowdgpt/client/model/tokenizer.py",
    "crowdgpt/client/model/transformer.py", "crowdgpt/client/model/transformer_block.py",
    "crowdgpt/client/training/__init__.py", "crowdgpt/client/training/adamw.py",
    "crowdgpt/client/training/cross_entropy.py", "crowdgpt/client/training/degrade_ladder.py",
    "crowdgpt/client/training/engram_adam.py", "crowdgpt/client/training/gradients.py",
    "crowdgpt/client/training/guard.py", "crowdgpt/client/training/head_projection.py",
    "crowdgpt/client/training/heap.py", "crowdgpt/client/training/learning_rate.py",
    "crowdgpt/client/training/loss_summary.py", "crowdgpt/client/training/lowmem/__init__.py",
    "crowdgpt/client/training/lowmem/mx250/__init__.py", "crowdgpt/client/training/lowmem/mx250/budget.py",
    "crowdgpt/client/training/lowmem/mx250/engram_pages.py", "crowdgpt/client/training/lowmem/mx250/head.py",
    "crowdgpt/client/training/lowmem/mx250/tiled.py", "crowdgpt/client/training/model_build.py",
    "crowdgpt/client/training/mtp.py", "crowdgpt/client/training/mtp_hook.py",
    "crowdgpt/client/training/multigpu.py", "crowdgpt/client/training/offload_adamw.py",
    "crowdgpt/client/training/paradigm_hook.py", "crowdgpt/client/training/paradigms/__init__.py",
    "crowdgpt/client/training/paradigms/dust.py", "crowdgpt/client/training/paradigms/mosaic.py",
    "crowdgpt/client/training/paradigms/registry.py", "crowdgpt/client/training/paradigms/relora.py",
    "crowdgpt/client/training/paradigms/solo.py", "crowdgpt/client/training/projection.py",
    "crowdgpt/client/training/round_autocast.py", "crowdgpt/client/training/rounds.py",
    "crowdgpt/client/training/task_meta.py", "crowdgpt/client/training/trainstep.py",
    "crowdgpt/client/training/unit_checkpoint.py", "crowdgpt/client/training/warmup.py",
    "crowdgpt/client/transfer/__init__.py", "crowdgpt/client/transfer/accounts.py",
    "crowdgpt/client/transfer/chunked_upload.py", "crowdgpt/client/transfer/client_headers.py",
    "crowdgpt/client/transfer/dataset.py", "crowdgpt/client/transfer/delta_codec.py",
    "crowdgpt/client/transfer/delta_encode.py", "crowdgpt/client/transfer/dense_delta.py",
    "crowdgpt/client/transfer/download.py", "crowdgpt/client/transfer/engram_delta.py",
    "crowdgpt/client/transfer/heartbeat.py", "crowdgpt/client/transfer/hf_cache.py",
    "crowdgpt/client/transfer/ngd1.py", "crowdgpt/client/transfer/round_wait.py",
    "crowdgpt/client/transfer/sparse.py", "crowdgpt/client/transfer/sparse_delta.py",
    "crowdgpt/client/transfer/spk2.py", "crowdgpt/client/transfer/task_fetch.py",
    "crowdgpt/client/transfer/transport.py", "crowdgpt/client/transfer/upload.py",
    "crowdgpt/client/transfer/weights.py",
)
# Manifest key that pins each package file, e.g.
# "crowdgpt/client/training/train.py" -> "sha256_pkg_client_training_train".
_PACKAGE_PINS = {f: "sha256_pkg_" + re.sub(r"[^a-z0-9]+", "_", f[len(PACKAGE) + 1:-3]).strip("_") for f in PACKAGE_FILES}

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

# sha256 of each package file, as pinned by the signed manifest that was read last.
_REMOTE_EXTRA = {}
# [manifest bytes, signature text] of that manifest; empty when the last read failed.
_REMOTE_MANIFEST = []

def _fetch_remote_version():
    del _REMOTE_MANIFEST[:]
    if not UPDATE_PUBKEYS: return None, None, None
    try:
        rv = requests.get(VERSION_URL, timeout=5); rv.raise_for_status()
        rs = requests.get(VERSION_SIG_URL, timeout=5); rs.raise_for_status()
        manifest = rv.content
        if not _verify_manifest(manifest, rs.text): return None, None, None
        # m: the manifest as a dictionary, e.g.
        #   {"version": "4.23", "sha256_clientpy": "9f2c...e41a", "sha256_clienthtml": "07b1...c9d0",
        #    "sha256_pkg_client_core_config": "5e3c...1b77", ..., "expires": "2027-06-05"}
        m = _parse_manifest(manifest)
        exp = m.get("expires")
        if exp and datetime.datetime.now(datetime.timezone.utc).date() > datetime.date.fromisoformat(exp): return None, None, None
        hash_py, hash_html = m.get("sha256_clientpy", "").lower(), m.get("sha256_clienthtml", "").lower()
        if not (_is_sha256(hash_py) and _is_sha256(hash_html)): return None, None, None
        # A package file the manifest pins must be well formed; a manifest that pins none of them
        # (any release before the package existed) still describes client.py and client.html.
        #   _fname  "crowdgpt/client/training/rounds.py"         a package file
        #   _key    "sha256_pkg_client_training_rounds"          its line in the manifest
        #   _h      "9f2c...e41a" (64 lowercase hex characters), or "" when the manifest has no such line
        for _fname, _key in _PACKAGE_PINS.items():
            _h = m.get(_key, "").lower()
            if _h:
                if not _is_sha256(_h): return None, None, None
                _REMOTE_EXTRA[_fname] = _h
            else:
                _REMOTE_EXTRA.pop(_fname, None)
        _REMOTE_MANIFEST[:] = [manifest, rs.text]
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
    return code, html

def _apply_update(new_files):
    if (not isinstance(new_files, tuple) or len(new_files) < 2
            or not all(isinstance(x, str) for x in new_files)): return False
    base = Path(__file__).resolve().parent
    targets = {base / n: c for n, c in zip(("client.py", "client.html"), new_files)}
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

def check_for_update():
    if getattr(torch.version, "hip", None) and os.environ.get("CROWDGPT_ROCM_AUTOUPDATE") != "1": return False
    remote, hash_py, hash_html = _fetch_remote_version()
    if not remote or _parse_version(remote) <= _parse_version(CLIENT_VERSION): return False
    downloaded = _download_new_client(remote, hash_py, hash_html)
    if downloaded and _apply_update(downloaded): return True
    return False

def _restart_self(resume_training=False):
    # resume_training=True only when an update lands WHILE training: the new process then logs back in and resumes by itself
    if resume_training: os.environ["CROWDGPT_RESUME_TRAINING"] = "1"
    else: os.environ.pop("CROWDGPT_RESUME_TRAINING", None)
    python = sys.executable; script = str(Path(__file__).resolve()); args = [python, script] + sys.argv[1:]
    if os.name == "nt":
        subprocess.Popen(args, close_fds=True, creationflags=0x00000008); sys.exit(0)
    else: os.execv(python, args)

def _package_version(base):
    """`__version__` of the package on disk, read without importing it."""
    try: text = (base / PACKAGE_VERSION_FILE).read_text(encoding="utf-8")
    except OSError: return None
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else None

# Whether the files on disk are the released ones, judged at start-up without the network:
#   "release"  client.py, client.html and every package file have the hash that the signed manifest
#              of this version pins;
#   "dev"      at least one differs or is not pinned (PACKAGE_DIFFERS names them). The files are used
#              as they are: this is what a checkout with local changes looks like, and nothing here
#              repairs, downloads or refuses anything;
#   "unknown"  no signed manifest of this version is on disk, so there is nothing to compare with.
# The manifest is the one the package was installed from, kept next to it by `_install_package`,
# or the one a checkout or a fresh install (a git clone) has in docs/.
PACKAGE_STATE, PACKAGE_DIFFERS = "unknown", ()
RELEASE_FILE = PACKAGE + "/release.txt"
_LOCAL_MANIFESTS = (RELEASE_FILE, "docs/version.txt")

def _local_release(base):
    """The signed manifest of this version found on disk, parsed, or None. Never raises.

    A file counts only if its signature verifies with the embedded keys. `expires` is not read:
    it stops an old release from being replayed as an update, and says nothing about files that
    are already installed.
    """
    for name in _LOCAL_MANIFESTS:
        try:
            raw = (base / name).read_bytes()
            # A git checkout that converts line ends hands over CRLF; what was signed has LF.
            for manifest in dict.fromkeys((raw, raw.replace(b"\r\n", b"\n"))):
                m = _parse_manifest(manifest)
                if m["version"] != CLIENT_VERSION: break            # of another release: not worth verifying
                if _verify_manifest(manifest, (base / (name + ".sig")).read_text(encoding="ascii")): return m
        except Exception: continue
    return None

def _package_state(base):
    """("release" | "dev" | "unknown", files that differ from the signed manifest). Reads only."""
    try:
        m = _local_release(base)
        if m is None: return "unknown", ()
        differs = []
        for name, key in (("client.py", "sha256_clientpy"), ("client.html", "sha256_clienthtml"), *_PACKAGE_PINS.items()):
            try: found = hashlib.sha256((base / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            except OSError: found = None
            if found is None or found != m.get(key, "").lower(): differs.append(name)
        return ("dev" if differs else "release"), tuple(differs)
    except Exception: return "unknown", ()

def _note_package_state(base):
    global PACKAGE_STATE, PACKAGE_DIFFERS
    PACKAGE_STATE, PACKAGE_DIFFERS = _package_state(base)

def _save_release(base):
    """Keep the signed manifest the package was just checked against, for `_local_release`.

    Only the manifest whose pins the install used is kept. The client runs without these two
    files (the state is then "unknown"), so a failure to write them is ignored.
    """
    try:
        if len(_REMOTE_MANIFEST) != 2: return
        manifest, sig = _REMOTE_MANIFEST
        m = _parse_manifest(manifest)
        if m["version"] != CLIENT_VERSION or any(m.get(k, "").lower() != _REMOTE_EXTRA.get(f) for f, k in _PACKAGE_PINS.items()): return
        for name, data in ((RELEASE_FILE + ".sig", sig.strip().encode("ascii") + b"\n"), (RELEASE_FILE, manifest)):
            try:
                if (base / name).read_bytes() == data: continue
            except OSError: pass
            tmp = base / (name + ".new")
            try:
                tmp.write_bytes(data); os.replace(tmp, base / name)
            finally:
                tmp.unlink(missing_ok=True)
    except Exception: pass

# Seconds to wait before each new attempt when the package cannot be fetched. Together they outlast
# the few minutes during which the CDN may still serve a manifest and files of two different pushes.
_PACKAGE_RETRY_DELAYS = (5, 15, 30, 60, 120, 300)

def _ensure_package():
    """Make crowdgpt/client match this client.py, fetching what is missing or stale.

    An update is applied by the *previous* client, which delivers client.py and client.html and
    nothing else. So this file checks its own package before importing it: a package of another
    version (or none, on the first update from a single-file client) is replaced by the files the
    signed manifest pins, each checked against its hash before any is written. A checkout or a
    fresh install already has the matching package and never reaches the network here.

    The previous client is gone by now, so a failure here must not need a repair by hand: the fetch
    is tried again with growing pauses (files already checked are kept), and when it gives up nothing
    on disk is trusted that was not verified, so the next start simply repeats the check.
    """
    base = Path(__file__).resolve().parent
    if _package_version(base) == CLIENT_VERSION and all((base / f).is_file() for f in _PACKAGE_PINS):
        return _note_package_state(base)
    fetched = {}
    for delay in _PACKAGE_RETRY_DELAYS + (None,):
        try:
            _install_package(base, fetched)
            return _note_package_state(base)
        except RuntimeError as e:
            if delay is None:
                raise RuntimeError(
                    f"{e}. CrowdGPT {CLIENT_VERSION} cannot start without its {PACKAGE}/client folder. Nothing "
                    f"needs to be repaired: start the client again later (when the network is back, or the "
                    f"release is fully published) and it will fetch the folder by itself.") from e
            log.warning(f"{PACKAGE} package: {e}; trying again in {delay} s")
            time.sleep(delay)

def _install_package(base, fetched):
    """One attempt of `_ensure_package`. `fetched` keeps the verified downloads between attempts."""
    remote, hash_py, hash_html = _fetch_remote_version()
    if remote and _parse_version(remote) > _parse_version(CLIENT_VERSION):
        # A newer release was published before this one got its package: the files of this version
        # are no longer served. Take the entry point of that release, as the updater would have.
        downloaded = _download_new_client(remote, hash_py, hash_html)
        if downloaded and _apply_update(downloaded):
            log.warning(f"release {remote} replaced {CLIENT_VERSION} before its package was fetched; restarting as {remote}")
            _restart_self(os.environ.get("CROWDGPT_RESUME_TRAINING") == "1")
        raise RuntimeError(f"the signed release is now version {remote} and its client.py could not be installed")
    if remote != CLIENT_VERSION:
        raise RuntimeError(
            f"the {PACKAGE}/client folder next to client.py is missing or is not version {CLIENT_VERSION}, and the "
            f"signed release " + (f"describes version {remote}" if remote else "could not be read (no network, or not published yet)"))
    for name in _PACKAGE_PINS:
        want = _REMOTE_EXTRA.get(name)
        if not want:
            raise RuntimeError(f"{name} is required and the signed release does not pin it")
        target = base / name
        try:
            if hashlib.sha256(target.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == want:
                fetched.pop(name, None); continue
        except OSError: pass
        if name in fetched and hashlib.sha256(fetched[name]).hexdigest() == want: continue
        fetched.pop(name, None)
        try:
            # The bytes as served: the hash must not depend on the charset the server declares.
            r = requests.get(PACKAGE_URL + name, timeout=60); r.raise_for_status(); code = r.content
        except Exception as e:
            raise RuntimeError(f"could not download {name}: {e}") from e
        if hashlib.sha256(code).hexdigest() != want:
            raise RuntimeError(f"{name} does not match the hash in the signed release")
        try: compile(code, name, "exec")
        except Exception as e:
            raise RuntimeError(f"{name} does not compile: {e}") from e
        fetched[name] = code
    # The file that carries the version this check reads is written last: an interrupted run
    # leaves the old version in place and the next start repeats the whole check. Each file is
    # flushed to disk before it takes its name, so a power cut cannot leave an empty module
    # under a version file that says the package is complete.
    try:
        for name in sorted(fetched, key=lambda n: n == PACKAGE_VERSION_FILE):
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            tmp = base / (name + ".new")
            with open(tmp, "wb") as f:
                f.write(fetched[name]); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, base / name)
    except OSError as e:
        raise RuntimeError(f"could not write {name}: {e}") from e
    # A run that was killed between writing a file and renaming it left its temporary copy behind.
    for stale in (base / PACKAGE).rglob("*.py.new"):
        try: stale.unlink()
        except OSError: pass
    if fetched: log.info(f"installed {len(fetched)} {PACKAGE} file(s) from the signed release")
    _save_release(base)

_ensure_package()
# The package checked above is the one to import, also when this file was loaded by path.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from crowdgpt.client.core import launcher as _launcher
_launcher.bind(globals())
from crowdgpt.client.app import webviewlib      # before torch, as in the single-file client
import torch

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name)
    if _stream is None:
        _stream = open(os.devnull, "w", encoding="utf-8")
    elif getattr(_stream, "buffer", None) is not None:
        _stream = io.TextIOWrapper(_stream.buffer, encoding="utf-8", errors="replace")
    setattr(sys, _stream_name, _stream)
del _stream_name, _stream
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
if PACKAGE_STATE == "dev":
    log.info(f"dev mode: {len(PACKAGE_DIFFERS)} file(s) differ from the signed release {CLIENT_VERSION} "
             f"({', '.join(PACKAGE_DIFFERS[:3])}{', ...' if len(PACKAGE_DIFFERS) > 3 else ''}); they are used as they are, "
             f"and updates are offered instead of installed (CROWDGPT_UPDATE_POLICY=auto installs them)")

from crowdgpt.client.core import phase_timing, errors, storage, ui_prefs, migration, device_id, filelog, config, jsonsafe, throughput, envvars, profiler
from crowdgpt.client.device import device_state, accel, gpu_pin, hwprobe, hardware, vram_budget, optim_capability, memory_estimate, batch_sizing, placement, offload_plan, autopause, backend_setup, memory_probe
from crowdgpt.client.model import param_layout, tokenizer, rotary, kernels, kernel_select, attention, swiglu, transformer_block, engram, compiling, base_weights, embedding, residency, block_runner, transformer
from crowdgpt.client.transfer import download, accounts, delta_codec, transport, client_headers, dataset, heartbeat, round_wait, task_fetch, chunked_upload, dense_delta, sparse_delta, engram_delta, ngd1, upload, hf_cache, weights, delta_encode
from crowdgpt.client.training import head_projection, degrade_ladder, mtp_hook, paradigm_hook, offload_adamw, engram_adam, adamw, unit_checkpoint, gradients, projection, warmup, guard, heap, learning_rate, task_meta, loss_summary, round_autocast, cross_entropy, trainstep, model_build, multigpu, rounds
from crowdgpt.client.app import webviewlib, richlib, icons, logos, win_icon, update_policy, event_sink, tui_text, run_control, webpage, arguments, stall_watchdog, hw_warmup, ui_watchdog, account_cli, doctor_probes, doctor_report, doctor, api_account, api_devices, api_updates, tui_events, tui_keys, tui_labels, tui_panels, tui, api_training, jsapi, gui, headless, web_runner, cli

_MODULES = (
    webviewlib, param_layout, richlib, phase_timing, errors, storage, ui_prefs, migration, device_id,
    filelog, download, config, accounts, delta_codec, device_state, jsonsafe, tokenizer, icons,
    logos, win_icon, accel, gpu_pin, hwprobe, hardware, vram_budget, optim_capability, memory_estimate,
    batch_sizing, transport, throughput, placement, rotary, kernels, kernel_select, attention, swiglu,
    transformer_block, engram, compiling, client_headers, dataset, heartbeat, round_wait, task_fetch, head_projection,
    degrade_ladder, chunked_upload, mtp_hook, envvars, offload_plan, paradigm_hook, offload_adamw, engram_adam, adamw,
    unit_checkpoint, gradients, projection, warmup, guard, heap, dense_delta, sparse_delta, engram_delta,
    ngd1, learning_rate, task_meta, upload, update_policy, hf_cache, weights, autopause, backend_setup,
    event_sink, tui_text, run_control, webpage, arguments, stall_watchdog, hw_warmup, ui_watchdog, account_cli,
    doctor_probes, doctor_report, doctor, base_weights, embedding, residency, api_account, api_devices, api_updates,
    tui_events, tui_keys, tui_labels, tui_panels, tui, delta_encode, loss_summary, round_autocast, memory_probe,
    profiler, cross_entropy, trainstep, block_runner, transformer, model_build, multigpu, rounds, api_training,
    jsapi, gui, headless, web_runner, cli,
)

def _owners(name):
    """The package modules whose namespace holds `name`."""
    return [m for m in _MODULES if name in vars(m)]

# `client.<name>` for names that moved into crowdgpt.client, so tools and tests that use the client
# as a module see what they saw when it was one file:
#   - reading a name gives the current value from the module that defines it;
#   - assigning or deleting it does so there (and in every module that imports it, for a shared
#     import such as `requests`), so `client.X = value` reaches the code that uses X;
#   - `vars(client)` shows this file's names followed by the package's, which is what lets
#     `mock.patch.object(client, "X", ...)` find X and put the original back afterwards.
# Names defined in this file are ordinary attributes.
def __getattr__(name):
    for m in _owners(name): return vars(m)[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

class _Client(types.ModuleType):
    @property
    def __dict__(self):
        return collections.ChainMap(globals(), *map(vars, _MODULES))

    def __setattr__(self, name, value):
        owners = _owners(name)
        if name in globals() or not owners: super().__setattr__(name, value)
        for m in owners: setattr(m, name, value)

    def __delattr__(self, name):
        owners = _owners(name)
        if name in globals() or not owners: super().__delattr__(name)
        for m in owners: delattr(m, name)

    def __dir__(self):
        return sorted(self.__dict__)

# A copy loaded by path and never registered in sys.modules has no module object to give the
# class to; reading still works through __getattr__ above.
_self = sys.modules.get(__name__)
if _self is not None and vars(_self) is globals(): _self.__class__ = _Client
del _self

if __name__ == "__main__":
    cli.main()
