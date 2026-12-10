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

import sys, io, re, base64, datetime, hashlib, logging, shutil, subprocess, time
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

# ---- update screen ----
# `_ensure_package` reports every step to `_package_progress`. A start that finds its package in
# place never gets there, so on a normal start nothing below runs: no import, no window, no port.
# When the package has to be fetched, the steps are printed on the terminal and, where the client
# shows an interface, on a screen in its place: the application window (desktop), or the address the
# web UI will listen on (--web). That screen is the page below, held in this file because nothing
# else is verified yet: it loads nothing from the network or the disk, and its status holds the
# progress and the version only (no path, no account, no error text), with no way to act on the client.
_UPDATE = {"crowdgpt_update": 1, "version": CLIENT_VERSION, "state": "checking", "text": "", "reason": "",
           "file": 0, "files": 0, "attempt": 0, "attempts": 0, "until": 0.0}
_UPDATE_SCREEN = {}
_UPDATE_STATUS_PATH = "/crowdgpt-update-status"
_UPDATE_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CrowdGPT</title><style>
:root{--bg:#fafaf9;--card:#fff;--soft:#f0f0ee;--text:#111113;--dim:#3a3a40;--muted:#6b6b73;--border:#e4e4e1;--accent:#16a34a;--accent-dim:#15803d;--warn:#b45309;--err:#dc2626}
.dark{color-scheme:dark;--bg:#1a1a1e;--card:#242428;--soft:#2e2e33;--text:#e8e8ec;--dim:#b8b8be;--muted:#888890;--border:#3a3a40;--accent:#22c55e;--accent-dim:#4ade80;--warn:#fbbf24;--err:#f87171}
*{margin:0;padding:0;box-sizing:border-box}html,body{height:100%}
body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;display:flex;align-items:center;justify-content:center}
.card{width:min(440px,90vw);background:var(--card);border:1px solid var(--border);border-radius:8px;padding:24px 26px}
h1{font-size:18px;font-weight:600}h1 span{color:var(--accent)}
#ver{font-size:12.5px;color:var(--muted);margin-bottom:16px}#status{color:var(--dim);margin-bottom:12px;min-height:21px}
.bar{height:10px;background:var(--soft);border:1px solid var(--border);border-radius:5px;overflow:hidden}
.fill{height:100%;width:0;background:linear-gradient(90deg,var(--accent-dim),var(--accent));transition:width .25s ease}
.bar.indet .fill{width:35%;transition:none;animation:indet 1.15s ease-in-out infinite}.bar.off{visibility:hidden}
@keyframes indet{0%{margin-left:-35%}100%{margin-left:100%}}
#count,#wait{margin-top:10px;font-family:'JetBrains Mono',ui-monospace,Menlo,monospace;font-size:11px;color:var(--muted);min-height:17px}
#wait{color:var(--warn)}#reason{margin-top:6px;font-size:12.5px;color:var(--muted)}.failed #status{color:var(--err)}
</style></head><body><div class="card"><h1>Updating <span>CrowdGPT</span></h1><div id="ver">&nbsp;</div>
<div id="status">Preparing the update.</div><div class="bar indet" id="bar"><div class="fill" id="fill"></div></div>
<div id="count"></div><div id="wait"></div><div id="reason"></div></div><script>
(function(){var th=null;try{th=localStorage.getItem('crowdgpt-theme')}catch(e){}
if(th==='dark'||(!th&&window.matchMedia&&matchMedia('(prefers-color-scheme: dark)').matches))document.documentElement.className='dark';
var desktop='__DESKTOP__'==='1',last=null,lost=0;function el(i){return document.getElementById(i)}
function clock(n){return n<60?n+' s':Math.floor(n/60)+' min '+(n%60<10?'0':'')+n%60+' s'}
function show(s){last=s;lost=0;var det=s.state==='downloading'&&s.files>0;
el('ver').textContent='Version '+s.version;el('status').textContent=s.text;
el('bar').className='bar'+(s.state==='failed'||s.state==='waiting'?' off':det?'':' indet');
el('fill').style.width=det?Math.round(100*s.file/s.files)+'%':'';el('count').textContent=det?'File '+s.file+' of '+s.files:'';
el('wait').textContent=s.state==='waiting'?'Next try in '+clock(s.wait)+' (try '+s.attempt+' of '+s.attempts+')':'';
el('reason').textContent=s.reason||'';document.body.className=s.state}
function gone(){if(!last||last.state==='failed')return;lost++;var over=last.state==='done'||last.state==='restarting';
if(over||lost>3){el('status').textContent=over?last.text:'Waiting for CrowdGPT to answer.';el('bar').className='bar indet';el('count').textContent=el('wait').textContent=el('reason').textContent=''}}
function tick(){var p;if(desktop){if(!(window.pywebview&&pywebview.api&&pywebview.api.status))return;p=pywebview.api.status()}
else p=fetch('__STATUS__',{cache:'no-store',credentials:'omit'}).then(function(r){return r.text()}).then(function(t){
var j=null;try{j=JSON.parse(t)}catch(e){}if(j&&j.crowdgpt_update)return j;location.reload();return null});
p.then(function(s){if(s)show(s)},gone)}
setInterval(tick,1000);tick()})();</script></body></html>
""".replace("__STATUS__", _UPDATE_STATUS_PATH)

def _update_say(text):
    """A line for the terminal that shows before logging is configured, and never fails."""
    try: print(f"[{'repair' if 'repair' in _UPDATE_SCREEN else 'update'}] {text}", file=sys.stderr, flush=True)
    except Exception: pass
    try: (_UPDATE_SCREEN.get("repair") or str)(text)      # a repair asked from the dashboard shows the lines there too
    except Exception: pass

def _update_reason(message):
    """Why a try failed, in words for the volunteer: never a path, an address or an error text."""
    m = str(message)
    if "could not write" in m: return "CrowdGPT could not save the new files in its folder (disk full, or no permission to write)."
    if "could not download" in m: return "A file could not be downloaded. Please check the internet connection."
    if "could not be read" in m: return "The download server did not answer, or the new version is not published yet."
    return "The new version is still being published. This usually takes a few minutes."

def _update_status():
    """What the update screen shows: the step, the counts and the version."""
    s = dict(_UPDATE); until = s.pop("until")
    s["wait"] = max(0, int(round(until - time.monotonic()))) if s["state"] == "waiting" else 0
    return s

def _package_progress(event, **info):
    """Every step of `_ensure_package` is reported here, and only here.

    Events: start (a fetch is needed), checking (reading the signed release), downloading and
    verified (name=), writing (count=), waiting (seconds=, reason=: before a new try), restarting
    (version=: a newer release takes over), done (count=), failed (reason=: gave up).
    """
    try:
        names = list(_PACKAGE_PINS); u = {"state": event, "reason": ""}; line = None
        if event == "start":
            u.update(state="checking", attempt=0, text=f"CrowdGPT is getting the files of version {CLIENT_VERSION}.")
            if "mode" in _UPDATE_SCREEN: line = ""   # the fetch behind the window starts a second time
        elif event == "checking": u["text"] = "Checking the new version."
        elif event in ("downloading", "verified"):
            u.update(state="downloading", file=names.index(info["name"]) + 1, files=len(names), text="Downloading the update.")
            line = ""                               # one line every two seconds is enough for the terminal
            if event == "downloading" and time.monotonic() - _UPDATE_SCREEN.get("said", -9.0) >= 2.0:
                _UPDATE_SCREEN["said"] = time.monotonic(); line = f"Downloading file {u['file']} of {u['files']}."
        elif event == "writing":
            u["text"] = "Saving the new files."
            if not info.get("count", 1): line = ""
        elif event == "waiting":
            u.update(attempt=_UPDATE["attempt"] + 1, attempts=len(_PACKAGE_RETRY_DELAYS), until=time.monotonic() + info["seconds"],
                     reason=_update_reason(info.get("reason")), text="The update is not finished yet. CrowdGPT will try again by itself.")
            line = f"{u['reason']} Trying again in {info['seconds']} seconds (try {u['attempt']} of {u['attempts']})."
        elif event == "restarting": u["text"] = "A newer version is available. CrowdGPT is restarting."
        elif event == "done":
            u["text"] = "Update finished. CrowdGPT is starting."
            if "repair" in _UPDATE_SCREEN: line = ""   # `_repair` says what was restored, and nothing starts
        elif event == "failed":
            u.update(reason=_update_reason(info.get("reason")),
                     text="The update could not be finished. Start CrowdGPT again later; nothing needs to be repaired.")
            line = f"{u['text']} {u['reason']}"
        else: return
        _UPDATE.update(u)
        if line != "": _update_say(u["text"] if line is None else line)
        if event == "start" and "mode" not in _UPDATE_SCREEN: _update_screen_open()
        elif event in ("restarting", "done", "failed"): _UPDATE_SCREEN.pop("stop", lambda linger: None)(4.0 if event == "failed" else 2.0)
    except Exception as e:                          # the display must never fail the fetch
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
    if __name__ != "__main__" or os.environ.get("CROWDGPT_UPDATE_SCREEN", "1") == "0": return None
    if "-h" in sys.argv[1:] or any(_cli_option(n, k) is not None for n, k in
                                   (("--help", 5), ("--version", 4), ("--doctor", 4), ("--repair", 5), ("--register", 5), ("--login", 3))): return None
    if _cli_option("--web", 5) is not None: return "web"
    if _cli_option("--headless", 5) is not None: return None
    if sys.platform.startswith("linux") and not any(os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")): return None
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
    if not 1 <= port <= 65535: raise ValueError(f"web port must be 1-65535, got {port}")
    extra = {h.strip().lower() for h in os.environ.get("CROWDGPT_WEB_ALLOWED_HOSTS", "").split(",") if h.strip()}
    bind = host.strip("[]").lower()
    allowed = None if "*" in extra or bind in ("0.0.0.0", "::") else extra | {"localhost", "127.0.0.1", "::1", bind}
    return host, port, allowed

def _update_screen_serve(host, port, allowed=None):
    """Serve the update screen at the web UI's address until the returned stop(linger) is called,
    which frees the port for the web UI. GET only: the page, and its status as JSON. A busy port is
    tried again every few seconds and never stops the fetch. Standard library only."""
    import http.server, json, socket, threading
    from urllib.parse import urlsplit
    stop, seen = threading.Event(), [-9.0]

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout, server_version, sys_version = 10, "CrowdGPT", ""
        def log_message(self, *args): pass          # the address may carry the web UI's ?token=
        def do_GET(self):
            try: name = urlsplit("//" + self.headers.get("Host", "")).hostname
            except ValueError: name = None
            path = self.path.split("?", 1)[0]
            if allowed is not None and name not in allowed: code, kind, body = 400, "text/plain", b""
            elif path == _UPDATE_STATUS_PATH:
                seen[0] = time.monotonic(); code, kind, body = 200, "application/json", json.dumps(_update_status()).encode()
            # Every other address answers with the page; only / says 200, so a health check or a
            # dashboard left open in a browser reads "not ready" rather than a wrong answer.
            else: code, kind, body = (200 if path == "/" else 503), "text/html; charset=utf-8", _UPDATE_HTML.encode()
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer"),
                         ("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                                     "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")):
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

    class Server(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        allow_reuse_address = os.name != "nt"       # on Windows the option would let two programs share the port

    def serve():
        told = False
        while not stop.is_set():
            try: server = Server((host.strip("[]"), port), Handler); break
            except OSError:
                if not told: _update_say(f"the update page cannot be shown: port {port} is in use. The update continues."); told = True
                stop.wait(3.0)
        else: return
        with server:
            _update_say(f"progress is also shown at http://{host}:{port}/")
            server.timeout = 0.2
            while not stop.is_set(): server.handle_request()

    thread = threading.Thread(target=serve, name="update-screen", daemon=True); thread.start()
    def stop_serving(linger=0.0):
        if time.monotonic() - seen[0] < 5.0: threading.Event().wait(linger)     # let an open page read the last step
        stop.set(); thread.join(10.0)
    return stop_serving

def _update_screen_open():
    """Show the update screen where the interface will be. Desktop: does not return when a window
    opened (the fetch runs behind it and the process then restarts or exits)."""
    _UPDATE_SCREEN["mode"] = mode = _update_screen_mode()
    if mode == "web":
        try: _UPDATE_SCREEN["stop"] = _update_screen_serve(*_update_screen_address())
        except Exception as e: _update_say(f"the update page cannot be shown ({type(e).__name__}: {e}). The update continues.")
    elif mode == "desktop": _update_screen_desktop()

def _update_screen_desktop():
    """The update screen in the application window. A GUI toolkit owns the main thread, so the
    fetch moves to a worker thread (a second `_ensure_package`, the caller's stays suspended), and
    as pywebview starts once per process the real window comes from a restart: the new process finds
    its package and starts normally. Closing the window stops the client; files are written whole
    or not at all, so the next start carries on. Returns only when no window can be shown."""
    try:
        import threading
        if sys.platform.startswith("linux") and os.environ.get("CROWDGPT_WEBKIT_GPU", "0") != "1":      # as webviewlib.py
            os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1"); os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")
        import webview
        logging.getLogger("pywebview").setLevel(logging.CRITICAL)
        api = type("UpdateScreen", (), {"status": lambda self: _update_status()})()
        window = webview.create_window("CrowdGPT", html=_UPDATE_HTML.replace("__DESKTOP__", "1"), js_api=api, width=540, height=380)
    except Exception as e:
        return _update_say(f"no window for the update ({type(e).__name__}); progress is shown here.")
    outcome, no_window = [], threading.Event()

    def finish():
        if not outcome: _update_say("Update interrupted: the window was closed. It continues at the next start."); sys.exit(0)
        if outcome[0] is None: _restart_self(os.environ.get("CROWDGPT_RESUME_TRAINING") == "1")
        if isinstance(outcome[0], SystemExit): raise outcome[0]
        sys.exit(f"CrowdGPT: {outcome[0]}")

    def fetch():
        try: _ensure_package(); outcome.append(None)
        except SystemExit as e: outcome.append(e)   # `_restart_self` on Windows: the new process is started
        except BaseException as e: outcome.append(e); return        # the window keeps the final message until it is closed
        if no_window.is_set(): return
        try: time.sleep(1.5); window.destroy()      # long enough to read the last line
        except Exception:
            try: finish()                           # the window cannot be closed: leave from here
            finally: os._exit(0)

    worker = threading.Thread(target=fetch, name="package-fetch", daemon=True); worker.start()
    opened = False
    try: webview.start(); opened = window.events.shown.is_set()
    except Exception: pass
    if not opened:                                  # no window was ever shown: that is not the volunteer closing it
        no_window.set(); _update_say("the update window could not open; progress is shown here.")
        worker.join()
    finish()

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
    _package_progress("start")
    for delay in _PACKAGE_RETRY_DELAYS + (None,):
        try:
            _install_package(base, fetched)
            return _note_package_state(base)
        except RuntimeError as e:
            if delay is None:
                _package_progress("failed", reason=str(e))
                raise RuntimeError(
                    f"{e}. CrowdGPT {CLIENT_VERSION} cannot start without its {PACKAGE}/client folder. Nothing "
                    f"needs to be repaired: start the client again later (when the network is back, or the "
                    f"release is fully published) and it will fetch the folder by itself.") from e
            log.warning(f"{PACKAGE} package: {e}; trying again in {delay} s")
            _package_progress("waiting", seconds=delay, reason=str(e))
            time.sleep(delay)

def _install_package(base, fetched, release=None, backup=False):
    """One attempt of `_ensure_package`. `fetched` keeps the verified downloads between attempts.
    `_repair` passes the `release` it has just read (version, client.py hash, client.html hash) and
    `backup=True`: a file that is replaced then stays next to the new one as `<name>.bak`."""
    if release is None: _package_progress("checking")
    remote, hash_py, hash_html = release or _fetch_remote_version()
    if remote and _parse_version(remote) > _parse_version(CLIENT_VERSION):
        # A newer release was published before this one got its package: the files of this version
        # are no longer served. Take the entry point of that release, as the updater would have.
        downloaded = _download_new_client(remote, hash_py, hash_html)
        if downloaded and _apply_update(downloaded):
            log.warning(f"release {remote} replaced {CLIENT_VERSION} before its package was fetched; restarting as {remote}")
            _package_progress("restarting", version=remote)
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
        _package_progress("downloading", name=name)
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
        _package_progress("verified", name=name)
    # The file that carries the version this check reads is written last: an interrupted run
    # leaves the old version in place and the next start repeats the whole check. Each file is
    # flushed to disk before it takes its name, so a power cut cannot leave an empty module
    # under a version file that says the package is complete.
    _package_progress("writing", count=len(fetched))
    try:
        for name in sorted(fetched, key=lambda n: n == PACKAGE_VERSION_FILE):
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            tmp = base / (name + ".new")
            with open(tmp, "wb") as f:
                f.write(fetched[name]); f.flush(); os.fsync(f.fileno())
            if backup and (base / name).is_file(): shutil.copy2(base / name, base / (name + ".bak"))
            os.replace(tmp, base / name)
    except OSError as e:
        raise RuntimeError(f"could not write {name}: {e}") from e
    # A run that was killed between writing a file and renaming it left its temporary copy behind.
    for stale in (base / PACKAGE).rglob("*.py.new"):
        try: stale.unlink()
        except OSError: pass
    if fetched: log.info(f"installed {len(fetched)} {PACKAGE} file(s) from the signed release")
    _save_release(base)
    _package_progress("done", count=len(fetched))

# ---- repair ----
# `python client.py --repair`, and the Repair button of the dashboard (crowdgpt/client/app/api_updates.py),
# put back every file that differs from the signed release. Outside an update this is the only code
# that replaces a differing file, and it runs only when the user asks for it: nothing at start-up
# calls it, so an edited checkout keeps running untouched (see PACKAGE_STATE). The hashes come from
# the signed manifest read from the network at that moment, never from the copy kept on disk.
def _file_hash(path):
    """sha256 of a file as the manifest pins it (line ends of a Windows checkout do not count), or None."""
    try: return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError: return None

def _repair(say=None):
    """Restore client.py, client.html and the package files that differ from the signed release.

    Returns (names of the restored files, newer). When the signed release is newer than this client,
    repairing means installing it: its client.py and client.html are put in place the way an update
    does, `newer` is its version, and its package is fetched by that client.py when it runs. Raises
    RuntimeError with a plain sentence when the repair is not possible or could not be finished.

    Every download is checked against its hash before any file is written; a file that is replaced
    stays next to the new one as `<name>.bak` (the copy of the previous repair is overwritten). A
    failed download is tried again with the pauses of `_ensure_package`. `say` receives each line
    that is printed. The caller decides what happens next: this function never restarts anything.
    """
    base = Path(__file__).resolve().parent
    _UPDATE_SCREEN["repair"] = say
    _UPDATE["attempt"] = 0
    try:
        names = ("client.py", "client.html") + PACKAGE_FILES
        had, fetched = {n: _file_hash(base / n) for n in names}, {}
        for delay in _PACKAGE_RETRY_DELAYS + (None,):
            _update_say("Reading the signed release.")
            release = remote, hash_py, hash_html = _fetch_remote_version()
            if not remote:
                raise RuntimeError("the signed release could not be read (no network, or it is not published yet); nothing was changed")
            newer = _parse_version(remote) > _parse_version(CLIENT_VERSION)
            if not newer and remote != CLIENT_VERSION:
                raise RuntimeError(f"the signed release is version {remote} and this client is {CLIENT_VERSION}, an unreleased or "
                                   f"development build that no release describes; nothing was changed")
            if not newer and not all(f in _REMOTE_EXTRA for f in PACKAGE_FILES):
                raise RuntimeError(f"the signed release {remote} does not describe the {PACKAGE} folder (it was signed before "
                                   f"that folder existed); nothing was changed")
            if newer: _update_say(f"The signed release is version {remote}, newer than this client ({CLIENT_VERSION}): "
                                  f"repairing means installing version {remote}.")
            try:
                pins = {"client.py": hash_py, "client.html": hash_html, **_REMOTE_EXTRA}
                entry = None
                if newer or had["client.py"] != hash_py or had["client.html"] != hash_html:
                    entry = _download_new_client(remote, hash_py, hash_html)
                    if entry is None: raise RuntimeError("could not download client.py and client.html as the signed release pins them")
                if not newer: _install_package(base, fetched, release, backup=True)
                if entry and not _apply_update(entry): raise RuntimeError("could not write client.py and client.html")
                return [n for n in (names[:2] if newer else names) if had[n] != pins.get(n)], (remote if newer else None)
            except RuntimeError as e:
                if delay is None: raise
                _package_progress("waiting", seconds=delay, reason=str(e))
                time.sleep(delay)
    finally:
        _UPDATE_SCREEN.pop("repair", None)

def _repair_cli():
    """`--repair`: plain lines on the terminal and the exit status (0: the files are the released ones).
    Training does not start. A client.py that was replaced is not run: the work is done, so the process
    ends and the next start uses the restored file. The one exception is a newer release, whose
    client.py takes over in a child process with the same arguments to restore its own package files."""
    try: restored, newer = _repair()
    except (Exception, KeyboardInterrupt) as e: restored, newer = e, None
    _UPDATE_SCREEN["repair"] = None                 # the lines below belong to the repair as well
    if isinstance(restored, BaseException):
        _update_say(f"The repair was not done: {str(restored) or 'interrupted'}.")
        return 1
    if newer:
        _update_say(f"client.py and client.html of version {newer} are installed; it now restores its other files.")
        return subprocess.call([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:])
    if not restored: _update_say(f"Nothing to repair: every file matches the signed release {CLIENT_VERSION}.")
    else: _update_say(f"Repaired: {len(restored)} file(s) restored from the signed release {CLIENT_VERSION} ({', '.join(restored[:5])}"
                      f"{', ...' if len(restored) > 5 else ''}). The previous copies are kept next to them as <name>.bak.")
    return 0

if __name__ == "__main__" and _cli_option("--repair", 5) is not None and "-h" not in sys.argv[1:] and _cli_option("--help", 5) is None:
    sys.exit(_repair_cli())         # before the package is imported: it may be too damaged to import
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
             f"and updates are offered, never installed unasked")

from crowdgpt.client.core import phase_timing, errors, storage, ui_prefs, migration, device_id, filelog, config, jsonsafe, throughput, envvars, profiler
from crowdgpt.client.device import device_state, accel, gpu_pin, hwprobe, hardware, vram_budget, optim_capability, memory_estimate, batch_sizing, placement, offload_plan, autopause, backend_setup, memory_probe
from crowdgpt.client.model import param_layout, tokenizer, rotary, kernels, kernel_select, attention, swiglu, transformer_block, engram, compiling, base_weights, embedding, residency, block_runner, transformer
from crowdgpt.client.transfer import download, accounts, delta_codec, transport, client_headers, dataset, heartbeat, round_wait, task_fetch, chunked_upload, dense_delta, sparse_delta, engram_delta, ngd1, upload, hf_cache, weights, delta_encode
from crowdgpt.client.training import head_projection, degrade_ladder, mtp_hook, paradigm_hook, offload_adamw, engram_adam, adamw, unit_checkpoint, gradients, projection, warmup, guard, heap, learning_rate, task_meta, loss_summary, round_autocast, cross_entropy, trainstep, model_build, multigpu, rounds
from crowdgpt.client.app import webviewlib, richlib, icons, logos, win_icon, update_policy, event_sink, tui_text, run_control, webpage, arguments, stall_watchdog, hw_warmup, ui_watchdog, account_cli, doctor_probes, doctor_report, doctor, api_account, api_devices, api_updates, tui_events, tui_keys, tui_labels, tui_panels, tui, api_training, jsapi, gui, headless, web_runner, cli

# Every module of the package is imported above under its own name, so code that loads this file
# reaches the client's code as `client.<module>.<name>`, e.g. `client.rounds.run_single_round_wrapper`.

if __name__ == "__main__":
    cli.main()
