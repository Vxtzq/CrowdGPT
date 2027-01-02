"""Update consent (off / ask / auto), the between-rounds update check (it waits for the upload in flight before it installs), and the look for a newer release while the window is idle"""
import json, logging, os, threading, time
import torch

from crowdgpt.client.core import envvars, launcher, storage, package_state
from crowdgpt.client.device import device_state
from crowdgpt.client.transfer import upload

log = logging.getLogger("client")


# ---- update consent (asked once, in the GUI, on a fresh install) ----
UPDATE_POLICY_FILE = storage.CHECKPOINT_DIR / "update_policy.json"
GITHUB_URL = "https://github.com/Vxtzq/CrowdGPT"
_UPDATE_ALIASES = {"a": "off", "off": "off", "never": "off", "no": "off", "0": "off",
                   "b": "ask", "ask": "ask",
                   "c": "auto", "auto": "auto", "yes": "auto", "1": "auto"}
_UPDATE_PROMPTED = set()             # versions already announced this session (ask mode shows each once)

class _Approval(threading.Event):
    """"Update now" pressed while a round was running. It holds the version the notice showed, and only
    that version gets installed at the round boundary."""
    version = None
    def approve(self, version):
        self.version = version; self.set()
    def clear(self):
        self.version = None; super().clear()

_UPDATE_APPROVED = _Approval()       # user pressed "Update now" while a round was running: apply at the round boundary
_UPDATE_LAST_OFFER = None            # the last version the update notice announced
_REPAIR_RUNNING = threading.Lock()   # held while the dashboard's Repair runs: one at a time, and training does not start
REPAIR_UPLOAD_WAIT = 600             # seconds a repair waits for the upload in flight before it gives up

def _repair_blocks_restart():
    """True, with a log line, when a repair began after the update was installed: restarting would cut into it.
    The handoff the update wrote makes the next start finish the update."""
    if not _REPAIR_RUNNING.locked(): return False
    log.info("[update] a repair is running: the new version is installed, and takes over at the next start")
    return True

def _approve_update(version=None):
    """Record "Update now" for `version`, the one the notice showed (the last one announced if the page did not say)."""
    _UPDATE_APPROVED.approve(str(version) if version else _UPDATE_LAST_OFFER)

def _update_mode():
    """off | ask | auto | pending. CROWDGPT_UPDATE_POLICY (a/b/c or off/ask/auto) wins, then the saved choice;
    in dev mode 'auto' becomes 'ask', wherever it came from.
    Nothing chosen yet: the desktop GUI is 'pending' (no update installs until the user answers the popup);
    headless/CLI/web/Docker keep the historical behaviour, 'auto'."""
    env = os.environ.get("CROWDGPT_UPDATE_POLICY", "").strip().lower()
    mode = _UPDATE_ALIASES.get(env)
    if not mode:
        try: mode = _UPDATE_ALIASES.get(str(json.loads(UPDATE_POLICY_FILE.read_text(encoding="utf-8")).get("mode", "")).lower())
        except Exception: pass
    mode = mode or ("pending" if device_state._GUI_MODE else "auto")
    # Dev mode (files that differ from the signed release, see core/package_state.py): an update
    # would replace the edited files, so it is offered, never installed unasked, whatever was chosen.
    if mode == "auto" and _dev_mode(): return "ask"
    return mode

def _dev_mode():
    return package_state.STATE == "dev"

def _save_update_mode(mode):
    mode = _UPDATE_ALIASES.get(str(mode).strip().lower())
    if not mode: return None
    storage._write_private(UPDATE_POLICY_FILE, json.dumps({"mode": mode, "chosen_at": int(time.time())}))
    return mode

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
    rocm_off = rocm.lower() in ("0", "false", "no", "off") and bool(getattr(torch.version, "hip", None))
    return bool(envvars.env_flag("CROWDGPT_NO_UPDATE", False)) or rocm_off

def _no_update_text():
    """What "Update now" says when `check_for_update()` installed nothing: a refused release (with the reason
    client.py logged as `Update refused: ...`) or no newer release at all."""
    reason = launcher._LAST_REFUSAL
    if reason: return f"Update refused: {reason}."
    failure = launcher._LAST_FAILURE
    if failure: return f"Update not done: {failure}."
    return "No newer release: this client is up to date (or the release server could not be reached)."

def _offer_update(emit):
    """'Ask' mode: announce a newer signed release once per version; nothing is downloaded or installed."""
    remote, _hp, _hh = launcher._fetch_remote_version()
    if not remote or launcher._parse_version(remote) <= launcher._parse_version(launcher.CLIENT_VERSION): return None
    if remote not in _UPDATE_PROMPTED:
        global _UPDATE_LAST_OFFER
        _UPDATE_PROMPTED.add(remote); _UPDATE_LAST_OFFER = remote
        emit('update_available', {"version": remote, "current": launcher.CLIENT_VERSION, "url": GITHUB_URL + "/commits/release"})
    return remote

def _available_text(remote):
    """The line that says, with no dashboard to show a notice in, that release `remote` is available and how to install it."""
    how = ("python client.py --repair installs it, keeping your changed files as <name>.bak" if _dev_mode()
           else "start once with CROWDGPT_UPDATE_POLICY=auto to install it")
    return (f"[update] version {remote} is available; this client is {launcher.CLIENT_VERSION}. "
            f"The update policy is 'ask', so nothing was installed: {how}.")

def _check_at_start():
    """A headless start. 'auto': install a newer signed release and restart. 'ask': there is no
    dashboard to offer it in, so say once, in the log, that one is available and how to install it."""
    mode = _update_mode()
    if mode == "auto":
        if launcher.check_for_update(): launcher._restart_self()
    elif mode == "ask":
        remote = _offer_update(lambda *_: None)
        if remote: log.warning(_available_text(remote))

def _on_update_required(emit, stop=None):
    """The coordinator refuses this client version (HTTP 426), and the run is about to end. 'Auto': install a newer
    release and restart (the between-rounds path, which waits for the upload in flight). 'Ask': there is nothing
    to click in a terminal, so say how to install it, even if the notice was already given once."""
    if _update_mode() == "ask":
        remote = _offer_update(lambda *_: None)
        if remote: log.warning(_available_text(remote))
        return
    if stop is not None and stop(): return            # the user asked to stop: the update happens at the next start
    _check_updates_between_rounds(emit, stop)

def _check_updates_between_rounds(emit, stop=None, resume=lambda: True):
    """Install a newer release and restart. The task that just ended is usually still uploading, and a restart
    would kill that upload: the training loops pass `stop` (true once the user wants to stop), and a release that
    is ready to install then waits for the upload. Without `stop` a running upload leaves the update for later.
    `resume` says, right before the restart, whether the new client starts training by itself."""
    try:
        mode = _update_mode()
        if mode in ("off", "pending") or _REPAIR_RUNNING.locked(): return    # a repair swaps files: no update meanwhile
        if stop is not None and stop(): return             # the user asked to stop: no install, no restart into training; the next start updates
        if mode == "ask" and not _UPDATE_APPROVED.is_set():
            _offer_update(emit); return
        if upload._upload_active() and stop is None: return
        version, files = launcher._newer_release()         # downloaded and checked once: this is what gets installed
        if not version: return
        if mode == "ask" and version != getattr(_UPDATE_APPROVED, "version", None):
            # The user agreed to the version they were shown, not to this newer one, so ask again
            _UPDATE_APPROVED.clear(); _offer_update(emit)
            return
        if upload._upload_active() and stop is None:
            log.info(f"[update] version {version} is ready, but an upload is running: the update waits for a later check")
            return
        if upload._upload_active():
            emit('log', f"🔄 Version {version} is ready: restarting as soon as the upload finishes."); emit('status', 'waiting')
            while upload._upload_active() and not stop(): time.sleep(0.5)
            if stop(): return
        applied = launcher._apply_update(files)
        if _UPDATE_APPROVED.is_set():
            # Tried once. If it failed, the notice may show again so the user can choose again
            _UPDATE_APPROVED.clear()
            if not applied: _UPDATE_PROMPTED.discard(version)
        if applied:
            emit('log', "🔄 Updated to a new version — restarting..."); emit('status', 'idle'); time.sleep(2)
            if not _repair_blocks_restart() and not upload._upload_active(): launcher._restart_self(resume_training=resume())
    except Exception as e: log.debug(f"[update] check between rounds failed: {e}")

def _lab_busy(api):
    lab = getattr(api, "_lab", None)
    return bool(lab is not None and lab.busy())

def _idle_busy(api):
    """Something that an update must not interrupt (or whose files it must not swap): an upload, a repair, a round."""
    return (upload._upload_active() or _REPAIR_RUNNING.locked() or
            _lab_busy(api) or
            (api.thread is not None and api.thread.is_alive()))

def _idle_install(api):
    """'Auto' while the window is idle: download the newer release, look at the guards again (the download took
    a while: someone may have pressed Start, an upload may have begun), then install it and restart. The
    restart resumes training only if Start was pressed in the meantime."""
    version, files = launcher._newer_release()
    if not version or _idle_busy(api) or _update_mode() != "auto": return
    if not launcher._apply_update(files): return
    api.emit('log', f"🔄 Updated to version {version} while idle — restarting...")
    time.sleep(2)
    if _repair_blocks_restart() or upload._upload_active() or _lab_busy(api): return
    launcher._restart_self(resume_training=bool(api.thread is not None and api.thread.is_alive()))

def _idle_update_start(api, every=1800.0, first=60.0):
    """While the window is open and nothing trains, look for a newer release now and then. 'Ask' shows the update
    notice (once per version). 'Auto' installs it and restarts (CD-087); dev mode makes 'auto' behave as 'ask', so
    edited files are never replaced unasked. Nothing happens while a round trains, an upload runs or a repair
    runs: a repair reads the release's file list from the shared manifest, and a newer release read in the
    middle would mix two releases. During training the check between tasks does the update."""
    def run():
        time.sleep(first)
        while True:
            try:
                if not _idle_busy(api):
                    mode = _update_mode()
                    if mode == "ask": _offer_update(api.emit)
                    elif mode == "auto": _idle_install(api)
            except Exception: pass
            time.sleep(every)
    threading.Thread(target=run, daemon=True, name="crowdgpt-idle-update").start()
