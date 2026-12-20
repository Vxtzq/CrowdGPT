"""Update consent (off / ask / auto), the between-rounds update check (it waits for the upload in flight before it installs), and the look for a newer release while the window is idle"""
import json, logging, os, sys, threading, time
import torch

from crowdgpt.client.core import launcher, storage, package_state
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
_UPDATE_APPROVED = threading.Event() # user pressed "Update now" while a round was running: apply at the round boundary
_REPAIR_RUNNING = threading.Lock()   # held while the dashboard's Repair runs: one at a time, and training does not start
REPAIR_UPLOAD_WAIT = 600             # seconds a repair waits for the upload in flight before it gives up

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
    rocm_off = rocm == "0" and bool(getattr(torch.version, "hip", None))
    return os.environ.get("CROWDGPT_NO_UPDATE", "").strip() == "1" or rocm_off

def run_update_cli(out=None, err=None):
    """One-shot update for `crowdgpt --update`: check, install, print the outcome; ignores the saved policy."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    old_level = log.level
    # Update helpers log their own timestamped warning/info lines for the GUI/idle paths; the CLI already
    # prints the outcome once, so silence them here and restore the logger level afterwards. An explicit
    # --debug run keeps the helper logs because the caller asked for them.
    quiet = not log.isEnabledFor(logging.DEBUG)
    if quiet: log.setLevel(logging.CRITICAL + 1)
    try:
        with launcher._UPDATE_LOCK:
            version, files, kind, reason = launcher._newer_release_full()
            if not version:
                if kind:
                    msg = f"Update refused: {reason}" if kind == "refused" else f"Update check failed: {reason}"
                    print(msg, file=err); return 1
                print(f"CrowdGPT {launcher.CLIENT_VERSION} is up to date.", file=out); return 0
            if not launcher._apply_update(files):
                _kind, _reason = launcher._update_last_error()
                print(f"Update refused: {_reason or 'could not write update files'}", file=err); return 1
        print(f"Updated CrowdGPT {launcher.CLIENT_VERSION} -> {version}. Restart any running CrowdGPT window to use it.", file=out)
        return 0
    finally:
        log.setLevel(old_level)

def _offer_update(emit=None):
    """'Ask' mode: announce a newer signed release once per version; nothing is downloaded or installed."""
    with launcher._UPDATE_LOCK:
        remote, _hp, _hh = launcher._fetch_remote_version()
        if not remote:
            if launcher._update_last_error()[0] != "none": launcher._report_update_problem()
            return None
    if launcher._parse_version(remote) <= launcher._parse_version(launcher.CLIENT_VERSION): return None
    if remote not in _UPDATE_PROMPTED:
        _UPDATE_PROMPTED.add(remote)
        log.info("Update %s is available (you have %s). Run 'crowdgpt --update' to install.", remote, launcher.CLIENT_VERSION)
        if emit is not None:
            emit('update_available', {"version": remote, "current": launcher.CLIENT_VERSION, "url": GITHUB_URL + "/commits/release"})
    return remote

def _check_at_start():
    """A headless start. 'auto': install a newer signed release and restart. 'ask': there is no
    dashboard to offer it in, so say once, in the log, that one is available and how to install it."""
    mode = _update_mode()
    if mode == "auto":
        if launcher.check_for_update(): launcher._restart_self()
    elif mode == "ask":
        remote = _offer_update(lambda *_: None)
        if remote:
            how = ("python client.py --repair installs it, keeping your changed files as <name>.bak, or run crowdgpt --update" if _dev_mode()
                   else "start once with CROWDGPT_UPDATE_POLICY=auto to install it, or run crowdgpt --update")
            log.warning(f"[update] version {remote} is available; this client is {launcher.CLIENT_VERSION}. "
                        f"The update policy is 'ask', so nothing was installed: {how}.")

def _training_or_busy(api):
    """True while a round trains, an upload is in flight, or a repair runs: the client must not restart."""
    thread = getattr(api, "thread", None)
    return (upload._upload_active() or _REPAIR_RUNNING.locked()
            or (thread is not None and thread.is_alive()))

def _check_updates_between_rounds(emit, stop=None, resume=lambda: True, can_restart=None):
    """Install a newer release and restart. The task that just ended is usually still uploading, and a restart
    would kill that upload: the training loops pass `stop` (true once the user wants to stop), and a release that
    is ready to install then waits for the upload. Without `stop` a running upload leaves the update for later.
    `resume` says, right before the restart, whether the new client starts training by itself; `can_restart`,
    when given, is asked right before the restart too — once before announcing the restart and again after the
    2-second pause, in case a round, an upload or a repair started meanwhile."""
    def restart():
        if can_restart is not None and not can_restart(): return
        emit('log', "🔄 Updated to a new version — restarting..."); emit('status', 'idle'); time.sleep(2)
        if can_restart is not None and not can_restart(): return
        launcher._restart_self(resume_training=resume())
    try:
        mode = _update_mode()
        approved = _UPDATE_APPROVED.is_set()
        if mode in ("off", "pending") and not approved: return
        if mode == "ask" and not approved:
            _offer_update(emit); return
        if upload._upload_active():
            if stop is None: return
            with launcher._UPDATE_LOCK:
                version, files, _kind, _reason = launcher._newer_release_full()
            if not version: return
            emit('log', f"🔄 Version {version} is ready: restarting as soon as the upload finishes."); emit('status', 'waiting')
            while upload._upload_active() and not stop(): time.sleep(0.5)
            if stop(): return
            with launcher._UPDATE_LOCK:
                if not launcher._apply_update(files):
                    launcher._set_update_error("refused", "could not write update files")
                    launcher._report_update_problem()
                    return
            restart()
            return
        if launcher.check_for_update():
            restart()
    except Exception: pass

def _idle_update_start(api, every=1800.0, first=60.0):
    """While the window is open and nothing trains, look for a newer release now and then. In 'ask' mode it shows
    the update notice and never restarts by itself: the user may have stopped training to do something else, and
    the window would pop up over it. In 'auto' mode it installs the release and restarts without resuming training
    once the window is idle; the restart guard checks again right before the restart in case a round, an upload or
    a repair started meanwhile. An update the user approved while training ("Update now") is installed on the next
    idle look whatever the saved policy is (including after the user stopped training instead of waiting for the
    round to end). During training the check between tasks does the update. It also waits while Repair
    runs: a repair reads the release's file list from the shared manifest, and a newer release read in the middle
    would mix two releases."""
    def run():
        time.sleep(first)
        while True:
            try:
                if not _training_or_busy(api):
                    if _UPDATE_APPROVED.is_set():
                        _check_updates_between_rounds(api.emit, resume=lambda: False,
                                                      can_restart=lambda: not _training_or_busy(api))
                    else:
                        mode = _update_mode()
                        if mode == "ask": _offer_update(api.emit)
                        elif mode == "auto":
                            _check_updates_between_rounds(api.emit, resume=lambda: False,
                                                          can_restart=lambda: not _training_or_busy(api))
            except Exception: pass
            time.sleep(every)
    threading.Thread(target=run, daemon=True, name="crowdgpt-idle-update").start()
