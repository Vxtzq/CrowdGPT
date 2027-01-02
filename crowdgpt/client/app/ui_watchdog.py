"""Detects a dashboard page that lost its session and restores it."""
import logging, os, sys, threading, time

from crowdgpt.client.core import launcher
from crowdgpt.client.transfer import upload
from crowdgpt.client.app import update_policy

log = logging.getLogger("client")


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

def _eval_js(window, script, timeout=10.0):
    """Run window.evaluate_js on a daemon thread with a timeout; return None on error or timeout."""
    box = {}
    def _run():
        try:
            box["r"] = window.evaluate_js(script)
        except Exception:
            pass
    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout)
    return box.get("r")

def _update_in_progress():
    lock = getattr(launcher, "_UPDATE_LOCK", None)
    if lock is None:
        return False
    if lock.acquire(blocking=False):
        lock.release()
        return False
    return True


def _restart_blocker(api):
    if update_policy._lab_busy(api):
        return "SENECA lab is busy"
    if update_policy._REPAIR_RUNNING.locked():
        return "repair is running"
    if _update_in_progress():
        return "update is running"
    return None


def _start_ui_health_watchdog(window, html_getter, api):
    """Linux/WebKitGTK: the web process can die or lose its surface after hours (the window turns white and
    stays white). Probe the page every few seconds; two failed probes in a row reload it and restore the
    dashboard state. CROWDGPT_UI_WATCHDOG=0 disables it."""
    if not sys.platform.startswith("linux") or os.environ.get("CROWDGPT_UI_WATCHDOG", "1") == "0": return
    def _probe():
        r = _eval_js(window, "document.readyState + '|' + (document.body ? document.body.children.length : 0)")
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
                state = _eval_js(window, _UI_STATE_JS)
                if isinstance(state, str) and state.endswith("-"):
                    blocker = _restart_blocker(api)
                    if blocker:
                        log.info(f"[ui] pywebview bridge missing after reload while {blocker}; skipping restart")
                        return
                    n = int(os.environ.get("CROWDGPT_UI_RESTARTS", "0") or 0)
                    if n < 2:
                        # Resume only a run that was training: an idle user must not find the GPU busy. The new
                        # process keeps the session either way (CROWDGPT_RESTORE_SESSION, read by jsapi.Api).
                        was_training = api.thread is not None and api.thread.is_alive()
                        try: api.emit('log', "[ui] the window lost its link to the client after the reload; restarting the client"
                                      + (" and resuming training." if was_training else "."))
                        except Exception: pass
                        log.warning("[ui] pywebview bridge missing after reload; restarting the client"
                                    + (" with resume" if was_training else ""))
                        if was_training:
                            try: api.stop_event.set()
                            except Exception: pass
                        time.sleep(2.0)
                        if upload._upload_active():
                            log.info("[ui] waiting for in-flight upload to finish before restarting")
                        upload._join_upload(getattr(api, "stop_event", None))
                        blocker = _restart_blocker(api)
                        if blocker:
                            log.info(f"[ui] skipping watchdog restart after upload drain while {blocker}")
                            return
                        os.environ["CROWDGPT_UI_RESTARTS"] = str(n + 1)
                        os.environ["CROWDGPT_RESTORE_SESSION"] = "1"
                        launcher._restart_self(resume_training=was_training)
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
                state = _eval_js(window, _UI_STATE_JS)
                has = bool(getattr(api, "auth_token", None) or getattr(api, "username", None))
                what = _ui_session_gap(state, has)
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
