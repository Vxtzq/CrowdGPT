"""Detects a dashboard page that lost its session and restores it."""

import logging
import os
import sys
import threading
import time

from crowdgpt.client.core import launcher

log = logging.getLogger("client")


_UI_STATE_JS = (
    "(function(){var l=document.getElementById('view-login');"
    "return (l&&l.classList.contains('active')?'L':'-')+'|'+"
    "((window.pywebview&&window.pywebview.api)?'B':'-');})()"
)


def _ui_session_gap(js_result, has_session):
    """What a live page needs when Python holds a signed-in session but the page may not know it.

    'restore': the page shows the login form although the client is signed in (the web view reset itself,
               e.g. WebKitGTK recovering its web process): replay the login event.
    'reload':  the same, and the pywebview bridge is gone too (the login button does nothing): reload the page.
    None:      nothing to do."""
    if not has_session or not isinstance(js_result, str) or not js_result.startswith("L"):
        return None
    return "restore" if js_result.endswith("B") else "reload"


def _start_ui_health_watchdog(window, html_getter, api):
    """Linux/WebKitGTK: the web process can die or lose its surface after hours (the window turns white and
    stays white). Probe the page every few seconds; two failed probes in a row reload it and restore the
    dashboard state. CROWDGPT_UI_WATCHDOG=0 disables it."""
    if not sys.platform.startswith("linux") or os.environ.get("CROWDGPT_UI_WATCHDOG", "1") == "0":
        return

    def _probe():
        box = {}

        def _run():
            try:
                box["r"] = window.evaluate_js(
                    "document.readyState + '|' + (document.body ? document.body.children.length : 0)"
                )
            except Exception as e:
                box["e"] = e

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        th.join(10.0)
        r = box.get("r")
        return isinstance(r, str) and r.startswith("complete") and not r.endswith("|0")

    def _restore():
        try:
            window.load_html(html_getter())
            deadline = time.time() + 20
            while time.time() < deadline:
                time.sleep(1.0)
                if _probe():
                    break
            if getattr(api, "auth_token", None) or getattr(api, "username", None):
                # Qt (QtWebEngine): after load_html the pywebview bridge is not re-registered ("Registered new object
                # after initialization, existing clients won't be notified!"), so the page shows but its buttons do
                # nothing. Only a new process fixes that: restart and resume (the same path an update uses).
                box = {}

                def _bridge():
                    try:
                        box["r"] = window.evaluate_js(_UI_STATE_JS)
                    except Exception:
                        pass

                th = threading.Thread(target=_bridge, daemon=True)
                th.start()
                th.join(10.0)
                if isinstance(box.get("r"), str) and box["r"].endswith("-"):
                    n = int(os.environ.get("CROWDGPT_UI_RESTARTS", "0") or 0)
                    if n < 2:
                        os.environ["CROWDGPT_UI_RESTARTS"] = str(n + 1)
                        try:
                            api.emit(
                                "log",
                                "[ui] the window lost its link to the client after the reload; restarting the client and resuming training.",
                            )
                        except Exception:
                            pass
                        log.warning("[ui] pywebview bridge missing after reload; restarting the client with resume")
                        try:
                            api.stop_event.set()
                        except Exception:
                            pass
                        time.sleep(2.0)
                        launcher._restart_self(resume_training=True)
                api.emit("login_success", {"username": api.username or "anonymous", "autologin": True})
            try:
                api.get_backends()
            except Exception:
                pass
            if api.thread is not None and api.thread.is_alive():
                api.emit("started", {})
        except Exception as e:
            log.warning(f"[ui] reload failed: {e}")

    def _loop():
        api._ui_ready.wait()
        time.sleep(20.0)
        bad = reloads = gap = 0
        while reloads < 8:
            time.sleep(6.0)
            if _probe():
                bad = 0
                # The page is alive but may be sitting on the login form over a session that is still signed in and
                # training (it reset itself). Two checks in a row (about 12 s) before acting.
                box = {}

                def _state(box=box):
                    try:
                        box["r"] = window.evaluate_js(_UI_STATE_JS)
                    except Exception:
                        pass

                th = threading.Thread(target=_state, daemon=True)
                th.start()
                th.join(10.0)
                has = bool(getattr(api, "auth_token", None) or getattr(api, "username", None))
                what = _ui_session_gap(box.get("r"), has)
                gap = gap + 1 if what else 0
                if gap >= 2:
                    gap = 0
                    reloads += 1
                    log.warning(
                        f"[ui] page shows the login form while signed in ({what}); putting the session back ({reloads}/8)"
                    )
                    try:
                        api.emit(
                            "log",
                            "[ui] the window went back to the login form; restoring your session. Training was not interrupted.",
                        )
                    except Exception:
                        pass
                    if what == "reload":
                        _restore()
                    else:
                        try:
                            api.emit("login_success", {"username": api.username or "anonymous", "autologin": True})
                            api.get_backends()
                            if api.thread is not None and api.thread.is_alive():
                                api.emit("started", {})
                        except Exception as e:
                            log.warning(f"[ui] restore failed: {e}")
                continue
            bad += 1
            if bad >= 4:
                reloads += 1
                bad = 0
                log.warning(f"[ui] web view unresponsive/blank - reloading it ({reloads}/8)")
                try:
                    api.emit(
                        "log",
                        f"[ui] the window stopped responding; reloading it ({reloads}/8). Your session and training are kept.",
                    )
                except Exception:
                    pass
                _restore()

    threading.Thread(target=_loop, daemon=True, name="ui-health").start()
