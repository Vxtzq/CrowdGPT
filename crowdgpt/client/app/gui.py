"""Desktop window: pywebview start-up, hardware warm-up and UI health watchdogs."""
import base64, logging, os, sys, threading, time
import torch

from ..core import launcher, storage
from . import webviewlib, update_policy, icons, webpage, jsapi
from ..device import hardware
from ..transfer import upload

log = logging.getLogger("client")


def _apply_gtk_icon_list():
    """GTK backend only: give the WM every real size so it never has to scale one big image."""
    try:
        if "gtk" not in getattr(getattr(webviewlib.webview, "guilib", None), "__name__", ""): return
        import gi; gi.require_version("Gtk", "3.0"); gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import Gtk, GdkPixbuf, GLib
        pix = []
        for _s, blob in sorted(icons._ico_pngs(base64.b64decode(icons._EMBEDDED_ICO_B64)).items()):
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
        scr = webviewlib.webview.screens[0]; aw, ah = scr.width, scr.height
        w = max(480, min(1040, int(aw * 0.80))); h = max(360, min(800, int(ah * 0.80)))
        w = max(320, min(w, aw - 16)); h = max(240, min(h, ah - 48))
        webviewlib.webview.windows[0].resize(w, h)
        webviewlib.webview.windows[0].move(max(0, (aw - w) // 2), max(0, (ah - h) // 2))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            icons.apply_windows_icon(webviewlib.webview.windows[0] if webviewlib.webview.windows else None)
        except Exception as e:
            log.warning(f"[icon] {e}")
    else:
        threading.Thread(target=_apply_gtk_icon_list, daemon=True).start()


def _create_window_safe(title, html, kwargs):
    try: return webviewlib.webview.create_window(title, html=html, **kwargs)
    except TypeError:
        kwargs.pop("min_size", None); return webviewlib.webview.create_window(title, html=html, **kwargs)

def _start_icon_kwargs():
    """Hand the icon to pywebview on every platform, Windows included."""
    if not icons.ICON_PATH or not os.path.exists(icons.ICON_PATH):
        return {}
    path = icons.WINDOWS_ICO_PATH if sys.platform == "win32" else icons.ICON_PATH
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
            path = icons._embedded_png(256) or path
    return {"icon": path}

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
        storage._state_dir().mkdir(parents=True, exist_ok=True)
        _STALL_FH = open(storage._state_dir() / "stall_trace.log", "a", buffering=1)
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
    if hardware._GUI_MODE:
        hardware.hw_probe(warm=True)
        return
    try:
        if not torch.cuda.is_available():
            return
        dev, be = hardware.detect_training_backend(getattr(api, "selected_backend", None))
        if be not in ("CUDA", "ROCM"):
            return
        t0 = time.time()
        with torch.cuda.device(dev):
            a = torch.zeros(16, 16, device=dev); float((a @ a).sum().item()); del a
        torch.cuda.empty_cache()
        log.info(f"[gpu] ready in {time.time() - t0:.1f}s")
    except Exception as e:
        log.warning(f"[gpu] pre-warm skipped: {e}")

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
                        launcher._restart_self(resume_training=True)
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
    cached = hardware._hw_cache_load()
    if cached:
        hardware._HW_PROBE["data"] = cached
        hardware._BACKEND_CACHE.update(available=dict(cached.get("available") or {"cpu": True}),
                              gpus=list(cached.get("gpus") or []),
                              preferred=cached.get("preferred") or "cpu")

def _hw_warmup(api, check_updates):
    """Probe the hardware and check for an update. The heavy part is a CHILD
    process, so this thread only waits on a pipe (GIL released) and the UI stays live."""
    hardware._WARMUP["active"] = True
    try:
        hardware._probe_backends_now(api)
    except Exception as e:
        log.warning(f"[hw] startup probe skipped: {e}")
    try:
        if check_updates and not upload._upload_active():
            _m = update_policy._update_mode()
            if _m == "ask": update_policy._offer_update(api.emit)
            elif _m == "auto" and launcher.check_for_update():
                log.info("[update] new version staged; it applies at the next round boundary")
    except Exception:
        pass
    hardware._WARMUP["active"] = False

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
        upload._join_upload()
        window.destroy()

    def on_closing():
        if closing.is_set() or not upload._upload_active():
            return True
        closing.set()
        threading.Thread(target=drain, daemon=True, name="close-after-upload").start()
        return False
    return on_closing

def run_gui(args):
    if not webviewlib._WEBVIEW_OK:
        log.error(f"GUI unavailable: {webviewlib._WEBVIEW_ERR}"); return 4
    hardware._GUI_MODE = True
    icons.ICON_PATH, icons.WINDOWS_ICO_PATH = icons._find_best_icon()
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
    api = jsapi.Api()
    api.server_url = args.server
    api.no_update = bool(args.no_update)
    _start_stall_watchdog()
    kwargs = {"js_api": api, "width": 1000, "height": 720, "min_size": (320, 240)}

    html_template = webpage._load_client_html_template()
    if html_template is None: return 4

    html_out = webpage.render_client_html(html_template, args.server, updates_managed=args.no_update)
    window = _create_window_safe("CrowdGPT", webpage.render_gui_html(html_out), kwargs); api.window = window
    api._add_sink(jsapi.PywebviewSink(window, api._ui_ready))
    _start_ui_health_watchdog(window, lambda: webpage.render_gui_html(html_out), api)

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
                try: icons.apply_windows_icon(window)
                except Exception: pass
        threading.Thread(target=_icon_retry, daemon=True, name="icon-retry").start()
    icon_kwargs = _start_icon_kwargs()
    if icon_kwargs:
        # A TypeError from a partially-initialised start() must never lead to a
        # second start(): that wedges the message loop for good.
        try:
            import inspect
            if "icon" not in inspect.signature(webviewlib.webview.start).parameters:
                icon_kwargs = {}
        except Exception:
            icon_kwargs = {}
    try: window.events.closing += _close_after_upload(api, window)
    except AttributeError: pass                # a pywebview without the event closes at once, as before
    webviewlib.webview.start(debug=False, **icon_kwargs)
    return 0
