"""The desktop window: pywebview start-up and shutdown."""

import base64
import logging
import os
import sys
import threading
import time

# isort: off
from crowdgpt.client.app import webviewlib  # before modules that import torch

# isort: on
from crowdgpt.client.app import (
    dash_glue,
    event_sink,
    hw_warmup,
    icons,
    jsapi,
    stall_watchdog,
    ui_watchdog,
    update_policy,
    webpage,
    win_icon,
)
from crowdgpt.client.device import device_state
from crowdgpt.client.transfer import upload

log = logging.getLogger("client")


def _apply_gtk_icon_list():
    """GTK backend only: give the WM every real size so it never has to scale one big image."""
    try:
        if "gtk" not in getattr(getattr(webviewlib.webview, "guilib", None), "__name__", ""):
            return
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import GdkPixbuf, GLib, Gtk

        pix = []
        for _s, blob in sorted(icons._ico_pngs(base64.b64decode(icons._EMBEDDED_ICO_B64)).items()):
            try:
                ld = GdkPixbuf.PixbufLoader.new_with_type("png")
                ld.write(blob)
                ld.close()
                pix.append(ld.get_pixbuf())
            except Exception:
                pass
        if not pix:
            return

        def _set():
            try:
                Gtk.Window.set_default_icon_list(pix)
                for w in Gtk.Window.list_toplevels():
                    try:
                        w.set_icon_list(pix)
                    except Exception:
                        pass
            except Exception:
                pass
            return False

        GLib.idle_add(_set)
    except Exception:
        pass


def startup():
    try:
        scr = webviewlib.webview.screens[0]
        aw, ah = scr.width, scr.height
        w = max(480, min(1040, int(aw * 0.80)))
        h = max(360, min(800, int(ah * 0.80)))
        w = max(320, min(w, aw - 16))
        h = max(240, min(h, ah - 48))
        webviewlib.webview.windows[0].resize(w, h)
        webviewlib.webview.windows[0].move(max(0, (aw - w) // 2), max(0, (ah - h) // 2))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            win_icon.apply_windows_icon(webviewlib.webview.windows[0] if webviewlib.webview.windows else None)
        except Exception as e:
            log.warning(f"[icon] {e}")
    else:
        threading.Thread(target=_apply_gtk_icon_list, daemon=True).start()


def _create_window_safe(title, html, kwargs):
    try:
        return webviewlib.webview.create_window(title, html=html, **kwargs)
    except TypeError:
        kwargs.pop("min_size", None)
        return webviewlib.webview.create_window(title, html=html, **kwargs)


def _start_icon_kwargs():
    """Hand the icon to pywebview on every platform, Windows included."""
    if not icons.ICON_PATH or not os.path.exists(icons.ICON_PATH):
        return {}
    path = icons.WINDOWS_ICO_PATH if sys.platform == "win32" else icons.ICON_PATH
    if not path or not os.path.exists(path):
        return {}
    if sys.platform != "win32" and path.lower().endswith(".ico"):
        try:
            import gi

            gi.require_version("GdkPixbuf", "2.0")
            from gi.repository import GdkPixbuf

            GdkPixbuf.Pixbuf.new_from_file(path)
        except (ImportError, ValueError):
            pass  # Qt reads every size inside the ICO
        except Exception:
            path = icons._embedded_png(256) or path
    return {"icon": path}


def _close_after_upload(api, window):
    """pywebview closing handler. The uploader is a daemon thread, so closing the window while a
    finished round uploads would kill it and lose the round: keep the window until the upload has
    landed, then close it. A second close quits at once."""
    closing = threading.Event()

    def drain():
        api.stop()
        api.emit("log", "Finishing the upload before closing. Close the window again to quit now.")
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
        log.error(f"GUI unavailable: {webviewlib._WEBVIEW_ERR}")
        log.error(
            "The desktop window needs pywebview. Without it, use --headless (terminal) or --headless --web (browser)."
        )
        return 4
    device_state._GUI_MODE = True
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
            import triton  # noqa: F401 - availability probe
        except Exception:
            pass
    hw_warmup._load_hw_cache()
    api = jsapi.Api()
    api.server_url = args.server
    api.no_update = bool(args.no_update)
    api.no_tokenizer = bool(getattr(args, "no_tokenizer", False))  # callers may pass a partial namespace
    stall_watchdog._start_stall_watchdog()
    kwargs = {"js_api": api, "width": 1000, "height": 720, "min_size": (320, 240)}

    html_template = webpage._load_client_html_template()
    if html_template is None:
        return 4

    html_out = webpage.render_client_html(html_template, args.server, updates_managed=args.no_update)
    # Private on purpose: pywebview builds window.pywebview.api by walking every public attribute of the
    # js_api object. A public Window led it into the native WinForms form, whose property reads from that
    # thread could wedge the start ("not responding", no "page loaded").
    window = _create_window_safe("CrowdGPT", webpage.render_gui_html(html_out), kwargs)
    api._window = window
    api._add_sink(event_sink.PywebviewSink(window, api._ui_ready))
    dash_glue._dash_start(api)
    if not args.no_update:
        update_policy._idle_update_start(api)
    ui_watchdog._start_ui_health_watchdog(window, lambda: webpage.render_gui_html(html_out), api)

    def _on_loaded():
        try:
            startup()
        except Exception:
            pass
        api._mark_ui_ready()
        hw_warmup._start_hw_warmup(api, not args.no_update)

    subscribed = False
    for attr_chain in (("events", "loaded"), ("loaded",)):
        try:
            obj = window
            for a in attr_chain:
                obj = getattr(obj, a)
            obj += _on_loaded
            subscribed = True
            break
        except Exception:
            continue
    if not subscribed:
        log.warning("[ui] No 'loaded' event available; using fallback thread.")
        threading.Thread(target=lambda: (time.sleep(3.0), _on_loaded()), daemon=True).start()
    if sys.platform == "win32":

        def _icon_retry():
            for delay in (0.4, 1.2, 3.0):
                time.sleep(delay)
                try:
                    win_icon.apply_windows_icon(window)
                except Exception:
                    pass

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
    try:
        window.events.closing += _close_after_upload(api, window)
    except AttributeError:
        pass  # a pywebview without the event closes at once, as before
    try:
        webviewlib.webview.start(debug=False, **icon_kwargs)
    finally:
        dash_glue._dash_stop(api)  # the window is gone: stop both the overview dash and GPU box
    return 0
