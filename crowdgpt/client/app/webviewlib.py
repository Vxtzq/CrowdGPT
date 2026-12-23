"""Optional pywebview loader.

Importing this module has no side effects: pywebview and the Linux WebKitGTK
software-rendering defaults are only applied when ``ensure_loaded()`` is called
(from ``gui.run_gui()`` or during desktop startup before ``torch`` loads).
"""
import logging
import os
import sys

webview = None
_WEBVIEW_OK = False
_WEBVIEW_ERR = None
_LOADED = False


def configure_webkit_env():
    """Set Linux/WebKitGTK software-rendering defaults unless CROWDGPT_WEBKIT_GPU=1.

    A white, empty window usually means the web view lost its GPU context
    (NVIDIA drivers, or VRAM taken by training). The dashboard is simple, so
    render it in software and keep the GPU for training.
    """
    if sys.platform.startswith("linux") and os.environ.get("CROWDGPT_WEBKIT_GPU", "0") != "1":
        os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1")
        os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")


def ensure_loaded():
    """Import pywebview on demand (idempotent).

    Respects pre-populated or mocked module globals (such as tests patching
    ``_WEBVIEW_OK``/``webview`` or ``_WEBVIEW_ERR``).
    """
    global webview, _WEBVIEW_OK, _WEBVIEW_ERR, _LOADED
    if _LOADED or (_WEBVIEW_OK and webview is not None) or _WEBVIEW_ERR is not None:
        return bool(_WEBVIEW_OK)
    configure_webkit_env()
    try:
        import webview as _webview

        webview = _webview
        _WEBVIEW_OK = True
        _WEBVIEW_ERR = None
    except Exception as _e:
        webview = None
        _WEBVIEW_OK = False
        _WEBVIEW_ERR = _e
    if _WEBVIEW_OK:
        logging.getLogger("pywebview").setLevel(logging.CRITICAL)
    _LOADED = True
    return _WEBVIEW_OK
