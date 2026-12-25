"""Optional pywebview import. Imported before torch, as in the single-file client, so the GUI toolkit loads first."""
import logging, os, sys


# Linux/WebKitGTK: a white, empty window usually means the web view lost its GPU context (NVIDIA drivers, or VRAM taken
# by training). The dashboard is simple, so render it in software and keep the GPU for training.
# CROWDGPT_WEBKIT_GPU=1 keeps WebKit's GPU rendering.
if sys.platform.startswith("linux") and os.environ.get("CROWDGPT_WEBKIT_GPU", "0") != "1":
    os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1")
    os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")
# QtWebEngine: its GPU rasterizer also keeps and leaks VRAM while the dashboard repaints, starving the
# Rust/native trainer of memory on Linux. Render the simple dashboard in software by default.
if sys.platform.startswith("linux") and os.environ.get("CROWDGPT_WEBENGINE_GPU", "0") != "1":
    _flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").split()
    if "--disable-gpu" not in _flags:
        _flags.append("--disable-gpu")
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = " ".join(_flags)
try:
    import webview
    _WEBVIEW_OK = True
    _WEBVIEW_ERR = None
except Exception as _e:
    webview = None
    _WEBVIEW_OK = False
    _WEBVIEW_ERR = _e

if _WEBVIEW_OK:
    logging.getLogger("pywebview").setLevel(logging.CRITICAL)
