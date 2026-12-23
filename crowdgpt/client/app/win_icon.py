"""Setting the window and taskbar icon on Windows."""

import ctypes
import logging
import os
import sys
import time

from crowdgpt.client.app import icons

log = logging.getLogger("client")


def set_windows_icon(window_title: str, ico_path: str):
    if sys.platform != "win32" or not ico_path:
        return
    ico_path = os.path.abspath(ico_path)
    if not os.path.exists(ico_path) or not ico_path.lower().endswith(".ico"):
        return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.LoadImageW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    user32.LoadImageW.restype = ctypes.c_void_p
    user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    user32.SendMessageW.restype = ctypes.c_void_p
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    hwnd = user32.FindWindowW(None, window_title)
    if not hwnd:
        return
    IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON, ICON_SMALL, ICON_BIG = 1, 0x0010, 0x0080, 0, 1
    SM_CXSMICON, SM_CYSMICON = 49, 50
    cx = user32.GetSystemMetrics(SM_CXSMICON) or 16
    cy = user32.GetSystemMetrics(SM_CYSMICON) or 16
    bx = user32.GetSystemMetrics(11) or 32  # SM_CXICON
    by = user32.GetSystemMetrics(12) or 32  # SM_CYICON
    try:  # per-monitor DPI (Win10 1607+): ask for the size this window really needs
        user32.GetDpiForWindow.argtypes = [ctypes.c_void_p]
        user32.GetDpiForWindow.restype = ctypes.c_uint
        user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, ctypes.c_uint]
        user32.GetSystemMetricsForDpi.restype = ctypes.c_int
        dpi = user32.GetDpiForWindow(hwnd) or 96
        cx = cy = user32.GetSystemMetricsForDpi(SM_CXSMICON, dpi) or cx
        bx = by = user32.GetSystemMetricsForDpi(11, dpi) or bx
    except Exception:
        pass
    hicon_small = user32.LoadImageW(None, ico_path, IMAGE_ICON, cx, cy, LR_LOADFROMFILE)
    hicon_big = user32.LoadImageW(None, ico_path, IMAGE_ICON, bx, by, LR_LOADFROMFILE)
    if hicon_small:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
    if hicon_big:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)


def _wait_for_window(title: str, timeout: float = 5.0) -> bool:
    if sys.platform != "win32":
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    user32.FindWindowW.restype = ctypes.c_void_p
    deadline = time.time() + timeout
    while time.time() < deadline:
        if user32.FindWindowW(None, title):
            return True
        time.sleep(0.1)
    return False


_ICON_HANDLES = {}
_ICON_STATE = {"applied": False}


def _own_process_hwnds():
    """Visible top-level windows of THIS process. No caption matching."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pid = kernel32.GetCurrentProcessId()
    out = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    user32.EnumWindows.argtypes = [EnumWindowsProc, ctypes.c_void_p]
    user32.EnumWindows.restype = ctypes.c_bool
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.GetWindowThreadProcessId.restype = ctypes.c_uint
    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user32.IsWindowVisible.restype = ctypes.c_bool

    def _cb(hwnd, lparam):
        try:
            owner = ctypes.c_uint(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid and user32.IsWindowVisible(hwnd):
                out.append(hwnd)
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(EnumWindowsProc(_cb), None)
    except Exception:
        pass
    return out


def _window_hwnd(window=None):
    if sys.platform != "win32":
        return None
    native = getattr(window, "native", None)
    for getter in (lambda: int(native.Handle.ToInt64()), lambda: int(native.Handle), lambda: int(native)):
        try:
            h = getter()
            if h:
                return h
        except Exception:
            continue
    hwnds = _own_process_hwnds()
    if not hwnds:
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    titled = []
    for h in hwnds:
        try:
            buf = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(h, buf, 512)
            if buf.value:
                if icons.WINDOW_TITLE.lower() in buf.value.lower():
                    return h
                titled.append(h)
        except Exception:
            continue
    return titled[0] if titled else hwnds[0]


def set_windows_icon_hwnd(hwnd, ico_path):
    """WM_SETICON on a known HWND. Handles cached so retries do not leak."""
    if sys.platform != "win32" or not hwnd or not ico_path:
        return False
    ico_path = os.path.abspath(ico_path)
    if not os.path.exists(ico_path) or not ico_path.lower().endswith(".ico"):
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.LoadImageW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    user32.LoadImageW.restype = ctypes.c_void_p
    user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    user32.SendMessageW.restype = ctypes.c_void_p
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON, ICON_SMALL, ICON_BIG = 1, 0x0010, 0x0080, 0, 1
    SM_CXSMICON, SM_CYSMICON, SM_CXICON, SM_CYICON = 49, 50, 11, 12
    cx = user32.GetSystemMetrics(SM_CXSMICON) or 16
    cy = user32.GetSystemMetrics(SM_CYSMICON) or 16
    bx = user32.GetSystemMetrics(SM_CXICON) or 32
    by = user32.GetSystemMetrics(SM_CYICON) or 32
    try:
        user32.GetDpiForWindow.argtypes = [ctypes.c_void_p]
        user32.GetDpiForWindow.restype = ctypes.c_uint
        user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, ctypes.c_uint]
        user32.GetSystemMetricsForDpi.restype = ctypes.c_int
        dpi = user32.GetDpiForWindow(hwnd) or 96
        cx = user32.GetSystemMetricsForDpi(SM_CXSMICON, dpi) or cx
        cy = user32.GetSystemMetricsForDpi(SM_CYSMICON, dpi) or cy
        bx = user32.GetSystemMetricsForDpi(SM_CXICON, dpi) or bx
        by = user32.GetSystemMetricsForDpi(SM_CYICON, dpi) or by
    except Exception:
        pass

    def _handle(w, h):
        key = (ico_path, int(w), int(h))
        got = _ICON_HANDLES.get(key)
        if got:
            return got
        made = user32.LoadImageW(None, ico_path, IMAGE_ICON, int(w), int(h), LR_LOADFROMFILE)
        if made:
            _ICON_HANDLES[key] = made
        return made

    hs, hb = _handle(cx, cy), _handle(bx, by)
    ok = False
    if hs:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hs)
        ok = True
    if hb:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hb)
        ok = True
    if ok:
        try:
            SWP = 0x1 | 0x2 | 0x4 | 0x20  # NOSIZE|NOMOVE|NOZORDER|FRAMECHANGED
            user32.SetWindowPos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = ctypes.c_bool
            user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP)
        except Exception:
            pass
    return ok


def apply_windows_icon(window=None, ico_path=None):
    if sys.platform != "win32":
        return False
    path = ico_path or icons.WINDOWS_ICO_PATH
    if not path:
        return False
    hwnd = _window_hwnd(window)
    if not hwnd:
        return False
    try:
        ok = set_windows_icon_hwnd(hwnd, path)
    except Exception as e:
        log.warning(f"[icon] WM_SETICON failed: {e}")
        return False
    if ok and not _ICON_STATE["applied"]:
        _ICON_STATE["applied"] = True
        log.info(f"[icon] applied to HWND 0x{int(hwnd):X} from {os.path.basename(path)}")
    return ok
