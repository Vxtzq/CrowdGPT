"""The embedded application icon and the icon files made from it."""

import atexit
import base64
import os
import struct
import sys
import tempfile
from pathlib import Path

from crowdgpt.client.core import launcher

# ---- embedded assets: the updates bring client.py but not docs/, so the icon and the logo are in here ----
_EMBEDDED_ICO_B64 = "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"

ICON_PATH = None
WINDOWS_ICO_PATH = None
WINDOW_TITLE = "CrowdGPT"
_cleanup_icon = []


def _render_svg_to_png(svg_path, size: int = 256):
    svg_path = Path(svg_path)
    if not svg_path.exists():
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)  # noqa: SIM115 - closed below, file kept
    tmp.close()
    out = tmp.name

    def _ok():
        try:
            return os.path.getsize(out) > 100
        except Exception:
            return False

    try:
        import cairosvg

        cairosvg.svg2png(url=str(svg_path), write_to=out, output_width=size, output_height=size)
        if _ok():
            return out
    except Exception:
        pass
    try:
        from reportlab.graphics import renderPM
        from svglib.svglib import svg2rlg

        drawing = svg2rlg(str(svg_path))
        if drawing is not None:
            sw, sh = float(drawing.width or 0), float(drawing.height or 0)
            if sw > 0 and sh > 0:
                scale = size / max(sw, sh)
                drawing.scale(scale, scale)
                drawing.width = sw * scale
                drawing.height = sh * scale
            renderPM.drawToFile(drawing, out, fmt="PNG")
            if _ok():
                return out
    except Exception:
        pass
    for mod in ("PySide6", "PyQt5"):
        try:
            if mod == "PySide6":
                from PySide6.QtCore import QByteArray
                from PySide6.QtGui import QImage, QPainter
                from PySide6.QtSvg import QSvgRenderer
            else:
                from PyQt5.QtCore import QByteArray
                from PyQt5.QtGui import QImage, QPainter
                from PyQt5.QtSvg import QSvgRenderer
            renderer = QSvgRenderer(QByteArray(svg_path.read_bytes()))
            if not renderer.isValid():
                continue
            img = QImage(size, size, QImage.Format_ARGB32)
            img.fill(0)
            painter = QPainter(img)
            renderer.render(painter)
            painter.end()
            if img.save(out, "PNG") and _ok():
                return out
        except Exception:
            pass
    try:
        os.unlink(out)
    except Exception:
        pass
    return None


def _png_to_ico(png_path: str, sizes=(256, 128, 64, 48, 32, 16)):
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        img = Image.open(png_path).convert("RGBA")
        tmp = tempfile.NamedTemporaryFile(suffix=".ico", delete=False)  # noqa: SIM115 - closed below, file kept
        tmp.close()
        img.save(tmp.name, format="ICO", sizes=[(s, s) for s in sizes])
        return tmp.name
    except Exception:
        return None


def _generate_fallback_ico():
    try:
        from PIL import Image, ImageDraw

        tmp = tempfile.NamedTemporaryFile(suffix=".ico", delete=False)  # noqa: SIM115 - closed below, file kept
        tmp.close()
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((20, 20, 236, 236), radius=40, fill=(245, 158, 11, 255))
        d.ellipse((78, 78, 178, 178), fill=(255, 255, 255, 255))
        img.save(tmp.name, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
        return tmp.name
    except Exception:
        return None


def _embedded_ico():
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".ico", delete=False)  # noqa: SIM115 - closed below, file kept
        tmp.write(base64.b64decode(_EMBEDDED_ICO_B64))
        tmp.close()
        return tmp.name
    except Exception:
        return None


def _ico_pngs(data: bytes) -> dict:
    """{size: png_bytes} for every PNG-compressed image inside an ICO."""
    out = {}
    try:
        n = struct.unpack_from("<H", data, 4)[0]
        for i in range(n):
            w, h, _c, _r, _pl, _bpp, size, off = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
            blob = data[off : off + size]
            if blob[:8] == b"\x89PNG\r\n\x1a\n":
                out[w or 256] = blob
    except Exception:
        pass
    return out


def _embedded_png(size: int = 256):
    try:
        blob = _ico_pngs(base64.b64decode(_EMBEDDED_ICO_B64)).get(size)
        if not blob:
            return None
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)  # noqa: SIM115 - closed below, file kept
        tmp.write(blob)
        tmp.close()
        _cleanup_icon.append(tmp.name)
        return tmp.name
    except Exception:
        return None


def _cleanup_icon_files():
    for p in _cleanup_icon:
        try:
            os.unlink(p)
        except Exception:
            pass


atexit.register(_cleanup_icon_files)


def _find_best_icon():
    base = launcher.CLIENT_FILE.parent
    for ico in [base / "icon.ico", base / "docs" / "icon.ico"]:
        if ico.is_file():
            return str(ico), str(ico)
    emb = _embedded_ico()  # v2.9: multi-size (16..256) icon rendered natively from the SVG -> crisp everywhere
    if emb:
        _cleanup_icon.append(emb)
        return emb, emb
    for svg in [base / "docs" / "logo-app.svg", base / "logo-app.svg"]:
        if svg.is_file():
            rendered = _render_svg_to_png(svg, 256)
            if rendered:
                png_path = Path(rendered)
                _cleanup_icon.append(rendered)
                raster = str(png_path)
                ico_path = None
                if sys.platform == "win32":
                    ico_path = _png_to_ico(raster)
                    if ico_path:
                        _cleanup_icon.append(ico_path)
                return raster, ico_path
            if sys.platform != "win32":
                return str(svg), None
            break
    for png in [base / "icon.png", base / "docs" / "logo-app.png"]:
        if png.is_file():
            raster = str(png)
            ico_path = None
            if sys.platform == "win32":
                ico_path = _png_to_ico(raster)
                if ico_path:
                    _cleanup_icon.append(ico_path)
            return raster, ico_path
    if sys.platform == "win32":
        fallback = _embedded_ico() or _generate_fallback_ico()
        if fallback:
            _cleanup_icon.append(fallback)
            return fallback, fallback
    return None, None
