"""The embedded application icon and the icon files made from it."""
import atexit, base64, os, struct, sys, tempfile
from pathlib import Path

from crowdgpt.client.core import launcher


# ---- embedded assets: the updates bring client.py but not docs/, so the icon and the logo are in here ----
_EMBEDDED_ICO_B64 = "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"

ICON_PATH = None; WINDOWS_ICO_PATH = None; WINDOW_TITLE = "CrowdGPT"; _cleanup_icon = []

def _render_svg_to_png(svg_path, size: int = 256):
    svg_path = Path(svg_path)
    if not svg_path.exists(): return None
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False); tmp.close(); out = tmp.name
    def _ok():
        try: return os.path.getsize(out) > 100
        except Exception: return False
    try:
        import cairosvg; cairosvg.svg2png(url=str(svg_path), write_to=out, output_width=size, output_height=size)
        if _ok(): return out
    except Exception: pass
    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPM
        drawing = svg2rlg(str(svg_path))
        if drawing is not None:
            sw, sh = float(drawing.width or 0), float(drawing.height or 0)
            if sw > 0 and sh > 0:
                scale = size / max(sw, sh); drawing.scale(scale, scale)
                drawing.width = sw * scale; drawing.height = sh * scale
            renderPM.drawToFile(drawing, out, fmt='PNG')
            if _ok(): return out
    except Exception: pass
    for mod in ("PySide6", "PyQt5"):
        try:
            if mod == "PySide6":
                from PySide6.QtSvg import QSvgRenderer
                from PySide6.QtGui import QImage, QPainter
                from PySide6.QtCore import QByteArray
            else:
                from PyQt5.QtSvg import QSvgRenderer
                from PyQt5.QtGui import QImage, QPainter
                from PyQt5.QtCore import QByteArray
            renderer = QSvgRenderer(QByteArray(svg_path.read_bytes()))
            if not renderer.isValid(): continue
            img = QImage(size, size, QImage.Format_ARGB32); img.fill(0)
            painter = QPainter(img); renderer.render(painter); painter.end()
            if img.save(out, "PNG") and _ok(): return out
        except Exception: pass
    try: os.unlink(out)
    except Exception: pass
    return None

def _png_to_ico(png_path: str, sizes=(256, 128, 64, 48, 32, 16)):
    try: from PIL import Image
    except ImportError: return None
    try:
        img = Image.open(png_path).convert("RGBA")
        tmp = tempfile.NamedTemporaryFile(suffix='.ico', delete=False); tmp.close()
        img.save(tmp.name, format="ICO", sizes=[(s, s) for s in sizes])
        return tmp.name
    except Exception: return None

def _generate_fallback_ico():
    try:
        from PIL import Image, ImageDraw
        tmp = tempfile.NamedTemporaryFile(suffix='.ico', delete=False); tmp.close()
        img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((20, 20, 236, 236), radius=40, fill=(245, 158, 11, 255))
        d.ellipse((78, 78, 178, 178), fill=(255, 255, 255, 255))
        img.save(tmp.name, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
        return tmp.name
    except Exception:
        return None

def _embedded_ico():
    try:
        tmp = tempfile.NamedTemporaryFile(suffix='.ico', delete=False); tmp.write(base64.b64decode(_EMBEDDED_ICO_B64)); tmp.close()
        return tmp.name
    except Exception: return None

def _ico_pngs(data: bytes) -> dict:
    """{size: png_bytes} for every PNG-compressed image inside an ICO."""
    out = {}
    try:
        n = struct.unpack_from("<H", data, 4)[0]
        for i in range(n):
            w, h, _c, _r, _pl, _bpp, size, off = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
            blob = data[off:off + size]
            if blob[:8] == b"\x89PNG\r\n\x1a\n": out[w or 256] = blob
    except Exception: pass
    return out

def _embedded_png(size: int = 256):
    try:
        blob = _ico_pngs(base64.b64decode(_EMBEDDED_ICO_B64)).get(size)
        if not blob: return None
        tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False); tmp.write(blob); tmp.close()
        _cleanup_icon.append(tmp.name); return tmp.name
    except Exception: return None

def _cleanup_icon_files():
    for p in _cleanup_icon:
        try: os.unlink(p)
        except Exception: pass

atexit.register(_cleanup_icon_files)

def _find_best_icon():
    base = launcher.CLIENT_FILE.parent
    for ico in [base / "icon.ico", base / "docs" / "icon.ico"]:
        if ico.is_file(): return str(ico), str(ico)
    emb = _embedded_ico()          # v2.9: multi-size (16..256) icon rendered natively from the SVG -> crisp everywhere
    if emb:
        _cleanup_icon.append(emb); return emb, emb
    for svg in [base / "docs" / "logo-app.svg", base / "logo-app.svg"]:
        if svg.is_file():
            rendered = _render_svg_to_png(svg, 256)
            if rendered:
                png_path = Path(rendered); _cleanup_icon.append(rendered); raster = str(png_path); ico_path = None
                if sys.platform == "win32":
                    ico_path = _png_to_ico(raster)
                    if ico_path: _cleanup_icon.append(ico_path)
                return raster, ico_path
            if sys.platform != "win32": return str(svg), None
            break
    for png in [base / "icon.png", base / "docs" / "logo-app.png"]:
        if png.is_file():
            raster = str(png); ico_path = None
            if sys.platform == "win32":
                ico_path = _png_to_ico(raster)
                if ico_path: _cleanup_icon.append(ico_path)
            return raster, ico_path
    if sys.platform == "win32":
        fallback = _embedded_ico() or _generate_fallback_ico()
        if fallback:
            _cleanup_icon.append(fallback)
            return fallback, fallback
    return None, None
