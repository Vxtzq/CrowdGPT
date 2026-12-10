"""Render the client's update screen offscreen and save PNGs (docs/screenshots/update-screen-*.png).

    QT_QPA_PLATFORM=offscreen QTWEBENGINE_CHROMIUM_FLAGS="--no-sandbox --disable-gpu" \\
        python scripts/render_update_screen.py . docs/screenshots

Needs PyQt6 with Qt WebEngine (installed by `uv sync`).

The page and its status format are taken from client.py as they are; a tiny local server plays the
status the client would report. Rendered by Qt WebEngine (what the desktop window uses on Linux).
"""
import http.server, json, re, sys, threading
from pathlib import Path

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
src = (REPO / "client.py").read_text(encoding="utf-8")
html = re.search(r'^_UPDATE_HTML = """(.*?)"""', src, re.S | re.M).group(1)
path = re.search(r'^_UPDATE_STATUS_PATH = "([^"]+)"', src, re.M).group(1)
version = re.search(r'^CLIENT_VERSION = "([^"]+)"', src, re.M).group(1)
STATES = {
    "downloading": {"crowdgpt_update": 1, "version": version, "state": "downloading", "text": "Downloading the update.", "reason": "",
                    "file": 87, "files": 145, "attempt": 0, "attempts": 6, "wait": 0},
    "waiting": {"crowdgpt_update": 1, "version": version, "state": "waiting",
                "text": "The update is not finished yet. CrowdGPT will try again by itself.",
                "reason": "A file could not be downloaded. Please check the internet connection.",
                "file": 87, "files": 145, "attempt": 2, "attempts": 6, "wait": 27},
}
current = {"name": "downloading"}

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.split("?")[0] == path: body, kind = json.dumps(STATES[current["name"]]).encode(), "application/json"
        else: body, kind = html.replace("__DESKTOP__", "0").replace("__STATUS__", path).encode(), "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_address[1]}/"

from PyQt6.QtCore import QTimer, QUrl
from PyQt6.QtWidgets import QApplication
from PyQt6.QtWebEngineWidgets import QWebEngineView
app = QApplication(sys.argv[:1])
shots = [("desktop-downloading", "downloading", 540, 380), ("desktop-waiting", "waiting", 540, 380),
         ("web-downloading", "downloading", 1280, 720), ("web-waiting", "waiting", 1280, 720)]
view = QWebEngineView()

def take(i=0):
    if i == len(shots): return app.quit()
    name, state, w, h = shots[i]
    current["name"] = state
    view.resize(w, h); view.show(); view.load(QUrl(url))
    def grab():
        view.grab().save(str(OUT / f"update-screen-{name}.png")); print("saved", name, w, h, flush=True); take(i + 1)
    QTimer.singleShot(3500, grab)

take(); app.exec()
