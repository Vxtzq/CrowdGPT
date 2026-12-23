"""The update screen in the application window, in a real process and a real web view.

A desktop start that has to fetch its package opens the window at once, shows the fetch in it and
then restarts, so that the normal start-up opens the real window. This test runs a private copy of
client.py as a program, with pywebview on Qt's `offscreen` platform (nothing appears on a screen),
and reads the page inside the window while a fake release is fetched:

  - the window shows the steps, the file count, the wait before a new try and its reason;
  - at the end the process restarts with its own arguments, and the package is on disk;
  - when the fetch gives up the window keeps the last message, and closing it ends the process;
  - closing the window during the fetch ends the process, and the next start can carry on;
  - without a display, or without pywebview, the same fetch runs with terminal lines only;
  - the window speaks the language of the system (Qt WebEngine reports it): English in these tests,
    whatever the locale of the machine that runs them, and French when the process is started in a
    French locale (the other languages are checked on the page itself, in test_update_screen.py).

The copy differs from client.py by a few lines added around its `_ensure_package()` call: the fake
release (no network, no signature), short pauses, a `_restart_self` that only records the restart,
and a thread that reads the window. Nothing after `_ensure_package()` runs (no torch, no client).

Needs pywebview with Qt WebEngine in the interpreter that runs it, or in the one named by
CROWDGPT_TEST_GUI_PYTHON; skipped otherwise. Linux only.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# How many files a release has: everything in the signing script's ROOTS and FILES, so a new module does not break these tests.
FILES = sum(
    1
    for p in [
        REPO / "crowdgpt" / "__init__.py",
        REPO / "crowdgpt" / "__main__.py",
        *(REPO / "crowdgpt" / "client").rglob("*"),
    ]
    if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".bak", ".new")
)
CALL = "\n_ensure_package()\n"

BEFORE = r"""
# ---- added by test_update_screen_window.py ----
import json as _json, threading as _threading, types
_SCENARIO, _LOG = os.environ["T_SCENARIO"], os.environ["T_LOG"]
def _note(**kw):
    with open(_LOG, "a", encoding="utf-8") as f: f.write(_json.dumps(kw) + "\n")
_served = {n: (Path(os.environ["T_REPO"]) / n).read_bytes().replace(b"\r\n", b"\n") for n in _signed_files_on_disk(Path(os.environ["T_REPO"]), ("crowdgpt/client/",)) | {"crowdgpt/__init__.py", "crowdgpt/__main__.py"}}
def _fetch_remote_version():
    _REMOTE_EXTRA.update({n: hashlib.sha256(b).hexdigest() for n, b in _served.items()})
    return CLIENT_VERSION, "a" * 64, "b" * 64
_asked = [0]
def _get(url, timeout=None):
    _asked[0] += 1; time.sleep(0.05)
    if _SCENARIO == "offline" or (_SCENARIO == "retry" and _asked[0] == 31):
        raise OSError("no route to host, see /home/someone/secret.log")
    return types.SimpleNamespace(content=_served[url[len(PACKAGE_URL):]], raise_for_status=lambda: None)
requests.get = _get
_PACKAGE_RETRY_DELAYS = (4,) if _SCENARIO == "retry" else (1, 1)
def _restart_self(resume_training=False):
    _note(restart=sys.argv[1:], resume=resume_training); os._exit(0)
if _SCENARIO == "nowebview": sys.modules["webview"] = None
def _watch():
    import webview
    while not webview.windows: time.sleep(0.05)
    window, last = webview.windows[0], None
    _note(title=window.title)
    while True:
        try: page = window.evaluate_js("document.body.className+'|'+document.getElementById('bar').className+'|'"
                                       "+document.getElementById('fill').style.width+'|'+document.body.innerText")
        except Exception: page = None
        if page and page != last: _note(page=page); last = page
        if page and ((_SCENARIO == "offline" and page.startswith("failed")) or (_SCENARIO == "closed" and "File 4" in page)):
            time.sleep(0.5); _note(closing=True); window.destroy(); return
        time.sleep(0.1)
if _SCENARIO in ("retry", "offline", "closed"): _threading.Thread(target=_watch, daemon=True).start()
"""
AFTER = """
_note(continued=True, webview="webview" in sys.modules and sys.modules["webview"] is not None, server="http.server" in sys.modules)
os._exit(0)
"""


def gui_python():
    """An interpreter with pywebview and Qt WebEngine, or None."""
    for python in (sys.executable, os.environ.get("CROWDGPT_TEST_GUI_PYTHON")):
        if not python:
            continue
        try:
            ok = (
                subprocess.run(
                    [python, "-c", "import requests, webview, qtpy, qtpy.QtWebEngineWidgets"],
                    capture_output=True,
                    timeout=60,
                    env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
                    check=False,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if ok:
            return python
    return None


PYTHON = gui_python() if sys.platform.startswith("linux") else None


@unittest.skipUnless(
    PYTHON, "needs pywebview with Qt WebEngine (set CROWDGPT_TEST_GUI_PYTHON to an interpreter that has them)"
)
class WindowTest(unittest.TestCase):
    def run_client(self, scenario, *argv, display=True, locale="en_US.UTF-8"):
        home = Path(tempfile.mkdtemp(prefix="crowdgpt-window-"))
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        src = (REPO / "client.py").read_text(encoding="utf-8")
        self.assertEqual(src.count(CALL), 1)
        (home / "client.py").write_text(src.replace(CALL, BEFORE + CALL + AFTER), encoding="utf-8")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM", "CROWDGPT_UPDATE_SCREEN")
        }
        env.update(
            T_SCENARIO=scenario,
            T_LOG=str(home / "seen.jsonl"),
            T_REPO=str(REPO),
            PYWEBVIEW_GUI="qt",
            QTWEBENGINE_CHROMIUM_FLAGS="--disable-gpu --no-sandbox",
            PYTHONDONTWRITEBYTECODE="1",
        )
        env.update(LANG=locale, LANGUAGE=locale.split(".")[0], LC_ALL=locale)  # the window's language is the system's
        if display:
            env["QT_QPA_PLATFORM"] = "offscreen"  # a window that is drawn nowhere
        done = subprocess.run(
            [PYTHON, str(home / "client.py"), *argv],
            cwd=home,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        log = home / "seen.jsonl"
        seen = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        self.home = home
        return done, seen, [s["page"] for s in seen if "page" in s]

    def installed(self):
        return (
            sorted(p.relative_to(self.home).as_posix() for p in (self.home / "crowdgpt").rglob("*.py"))
            if (self.home / "crowdgpt").exists()
            else []
        )

    def test_the_window_shows_the_fetch_then_the_client_restarts(self):
        done, seen, pages = self.run_client("retry", "--server", "http://127.0.0.1:9", "--no-update")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn({"title": "CrowdGPT"}, seen)
        text = "\n".join(pages)
        self.assertTrue(all("Updating CrowdGPT" in p for p in pages), pages[:2])
        self.assertIn("Version ", text)
        self.assertIn("Downloading the update.", text)
        counts = [
            int(p.split("File ")[1].split(" of ")[0]) for p in pages if p.startswith("downloading|") and "File " in p
        ]
        self.assertGreater(len(counts), 3)
        self.assertEqual(counts, sorted(counts))
        self.assertTrue(all(f" of {FILES}" in p for p in pages if "File " in p))
        widths = [
            int(p.split("|")[2].rstrip("%")) for p in pages if p.startswith("downloading|bar|") and p.split("|")[2]
        ]
        self.assertEqual(widths, sorted(widths))
        self.assertGreater(widths[-1], 80)
        waits = [p for p in pages if p.startswith("waiting|bar off|")]
        self.assertTrue(waits, pages)
        self.assertIn("The update is not finished yet. CrowdGPT will try again by itself.", waits[0])
        self.assertIn("A file could not be downloaded. Please check the internet connection.", waits[0])
        self.assertRegex(waits[0], r"Next try in [34] s \(try 1 of 1\)")
        self.assertGreater(len({p.split("Next try in ")[1].split(" s")[0] for p in waits}), 1)  # it counts down
        self.assertTrue(pages[-1].startswith("done|"), pages[-1])
        self.assertIn("Update finished. CrowdGPT is starting.", pages[-1])
        self.assertNotIn("someone", text)
        self.assertNotIn("no route", text)
        self.assertNotIn(str(self.home), text)
        # The restart: same arguments, the package complete, and nothing ran past the check in this process.
        self.assertEqual(seen[-1], {"restart": ["--server", "http://127.0.0.1:9", "--no-update"], "resume": False})
        self.assertFalse([s for s in seen if "continued" in s])
        self.assertEqual(len(self.installed()), FILES)
        self.assertIn("[update] Update finished. CrowdGPT is starting.", done.stderr)

    def test_the_window_speaks_the_language_of_the_system(self):
        done, seen, pages = self.run_client("retry", "--no-update", locale="fr_FR.UTF-8")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        text = "\n".join(pages)
        self.assertTrue(all("Mise à jour de CrowdGPT" in p for p in pages), pages[:2])
        self.assertIn("Téléchargement de la mise à jour.", text)
        self.assertRegex(text, r"Fichier \d+ sur " + str(FILES))
        waits = [p for p in pages if p.startswith("waiting|bar off|")]
        self.assertTrue(waits, pages)
        self.assertIn("La mise à jour n'est pas encore terminée. CrowdGPT réessaiera automatiquement.", waits[0])
        self.assertIn("Un fichier n'a pas pu être téléchargé. Vérifiez votre connexion internet.", waits[0])
        self.assertRegex(waits[0], r"Prochain essai dans [34] s \(essai 1 sur 1\)")
        self.assertIn("Mise à jour terminée. CrowdGPT démarre.", pages[-1])
        for english in ("Updating", "Downloading", "Next try", "File "):
            self.assertNotIn(english, text)
        self.assertIn("[update] Update finished. CrowdGPT is starting.", done.stderr)  # the terminal stays English

    def test_giving_up_keeps_the_last_message_until_the_window_is_closed(self):
        done, seen, pages = self.run_client("offline")
        self.assertEqual(done.returncode, 1, done.stderr[-2000:])
        final = [p for p in pages if p.startswith("failed|")]
        self.assertTrue(final, pages)
        self.assertTrue(final[-1].startswith("failed|bar off|"), final[-1])
        self.assertIn(
            "The update could not be finished. Start CrowdGPT again later; nothing needs to be repaired.", final[-1]
        )
        self.assertIn("A file could not be downloaded. Please check the internet connection.", final[-1])
        self.assertNotIn("someone", "\n".join(pages))
        self.assertEqual(seen[-1], {"closing": True})  # no restart, nothing past the check
        self.assertEqual(self.installed(), [])
        # Qt may log its own teardown after the client's last line ("Release of profile requested but
        # WebEnginePage still not deleted"); the client's last word is what this checks.
        own = [l for l in done.stderr.strip().splitlines() if "WebEngine" not in l]
        self.assertIn("Nothing needs to be repaired: start the client again later", own[-1])
        self.assertNotIn("Traceback", done.stderr)

    def test_closing_the_window_during_the_fetch_stops_the_client(self):
        done, seen, pages = self.run_client("closed")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(seen[-1], {"closing": True})
        self.assertIn(
            "[update] Update interrupted: the window was closed. It continues at the next start.", done.stderr
        )
        self.assertEqual(self.installed(), [])  # nothing half-written; the next start fetches again
        self.assertNotIn("Traceback", done.stderr)

    def test_without_a_display_the_fetch_runs_with_terminal_lines_only(self):
        done, seen, pages = self.run_client("nodisplay", display=False)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(
            seen, [{"continued": True, "webview": False, "server": False}]
        )  # no toolkit imported, no restart
        self.assertEqual(len(self.installed()), FILES)
        self.assertIn(f"[update] Downloading file 1 of {FILES}.", done.stderr)
        self.assertIn("[update] Update finished. CrowdGPT is starting.", done.stderr)

    def test_without_pywebview_the_fetch_runs_with_terminal_lines_only(self):
        done, seen, pages = self.run_client("nowebview")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(seen, [{"continued": True, "webview": False, "server": False}])
        self.assertEqual(len(self.installed()), FILES)
        self.assertIn("[update] no window for the update (ModuleNotFoundError); progress is shown here.", done.stderr)
        self.assertIn("[update] Update finished. CrowdGPT is starting.", done.stderr)

    def test_headless_and_the_terminal_commands_never_touch_a_toolkit(self):
        for argv in (("--headless",), ("--doctor",), ("--version",), ("--login", "--user", "a")):
            with self.subTest(argv=argv):
                done, seen, pages = self.run_client("terminal", *argv)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertEqual(seen, [{"continued": True, "webview": False, "server": False}])
                self.assertIn("[update] Update finished. CrowdGPT is starting.", done.stderr)


if __name__ == "__main__":
    unittest.main()
