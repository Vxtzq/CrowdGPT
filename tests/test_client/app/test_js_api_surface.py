"""The window's js_api object must not lead pywebview into the native window.

pywebview builds window.pywebview.api by walking every public attribute of the js_api object,
recursing into any non-callable object it finds. A public reference to the pywebview Window took
it into the WinForms form, whose property reads from that thread could hang the start.
"""

import unittest
from pathlib import Path

from support.stub_client import client


class JsApiSurface(unittest.TestCase):
    def test_api_has_no_public_window(self):
        api = client.jsapi.Api()
        public = {n for n in dir(api) if not n.startswith("_")}
        self.assertNotIn("window", public)

    def test_run_gui_keeps_the_window_private(self):
        src = (Path(__file__).resolve().parents[3] / "crowdgpt" / "client" / "app" / "gui.py").read_text(
            encoding="utf-8"
        )
        src = src[src.index("def run_gui(") :]
        src = src[: src.index("\ndef ", 1)] if "\ndef " in src[1:] else src
        self.assertNotIn("api.window =", src)
        self.assertIn("api._window = window", src)


if __name__ == "__main__":
    unittest.main()
