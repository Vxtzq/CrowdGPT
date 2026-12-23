from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import installer


class _EventList(list):
    def __iadd__(self, fn):
        self.append(fn)
        return self


class EmbeddedIco(unittest.TestCase):
    def test_reads_the_icon_embedded_in_client_py(self):
        data = installer.embedded_ico_bytes(REPO / "client.py")
        self.assertIsNotNone(data)
        self.assertEqual(data[:4], b"\x00\x00\x01\x00")  # ICONDIR header
        count = int.from_bytes(data[4:6], "little")
        self.assertGreaterEqual(count, 4)  # multi-size icon

    def test_missing_or_iconless_file_gives_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(installer.embedded_ico_bytes(Path(d) / "nope.py"))
            p = Path(d) / "client.py"
            p.write_text("print('no icon here')\n", encoding="utf-8")
            self.assertIsNone(installer.embedded_ico_bytes(p))

    def test_windows_icon_helper_is_a_noop_elsewhere(self):
        if sys.platform == "win32":
            self.skipTest("only meaningful off Windows")
        self.assertFalse(installer._apply_windows_window_icon("CrowdGPT Installer", "x.ico", timeout=0.1))

    def test_main_passes_localized_window_title_to_windows_icon_helper(self):
        for lang in ("en", "de", "ja"):
            with self.subTest(lang=lang):
                expected_title = installer._tr(lang, "title")
                applied = {}
                done = threading.Event()

                def fake_apply(title, ico_path, applied=applied, done=done):
                    applied["title"] = title
                    applied["ico_path"] = ico_path
                    done.set()
                    return True

                window = mock.Mock(events=mock.Mock(closing=_EventList()))
                webview = mock.MagicMock()
                webview.create_window.return_value = window

                try:
                    with (
                        mock.patch.multiple(
                            installer,
                            webview=webview,
                            _webview_backend_ok=lambda: True,
                            _window_toolkit=lambda: None,
                            _set_windows_console_visible=lambda _v: False,
                            embedded_ico_bytes=lambda _p: b"\x00\x00\x01\x00\x01\x00",
                            _apply_windows_window_icon=fake_apply,
                        ),
                        mock.patch.object(installer.platform, "system", return_value="Windows"),
                        mock.patch.object(sys, "argv", ["installer.py", "--repo-dir", str(REPO), "--lang", lang]),
                        mock.patch("builtins.print"),
                    ):
                        rc = installer.main()
                    self.assertEqual(rc, 0)
                    self.assertTrue(done.wait(timeout=2.0), "icon thread did not run")
                    self.assertEqual(webview.create_window.call_args.kwargs["title"], expected_title)
                    self.assertEqual(applied["title"], expected_title)
                    self.assertTrue(applied["ico_path"].endswith(".ico"))
                finally:
                    ico_path = applied.get("ico_path")
                    if ico_path and os.path.exists(ico_path):
                        os.remove(ico_path)


if __name__ == "__main__":
    unittest.main()
