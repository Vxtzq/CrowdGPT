"""Which toolkit the installer asks pywebview for. On Linux pywebview tries GTK first and prints a traceback when
PyGObject is missing, although it then opens the window with Qt, which install.sh has just installed."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import installer  # noqa: E402


class WindowToolkit(unittest.TestCase):
    def _pick(self, system, gi, env=None):
        with (
            mock.patch.object(installer.platform, "system", return_value=system),
            mock.patch.object(installer.importlib.util, "find_spec", side_effect=lambda name: object() if gi else None),
            mock.patch.dict(os.environ, env or {}, clear=True),
        ):
            return installer._window_toolkit()

    def test_linux_without_pygobject_asks_for_qt(self):
        self.assertEqual(self._pick("Linux", gi=False), "qt")

    def test_linux_with_pygobject_keeps_pywebviews_choice(self):
        self.assertIsNone(self._pick("Linux", gi=True))

    def test_the_users_own_choice_wins(self):
        self.assertIsNone(self._pick("Linux", gi=False, env={"PYWEBVIEW_GUI": "gtk"}))

    def test_windows_and_macos_are_left_alone(self):
        for system in ("Windows", "Darwin"):
            self.assertIsNone(self._pick(system, gi=False))

    def test_the_installer_window_starts_with_it(self):
        webview = mock.MagicMock()
        with (
            mock.patch.multiple(
                installer,
                webview=webview,
                _window_toolkit=lambda: "qt",
                _webview_backend_ok=lambda: True,
                InstallerAPI=mock.DEFAULT,
                _prepare_qt_icon_early=mock.DEFAULT,
                _set_windows_console_visible=lambda _v: False,
            ),
            mock.patch.object(sys, "argv", ["installer.py", "--repo-dir", str(REPO)]),
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(installer.main(), 0)
        webview.start.assert_called_once_with(debug=False, gui="qt")


if __name__ == "__main__":
    unittest.main()
