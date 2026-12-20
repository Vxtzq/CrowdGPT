from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import installer  # noqa: E402


class EmbeddedIco(unittest.TestCase):
    def test_reads_the_icon_embedded_in_client_py(self):
        data = installer.embedded_ico_bytes(REPO / "client.py")
        self.assertIsNotNone(data)
        self.assertEqual(data[:4], b"\x00\x00\x01\x00")      # ICONDIR header
        count = int.from_bytes(data[4:6], "little")
        self.assertGreaterEqual(count, 4)                    # multi-size icon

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


if __name__ == "__main__":
    unittest.main()
