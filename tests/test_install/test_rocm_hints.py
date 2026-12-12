"""Linux ROCm install: old cards get the ROCm 6.0 wheels, and the user is told which override may help.

Standard library only: `rocminfo` is replaced by canned output and nothing is installed.
"""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import installer  # noqa: E402


def _api(rocminfo):
    api = object.__new__(installer.InstallerAPI)      # no window, no detection: only what these methods read
    api._rocminfo_out = rocminfo
    api.logged = []
    api.log = lambda line, kind="": api.logged.append((kind, str(line)))
    return api


def _hints(rocminfo):
    api = _api(rocminfo)
    api._rocm_arch_hint()
    return " ".join(line for _kind, line in api.logged)


class ArchHint(unittest.TestCase):
    def test_gfx906_is_told_about_the_rocm60_wheels_and_its_override(self):
        text = _hints("  Name: gfx906\n")
        self.assertIn("rocm6.0", text)
        self.assertIn("HSA_OVERRIDE_GFX_VERSION=9.0.6", text)

    def test_consumer_cards_get_their_override(self):
        self.assertIn("HSA_OVERRIDE_GFX_VERSION=10.3.0", _hints("Name: gfx1030\n"))
        self.assertIn("HSA_OVERRIDE_GFX_VERSION=11.0.0", _hints("Name: gfx1100\n"))

    def test_current_cards_get_no_warning(self):
        self.assertEqual(_hints("Name: gfx1201\n"), "")

    def test_unreadable_or_unknown_architecture_is_said(self):
        self.assertIn("Could not read the GPU architecture", _hints(""))
        self.assertIn("gfx942", _hints("Name: gfx942\n"))

    def test_every_hint_is_a_warning(self):
        api = _api("Name: gfx906\n")
        api._rocm_arch_hint()
        self.assertTrue(api.logged and all(kind == "warn" for kind, _ in api.logged))


class Gfx906Detection(unittest.TestCase):
    def test_detected_from_rocminfo(self):
        self.assertTrue(_api("Name: gfx906\n")._is_gfx906())
        self.assertFalse(_api("Name: gfx1100\n")._is_gfx906())
        self.assertFalse(_api("")._is_gfx906())


if __name__ == "__main__":
    unittest.main()
