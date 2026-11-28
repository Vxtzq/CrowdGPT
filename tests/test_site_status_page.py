"""The standalone status page must use the same header and theme as the site.

`docs/index.html` is the relaunch design: a 1440px header shell, sans-serif
navigation sized in `clamp()`, a working light/dark toggle, a source button and
a hamburger menu below the compact breakpoint. `docs/status.html` was merged
from a standalone dashboard that shipped its own older header (1180px shell,
11.5px monospace nav, serif wordmark, dark only). This test pins the parts that
made those two pages look like different sites so a future copy cannot quietly
drift back.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
INDEX = DOCS / "index.html"
STATUS = DOCS / "status.html"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class StatusHeaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = _read(INDEX)
        self.status = _read(STATUS)

    def test_theme_is_set_before_the_stylesheet_is_parsed(self):
        theme_script = self.status.index("setAttribute('data-theme'")
        style = self.status.index("<style>")
        self.assertLess(theme_script, style, "theme bootstrap must run before CSS")

    def test_header_has_the_site_controls(self):
        header = self.status[self.status.index("<header>"):self.status.index("</header>")]
        for marker in (
            'class="header-inner"',
            'class="logo"',
            'class="logo-text"',
            'id="theme-toggle"',
            'class="gh-btn"',
            'class="mobile-menu-btn"',
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, header)
        self.assertIn('href="status.html" class="active"', header)

    def test_mobile_menu_is_present(self):
        self.assertIn('class="mobile-menu-overlay"', self.status)
        self.assertIn("openMobileMenu", self.status)
        self.assertIn("closeMobileMenu", self.status)

    def test_header_shell_and_nav_match_the_index(self):
        shell = re.search(r"\.header-inner\{[^}]*max-width:(\d+)px", self.status)
        self.assertIsNotNone(shell)
        self.assertEqual(shell.group(1), "1440")

        nav = re.search(r"nav a\{[^}]*font-size:(clamp\([^)]*\))[;}]", self.status)
        self.assertIsNotNone(nav)
        self.assertEqual(nav.group(1), "clamp(15px,1.05vw,17px)")
        self.assertNotIn("nav a{font-family:var(--mono)", self.status)

    def test_light_theme_retints_the_dashboard(self):
        self.assertIn('html[data-theme="light"] .theme-btn .icon-moon', self.status)
        self.assertIn(":root[data-theme=\"light\"]{", self.status)
        # Calendar and loss chart must not keep dark-only hard-coded fills.
        self.assertIn("--cal-0:#161b22", self.status)
        self.assertIn("--cal-0:#ebedf0", self.status)
        self.assertIn('style="fill:var(--text-muted)"', self.status)


if __name__ == "__main__":
    unittest.main()
