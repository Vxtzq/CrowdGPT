"""The logo in the window and the app's icon: both come from client.py, because the updates don't bring docs/ (the mark in app/logos.py, the icon in app/icons.py).

python -m unittest discover -s tests -p test_logo.py -v
"""

import base64
import re
import unittest

from support.stub_client import client

import installer


class Logo(unittest.TestCase):
    def test_the_window_shows_the_three_colours_on_light_and_dark(self):
        for uri, colours in (
            (client.logos.LOGO_URI_LIGHT, ("#00a0dc", "#ffd600", "#008600")),
            (client.logos.LOGO_URI_DARK, ("#2fa9e0", "#f2cc0c", "#2e9e4a")),
        ):
            svg = base64.b64decode(uri.split(",", 1)[1]).decode("utf-8")
            self.assertTrue(svg.startswith("<svg") and svg.endswith("</svg>"))
            for c in colours:
                self.assertIn(c, svg)

    def test_no_colour_shows_between_two_others(self):
        """The yellow once had the same left edge as the green, and a light line showed next to the blue."""
        svgs = [
            base64.b64decode(uri.split(",", 1)[1]).decode("utf-8")
            for uri in (client.logos.LOGO_URI_LIGHT, client.logos.LOGO_URI_DARK)
        ] + [installer.DEFAULT_LOGO_SVG]
        for svg in svgs:
            starts = re.findall(r' d="M(\d+) ', svg)
            self.assertEqual(len(starts), 3)
            self.assertEqual(len(set(starts)), 3, f"two shapes start at the same edge: {starts}")

    def test_the_icon_has_every_size(self):
        pngs = client.icons._ico_pngs(base64.b64decode(client.icons._EMBEDDED_ICO_B64))
        self.assertEqual(sorted(pngs), [16, 20, 24, 32, 40, 48, 64, 96, 128, 256])
        for size, png in pngs.items():
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual((int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")), (size, size))
            self.assertEqual(png[25], 6, f"{size}: not RGBA")


if __name__ == "__main__":
    unittest.main()
