"""The logo in the window and the app's icon: both come from client.py, because the updates don't bring docs/ (the mark in app/logos.py, the icon in app/icons.py).

    python -m unittest discover -s tests -p test_logo.py -v
"""
import base64
import unittest

from support.stub_client import client


class Logo(unittest.TestCase):
    def test_the_window_shows_the_three_colours_on_light_and_dark(self):
        for uri, colours in ((client.logos.LOGO_URI_LIGHT, ("#00a0dc", "#ffd600", "#008600")),
                             (client.logos.LOGO_URI_DARK, ("#2fa9e0", "#f2cc0c", "#2e9e4a"))):
            svg = base64.b64decode(uri.split(",", 1)[1]).decode("utf-8")
            self.assertTrue(svg.startswith("<svg") and svg.endswith("</svg>"))
            for c in colours:
                self.assertIn(c, svg)

    def test_the_icon_has_every_size(self):
        pngs = client.icons._ico_pngs(base64.b64decode(client.icons._EMBEDDED_ICO_B64))
        self.assertEqual(sorted(pngs), [16, 20, 24, 32, 40, 48, 64, 96, 128, 256])
        for size, png in pngs.items():
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual((int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")), (size, size))
            self.assertEqual(png[25], 6, f"{size}: not RGBA")


if __name__ == "__main__":
    unittest.main()
