"""Widgets on the site are found by id, and doc headings get ids from their titles.

The glossary has a term called Loss, so its heading became id="loss", the same id
the loss chart is looked up by. site.js drew the chart inside that heading, with
none of the chart's styles. This keeps a heading from ever being taken for a widget.
"""
from __future__ import annotations

import pathlib
import re
import unittest

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"


def bare_id_hooks(js: str) -> set[str]:
    """Ids that site.js looks up with nothing but the id, as in $('#loss')."""
    hooks = set()
    for arg in re.findall(r"\$\$?\('([^']*)'", js):
        for part in arg.split(","):
            m = re.fullmatch(r"\s*#([\w-]+)\s*", part)
            if m:
                hooks.add(m.group(1))
    return hooks


def heading_ids(html: str) -> set[str]:
    return set(re.findall(r'<h[1-6][^>]*\sid="([^"]+)"', html))


class WidgetHooksTest(unittest.TestCase):
    def test_the_helpers_see_what_they_should(self):
        self.assertEqual(bare_id_hooks("$('#a'); $$('#b .c'); $('[x],#d'); $('.chart#e')"), {"a", "d"})
        self.assertEqual(heading_ids('<h3 id="loss">Loss</h3><div id="x"></div>'), {"loss"})

    def test_no_heading_shares_an_id_with_a_widget_hook(self):
        hooks = bare_id_hooks((DOCS / "static" / "site.js").read_text(encoding="utf-8"))
        self.assertIn("map", hooks)  # the parser still finds the real hooks
        clashes = []
        for page in sorted(DOCS.rglob("*.html")):
            for i in sorted(heading_ids(page.read_text(encoding="utf-8")) & hooks):
                clashes.append(f"{page.relative_to(DOCS)} #{i}")
        self.assertEqual(clashes, [])


if __name__ == "__main__":
    unittest.main()
