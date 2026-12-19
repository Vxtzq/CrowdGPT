"""The overview carries the loss chart; the GPU box and Network page do not."""
import re
import unittest
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "client.html").read_text(encoding="utf-8")


def _section(html, start, end):
    a = html.index(start)
    b = html.index(end, a)
    return html[a:b]


class DashboardLossChart(unittest.TestCase):
    def test_overview_has_loss_chart_with_both_modes(self):
        overview = _section(HTML, '<div class="dz-main dz-page" data-page="overview">', 'data-page="contrib"')
        self.assertIn('id="dz-n-loss"', overview)
        self.assertIn('id="dz-n-loss-tabs"', overview)
        self.assertIn('data-m="all">All time', overview)
        self.assertIn('data-m="live">Current loss', overview)
        self.assertIn('id="dz-actwidget" hidden', overview)
        self.assertNotIn('<polygon class="band"', overview)
        self.assertLess(overview.index('dz-overviewloss'), overview.index('dz-predcard'))
        predcard = _section(overview, 'class="dz-card dz-predcard"', '</section>')
        self.assertLess(predcard.index('dz-actwidget'), predcard.index('<h2>Model predictions</h2>'))

    def test_settings_swap_current_loss_toggle_for_activity_tab(self):
        settings = _section(HTML, '<div class="dz-page dz-set" data-page="settings"', '</main>')
        self.assertIn('id="pref-show-activity"', settings)
        self.assertIn('Show activity tab', settings)
        self.assertNotIn('pref-show-loss', HTML)
        self.assertNotIn('Show current loss', HTML)
        self.assertIn('id="btn-open-install"', settings)
        self.assertIn('Open install folder', settings)

    def test_gpu_box_has_no_loss_row(self):
        devbox = _section(HTML, 'id="dz-devbox"', 'id="dz-devs"')
        self.assertNotIn('dz-loss', devbox)
        self.assertNotIn('<dt>Loss</dt>', devbox)

    def test_network_page_has_no_loss_chart(self):
        network = _section(HTML, '<div class="dz-page dz-netpage" data-page="network"', 'data-page="board"')
        self.assertNotIn('dz-n-loss', network)

    def test_loss_updates_follow_the_overview_page(self):
        js = HTML[HTML.index("const PAGES="):]
        self.assertRegex(js, re.compile(r"if\(page==='overview'&&lossMode==='live'\)renderLossChart\(\)"))
        self.assertNotIn("page==='network'&&lossMode==='live'", js)
        self.assertNotIn("if(lossMode==='live'&&page==='network'", js)
        self.assertNotIn('<polygon class="band"', js)
        self.assertIn("const PREF_ACTIVITY='crowdgpt-show-activity'", HTML)
        self.assertIn('lossRoundValue', js)
        self.assertNotIn("lossMode='all';try{localStorage.setItem(PREF_LMODE,'all')", js)
        self.assertNotIn('Start training to see the live loss.', js)


if __name__ == "__main__":
    unittest.main()
