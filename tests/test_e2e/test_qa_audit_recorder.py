"""Tests for the auditable golden-path QA recorder (`scripts/qa_record_golden_paths.py` & `scripts/qa_record_browser.mjs`)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_SCRIPT = REPO / "scripts" / "qa_record_golden_paths.py"
_BROWSER_SCRIPT = REPO / "scripts" / "qa_record_browser.mjs"


def _load_qa_module():
    spec = importlib.util.spec_from_file_location("qa_record_golden_paths", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class QaAuditRecorderTests(unittest.TestCase):
    """Verify the auditable QA terminal & browser recording pipeline stays healthy."""

    def setUp(self):
        self.qa = _load_qa_module()

    def test_terminal_svg_renderer_escapes_html_and_applies_status_badges(self):
        svg = self.qa.render_terminal_svg(
            "GP-1 · Install & <Verify>",
            "subtitle & check",
            [
                "$ python client.py --version",
                "[STEP] Check output",
                "[PASS] ok <100%>",
                "[FAIL] simulated 401 error",
                "x" * 150,
            ],
            elapsed_s=3.4,
            badge="PASS",
        )
        self.assertIn("<svg ", svg)
        self.assertIn("&lt;Verify&gt;", svg)
        self.assertIn("&lt;100%&gt;", svg)
        self.assertIn("#4ade80", svg)
        self.assertIn("#f87171", svg)
        self.assertIn("#38bdf8", svg)
        self.assertIn("t+003.4s", svg)

    def test_terminal_recorder_captures_typed_commands_and_encodes_mp4_when_tools_present(self):
        rec = self.qa.TerminalRecorder("QA Smoke", "Auditable test clip")
        rec.step("Step 1")
        rec.type_command("python client.py --version")
        rec.add_output(["crowdgpt-client 4.38", "line 2"])
        rec.finish(True, "smoke passed")
        self.assertGreaterEqual(len(rec.frames), 6)
        self.assertEqual(rec.frames[-1][1], "PASS")

        if shutil.which("rsvg-convert") and shutil.which("ffmpeg"):
            with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-unit-") as d:
                mp4 = rec.encode_mp4(Path(d) / "smoke.mp4")
                self.assertTrue(mp4.is_file())
                self.assertGreater(mp4.stat().st_size, 1000)

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_browser_recorder_script_passes_node_syntax_check(self):
        res = subprocess.run(
            [shutil.which("node"), "--check", str(_BROWSER_SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_every_qa_scenario_declares_explicit_mock_disclosures(self):
        expected_ids = {
            "gp1_install_uninstall",
            "gp2_account_onboarding",
            "gp3_anonymous_contribution",
            "gp4_logged_in_and_logging",
            "gp5_shutdown_and_recovery",
            "gp6_web_ui_live",
            "gp7_docker_managed_ui",
            "gp8_desktop_gui",
            "gp9_tui_rich_live",
            "gp10_headless_cli",
        }
        self.assertEqual(set(self.qa.SCENARIO_MOCKS.keys()), expected_ids)
        for sid, entries in self.qa.SCENARIO_MOCKS.items():
            self.assertTrue(entries, f"{sid} must list its mocks/substitutes")
            for entry in entries:
                self.assertTrue(entry.get("what"), f"{sid} mock entry missing 'what'")
                self.assertTrue(entry.get("why"), f"{sid} mock entry missing 'why'")

    def test_every_qa_scenario_has_valid_mock_timeline_svg_and_png(self):
        self.assertEqual(set(self.qa.SCENARIO_TIMELINES.keys()), set(self.qa.SCENARIO_MOCKS.keys()))
        for sid in self.qa.SCENARIO_TIMELINES:
            svg = self.qa.render_mock_timeline_svg(sid, duration_s=20.0)
            self.assertIn("<svg ", svg)
            self.assertIn("Mock Impact Timeline", svg)
            self.assertIn("20.0s", svg)
            self.assertIn("Visual impact:", svg)

        if shutil.which("rsvg-convert"):
            with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-tl-") as d:
                png = self.qa.export_mock_timeline_png("gp8_desktop_gui", Path(d) / "gp8_timeline.png", duration_s=60.4)
                self.assertTrue(png.is_file())
                self.assertGreater(png.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
