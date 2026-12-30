"""env_flag reads yes/no environment variables the same way everywhere.

    python -m unittest discover -s tests -v
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt.client.core import envvars

ROOT = Path(__file__).resolve().parents[3]


class EnvFlagTests(unittest.TestCase):
    def setUp(self):
        warned = mock.patch.object(envvars, "_FLAG_WARNED", set())
        warned.start(); self.addCleanup(warned.stop)

    def _flag(self, raw, default):
        env = {} if raw is None else {"CROWDGPT_TEST_FLAG": raw}
        with mock.patch.dict(os.environ, env):
            if raw is None:
                os.environ.pop("CROWDGPT_TEST_FLAG", None)
            return envvars.env_flag("CROWDGPT_TEST_FLAG", default)

    def test_on_and_off_words(self):
        for raw in ("1", "true", "TRUE", "yes", "on", " On "):
            with self.subTest(raw=raw):
                self.assertIs(self._flag(raw, False), True)
        for raw in ("0", "false", "No", "off", " OFF "):
            with self.subTest(raw=raw):
                self.assertIs(self._flag(raw, True), False)

    def test_unset_and_empty_keep_the_default(self):
        for default in (True, False, None):
            self.assertIs(self._flag(None, default), default)
            self.assertIs(self._flag("", default), default)
            self.assertIs(self._flag("  ", default), default)

    def test_unknown_value_keeps_the_default_and_warns_once(self):
        with self.assertLogs("client", level="WARNING") as logs:
            self.assertIs(self._flag("maybe", True), True)
            self.assertIs(self._flag("maybe", False), False)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("CROWDGPT_TEST_FLAG", logs.output[0])


class EngramSwitchTests(unittest.TestCase):
    def _engram(self, raw):
        env = {k: v for k, v in os.environ.items() if k != "CROWDGPT_ENGRAM"}
        if raw is not None:
            env["CROWDGPT_ENGRAM"] = raw
        env["PYTHONPATH"] = str(ROOT)
        out = subprocess.run([sys.executable, "-c", "from crowdgpt.client.core import config; print(config.ENGRAM_ACTIVE)"],
                             env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=60, check=True)
        return out.stdout.strip()

    def test_true_keeps_engram_on_and_zero_turns_it_off(self):
        for raw, want in ((None, "True"), ("1", "True"), ("true", "True"), ("on", "True"), ("0", "False"), ("false", "False")):
            with self.subTest(raw=raw):
                self.assertEqual(self._engram(raw), want)


if __name__ == "__main__":
    unittest.main()
