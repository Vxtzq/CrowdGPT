"""Docker wiring for the web UI: entrypoint flags and compose settings."""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENTRYPOINT = ROOT / "docker" / "docker-entrypoint.sh"
COMPOSE = ROOT / "docker-compose.yml"

try:
    import yaml
except ImportError:
    yaml = None


@unittest.skipIf(shutil.which("bash") is None, "needs bash")
class EntrypointWebTest(unittest.TestCase):
    def run_entrypoint(self, extra_env):
        """Run the entrypoint as non-root and return the args it passes to python."""
        with tempfile.TemporaryDirectory() as tmp:
            bindir = Path(tmp, "bin")
            bindir.mkdir()
            fake = bindir / "python"
            fake.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            env = {
                "PATH": f"{bindir}:/usr/bin:/bin",
                "CROWDGPT_DATA_DIR": tmp,
                # The script does `cd /app`; an exported function makes it a no-op here.
                "BASH_FUNC_cd%%": "() { :; }",
                **extra_env,
            }
            if os.getuid() == 0:
                self.skipTest("the root branch re-execs through gosu")
            out = subprocess.run(
                ["bash", str(ENTRYPOINT)], env=env, capture_output=True,
                text=True, timeout=30, check=True,
            )
            return out.stdout.split()

    def test_web_flag_adds_web_and_no_tui(self):
        args = self.run_entrypoint({"CROWDGPT_WEB": "1"})
        self.assertIn("--web", args)
        self.assertIn("--no-tui", args)

    def test_web_off_by_default(self):
        args = self.run_entrypoint({})
        self.assertEqual(args[:2], ["client.py", "--headless"])
        self.assertNotIn("--web", args)
        self.assertNotIn("--no-tui", args)


@unittest.skipIf(yaml is None, "needs PyYAML")
class ComposeWebTest(unittest.TestCase):
    def setUp(self):
        self.service = yaml.safe_load(COMPOSE.read_text())["services"]["crowdgpt"]

    def test_web_variables_pass_through_with_defaults(self):
        env = self.service["environment"]
        expected = {
            "CROWDGPT_WEB": "${CROWDGPT_WEB:-0}",
            "CROWDGPT_WEB_HOST": "${CROWDGPT_WEB_HOST:-127.0.0.1}",
            "CROWDGPT_WEB_PORT": "${CROWDGPT_WEB_PORT:-8765}",
            "CROWDGPT_WEB_AUTH": "${CROWDGPT_WEB_AUTH:-auto}",
            "CROWDGPT_WEB_TOKEN": "${CROWDGPT_WEB_TOKEN:-}",
            "CROWDGPT_WEB_ALLOWED_HOSTS": "${CROWDGPT_WEB_ALLOWED_HOSTS:-}",
        }
        for key, value in expected.items():
            self.assertEqual(env.get(key), value, key)

    def test_healthcheck_probes_healthz_only_when_web_is_on(self):
        test = self.service["healthcheck"]["test"]
        cmd = test[-1] if isinstance(test, list) else test
        self.assertIn('[ "$$CROWDGPT_WEB" != "1" ] ||', cmd)
        self.assertIn("curl -fsS http://127.0.0.1:$${CROWDGPT_WEB_PORT}/healthz", cmd)


if __name__ == "__main__":
    unittest.main()
