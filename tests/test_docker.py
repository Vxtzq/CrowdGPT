"""Docker wiring for the web UI: entrypoint flags and compose settings."""
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENTRYPOINT = ROOT / "docker" / "docker-entrypoint.sh"
COMPOSE = ROOT / "docker-compose.yml"
RUN_SH = ROOT / "docker" / "run.sh"
DOCS = (ROOT / "DOCKER.md", ROOT / ".env.example")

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


@unittest.skipIf(shutil.which("bash") is None, "needs bash")
class RunShWebHintTest(unittest.TestCase):
    def run_sh(self, args, extra_env=None, compose_rc=0):
        """Run a copy of run.sh against a fake docker; return (returncode, stderr)."""
        with tempfile.TemporaryDirectory() as tmp:
            # A copy under tmp/docker/ makes tmp the project root, so no real .env is read.
            Path(tmp, "docker").mkdir()
            shutil.copy(RUN_SH, Path(tmp, "docker", "run.sh"))
            bindir = Path(tmp, "bin")
            bindir.mkdir()
            fake = bindir / "docker"
            fake.write_text(f'#!/bin/sh\n[ "$2" = version ] && exit 0\nexit {compose_rc}\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            env = {"PATH": f"{bindir}:/usr/bin:/bin", **(extra_env or {})}
            out = subprocess.run(
                ["bash", str(Path(tmp, "docker", "run.sh")), "cpu", *args],
                env=env, capture_output=True, text=True, timeout=30,
            )
            return out.returncode, out.stderr

    def test_up_detached_prints_the_url(self):
        rc, err = self.run_sh(["up", "-d"], {"CROWDGPT_WEB": "1"})
        self.assertEqual(rc, 0)
        self.assertIn("Web UI: http://localhost:8765", err)
        self.assertNotIn("token", err)

    def test_custom_port_and_lan_host(self):
        _, err = self.run_sh(["up", "-d"], {
            "CROWDGPT_WEB": "1", "CROWDGPT_WEB_HOST": "192.168.1.5", "CROWDGPT_WEB_PORT": "9000"})
        self.assertIn("Web UI: http://192.168.1.5:9000", err)

    def test_token_hint_when_auth_needs_one(self):
        cases = [
            {"CROWDGPT_WEB_HOST": "0.0.0.0"},
            {"CROWDGPT_WEB_AUTH": "token"},
        ]
        for extra in cases:
            with self.subTest(**extra):
                _, err = self.run_sh(["up", "-d"], {"CROWDGPT_WEB": "1", **extra})
                self.assertIn("Web UI: http://localhost:8765", err)
                self.assertIn("token: see logs", err)

    def test_no_token_hint_when_auth_is_none(self):
        _, err = self.run_sh(["up", "-d"], {
            "CROWDGPT_WEB": "1", "CROWDGPT_WEB_HOST": "0.0.0.0", "CROWDGPT_WEB_AUTH": "none"})
        self.assertIn("Web UI:", err)
        self.assertNotIn("token", err)

    def test_silent_when_web_off_not_detached_or_failed(self):
        cases = [
            (["up", "-d"], {}, 0),
            (["up"], {"CROWDGPT_WEB": "1"}, 0),
            (["logs", "-f"], {"CROWDGPT_WEB": "1"}, 0),
        ]
        for args, extra, rc in cases:
            with self.subTest(args=args, env=extra):
                code, err = self.run_sh(args, extra, rc)
                self.assertEqual(code, 0)
                self.assertNotIn("Web UI", err)

    def test_compose_failure_keeps_its_exit_code(self):
        code, err = self.run_sh(["up", "-d"], {"CROWDGPT_WEB": "1"}, compose_rc=3)
        self.assertEqual(code, 3)
        self.assertNotIn("Web UI", err)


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
            "CROWDGPT_WEB_AUTOSTART": "${CROWDGPT_WEB_AUTOSTART:-1}",
        }
        for key, value in expected.items():
            self.assertEqual(env.get(key), value, key)

    def test_healthcheck_probes_healthz_only_when_web_is_on(self):
        test = self.service["healthcheck"]["test"]
        cmd = test[-1] if isinstance(test, list) else test
        self.assertIn('[ "$$CROWDGPT_WEB" != "1" ] ||', cmd)
        self.assertIn("curl -fsS", cmd)

    def probe_url(self, env):
        """Run the healthcheck in sh with a fake curl; return the URL it probes, or None."""
        test = self.service["healthcheck"]["test"]
        cmd = (test[-1] if isinstance(test, list) else test).replace("$$", "$")
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp, "curl")
            fake.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            full_env = {"PATH": f"{tmp}:/usr/bin:/bin", "CROWDGPT_WEB": "1",
                        "CROWDGPT_WEB_PORT": "8765", **env}
            out = subprocess.run(["sh", "-c", cmd], env=full_env, capture_output=True,
                                 text=True, timeout=10, check=True).stdout.split()
        return next((a for a in out if a.startswith("http")), None)

    def test_healthcheck_probes_the_bind_address(self):
        cases = {
            None: "http://127.0.0.1:8765/healthz",
            "127.0.0.1": "http://127.0.0.1:8765/healthz",
            "0.0.0.0": "http://127.0.0.1:8765/healthz",
            "::": "http://127.0.0.1:8765/healthz",
            "192.168.1.20": "http://192.168.1.20:8765/healthz",
            "fd00::20": "http://[fd00::20]:8765/healthz",
        }
        for host, url in cases.items():
            with self.subTest(host=host):
                env = {} if host is None else {"CROWDGPT_WEB_HOST": host}
                self.assertEqual(self.probe_url(env), url)

    def test_healthcheck_skips_probe_when_web_is_off(self):
        self.assertIsNone(self.probe_url({"CROWDGPT_WEB": "0"}))


    def test_web_variables_are_documented(self):
        keys = [k for k in self.service["environment"] if k.startswith("CROWDGPT_WEB")]
        self.assertTrue(keys)
        for doc in DOCS:
            text = doc.read_text(encoding="utf-8")
            for key in keys:
                with self.subTest(doc=doc.name, key=key):
                    self.assertTrue(re.search(rf"\b{key}\b", text), f"{key} missing from {doc.name}")


if __name__ == "__main__":
    unittest.main()
