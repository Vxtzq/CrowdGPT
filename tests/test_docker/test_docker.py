"""Docker wiring for the web UI: entrypoint flags and compose settings."""
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = ROOT / "docker" / "docker-entrypoint.sh"
INSTALL_DEPS = ROOT / "docker" / "install-deps.sh"
COMPOSE = ROOT / "docker" / "docker-compose.yml"
RUN_SH = ROOT / "docker" / "run.sh"
DOCS = (ROOT / "DOCKER.md", ROOT / ".env.example")

try:
    import yaml
except ImportError:
    yaml = None


PACKAGE = "crowdgpt"   # holds client.py's code: copied with it, never linked
VERSION_FILE = f"{PACKAGE}/client/__init__.py"


def _fake_app(root, version, files=("client.py", "client.html", "requirements.txt", "docs")):
    """An image /app with a client at `version`; returns its path."""
    app = Path(root, "app")
    app.mkdir()
    for name in files:
        if name == "docs":
            Path(app, name).mkdir()
        elif name == "client.py":
            Path(app, name).write_text(f'CLIENT_VERSION = "{version}"\n')
        else:
            Path(app, name).write_text(f"{name} {version}\n")
    Path(app, PACKAGE, "client").mkdir(parents=True)
    Path(app, VERSION_FILE).write_text(f'__version__ = "{version}"\n')
    return app


class EntrypointRun:
    """Runs the entrypoint as non-root against a fake /app and /data and a fake python."""

    def run_entrypoint(self, extra_env, version="4.15", setup=None):
        """Return (python args, python's cwd, CROWDGPT_ROCM_AUTOUPDATE as python saw it, app, data).

        `setup(app, data)` can prepare both directories before the entrypoint runs."""
        if os.getuid() == 0:
            self.skipTest("the root branch re-execs through gosu")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        app = _fake_app(tmp, version)
        data = Path(tmp, "data")
        (data / "checkpoints").mkdir(parents=True)
        if setup:
            setup(app, data)
        bindir = Path(tmp, "bin")
        bindir.mkdir()
        fake = bindir / "python"
        fake.write_text('#!/bin/sh\necho "CWD=$(pwd)"\n'
                        'echo "ROCM=${CROWDGPT_ROCM_AUTOUPDATE-unset}"\n'
                        'for a in "$@"; do echo "$a"; done\n')
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        env = {
            "PATH": f"{bindir}:/usr/bin:/bin",
            "CROWDGPT_DATA_DIR": str(data),
            "CROWDGPT_APP_DIR": str(app),
            **extra_env,
        }
        out = subprocess.run(["bash", str(ENTRYPOINT)], env=env, capture_output=True,
                             text=True, timeout=30, check=True)
        lines = out.stdout.split()
        cwd = Path(lines[0].removeprefix("CWD="))
        rocm = lines[1].removeprefix("ROCM=")
        return lines[2:], cwd, rocm, app, data


@unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "runs the Linux container's bash scripts")
class EntrypointWebTest(EntrypointRun, unittest.TestCase):
    def test_web_flag_adds_web_and_no_tui(self):
        args = self.run_entrypoint({"CROWDGPT_WEB": "1"})[0]
        self.assertIn("--web", args)
        self.assertIn("--no-tui", args)

    def test_web_off_by_default(self):
        args = self.run_entrypoint({})[0]
        self.assertEqual(args[:2], ["client.py", "--headless"])
        self.assertNotIn("--web", args)
        self.assertNotIn("--no-tui", args)


@unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "runs the Linux container's bash scripts")
class EntrypointSwitchTest(EntrypointRun, unittest.TestCase):
    """The switches take the same words as the client's env_flag and keep their defaults."""
    ON = ("1", "true", "YES", "on", " On ")
    OFF = ("0", "false", "NO", "off")
    # variable, the flag it adds, on by default
    SWITCHES = (
        ("CROWDGPT_WEB", "--web", False),
        ("CROWDGPT_DEBUG", "--debug", False),
        ("CROWDGPT_NO_TUI", "--no-tui", False),
        ("CROWDGPT_ANON", "--anon", True),
        ("CROWDGPT_NO_TOKENIZER", "--no-tokenizer", True),
    )

    def test_defaults(self):
        args = self.run_entrypoint({})[0]
        for var, flag, default in self.SWITCHES:
            with self.subTest(var=var):
                self.assertEqual(flag in args, default)

    def test_empty_value_keeps_the_default(self):
        for var, flag, default in self.SWITCHES:
            with self.subTest(var=var):
                self.assertEqual(flag in self.run_entrypoint({var: ""})[0], default)

    def test_on_words(self):
        for var, flag, _ in self.SWITCHES:
            for value in self.ON:
                with self.subTest(var=var, value=value):
                    self.assertIn(flag, self.run_entrypoint({var: value})[0])

    def test_off_words(self):
        for var, flag, _ in self.SWITCHES:
            for value in self.OFF:
                with self.subTest(var=var, value=value):
                    self.assertNotIn(flag, self.run_entrypoint({var: value})[0])

    def test_unknown_value_keeps_the_default(self):
        for var, flag, default in self.SWITCHES:
            with self.subTest(var=var):
                self.assertEqual(flag in self.run_entrypoint({var: "maybe"})[0], default)

    def test_web_on_also_turns_the_tui_off(self):
        args = self.run_entrypoint({"CROWDGPT_WEB": "true"})[0]
        self.assertIn("--web", args)
        self.assertIn("--no-tui", args)

    def test_anon_is_skipped_with_a_user(self):
        args = self.run_entrypoint({"CROWDGPT_ANON": "yes", "CROWDGPT_USER": "someone"})[0]
        self.assertNotIn("--anon", args)


@unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "runs the Linux container's bash scripts")
class EntrypointAutoUpdateTest(EntrypointRun, unittest.TestCase):
    UPDATABLE = ("client.py", "client.html")

    def test_updates_are_on_by_default(self):
        args, _, rocm, _, _ = self.run_entrypoint({})
        self.assertNotIn("--no-update", args)
        self.assertEqual(rocm, "unset")   # deprecated: setting it would make the client warn on every start

    def test_rocm_values_are_left_to_the_client(self):
        """The entrypoint cannot tell the backend; the client reads 0 as CROWDGPT_NO_UPDATE=1 on ROCm only."""
        for value in ("0", "1"):
            with self.subTest(value=value):
                args, cwd, rocm, _, data = self.run_entrypoint({"CROWDGPT_ROCM_AUTOUPDATE": value})
                self.assertNotIn("--no-update", args)
                self.assertEqual(cwd.resolve(), (data / "client").resolve())
                self.assertEqual(rocm, value)

    def test_empty_rocm_variable_from_compose_is_unset(self):
        self.assertEqual(self.run_entrypoint({"CROWDGPT_ROCM_AUTOUPDATE": ""})[2], "unset")

    def test_first_start_installs_the_image_client_in_data(self):
        args, cwd, _, app, data = self.run_entrypoint({})
        client = data / "client"
        self.assertEqual(cwd.resolve(), client.resolve())
        for name in self.UPDATABLE:
            with self.subTest(name=name):
                f = client / name
                self.assertTrue(f.is_file() and not f.is_symlink(), name)
                self.assertEqual(f.read_text(), (app / name).read_text())
        # The package is a real copy: client.py brings it to its own version, and must not write into the image.
        self.assertTrue((client / PACKAGE).is_dir() and not (client / PACKAGE).is_symlink())
        self.assertEqual((client / VERSION_FILE).read_text(), (app / VERSION_FILE).read_text())
        self.assertEqual(os.readlink(client / "requirements.txt"), str(app / "requirements.txt"))
        self.assertEqual(os.readlink(client / "docs"), str(app / "docs"))
        self.assertEqual(os.readlink(client / "checkpoints"), str(data / "checkpoints"))

    def test_a_newer_client_in_data_is_kept(self):
        def setup(app, data):
            (data / "client").mkdir()
            (data / "client" / "client.py").write_text('CLIENT_VERSION = "4.16"\n')
            (data / "client" / "client.html").write_text("updated html\n")
        _, _, _, _, data = self.run_entrypoint({}, version="4.15", setup=setup)
        self.assertIn('"4.16"', (data / "client" / "client.py").read_text())
        self.assertEqual((data / "client" / "client.html").read_text(), "updated html\n")

    def test_a_newer_image_replaces_an_older_client_in_data(self):
        def setup(app, data):
            (data / "client").mkdir()
            (data / "client" / "client.py").write_text('CLIENT_VERSION = "4.9"\n')
            (data / "client" / PACKAGE / "client").mkdir(parents=True)
            (data / "client" / VERSION_FILE).write_text('__version__ = "4.9"\n')
            (data / "client" / PACKAGE / "client" / "removed_since.py").write_text("old module\n")
        _, _, _, app, data = self.run_entrypoint({}, version="4.15", setup=setup)
        for name in self.UPDATABLE:
            with self.subTest(name=name):
                self.assertEqual((data / "client" / name).read_text(), (app / name).read_text())
        self.assertEqual((data / "client" / VERSION_FILE).read_text(), '__version__ = "4.15"\n')
        self.assertFalse((data / "client" / PACKAGE / "client" / "removed_since.py").exists())

    def test_links_from_an_older_image_are_replaced(self):
        def setup(app, data):
            (data / "client").mkdir()
            os.symlink("/nonexistent/crowd_old.py", data / "client" / "crowd_old.py")
            os.symlink("/nonexistent/requirements.txt", data / "client" / "requirements.txt")
        _, _, _, app, data = self.run_entrypoint({}, setup=setup)
        self.assertFalse(os.path.lexists(data / "client" / "crowd_old.py"))
        self.assertEqual(os.readlink(data / "client" / "requirements.txt"), str(app / "requirements.txt"))

    def test_no_update_runs_the_image_client(self):
        args, cwd, _, app, data = self.run_entrypoint({"CROWDGPT_NO_UPDATE": "1"})
        self.assertIn("--no-update", args)
        self.assertEqual(cwd.resolve(), app.resolve())
        self.assertFalse((data / "client").exists())

    def test_no_update_accepts_the_same_words_as_the_client(self):
        for value in ("true", "YES", "on"):
            with self.subTest(value=value):
                args, cwd, _, app, _ = self.run_entrypoint({"CROWDGPT_NO_UPDATE": value})
                self.assertIn("--no-update", args)
                self.assertEqual(cwd.resolve(), app.resolve())
        for value in ("0", "false", "off"):
            with self.subTest(value=value):
                args, _, _, _, _ = self.run_entrypoint({"CROWDGPT_NO_UPDATE": value})
                self.assertNotIn("--no-update", args)

    def test_failed_copy_leaves_existing_client_intact(self):
        if os.getuid() == 0:
            self.skipTest("the root branch re-execs through gosu")
        with tempfile.TemporaryDirectory() as tmp:
            app = _fake_app(tmp, "4.15")
            data = Path(tmp, "data")
            (data / "checkpoints").mkdir(parents=True)
            client = data / "client"
            (client / PACKAGE / "client").mkdir(parents=True)
            (client / "client.py").write_text('CLIENT_VERSION = "4.9"\n')
            (client / "client.html").write_text("html 4.9\n")
            (client / VERSION_FILE).write_text('__version__ = "4.9"\n')

            bindir = Path(tmp, "bin")
            bindir.mkdir()
            real_cp = shutil.which("cp") or "/bin/cp"
            fake_cp = bindir / "cp"
            fake_cp.write_text(
                '#!/bin/sh\n'
                'for a in "$@"; do\n'
                '    case "$a" in */crowdgpt|*/crowdgpt.new) exit 1 ;; esac\n'
                'done\n'
                f'exec {shlex.quote(real_cp)} "$@"\n'
            )
            fake_cp.chmod(fake_cp.stat().st_mode | stat.S_IXUSR)
            env = {
                "PATH": f"{bindir}:/usr/bin:/bin",
                "CROWDGPT_DATA_DIR": str(data),
                "CROWDGPT_APP_DIR": str(app),
            }
            out = subprocess.run(["bash", str(ENTRYPOINT)], env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(out.returncode, 0)
            self.assertTrue((client / "client.html.new").exists(), "first item should have staged before failure")
            self.assertEqual((client / "client.py").read_text(), 'CLIENT_VERSION = "4.9"\n')
            self.assertEqual((client / "client.html").read_text(), "html 4.9\n")
            self.assertEqual((client / VERSION_FILE).read_text(), '__version__ = "4.9"\n')

    def test_replaces_existing_symlink_for_updatable_package(self):
        external_dir = []
        def setup(app, data):
            ext = data / "external_pkg"
            ext.mkdir()
            (ext / "sentinel.txt").write_text("keep\n")
            external_dir.append(ext)
            (data / "client").mkdir()
            (data / "client" / "client.py").write_text('CLIENT_VERSION = "4.9"\n')
            os.symlink(str(ext), data / "client" / PACKAGE)
        _, _, _, app, data = self.run_entrypoint({}, version="4.15", setup=setup)
        pkg = data / "client" / PACKAGE
        self.assertTrue(pkg.is_dir() and not pkg.is_symlink())
        self.assertEqual((data / "client" / VERSION_FILE).read_text(), '__version__ = "4.15"\n')
        self.assertFalse((external_dir[0] / f"{PACKAGE}.new").exists())
        self.assertTrue((external_dir[0] / "sentinel.txt").exists())


@unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "runs the Linux container's bash scripts")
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

    def test_any_on_word_prints_the_url(self):
        for value in ("true", "Yes", "on"):
            with self.subTest(value=value):
                _, err = self.run_sh(["up", "-d"], {"CROWDGPT_WEB": value})
                self.assertIn("Web UI: http://localhost:8765", err)

    def test_custom_port_and_lan_publish_address(self):
        _, err = self.run_sh(["up", "-d"], {
            "CROWDGPT_WEB": "1", "CROWDGPT_WEB_PUBLISH": "192.168.1.5", "CROWDGPT_WEB_PORT": "9000"})
        self.assertIn("Web UI: http://192.168.1.5:9000", err)

    def test_token_hint_when_auth_needs_one(self):
        # The container binds 0.0.0.0, so `auto` asks for a token even when published on loopback.
        cases = [
            {},
            {"CROWDGPT_WEB_PUBLISH": "0.0.0.0"},
            {"CROWDGPT_WEB_AUTH": "auto"},
            {"CROWDGPT_WEB_AUTH": "token"},
        ]
        for extra in cases:
            with self.subTest(**extra):
                _, err = self.run_sh(["up", "-d"], {"CROWDGPT_WEB": "1", **extra})
                self.assertIn("Web UI: http://localhost:8765", err)
                self.assertIn("token: see logs", err)

    def test_no_token_hint_when_auth_is_none(self):
        _, err = self.run_sh(["up", "-d"], {"CROWDGPT_WEB": "1", "CROWDGPT_WEB_AUTH": "none"})
        self.assertIn("Web UI:", err)
        self.assertNotIn("token", err)

    def test_silent_when_web_off_not_detached_or_failed(self):
        cases = [
            (["up", "-d"], {}, 0),
            (["up", "-d"], {"CROWDGPT_WEB": "false"}, 0),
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
            "CROWDGPT_WEB_HOST": "0.0.0.0",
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
        self.assertIn('in 1|true|yes|on) curl -fsS', cmd)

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

    @unittest.skipIf(os.name == "nt" or shutil.which("sh") is None,
                     "runs the container healthcheck in a POSIX shell")
    def test_healthcheck_probes_container_loopback(self):
        self.assertEqual(self.probe_url({}), "http://127.0.0.1:8765/healthz")
        self.assertEqual(self.probe_url({"CROWDGPT_WEB_PORT": "9000"}), "http://127.0.0.1:9000/healthz")

    def test_bridge_networking_publishes_web_port_on_loopback(self):
        self.assertNotIn("network_mode", self.service)
        self.assertNotIn("network", self.service["build"])
        self.assertEqual(self.service["ports"], [
            "${CROWDGPT_WEB_PUBLISH:-127.0.0.1}:${CROWDGPT_WEB_PORT:-8765}:${CROWDGPT_WEB_PORT:-8765}"])

    @unittest.skipIf(os.name == "nt" or shutil.which("sh") is None,
                     "runs the container healthcheck in a POSIX shell")
    def test_healthcheck_skips_probe_when_web_is_off(self):
        for value in ("0", "false", "off", ""):
            with self.subTest(value=value):
                self.assertIsNone(self.probe_url({"CROWDGPT_WEB": value}))

    @unittest.skipIf(os.name == "nt" or shutil.which("sh") is None,
                     "runs the container healthcheck in a POSIX shell")
    def test_healthcheck_probes_for_every_on_word(self):
        for value in ("true", "YES", " on "):
            with self.subTest(value=value):
                self.assertEqual(self.probe_url({"CROWDGPT_WEB": value}), "http://127.0.0.1:8765/healthz")


    def test_updates_are_on_by_default(self):
        self.assertEqual(self.service["environment"]["CROWDGPT_NO_UPDATE"],
                         "${CROWDGPT_NO_UPDATE:-0}")
        # The ROCm overlay uses Compose's !reset tag, which PyYAML cannot load.
        rocm = Path(ROOT, "docker", "docker-compose.rocm.yml").read_text()
        self.assertIn('CROWDGPT_ROCM_AUTOUPDATE: "${CROWDGPT_ROCM_AUTOUPDATE:-}"', rocm)
        prebuilt = yaml.safe_load(Path(ROOT, "docker", "docker-compose.rocm-prebuilt.yml").read_text())
        env = prebuilt["services"]["crowdgpt"]["environment"]
        self.assertEqual(env["CROWDGPT_NO_UPDATE"], "${CROWDGPT_NO_UPDATE:-0}")
        self.assertEqual(env["CROWDGPT_ROCM_AUTOUPDATE"], "${CROWDGPT_ROCM_AUTOUPDATE:-}")

    def test_documented_optimizer_variables_pass_through(self):
        # DOCKER.md tells people to set these in .env, so Compose has to hand them to the client.
        prebuilt = yaml.safe_load(Path(ROOT, "docker", "docker-compose.rocm-prebuilt.yml").read_text())
        for env in (self.service["environment"], prebuilt["services"]["crowdgpt"]["environment"]):
            self.assertEqual(env.get("CROWDGPT_OPTIM_OFFLOAD"), "${CROWDGPT_OPTIM_OFFLOAD:-auto}")
            self.assertEqual(env.get("CROWDGPT_DISABLE_BNB"), "${CROWDGPT_DISABLE_BNB:-}")

    def test_rocm_uses_one_openblas_thread(self):
        # Local builds start from rocm/pytorch, so the ENV in rocm-base.Dockerfile misses them.
        self.assertIn('OPENBLAS_NUM_THREADS: "1"', Path(ROOT, "docker", "docker-compose.rocm.yml").read_text())
        self.assertIn("ENV OPENBLAS_NUM_THREADS=1", Path(ROOT, "docker/rocm-base.Dockerfile").read_text())

    def test_web_variables_are_documented(self):
        keys = [k for k in self.service["environment"] if k.startswith("CROWDGPT_WEB")]
        keys.append("CROWDGPT_WEB_PUBLISH")
        self.assertTrue(keys)
        for doc in DOCS:
            text = doc.read_text(encoding="utf-8")
            for key in keys:
                with self.subTest(doc=doc.name, key=key):
                    self.assertTrue(re.search(rf"\b{key}\b", text), f"{key} missing from {doc.name}")


@unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "runs the Linux container's bash scripts")
class InstallDepsFlaCoreTest(unittest.TestCase):
    def _run_install_deps(self, backend, torch_ver, hip, triton_ver):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "install-deps.sh"
            script.write_text(
                INSTALL_DEPS.read_text(encoding="utf-8").replace(
                    "/tmp/requirements", str(root / "requirements"),
                ),
                encoding="utf-8",
            )
            (root / "requirements.txt").write_text("numpy\n", encoding="utf-8")
            site = root / "site"
            site.mkdir()
            (site / "torch.py").write_text(
                f"import types\n__version__ = {torch_ver!r}\n"
                f"version = types.SimpleNamespace(hip={hip!r}, cuda={None if hip else '12.8'!r})\n",
                encoding="utf-8",
            )
            if triton_ver is not None:
                (site / "triton.py").write_text(f"__version__ = {triton_ver!r}\n", encoding="utf-8")
            else:
                (site / "triton.py").write_text("raise ModuleNotFoundError('triton')\n", encoding="utf-8")
            pip_log = root / "pip.log"
            bindir = root / "bin"
            bindir.mkdir()
            fake_py = bindir / "python"
            fake_py.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then\n'
                f'  printf "%s\\n" "$*" >> {shlex.quote(str(pip_log))}\n'
                "  exit 0\n"
                "fi\n"
                f'exec {shlex.quote(sys.executable)} "$@"\n',
                encoding="utf-8",
            )
            fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)
            env = {
                "PATH": f"{bindir}:/usr/bin:/bin",
                "PYTHONPATH": str(site),
                **{k: os.environ[k] for k in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHOME") if k in os.environ},
            }
            subprocess.run(
                ["bash", str(script), "--backend", backend, "--bitsandbytes", "0"],
                cwd=tmp, env=env, capture_output=True, text=True, timeout=30, check=True,
            )
            return pip_log.read_text(encoding="utf-8").splitlines()

    def test_rocm_torch_29_triton_35_installs_fla_core_052(self):
        lines = self._run_install_deps("rocm", "2.9.1+rocm7.2.3", "7.2.3", "3.5.1+rocm7.2.3")
        self.assertIn("-m pip install fla-core==0.5.2", lines)

    def test_other_rocm_and_cuda_combos_install_fla_core_06x(self):
        cases = (
            ("rocm", "2.9.1+rocm7.2.3", "7.2.3", "3.8.0"),
            ("rocm", "2.9.1+rocm7.2.3", "7.2.3", None),
            ("rocm", "2.10.0+rocm7.2.4", "7.2.4", "3.5.1"),
            ("cuda", "2.9.1+cu128", None, "3.5.1"),
        )
        for backend, torch_ver, hip, triton_ver in cases:
            with self.subTest(backend=backend, torch=torch_ver, triton=triton_ver):
                lines = self._run_install_deps(backend, torch_ver, hip, triton_ver)
                self.assertIn("-m pip install fla-core>=0.6,<0.7", lines)


if __name__ == "__main__":
    unittest.main()
