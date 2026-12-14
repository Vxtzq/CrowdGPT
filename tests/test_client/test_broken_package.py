"""A release whose package does not import is fixed by the next release.

client.py imports the package after checking it. When that import raises, the files are the signed release's own and
a repair by hand would only put the same files back, so `_fix_broken_package` looks for a strictly newer signed release
and installs its client.py and client.html (with the handoff for the package), then restarts. In every other case the
original exception is raised, untouched. A development build is never fetched or changed.

Standard library only, no network: the signed release is a fake behind `_fetch_remote_version`.
"""
import hashlib
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr  # noqa: E402
from support.release_signing import PUBLIC_KEY, keep_release, signed_release  # noqa: E402

client = tcr.client
NEW_CODE = 'CLIENT_VERSION = "999.0"\nprint("hi")\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
FILES = {"crowdgpt/client/core/a.py": b"A = 1\n", "crowdgpt/client/core/b.py": b"B = 2\n"}
PINS = {n: hashlib.sha256(b).hexdigest() for n, b in FILES.items()}


class Restarted(BaseException):
    """What `_restart_self` does: the process is replaced and nothing after it runs."""


class BrokenPackage(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-broken-")); self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        for name, data in FILES.items():
            (self.home / name).parent.mkdir(parents=True, exist_ok=True); (self.home / name).write_bytes(data)
        (self.home / "client.py").write_text("old", encoding="utf-8"); (self.home / "client.html").write_text("old", encoding="utf-8")
        keep_release(client, self.home, client.CLIENT_VERSION, PINS)          # an install of this release
        self.said, self.asked = [], []
        self.remote = "999.0"
        saved = (dict(client._REMOTE_EXTRA), list(client._REMOTE_ROOTS), list(client._REMOTE_MANIFEST))
        def restore():
            client._REMOTE_EXTRA.clear(); client._REMOTE_EXTRA.update(saved[0]); client._REMOTE_ROOTS[:] = saved[1]; client._REMOTE_MANIFEST[:] = saved[2]
        self.addCleanup(restore)

        def fetch():
            self.asked.append("manifest")
            if self.remote is None: return (None, None, None)
            return signed_release(client, self.remote, PINS)
        for p in (mock.patch.object(client, "__file__", str(self.home / "client.py")),
                  mock.patch.object(client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
                  mock.patch.object(client, "_fetch_remote_version", fetch),
                  mock.patch.object(client, "_download_new_client", lambda *_a: self.asked.append("download") or (NEW_CODE, HTML)),
                  mock.patch.object(client, "_update_say", self.said.append),
                  mock.patch.object(client, "_restart_self", side_effect=Restarted) ,
                  mock.patch.dict(client.os.environ, {k: v for k, v in client.os.environ.items() if k != "CROWDGPT_NO_UPDATE"}, clear=True),
                  mock.patch.object(client.sys, "argv", ["client.py"])):
            p.start(); self.addCleanup(p.stop)
        self.error = ImportError("cannot import name 'x' from 'crowdgpt.client.core.config'")

    def fix(self):
        client._fix_broken_package(self.error)

    def untouched(self):
        self.assertEqual((self.home / "client.py").read_text(encoding="utf-8"), "old")
        self.assertFalse((self.home / client.PENDING_FILE).exists())

    def test_a_newer_release_is_installed_with_its_handoff_and_the_client_restarts(self):
        with self.assertRaises(Restarted): self.fix()
        self.assertEqual((self.home / "client.py").read_text(encoding="utf-8"), NEW_CODE)
        self.assertEqual((self.home / client.PENDING_FILE).read_bytes(), client._REMOTE_MANIFEST[0])
        self.assertTrue((self.home / (client.PENDING_FILE + ".sig")).exists())
        client._restart_self.assert_called_once_with(False)
        self.assertIn("restarting as 999.0", self.said[-1])

    def test_the_same_version_is_not_a_fix(self):
        self.remote = client.CLIENT_VERSION
        self.fix()                                          # returns: the caller raises the original error
        self.untouched(); self.assertNotIn("download", self.asked); client._restart_self.assert_not_called()
        self.assertIn("not newer", self.said[-1])

    def test_it_cannot_loop(self):
        """The client that was restarted into is the newer one: the same signed release is no longer newer for it."""
        with mock.patch.object(client, "CLIENT_VERSION", "999.0"):
            self.fix()
        client._restart_self.assert_not_called(); self.untouched()

    def test_an_older_release_is_not_a_fix(self):
        self.remote = "0.1"
        self.fix(); self.untouched(); client._restart_self.assert_not_called()

    def test_offline_or_an_invalid_signature_leaves_the_error(self):
        self.remote = None                                  # no network, or a manifest that does not verify
        self.fix(); self.untouched(); self.assertEqual(self.asked, ["manifest"]); client._restart_self.assert_not_called()
        self.assertIn("could not be read", self.said[-1])

    def test_a_release_that_cannot_be_downloaded_or_applied_leaves_the_error(self):
        with mock.patch.object(client, "_download_new_client", return_value=None):
            self.fix()
        self.untouched(); client._restart_self.assert_not_called(); self.assertIn("no fix was applied", self.said[-1])
        with mock.patch.object(client, "_apply_update", return_value=False):
            self.fix()
        self.untouched(); client._restart_self.assert_not_called()

    def test_a_failure_while_looking_never_replaces_the_error(self):
        with mock.patch.object(client, "_fetch_remote_version", side_effect=RuntimeError("boom")):
            self.fix()
        client._restart_self.assert_not_called(); self.assertIn("failed too", self.said[-1])

    def test_a_development_build_is_left_alone_without_any_network_call(self):
        (self.home / "crowdgpt/client/core/a.py").write_bytes(b"A = 'edited'\n")
        self.fix()
        self.assertEqual(self.asked, []); client._restart_self.assert_not_called(); self.assertEqual(self.said, [])
        self.assertEqual((self.home / "client.py").read_text(encoding="utf-8"), "old")

    def test_an_added_file_makes_it_a_development_build_too(self):
        (self.home / "crowdgpt/client/core/c.py").write_bytes(b"C = 3\n")
        self.fix(); self.assertEqual(self.asked, [])

    def test_an_install_with_no_manifest_is_left_alone(self):
        (self.home / client.RELEASE_FILE).unlink()
        self.fix(); self.assertEqual(self.asked, [])

    def test_updates_turned_off_by_the_launcher_are_respected(self):
        for env, argv in (({"CROWDGPT_NO_UPDATE": "1"}, ["client.py"]), ({}, ["client.py", "--no-update"])):
            with self.subTest(env=env, argv=argv), mock.patch.dict(client.os.environ, env), mock.patch.object(client.sys, "argv", argv):
                self.asked.clear(); self.fix()
                self.assertEqual(self.asked, []); self.assertIn("updates are turned off", self.said[-1])

    def test_the_update_policy_does_not_stop_the_fix(self):
        # "ask" and "off" live in the package that cannot be imported; the fix reads neither (CD-046 reasons the same way)
        policy = self.home / "checkpoints" / "update_policy.json"
        policy.parent.mkdir(parents=True, exist_ok=True); policy.write_text('{"mode": "off"}')
        with self.assertRaises(Restarted): self.fix()


class AtImport(unittest.TestCase):
    """The imports of client.py itself, with a package that does not import."""

    def _load(self, break_with):
        """Run a copy of client.py whose package has a broken module; returns (exception raised, fix calls)."""
        tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-broken-load-")); self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        from support.client_files import copy_client
        copy_client(tmp)
        (tmp / "crowdgpt/client/core/config.py").write_text(break_with, encoding="utf-8")
        seen = {}
        real_install = tcr._install_stubs
        def install():
            real_install(); seen["requests"] = sys.modules["requests"]
        import io, logging
        saved_stdio, root = (sys.stdout, sys.stderr), logging.getLogger()
        saved_handlers, saved_level = list(root.handlers), root.level
        # client.py rewraps stdout and stderr around their buffers: give it throwaway ones, as the loader does
        sys.stdout, sys.stderr = [io.TextIOWrapper(tcr._NeverClosedBytesIO(), encoding="utf-8") for _ in range(2)]
        self.addCleanup(lambda: (setattr(sys, "stdout", saved_stdio[0]), setattr(sys, "stderr", saved_stdio[1]),
                                 root.handlers.__setitem__(slice(None), saved_handlers), root.setLevel(saved_level)))
        spec = importlib.util.spec_from_file_location("crowdgpt_client_broken", tmp / "client.py")
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.object(tcr, "_install_stubs", install):
            saved = {n: sys.modules.get(n) for n in tcr._STUBBED}
            tcr._install_stubs()
            try:
                sys.modules[spec.name] = mod
                import os
                cwd = os.getcwd(); os.chdir(tmp)
                try:
                    with tcr.private_package(), mock.patch.dict(os.environ), mock.patch.object(sys, "argv", ["client.py"]):
                        try: spec.loader.exec_module(mod)
                        except BaseException as e: return e, seen["requests"]
                finally: os.chdir(cwd)
            finally:
                sys.modules.pop(spec.name, None)
                for n, m in saved.items():
                    if m is None: sys.modules.pop(n, None)
                    else: sys.modules[n] = m
        return None, seen["requests"]

    def test_a_syntax_error_in_a_development_build_is_raised_with_no_network_call(self):
        error, requests = self._load("this is not python (\n")
        self.assertIsInstance(error, SyntaxError)
        requests.get.assert_not_called()

    def test_an_import_error_is_raised_as_it_was(self):
        error, requests = self._load("raise ImportError('missing on this platform')\n")
        self.assertIsInstance(error, ImportError); self.assertEqual(str(error), "missing on this platform")
        self.assertIsNotNone(error.__traceback__)

    def test_the_handler_only_catches_exceptions_and_raises_the_original(self):
        src = (Path(__file__).resolve().parents[2] / "client.py").read_text(encoding="utf-8")
        tail = src[src.index("_launcher.bind(globals())"):]
        self.assertIn("except Exception as _import_error:\n    # ", tail)
        handler = tail[tail.index("except Exception as _import_error:"):]
        self.assertIn("_fix_broken_package(_import_error)", handler)
        self.assertIn("    raise\n", handler)


if __name__ == "__main__":
    unittest.main()
