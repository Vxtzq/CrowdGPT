"""A release whose package does not import is fixed by the next release.

client.py imports the package after checking it. When that import raises, the files are the signed release's own and
a repair by hand would only put the same files back, so `_fix_broken_package` looks for a strictly newer signed release
and installs its client.py and client.html (with the handoff for the package), then restarts. In every other case the
original exception is raised, untouched. A development build is never fetched or changed.

Standard library only, no network: the signed release is a fake behind `_fetch_remote_version`.
"""
import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import types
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
        (self.home / "client.py").write_text("old", encoding="utf-8"); (self.home / "client.html").write_text("old html", encoding="utf-8")
        sha = lambda t: hashlib.sha256(t.encode()).hexdigest()
        keep_release(client, self.home, client.CLIENT_VERSION, PINS, hash_py=sha("old"), hash_html=sha("old html"))   # an install of this release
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
        self.error = ImportError("cannot import name 'x' from 'crowdgpt.client.core.config'", name="crowdgpt.client.core.config")

    def fix(self):
        client._fix_broken_package(self.error)

    def reset(self):
        """Put the install back as it was before a fix was applied."""
        (self.home / "client.py").write_text("old", encoding="utf-8"); (self.home / "client.html").write_text("old html", encoding="utf-8")
        (self.home / client.PENDING_FILE).unlink(missing_ok=True); (self.home / (client.PENDING_FILE + ".sig")).unlink(missing_ok=True)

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

    def test_an_invalid_signature_says_why_no_fix_was_applied(self):
        refusal = "the signature of the release manifest does not verify with the keys in client.py"
        with mock.patch.object(client, "_fetch_remote_version",
                               lambda: client._Release((None, None, None), refusal=refusal)):
            self.fix()
        self.untouched(); client._restart_self.assert_not_called()
        self.assertIn("could not be read", self.said[-1])
        self.assertIn(refusal, self.said[-1])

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

    def test_an_edited_client_py_or_client_html_is_a_development_build_too(self):
        for name in ("client.py", "client.html"):
            with self.subTest(name=name):
                original = (self.home / name).read_text(encoding="utf-8")
                (self.home / name).write_text(original + "# edited\n", encoding="utf-8")
                self.fix()
                self.assertEqual(self.asked, []); client._restart_self.assert_not_called()
                (self.home / name).write_text(original, encoding="utf-8")

    def _raised_in(self, path, code="raise ImportError('x')"):
        try: exec(compile(code, str(path), "exec"), {})
        except Exception as e: return e

    def test_only_a_fault_of_the_package_is_looked_into(self):
        """torch, pywebview and other libraries failing is the machine's fault: a newer release does not change it."""
        elsewhere = self._raised_in(Path(tempfile.gettempdir()) / "site-packages" / "torch" / "__init__.py")
        for error in (elsewhere, ImportError("libcudart.so.12: cannot open shared object file", name="libcudart.so.12"),
                      ModuleNotFoundError("No module named 'webview'", name="webview")):
            with self.subTest(error=str(error)):
                client._fix_broken_package(error)
                self.assertEqual(self.asked, []); client._restart_self.assert_not_called(); self.assertEqual(self.said, [])

    def test_the_faults_of_the_package_are_looked_into(self):
        inside = self.home / "crowdgpt" / "client" / "core" / "a.py"
        syntax = SyntaxError("invalid syntax", (str(inside), 1, 1, "x ("))
        for error in (self._raised_in(inside), ModuleNotFoundError("No module named 'crowdgpt.client.gone'", name="crowdgpt.client.gone"), syntax):
            with self.subTest(error=repr(error)), self.assertRaises(Restarted):
                self.asked.clear(); client._fix_broken_package(error)
            self.assertEqual(self.asked, ["manifest", "download"])
            self.reset()

    def test_a_library_that_a_package_module_cannot_import_is_the_machines_fault(self):
        inside = self.home / "crowdgpt" / "client" / "core" / "a.py"
        error = self._raised_in(inside, "import somelib_that_is_not_installed")
        self.assertIsInstance(error, ModuleNotFoundError)
        self.assertEqual(Path(error.__traceback__.tb_next.tb_frame.f_code.co_filename), inside)     # the last frame IS the package's
        client._fix_broken_package(error)
        self.assertEqual(self.asked, []); client._restart_self.assert_not_called()
        self.assertFalse(client._fault_in_package(error, self.home))

    def test_import_torch_failing_in_client_py_itself_is_the_machines_fault(self):
        for code in ("import torch_that_does_not_load", "raise OSError('libcudart.so: cannot open shared object file')"):
            with self.subTest(code=code):
                error = self._raised_in(self.home / "client.py", code)
                client._fix_broken_package(error)
                self.assertEqual(self.asked, []); client._restart_self.assert_not_called()

    def test_a_library_raising_when_package_code_calls_it_is_looked_into(self):
        outside = Path(tempfile.gettempdir()) / "site-packages" / "fakelib.py"
        namespace = {}
        exec(compile("def __getattr__(name):\n    raise AttributeError(f'module fakelib has no attribute {name}')\n", str(outside), "exec"), namespace)
        fake = types.ModuleType("fakelib"); fake.__getattr__ = namespace["__getattr__"]
        inside = self.home / "crowdgpt" / "client" / "core" / "a.py"
        with mock.patch.dict(sys.modules, {"fakelib": fake}):
            errors = {"a missing attribute": self._raised_in(inside, "import fakelib\nfakelib.missing_attr"),
                      "a bad regular expression": self._raised_in(inside, "import re\nre.compile('(')")}
        self.assertIsInstance(errors["a missing attribute"], AttributeError)
        self.assertNotEqual(Path(errors["a missing attribute"].__traceback__.tb_next.tb_next.tb_frame.f_code.co_filename), inside)  # last frame: the library
        for what, error in errors.items():
            with self.subTest(what=what), self.assertRaises(Restarted):
                self.asked.clear(); client._fix_broken_package(error)
            self.reset()

    def test_an_error_with_no_package_frame_is_not_looked_into(self):
        self.assertFalse(client._fault_in_package(self._raised_in(self.home / "client.py", "re = __import__('re'); re.compile('(')"), self.home))
        self.assertFalse(client._fault_in_package(RuntimeError("no traceback"), self.home))

    def test_an_added_file_makes_it_a_development_build_too(self):
        (self.home / "crowdgpt/client/core/c.py").write_bytes(b"C = 3\n")
        self.fix(); self.assertEqual(self.asked, [])

    def test_an_install_with_no_manifest_is_left_alone(self):
        (self.home / client.RELEASE_FILE).unlink()
        self.fix(); self.assertEqual(self.asked, [])

    def test_updates_turned_off_by_the_launcher_are_respected(self):
        for env, argv in (({"CROWDGPT_NO_UPDATE": "1"}, ["client.py"]), ({"CROWDGPT_NO_UPDATE": "true"}, ["client.py"]),
                          ({"CROWDGPT_NO_UPDATE": "On"}, ["client.py"]), ({}, ["client.py", "--no-update"])):
            with self.subTest(env=env, argv=argv), mock.patch.dict(client.os.environ, env), mock.patch.object(client.sys, "argv", argv):
                self.asked.clear(); self.fix()
                self.assertEqual(self.asked, []); self.assertIn("updates are turned off", self.said[-1])

    def test_rocm_autoupdate_0_turns_updates_off_on_rocm_only(self):
        with mock.patch.dict(client.os.environ, {"CROWDGPT_ROCM_AUTOUPDATE": "0"}):
            with mock.patch.object(client, "_torch_is_rocm", return_value=True):
                self.fix(); self.assertEqual(self.asked, []); self.assertIn("updates are turned off", self.said[-1])
            with mock.patch.object(client, "_torch_is_rocm", return_value=False), self.assertRaises(Restarted):
                self.fix()
        self.reset()
        with mock.patch.dict(client.os.environ, {"CROWDGPT_ROCM_AUTOUPDATE": "1"}), \
             mock.patch.object(client, "_torch_is_rocm", return_value=True), self.assertRaises(Restarted):
            self.fix()

    def test_rocm_torch_is_found_from_version_py_without_importing_torch(self):
        torch_dir = self.home / "fake-torch"; torch_dir.mkdir()
        spec = types.SimpleNamespace(submodule_search_locations=[str(torch_dir)])
        for text, rocm in (("hip: Optional[str] = '6.2.41133'\n", True), ("hip = '6.1'\n", True),
                           ("hip: Optional[str] = None\n", False), ("cuda = '12.4'\nhip = None\n", False)):
            with self.subTest(text=text), mock.patch("importlib.util.find_spec", return_value=spec):
                (torch_dir / "version.py").write_text(text, encoding="utf-8")
                self.assertIs(client._torch_is_rocm(), rocm)
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(client._torch_is_rocm())

    def test_an_off_policy_stops_the_fix_and_ask_does_not(self):
        policy = self.home / "checkpoints" / "update_policy.json"
        policy.parent.mkdir(parents=True, exist_ok=True)
        for mode, fixed in (("off", False), ("never", False), ("ask", True), ("auto", True), ("", True)):
            with self.subTest(file=mode):
                policy.write_text('{"mode": "%s"}' % mode); self.asked.clear()
                if fixed:
                    with self.assertRaises(Restarted): self.fix()
                    self.reset()
                else:
                    self.fix(); self.assertEqual(self.asked, []); self.assertIn("updates are turned off", self.said[-1])
        policy.write_text("not json"); self.asked.clear()
        with self.assertRaises(Restarted): self.fix()                       # unreadable: not an "off"
        self.reset()

    def test_the_environment_policy_wins_over_the_saved_choice(self):
        policy = self.home / "checkpoints" / "update_policy.json"
        policy.parent.mkdir(parents=True, exist_ok=True); policy.write_text('{"mode": "auto"}')
        with mock.patch.dict(client.os.environ, {"CROWDGPT_UPDATE_POLICY": "off"}):
            self.fix(); self.assertEqual(self.asked, [])
        policy.write_text('{"mode": "off"}')
        with mock.patch.dict(client.os.environ, {"CROWDGPT_UPDATE_POLICY": "auto"}), self.assertRaises(Restarted):
            self.fix()


class AtImport(unittest.TestCase):
    """The imports of client.py itself, run as a copy whose package has a module that does not import."""

    def _load(self, broken, *, as_main=True, release=None, remote=None):
        """Run a copy of client.py with `broken` as the text of crowdgpt/client/core/config.py.

        release: the copy is an install of a signed release (client.py, client.html and every package file, the broken
        module included, pinned by a manifest signed with the test key); None leaves the checkout's own manifest, which
        the copy does not match, so it is a development build.
        remote: what the fake network serves as the signed release: a version, or None for no network.
        Returns (what the exec raised or None, the requests stub, the folder, the execv mock)."""
        import io, logging, os
        from support import release_signing as rs
        from support.client_files import copy_client, REPO
        tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-broken-load-")); self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        copy_client(tmp)
        shutil.copy(REPO / "client.html", tmp / "client.html")
        (tmp / "crowdgpt/client/core/config.py").write_text(broken, encoding="utf-8")
        text = (tmp / "client.py").read_text(encoding="utf-8")
        text = re.sub(r"UPDATE_PUBKEYS = \[.*?\]", f'UPDATE_PUBKEYS = ["{rs.PUBLIC_KEY}"]', text, count=1, flags=re.S)
        (tmp / "client.py").write_text(text, encoding="utf-8")
        version = re.search(r'CLIENT_VERSION = "([^"]+)"', text).group(1)
        if release:
            names = {n for n in ((tmp / "crowdgpt").rglob("*")) if n.is_file() and "__pycache__" not in n.parts and n.suffix != ".pyc"}
            pins = {n.relative_to(tmp).as_posix(): hashlib.sha256(n.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    for n in names if n.name not in ("release.txt", "release.txt.sig")}
            m = rs.manifest_bytes(None, version, pins, hashlib.sha256(text.encode()).hexdigest(),
                                  hashlib.sha256((tmp / "client.html").read_bytes()).hexdigest())
            (tmp / "crowdgpt" / "release.txt").write_bytes(m)
            (tmp / "crowdgpt" / "release.txt.sig").write_text(rs.sign(rs.SEED, m) + "\n", encoding="ascii")
        served = {}
        if remote:
            new_code = f'CLIENT_VERSION = "{remote}"\nprint("fixed")\n'; new_html = HTML
            nm = rs.manifest_bytes(None, remote, {}, hashlib.sha256(new_code.encode()).hexdigest(), hashlib.sha256(new_html.encode()).hexdigest())
            served = {"docs/version.txt": nm, "docs/version.txt.sig": rs.sign(rs.SEED, nm).encode(), "client.py": new_code.encode(), "client.html": new_html.encode()}
        seen = {}
        real_install = tcr._install_stubs
        def install():
            real_install(); req = seen["requests"] = sys.modules["requests"]
            def get(url, timeout=None):
                if remote is None: raise OSError("no network")
                body = next((v for k, v in served.items() if url.endswith("/" + k)), None)
                if body is None: raise OSError(f"not served: {url}")
                return types.SimpleNamespace(content=body, text=body.decode(), raise_for_status=lambda: None)
            req.get = get
        spec = importlib.util.spec_from_file_location("__main__" if as_main else "crowdgpt_client_broken", tmp / "client.py")
        mod = importlib.util.module_from_spec(spec)
        saved_stdio, root = (sys.stdout, sys.stderr), logging.getLogger()
        saved_handlers, saved_level, cwd = list(root.handlers), root.level, os.getcwd()
        saved = {n: sys.modules.get(n) for n in tcr._STUBBED}
        # client.py rewraps stdout and stderr around their buffers: give it throwaway ones, as the loader does
        sys.stdout, sys.stderr = [io.TextIOWrapper(tcr._NeverClosedBytesIO(), encoding="utf-8") for _ in range(2)]
        error = None
        try:
            with mock.patch.object(tcr, "_install_stubs", install):
                tcr._install_stubs()
                os.chdir(tmp)   # not registered in sys.modules: a copy named __main__ must not replace the real one
                # `_restart_self` replaces the process with os.execv, except on Windows: there it starts the new process
                # (a Popen with creationflags 0x8) and ends the old one with os._exit. Both end in `restart`, which raises.
                restart = mock.Mock(side_effect=Restarted); real_popen = subprocess.Popen
                def popen(*a, **kw): return restart(*a, **kw) if kw.get("creationflags") == 0x00000008 else real_popen(*a, **kw)
                with tcr.private_package(), mock.patch.dict(os.environ), mock.patch.object(sys, "argv", ["client.py"]), \
                     mock.patch.object(os, "execv", restart) as execv, \
                     mock.patch.object(subprocess, "Popen", popen if os.name == "nt" else real_popen):
                    os.environ.pop("CROWDGPT_NO_UPDATE", None); os.environ.pop("CROWDGPT_UPDATE_POLICY", None)
                    try: spec.loader.exec_module(mod)
                    except BaseException as e: error = e
        finally:
            os.chdir(cwd)
            sys.stdout, sys.stderr = saved_stdio
            root.handlers[:] = saved_handlers; root.setLevel(saved_level)
            for n, m in saved.items():
                if m is None: sys.modules.pop(n, None)
                else: sys.modules[n] = m
        return error, seen["requests"], tmp, execv

    def test_a_syntax_error_in_a_development_build_is_raised_with_no_network_call(self):
        error, requests, _tmp, execv = self._load("this is not python (\n", remote="999.0")
        self.assertIsInstance(error, SyntaxError)
        execv.assert_not_called()

    def test_a_release_with_a_broken_module_moves_to_the_newer_release(self):
        error, _requests, tmp, execv = self._load("raise ImportError('missing on this platform')\n", release=True, remote="999.0")
        self.assertIsInstance(error, Restarted)                              # the restart was reached, not the ImportError
        execv.assert_called_once()
        self.assertIn('CLIENT_VERSION = "999.0"', (tmp / "client.py").read_text(encoding="utf-8"))
        self.assertTrue((tmp / "crowdgpt" / "release-pending.txt").is_file())     # the handoff for the new client.py

    def test_the_original_error_comes_back_when_no_newer_release_exists(self):
        for remote in (None, "4.0", "same"):
            with self.subTest(remote=remote):
                if remote == "same": remote = re.search(r'CLIENT_VERSION = "([^"]+)"', (Path(__file__).resolve().parents[2] / "client.py").read_text(encoding="utf-8")).group(1)
                error, _r, tmp, execv = self._load("raise ImportError('missing on this platform')\n", release=True, remote=remote)
                self.assertIsInstance(error, ImportError); self.assertEqual(str(error), "missing on this platform")
                tb = error.__traceback__
                while tb.tb_next: tb = tb.tb_next
                self.assertEqual(Path(tb.tb_frame.f_code.co_filename).name, "config.py")       # the traceback is the original one
                execv.assert_not_called()
                self.assertNotIn('print("fixed")', (tmp / "client.py").read_text(encoding="utf-8"))

    def test_a_script_that_loads_client_py_as_a_library_is_left_alone(self):
        error, _r, tmp, execv = self._load("raise ImportError('missing on this platform')\n", release=True, remote="999.0", as_main=False)
        self.assertIsInstance(error, ImportError)
        execv.assert_not_called(); self.assertFalse((tmp / "crowdgpt" / "release-pending.txt").exists())

    def test_the_handler_only_catches_exceptions_and_raises_the_original(self):
        src = (Path(__file__).resolve().parents[2] / "client.py").read_text(encoding="utf-8")
        tail = src[src.index("_launcher.bind(globals())"):]
        self.assertIn("except Exception as _import_error:\n    # ", tail)
        handler = tail[tail.index("except Exception as _import_error:"):]
        self.assertIn("_fix_broken_package(_import_error)", handler)
        self.assertIn("    raise\n", handler)


if __name__ == "__main__":
    unittest.main()
