"""client.py and the crowdgpt.client package.

client.py is the entry point the installer and the updater ship by name; the code lives in the
package next to it. These tests cover what holds the two together:

  - which files make up a release is said by the signed manifest (`file <path>:` lines), never by
    a list in client.py; the manifest's `root:` lines say where they live; the package has no
    version number of its own;
  - a module only imports modules that come before it, so the package has no import cycle;
  - `_ensure_package` fetches the package only to finish an update (the handoff, or no package at
    all), against the signed manifest's hashes; a release starts without the network, and a
    development build (any other state) is never fetched, changed or stopped;
  - the signing tool lists every file under the signed roots.

Code that loads client.py reaches the package's code as `client.<module>.<name>`: client.py imports
every package module under its own name (the old flat names, `client.<name>`, no longer resolve).

Standard library only. client.py is loaded through the stubbed loader in `tests/support/stub_client.py`.
"""

import ast
import hashlib
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr  # noqa: E402
from support.client_files import CLIENT_PACKAGE, REPO, module_source  # noqa: E402
from support.release_signing import PUBLIC_KEY, keep_release, kept_version, release_files, signed_release  # noqa: E402

client = tcr.client  # no tearDownModule here: test_coordinator_rejected owns the loader's temporary folder


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


CONFIG, TRAIN = "crowdgpt/client/core/config.py", "crowdgpt/client/training/trainstep.py"


class LayoutTest(unittest.TestCase):
    def test_client_py_names_no_path_of_the_release(self):
        # The signed manifest is the list and says where the files live: client.py names neither.
        src = (REPO / "client.py").read_text(encoding="utf-8")
        self.assertNotRegex(
            src, r'(?m)^[^#\n]*"crowdgpt/(client/[a-z_/]+\.py|__init__\.py|__main__\.py|client/)"'
        )  # outside comments
        files = release_files(client)
        self.assertIn("crowdgpt/__main__.py", files)
        self.assertIn("crowdgpt/client/training/trainstep.py", files)
        self.assertTrue(all(client._signed_path(f) for f in files))

    def test_a_manifest_may_only_name_plain_paths_and_folder_roots(self):
        roots = "root: crowdgpt/client/\n"
        for path in (
            "../evil.py",
            "crowdgpt/client/../../evil.py",
            "/etc/passwd",
            "crowdgpt/client//x.py",
            "crowdgpt/client/x.py.bak",
            "crowdgpt\\client\\x.py",
            "client.py",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                client._parse_manifest(f"9.9\n{roots}file {path}: {'a' * 64}\n".encode())
        for root in ("../", "/etc/", "client.py", "crowdgpt/./client/", "crowdgpt/__init__.py"):  # a root is a folder
            with self.subTest(root=root), self.assertRaises(ValueError):
                client._parse_manifest(f"9.9\nroot: {root}\n".encode())
        with self.assertRaises(ValueError):  # named twice
            client._parse_manifest(
                f"9.9\n{roots}file crowdgpt/__init__.py: {'a' * 64}\nfile crowdgpt/__init__.py: {'b' * 64}\n".encode()
            )
        m = client._parse_manifest(
            f"9.9\nsha256_clientpy: {'c' * 64}\n{roots}file crowdgpt/client/App.py: {'A' * 64}\n"
            f"file crowdgpt/__init__.py: {'b' * 64}\n".encode()
        )
        self.assertEqual(
            m["files"], {"crowdgpt/client/App.py": "a" * 64, "crowdgpt/__init__.py": "b" * 64}
        )  # case kept
        self.assertEqual(m["roots"], ("crowdgpt/client/",))  # a file needs no root

    def test_every_folder_is_a_package(self):
        for folder in {p.parent for p in CLIENT_PACKAGE.rglob("*.py")}:
            self.assertTrue((folder / "__init__.py").is_file(), folder)

    def test_the_package_has_no_version_number_of_its_own(self):
        # One version number, CLIENT_VERSION in client.py: which release the files on disk are is
        # recorded by the signed manifest kept next to them, never by a number in the package.
        init = (CLIENT_PACKAGE / "__init__.py").read_text(encoding="utf-8")
        self.assertNotRegex(init, r"(?m)^__version__\s*=")
        self.assertIn("launcher.CLIENT_VERSION", init)
        self.assertIn(
            'version = { attr = "client.CLIENT_VERSION" }', (REPO / "pyproject.toml").read_text(encoding="utf-8")
        )

    def test_package_modules_do_not_import_each_other_in_a_circle(self):
        # Top-level imports only: an import inside a function is how a deliberate back-reference is written.
        files = {
            p.relative_to(CLIENT_PACKAGE).with_suffix("").as_posix().replace("/", "."): p
            for p in CLIENT_PACKAGE.rglob("*.py")
            if p.name != "__init__.py"
        }
        imports = {}
        for name, path in files.items():
            found = set()
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("crowdgpt.client")):
                    continue
                base = node.module[len("crowdgpt.client") :].lstrip(".")
                if base in files:
                    found.add(base)  # from crowdgpt.client.core.config import X
                found.update(
                    f"{base}.{a.name}" for a in node.names if f"{base}.{a.name}" in files
                )  # from crowdgpt.client.core import config
            imports[name] = found - {name}
        self.assertGreater(sum(map(len, imports.values())), 100)  # the imports were really read
        done = set()
        while len(done) < len(imports):
            ready = [m for m in imports if m not in done and imports[m] <= done]
            self.assertTrue(
                ready,
                "import cycle among: "
                + ", ".join(f"{m} -> {sorted(imports[m] - done)}" for m in sorted(imports) if m not in done),
            )
            done.update(ready)

    def test_the_signing_tool_lists_every_file_under_the_signed_roots(self):
        # scripts/sign_release.py evaluates client.py's own declarations instead of importing the client.
        import importlib.util

        spec = importlib.util.spec_from_file_location("sign_release_under_test", REPO / "scripts" / "sign_release.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        mod = tool._client_manifest_code((REPO / "client.py").read_text(encoding="utf-8"))
        self.assertEqual(tuple(tool._release_files(mod)), release_files(client))

    def test_client_py_does_not_import_the_package_before_checking_it(self):
        src = module_source("client")
        self.assertLess(src.index("\n_ensure_package()\n"), src.index("from crowdgpt"))


class EnsurePackageTest(unittest.TestCase):
    """`_ensure_package` against a fake install folder and a fake signed release."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-pkg-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.files = {name: (REPO / name).read_text(encoding="utf-8") for name in release_files(client)}
        self.pins = {name: _sha(text) for name, text in self.files.items()}
        self.remote_version = client.CLIENT_VERSION
        self.downloads = []
        saved = (dict(client._REMOTE_EXTRA), list(client._REMOTE_MANIFEST))

        def restore():
            client._REMOTE_EXTRA.clear()
            client._REMOTE_EXTRA.update(saved[0])
            client._REMOTE_MANIFEST[:] = saved[1]

        self.addCleanup(restore)

        def fetch():
            return signed_release(client, self.remote_version, self.pins)

        def get(url, timeout=None):
            name = url[len(client.PACKAGE_URL) :]
            self.downloads.append(name)
            return mock.Mock(content=self.files[name].encode("utf-8"), raise_for_status=lambda: None)

        # No waiting between attempts here: retries are covered in test_package_fetch.py.
        for target, attr, new in (
            (client, "__file__", str(self.home / "client.py")),
            (client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
            (client, "_PACKAGE_RETRY_DELAYS", ()),
            (client, "_fetch_remote_version", mock.Mock(side_effect=fetch)),
            (client.requests, "get", get),
        ):
            p = mock.patch.object(target, attr, new)
            p.start()
            self.addCleanup(p.stop)

    def install(self, version=None, skip=()):
        """The files of the package, and the signed manifest of `version` (this client's by default)
        that the install kept next to them; `version=False` keeps none."""
        for name, text in self.files.items():
            if name in skip:
                continue
            (self.home / name).parent.mkdir(parents=True, exist_ok=True)
            (self.home / name).write_text(text, encoding="utf-8")
        if version is not False:
            keep_release(client, self.home, version or client.CLIENT_VERSION, self.pins)

    def on_disk(self):
        return {
            name: (self.home / name).read_text(encoding="utf-8") for name in self.files if (self.home / name).exists()
        }

    def test_a_matching_package_needs_no_network(self):
        self.install()
        client._ensure_package()
        client._fetch_remote_version.assert_not_called()
        self.assertEqual(self.downloads, [])

    def test_a_missing_package_is_fetched_from_the_signed_release(self):
        # The first update from a single-file client: the old updater delivered client.py alone.
        client._ensure_package()
        self.assertEqual(sorted(self.downloads), sorted(self.files))
        self.assertEqual(self.on_disk(), self.files)
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        self.assertEqual(list(self.home.rglob("*.new")), [])

    def handoff(self):
        """What the updater leaves next to the new client.py: the signed manifest of its version."""
        keep_release(client, self.home, client.CLIENT_VERSION, self.pins, name=client.PENDING_FILE)

    def assert_left_alone(self, before):
        events = []
        with mock.patch.object(client, "_package_progress", lambda event, **kw: events.append(event)):
            client._ensure_package()
        client._fetch_remote_version.assert_not_called()  # not even the network
        self.assertEqual(self.downloads, [])
        self.assertEqual(events, [])  # no update screen, no restart
        self.assertEqual(self.on_disk(), before)

    def test_a_stale_package_only_downloads_what_changed(self):
        # client.py was updated alone: the manifest next to the package is still the older release's.
        self.install(version="0.1")
        self.handoff()
        (self.home / CONFIG).write_text("old\n", encoding="utf-8")
        client._ensure_package()
        self.assertEqual(self.downloads, [CONFIG])
        self.assertEqual(self.on_disk(), self.files)
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        self.assertFalse((self.home / client.PENDING_FILE).exists())  # the handoff is done

    def test_one_missing_module_is_fetched_when_an_update_is_finished(self):
        self.install(skip=(TRAIN,))
        self.handoff()
        client._ensure_package()
        self.assertEqual(self.downloads, [TRAIN])
        self.assertEqual(self.on_disk(), self.files)

    def test_a_development_build_is_left_alone(self):
        # No handoff and not the files of a release: someone's work. Edited, missing (a module
        # refactored away) or added files, with or without a manifest of this version, are used as
        # they are, without the network and without stopping.
        for version in (None, False, "0.1"):
            with self.subTest(manifest=version):
                shutil.rmtree(self.home / "crowdgpt", ignore_errors=True)
                self.install(version=version, skip=(TRAIN,))
                (self.home / CONFIG).write_text("edited\n", encoding="utf-8")
                (self.home / "crowdgpt/client/core/new_module.py").write_text("x = 1\n", encoding="utf-8")
                self.assert_left_alone(self.on_disk())

    def test_files_of_a_release_without_its_manifest_are_a_development_build(self):
        # Nothing on disk says which release these files are, so they are not touched either.
        self.install(version=False)
        self.assert_left_alone(self.files)
        self.assertIsNone(kept_version(client, self.home))

    def test_a_file_the_release_does_not_list_makes_a_development_build(self):
        self.install()
        (self.home / "crowdgpt/client/core/new_module.py").write_text("x = 1\n", encoding="utf-8")
        self.assertFalse(client._release_matches(self.home, client._local_release(self.home)))
        self.assert_left_alone(self.files)

    def test_an_update_removes_the_files_the_old_release_had_and_keeps_the_others(self):
        self.install(version="0.1")
        old = dict(self.pins)
        gone, mine = "crowdgpt/client/core/gone.py", "crowdgpt/client/core/mine.py"
        (self.home / gone).write_text("old = 1\n", encoding="utf-8")
        (self.home / mine).write_text("work = 1\n", encoding="utf-8")
        keep_release(client, self.home, "0.1", {**old, gone: _sha("old = 1\n")})
        self.handoff()
        client._ensure_package()
        self.assertFalse((self.home / gone).exists())  # still the old release's: removed
        self.assertEqual((self.home / mine).read_text(encoding="utf-8"), "work = 1\n")  # someone's: kept

    def test_a_release_that_lists_no_files_is_refused(self):
        self.pins.clear()
        with self.assertRaisesRegex(RuntimeError, "lists no crowdgpt files"):
            client._ensure_package()
        self.assertEqual(self.on_disk(), {})

    def test_a_download_that_does_not_match_its_pin_installs_nothing(self):
        self.files[TRAIN] += "\nimport os  # tampered\n"  # served, but not what was signed
        with self.assertRaisesRegex(RuntimeError, "trainstep.py does not match the hash"):
            client._ensure_package()
        self.assertEqual(self.on_disk(), {})

    def test_a_release_of_another_version_is_not_used(self):
        # Its hashes describe other files than the ones this client.py needs.
        self.handoff()
        self.remote_version = "0.1"
        with self.assertRaisesRegex(RuntimeError, "missing or is not version .* describes version 0.1"):
            client._ensure_package()
        self.assertEqual(self.downloads, [])

    def test_an_unreadable_release_is_reported(self):
        client._fetch_remote_version.side_effect = lambda: (None, None, None)
        with self.assertRaisesRegex(RuntimeError, "signed release could not be read"):
            client._ensure_package()


if __name__ == "__main__":
    unittest.main()
