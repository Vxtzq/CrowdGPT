"""client.py and the crowdgpt.client package.

client.py is the entry point the installer and the updater ship by name; the code lives in the
package next to it. These tests cover what holds the two together:

  - every file of the package is listed in PACKAGE_FILES (an unlisted one is not pinned by the
    signed manifest, so an updated install would never receive it) and the versions agree;
  - a module only imports modules that come before it, so the package has no import cycle;
  - `_ensure_package` fetches a missing or stale package against the signed manifest's hashes,
    and never touches the network when the package already matches;
  - `client.<name>` still reads, assigns and patches names that moved into the package.

Standard library only. client.py is loaded through the stubbed loader in test_coordinator_rejected.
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

client = tcr.client   # no tearDownModule here: test_coordinator_rejected owns the loader's temporary folder


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


CONFIG, TRAIN = "crowdgpt/client/core/config.py", "crowdgpt/client/training/trainstep.py"


class LayoutTest(unittest.TestCase):
    def test_every_file_is_listed_and_pinned(self):
        on_disk = {p.relative_to(REPO).as_posix() for p in CLIENT_PACKAGE.rglob("*.py")} | {"crowdgpt/__init__.py"}
        self.assertEqual(on_disk, set(client.PACKAGE_FILES))
        self.assertEqual(len(client.PACKAGE_FILES), len(set(client.PACKAGE_FILES)))
        self.assertIn(client.PACKAGE_VERSION_FILE, client.PACKAGE_FILES)
        keys = list(client._PACKAGE_PINS.values())
        self.assertEqual(len(keys), len(set(keys)), "two files share a manifest key")
        self.assertTrue(all(re.fullmatch(r"sha256_pkg_[a-z0-9_]+", k) for k in keys), keys)

    def test_every_folder_is_a_package(self):
        for folder in {p.parent for p in CLIENT_PACKAGE.rglob("*.py")}:
            self.assertTrue((folder / "__init__.py").is_file(), folder)

    def test_package_version_is_the_client_version(self):
        self.assertEqual(client._package_version(REPO), client.CLIENT_VERSION)

    def test_a_module_imports_only_modules_that_come_before_it(self):
        # client._MODULES is the import order; launcher comes first and is bound by client.py.
        names = ["launcher"] + [m.__name__.rsplit(".", 1)[1] for m in client._MODULES]
        self.assertEqual(len(names), len(set(names)))
        order = {m: i for i, m in enumerate(names)}
        for name in names:
            for node in ast.parse(module_source(name)).body:
                if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("crowdgpt.client")): continue
                for alias in node.names:
                    if alias.name not in order: continue          # an optional leaf module, not one of the ordered ones
                    with self.subTest(module=name, imports=alias.name):
                        self.assertLess(order[alias.name], order[name])

    def test_the_signing_tool_pins_the_same_files(self):
        # scripts/sign_release.py evaluates client.py's own declarations instead of importing the client.
        import importlib.util
        spec = importlib.util.spec_from_file_location("sign_release_under_test", REPO / "scripts" / "sign_release.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        self.assertEqual(tool._package_pins(), client._PACKAGE_PINS)
        self.assertEqual(tool._package_version(), client.CLIENT_VERSION)

    def test_client_py_does_not_import_the_package_before_checking_it(self):
        src = module_source("client")
        self.assertLess(src.index("\n_ensure_package()\n"), src.index("from crowdgpt"))


class EnsurePackageTest(unittest.TestCase):
    """`_ensure_package` against a fake install folder and a fake signed release."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-pkg-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.files = {name: (REPO / name).read_text(encoding="utf-8") for name in client._PACKAGE_PINS}
        self.pins = {name: _sha(text) for name, text in self.files.items()}
        self.remote_version = client.CLIENT_VERSION
        self.downloads = []
        saved_extra = dict(client._REMOTE_EXTRA)
        self.addCleanup(lambda: (client._REMOTE_EXTRA.clear(), client._REMOTE_EXTRA.update(saved_extra)))

        def fetch():
            client._REMOTE_EXTRA.update(self.pins)
            return self.remote_version, "0" * 64, "0" * 64

        def get(url, timeout=None):
            name = url[len(client.PACKAGE_URL):]
            self.downloads.append(name)
            return mock.Mock(content=self.files[name].encode("utf-8"), raise_for_status=lambda: None)

        # No waiting between attempts here: retries are covered in test_package_fetch.py.
        for target, attr, new in ((client, "__file__", str(self.home / "client.py")),
                                  (client, "_PACKAGE_RETRY_DELAYS", ()),
                                  (client, "_fetch_remote_version", mock.Mock(side_effect=fetch)),
                                  (client.requests, "get", get)):
            p = mock.patch.object(target, attr, new)
            p.start(); self.addCleanup(p.stop)

    def install(self, version=None, skip=()):
        for name, text in self.files.items():
            if name in skip: continue
            if version and name == client.PACKAGE_VERSION_FILE:
                text = re.sub(r'__version__ = "[^"]+"', f'__version__ = "{version}"', text)
            (self.home / name).parent.mkdir(parents=True, exist_ok=True)
            (self.home / name).write_text(text, encoding="utf-8")

    def on_disk(self):
        return {name: (self.home / name).read_text(encoding="utf-8")
                for name in self.files if (self.home / name).exists()}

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
        self.assertEqual(client._package_version(self.home), client.CLIENT_VERSION)
        self.assertEqual(list(self.home.rglob("*.new")), [])

    def test_a_stale_package_only_downloads_what_changed(self):
        self.install(version="0.1")
        (self.home / CONFIG).write_text("old\n", encoding="utf-8")
        client._ensure_package()
        self.assertEqual(sorted(self.downloads), sorted([client.PACKAGE_VERSION_FILE, CONFIG]))
        self.assertEqual(self.on_disk(), self.files)

    def test_one_missing_module_is_fetched(self):
        self.install(skip=(TRAIN,))
        client._ensure_package()
        self.assertEqual(self.downloads, [TRAIN])
        self.assertEqual(self.on_disk(), self.files)

    def test_a_download_that_does_not_match_its_pin_installs_nothing(self):
        self.files[TRAIN] += "\nimport os  # tampered\n"      # served, but not what was signed
        with self.assertRaisesRegex(RuntimeError, "trainstep.py does not match the hash"):
            client._ensure_package()
        self.assertEqual(self.on_disk(), {})

    def test_a_module_the_release_does_not_pin_is_refused(self):
        del self.pins[TRAIN]
        with self.assertRaisesRegex(RuntimeError, "trainstep.py is required and the signed release does not pin it"):
            client._ensure_package()
        self.assertEqual(self.on_disk(), {})

    def test_a_release_of_another_version_is_not_used(self):
        # Its hashes describe other files than the ones this client.py needs.
        self.remote_version = "0.1"
        with self.assertRaisesRegex(RuntimeError, "missing or is not version .* describes version 0.1"):
            client._ensure_package()
        self.assertEqual(self.downloads, [])

    def test_an_unreadable_release_is_reported(self):
        client._fetch_remote_version.side_effect = lambda: (None, None, None)
        with self.assertRaisesRegex(RuntimeError, "signed release could not be read"):
            client._ensure_package()


class ClientNamespaceTest(unittest.TestCase):
    """`client.X` for a name that lives in a package module."""

    def test_reads_follow_the_owning_module(self):
        self.assertIs(client.MAX_SEQ_LEN, client.config.MAX_SEQ_LEN)
        self.assertIs(client.run_single_round_wrapper, client.rounds.run_single_round_wrapper)
        saved = client.device_state.train_backend
        try:
            client.device_state.train_backend = "set-by-the-package"
            self.assertEqual(client.train_backend, "set-by-the-package")
        finally:
            client.device_state.train_backend = saved

    def test_unknown_names_raise(self):
        with self.assertRaises(AttributeError):
            client.no_such_name_anywhere
        self.assertFalse(hasattr(client, "no_such_name_anywhere"))

    def test_assignment_reaches_the_owning_module(self):
        saved = client.LOSS_CHUNK
        try:
            client.LOSS_CHUNK = 7
            self.assertEqual(client.config.LOSS_CHUNK, 7)
        finally:
            client.LOSS_CHUNK = saved
        self.assertEqual(client.config.LOSS_CHUNK, saved)
        self.assertNotIn("LOSS_CHUNK", client.__dict__.maps[0])     # never copied into client.py's own namespace

    def test_a_shared_import_is_replaced_everywhere(self):
        fake = object()
        users = [m for m in client._MODULES if "requests" in vars(m)]
        self.assertGreater(len(users), 1)
        with mock.patch.object(client, "requests", fake):
            self.assertTrue(all(m.requests is fake for m in users))
            self.assertIs(client.__dict__.maps[0]["requests"], fake)      # client.py's own code uses it too
        self.assertTrue(all(m.requests is not fake for m in users))

    def test_patch_restores_also_when_nested_or_created(self):
        original = client.config.LOSS_CHUNK
        with mock.patch.object(client, "LOSS_CHUNK", 1):
            with mock.patch.object(client, "LOSS_CHUNK", 2, create=True):
                self.assertEqual(client.config.LOSS_CHUNK, 2)
            self.assertEqual(client.config.LOSS_CHUNK, 1)
        self.assertEqual(client.config.LOSS_CHUNK, original)

    def test_names_of_client_py_stay_its_own(self):
        with mock.patch.object(client, "CLIENT_VERSION", "0.0-test"):
            self.assertEqual(client.launcher.CLIENT_VERSION, "0.0-test")   # what the package reads
        self.assertNotEqual(client.launcher.CLIENT_VERSION, "0.0-test")

    def test_dir_lists_package_names(self):
        self.assertIn("SotaGPT", dir(client))
        self.assertIn("CLIENT_VERSION", dir(client))


if __name__ == "__main__":
    unittest.main()
