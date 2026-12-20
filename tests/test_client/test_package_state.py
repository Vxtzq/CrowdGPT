"""Whether the client's files are the released ones: `_package_state` and what reports it.

At start, without the network, client.py compares client.py, client.html and every package file
with the hashes of the signed manifest it finds on disk (the one saved by the package install, or
docs/version.txt in a checkout). These tests check:

  - the three answers: "release" (all match), "dev" (some differ or are not pinned, and they are
    named), "unknown" (no signed manifest of this version on disk);
  - the check only reads: an edited file is never repaired, nothing is downloaded, start-up goes on;
  - a manifest counts only when its signature verifies with the embedded keys, so a manifest
    rewritten to match tampered files cannot make them look released;
  - a package fetched from the signed release keeps that manifest and ends in "release";
  - the one log line at start-up in "dev", and the `--doctor` entry.

Standard library only, no network. client.py is loaded through the stubbed loader in support; the
manifests are signed with the throwaway key in support.release_signing.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr  # noqa: E402
from support.client_files import REPO, copy_client  # noqa: E402
from support.release_signing import OTHER_SEED, PUBLIC_KEY, ROOTS, SEED, release_files, sign  # noqa: E402

client = tcr.client  # the loader's temporary folder is removed by the loader's own atexit hook
# As loaded by the test suite: a private copy of this checkout, with its signed docs/version.txt.
STATE_AS_LOADED = (client.package_state.STATE, client.package_state.DIFFERS)

CONFIG, TRAIN = "crowdgpt/client/core/config.py", "crowdgpt/client/training/trainstep.py"
DOCS, SAVED = "docs/version.txt", "crowdgpt/release.txt"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def make_home(home):
    """An install folder: client.py, client.html and the package, as the repository has them, and no manifest."""
    copy_client(home)
    shutil.rmtree(home / "docs")
    shutil.copy(REPO / "client.html", home)


def manifest_for(home, version=None, without=(), expires=None):
    """The manifest scripts/sign_release.py would write for the files in `home`."""
    lines = [
        version or client.CLIENT_VERSION,
        f"sha256_clientpy: {_sha(home / 'client.py')}",
        f"sha256_clienthtml: {_sha(home / 'client.html')}",
    ]
    lines += [f"root: {r}" for r in ROOTS]
    lines += [f"file {name}: {_sha(home / name)}" for name in release_files(client) if name not in without]
    return ("\n".join(lines + ([f"expires: {expires}"] if expires else [])) + "\n").encode()


def write_signed(home, where, manifest, seed=SEED):
    (home / where).parent.mkdir(parents=True, exist_ok=True)
    (home / where).write_bytes(manifest)
    (home / (where + ".sig")).write_text(sign(seed, manifest) + "\n", encoding="ascii")


def snapshot(home):
    return {p.relative_to(home).as_posix(): p.read_bytes() for p in home.rglob("*") if p.is_file()}


class StateCase(unittest.TestCase):
    """A fake install folder; the client trusts the throwaway key and has no network."""

    def start(self):
        """What a start does about the package: the check (and the fetch if needed), then the state."""
        client._ensure_package()
        client.package_state._note_package_state(self.home)

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-state-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        make_home(self.home)
        self.asked = []
        saved = (dict(client._REMOTE_EXTRA), list(client._REMOTE_MANIFEST))

        def restore():
            client._REMOTE_EXTRA.clear()
            client._REMOTE_EXTRA.update(saved[0])
            client._REMOTE_MANIFEST[:] = saved[1]

        self.addCleanup(restore)

        def get(url, timeout=None):
            self.asked.append(url)
            raise OSError("no network in this test")

        for target, attr, new in (
            (client, "__file__", str(self.home / "client.py")),
            (client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
            (client.package_state, "STATE", "unknown"),
            (client.package_state, "DIFFERS", ()),
            (client, "_PACKAGE_RETRY_DELAYS", ()),
            (client.requests, "get", get),
        ):
            p = mock.patch.object(target, attr, new)
            p.start()
            self.addCleanup(p.stop)

    def state(self):
        return client.package_state._package_state(self.home)

    def edit(self, name, extra=b"\nEDITED_LOCALLY = True\n"):
        with open(self.home / name, "ab") as f:
            f.write(extra)


class PackageStateTest(StateCase):
    def test_the_suite_s_own_copy_is_judged_against_the_checkout_s_manifest(self):
        # "release" on a signed commit, "dev" on a branch that changed files since the signature, and "unknown" while
        # CLIENT_VERSION is ahead of the signed manifest (the version is raised before the release is signed).
        signed = (REPO / "docs" / "version.txt").read_text(encoding="utf-8").split("\n", 1)[0].strip()
        self.assertIn(STATE_AS_LOADED[0], ("release", "dev") if signed == client.CLIENT_VERSION else ("unknown",))

    def test_without_a_manifest_the_state_is_unknown(self):
        self.assertEqual(self.state(), ("unknown", ()))
        self.assertIsNone(client._local_release(self.home))

    def test_files_that_match_the_signed_manifest_are_a_release(self):
        for where in (DOCS, SAVED):
            with self.subTest(manifest=where):
                shutil.rmtree(self.home / "docs", ignore_errors=True)
                (self.home / SAVED).unlink(missing_ok=True)
                write_signed(self.home, where, manifest_for(self.home))
                self.assertEqual(self.state(), ("release", ()))

    def test_an_edited_module_is_dev_and_is_named(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        self.edit(TRAIN)
        self.assertEqual(self.state(), ("dev", (TRAIN,)))
        self.edit("client.py")
        self.edit("client.html")
        self.edit(CONFIG)
        self.assertEqual(self.state(), ("dev", ("client.py", "client.html", CONFIG, TRAIN)))

    def test_a_missing_client_html_is_dev(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        (self.home / "client.html").unlink()
        self.assertEqual(self.state(), ("dev", ("client.html",)))

    def test_a_file_the_manifest_does_not_pin_is_dev(self):
        write_signed(self.home, DOCS, manifest_for(self.home, without=(TRAIN,)))
        self.assertEqual(self.state(), ("dev", (TRAIN,)))

    def test_a_manifest_that_lists_no_package_file_names_every_file_of_its_root_folders(self):
        # A file in a root folder that the manifest does not list is a change; a file outside the
        # root folders that it does not list is none of the release's business.
        write_signed(self.home, DOCS, manifest_for(self.home, without=release_files(client)))
        self.assertEqual(self.state(), ("dev", tuple(f for f in release_files(client) if f.startswith(ROOTS))))

    def test_line_ends_of_a_windows_checkout_do_not_count(self):
        manifest = manifest_for(self.home)
        write_signed(self.home, DOCS, manifest)
        for name in ("client.py", "client.html", CONFIG, TRAIN):
            (self.home / name).write_bytes((self.home / name).read_bytes().replace(b"\n", b"\r\n"))
        self.assertEqual(self.state(), ("release", ()))
        (self.home / DOCS).write_bytes(manifest.replace(b"\n", b"\r\n"))  # signed with LF
        self.assertEqual(self.state(), ("release", ()))

    def test_an_expiry_date_in_the_manifest_is_not_read(self):
        write_signed(self.home, DOCS, manifest_for(self.home, expires="2001-01-01"))
        self.assertEqual(self.state(), ("release", ()))

    def test_a_manifest_of_another_version_is_ignored(self):
        write_signed(self.home, DOCS, manifest_for(self.home, version="0.1"))
        self.assertEqual(self.state(), ("unknown", ()))
        # The saved manifest of an older install does not hide the one of this version.
        shutil.copy(self.home / DOCS, self.home / SAVED)
        shutil.copy(self.home / (DOCS + ".sig"), self.home / (SAVED + ".sig"))
        write_signed(self.home, DOCS, manifest_for(self.home))
        self.assertEqual(self.state(), ("release", ()))

    def test_the_saved_manifest_is_read_before_the_one_in_docs(self):
        write_signed(self.home, SAVED, manifest_for(self.home))
        self.edit(TRAIN)
        write_signed(self.home, DOCS, manifest_for(self.home))  # describes the edited file
        self.assertEqual(self.state(), ("dev", (TRAIN,)))


class TrustTest(StateCase):
    """Only a manifest signed by an embedded key can say "release"."""

    def tampered(self):
        """Signed release on disk, then one module and the manifest's pin for it rewritten together."""
        write_signed(self.home, DOCS, manifest_for(self.home))
        self.edit(TRAIN, b"\nimport os  # tampered\n")
        return manifest_for(self.home)

    def test_a_manifest_rewritten_to_match_tampered_files_is_not_believed(self):
        (self.home / DOCS).write_bytes(self.tampered())  # the old signature stays
        self.assertEqual(self.state(), ("unknown", ()))

    def test_a_manifest_signed_by_an_unknown_key_is_not_believed(self):
        write_signed(self.home, DOCS, self.tampered(), seed=OTHER_SEED)
        self.assertEqual(self.state(), ("unknown", ()))
        with mock.patch.object(client, "UPDATE_PUBKEYS", []):  # a client that refuses every update
            write_signed(self.home, DOCS, manifest_for(self.home))
            self.assertEqual(self.state(), ("unknown", ()))

    def test_an_unsigned_or_unreadable_manifest_is_unknown_and_never_raises(self):
        manifest = manifest_for(self.home)
        cases = {
            "no signature file": lambda: (self.home / DOCS).write_bytes(manifest),
            "empty signature": lambda: (self.home / (DOCS + ".sig")).write_bytes(b""),
            "signature is not base64": lambda: (self.home / (DOCS + ".sig")).write_bytes(b"\xff\xfe not ascii"),
            "empty manifest": lambda: (self.home / DOCS).write_bytes(b""),
            "binary manifest": lambda: (self.home / DOCS).write_bytes(bytes(range(256)) * 4),
            "manifest is a folder": lambda: ((self.home / DOCS).unlink(), (self.home / DOCS).mkdir()),
        }
        (self.home / "docs").mkdir()
        for label, damage in cases.items():
            with self.subTest(case=label):
                damage()
                self.assertIsNone(client._local_release(self.home))
                self.assertEqual(self.state(), ("unknown", ()))

    def test_a_valid_manifest_after_a_bad_one_is_used(self):
        (self.home / SAVED).write_bytes(b"garbage")
        (self.home / (SAVED + ".sig")).write_bytes(b"garbage")
        write_signed(self.home, DOCS, manifest_for(self.home))
        self.assertEqual(self.state(), ("release", ()))


class StartUpTest(StateCase):
    """A start (the package check, then the state check) records the state and changes nothing."""

    def test_an_edited_checkout_starts_untouched_and_without_the_network(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        self.edit(TRAIN)
        self.edit("client.py")
        before = snapshot(self.home)
        self.start()
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("dev", ("client.py", TRAIN)))
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(self.asked, [])

    def test_an_install_without_a_manifest_of_its_version_is_a_development_build(self):
        # The files alone do not say which release they are: they are used as they are, offline
        # too, and nothing on disk is changed.
        before = snapshot(self.home)
        self.start()
        self.assertEqual(client.package_state.STATE, "unknown")
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(self.asked, [])

    def test_a_file_no_release_lists_is_dev_mode(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        (self.home / "crowdgpt/client/core/new_module.py").write_text("x = 1\n", encoding="utf-8")
        self.start()
        self.assertEqual(
            (client.package_state.STATE, client.package_state.DIFFERS), ("dev", ("crowdgpt/client/core/new_module.py",))
        )
        self.assertEqual(self.asked, [])

    def test_a_release_starts_without_the_network(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        before = snapshot(self.home)
        self.start()
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("release", ()))
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(self.asked, [])

    def test_the_state_is_judged_again_at_every_start(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        original = (self.home / TRAIN).read_bytes()
        self.edit(TRAIN)
        self.start()
        self.assertEqual(client.package_state.STATE, "dev")
        (self.home / TRAIN).write_bytes(original)
        self.start()
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("release", ()))

    def test_a_failure_of_the_check_does_not_stop_the_start(self):
        write_signed(self.home, DOCS, manifest_for(self.home))
        client._ensure_package()
        with mock.patch.object(client, "_file_hash", side_effect=MemoryError("while hashing")):
            client.package_state._note_package_state(self.home)
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("unknown", ()))


class InstalledFromTheReleaseTest(StateCase):
    """The package is fetched by the real code path, from a release served through `requests.get`."""

    def setUp(self):
        super().setUp()
        self.manifest = manifest_for(self.home)
        self.signature = sign(SEED, self.manifest)
        self.other_manifest = manifest_for(self.home, without=(TRAIN,))
        self.served = {n: (self.home / n).read_bytes() for n in release_files(client)}
        shutil.rmtree(self.home / "crowdgpt")  # what the updater of a single-file client leaves: no package
        self.manifest_up = True

        def get(url, timeout=None):
            self.asked.append(url)
            ok = lambda **kw: mock.Mock(raise_for_status=lambda: None, **kw)
            if not self.manifest_up:
                raise OSError("no network")
            if url == client.VERSION_URL:
                return ok(content=self.manifest)
            if url == client.VERSION_SIG_URL:
                return ok(text=self.signature + "\n")
            return ok(content=self.served[url[len(client.PACKAGE_URL) :]])

        p = mock.patch.object(client.requests, "get", get)
        p.start()
        self.addCleanup(p.stop)

    def test_a_fetched_package_keeps_its_manifest_and_is_a_release(self):
        self.start()
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("release", ()))
        self.assertEqual((self.home / SAVED).read_bytes(), self.manifest)
        self.assertEqual((self.home / (SAVED + ".sig")).read_text(encoding="ascii").strip(), self.signature)
        self.assertEqual(list(self.home.rglob("*.new")), [])
        self.assertNotIn(SAVED, release_files(client))  # a record, not a module to fetch

    def test_editing_a_fetched_module_afterwards_is_dev_and_is_left_alone(self):
        self.start()
        del self.asked[:]
        self.edit(TRAIN)
        before = snapshot(self.home)
        self.start()  # the next start, offline or not
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("dev", (TRAIN,)))
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(self.asked, [])

    def test_a_manifest_that_was_not_the_one_installed_from_is_not_saved(self):
        # An install whose pins came from somewhere else than the manifest read last keeps no record.
        # (A release without its own manifest, as a plain tuple, falls back on the shared ones.)
        real = client._fetch_remote_version

        def fetch():
            result = tuple(real())
            client._REMOTE_MANIFEST[:] = [self.other_manifest, sign(SEED, self.other_manifest)]
            return result

        with mock.patch.object(client, "_fetch_remote_version", fetch):
            self.start()
        self.assertFalse((self.home / SAVED).exists())
        self.assertEqual(client.package_state.STATE, "unknown")

    def test_a_release_is_saved_with_the_manifest_it_was_read_from(self):
        # Another read (the notice of 'ask', a check between rounds) replaces the shared manifest and file list while
        # this install runs: the release carries its own copy, so the record is still the one the files came from.
        real = client._fetch_remote_version

        def fetch():
            result = real()
            client._REMOTE_MANIFEST[:] = [self.other_manifest, sign(SEED, self.other_manifest)]
            client._REMOTE_EXTRA.clear()
            client._REMOTE_ROOTS[:] = []
            return result

        with mock.patch.object(client, "_fetch_remote_version", fetch):
            self.start()
        self.assertEqual((self.home / SAVED).read_bytes(), self.manifest)
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("release", ()))

    def test_a_failed_read_of_the_release_forgets_the_previous_manifest(self):
        self.assertEqual(client._fetch_remote_version()[0], client.CLIENT_VERSION)
        self.assertEqual(client._REMOTE_MANIFEST, [self.manifest, self.signature + "\n"])
        self.manifest_up = False
        self.assertEqual(client._fetch_remote_version(), (None, None, None))
        self.assertEqual(client._REMOTE_MANIFEST, [])

    def test_a_folder_that_cannot_take_the_record_still_starts(self):
        (self.home / "crowdgpt").mkdir()
        (self.home / (SAVED + ".sig")).mkdir()  # the record cannot be written
        self.start()
        self.assertTrue(all((self.home / n).is_file() for n in release_files(client)))
        self.assertEqual(client.package_state.STATE, "unknown")
        self.assertEqual(list(self.home.rglob("*.new")), [])


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class StartUpLogTest(unittest.TestCase):
    """What a start says: a private copy of the client is imported from a folder prepared by the test."""

    def load(self, prepare):
        def copy(dest, *a, **k):
            dest = Path(dest)
            make_home(dest)
            src = (dest / "client.py").read_text(encoding="utf-8")
            src, n = re.subn(
                r"UPDATE_PUBKEYS = \[.*?\]", f'UPDATE_PUBKEYS = ["{PUBLIC_KEY}"]', src, count=1, flags=re.S
            )
            self.assertEqual(n, 1)
            (dest / "client.py").write_text(src, encoding="utf-8")
            prepare(dest)

        records = _Records()
        logger = logging.getLogger("client")
        level = logger.level
        logger.addHandler(records)
        self.addCleanup(logger.removeHandler, records)
        # Under a test runner the root logger is already configured, so client.py's basicConfig(INFO) changes nothing.
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.setLevel, level)
        with mock.patch.object(tcr, "copy_client", copy):
            module, tmp = tcr._load_client()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return module, [line for line in records.lines if "signed release" in line]

    def test_dev_is_said_once_with_the_first_three_files(self):
        edited = ("client.html", CONFIG, "crowdgpt/client/core/storage.py", TRAIN)

        def prepare(home):
            write_signed(home, DOCS, manifest_for(home))
            for name in edited:
                with open(home / name, "ab") as f:
                    f.write(b"\n")

        module, lines = self.load(prepare)
        self.assertEqual((module.package_state.STATE, module.package_state.DIFFERS), ("dev", edited))
        self.assertEqual(len(lines), 1, lines)
        self.assertIn(f"dev mode: 4 file(s) differ from the signed release {module.CLIENT_VERSION}", lines[0])
        self.assertIn(f"({', '.join(edited[:3])}, ...)", lines[0])
        self.assertIn("used as they are", lines[0])
        self.assertNotIn(TRAIN, lines[0])

    def test_a_release_and_an_unknown_install_say_nothing(self):
        module, lines = self.load(lambda home: write_signed(home, DOCS, manifest_for(home)))
        self.assertEqual((module.package_state.STATE, lines), ("release", []))
        # "unknown" (a development build, or an install whose record could not be written): judged
        # here on a folder without a manifest, since such a start needs the network to get that far.
        home = Path(tempfile.mkdtemp(prefix="crowdgpt-state-"))
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        make_home(home)
        records = _Records()
        logging.getLogger("client").addHandler(records)
        self.addCleanup(logging.getLogger("client").removeHandler, records)
        module.package_state._note_package_state(home)
        self.assertEqual(module.package_state.STATE, "unknown")
        self.assertEqual([line for line in records.lines if "signed release" in line], [])


class DoctorTest(unittest.TestCase):
    def report(self, state, differs=()):
        with (
            mock.patch.multiple(
                client.doctor_probes,
                _doctor_package_version=mock.DEFAULT,
                _doctor_update_probe=mock.DEFAULT,
                _doctor_http_probe=mock.DEFAULT,
                _doctor_self_test=mock.DEFAULT,
            ) as probes,
            mock.patch.object(client.hwprobe, "get_available_backends", return_value={"cpu": True}),
            mock.patch.object(client.package_state, "STATE", state),
            mock.patch.object(client.package_state, "DIFFERS", tuple(differs)),
        ):
            probes["_doctor_update_probe"].return_value = {"checked": False, "error": ""}
            probes["_doctor_http_probe"].return_value = {"ok": True, "status": 200, "ms": 1}
            probes["_doctor_self_test"].return_value = {"status": "ok", "detail": "fixture"}
            report = client.doctor_report._doctor_collect_report(
                argparse.Namespace(server="https://example.invalid", backend="cpu", vram_gb=0)
            )
        (check,) = [c for c in report["checks"] if (c["category"], c["name"]) == ("Client", "package")]
        return report, check

    def test_release_is_ok(self):
        report, check = self.report("release")
        self.assertEqual(check["status"], "ok")
        self.assertIn(f"match the signed release {client.CLIENT_VERSION}", check["detail"])
        self.assertEqual(report["client"]["package"], {"state": "release", "differs": []})

    def test_dev_is_a_warning_that_lists_the_files_and_never_a_failure(self):
        files = [f"crowdgpt/client/core/m{i}.py" for i in range(12)]
        report, check = self.report("dev", files)
        self.assertEqual(check["status"], "warn")
        self.assertIn("dev mode: 12 file(s) differ", check["detail"])
        self.assertIn(", ".join(files[:10]) + " and 2 more", check["detail"])
        self.assertIn("used as they are", check["detail"])
        self.assertEqual(report["client"]["package"], {"state": "dev", "differs": files})  # the whole list
        _, check = self.report("dev", files[:2])
        self.assertIn(", ".join(files[:2]) + ". ", check["detail"])
        self.assertTrue(
            check["detail"].endswith("python client.py --repair"), check["detail"]
        )  # how to put the release back

    def test_unknown_is_stated_plainly(self):
        report, check = self.report("unknown")
        self.assertEqual(check["status"], "info")
        self.assertIn("unknown: no signed manifest of version", check["detail"])
        self.assertIn("crowdgpt/release.txt or docs/version.txt", check["detail"])
        self.assertEqual(report["client"]["package"], {"state": "unknown", "differs": []})


class DevModeUpdatePolicyTest(unittest.TestCase):
    """In dev mode an update would replace the files being edited: it is offered, not installed."""

    def setUp(self):
        self.policy = tcr.client.update_policy
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for target, attr, new in (
            (self.policy, "UPDATE_POLICY_FILE", Path(folder.name) / "update_policy.json"),
            (self.policy.device_state, "_GUI_MODE", False),
        ):
            p = mock.patch.object(target, attr, new)
            p.start()
            self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_UPDATE_POLICY", None)

    def _mode(self, state):
        with mock.patch.object(tcr.client.package_state, "STATE", state):
            return self.policy._update_mode()

    def test_headless_default_is_auto_except_in_dev_mode(self):
        self.assertEqual((self._mode("release"), self._mode("unknown"), self._mode("dev")), ("auto", "auto", "ask"))

    def test_a_saved_auto_choice_becomes_ask_in_dev_mode(self):
        self.policy.UPDATE_POLICY_FILE.write_text('{"mode": "auto"}')
        self.assertEqual((self._mode("release"), self._mode("dev")), ("auto", "ask"))

    def test_the_environment_variable_cannot_bring_auto_back_in_dev_mode(self):
        os.environ["CROWDGPT_UPDATE_POLICY"] = "auto"
        self.assertEqual((self._mode("release"), self._mode("dev")), ("auto", "ask"))
        os.environ["CROWDGPT_UPDATE_POLICY"] = "off"
        self.assertEqual(self._mode("dev"), "off")

    def test_off_ask_and_pending_are_left_alone(self):
        for saved in ("off", "ask"):
            self.policy.UPDATE_POLICY_FILE.write_text(json.dumps({"mode": saved}))
            self.assertEqual(self._mode("dev"), saved)
        self.policy.UPDATE_POLICY_FILE.unlink()
        with mock.patch.object(self.policy.device_state, "_GUI_MODE", True):
            self.assertEqual(self._mode("dev"), "pending")

    def test_dev_mode_never_updates_between_rounds_without_approval(self):
        with (
            mock.patch.object(tcr.client.package_state, "STATE", "dev"),
            mock.patch.object(tcr.client, "check_for_update") as update,
            mock.patch.object(tcr.client, "_fetch_remote_version", return_value=("99.0", "0" * 64, "0" * 64)),
            mock.patch.object(self.policy, "_UPDATE_PROMPTED", set()),
        ):
            events = []
            self.policy._check_updates_between_rounds(lambda name, data=None: events.append(name))
        update.assert_not_called()
        self.assertEqual(events, ["update_available"])


if __name__ == "__main__":
    unittest.main()
