"""`--repair`: put back every file that differs from the signed release, and only when asked.

A volunteer whose install was damaged without them editing anything (an antivirus that rewrote a
file, a sync tool that restored old copies, a `git pull` in the install folder) is in "dev" state
like a developer, and dev mode never repairs anything by itself. `python client.py --repair` is the
one-step fix they trigger themselves. These tests put a signed release behind `requests.get`
(manifest, signature, client.py, client.html and the package files), damage a fake install folder
in the ways an install gets damaged, and check:

  - what is restored in each case (a module that differs, one that is missing, client.html,
    client.py), that nothing else is downloaded or written, and what the terminal says;
  - the hashes come from the signed manifest read from the network, never from the copy on disk;
  - a newer release is installed instead (said plainly); an older, unreadable, unsigned or expired
    one changes nothing;
  - a download that fails part-way writes nothing, is tried again, and ends with a non-zero status;
  - a file that does not match its hash is refused however often it is served;
  - the replaced files are kept as `<name>.bak`, one generation, and confuse nothing;
  - after a repair the next start reports "release", without the network;
  - `--repair` works when the package cannot be imported at all (a real `python client.py --repair`);
  - a start without `--repair` never rewrites a differing file.

Standard library only, no network. client.py is loaded through the stubbed loader in support; the
manifests are signed with the throwaway key in support.release_signing.
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr
from support.client_files import REPO, copy_client
from support.release_signing import OTHER_SEED, PUBLIC_KEY, ROOTS, SEED, release_files, sign

client = tcr.client  # the loader's temporary folder is removed by the loader's own atexit hook

CONFIG, TRAIN = "crowdgpt/client/core/config.py", "crowdgpt/client/training/trainstep.py"
INIT = "crowdgpt/client/__init__.py"
DOCS, SAVED = "docs/version.txt", "crowdgpt/release.txt"
DELAYS = (1, 2)
EDIT = b"\nEDITED_LOCALLY = True\n"


def _sha(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def manifest_of(files, version, expires=None, without=()):
    """The manifest scripts/sign_release.py would write for `files` (name -> bytes)."""
    lines = [
        version,
        f"sha256_clientpy: {_sha(files['client.py'])}",
        f"sha256_clienthtml: {_sha(files['client.html'])}",
    ]
    lines += [f"root: {r}" for r in ROOTS]
    lines += [f"file {name}: {_sha(files[name])}" for name in release_files(client) if name not in without]
    return ("\n".join(lines + ([f"expires: {expires}"] if expires else [])) + "\n").encode()


def snapshot(home):
    return {p.relative_to(home).as_posix(): p.read_bytes() for p in Path(home).rglob("*") if p.is_file()}


class RepairCase(unittest.TestCase):
    """A fake install folder, and the signed release of its version served through `requests.get`."""

    def setUp(self):
        self.home = Path(
            tempfile.mkdtemp(prefix="crowdgpt-repair-")
        ).resolve()  # the code resolves __file__: RUNNER~1 is runneradmin
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        copy_client(self.home)
        shutil.rmtree(self.home / "docs")  # an install folder: no manifest until a test writes one
        shutil.copy(REPO / "client.html", self.home)
        self.names = ("client.py", "client.html") + release_files(client)
        self.released = {n: (self.home / n).read_bytes() for n in self.names}  # what the release serves
        self.manifest = manifest_of(self.released, client.CLIENT_VERSION)
        self.seed = SEED
        self.network = True
        self.asked, self.failing, self.sleeps, self.said = [], {}, [], []
        saved = (
            dict(client._REMOTE_EXTRA),
            list(client._REMOTE_MANIFEST),
            dict(client._UPDATE),
            dict(client._UPDATE_SCREEN),
        )

        def restore():
            for target, value in zip(
                (client._REMOTE_EXTRA, client._UPDATE, client._UPDATE_SCREEN), (saved[0], saved[2], saved[3])
            ):
                target.clear()
                target.update(value)
            client._REMOTE_MANIFEST[:] = saved[1]

        self.addCleanup(restore)

        def get(url, timeout=None):
            self.asked.append(url)
            if not self.network:
                raise OSError("no network")
            if url == client.VERSION_URL:
                body = self.manifest
            elif url == client.VERSION_SIG_URL:
                body = (sign(self.seed, self.manifest) + "\n").encode()
            else:
                name = {client.CLIENT_URL: "client.py", client.HTML_URL: "client.html"}.get(url) or url[
                    len(client.PACKAGE_URL) :
                ]
                failure = self.failing[name].pop(0) if self.failing.get(name) else None
                if isinstance(failure, BaseException):
                    raise failure
                body = self.released[name] if failure is None else failure(self.released[name])
            return mock.Mock(content=body, text=body.decode("utf-8"), raise_for_status=lambda: None)

        for target, attr, new in (
            (client, "__file__", str(self.home / "client.py")),
            (client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
            (client.package_state, "STATE", "unknown"),
            (client.package_state, "DIFFERS", ()),
            (client, "_PACKAGE_RETRY_DELAYS", DELAYS),
            (client, "_update_say", self.say),
            (client.requests, "get", get),
            (client.time, "sleep", self.sleeps.append),
        ):
            p = mock.patch.object(target, attr, new)
            p.start()
            self.addCleanup(p.stop)

    def say(self, text):
        self.said.append(text)
        listener = client._UPDATE_SCREEN.get("repair")
        if listener:
            listener(text)

    def edit(self, name, extra=EDIT):
        with open(self.home / name, "ab") as f:
            f.write(extra)

    def downloads(self):
        """Names of the files asked for, without the manifest and its signature."""
        urls = {client.CLIENT_URL: "client.py", client.HTML_URL: "client.html"}
        return [
            urls.get(u) or u[len(client.PACKAGE_URL) :]
            for u in self.asked
            if u not in (client.VERSION_URL, client.VERSION_SIG_URL)
        ]

    def assert_released(self):
        """Every file is the released one, and nothing temporary is left."""
        for n in self.names:
            self.assertEqual((self.home / n).read_bytes(), self.released[n], n)
        self.assertEqual(list(self.home.rglob("*.new")), [])
        self.assertEqual(client.package_state._package_state(self.home), ("release", ()))

    def backups(self):
        return sorted(p.relative_to(self.home).as_posix() for p in self.home.rglob("*.bak"))

    def cli(self):
        """`--repair` as the command line runs it: (exit status, the lines it printed)."""
        del self.said[:]
        with (
            mock.patch.object(client, "_restart_self", side_effect=AssertionError("--repair must not restart")),
            mock.patch.object(client.subprocess, "call", side_effect=AssertionError("no other process here")),
        ):
            return client._repair_cli(), " | ".join(self.said)


class SameVersionTest(RepairCase):
    def test_nothing_differs(self):
        before = snapshot(self.home)
        status, said = self.cli()
        self.assertEqual(status, 0)
        self.assertIn(f"Nothing to repair: every file matches the signed release {client.CLIENT_VERSION}", said)
        after = snapshot(self.home)
        self.assertEqual(
            sorted(set(after) - set(before)), [SAVED, SAVED + ".sig"]
        )  # the record of the release, nothing else
        self.assertEqual({n: after[n] for n in before}, before)
        self.assertEqual((self.downloads(), self.backups(), self.sleeps), ([], [], []))

    def test_one_module_differs(self):
        self.edit(TRAIN)
        edited = (self.home / TRAIN).read_bytes()
        status, said = self.cli()
        self.assertEqual(status, 0)
        self.assertIn(f"Repaired: 1 file(s) restored from the signed release {client.CLIENT_VERSION} ({TRAIN})", said)
        self.assertIn("<name>.bak", said)
        self.assertEqual(self.downloads(), [TRAIN])  # only what differs is fetched
        self.assertEqual(self.backups(), [TRAIN + ".bak"])
        self.assertEqual((self.home / (TRAIN + ".bak")).read_bytes(), edited)  # nothing of the edit is lost
        self.assert_released()

    def test_a_module_is_missing(self):
        (self.home / CONFIG).unlink()
        self.assertEqual(client._repair(), ([CONFIG], None))
        self.assertEqual((self.downloads(), self.backups()), ([CONFIG], []))  # nothing to keep a copy of
        self.assert_released()

    def test_client_html_differs(self):
        self.edit("client.html", b"<!-- rewritten by something -->\n")
        edited = (self.home / "client.html").read_bytes()
        status, said = self.cli()
        self.assertEqual(status, 0)
        self.assertIn("Repaired: 1 file(s)", said)
        self.assertIn("(client.html)", said)
        self.assertEqual((self.home / "client.html.bak").read_bytes(), edited)
        self.assertEqual(sorted(self.downloads()), ["client.html", "client.py"])  # the pair an update fetches
        self.assert_released()

    def test_client_py_differs(self):
        self.edit("client.py", b"\n# changed behind the volunteer's back\n")
        edited = (self.home / "client.py").read_bytes()
        status, said = self.cli()  # and the process simply ends: no restart
        self.assertEqual(status, 0)
        self.assertIn("(client.py)", said)
        self.assertEqual((self.home / "client.py.bak").read_bytes(), edited)
        self.assert_released()

    def test_everything_at_once_is_listed_by_its_first_names(self):
        damaged = ["client.py", "client.html", INIT, CONFIG, TRAIN, "crowdgpt/client/transfer/upload.py"]
        for name in damaged:
            self.edit(name, b"\n")
        (self.home / "crowdgpt/client/model/rotary.py").unlink()
        status, said = self.cli()
        self.assertEqual(status, 0)
        self.assertIn("Repaired: 7 file(s)", said)
        self.assertIn(
            f"({', '.join(['client.py', 'client.html', 'crowdgpt/client/__init__.py', CONFIG, 'crowdgpt/client/model/rotary.py'])}, ...)",
            said,
        )
        self.assert_released()

    def test_line_ends_of_a_windows_checkout_are_not_a_difference(self):
        for name in ("client.py", "client.html", CONFIG, TRAIN):
            (self.home / name).write_bytes(self.released[name].replace(b"\n", b"\r\n"))
        self.assertEqual(client._repair(), ([], None))
        self.assertEqual((self.downloads(), self.backups()), ([], []))

    def test_the_lines_reach_the_listener_of_the_dashboard(self):
        self.edit(TRAIN)
        heard = []
        client._repair(heard.append)
        self.assertEqual(heard, self.said)
        self.assertIn("Reading the signed release.", heard)
        self.assertNotIn("repair", client._UPDATE_SCREEN)  # and the listener is gone afterwards


class TrustTest(RepairCase):
    """The signed manifest read from the network is the only source of hashes."""

    def test_the_manifest_on_disk_is_not_what_the_files_are_compared_with(self):
        # A correctly signed manifest on disk describes the edited file (a release that was replaced upstream, or an
        # old copy put back by a backup tool): the start calls this install a release. The repair asks the network.
        self.edit(TRAIN)
        local = manifest_of({n: (self.home / n).read_bytes() for n in self.names}, client.CLIENT_VERSION)
        for where in (DOCS, SAVED):
            (self.home / where).parent.mkdir(parents=True, exist_ok=True)
            (self.home / where).write_bytes(local)
            (self.home / (where + ".sig")).write_text(sign(SEED, local) + "\n", encoding="ascii")
        self.assertEqual(client.package_state._package_state(self.home), ("release", ()))
        self.assertEqual(client._repair(), ([TRAIN], None))
        self.assertEqual((self.home / SAVED).read_bytes(), self.manifest)  # the record is now the one repaired against
        self.assert_released()

    def test_an_expiry_date_in_the_manifest_is_not_read(self):
        # Older releases carry an `expires:` line. It no longer stops a repair (nor an update or a first install).
        self.manifest = manifest_of(self.released, client.CLIENT_VERSION, expires="2001-01-01")
        self.edit(TRAIN)
        self.assertEqual(client._repair(), ([TRAIN], None))
        self.assert_released()

    def test_a_release_that_cannot_be_trusted_changes_nothing(self):
        self.edit(TRAIN)
        self.edit("client.html")
        (self.home / CONFIG).unlink()
        before = snapshot(self.home)
        cases = {
            "no network": lambda: setattr(self, "network", False),
            "signed by an unknown key": lambda: setattr(self, "seed", OTHER_SEED),
            "not a manifest": lambda: setattr(self, "manifest", b"<html>captive portal</html>\n"),
        }
        for label, damage in cases.items():
            with self.subTest(case=label):
                self.network, self.seed, self.manifest = True, SEED, manifest_of(self.released, client.CLIENT_VERSION)
                damage()
                del self.asked[:]
                status, said = self.cli()
                self.assertEqual(status, 1)
                self.assertIn("The repair was not done: the signed release could not be read", said)
                self.assertIn("nothing was changed", said)
                self.assertEqual(snapshot(self.home), before)
                self.assertEqual((self.downloads(), self.sleeps), ([], []))  # no file is asked for, and no waiting

    def test_an_older_release_changes_nothing(self):
        # An unreleased or development build: the published release is the previous version.
        self.edit(TRAIN)
        before = snapshot(self.home)
        self.manifest = manifest_of(self.released, "0.1")
        status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn(f"the signed release is version 0.1 and this client is {client.CLIENT_VERSION}", said)
        self.assertIn("nothing was changed", said)
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual((self.downloads(), self.sleeps), ([], []))

    def test_a_release_from_before_the_package_changes_nothing(self):
        self.edit(TRAIN)
        before = snapshot(self.home)
        self.manifest = manifest_of(self.released, client.CLIENT_VERSION, without=release_files(client))
        status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn("does not describe the crowdgpt folder", said)
        self.assertEqual((snapshot(self.home), self.downloads(), self.sleeps), (before, [], []))

    def test_a_file_that_does_not_match_its_pin_is_refused(self):
        self.edit(TRAIN)
        self.edit(CONFIG)
        before = snapshot(self.home)
        self.failing = {TRAIN: [lambda b: b + b"import os  # not what was signed\n"] * (len(DELAYS) + 1)}
        status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn(f"{TRAIN} does not match the hash in the signed release", said)
        self.assertEqual(snapshot(self.home), before)  # CONFIG was verified and still not written
        self.assertEqual(self.sleeps, list(DELAYS))

    def test_a_client_py_or_page_that_does_not_match_its_pin_is_refused(self):
        for name in ("client.py", "client.html"):
            with self.subTest(file=name):
                self.edit("client.html")
                self.edit(TRAIN)
                before = snapshot(self.home)
                self.failing = {name: [lambda b: b + b"\n"] * (len(DELAYS) + 1)}
                del self.sleeps[:]
                status, said = self.cli()
                self.assertEqual(status, 1)
                self.assertIn("could not download client.py and client.html as the signed release pins them", said)
                self.assertEqual(snapshot(self.home), before)  # the module is not restored on its own either
                self.failing = {}
                self.assertEqual(self.cli()[0], 0)
                self.assert_released()


class DownloadFailureTest(RepairCase):
    def test_a_failure_part_way_writes_nothing_and_ends_non_zero(self):
        self.edit(CONFIG)
        self.edit(TRAIN)
        self.edit("client.html")
        before = snapshot(self.home)
        self.failing = {TRAIN: [OSError("HTTP 503")] * (len(DELAYS) + 1)}
        status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn(f"The repair was not done: could not download {TRAIN}", said)
        self.assertEqual(snapshot(self.home), before)  # all or nothing: no file, no *.new, no *.bak
        self.assertEqual(self.sleeps, list(DELAYS))  # tried again, with the pauses of the fetch
        self.assertEqual(self.downloads().count(TRAIN), len(DELAYS) + 1)
        self.assertEqual(self.downloads().count(CONFIG), 1)  # what was verified is kept between tries
        self.assertEqual(sum("Trying again in" in line for line in self.said), len(DELAYS))
        self.failing = {}
        del self.sleeps[:]
        self.assertEqual(self.cli()[0], 0)  # asked again later, it completes
        self.assert_released()

    def test_a_failure_that_passes_is_retried_and_the_repair_completes(self):
        self.edit(CONFIG)
        self.edit(TRAIN)
        self.failing = {TRAIN: [ConnectionResetError("reset by peer"), lambda b: b[: len(b) // 2]]}
        status, said = self.cli()
        self.assertEqual(status, 0)
        self.assertIn("Repaired: 2 file(s)", said)
        self.assertEqual(self.sleeps, list(DELAYS))
        self.assertEqual((self.downloads().count(TRAIN), self.downloads().count(CONFIG)), (3, 1))
        self.assert_released()

    def test_a_folder_that_cannot_be_written_is_reported(self):
        self.edit(TRAIN)
        with mock.patch.object(client.os, "replace", side_effect=PermissionError("read-only")):
            status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn(f"could not write {TRAIN}", said)
        self.assertEqual((self.home / TRAIN).read_bytes(), self.released[TRAIN] + EDIT)

    def test_an_interruption_is_reported_and_leaves_the_files(self):
        self.edit(TRAIN)
        before = snapshot(self.home)
        self.failing = {TRAIN: [KeyboardInterrupt()]}
        status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn("The repair was not done: interrupted", said)
        self.assertEqual(snapshot(self.home), before)


class NewerReleaseTest(RepairCase):
    """The files of this version are no longer served: repairing means installing the release."""

    def setUp(self):
        super().setUp()
        text = self.released["client.py"].decode("utf-8")
        newer = text.replace(f'CLIENT_VERSION = "{client.CLIENT_VERSION}"', 'CLIENT_VERSION = "999.0"')
        self.assertNotEqual(newer, text)
        self.old = dict(self.released)
        self.released = dict(
            self.released,
            **{"client.py": newer.encode("utf-8"), "client.html": self.released["client.html"] + b"<!-- 999 -->\n"},
        )
        self.manifest = manifest_of(self.released, "999.0")

    def test_the_newer_release_is_installed_and_its_client_py_takes_over(self):
        self.edit(TRAIN)
        edited = (self.home / TRAIN).read_bytes()
        with (
            mock.patch.object(client, "_restart_self", side_effect=AssertionError("--repair must not restart")),
            mock.patch.object(client.subprocess, "call", return_value=7) as child,
            mock.patch.object(sys, "argv", ["client.py", "--repair"]),
        ):
            status = client._repair_cli()
        said = " | ".join(self.said)
        self.assertIn(
            f"The signed release is version 999.0, newer than this client ({client.CLIENT_VERSION}): "
            "repairing means installing version 999.0.",
            said,
        )
        child.assert_called_once_with([sys.executable, str(self.home / "client.py"), "--repair"])
        self.assertEqual(status, 7)  # the status of the release's own repair
        for name in ("client.py", "client.html"):  # installed the way an update installs them
            self.assertEqual((self.home / name).read_bytes(), self.released[name])
            self.assertEqual((self.home / (name + ".bak")).read_bytes(), self.old[name])
        self.assertEqual((self.home / TRAIN).read_bytes(), edited)  # the package is for the new client.py to fetch
        self.assertEqual(sorted(self.downloads()), ["client.html", "client.py"])
        self.assertFalse((self.home / SAVED).exists())

    def test_the_function_reports_the_newer_version_and_restarts_nothing(self):
        with mock.patch.object(client, "_restart_self", side_effect=AssertionError("the caller decides")):
            self.assertEqual(client._repair(), (["client.py", "client.html"], "999.0"))

    def test_a_newer_release_that_cannot_be_downloaded_changes_nothing(self):
        before = snapshot(self.home)
        self.failing = {"client.py": [OSError("HTTP 404")] * (len(DELAYS) + 1)}
        status, said = self.cli()
        self.assertEqual(status, 1)
        self.assertIn("could not download client.py and client.html", said)
        self.assertEqual((snapshot(self.home), self.sleeps), (before, list(DELAYS)))


class BackupTest(RepairCase):
    def test_one_generation_is_kept(self):
        self.edit(TRAIN, b"\nFIRST = 1\n")
        client._repair()
        self.edit(TRAIN, b"\nSECOND = 2\n")
        client._repair()
        self.assertEqual(self.backups(), [TRAIN + ".bak"])
        self.assertEqual((self.home / (TRAIN + ".bak")).read_bytes(), self.released[TRAIN] + b"\nSECOND = 2\n")

    def test_a_file_set_aside_survives_the_24_h_clean_up(self):
        """A user file the release does not list is renamed to <name>.bak; the rename keeps its old date, so the
        clean-up of stale copies would delete it at the next round. The set-aside copy is dated when it is made."""
        import time

        mine = "crowdgpt/client/mine.py"
        dev = "crowdgpt/ng/dev_notes.py.bak"
        for name, data in ((mine, b"MY WORK\n"), (dev, b"DEVELOPER BAK\n")):
            (self.home / name).parent.mkdir(parents=True, exist_ok=True)
            (self.home / name).write_bytes(data)
            old = time.time() - 5 * 86400
            os.utime(self.home / name, (old, old))
        self.edit(TRAIN)
        client._repair()
        self.assertEqual((self.home / (mine + ".bak")).read_bytes(), b"MY WORK\n")
        self.assertLess(time.time() - (self.home / (mine + ".bak")).stat().st_mtime, 60)
        hf_cache = client.hf_cache
        with (
            mock.patch.object(client, "CLIENT_FILE", self.home / "client.py"),
            mock.patch.object(hf_cache.storage, "CHECKPOINT_DIR", self.home / "ck"),
            mock.patch.object(hf_cache.upload, "_upload_active", lambda: False),
        ):
            (self.home / "ck").mkdir(exist_ok=True)
            hf_cache.prune_hf_cache()
        self.assertTrue((self.home / (mine + ".bak")).exists(), "the set-aside copy of the user's file was deleted")
        self.assertTrue((self.home / dev).exists(), "a .bak outside crowdgpt/client/ is not the release's to delete")

    def test_the_copies_confuse_nothing(self):
        for name in ("client.py", "client.html", INIT, TRAIN):
            self.edit(name)
        client._repair()
        self.assertEqual(self.backups(), ["client.html.bak", "client.py.bak", INIT + ".bak", TRAIN + ".bak"])
        self.assertFalse(any(n.endswith(".bak") for n in release_files(client)))
        self.assertEqual(client.package_state._package_state(self.home), ("release", ()))  # not compared with anything
        del self.asked[:]
        with mock.patch.object(client, "_install_package", side_effect=AssertionError("the package is complete")):
            (
                client._ensure_package(),
                client.package_state._note_package_state(self.home),
            )  # the next start: nothing to fetch
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS, self.asked), ("release", (), []))
        self.assertEqual(len(self.backups()), 4)  # and a start does not remove them
        # A later fetch of the package (an update) removes its own leftovers and leaves the copies alone.
        (self.home / (CONFIG + ".new")).write_bytes(b"half written\n")
        (self.home / CONFIG).unlink()
        (client._ensure_package(), client.package_state._note_package_state(self.home))
        self.assertEqual(list(self.home.rglob("*.new")), [])
        self.assertEqual(len(self.backups()), 4)
        self.assert_released()

    def test_an_update_of_the_package_makes_no_copies(self):
        # Only a repair keeps copies: the fetch after an update replaces a whole version. No manifest
        # of this version is on disk, so the start checks the files against the signed release.
        self.edit(INIT, b"\n# of the previous release\n")
        (client._ensure_package(), client.package_state._note_package_state(self.home))
        self.assertEqual(self.backups(), [])

    def test_the_folders_that_copy_the_install_do_not_take_the_copies_for_code(self):
        # Docker builds from a context without them, git never shows them as new files, and the
        # only non-Python files in the release are the preview table and its licence.
        self.assertIn("*.bak", (REPO / ".dockerignore").read_text(encoding="utf-8").split())
        self.assertIn("*.bak", (REPO / ".gitignore").read_text(encoding="utf-8").split())
        self.assertEqual(
            {n for n in release_files(client) if not n.endswith(".py")},
            {
                "crowdgpt/client/model/v17_preview.txt",
                "crowdgpt/client/model/v17_preview.LICENSE",
            },
        )


class StateAfterRepairTest(RepairCase):
    def test_the_next_start_reports_release_without_the_network(self):
        self.edit(TRAIN)
        self.edit("client.html")
        self.edit("client.py")
        client.package_state._note_package_state(self.home)
        self.assertEqual(client.package_state.STATE, "unknown")  # no manifest on disk yet
        self.assertEqual(self.cli()[0], 0)
        self.assertEqual((self.home / SAVED).read_bytes(), self.manifest)
        self.assertEqual((self.home / (SAVED + ".sig")).read_text(encoding="ascii").strip(), sign(SEED, self.manifest))
        self.network = False
        del self.asked[:]
        (client._ensure_package(), client.package_state._note_package_state(self.home))
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS, self.asked), ("release", (), []))

    def test_a_dev_install_becomes_a_release(self):
        (self.home / "docs").mkdir()
        (self.home / DOCS).write_bytes(self.manifest)
        (self.home / (DOCS + ".sig")).write_text(sign(SEED, self.manifest) + "\n", encoding="ascii")
        self.edit(TRAIN)
        self.edit(CONFIG)
        (client._ensure_package(), client.package_state._note_package_state(self.home))
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("dev", (CONFIG, TRAIN)))
        self.assertEqual(self.cli()[0], 0)
        (client._ensure_package(), client.package_state._note_package_state(self.home))
        self.assertEqual((client.package_state.STATE, client.package_state.DIFFERS), ("release", ()))


class NeverUnaskedTest(RepairCase):
    """Nothing repairs itself: a start leaves every differing file as it is."""

    def test_a_start_without_repair_rewrites_nothing(self):
        (self.home / "docs").mkdir()
        (self.home / DOCS).write_bytes(self.manifest)
        (self.home / (DOCS + ".sig")).write_text(sign(SEED, self.manifest) + "\n", encoding="ascii")
        for name in ("client.py", "client.html", CONFIG, TRAIN):
            self.edit(name)
        before = snapshot(self.home)
        with (
            mock.patch.object(client, "_repair", side_effect=AssertionError("a start must not repair")),
            mock.patch.object(client, "_install_package", side_effect=AssertionError("a start must not fetch")),
        ):
            for _ in range(2):
                (client._ensure_package(), client.package_state._note_package_state(self.home))
        self.assertEqual((client.package_state.STATE, len(client.package_state.DIFFERS)), ("dev", 4))
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(self.asked, [])

    def test_only_the_flag_and_the_dashboard_action_call_the_repair(self):
        from support.client_files import client_source

        calls = re.findall(r"^.*\b_repair(?:_cli)?\(.*$", client_source(), re.MULTILINE)
        calls = [c.strip() for c in calls if not c.lstrip().startswith(("def ", "#", '"""'))]
        self.assertEqual(len(calls), 4, calls)
        self.assertTrue(any(c.startswith("restored, newer = _repair()") for c in calls))  # inside _repair_cli
        self.assertTrue(any(c.startswith("sys.exit(_repair_cli())") for c in calls))  # client.py, on --repair
        self.assertTrue(any(c.startswith("sys.exit(launcher._repair_cli())") for c in calls))  # cli.py, on --repair
        self.assertTrue(any(c.startswith("restored, newer = launcher._repair(") for c in calls))  # Api.repair
        source = (REPO / "client.py").read_text(encoding="utf-8")
        gate = 'and _cli_option("--repair", 5) is not None'
        self.assertEqual(source.count(gate), 1)
        self.assertIn('if (\n    __name__ == "__main__"\n    ' + gate, source)
        self.assertLess(source.index(gate), source.index("\n_ensure_package()\n"))  # before the package is imported

    def test_the_flag_is_declared_and_reaches_the_repair(self):
        self.assertTrue(tcr._parse("--repair").repair)
        self.assertFalse(tcr._parse().repair)
        with (
            mock.patch.object(sys, "argv", ["client.py", "--repair"]),
            mock.patch.object(client, "_repair_cli", return_value=3) as repair,
            self.assertRaises(SystemExit) as stop,
        ):
            client.cli.main()
        self.assertEqual(stop.exception.code, 3)
        repair.assert_called_once_with()


# A `requests` for the child process: it serves the release from a folder, and anything else is "no network".
_FAKE_REQUESTS = """
import os
ROOT = os.environ["CROWDGPT_TEST_RELEASE"]
class _Response:
    def __init__(self, body): self.content = body; self.text = body.decode("utf-8")
    def raise_for_status(self): pass
def get(url, timeout=None, **kw):
    prefix = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/"
    if not url.startswith(prefix): raise OSError("no network in this test: " + url)
    with open(os.path.join(ROOT, url[len(prefix):]), "rb") as f: return _Response(f.read())
"""


class RealCommandTest(unittest.TestCase):
    """`python client.py --repair` as a volunteer runs it, in a process of its own."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-repair-cmd-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.home, self.release, self.stubs = self.tmp / "install", self.tmp / "release", self.tmp / "stubs"
        for folder in (self.home, self.release / "docs", self.stubs):
            folder.mkdir(parents=True)
        copy_client(self.home)
        shutil.copy(REPO / "client.html", self.home)
        # The client of this test trusts the throwaway key; the release is made of exactly its files.
        src = (self.home / "client.py").read_text(encoding="utf-8")
        src, n = re.subn(
            r"UPDATE_PUBKEYS = \[.*?\]", f'UPDATE_PUBKEYS = ["{PUBLIC_KEY}"]', src, count=1, flags=re.DOTALL
        )
        self.assertEqual(n, 1)
        (self.home / "client.py").write_bytes(
            src.encode("utf-8")
        )  # LF as signed: write_text would write CRLF on Windows, which no download hash matches
        self.names = ("client.py", "client.html") + release_files(client)
        self.released = {n: (self.home / n).read_bytes() for n in self.names}
        for name, data in self.released.items():
            (self.release / name).parent.mkdir(parents=True, exist_ok=True)
            (self.release / name).write_bytes(data)
        manifest = manifest_of(self.released, client.CLIENT_VERSION)
        (self.release / "docs/version.txt").write_bytes(manifest)
        (self.release / "docs/version.txt.sig").write_text(sign(SEED, manifest) + "\n", encoding="ascii")
        (self.stubs / "requests.py").write_text(_FAKE_REQUESTS, encoding="utf-8")
        # Importing the package would need torch: a stub that fails loudly shows that --repair never gets there.
        (self.stubs / "torch.py").write_text(
            'raise SystemExit("torch was imported: --repair went past the repair")\n', encoding="utf-8"
        )

    def run_client(self, *argv):
        env = {k: v for k, v in os.environ.items() if not k.startswith("CROWDGPT_")}
        env.update(PYTHONPATH=str(self.stubs), CROWDGPT_TEST_RELEASE=str(self.release), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run(
            [sys.executable, str(self.home / "client.py"), *argv],
            cwd=self.tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def test_a_package_that_cannot_be_imported_is_repaired(self):
        (self.home / INIT).write_bytes(b"\x00\xff this is not python (((\n")  # what a failed disk or a bad sync leaves
        (self.home / "crowdgpt/__init__.py").write_bytes(b"raise RuntimeError('damaged')\n")
        (self.home / TRAIN).unlink()
        with open(self.home / "client.html", "ab") as f:
            f.write(b"<!-- damaged -->\n")
        done = self.run_client("--repair")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout, "")
        self.assertIn("[repair] Reading the signed release.", done.stderr)
        self.assertIn(
            f"[repair] Repaired: 4 file(s) restored from the signed release {client.CLIENT_VERSION} "
            f"(client.html, crowdgpt/__init__.py, {INIT}, {TRAIN})",
            done.stderr,
        )
        self.assertNotIn("[update]", done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        for n in self.names:
            self.assertEqual((self.home / n).read_bytes(), self.released[n], n)
        self.assertEqual(
            sorted(p.name for p in self.home.rglob("*.bak")), ["__init__.py.bak", "__init__.py.bak", "client.html.bak"]
        )  # client.py was not damaged: it is not copied over its own .bak
        again = self.run_client("--repair")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("[repair] Nothing to repair", again.stderr)

    def test_without_a_release_the_command_fails_plainly_and_changes_nothing(self):
        (self.home / INIT).write_bytes(b"not python (((\n")
        before = snapshot(self.home)
        shutil.rmtree(self.release)
        done = self.run_client("--repair")
        self.assertEqual(done.returncode, 1)
        self.assertIn("[repair] The repair was not done: the signed release could not be read", done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertEqual(snapshot(self.home), before)

    def test_the_abbreviation_argparse_accepts_is_recognised_too(self):
        (self.home / TRAIN).unlink()
        done = self.run_client("--rep")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("Repaired: 1 file(s)", done.stderr)


if __name__ == "__main__":
    unittest.main()
