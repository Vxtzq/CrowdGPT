"""One update, repair or install writes client files at a time.

Every ordering here is chosen with events, never with sleeps: a thread is held inside the operation under test
(on a download, or on the replace of a file) while another one tries, and the test says what each of them got.

    python -m unittest discover -s tests -p test_update_lock.py -v
"""

import hashlib
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from support import release_signing
from support.stub_client import client

CODE = 'CLIENT_VERSION = "99.0"\nprint("new")\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__ new</html>"
HP, HH = hashlib.sha256(CODE.encode()).hexdigest(), hashlib.sha256(HTML.encode()).hexdigest()
MANIFEST = f"99.0\nsha256_clientpy: {HP}\nsha256_clienthtml: {HH}\n".encode()
HANDOFF = client.PENDING_FILE
WAIT = 10


class Resp:
    def __init__(self, body):
        self.content = body if isinstance(body, bytes) else body.encode()
        self.text = self.content.decode()
        self.status_code = 200

    def raise_for_status(self):
        pass


class _Home(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lock-")).resolve()
        self.addCleanup(shutil.rmtree, self.home, True)
        (self.home / "client.py").write_bytes(b"OLD client.py\n")
        (self.home / "client.html").write_bytes(b"OLD client.html\n")
        for p in (
            mock.patch.object(client, "__file__", str(self.home / "client.py")),
            mock.patch.object(client, "_LAST_REFUSAL", ""),
            mock.patch.object(client, "UPDATE_PUBKEYS", [release_signing.PUBLIC_KEY]),
        ):
            p.start()
            self.addCleanup(p.stop)

    def files(self):
        return {
            p.relative_to(self.home).as_posix(): p.read_bytes() for p in sorted(self.home.rglob("*")) if p.is_file()
        }

    def lock_is_free(self):
        got = []
        t = threading.Thread(
            target=lambda: got.append(client._UPDATE_LOCK.acquire(blocking=False)) or client._UPDATE_LOCK.release()
        )
        t.start()
        t.join(WAIT)
        return got == [True]

    def _in_thread(self, fn, results, name):
        def run():
            results[name] = fn()

        t = threading.Thread(target=run, name=name, daemon=True)
        t.start()
        return t


class TwoInstalls(_Home):
    NEW = (CODE, HTML, (MANIFEST, "sig"))

    def test_the_second_install_is_refused_while_the_first_writes(self):
        inside, proceed, results = threading.Event(), threading.Event(), {}
        real_replace = os.replace

        def replace(src, dst, *a, **k):  # T is held on its first replace; U runs meanwhile
            if threading.current_thread().name == "T" and str(src).endswith("client.py.new"):
                inside.set()
                self.assertTrue(proceed.wait(WAIT))
            return real_replace(src, dst, *a, **k)

        with mock.patch.object(client.os, "replace", replace), self.assertLogs("client", level="INFO") as logs:
            t = self._in_thread(lambda: client._apply_update(self.NEW), results, "T")
            self.assertTrue(inside.wait(WAIT))
            u = self._in_thread(lambda: client._apply_update(self.NEW), results, "U")
            u.join(WAIT)
            self.assertFalse(u.is_alive(), "the second install must not wait")
            self.assertIs(results.get("U"), False)
            self.assertIn("already in progress", client._LAST_REFUSAL)
            proceed.set()
            t.join(WAIT)
        self.assertIs(results["T"], True)
        self.assertTrue(any("an update is already in progress; nothing done" in l for l in logs.output), logs.output)
        files = self.files()
        self.assertEqual((files["client.py"], files["client.html"]), (CODE.encode(), HTML.encode()))
        self.assertEqual(files[HANDOFF], MANIFEST)
        self.assertEqual(files[HANDOFF + ".sig"], b"sig\n")
        self.assertEqual(files["client.py.bak"], b"OLD client.py\n")
        self.assertTrue(self.lock_is_free())

    def test_two_checks_at_once_download_and_install_once(self):
        in_get, proceed, results, gets = threading.Event(), threading.Event(), {}, []

        def get(url, **k):
            gets.append((threading.current_thread().name, url.rsplit("/", 1)[-1]))
            if threading.current_thread().name == "T" and len(gets) == 1:
                in_get.set()
                self.assertTrue(proceed.wait(WAIT))
            if url.endswith(".sig"):
                return Resp("sig")
            if url.endswith("version.txt"):
                return Resp(MANIFEST)
            return Resp(HTML if url.endswith(".html") else CODE)

        with (
            mock.patch.object(client.requests, "get", get),
            mock.patch.object(client, "_verify_manifest", lambda *a, **k: True),
            self.assertLogs("client", level="INFO"),
        ):
            t = self._in_thread(client.check_for_update, results, "T")
            self.assertTrue(in_get.wait(WAIT))
            u = self._in_thread(client.check_for_update, results, "U")
            u.join(WAIT)
            self.assertFalse(u.is_alive())
            self.assertIs(results["U"], False)
            self.assertEqual([n for n, _ in gets], ["T"], "the refused check downloads nothing")
            proceed.set()
            t.join(WAIT)
        self.assertIs(results["T"], True)
        self.assertEqual(
            sorted(u for _, u in gets), sorted(["version.txt", "version.txt.sig", "client.py", "client.html"])
        )
        self.assertEqual(self.files()[HANDOFF], MANIFEST)
        self.assertTrue(self.lock_is_free())

    def test_the_lock_is_free_again_after_a_failure(self):
        with (
            mock.patch.object(client.os, "replace", side_effect=OSError("disk full")),
            self.assertLogs("client", level="ERROR"),
        ):
            self.assertFalse(client._apply_update(self.NEW))
        self.assertTrue(self.lock_is_free())

    def test_the_same_thread_can_nest(self):
        # check_for_update holds the lock and installs through _apply_update, which takes it again.
        with mock.patch.object(client, "_newer_release", return_value=("99.0", self.NEW)):
            self.assertTrue(client.check_for_update())
        self.assertTrue(self.lock_is_free())


class TheHandoffIsOnlyUndoneByTheCallThatWroteIt(_Home):
    NEW = (CODE, HTML, (MANIFEST, "sig"))

    def _winner(self):
        self.assertTrue(client._apply_update(self.NEW))
        return self.files()

    def test_a_call_that_fails_before_the_handoff_leaves_the_winners_alone(self):
        before = self._winner()
        replace = os.replace

        def failing(src, dst, *a, **k):
            if str(src).endswith(".new") and not str(dst).endswith(("release-pending.txt", "release-pending.txt.sig")):
                raise OSError("disk full")
            return replace(src, dst, *a, **k)

        (self.home / "client.py").write_bytes(b"changed again\n")  # so that this call has something to write
        with mock.patch.object(client.os, "replace", failing), self.assertLogs("client", level="ERROR"):
            self.assertFalse(client._apply_update(self.NEW))
        after = self.files()
        self.assertEqual((after[HANDOFF], after[HANDOFF + ".sig"]), (before[HANDOFF], before[HANDOFF + ".sig"]))

    def test_a_call_that_fails_at_the_handoff_puts_the_previous_one_back(self):
        old = (b"old manifest", "old sig")
        self.assertTrue(client._keep_manifest(self.home, HANDOFF, old))
        with (
            mock.patch.object(
                client, "_keep_manifest", lambda *a, **k: (self.home / HANDOFF).write_bytes(b"half") and False
            ),
            self.assertLogs("client", level="ERROR"),
        ):
            self.assertFalse(client._apply_update(self.NEW))
        self.assertEqual((self.home / HANDOFF).read_bytes(), b"old manifest")
        self.assertEqual((self.home / "client.py").read_bytes(), b"OLD client.py\n")

    def test_a_failure_with_no_earlier_handoff_leaves_none(self):
        with (
            mock.patch.object(
                client, "_keep_manifest", lambda *a, **k: (self.home / HANDOFF).write_bytes(b"half") and False
            ),
            self.assertLogs("client", level="ERROR"),
        ):
            self.assertFalse(client._apply_update(self.NEW))
        self.assertFalse((self.home / HANDOFF).exists())


class UpdateDuringARepair(_Home):
    def test_an_update_is_refused_while_a_repair_runs_and_the_repair_is_refused_during_an_update(self):
        in_repair, proceed, results = threading.Event(), threading.Event(), {}

        def fetch():
            in_repair.set()
            self.assertTrue(proceed.wait(WAIT))
            return (None, None, None)  # the repair then stops: no release

        gets = []
        with (
            mock.patch.object(client, "_fetch_remote_version", fetch),
            mock.patch.object(client.requests, "get", lambda *a, **k: gets.append(a) or Resp("")),
            self.assertLogs("client", level="INFO"),
        ):

            def repair():
                try:
                    return client._repair(lambda text: None)
                except RuntimeError as e:
                    return e

            t = self._in_thread(repair, results, "repair")
            self.assertTrue(in_repair.wait(WAIT))
            self.assertIs(client.check_for_update(), False)  # Update now, during the repair
            self.assertIs(client._apply_update(("x", "y")), False)
            self.assertEqual(gets, [], "the refused check downloaded nothing")
            self.assertIn("already in progress", client._LAST_REFUSAL)
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                client._repair()  # a second repair
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                client._install_package(self.home, {})
            proceed.set()
            t.join(WAIT)
        self.assertIsInstance(results["repair"], RuntimeError)
        self.assertEqual(self.files(), {"client.py": b"OLD client.py\n", "client.html": b"OLD client.html\n"})
        self.assertTrue(self.lock_is_free())

    def test_a_repair_is_refused_during_an_update(self):
        inside, proceed, results = threading.Event(), threading.Event(), {}
        real_replace = os.replace

        def replace(src, dst, *a, **k):
            if threading.current_thread().name == "T":
                inside.set()
                self.assertTrue(proceed.wait(WAIT))
            return real_replace(src, dst, *a, **k)

        with mock.patch.object(client.os, "replace", replace), self.assertLogs("client", level="INFO"):
            t = self._in_thread(lambda: client._apply_update((CODE, HTML, (MANIFEST, "sig"))), results, "T")
            self.assertTrue(inside.wait(WAIT))
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                client._repair()
            proceed.set()
            t.join(WAIT)
        self.assertIs(results["T"], True)


class TheFileListOfTheReleaseThatWasRead(unittest.TestCase):
    def test_it_comes_from_the_manifest_the_release_carries(self):
        pins = {"crowdgpt/client/a.py": "c" * 64}
        manifest = release_signing.manifest_bytes(client, "99.0", pins)
        release = client._Release(("99.0", "a" * 64, "b" * 64), (manifest, "sig"))
        with (
            mock.patch.dict(client._REMOTE_EXTRA, {"other.py": "d" * 64}, clear=True),
            mock.patch.object(client, "_REMOTE_ROOTS", ["other/"]),
        ):
            files, roots = client._release_files(release)
            self.assertEqual(files, pins)
            self.assertEqual(roots, list(release_signing.ROOTS))
            self.assertEqual(
                client._release_files(("99.0", "a" * 64, "b" * 64)), ({"other.py": "d" * 64}, ["other/"])
            )  # no manifest: the globals


class TheAppRespectsARunningRepair(unittest.TestCase):
    def setUp(self):
        lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False))
        self.addCleanup(lock.release)

    def test_between_rounds_the_policy_change_and_the_warmup_do_nothing(self):
        from types import SimpleNamespace

        with (
            mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"),
            mock.patch.object(client, "_newer_release") as newer,
            mock.patch.object(client, "check_for_update") as check,
            mock.patch.object(client.upload, "_upload_active", lambda: False),
            mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None),
        ):
            client.update_policy._check_updates_between_rounds(lambda *a: None)
            client.hw_warmup._hw_warmup(SimpleNamespace(emit=lambda *a: None, thread=None), True)
        newer.assert_not_called()
        check.assert_not_called()

    def test_update_now_says_so(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        said = []
        api.emit = lambda ev, data=None: said.append(data)
        api.no_update = False
        api.thread = None
        with mock.patch.object(client, "check_for_update") as check:
            api.update_now()
        check.assert_not_called()
        self.assertEqual(said, ["Update refused: a repair is running."])


if __name__ == "__main__":
    unittest.main()
