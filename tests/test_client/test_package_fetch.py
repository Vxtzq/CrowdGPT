"""What `_ensure_package` does when fetching the package fails.

The previous client has already replaced itself by this client.py when the package is fetched, so
a failure here must never need a repair by hand. These tests put a fake signed release behind
`requests.get` (manifest, signature and files), break it in the ways a network breaks, and check:

  - the fetch is tried again with pauses, and files that were verified are not downloaded twice;
  - when it gives up, nothing unverified is on disk and the message says a later start retries;
  - a later start (network back, release consistent again, or after a kill while writing) finishes
    the install by itself, downloading only what is still missing;
  - a file that does not match the signed hash is refused however often it is served;
  - a release that moved on to a newer version installs that version's client.py instead.

Standard library only, no network. client.py is loaded through the stubbed loader in support.
"""
import hashlib
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr  # noqa: E402
from support.client_files import REPO  # noqa: E402
from support.release_signing import OTHER_SEED, PUBLIC_KEY, keep_release, kept_version, manifest_bytes, release_files, sign, signed_release  # noqa: E402

client = tcr.client   # the loader's temporary folder is removed by the loader's own atexit hook

DELAYS = (1, 2, 3)
REAL_FETCH, REAL_DELAYS = client._fetch_remote_version, client._PACKAGE_RETRY_DELAYS


class Killed(BaseException):
    """Stands for the process dying: nothing in client.py catches it."""


def in_this_thread(sleep):
    """`sleep` for the calling thread, the real one for the others. client.time is the time module of the whole
    process, so a thread left by another test (the window's icon retry on Windows) would be counted too."""
    mine, real = threading.get_ident(), client.time.sleep
    return lambda s: (sleep if threading.get_ident() == mine else real)(s)


class FetchCase(unittest.TestCase):
    """A fake install folder and a fake release served through `requests.get`."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-fetch-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.names = list(release_files(client))
        self.served = {n: (REPO / n).read_bytes().replace(b"\r\n", b"\n") for n in self.names}
        self.pins = {n: hashlib.sha256(b).hexdigest() for n, b in self.served.items()}
        self.remote_version = client.CLIENT_VERSION
        self.manifest_up = True
        self.requests = []          # every URL asked for, in order
        self.broken = {}              # file name -> list of failures, one consumed per request
        self.sleeps = []
        saved = (dict(client._REMOTE_EXTRA), list(client._REMOTE_MANIFEST))
        def restore():
            client._REMOTE_EXTRA.clear(); client._REMOTE_EXTRA.update(saved[0]); client._REMOTE_MANIFEST[:] = saved[1]
        self.addCleanup(restore)

        def fetch():
            self.requests.append("manifest")
            if not self.manifest_up:
                del client._REMOTE_MANIFEST[:]
                return None, None, None
            return signed_release(client, self.remote_version, dict(self.pins))

        def get(url, timeout=None):
            name = url[len(client.PACKAGE_URL):]
            self.requests.append(name)
            failure = self.broken[name].pop(0) if self.broken.get(name) else None
            if isinstance(failure, BaseException): raise failure              # reset, DNS, timeout
            if isinstance(failure, int):                                      # HTTP status
                return mock.Mock(content=b"error", raise_for_status=mock.Mock(side_effect=OSError(f"HTTP {failure}")))
            body = self.served[name] if failure is None else failure(self.served[name])   # e.g. a truncated body
            return mock.Mock(content=body, raise_for_status=lambda: None)

        for target, attr, new in ((client, "__file__", str(self.home / "client.py")),
                                  (client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
                                  (client, "_PACKAGE_RETRY_DELAYS", DELAYS),
                                  (client, "_fetch_remote_version", fetch),
                                  (client.requests, "get", get),
                                  (client.time, "sleep", in_this_thread(self.sleeps.append))):
            p = mock.patch.object(target, attr, new)
            p.start(); self.addCleanup(p.stop)
        # These starts follow an update: the previous client handed this version over.
        keep_release(client, self.home, client.CLIENT_VERSION, self.pins, name=client.PENDING_FILE)
        self.pending = sorted([client.PENDING_FILE, client.PENDING_FILE + ".sig"])

    def downloads(self, name=None):
        return [r for r in self.requests if r != "manifest" and name in (None, r)]

    def on_disk(self):
        return sorted(p.relative_to(self.home).as_posix() for p in self.home.rglob("*") if p.is_file())

    def assert_installed(self):
        kept = [client.RELEASE_FILE, client.RELEASE_FILE + ".sig"]           # the record of the release
        self.assertEqual(self.on_disk(), sorted(self.names + kept))           # and no *.new, nothing else
        for n in self.names:
            self.assertEqual((self.home / n).read_bytes(), self.served[n], n)
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)

    def assert_gives_up(self, regex):
        with self.assertRaisesRegex(RuntimeError, regex) as cm:
            client._ensure_package()
        self.assertRegex(str(cm.exception), "Nothing needs to be repaired: start the client again")
        self.assertEqual(self.sleeps, list(DELAYS))
        return cm.exception


class OptionalWheelsTest(FetchCase):
    def test_normal_start_requires_consent_and_verified_release(self):
        from crowdgpt.client.core import gpu_extras
        import os
        with mock.patch.object(gpu_extras, "provision") as install, \
                mock.patch.object(gpu_extras, "needs_setup", return_value=True) as missing, \
                mock.patch.object(client, "_is_release_install", return_value=True) as signed, \
                mock.patch.object(client.sys, "argv", ["client.py"]), \
                mock.patch.dict(os.environ, CROWDGPT_NO_UPDATE="", CROWDGPT_UPDATE_POLICY="", CROWDGPT_AUTO_FLA=""):
            client._finish_gpu_update(self.home, startup=True)
            policy = self.home / "checkpoints" / "update_policy.json"
            policy.parent.mkdir(exist_ok=True)
            policy.write_text('{"mode":"ask"}')
            client._finish_gpu_update(self.home, startup=True)
            missing.assert_not_called()
            policy.write_text('{"mode":"auto"}')
            client._finish_gpu_update(self.home, startup=True)
            install.assert_called_once_with(self.home, client._package_progress, client._update_say, startup=True)
            install.reset_mock()
            os.environ["CROWDGPT_UPDATE_POLICY"] = "ask"
            client._finish_gpu_update(self.home, startup=True)
            install.assert_not_called()
            os.environ["CROWDGPT_AUTO_FLA"] = "1"
            client._finish_gpu_update(self.home, startup=True)
            install.assert_called_once()
            install.reset_mock()
            signed.return_value = False
            client._finish_gpu_update(self.home, startup=True)
            signed.return_value = True
            os.environ["CROWDGPT_UPDATE_POLICY"] = "off"
            client._finish_gpu_update(self.home, startup=True)
            os.environ["CROWDGPT_UPDATE_POLICY"] = "auto"
            for arg in ("--version", "--register", "--login", "--no-update", "--doctor", "--dry-run",
                        "--help", "--repair", "--backend=cpu", "--backend=rs-rocm", "--backend=burn-cuda"):
                with mock.patch.object(client.sys, "argv", ["client.py", arg]):
                    client._finish_gpu_update(self.home, startup=True)
            install.assert_not_called()
            missing.return_value = False
            signed.reset_mock()
            client._finish_gpu_update(self.home, startup=True)
            signed.assert_not_called()

    def test_only_a_signed_handoff_runs_the_hook_once_after_saving(self):
        def finish(base):
            # Windows runners may expose the same temp directory via an 8.3 alias.
            self.assertTrue(base.samefile(self.home))
            self.assert_installed()
        with mock.patch.object(client, "__name__", "__main__"), mock.patch.object(
                client, "_finish_gpu_update", side_effect=finish) as hook:
            client._ensure_package()
            client._ensure_package()
        hook.assert_called_once()

    def test_no_hook_on_a_package_fetch_without_handoff(self):
        for f in self.pending:
            (self.home / f).unlink()
        with mock.patch.object(client, "__name__", "__main__"), mock.patch.object(client, "_finish_gpu_update") as hook:
            client._ensure_package()
        self.assert_installed()
        hook.assert_not_called()

    def test_optional_install_failure_cannot_retry_or_fail_the_signed_update(self):
        import subprocess
        from crowdgpt.client.core import gpu_extras
        with mock.patch.object(client, "__name__", "__main__"), mock.patch.object(client.sys, "argv", ["client.py"]), \
                mock.patch.object(client, "_is_release_install", return_value=True), \
                mock.patch.object(client, "_updates_turned_off", return_value=False), \
                mock.patch.object(gpu_extras, "provision", side_effect=subprocess.TimeoutExpired("pip", 180)) as install:
            client._ensure_package()
        install.assert_called_once()
        self.assert_installed()
        self.assertEqual(self.sleeps, [])

    def test_policy_backend_and_release_checks_run_before_probe(self):
        from crowdgpt.client.core import gpu_extras
        with mock.patch.object(gpu_extras, "provision") as install, \
                mock.patch.object(client, "_is_release_install", return_value=True) as signed:
            for args in (["--backend=cpu"], ["--backend", "burn-cuda"], ["--no-update"], ["--help"]):
                with mock.patch.object(client.sys, "argv", ["client.py", *args]):
                    client._finish_gpu_update(self.home)
            with mock.patch.object(client.sys, "argv", ["client.py"]):
                signed.return_value = False
                client._finish_gpu_update(self.home)
        install.assert_not_called()


class ManifestUnreachableTest(FetchCase):
    def test_no_manifest_is_retried_then_reported_and_leaves_nothing(self):
        self.manifest_up = False
        self.assert_gives_up("signed release could not be read")
        self.assertEqual(self.requests, ["manifest"] * (len(DELAYS) + 1))
        self.assertEqual(self.on_disk(), self.pending)

    def test_the_next_start_installs_once_the_manifest_is_back(self):
        self.manifest_up = False
        self.assert_gives_up("could not be read")
        self.manifest_up = True
        client._ensure_package()
        self.assert_installed()

    def test_a_manifest_that_comes_back_during_the_wait_is_used(self):
        self.manifest_up = False
        def sleep(s):
            self.sleeps.append(s)
            if len(self.sleeps) == 2: self.manifest_up = True
        with mock.patch.object(client.time, "sleep", in_this_thread(sleep)):
            client._ensure_package()
        self.assertEqual(self.sleeps, list(DELAYS[:2]))
        self.assert_installed()

    def test_network_errors_of_the_real_manifest_fetch_are_survived(self):
        # The real _fetch_remote_version on top of a transport that fails as DNS, timeout and refusal do.
        for error in (OSError("Name or service not known"), TimeoutError("timed out"), ConnectionResetError("reset")):
            with self.subTest(error=error):
                del self.sleeps[:]
                asked = []
                def get(url, timeout=None):
                    asked.append(url); raise error
                with mock.patch.object(client.requests, "get", get), \
                     mock.patch.object(client, "_fetch_remote_version", REAL_FETCH):
                    self.assert_gives_up("signed release could not be read")
                self.assertEqual(asked, [client.VERSION_URL] * (len(DELAYS) + 1))
                self.assertEqual(self.on_disk(), self.pending)

    def test_a_signature_refusal_from_the_real_fetch_reports_refusal_not_network(self):
        body = manifest_bytes(client, "99.0", self.pins)
        bad_sig = sign(OTHER_SEED, body).encode("ascii")
        def get(url, timeout=None):
            data = bad_sig if url == client.VERSION_SIG_URL else body
            return mock.Mock(content=data, text=data.decode("utf-8"), raise_for_status=lambda: None)
        with mock.patch.object(client.requests, "get", get), \
             mock.patch.object(client, "_fetch_remote_version", REAL_FETCH), \
             mock.patch.object(client, "_LAST_REFUSAL", ""), \
             self.assertLogs("client", level="WARNING"):
            with self.assertRaises(RuntimeError) as cm:
                client._ensure_package()
        msg = str(cm.exception)
        self.assertIn("was refused", msg)
        self.assertIn("signature", msg)
        self.assertIn("Download the latest CrowdGPT release", msg)
        self.assertNotIn("no network", msg)
        self.assertEqual(self.sleeps, list(DELAYS))
        self.assertEqual(self.on_disk(), self.pending)

    def test_empty_pubkeys_refusal_reports_signature_action_not_network(self):
        with mock.patch.object(client, "UPDATE_PUBKEYS", []), \
             mock.patch.object(client, "_fetch_remote_version", REAL_FETCH), \
             mock.patch.object(client, "_LAST_REFUSAL", ""), \
             self.assertLogs("client", level="WARNING"):
            with self.assertRaises(RuntimeError) as cm:
                client._ensure_package()
        msg = str(cm.exception)
        self.assertIn("no update key", msg)
        self.assertIn("Download the latest CrowdGPT release", msg)
        self.assertEqual(client._update_reason_key(msg), "reason_signature")

    def test_stale_last_refusal_does_not_leak_into_a_plain_missing_release(self):
        self.manifest_up = False
        with mock.patch.object(client, "_LAST_REFUSAL", "the signature of the release manifest does not verify with the keys in client.py"):
            e = self.assert_gives_up("signed release could not be read")
        self.assertNotIn("was refused", str(e))


class DownloadFailureTest(FetchCase):
    def test_a_failure_part_way_is_retried_without_downloading_the_rest_again(self):
        victim = self.names[69]                                               # the 70th file
        failures = {"HTTP 500": 500, "HTTP 404": 404, "connection reset": ConnectionResetError("reset by peer"),
                    "timeout": TimeoutError("read timed out"), "truncated body": lambda b: b[:len(b) // 2],
                    "empty body": lambda b: b""}
        for label, failure in failures.items():
            with self.subTest(failure=label):
                shutil.rmtree(self.home / "crowdgpt", ignore_errors=True)
                del self.requests[:], self.sleeps[:]
                self.broken = {victim: [failure, failure]}
                client._ensure_package()
                self.assertEqual(self.sleeps, list(DELAYS[:2]))
                self.assertEqual(len(self.downloads(victim)), 3)
                others = [n for n in self.downloads() if n != victim]
                self.assertEqual(sorted(others), sorted(n for n in self.names if n != victim))   # each exactly once
                self.assert_installed()

    def test_a_failure_that_lasts_writes_nothing_and_the_next_start_recovers(self):
        victim = self.names[69]
        self.broken = {victim: [503] * (len(DELAYS) + 1)}
        e = self.assert_gives_up("could not download " + victim)
        self.assertIn("HTTP 503", str(e))
        self.assertEqual(self.on_disk(), self.pending)                                  # all or nothing: no file, no *.new
        del self.requests[:], self.sleeps[:]
        client._ensure_package()                                              # the next start
        self.assertEqual(self.sleeps, [])
        self.assert_installed()

    def test_a_truncated_body_is_never_written(self):
        victim = self.names[69]
        self.broken = {victim: [lambda b: b[:-1]] * (len(DELAYS) + 1)}
        self.assert_gives_up(victim + " does not match the hash in the signed release")
        self.assertEqual(self.on_disk(), self.pending)


class InterruptedWriteTest(FetchCase):
    def kill_after(self, count):
        """Run until `count` files have been renamed into place, then die holding a written *.new."""
        real, done = client.os.replace, []
        def replace(src, dst):
            if len(done) == count: raise Killed()
            done.append(str(dst)); real(src, dst)
        with mock.patch.object(client.os, "replace", replace):
            with self.assertRaises(Killed):
                client._ensure_package()
        return done

    def test_a_kill_while_writing_is_finished_by_the_next_start(self):
        written = self.kill_after(40)
        self.assertEqual(len(written), 40)
        self.assertEqual(len(list(self.home.rglob("*.new"))), 1)              # the file being written
        self.assertIsNone(kept_version(client, self.home))                    # the manifest comes last
        del self.requests[:]
        client._ensure_package()
        self.assertEqual(len(self.downloads()), len(self.names) - 40)         # what was written is not fetched again
        self.assertEqual(self.sleeps, [])
        self.assert_installed()

    def test_a_kill_just_before_the_manifest_is_kept_is_finished_by_the_next_start(self):
        self.kill_after(len(self.names))                                      # every file, but no record of the release
        self.assertIsNone(kept_version(client, self.home))
        del self.requests[:]
        client._ensure_package()
        self.assertEqual(self.downloads(), [])                                # the files are already the signed ones
        self.assert_installed()

    def test_a_kill_over_an_older_package_is_finished_by_the_next_start(self):
        for n in self.names:                                                  # the package of the previous release
            (self.home / n).parent.mkdir(parents=True, exist_ok=True)
            (self.home / n).write_bytes(b"# old\n")
        keep_release(client, self.home, "0.1", {n: hashlib.sha256(b"# old\n").hexdigest() for n in self.names})
        self.kill_after(40)
        self.assertTrue((self.home / client.RELEASE_FILE).read_bytes().startswith(b"0.1\n"))   # still the old record
        self.assertIsNone(kept_version(client, self.home))
        client._ensure_package()
        self.assert_installed()

    def test_an_update_keeps_edited_files_as_bak(self):
        # A dev build's "Update now": the previous release is kept, one of its files was edited by hand.
        old = {n: hashlib.sha256(b"# old\n").hexdigest() for n in self.names}
        for n in self.names:
            (self.home / n).parent.mkdir(parents=True, exist_ok=True)
            (self.home / n).write_bytes(b"# old\n")
        keep_release(client, self.home, "0.1", old)
        edited, plain = self.names[3], self.names[5]
        (self.home / edited).write_bytes(b"# my uncommitted work\n")
        client._ensure_package()
        self.assertEqual((self.home / (edited + ".bak")).read_bytes(), b"# my uncommitted work\n")
        self.assertFalse((self.home / (plain + ".bak")).exists())
        self.assertEqual((self.home / edited).read_bytes(), self.served[edited])

    def test_leftovers_are_not_trusted_and_are_removed(self):
        half, stale, orphan = self.names[3], self.names[5], "crowdgpt/client/core/gone_module.py.new"
        for name, data in ((half, self.served[half][:10]), (stale + ".new", b"import os  # not what was signed\n"),
                           (orphan, b"raise SystemExit\n")):
            (self.home / name).parent.mkdir(parents=True, exist_ok=True)
            (self.home / name).write_bytes(data)
        client._ensure_package()
        self.assertEqual(sorted(self.downloads()), sorted(self.names))        # the half-written file too
        self.assert_installed()                                               # no *.new left, contents as signed


class ReleaseOutOfStepTest(FetchCase):
    def test_files_newer_than_the_manifest_are_refused_until_both_agree(self):
        victim = self.names[69]
        signed = self.served[victim]
        self.served[victim] = signed + b"# pushed after the manifest was signed\n"
        self.assert_gives_up(victim + " does not match the hash")
        self.assertEqual(len(self.downloads(victim)), len(DELAYS) + 1)
        self.assertEqual(self.on_disk(), self.pending)
        self.served[victim] = signed                                          # or the manifest catches up: same thing
        del self.sleeps[:]
        client._ensure_package()
        self.assert_installed()

    def test_a_manifest_newer_than_the_files_is_refused_until_both_agree(self):
        victim = self.names[69]
        self.pins[victim] = hashlib.sha256(b"what main will serve soon").hexdigest()
        self.assert_gives_up(victim + " does not match the hash")
        self.assertEqual(self.on_disk(), self.pending)
        self.pins[victim] = hashlib.sha256(self.served[victim]).hexdigest()
        del self.sleeps[:]
        client._ensure_package()
        self.assert_installed()

    def test_agreement_reached_during_the_wait_installs_without_a_restart(self):
        victim = self.names[69]
        signed = self.served[victim]
        self.served[victim] = b"# the previous push, still cached\n"
        def sleep(s):
            self.sleeps.append(s); self.served[victim] = signed
        with mock.patch.object(client.time, "sleep", in_this_thread(sleep)):
            client._ensure_package()
        self.assertEqual(self.sleeps, [DELAYS[0]])
        self.assertEqual(len(self.downloads()), len(self.names) + 1)          # only the refused file twice
        self.assert_installed()

    def test_a_pin_that_changes_between_attempts_drops_the_kept_download(self):
        first, victim = self.names[0], self.names[69]
        new_first = self.served[first] + b"# re-released\n"
        self.broken = {victim: [500]}
        def sleep(s):
            self.sleeps.append(s)
            self.served[first] = new_first; self.pins[first] = hashlib.sha256(new_first).hexdigest()
        with mock.patch.object(client.time, "sleep", in_this_thread(sleep)):
            client._ensure_package()
        self.assertEqual(len(self.downloads(first)), 2)
        self.assert_installed()

    def test_an_older_manifest_is_not_used(self):
        # Right after an update (the handoff is on disk), an older release online is a stale copy:
        # it is waited out, not taken for a development build.
        self.remote_version = "0.1"
        self.assert_gives_up("describes version 0.1")
        self.assertEqual(self.downloads(), [])
        self.assertEqual(self.on_disk(), self.pending)

    def test_without_a_handoff_or_a_package_the_first_update_still_fetches(self):
        # A single-file client delivered client.py alone and wrote no handoff: there is no package.
        for name in self.pending: (self.home / name).unlink()
        client._ensure_package()
        self.assert_installed()

    def test_an_update_leaves_the_handoff_and_the_install_removes_it(self):
        for name in self.pending: (self.home / name).unlink()
        (self.home / "client.py").write_text("old", encoding="utf-8")
        (self.home / "client.html").write_text("old", encoding="utf-8")
        release = signed_release(client, client.CLIENT_VERSION, self.pins)    # what the updater read
        self.assertTrue(client._apply_update(("new", "new"), release.manifest))
        self.assertEqual(client._signed_manifest(self.home, client.PENDING_FILE)["version"], client.CLIENT_VERSION)
        client._ensure_package()
        self.assertFalse((self.home / client.PENDING_FILE).exists())
        self.assertFalse((self.home / (client.PENDING_FILE + ".sig")).exists())
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)

    def test_a_newer_release_installs_its_own_client_py_and_restarts(self):
        # Version N got no package before N+1 was published: main serves N+1's files only.
        self.remote_version = "999.0"
        with mock.patch.object(client, "_download_new_client", return_value=("py", "html")) as download, \
             mock.patch.object(client, "_apply_update", return_value=True) as apply, \
             mock.patch.object(client, "_restart_self", side_effect=Killed) as restart:
            with self.assertRaises(Killed):
                client._ensure_package()
        download.assert_called_once_with("999.0", "a" * 64, "b" * 64)         # the hashes of the signed manifest
        apply.assert_called_once_with(("py", "html"), mock.ANY)   # and the manifest it was read from, for the handoff
        restart.assert_called_once()
        self.assertEqual(self.downloads(), [])
        self.assertEqual(self.on_disk(), self.pending)

    def test_a_newer_release_that_cannot_be_downloaded_is_retried_and_reported(self):
        self.remote_version = "999.0"
        with mock.patch.object(client, "_download_new_client", return_value=None) as download, \
             mock.patch.object(client, "_apply_update") as apply, mock.patch.object(client, "_restart_self") as restart:
            self.assert_gives_up("now version 999.0 and its client.py could not be installed")
        self.assertEqual(download.call_count, len(DELAYS) + 1)
        apply.assert_not_called(); restart.assert_not_called()


class BackoffTest(FetchCase):
    def test_the_real_schedule_waits_between_attempts_and_ends(self):
        delays = REAL_DELAYS
        self.assertGreaterEqual(len(delays), 3)
        self.assertEqual(list(delays), sorted(delays))
        self.assertGreaterEqual(delays[0], 1)                                 # never a tight loop
        self.assertGreater(sum(delays), 300)                                  # outlasts the CDN's cache of one file
        self.assertLessEqual(sum(delays), 900)                                # and a supervisor is not kept waiting for ever

    def test_each_wait_is_announced(self):
        self.manifest_up = False
        with self.assertLogs("client", level="WARNING") as logs:
            self.assert_gives_up("could not be read")
        self.assertEqual(len(logs.output), len(DELAYS))
        for line, delay in zip(logs.output, DELAYS):
            self.assertIn(f"trying again in {delay} s", line)

    def test_a_complete_package_never_waits_or_asks(self):
        client._ensure_package()
        del self.requests[:], self.sleeps[:]
        client._ensure_package()
        self.assertEqual((self.requests, self.sleeps), ([], []))


if __name__ == "__main__":
    unittest.main()
