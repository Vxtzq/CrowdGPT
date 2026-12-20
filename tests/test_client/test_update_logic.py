"""Update failure reasons, once-per-reason reporting and the update lock.

Reuses the stubbed client import from support.stub_client: no torch, no GUI, no network.

    python -m unittest discover -s tests -p test_update_logic.py -v
"""
import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from support.release_signing import manifest_bytes, signed_release
from support.stub_client import client

CODE = 'CLIENT_VERSION = "9.9"\nprint("hi")\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Resp:
    def __init__(self, content=b"", text=None):
        self.content = content
        self.text = content.decode() if text is None else text

    def raise_for_status(self): pass


class _Requests:
    def __init__(self, routes): self.routes = routes

    def get(self, url, timeout=None):
        for suffix, route in sorted(self.routes.items(), key=lambda kv: -len(kv[0])):
            if url.endswith(suffix):
                if isinstance(route, BaseException): raise route
                return route
        raise AssertionError(url)


class UpdateLogicTest(unittest.TestCase):
    def setUp(self):
        p = mock.patch.multiple(client, _UPDATE_LAST_ERROR={"kind": "none", "reason": ""},
                                _UPDATE_REPORTED=set())
        p.start(); self.addCleanup(p.stop)
        extra = mock.patch.object(client, "_REMOTE_EXTRA", {})
        extra.start(); self.addCleanup(extra.stop)
        saved = (list(client._REMOTE_ROOTS), list(client._REMOTE_MANIFEST))
        def restore():
            client._REMOTE_ROOTS[:] = saved[0]; client._REMOTE_MANIFEST[:] = saved[1]
        self.addCleanup(restore)

    def use_http(self, routes):
        p = mock.patch.object(client, "requests", _Requests(routes))
        p.start(); self.addCleanup(p.stop)

    def test_signature_failure_is_refused_and_logged_once(self):
        self.use_http({"version.txt": _Resp(b"4.99\n"),
                       "version.txt.sig": _Resp(text="not-a-signature")})
        with mock.patch.object(client.log, "warning") as warning, \
             mock.patch.object(client.log, "info") as info:
            first = client._newer_release_full()
            second = client._newer_release_full()
        wanted = (None, None, "refused", "manifest signature did not verify")
        self.assertEqual((first, second), (wanted, wanted))
        warning.assert_called_once_with("Update refused: %s", "manifest signature did not verify")
        info.assert_not_called()

    def test_malformed_manifest_and_hashes_are_refused(self):
        bad_line = manifest_bytes(client, "9.9", {"../evil": "c" * 64})
        bad_hash = manifest_bytes(client, "9.9", {}, hash_py="xyz")
        cases = (("malformed file line", bad_line, "malformed manifest:"),
                 ("malformed client.py hash", bad_hash, "manifest has malformed file hashes"))
        for label, manifest, expected in cases:
            with self.subTest(label), \
                 mock.patch.object(client, "requests", _Requests({"version.txt": _Resp(manifest),
                                                                  "version.txt.sig": _Resp(text="sig")})), \
                 mock.patch.object(client, "_verify_manifest", return_value=True):
                kind, reason = client._newer_release_full()[2:]
            self.assertEqual(kind, "refused")
            if expected == "malformed manifest:":
                self.assertTrue(reason.startswith(expected), reason)
            else:
                self.assertEqual(reason, expected)

    def test_network_failure_logs_check_failed_once(self):
        self.use_http({"version.txt": OSError("offline")})
        with mock.patch.object(client.log, "info") as info, \
             mock.patch.object(client.log, "warning") as warning:
            self.assertFalse(client.check_for_update())
            self.assertFalse(client.check_for_update())
        info.assert_called_once_with("Update check failed: %s",
                                     "could not fetch update manifest: offline")
        warning.assert_not_called()

    def test_missing_manifest_on_release_is_refused(self):
        with mock.patch.object(client, "_fetch_remote_version",
                               return_value=("9.9", "a" * 64, "b" * 64)), \
             mock.patch.object(client.log, "warning") as warning, \
             mock.patch.object(client.log, "info") as info:
            first = client._newer_release_full()
            second = client._newer_release_full()
        wanted = (None, None, "refused", "the signed release was read without its manifest")
        self.assertEqual((first, second), (wanted, wanted))
        warning.assert_called_once_with("Update refused: %s", wanted[3])
        info.assert_not_called()
        self.assertEqual(client._update_last_error(), ("refused", wanted[3]))

    def test_download_failures_record_exact_reasons(self):
        broken = "def (:\n"
        unversioned = 'print("hi")\n'
        plain_html = "<!doctype html><html>hello</html>"
        cases = [
            ("wrong client.py body",
             {"client.py": _Resp(text="evil\n"), "client.html": _Resp(text=HTML)},
             sha(CODE), sha(HTML), "refused",
             "client.py does not match the hash in the signed manifest", True),
            ("wrong client.html body",
             {"client.py": _Resp(text=CODE), "client.html": _Resp(text=plain_html)},
             sha(CODE), sha(HTML), "refused",
             "client.html does not match the hash in the signed manifest", True),
            ("malformed expected hash",
             {"client.py": _Resp(text=CODE), "client.html": _Resp(text=HTML)},
             "not-a-sha256", sha(HTML), "refused",
             "manifest has malformed file hashes", True),
            ("non-compiling client.py",
             {"client.py": _Resp(text=broken), "client.html": _Resp(text=HTML)},
             sha(broken), sha(HTML), "refused",
             "downloaded client.py does not compile:", False),
            ("missing version literal",
             {"client.py": _Resp(text=unversioned), "client.html": _Resp(text=HTML)},
             sha(unversioned), sha(HTML), "refused",
             "downloaded client.py has the wrong version", True),
            ("HTML without placeholders",
             {"client.py": _Resp(text=CODE), "client.html": _Resp(text=plain_html)},
             sha(CODE), sha(plain_html), "refused",
             "downloaded client.html is not a CrowdGPT page", True),
            ("client.py network error",
             {"client.py": OSError("down"), "client.html": _Resp(text=HTML)},
             sha(CODE), sha(HTML), "network",
             "could not download client.py: down", True),
            ("client.html network error",
             {"client.py": _Resp(text=CODE), "client.html": OSError("gone")},
             sha(CODE), sha(HTML), "network",
             "could not download client.html: gone", True),
        ]
        for label, routes, hash_py, hash_html, kind, reason, exact in cases:
            with self.subTest(label), \
                 mock.patch.object(client, "requests", _Requests(routes)):
                got = client._download_new_client("9.9", hash_py, hash_html)
            self.assertIsNone(got)
            got_kind, got_reason = client._update_last_error()
            self.assertEqual(got_kind, kind)
            if exact:
                self.assertEqual(got_reason, reason)
            else:
                self.assertTrue(got_reason.startswith(reason), got_reason)

    def test_no_newer_release_is_not_an_error(self):
        values = (("plain tuple", ("0.1", "a" * 64, "b" * 64)),
                  ("release with manifest", signed_release(client, "0.1", {})))
        for label, value in values:
            with self.subTest(label), \
                 mock.patch.object(client, "_fetch_remote_version", return_value=value), \
                 mock.patch.object(client.log, "warning") as warning, \
                 mock.patch.object(client.log, "info") as info:
                self.assertEqual(client._newer_release_full(), (None, None, "", ""))
                self.assertEqual(client._update_last_error(), ("none", ""))
            warning.assert_not_called()
            info.assert_not_called()

    def test_update_checks_are_serialized(self):
        state = {"active": 0, "max_active": 0, "calls": 0}
        guard = threading.Lock()
        barrier = threading.Barrier(2)
        errors = []

        def slow_fetch():
            with guard:
                state["active"] += 1
                state["calls"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)
            with guard:
                state["active"] -= 1
            return ("0.1", "a" * 64, "b" * 64)

        def run():
            try:
                barrier.wait(2)
                client.check_for_update()
            except Exception as e:
                errors.append(e)

        with mock.patch.object(client, "_fetch_remote_version", slow_fetch):
            threads = [threading.Thread(target=run, daemon=True) for _ in range(2)]
            for t in threads: t.start()
            for t in threads: t.join(5)
            self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual(state["calls"], 2)
        self.assertEqual(state["max_active"], 1)

    def test_concurrent_manifest_fetch_cannot_replace_failing_check_reason(self):
        check_name = "update-check-concurrent-test"
        fetch_name = "manifest-fetch-concurrent-test"
        read_started = threading.Event()
        real_last_error = client._update_last_error
        delayed = {"done": False}

        def delayed_last_error():
            if threading.current_thread().name == check_name and not delayed["done"]:
                delayed["done"] = True
                read_started.set()
                time.sleep(0.3)
            return real_last_error()

        manifest = manifest_bytes(client, "9.9", {})

        class _ConcurrentRequests:
            def get(self, url, timeout=None):
                if threading.current_thread().name == check_name:
                    raise OSError("offline")
                if url.endswith("version.txt"):
                    return _Resp(manifest)
                if url.endswith("version.txt.sig"):
                    return _Resp(text="sig")
                raise AssertionError(url)

        first, fetched, errors = {}, {}, []

        def run_check():
            try:
                first["result"] = client._newer_release_full()
            except Exception as e:
                errors.append(e)

        def run_fetch():
            try:
                fetched["result"] = client._fetch_remote_version()
            except Exception as e:
                errors.append(e)

        with mock.patch.object(client, "requests", _ConcurrentRequests()), \
             mock.patch.object(client, "_verify_manifest", return_value=True), \
             mock.patch.object(client, "_update_last_error", side_effect=delayed_last_error), \
             mock.patch.object(client.log, "info") as info:
            check = threading.Thread(target=run_check, name=check_name, daemon=True)
            check.start()
            self.assertTrue(read_started.wait(2))
            second = threading.Thread(target=run_fetch, name=fetch_name, daemon=True)
            second.start()
            check.join(3); second.join(3)
            self.assertFalse(check.is_alive())
            self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(first["result"], (None, None, "network",
                                           "could not fetch update manifest: offline"))
        self.assertEqual(fetched["result"], ("9.9", "a" * 64, "b" * 64))
        info.assert_any_call("Update check failed: %s",
                             "could not fetch update manifest: offline")

    def test_failed_apply_keeps_backups_and_restores_handoff(self):
        with tempfile.TemporaryDirectory() as first:
            tmp = Path(first)
            (tmp / "client.py").write_text("old\n", encoding="utf-8")
            (tmp / "client.html").write_text("oldhtml", encoding="utf-8")
            pending = tmp / client.PENDING_FILE
            pending.parent.mkdir(parents=True, exist_ok=True)
            pending.write_bytes(b"older handoff")
            Path(str(pending) + ".sig").write_bytes(b"older sig")
            real_replace = client.os.replace
            state = {"failed": False}

            def flaky_replace(src, dst, *args, **kwargs):
                if not state["failed"] and str(dst).endswith("client.html"):
                    state["failed"] = True
                    raise OSError("disk full")
                return real_replace(src, dst, *args, **kwargs)

            with mock.patch.object(client, "__file__", str(tmp / "client.py")), \
                 mock.patch.object(client.os, "replace", side_effect=flaky_replace), \
                 self.assertLogs(client.log, level="ERROR") as cm:
                self.assertFalse(client._apply_update((CODE, HTML)))
            self.assertTrue(any("Could not apply update: disk full" in msg for msg in cm.output),
                            cm.output)
            self.assertEqual((tmp / "client.py").read_text(encoding="utf-8"), "old\n")
            self.assertEqual((tmp / "client.html").read_text(encoding="utf-8"), "oldhtml")
            self.assertTrue((tmp / "client.py.bak").exists())
            self.assertTrue((tmp / "client.html.bak").exists())
            self.assertEqual((tmp / "client.py.bak").read_text(encoding="utf-8"), "old\n")
            self.assertEqual((tmp / "client.html.bak").read_text(encoding="utf-8"), "oldhtml")
            self.assertEqual(list(tmp.rglob("*.new")), [])
            self.assertEqual(client._update_last_error(),
                             ("refused", "could not write update files"))
            self.assertEqual(pending.read_bytes(), b"older handoff")
            self.assertEqual(Path(str(pending) + ".sig").read_bytes(), b"older sig")

        with tempfile.TemporaryDirectory() as second:
            tmp = Path(second)
            (tmp / "client.py").write_text("old\n", encoding="utf-8")
            (tmp / "client.html").write_text("oldhtml", encoding="utf-8")
            with mock.patch.object(client, "__file__", str(tmp / "client.py")):
                self.assertTrue(client._apply_update((CODE, HTML)))
            self.assertEqual((tmp / "client.py").read_text(encoding="utf-8"), CODE)
            self.assertEqual((tmp / "client.html").read_text(encoding="utf-8"), HTML)
            self.assertTrue((tmp / "client.py.bak").exists())
            self.assertTrue((tmp / "client.html.bak").exists())
            self.assertEqual((tmp / "client.py.bak").read_text(encoding="utf-8"), "old\n")
            self.assertEqual((tmp / "client.html.bak").read_text(encoding="utf-8"), "oldhtml")

    def test_repair_runs_under_update_lock(self):
        seen = []

        def probe_fetch():
            result = {}
            def probe():
                try:
                    if client._UPDATE_LOCK.acquire(blocking=False):
                        result["free"] = True
                        client._UPDATE_LOCK.release()
                    else:
                        result["free"] = False
                except Exception as e:
                    result["error"] = e
            t = threading.Thread(target=probe, daemon=True)
            t.start(); t.join(2)
            seen.append(result)
            return (None, None, None)

        with mock.patch.object(client, "_fetch_remote_version", probe_fetch), \
             mock.patch.object(client, "_PACKAGE_RETRY_DELAYS", ()):
            with self.assertRaises(RuntimeError):
                client._repair(lambda *_a: None)
        self.assertEqual(seen, [{"free": False}])
        after = {}
        def probe_after():
            after["free"] = client._UPDATE_LOCK.acquire(blocking=False)
            if after["free"]: client._UPDATE_LOCK.release()
        t = threading.Thread(target=probe_after, daemon=True)
        t.start(); t.join(2)
        self.assertEqual(after, {"free": True})


if __name__ == "__main__":
    unittest.main()
