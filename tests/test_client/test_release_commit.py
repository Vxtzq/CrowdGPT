"""A release is downloaded from the commit its signed manifest names, not from `main`.

The manifest says `commit: <40 hex>` (scripts/sign_release.py writes the commit that holds the
signed files). The client still reads the manifest from `main`, but every file of the release
(client.py, client.html, the package) comes from that commit, so a change merged into `main` after
signing cannot make a hash fail. A manifest without the line (a release signed before it existed)
keeps the old behaviour: the files come from `main`. These tests cover:

  - `_parse_manifest` keeps a commit only when it is exactly 40 lowercase hex digits, and
    `_release_base`, the one place that builds the URL, never lets anything else into one;
  - the URLs of client.py, client.html and a package file, with and without a commit;
  - finishing an update: the handoff names the release the old client installed, and it is
    finished with exactly that release even when a newer one is online; without a commit in the
    handoff the old rule stays (a newer release online replaces this client.py);
  - `--repair` downloads from the commit of the manifest it repairs against.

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
from support.client_files import REPO, copy_client  # noqa: E402
from support.release_signing import PUBLIC_KEY, SEED, keep_release, kept_version, manifest_bytes, release_files, sign  # noqa: E402

client = tcr.client   # the loader's temporary folder is removed by the loader's own atexit hook

COMMIT = "0123456789abcdef0123456789abcdef01234567"
NEWER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
MOVED = b"\n# changed on main after the release was signed\n"


def _sha(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def manifest(commit_line="", files=None):
    pin = "a" * 64
    return (f"4.99\nsha256_clientpy: {pin}\nsha256_clienthtml: {pin}\n{commit_line}root: crowdgpt/client/\n"
            + "".join(f"file {n}: {h}\n" for n, h in (files or {"crowdgpt/__init__.py": pin}).items())).encode()


class ParseCommitTest(unittest.TestCase):
    def test_a_commit_of_40_lowercase_hex_digits_is_kept(self):
        m = client._parse_manifest(manifest(f"commit: {COMMIT}\n"))
        self.assertEqual(m["commit"], COMMIT)
        self.assertEqual(m["version"], "4.99")
        self.assertEqual(list(m["files"]), ["crowdgpt/__init__.py"])          # the rest is read as before
        self.assertEqual(m["roots"], ("crowdgpt/client/",))

    def test_the_key_is_read_like_the_others(self):
        self.assertEqual(client._parse_manifest(manifest(f"Commit :   {COMMIT}  \n"))["commit"], COMMIT)
        self.assertEqual(client._parse_manifest(manifest(f"commit: {COMMIT}\n").replace(b"\n", b"\r\n"))["commit"], COMMIT)

    def test_anything_but_exactly_that_is_dropped(self):
        bad = {"short": COMMIT[:39], "long": COMMIT + "0", "abbreviated": COMMIT[:7], "uppercase": COMMIT.upper(),
               "one capital": COMMIT[:-1] + "A", "not hex": "g" * 40, "a branch": "main", "a ref": "refs/heads/main",
               "up one folder": "../x", "a path": "../../Vxtzq/other/" + COMMIT[:21], "a sha256": "0" * 64, "empty": "",
               "with text": COMMIT + " # latest", "prefixed": "0x" + COMMIT[:38], "a url": "http://evil.example/" + COMMIT[:20]}
        for label, value in bad.items():
            with self.subTest(label):
                m = client._parse_manifest(manifest(f"commit: {value}\n"))
                self.assertNotIn("commit", m)
                self.assertEqual(client._release_base(m), client.PACKAGE_URL)       # and so it never reaches a URL
                self.assertEqual(list(m["files"]), ["crowdgpt/__init__.py"])        # the manifest itself is not refused

    def test_two_commit_lines_are_ambiguous_and_dropped(self):
        self.assertNotIn("commit", client._parse_manifest(manifest(f"commit: {COMMIT}\ncommit: {NEWER_COMMIT}\n")))
        self.assertNotIn("commit", client._parse_manifest(manifest(f"commit: {COMMIT}\ncommit: main\n")))

    def test_a_manifest_without_one_has_none(self):
        self.assertNotIn("commit", client._parse_manifest(manifest()))

    def test_the_base_url_is_the_commit_or_main(self):
        self.assertEqual(client._release_base({"commit": COMMIT}), client.RAW_URL + COMMIT + "/")
        for m in ({}, {"commit": None}, {"commit": "main"}, {"commit": COMMIT.upper()}, {"commit": "../" + COMMIT}, None):
            with self.subTest(m=m):
                self.assertEqual(client._release_base(m), client.PACKAGE_URL)
        self.assertTrue(client.PACKAGE_URL.endswith("/main/"))
        self.assertEqual(client.VERSION_URL, client.PACKAGE_URL + "docs/version.txt")     # the manifest: always main


class Github:
    """The repository as `requests.get` sees it: the signed manifest on `main`, and the files at each ref."""

    def __init__(self, client_module, refs, manifest_bytes_, seed=SEED):
        self.client, self.refs, self.manifest, self.seed = client_module, refs, manifest_bytes_, seed
        self.asked = []                  # (ref, path) of every URL, in order
        self.up = True

    def get(self, url, timeout=None):
        if not url.startswith(self.client.RAW_URL): raise AssertionError(f"not a repository URL: {url}")
        ref, _, path = url[len(self.client.RAW_URL):].partition("/")
        self.asked.append((ref, path))
        if not self.up: raise OSError("no network")
        if (ref, path) == ("main", "docs/version.txt"): body = self.manifest
        elif (ref, path) == ("main", "docs/version.txt.sig"): body = (sign(self.seed, self.manifest) + "\n").encode()
        else:
            try: body = self.refs[ref][path]
            except KeyError: raise OSError(f"HTTP 404: {ref}/{path}") from None
        return mock.Mock(content=body, text=body.decode("utf-8"), raise_for_status=lambda: None)

    def files(self):
        """(ref, path) of the downloads, without the manifest and its signature."""
        return [(r, p) for r, p in self.asked if not p.startswith("docs/version.txt")]

    def refs_used(self):
        return sorted({r for r, _ in self.files()})


class CommitCase(unittest.TestCase):
    """A fake install folder; the release is the checkout's own files, `main` has moved on since."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-commit-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.names = list(release_files(client))
        self.signed = {n: (REPO / n).read_bytes().replace(b"\r\n", b"\n") for n in self.names}
        self.pins = {n: _sha(b) for n, b in self.signed.items()}
        self.on_main = {n: b + MOVED if n.endswith(".py") else b for n, b in self.signed.items()}   # merged after signing
        self.victim = next(n for n in self.names[40:] if n.endswith(".py"))
        self.sleeps = []
        self.main_thread = threading.get_ident()
        saved = (dict(client._REMOTE_EXTRA), list(client._REMOTE_ROOTS), list(client._REMOTE_MANIFEST))
        def restore():
            client._REMOTE_EXTRA.clear(); client._REMOTE_EXTRA.update(saved[0])
            client._REMOTE_ROOTS[:] = saved[1]; client._REMOTE_MANIFEST[:] = saved[2]
        self.addCleanup(restore)

    def sleep(self, seconds):
        """`time.sleep` is patched for the whole process: a daemon thread another test left behind
        would land in the list too (the dashboard's GPU reader used to; it now stops with its window
        and the tests that open one patch it). Only this test's thread counts, as a safety net."""
        if threading.get_ident() == self.main_thread: self.sleeps.append(seconds)

    def serve(self, manifest_bytes_, refs, extra_patches=()):
        self.github = Github(client, refs, manifest_bytes_)
        for target, attr, new in ((client, "__file__", str(self.home / "client.py")),
                                  (client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
                                  (client, "_PACKAGE_RETRY_DELAYS", (1, 2)),
                                  (client, "_update_say", lambda text: None),
                                  (client.requests, "get", self.github.get),
                                  (client.time, "sleep", self.sleep), *extra_patches):
            p = mock.patch.object(target, attr, new)
            p.start(); self.addCleanup(p.stop)
        return self.github

    def handoff(self, commit=None, version=None):
        keep_release(client, self.home, version or client.CLIENT_VERSION, self.pins, name=client.PENDING_FILE, commit=commit)

    def assert_installed(self):
        for n in self.names:
            self.assertEqual((self.home / n).read_bytes(), self.signed[n], n)
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        self.assertFalse((self.home / client.PENDING_FILE).exists())          # the handoff is done
        self.assertEqual(list(self.home.rglob("*.new")), [])


class UrlTest(CommitCase):
    CODE, HTML = 'CLIENT_VERSION = "9.9"\n', "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"

    def download(self, commit):
        files = {"client.py": self.CODE.encode(), "client.html": self.HTML.encode()}
        refs = {"main": files, **({commit: files} if commit else {})}
        pins = {"client.py": _sha(files["client.py"]), "client.html": _sha(files["client.html"])}
        manifest_ = manifest_bytes(client, "9.9", {}, pins["client.py"], pins["client.html"], commit)
        github = self.serve(manifest_, refs)
        version, hash_py, hash_html = client._fetch_remote_version()              # the real read, signature included
        self.assertEqual(version, "9.9")
        self.assertEqual(client._download_new_client(version, hash_py, hash_html), (self.CODE, self.HTML))
        return github

    def test_client_py_and_client_html_come_from_the_commit(self):
        github = self.download(COMMIT)
        self.assertEqual(github.asked, [("main", "docs/version.txt"), ("main", "docs/version.txt.sig"),
                                        (COMMIT, "client.py"), (COMMIT, "client.html")])

    def test_without_a_commit_they_come_from_main(self):
        github = self.download(None)
        self.assertEqual(github.files(), [("main", "client.py"), ("main", "client.html")])

    def test_the_commit_of_an_older_read_is_not_kept(self):
        self.download(COMMIT)
        with mock.patch.object(client.requests, "get", mock.Mock(side_effect=OSError("no network"))):
            self.assertEqual(client._fetch_remote_version(), (None, None, None))
        self.assertEqual(client._remote_base(), client.PACKAGE_URL)

    def test_a_package_file_comes_from_the_commit_and_main_is_not_asked(self):
        # The first update from a single-file client: no package, no handoff; the manifest is read online.
        pins = self.pins
        github = self.serve(manifest_bytes(client, client.CLIENT_VERSION, pins, commit=COMMIT),
                            {COMMIT: self.signed, "main": self.on_main})
        client._ensure_package()
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assertEqual(sorted(p for _, p in github.files()), sorted(self.names))
        self.assertEqual([r for r, p in github.asked if p.startswith("docs/")], ["main", "main"])   # the manifest only
        self.assert_installed()

    def test_without_a_commit_a_package_file_comes_from_main(self):
        github = self.serve(manifest_bytes(client, client.CLIENT_VERSION, self.pins), {"main": self.signed})
        client._ensure_package()
        self.assertEqual(github.refs_used(), ["main"])
        self.assert_installed()

    def test_a_change_merged_into_main_after_signing_breaks_a_release_without_a_commit_not_one_with(self):
        github = self.serve(manifest_bytes(client, client.CLIENT_VERSION, self.pins), {"main": self.on_main})
        with self.assertRaisesRegex(RuntimeError, "does not match the hash in the signed release"):
            client._ensure_package()
        self.assertEqual(github.refs_used(), ["main"])
        github.manifest = manifest_bytes(client, client.CLIENT_VERSION, self.pins, commit=COMMIT)    # the same release, with a commit
        github.refs[COMMIT] = self.signed
        client._ensure_package()
        self.assert_installed()

    def test_the_commit_does_not_excuse_a_file_that_is_not_the_signed_one(self):
        victim = self.victim
        github = self.serve(manifest_bytes(client, client.CLIENT_VERSION, self.pins, commit=COMMIT),
                            {COMMIT: {**self.signed, victim: self.signed[victim] + MOVED}, "main": self.signed})
        with self.assertRaisesRegex(RuntimeError, "does not match the hash in the signed release"):
            client._ensure_package()
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assertFalse((self.home / "crowdgpt" / "release.txt").exists())


class HandoffTest(CommitCase):
    def fetched_live(self):
        """A `_fetch_remote_version` that would read a newer release from main, and fails the test if it is called."""
        return mock.Mock(side_effect=AssertionError("the manifest was read online although the handoff names a commit"))

    def test_a_handoff_with_a_commit_finishes_that_release_while_a_newer_one_is_online(self):
        self.handoff(commit=COMMIT)
        newer = manifest_bytes(client, "999.0", {"crowdgpt/__init__.py": "c" * 64}, commit=NEWER_COMMIT)
        github = self.serve(newer, {COMMIT: self.signed, "main": self.on_main, NEWER_COMMIT: self.on_main})
        client._ensure_package()
        self.assertEqual(github.asked, [(COMMIT, n) for n in self.names])        # not even the manifest: no network for it
        self.assert_installed()
        self.assertEqual(client._signed_manifest(self.home, client.RELEASE_FILE)["commit"], COMMIT)

    def test_it_does_not_need_the_manifest_online_at_all(self):
        self.handoff(commit=COMMIT)
        github = self.serve(b"", {COMMIT: self.signed}, extra_patches=((client, "_fetch_remote_version", self.fetched_live()),))
        client._ensure_package()
        client._fetch_remote_version.assert_not_called()
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assert_installed()

    def test_a_retry_keeps_the_commit_of_the_handoff(self):
        self.handoff(commit=COMMIT)
        github = self.serve(b"", {COMMIT: self.signed})
        victim = self.names[40]
        flaky = {"left": 2}
        real = github.get
        def get(url, timeout=None):
            if url.endswith("/" + victim) and flaky["left"]:
                flaky["left"] -= 1; raise OSError("reset by peer")
            return real(url, timeout)
        with mock.patch.object(client.requests, "get", get):
            client._ensure_package()
        self.assertEqual(self.sleeps, [1, 2])
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assert_installed()

    def test_a_file_that_is_not_the_signed_one_at_the_commit_is_refused(self):
        self.handoff(commit=COMMIT)
        victim = self.victim
        github = self.serve(b"", {COMMIT: {**self.signed, victim: self.signed[victim] + MOVED}})
        with self.assertRaisesRegex(RuntimeError, "does not match the hash"):
            client._ensure_package()
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assertTrue((self.home / client.PENDING_FILE).exists())            # still to finish at the next start

    def test_a_handoff_of_another_version_or_not_signed_is_not_believed(self):
        for label, make in (("another version", lambda: self.handoff(commit=COMMIT, version="0.1")),
                            ("another key", lambda: keep_release(client, self.home, client.CLIENT_VERSION, self.pins, seed=b"x" * 32,
                                                                 name=client.PENDING_FILE, commit=COMMIT))):
            with self.subTest(label):
                shutil.rmtree(self.home / "crowdgpt", ignore_errors=True)
                make()
                self.assertIsNone(client._handoff_release(self.home))

    def test_without_a_commit_the_live_manifest_is_read_as_before(self):
        self.handoff(commit=None)
        github = self.serve(manifest_bytes(client, client.CLIENT_VERSION, self.pins), {"main": self.signed})
        client._ensure_package()
        self.assertEqual(github.asked[:2], [("main", "docs/version.txt"), ("main", "docs/version.txt.sig")])
        self.assertEqual(github.refs_used(), ["main"])
        self.assert_installed()

    def test_without_a_commit_a_newer_release_online_replaces_this_client_py(self):
        # The old rule, kept for a release signed before `commit:` existed: main no longer has this version's files.
        self.handoff(commit=None)
        code = 'CLIENT_VERSION = "999.0"\n'
        html = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
        live = manifest_bytes(client, "999.0", {"crowdgpt/__init__.py": "c" * 64}, _sha(code.encode()), _sha(html.encode()), NEWER_COMMIT)
        github = self.serve(live, {NEWER_COMMIT: {"client.py": code.encode(), "client.html": html.encode()}, "main": self.on_main})
        class Restarted(BaseException): pass
        with mock.patch.object(client, "_restart_self", side_effect=Restarted):
            with self.assertRaises(Restarted):
                client._ensure_package()
        self.assertEqual((self.home / "client.py").read_text(encoding="utf-8"), code)       # the newer client.py is in place...
        self.assertEqual(github.files(), [(NEWER_COMMIT, "client.py"), (NEWER_COMMIT, "client.html")])   # ...from its own commit
        self.assertEqual(client._signed_manifest(self.home, client.PENDING_FILE, version="999.0")["commit"], NEWER_COMMIT)

    # The commit of the handoff may be gone (a squash or rebase merge, never pushed): after the last attempt
    # the live manifest gets one chance, so a start does not retry a missing commit for ever.
    def gone(self, live, refs):
        self.handoff(commit=COMMIT)                                             # COMMIT is in no ref: 404
        return self.serve(live, refs)

    def test_a_missing_commit_falls_back_to_a_newer_release_online(self):
        code = 'CLIENT_VERSION = "999.0"\n'
        html = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
        live = manifest_bytes(client, "999.0", {"crowdgpt/__init__.py": "c" * 64}, _sha(code.encode()), _sha(html.encode()), NEWER_COMMIT)
        github = self.gone(live, {NEWER_COMMIT: {"client.py": code.encode(), "client.html": html.encode()}})
        class Restarted(BaseException): pass
        with mock.patch.object(client, "_restart_self", side_effect=Restarted):
            with self.assertRaises(Restarted):
                client._ensure_package()
        self.assertEqual(self.sleeps, [1, 2])                                    # the retries ran their course first
        self.assertEqual([r for r, _ in github.files()].count(COMMIT), 3)       # one file per attempt: the first one fails
        self.assertEqual(github.files()[-2:], [(NEWER_COMMIT, "client.py"), (NEWER_COMMIT, "client.html")])
        self.assertEqual((self.home / "client.py").read_text(encoding="utf-8"), code)
        self.assertEqual(client._signed_manifest(self.home, client.PENDING_FILE, version="999.0")["commit"], NEWER_COMMIT)

    def test_a_missing_commit_falls_back_to_the_same_version_at_another_commit(self):
        live = manifest_bytes(client, client.CLIENT_VERSION, self.pins, commit=NEWER_COMMIT)
        github = self.gone(live, {NEWER_COMMIT: self.signed})
        client._ensure_package()
        self.assertEqual(self.sleeps, [1, 2])
        self.assertEqual(github.files()[-len(self.names):], [(NEWER_COMMIT, n) for n in self.names])
        self.assert_installed()
        self.assertEqual(client._signed_manifest(self.home, client.RELEASE_FILE)["commit"], NEWER_COMMIT)

    def test_a_missing_commit_that_the_live_manifest_still_names_is_not_tried_again(self):
        github = self.gone(manifest_bytes(client, client.CLIENT_VERSION, self.pins, commit=COMMIT), {})
        with self.assertRaisesRegex(RuntimeError, "could not download .*404.*cannot start without"):
            client._ensure_package()
        self.assertEqual(len(github.files()), 3)                                 # one file per attempt, and no more after the fallback
        self.assertTrue((self.home / client.PENDING_FILE).exists())

    def test_the_fallback_does_not_take_an_older_release(self):
        self.gone(manifest_bytes(client, "0.1", self.pins, commit=NEWER_COMMIT), {NEWER_COMMIT: self.signed})
        with self.assertRaisesRegex(RuntimeError, "cannot start without"):
            client._ensure_package()
        self.assertFalse((self.home / client.RELEASE_FILE).exists())

    def test_the_fallback_needs_the_live_manifest_to_be_readable(self):
        github = self.gone(b"", {NEWER_COMMIT: self.signed})
        with self.assertRaisesRegex(RuntimeError, "cannot start without"):
            client._ensure_package()
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assertFalse((self.home / client.RELEASE_FILE).exists())

    def test_the_fallback_does_not_install_what_its_hashes_do_not_pin(self):
        victim = self.victim
        live = manifest_bytes(client, client.CLIENT_VERSION, self.pins, commit=NEWER_COMMIT)
        self.gone(live, {NEWER_COMMIT: {**self.signed, victim: self.signed[victim] + MOVED}})
        with self.assertRaisesRegex(RuntimeError, "cannot start without"):
            client._ensure_package()
        self.assertFalse((self.home / client.RELEASE_FILE).exists())

    def test_a_handoff_with_a_commit_is_written_by_the_update_and_read_back(self):
        # Steps 5 to 8 of docs/guides/autoupdate.md: the old client installs from the manifest it read, and the new one finishes it.
        code, html = 'CLIENT_VERSION = "%s"\n' % client.CLIENT_VERSION, "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
        live = manifest_bytes(client, client.CLIENT_VERSION, self.pins, _sha(code.encode()), _sha(html.encode()), COMMIT)
        github = self.serve(live, {COMMIT: {**self.signed, "client.py": code.encode(), "client.html": html.encode()}, "main": self.on_main})
        (self.home / "client.py").write_text("old", encoding="utf-8")
        (self.home / "client.html").write_text("old", encoding="utf-8")
        version, hash_py, hash_html = client._fetch_remote_version()
        self.assertTrue(client._apply_update(client._download_new_client(version, hash_py, hash_html)))
        self.assertEqual(client._signed_manifest(self.home, client.PENDING_FILE)["commit"], COMMIT)
        github.manifest = manifest_bytes(client, "999.0", self.pins, commit=NEWER_COMMIT)     # a newer release is published meanwhile
        del github.asked[:]
        client._ensure_package()
        self.assertEqual(github.refs_used(), [COMMIT])
        self.assertEqual([p for _, p in github.asked if p.startswith("docs/")], [])
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        self.assertFalse((self.home / client.PENDING_FILE).exists())


class RepairCommitTest(CommitCase):
    """`--repair` against a manifest with a commit: client.py, client.html and the package all come from it."""

    def setUp(self):
        super().setUp()
        copy_client(self.home)
        shutil.rmtree(self.home / "docs")
        shutil.copy(REPO / "client.html", self.home)
        self.released = {n: (self.home / n).read_bytes() for n in ("client.py", "client.html", *self.names)}
        self.moved = {n: b + (MOVED if n.endswith(".py") else b"\n<!-- main -->\n") for n, b in self.released.items()}

    def manifest(self, commit):
        pins = {n: _sha(self.released[n]) for n in self.names}
        return manifest_bytes(client, client.CLIENT_VERSION, pins, _sha(self.released["client.py"]), _sha(self.released["client.html"]), commit)

    def damage(self):
        (self.home / self.victim).unlink()
        with open(self.home / "client.html", "ab") as f: f.write(b"<!-- damaged -->\n")

    def test_every_file_is_restored_from_the_commit(self):
        github = self.serve(self.manifest(COMMIT), {COMMIT: self.released, "main": self.moved})
        self.damage()
        restored, newer = client._repair()
        self.assertIsNone(newer)
        self.assertEqual(sorted(restored), sorted(["client.html", self.victim]))
        self.assertEqual(github.refs_used(), [COMMIT])
        # client.py and client.html are downloaded together when either differs; the package file alone otherwise.
        self.assertEqual(sorted(p for _, p in github.files()), sorted(["client.py", "client.html", self.victim]))
        for n, data in self.released.items():
            self.assertEqual((self.home / n).read_bytes(), data, n)

    def test_without_a_commit_they_come_from_main(self):
        github = self.serve(self.manifest(None), {"main": self.released})
        self.damage()
        client._repair()
        self.assertEqual(github.refs_used(), ["main"])
        self.assertEqual(sorted(p for _, p in github.files()), sorted(["client.py", "client.html", self.victim]))

    def test_a_repair_that_finds_only_main_changed_after_signing_still_succeeds_with_a_commit(self):
        github = self.serve(self.manifest(COMMIT), {COMMIT: self.released, "main": self.moved})
        (self.home / self.names[3]).write_bytes(b"# edited by hand\n")
        restored, _ = client._repair()
        self.assertEqual(restored, [self.names[3]])
        self.assertEqual(github.refs_used(), [COMMIT])


if __name__ == "__main__":
    unittest.main()
