"""`scripts/sign_release.py release` and `verify`, run for real in a scratch git repository.

The script signs what is in the working tree; the maintainer commits it on `main`, then pushes `main` and
that commit to `release` in one atomic push. These tests run the repository's own script, with a throwaway key that the scratch copy
of client.py trusts, and check:

  - `release` writes and signs docs/version.txt and commits nothing, stages nothing, and leaves
    unrelated edits where they were; the manifest has no `commit:` line;
  - it refuses, before asking for the key, what must not be signed: files git does not track, a file
    git would store with CRLF, a key clients do not trust;
  - what is signed is what clients download: the bytes git stores, a CRLF working tree included
    when .gitattributes makes git store LF;
  - a release file deleted or renamed since HEAD, staged or not, is left out of the manifest and
    the release is signed all the same; `verify` still refuses a manifest signed before the deletion.

Needs git and the `cryptography` package; skipped without. Never pushes, never touches the real key.
"""

import argparse
import base64
import contextlib
import hashlib
import importlib.util
import io
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support.client_files import PACKAGE, REPO

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError:  # pragma: no cover - environment
    serialization = Ed25519PrivateKey = None

PASSPHRASE = "pw"
needs_signing = unittest.skipUnless(
    shutil.which("git") is not None and serialization is not None, "needs git and the cryptography package"
)
PKG = "crowdgpt/client/core/config.py"
GONE = "crowdgpt/client/core/ui_prefs.py"
VERSION = "docs/version.txt"


def new_key():
    """(private key, its PEM encrypted with PASSPHRASE, its public half in the form UPDATE_PUBKEYS holds)."""
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(PASSPHRASE.encode()),
    )
    pub = base64.b64encode(
        key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    ).decode()
    return key, pem, pub


class ScratchRepo:
    """A scratch repository holding the client, with the repository's own sign_release.py loaded from it."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="crowdgpt-signing-"))
        _, pem, pub = new_key()
        self.pem = self.root.parent / (self.root.name + ".pem")
        self.pem.write_bytes(pem)
        self.git("init", "-q", "-b", "dev")
        for k, v in (
            ("user.email", "signer@example.invalid"),
            ("user.name", "Signer"),
            ("commit.gpgsign", "false"),
            ("core.autocrlf", "false"),
        ):
            self.git("config", k, v)
        shutil.copy(REPO / "client.html", self.root)
        src = (REPO / "client.py").read_text(encoding="utf-8")
        src, n = re.subn(r"UPDATE_PUBKEYS = \[.*?\]", f'UPDATE_PUBKEYS = ["{pub}"]', src, count=1, flags=re.DOTALL)
        assert n == 1
        (self.root / "client.py").write_text(src, encoding="utf-8", newline="\n")
        shutil.copytree(
            REPO / PACKAGE,
            self.root / PACKAGE,
            ignore=shutil.ignore_patterns(
                "__pycache__", "release.txt*", "release-pending.txt*", "*.bak", "*.new", "ng", "hivemind", "research"
            ),
        )
        (self.root / "scripts").mkdir()
        shutil.copy(REPO / "scripts" / "sign_release.py", self.root / "scripts")
        (self.root / "docs").mkdir()
        (self.root / "README.md").write_text("an unrelated file\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "initial")
        spec = importlib.util.spec_from_file_location(
            f"sign_release_{self.root.name.replace('-', '_')}", self.root / "scripts" / "sign_release.py"
        )
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.pem.unlink(missing_ok=True)

    def git(self, *args):
        done = subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, check=False)
        if done.returncode:
            raise AssertionError(f"git {' '.join(args)}: {done.stderr}")
        return done.stdout.strip()

    def write(self, name, data):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(data if isinstance(data, bytes) else data.encode())

    def read(self, name):
        return (self.root / name).read_bytes()

    def release(self, key=None, **options):
        """Run `release` as a maintainer would, with the passphrase typed. Returns what it printed;
        a refusal raises SystemExit (its message is `.code`)."""
        out = io.StringIO()
        with (
            mock.patch.object(self.tool.getpass, "getpass", return_value=PASSPHRASE) as ask,
            contextlib.redirect_stdout(out),
        ):
            try:
                self.tool.cmd_release(argparse.Namespace(key=str(key or self.pem), **options))
            finally:
                self.passphrase_asked = ask.called
        return out.getvalue()

    def verify(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.tool.cmd_verify(argparse.Namespace())
        return out.getvalue()


@needs_signing
class SigningTestCase(unittest.TestCase):
    def setUp(self):
        self.repo = ScratchRepo()
        self.addCleanup(self.repo.cleanup)
        self.start = self.repo.git("rev-parse", "HEAD")

    def edit(self, name=PKG, extra="\n# edited for the release\n"):
        self.repo.write(name, self.repo.read(name) + extra.encode())

    def refuses(self, regex, **kw):
        with self.assertRaisesRegex(SystemExit, regex):
            self.repo.release(**kw)
        self.assertFalse((self.repo.root / VERSION).exists(), "a refused release must not write a manifest")
        if "key" not in kw:  # a refusal about the files comes before the passphrase is asked for
            self.assertFalse(self.repo.passphrase_asked, "the passphrase was asked for before the refusal")


class ReleaseTest(SigningTestCase):
    def test_it_writes_and_signs_the_manifest_and_commits_nothing(self):
        self.edit()
        self.repo.write("README.md", "edited, not part of the release\n")
        out = self.repo.release()
        self.assertEqual(self.repo.git("rev-parse", "HEAD"), self.start)  # no commit
        self.assertEqual(self.repo.git("diff", "--cached", "--name-only"), "")  # nothing staged
        status = self.repo.git("status", "--porcelain", "--untracked-files=all").splitlines()
        self.assertEqual(
            sorted(l.strip() for l in status),
            sorted([f"M {PKG}", "M README.md", "?? docs/version.txt", "?? docs/version.txt.sig"]),
        )
        self.assertIn("OK: ", self.repo.verify())
        self.assertIn("verifies under the keys embedded in client.py", out)
        self.assertIn("on `main`", out)
        self.assertIn('git commit -m "Release ', out)
        self.assertIn("git push --atomic origin main main:release", out)

    def test_the_manifest_names_no_commit_and_hashes_the_stored_bytes(self):
        self.edit()
        self.repo.release()
        text = self.repo.read(VERSION).decode()
        self.assertNotRegex(text, r"(?mi)^commit\s*:")
        self.assertEqual(text.splitlines()[1].split(": ")[0], "sha256_clientpy")
        self.assertIn(f"file {PKG}: {hashlib.sha256(self.repo.read(PKG)).hexdigest()}", text)  # LF: as git stores it

    def test_an_untracked_file_in_a_root_stops_it(self):
        self.repo.write("crowdgpt/client/core/new_module.py", "x = 1\n")
        self.refuses(r"not tracked by git.*new_module\.py")

    def test_an_untracked_file_outside_the_release_is_not_asked_about(self):
        self.repo.write("notes.txt", "untracked, not a release file\n")
        self.repo.release()
        self.assertIn("?? notes.txt", self.repo.git("status", "--porcelain"))

    def test_a_key_clients_do_not_trust_stops_it(self):
        _, pem, _ = new_key()
        other = self.repo.pem.with_name("other.pem")
        other.write_bytes(pem)
        self.addCleanup(other.unlink, missing_ok=True)
        self.refuses("NOT in UPDATE_PUBKEYS", key=other)

    def test_verify_fails_when_a_file_changes_after_signing(self):
        self.repo.release()
        self.edit()
        with self.assertRaisesRegex(SystemExit, rf"FAIL: {re.escape(PKG)} changed after signing"):
            self.repo.verify()


class DeletionsTest(SigningTestCase):
    def assert_released_without(self, name, out):
        self.assertNotIn(f"file {name}:", self.repo.read(VERSION).decode())
        self.assertIn(f"removed since HEAD, so left out of the release: {name}", out)
        self.assertIn("OK: ", self.repo.verify())

    def test_a_file_deleted_in_the_working_tree_is_left_out(self):
        (self.repo.root / GONE).unlink()
        self.assert_released_without(GONE, self.repo.release())

    def test_a_file_removed_with_git_rm_is_left_out(self):
        self.repo.git("rm", "-q", GONE)
        self.assert_released_without(GONE, self.repo.release())

    def test_a_renamed_file_is_one_removal_and_one_addition(self):
        new = "crowdgpt/client/core/renamed_for_the_test.py"
        self.repo.git("mv", GONE, new)
        self.assert_released_without(GONE, self.repo.release())
        self.assertIn(f"file {new}:", self.repo.read(VERSION).decode())

    def test_a_deleted_single_file_of_the_release_is_still_refused(self):
        (self.repo.root / "crowdgpt" / "__init__.py").unlink()
        self.refuses(r"missing here: crowdgpt/__init__\.py")

    def test_verify_does_not_pass_a_deletion_that_is_not_signed_yet(self):
        self.repo.release()
        (self.repo.root / GONE).unlink()
        with self.assertRaisesRegex(SystemExit, re.escape(GONE)):
            self.repo.verify()


class CrowdgptRsTest(SigningTestCase):
    """With a crowdgpt_rs/ folder at HEAD, the manifest names its tree and the sha256 of each platform's binary,
    hashed from the file the CI published. Nothing is downloaded for real: `_download` is replaced."""

    def setUp(self):
        super().setUp()
        self.repo.write("crowdgpt_rs/src/main.rs", "fn main() {}\n")
        self.repo.git("add", "-A")
        self.repo.git("commit", "-q", "-m", "crowdgpt-rs")
        self.tree = self.repo.git("rev-parse", "HEAD:crowdgpt_rs")
        self.binaries = {p: (p * 300_000).encode() for p in self.repo.tool.RS_PLATFORMS}
        self.asked = []

    def fetch(self, url):
        self.asked.append(url)
        for plat, data in self.binaries.items():
            if url == f"{self.repo.tool.RS_RELEASE_URL}crowdgpt-rs-{self.tree[:12]}-{plat}":
                return data
        raise OSError("HTTP Error 404: Not Found")

    def release(self, **options):
        with mock.patch.object(self.repo.tool, "_download", self.fetch):
            return self.repo.release(**options)

    def manifest(self):
        return self.repo.read(VERSION).decode().splitlines()

    def test_the_manifest_names_the_tree_and_each_binary_hash(self):
        self.release()
        lines = self.manifest()
        self.assertIn(f"crowdgpt-rs: {self.tree}", lines)
        for plat, data in self.binaries.items():
            self.assertIn(f"crowdgpt-rs {plat}: {hashlib.sha256(data).hexdigest()}", lines)
        self.assertEqual(len(self.asked), 2)
        self.assertIn("OK: crowdgpt-rs", self.repo.verify())

    def test_the_client_reads_the_lines_and_old_clients_skip_them(self):
        self.release()
        m = self.repo.tool._client_manifest_code(self.repo.read("client.py").decode())._parse_manifest(
            self.repo.read(VERSION)
        )
        self.assertEqual(m["crowdgpt-rs"], self.tree)
        self.assertEqual(m["crowdgpt-rs linux-x86_64"], hashlib.sha256(self.binaries["linux-x86_64"]).hexdigest())
        self.assertNotIn("crowdgpt_rs/src/main.rs", m["files"])

    def test_a_binary_not_published_yet_stops_it_before_the_passphrase(self):
        del self.binaries["macos-aarch64"]
        with self.assertRaises(SystemExit) as stop:
            self.release()
        self.assertIn("macos-aarch64", str(stop.exception.code))
        self.assertIn("--without-crowdgpt-rs", str(stop.exception.code))
        self.assertFalse(self.repo.passphrase_asked)
        self.assertFalse((self.repo.root / VERSION).exists())

    def test_a_file_too_small_to_be_the_binary_stops_it(self):
        self.binaries["linux-x86_64"] = b"<html>not found</html>"
        with self.assertRaises(SystemExit) as stop:
            self.release()
        self.assertIn("is only", str(stop.exception.code))
        self.assertFalse(self.repo.passphrase_asked)

    def test_uncommitted_crowdgpt_rs_changes_stop_it(self):
        for change in ("crowdgpt_rs/src/main.rs", "crowdgpt_rs/src/new.rs"):
            with self.subTest(change=change):
                self.repo.write(change, "fn main() { let _ = 1; }\n")
                with self.assertRaises(SystemExit) as stop:
                    self.release()
                self.assertIn("not committed", str(stop.exception.code))
                self.assertFalse(self.repo.passphrase_asked)
                self.repo.git("checkout", "-q", "--", ".")
                self.repo.git("clean", "-q", "-f", "--", "crowdgpt_rs")

    def test_without_crowdgpt_rs_signs_no_crowdgpt_rs_line(self):
        self.release(without_crowdgpt_rs=True)
        self.assertFalse([l for l in self.manifest() if l.startswith("crowdgpt-rs")])
        self.assertEqual(self.asked, [])
        self.assertIn("no crowdgpt-rs lines", self.repo.verify())

    def test_verify_fails_when_crowdgpt_rs_changes_after_signing(self):
        self.release()
        self.repo.write("crowdgpt_rs/src/main.rs", "fn main() { println!(); }\n")
        self.repo.git("commit", "-q", "-am", "change crowdgpt-rs")
        with self.assertRaises(SystemExit) as stop:
            self.repo.verify()
        self.assertIn("crowdgpt-rs tree", str(stop.exception.code))

    def test_a_repository_without_crowdgpt_rs_signs_as_before(self):
        self.repo.git("rm", "-q", "-r", "crowdgpt_rs")
        self.repo.git("commit", "-q", "-m", "no crowdgpt-rs")
        self.release()
        self.assertFalse([l for l in self.manifest() if l.startswith("crowdgpt-rs")])
        self.assertEqual(self.asked, [])


class LineEndsTest(SigningTestCase):
    def crlf(self):
        self.repo.write(PKG, self.repo.read(PKG).replace(b"\n", b"\r\n"))

    def test_a_file_that_would_be_stored_with_crlf_is_refused(self):
        self.crlf()
        self.refuses(r"committed with CRLF line ends.*" + re.escape(PKG))

    def test_a_gitattributes_that_stores_lf_makes_a_crlf_working_tree_signable(self):
        self.repo.write(".gitattributes", "*.py text eol=lf\nclient.html text eol=lf\n")
        self.repo.git("add", ".gitattributes")
        self.repo.git("commit", "-q", "-m", "attributes")
        want = hashlib.sha256(self.repo.read(PKG)).hexdigest()  # the LF bytes git stores
        self.crlf()
        self.repo.release()
        self.assertIn(f"file {PKG}: {want}", self.repo.read(VERSION).decode())
        self.assertIn("OK: ", self.repo.verify())


if __name__ == "__main__":
    unittest.main()
