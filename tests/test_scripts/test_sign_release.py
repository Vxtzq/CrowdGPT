"""`scripts/sign_release.py release` and `verify`, run for real in a scratch git repository.

A client downloads the files of a release from the commit its signed manifest names, so the signing
script makes that commit itself. These tests run the repository's own script, with a throwaway key
that the scratch copy of client.py trusts, and check:

  - one command, two commits: the release files (when they differ from HEAD), then docs/version.txt
    and its signature on top; the manifest's `commit:` is the first one (or HEAD when nothing differed);
  - it refuses, before committing anything, what would end up in the release commit by mistake
    (other staged changes, files git does not track, a key clients do not trust), and sweeps in
    nothing else: unrelated edits stay where they were;
  - `verify` checks the working tree as before and, when the commit is in the repository, the files
    at that commit, which are what clients download; and says which it checked;
  - what is signed is what clients download, byte for byte: the hash of each committed blob, never of
    a line-end-converted copy, and a file that would be stored with CRLF is refused;
  - a release that deletes or renames a release file, staged or not, commits that with the release.

Needs git and the `cryptography` package; skipped without. Never pushes, never touches the real key.
"""
import contextlib
import hashlib
import importlib.util
import io
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support.signed_repo import SignedRepo, needs_signing, new_key  # noqa: E402

PKG = "crowdgpt/client/core/config.py"
VERSION = "docs/version.txt"


def manifest_commit(repo, ref="HEAD"):
    m = re.search(r"^commit: (\S+)$", repo.git("show", f"{ref}:{VERSION}"), re.M)
    return m.group(1) if m else None


@needs_signing
class SigningTestCase(unittest.TestCase):
    def setUp(self):
        self.repo = SignedRepo()
        self.addCleanup(self.repo.cleanup)
        self.start = self.repo.head()

    def edit(self, name=PKG, extra="\n# edited for the release\n"):
        self.repo.write(name, (self.repo.root / name).read_bytes() + extra.encode())

    def refuses(self, regex, **kw):
        with self.assertRaisesRegex(SystemExit, regex):
            self.repo.release(**kw)
        self.assertEqual(self.repo.head(), self.start, "nothing may be committed by a refused release")
        self.assertFalse((self.repo.root / VERSION).exists())


class TwoCommitsTest(SigningTestCase):
    def test_release_files_that_differ_from_head_are_committed_first(self):
        self.edit()
        self.edit("client.html", "\n<!-- edited -->\n")
        out = self.repo.release()
        commits = self.repo.commits()
        self.assertEqual(len(commits), 3)                                      # two new commits, no more
        manifest, release, initial = commits
        self.assertEqual(initial, self.start)
        self.assertEqual(self.repo.files_of(release), sorted(["client.html", PKG]))
        self.assertEqual(self.repo.files_of(manifest), [VERSION, VERSION + ".sig"])
        self.assertEqual(self.repo.git("rev-parse", manifest + "^"), release)  # on top of it
        self.assertEqual(manifest_commit(self.repo), release)                  # `commit:` is the first, not HEAD
        self.assertRegex(self.repo.git("log", "-1", "--format=%s", release), r"^release [\d.]+: client files$")
        self.assertRegex(self.repo.git("log", "-1", "--format=%s", manifest), r"^release [\d.]+: signed manifest$")
        self.assertIn(f"commit: {release}", out)
        self.assertIn("git push", out)
        self.assertEqual(self.repo.git("status", "--porcelain"), "")           # nothing left over

    def test_files_that_already_equal_head_make_one_commit_and_head_is_the_signed_commit(self):
        self.repo.release()
        commits = self.repo.commits()
        self.assertEqual(len(commits), 2)                                      # only the manifest commit
        self.assertEqual(commits[1], self.start)
        self.assertEqual(manifest_commit(self.repo), self.start)
        self.assertEqual(self.repo.files_of(commits[0]), [VERSION, VERSION + ".sig"])

    def test_the_manifest_hashes_what_the_release_commit_holds(self):
        self.edit()
        self.repo.release()
        release = manifest_commit(self.repo)
        text = self.repo.git("show", f"HEAD:{VERSION}")
        self.assertEqual(text.splitlines()[3], f"commit: {release}")           # right after the two hashes
        want = hashlib.sha256((self.repo.root / PKG).read_bytes()).hexdigest()
        self.assertIn(f"file {PKG}: {want}", text)
        self.assertIn("OK: commit", self.repo.verify())

    def test_a_staged_release_file_is_committed_too(self):
        self.edit()
        self.repo.git("add", PKG)
        self.repo.release()
        self.assertEqual(self.repo.files_of(self.repo.commits()[1]), [PKG])

    def test_unrelated_edits_are_not_swept_into_the_release(self):
        self.edit()
        self.repo.write("README.md", "edited, not part of the release\n")
        self.repo.release()
        self.assertEqual(self.repo.files_of(self.repo.commits()[1]), [PKG])
        self.assertEqual(self.repo.git("status", "--porcelain"), "M README.md")  # still there, still unstaged

    def test_a_manifest_left_staged_by_an_earlier_run_does_not_stop_the_next(self):
        self.repo.release()
        self.repo.git("reset", "-q", "--soft", "HEAD~1")                        # the manifest commit undone, its files staged
        self.assertEqual(self.repo.git("diff", "--cached", "--name-only").split(), [VERSION, VERSION + ".sig"])
        self.repo.release()
        self.assertEqual(manifest_commit(self.repo), self.start)


class RefusalsTest(SigningTestCase):
    def test_other_staged_changes_stop_it_before_anything_is_committed(self):
        self.edit()
        self.repo.write("README.md", "staged by mistake\n")
        self.repo.git("add", "README.md")
        self.refuses(r"other changes are staged.*README\.md")
        self.assertEqual(self.repo.git("diff", "--cached", "--name-only"), "README.md")   # left as they were
        self.assertEqual(self.repo.git("diff", "--name-only"), PKG)

    def test_an_untracked_file_in_a_root_stops_it(self):
        self.repo.write("crowdgpt/client/core/new_module.py", "x = 1\n")
        self.refuses(r"not tracked by git.*new_module\.py")

    def test_a_key_clients_do_not_trust_stops_it_before_the_release_files_are_committed(self):
        _, pem, _ = new_key()
        other = self.repo.pem.with_name("other.pem")
        other.write_bytes(pem)
        self.addCleanup(other.unlink, missing_ok=True)
        self.edit()
        with self.assertRaisesRegex(SystemExit, "NOT in UPDATE_PUBKEYS"):
            self.repo.release(key=other)
        self.assertEqual(self.repo.head(), self.start)
        self.assertEqual(self.repo.git("diff", "--name-only"), PKG)             # still just an edit

    def test_an_untracked_file_outside_the_release_is_not_asked_about(self):
        self.repo.write("notes.txt", "untracked, not a release file\n")
        self.repo.release()
        self.assertEqual(self.repo.git("status", "--porcelain"), "?? notes.txt")


class DeletionsTest(SigningTestCase):
    GONE = "crowdgpt/client/core/ui_prefs.py"

    def assert_removed_by_the_release_commit(self, *names):
        manifest, release, initial = self.repo.commits()
        self.assertEqual(initial, self.start)
        self.assertEqual(manifest_commit(self.repo), release)
        for n in names:
            self.assertIn(n, self.repo.files_of(release))
            self.assertNotIn(n, self.repo.git("ls-tree", "-r", "--name-only", release).split())
            self.assertNotIn(f"file {n}:", self.repo.git("show", f"HEAD:{VERSION}"))
        self.assertEqual(self.repo.git("status", "--porcelain"), "")
        self.assertIn("OK: commit", self.repo.verify())

    def test_a_file_deleted_in_the_working_tree_is_removed_by_the_release_commit(self):
        (self.repo.root / self.GONE).unlink()
        out = self.repo.release()
        self.assert_removed_by_the_release_commit(self.GONE)
        self.assertIn("removed", out)

    def test_a_file_removed_with_git_rm_is_removed_by_the_release_commit(self):
        self.repo.git("rm", "-q", self.GONE)
        self.repo.release()
        self.assert_removed_by_the_release_commit(self.GONE)

    def test_a_renamed_file_is_one_removal_and_one_addition(self):
        new = "crowdgpt/client/core/renamed_for_the_test.py"
        self.repo.git("mv", self.GONE, new)
        self.repo.release()
        self.assert_removed_by_the_release_commit(self.GONE)
        self.assertIn(f"file {new}:", self.repo.git("show", f"HEAD:{VERSION}"))
        self.assertIn(new, self.repo.files_of(manifest_commit(self.repo)))

    def test_a_deletion_does_not_excuse_other_staged_changes(self):
        self.repo.git("rm", "-q", self.GONE)
        self.repo.write("README.md", "staged by mistake\n")
        self.repo.git("add", "README.md")
        self.refuses(r"other changes are staged.*README\.md")
        self.assertEqual(self.repo.git("diff", "--cached", "--name-only").split(), sorted([self.GONE, "README.md"]))

    def test_a_deleted_single_file_of_the_release_is_still_refused(self):
        (self.repo.root / "crowdgpt" / "__init__.py").unlink()
        self.refuses(r"missing here: crowdgpt/__init__\.py")

    def test_verify_does_not_pass_a_deletion_that_is_not_signed_yet(self):
        self.repo.release()
        (self.repo.root / self.GONE).unlink()
        with self.assertRaisesRegex(SystemExit, rf"tracked by git but missing here: {re.escape(self.GONE)}"):
            self.repo.verify()


class LineEndsTest(SigningTestCase):
    def test_a_file_that_would_be_stored_with_crlf_is_refused_before_anything_is_committed(self):
        self.repo.write(PKG, (self.repo.root / PKG).read_bytes().replace(b"\n", b"\r\n"))
        self.refuses(r"committed with CRLF line ends.*" + re.escape(PKG))

    def test_a_gitattributes_that_stores_lf_makes_a_crlf_working_tree_signable(self):
        self.repo.write(".gitattributes", "*.py text eol=lf\nclient.html text eol=lf\n")
        self.repo.git("add", ".gitattributes")
        self.repo.git("commit", "-q", "-m", "attributes")
        start = self.repo.head()
        self.repo.write(PKG, (self.repo.root / PKG).read_bytes().replace(b"\n", b"\r\n"))
        self.repo.release()
        blob = subprocess_show(self.repo, manifest_commit(self.repo), PKG)
        self.assertNotIn(b"\r", blob)
        want = hashlib.sha256(blob).hexdigest()
        self.assertIn(f"file {PKG}: {want}", self.repo.git("show", f"HEAD:{VERSION}"))
        self.assertEqual(manifest_commit(self.repo), start)                     # git stores what HEAD has: nothing to commit

    def test_the_hash_signed_is_that_of_the_committed_bytes(self):
        self.edit()
        self.repo.release()
        release = manifest_commit(self.repo)
        raw = subprocess_show(self.repo, release, PKG)
        self.assertIn(f"file {PKG}: {hashlib.sha256(raw).hexdigest()}", self.repo.git("show", f"HEAD:{VERSION}"))

    def test_verify_fails_for_a_crlf_file_in_the_signed_commit(self):
        # The case verify used to call fine: clients hash the CRLF bytes they download, which are not the signed ones.
        self.repo.release()
        signed_text = (self.repo.root / PKG).read_bytes()
        self.repo.write(PKG, signed_text.replace(b"\n", b"\r\n"))
        self.repo.git("add", PKG)
        self.repo.git("commit", "-q", "-m", "crlf")
        crlf = self.repo.head()
        self.assertIn(b"\r\n", subprocess_show(self.repo, crlf, PKG))
        lines = [l for l in self.repo.git("show", f"HEAD~1:{VERSION}").splitlines() if not l.startswith("commit:")]
        lines.insert(3, f"commit: {crlf}")
        self.repo.sign_manifest(("\n".join(lines) + "\n").encode())
        with self.assertRaisesRegex(SystemExit, rf"FAIL: {re.escape(PKG)} in commit {crlf} is not the signed one.*CRLF"):
            self.repo.verify()


def subprocess_show(repo, commit, path):
    """The bytes of `path` in `commit`, exactly as git stores them."""
    import subprocess
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo.root, capture_output=True, check=True).stdout


class VerifyTest(SigningTestCase):
    def resign(self, line):
        """Replace the commit line of the manifest just written by `line` (None: drop it), signed again."""
        lines = [l for l in self.repo.git("show", f"HEAD:{VERSION}").splitlines() if not l.startswith("commit:")]
        if line is not None: lines.insert(3, line)
        self.repo.sign_manifest(("\n".join(lines) + "\n").encode())

    def test_it_says_what_it_checked(self):
        self.repo.release()
        out = self.repo.verify()
        self.assertRegex(out, r"OK: working tree: \d+ files listed and matching")
        self.assertRegex(out, r"OK: commit [0-9a-f]{12}: client.py, client.html and \d+ files match")
        self.assertIn("verifies under the keys embedded in client.py", out)

    def test_the_working_tree_is_still_checked(self):
        self.repo.release()
        self.edit()
        with self.assertRaisesRegex(SystemExit, rf"FAIL: {re.escape(PKG)} changed after signing"):
            self.repo.verify()

    def test_the_files_at_the_commit_must_be_the_signed_ones(self):
        self.edit()
        self.repo.release()
        self.resign(f"commit: {self.start}")                                    # the commit from before the edit
        with self.assertRaisesRegex(SystemExit, rf"FAIL: .* in commit {self.start} is not the signed one"):
            self.repo.verify()

    def test_a_commit_that_does_not_hold_a_file_is_refused(self):
        self.repo.release()
        self.repo.git("checkout", "-q", "--orphan", "bare")
        self.repo.git("rm", "-rq", "--cached", ".")
        self.repo.git("commit", "-q", "--allow-empty", "-m", "empty")
        empty = self.repo.head()
        self.repo.git("checkout", "-q", "-f", "main")
        self.resign(f"commit: {empty}")
        with self.assertRaisesRegex(SystemExit, rf"FAIL: .* is not in commit {empty}"):
            self.repo.verify()

    def test_a_commit_line_a_client_would_ignore_is_a_failure(self):
        self.repo.release()
        for bad in ("commit: main", "commit: " + "A" * 40, "commit: " + self.start[:12], "commit: ../" + self.start[:30]):
            with self.subTest(bad):
                self.resign(bad)
                with self.assertRaisesRegex(SystemExit, "not 40 lowercase hex digits"):
                    self.repo.verify()

    def test_a_commit_that_is_not_here_is_said_not_failed(self):
        self.repo.release()
        shallow = Path(tempfile.mkdtemp(prefix="crowdgpt-shallow-"))              # a shallow checkout, as CI makes one
        self.addCleanup(shutil.rmtree, shallow, ignore_errors=True)
        self.repo.git("clone", "-q", "--depth", "1", f"file://{self.repo.root}", str(shallow / "c"))
        spec = importlib.util.spec_from_file_location("sign_release_shallow", shallow / "c" / "scripts" / "sign_release.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tool.cmd_verify(None)
        self.assertRegex(out.getvalue(), r"NOTE: commit [0-9a-f]{40} is not in this repository.*only the working tree was checked")
        self.assertIn("OK: working tree", out.getvalue())
        self.assertNotIn("OK: commit", out.getvalue())

    def test_a_release_without_a_commit_still_verifies_and_says_so(self):
        self.repo.release()
        self.resign(None)
        out = self.repo.verify()
        self.assertIn("NOTE: the manifest names no commit", out)
        self.assertIn("OK: working tree", out)

    def test_a_commit_that_is_not_an_ancestor_of_head_is_noted(self):
        self.edit()
        self.repo.release()
        self.repo.git("checkout", "-q", "--orphan", "squashed")                   # the same files, the history gone (a squash)
        self.repo.git("commit", "-q", "-m", "squashed")
        self.assertIn("is not an ancestor of HEAD", self.repo.verify())


if __name__ == "__main__":
    unittest.main()
