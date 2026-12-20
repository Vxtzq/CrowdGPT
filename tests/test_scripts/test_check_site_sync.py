"""The site-sync guard, tested the way the thing it guards went wrong.

The status page merged with a green CI, so the interesting cases here are the
ones a normal test suite misses: a change that is entirely inside the directory
nobody publishes, and a comparison that cannot be made at all.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))

from scripts.check_site_sync import (  # noqa: E402
    ZERO_SHA, changed_paths, main, violations,
)


class ViolationsTest(unittest.TestCase):
    def test_a_website_change_alone_is_a_violation(self):
        self.assertEqual(violations(["website/status.html"]),
                         ["website/status.html"])

    def test_the_merge_that_started_this(self):
        # The real shape of the merge: status page edited, metrics page deleted,
        # nothing under docs/.
        changed = ["website/status.html", "website/metrics.html"]
        self.assertEqual(violations(changed), changed)

    def test_a_website_change_with_a_docs_change_passes(self):
        self.assertEqual(violations(["website/status.html", "docs/status.html"]), [])

    def test_docs_alone_passes(self):
        self.assertEqual(violations(["docs/index.html"]), [])

    def test_unrelated_paths_pass(self):
        self.assertEqual(violations(["client.py", "tests/test_x.py", "README.md"]), [])

    def test_an_empty_change_passes(self):
        self.assertEqual(violations([]), [])

    def test_blank_entries_are_ignored(self):
        self.assertEqual(violations(["", "  ", "website/a.html"]), ["website/a.html"])

    def test_only_the_offending_paths_are_listed(self):
        changed = ["website/a.html", "client.py", "website/b.html"]
        self.assertEqual(violations(changed), ["website/a.html", "website/b.html"])

    def test_similar_names_are_not_confused(self):
        # "website-old/" is not the published copy either way, and "docsfoo" is
        # not docs/. A prefix check must be on the directory boundary.
        self.assertEqual(violations(["website-old/a.html"]), [])
        self.assertEqual(violations(["website/a.html", "docsfoo/x.html"]),
                         ["website/a.html"])

    def test_the_directory_itself_counts(self):
        self.assertEqual(violations(["website"]), ["website"])


class CommandLineTest(unittest.TestCase):
    def run_main(self, argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_a_violation_exits_one_and_explains_why(self):
        code, _, err = self.run_main(["--paths", "website/status.html"])
        self.assertEqual(code, 1)
        self.assertIn("website/status.html", err)
        self.assertIn("docs/", err)

    def test_a_consistent_change_exits_zero(self):
        code, out, _ = self.run_main(
            ["--paths", "website/status.html", "docs/status.html"])
        self.assertEqual(code, 0)
        self.assertIn("consistent", out)

    def test_no_base_means_nothing_to_check(self):
        code, out, _ = self.run_main(["--base", ZERO_SHA])
        self.assertEqual(code, 0)
        self.assertIn("nothing to check", out)

    def test_an_unreadable_base_fails_closed(self):
        # A guard that cannot look must not report success.
        code, _, err = self.run_main(["--base", "no-such-ref-xyz",
                                      "--cwd", tempfile.gettempdir()])
        self.assertEqual(code, 2)
        self.assertIn("fails closed", err)


class GitBackedTest(unittest.TestCase):
    """One real repository, so the diff plumbing is exercised too."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="sitesync-")
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)

        def git(*args):
            subprocess.run(["git", *args], cwd=self.dir, check=True,
                           capture_output=True, text=True)

        git("init", "-q", "-b", "main")
        git("config", "user.email", "test@example.com")
        git("config", "user.name", "test")
        for path, body in (("website/status.html", "old"),
                           ("docs/index.html", "home")):
            full = os.path.join(self.dir, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as handle:
                handle.write(body)
        git("add", "-A")
        git("commit", "-q", "-m", "base")
        self.base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.dir,
                                   capture_output=True, text=True).stdout.strip()

    def write(self, path: str, body: str) -> None:
        full = os.path.join(self.dir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as handle:
            handle.write(body)

    def commit(self, message: str = "change") -> None:
        """The guard compares commits, so a test change has to be one."""
        subprocess.run(["git", "add", "-A"], cwd=self.dir, check=True,
                       capture_output=True, text=True)
        subprocess.run(["git", "commit", "-q", "-m", message], cwd=self.dir,
                       check=True, capture_output=True, text=True)

    def test_changed_paths_reads_the_diff(self):
        self.write("website/status.html", "new")
        self.commit()
        paths = changed_paths(self.base, cwd=self.dir)
        self.assertEqual(paths, ["website/status.html"])

    def test_a_website_only_commit_is_caught_end_to_end(self):
        self.write("website/status.html", "new")
        self.commit()
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--base", self.base, "--cwd", self.dir])
        self.assertEqual(code, 1)
        self.assertIn("website/status.html", err.getvalue())

    def test_the_same_change_mirrored_into_docs_passes(self):
        self.write("website/status.html", "new")
        self.write("docs/status.html", "new")
        self.commit()
        code, _, _ = self.run_main(["--base", self.base, "--cwd", self.dir])
        self.assertEqual(code, 0)

    def run_main(self, argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()


if __name__ == "__main__":
    unittest.main()
