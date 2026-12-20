"""`install.sh`'s git part, run for real against a local bare origin that has `main` and `release`.

    python -m unittest tests.test_install.test_install_sync -v

No network and no Python environment: `CROWDGPT_INSTALL_SYNC_ONLY=1` makes the script stop right after it
has synced the checkout. A copy of the script is run from a scratch folder, so the repository the tests run
in is never mistaken for the checkout the script was run from. `install.bat` is covered by the text checks in
tests/test_client/test_release_branch.py.

  - an installer-owned folder that is clean and on `main` is switched to `release`;
  - one whose `client.py` was modified (the client updates it in place) stops with the extended message, and
    nothing changes;
  - a missing `origin/release` is reported as "release branch published?";
  - a developer checkout the script is run from, on `main` with a commit `release` does not have, gets a warning
    and stays on `main`;
  - rerunning the script from inside an old install (on `main`, clean, at a commit `release` contains) switches
    it to `release` too.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "install.sh"


@unittest.skipIf(sys.platform == "win32", "install.sh is the Linux/macOS installer")
@unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "needs bash and git")
class InstallSyncTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.env = {
            **os.environ,
            "HOME": str(self.tmp / "home"),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
            "CROWDGPT_INSTALL_SYNC_ONLY": "1",
        }
        (self.tmp / "home").mkdir()
        self.script = self.tmp / "bin" / "install.sh"  # a copy: not next to a client.py and a .git
        self.script.parent.mkdir()
        shutil.copy(SCRIPT, self.script)

    # ---- fixtures
    def git(self, cwd, *args):
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=self.env
        ).stdout.strip()

    def make_origin(self, *, with_release=True) -> Path:
        origin, work = self.tmp / "origin.git", self.tmp / "work"
        self.git(self.tmp, "init", "-q", "--bare", "-b", "main", str(origin))
        self.git(self.tmp, "init", "-q", "-b", "main", str(work))
        (work / "client.py").write_text("main: development\n")
        self.git(work, "add", "-A")
        self.git(work, "commit", "-qm", "main commit")
        self.git(work, "remote", "add", "origin", str(origin))
        self.git(work, "push", "-q", "origin", "main")
        if with_release:
            self.git(work, "checkout", "-q", "-b", "release")
            (work / "client.py").write_text("release: signed\n")
            self.git(work, "commit", "-qam", "release commit")
            self.git(work, "push", "-q", "origin", "release")
        return origin

    def clone(self, origin: Path, name: str) -> Path:
        dest = self.tmp / name
        self.git(self.tmp, "clone", "-q", "-b", "main", str(origin), str(dest))  # an install from before `release`
        return dest

    def run_script(self, *args, cwd=None):
        return subprocess.run(
            ["bash", str(self.script), *args],
            cwd=cwd or self.tmp,
            env=self.env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    # ---- the cases
    def test_an_owned_clean_checkout_on_main_is_switched_to_release(self):
        folder = self.clone(self.make_origin(), "CrowdGPT")
        r = self.run_script("--dir", str(folder))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "release")
        self.assertEqual((folder / "client.py").read_text(), "release: signed\n")
        self.assertIn("Synced to", r.stdout)

    def test_an_owned_checkout_the_client_updated_stops_with_the_extended_message_and_nothing_changes(self):
        folder = self.clone(self.make_origin(), "CrowdGPT")
        (folder / "client.py").write_text("updated in place by the client\n")
        r = self.run_script("--dir", str(folder))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Local changes detected", r.stderr)
        self.assertIn("updated itself", r.stderr)
        self.assertIn("stash", r.stderr)
        self.assertIn("checkout -- .", r.stderr)
        self.assertIn("delete", r.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "main")
        self.assertEqual((folder / "client.py").read_text(), "updated in place by the client\n")
        self.assertEqual(self.git(folder, "status", "--porcelain"), "M client.py")

    def test_a_missing_release_branch_is_reported(self):
        folder = self.clone(self.make_origin(with_release=False), "CrowdGPT")
        before = self.git(folder, "rev-parse", "HEAD")
        r = self.run_script("--dir", str(folder))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("release branch published?", r.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "main")
        self.assertEqual(self.git(folder, "rev-parse", "HEAD"), before)

    def develop(self, folder: Path):
        """A developer's checkout: a commit on `main` that is not in `release`."""
        (folder / "feature.py").write_text("work in progress\n")
        self.git(folder, "add", "-A")
        self.git(folder, "commit", "-qm", "my work")

    def test_a_developer_checkout_the_script_is_run_from_stays_on_main_with_a_warning(self):
        folder = self.clone(self.make_origin(), "somewhere")
        self.develop(folder)
        r = self.run_script(cwd=folder)  # no --dir: the checkout it is run from
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("development branch", r.stderr)
        self.assertIn("checkout release", r.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "main")
        self.assertEqual((folder / "client.py").read_text(), "main: development\n")

    def test_rerunning_from_inside_an_old_install_on_main_switches_it_to_release(self):
        # `cd ~/CrowdGPT && bash install.sh`: the folder is the checkout the script is run from, but it is an
        # old install: on `main`, clean, at a commit that `release` contains.
        folder = self.clone(self.make_origin(), "CrowdGPT")
        r = self.run_script(cwd=folder)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("development branch", r.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "release")
        self.assertEqual((folder / "client.py").read_text(), "release: signed\n")

    def test_an_old_install_the_client_updated_in_place_stops_with_the_extended_message_when_run_from_inside(self):
        folder = self.clone(self.make_origin(), "CrowdGPT")
        (folder / "client.py").write_text("updated in place by the client\n")
        r = self.run_script(cwd=folder)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("updated itself", r.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "main")
        self.assertEqual((folder / "client.py").read_text(), "updated in place by the client\n")

    def test_no_warning_for_an_owned_folder_or_a_checkout_on_release(self):
        origin = self.make_origin()
        folder = self.clone(origin, "CrowdGPT")
        r = self.run_script("--dir", str(folder))
        self.assertNotIn("development branch", r.stderr)
        again = self.run_script(cwd=folder)  # now on release, run from inside
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertNotIn("development branch", again.stderr)
        self.assertEqual(self.git(folder, "symbolic-ref", "--short", "HEAD"), "release")


if __name__ == "__main__":
    unittest.main()
