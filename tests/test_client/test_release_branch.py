"""Where releases live: the `release` branch, and what points at it.

`main` is the development branch and `release` holds signed releases only (docs/guides/release-signing.md).
A client, the installers and the image workflows must follow `release`; nothing here needs the network.
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr  # noqa: E402
from support.client_files import REPO  # noqa: E402

client = tcr.client
RAW = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/"


class UpdateUrlsTest(unittest.TestCase):
    def test_all_four_update_urls_point_at_the_release_branch(self):
        self.assertEqual(client.VERSION_URL, RAW + "release/docs/version.txt")
        self.assertEqual(client.CLIENT_URL, RAW + "release/client.py")
        self.assertEqual(client.HTML_URL, RAW + "release/client.html")
        self.assertEqual(client.PACKAGE_URL, RAW + "release/")
        self.assertEqual(client.VERSION_SIG_URL, client.VERSION_URL + ".sig")

    def test_no_other_update_url_in_the_client_names_main(self):
        # Only the page's message of the day reads `main` (its content is docs, not code).
        text = (REPO / "client.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(re.escape(RAW) + r"main/", text), [])


class InstallerTest(unittest.TestCase):
    def test_installers_clone_the_release_branch(self):
        sh, bat = (REPO / "install.sh").read_text(), (REPO / "install.bat").read_text()
        self.assertIn('git clone -b release "$REPO_URL"', sh)
        self.assertIn('git clone -b release "%REPO_URL%"', bat)
        self.assertNotIn("-b main", sh + bat)

    def test_an_installer_made_checkout_on_main_follows_release_and_others_are_left_alone(self):
        sh, bat = (REPO / "install.sh").read_text(), (REPO / "install.bat").read_text()
        self.assertRegex(sh, r'OWNED" -eq 1 && "\$BRANCH" == "main" \]\]; then BRANCH=release; SWITCH=1')
        self.assertIn('git checkout -q -B "$BRANCH" "origin/$BRANCH"', sh)
        self.assertIn('if defined OWNED if "!BRANCH!"=="main"', bat)
        # only the folder the installer manages is "owned" (two ways to name it), or a clean old install on main
        # that the script was run from (the ancestor rule): not any checkout the script was run from
        self.assertEqual(len(re.findall(r"^\s*OWNED=1\s*$", sh, re.M)), 3)
        self.assertIn('if exist "%REPO_DIR%\\.git" ( set "OWNED=1" & goto have_repo )', bat)

    def test_an_old_install_run_from_inside_counts_as_the_installers_own(self):
        sh, bat = (REPO / "install.sh").read_text(), (REPO / "install.bat").read_text()
        self.assertIn("git merge-base --is-ancestor HEAD origin/release", sh)
        self.assertIn("git merge-base --is-ancestor HEAD origin/release", bat)
        # the fetch comes first, so that origin/release exists when the ownership is decided
        self.assertLess(sh.index('git fetch --all --prune --tags'), sh.index("--is-ancestor"))
        self.assertLess(bat.index("git fetch --all --prune --tags"), bat.index("--is-ancestor"))
        self.assertLess(sh.index("--is-ancestor"), sh.index('"$OWNED" -eq 1 && "$BRANCH" == "main"'))
        self.assertLess(bat.index("--is-ancestor"), bat.index('if defined OWNED if "!BRANCH!"=="main"'))

    def test_paths_inside_parenthesised_blocks_of_install_bat_use_delayed_expansion(self):
        # %VAR% is expanded when a whole ( ... ) block is read: a ")" in a folder name ends the block early.
        # In the clone/sync part, a line of a multi-line block (or one that opens one) must not expand %CD%,
        # %REPO_DIR% or %TEMP% outside quotes.
        bat = (REPO / "install.bat").read_text()
        start, end = bat.index("REM ---- 2. clone/sync ----"), bat.index("REM ---- 3. installer.py ----")
        depth, offenders = 0, []
        for line in bat[start:end].splitlines():
            if line.lstrip().upper().startswith("REM "):
                continue
            plain = re.sub(r'"[^"]*"', "", line).replace("^(", "").replace("^)", "")   # a ")" in quotes is safe
            if (depth > 0 or "(" in plain) and re.search(r"%(CD|REPO_DIR|TEMP)%", plain):
                offenders.append(line.strip())
            depth += plain.count("(") - plain.count(")")
        self.assertEqual(depth, 0)
        self.assertEqual(offenders, [])
        # and the top of the file: the installer.py backup block
        self.assertIn('set "INSTALLER_BACKUP=!TEMP!\\', bat)

    def test_both_installers_explain_files_the_client_updated_and_warn_about_main(self):
        sh, bat = (REPO / "install.sh").read_text(), (REPO / "install.bat").read_text()
        for text in (sh, bat):
            self.assertIn("client.py, client.html", text)
            self.assertIn("checkout -- .", text)
            self.assertIn("checkout release", text)
            self.assertIn("development branch", text)
        # the dirty check still comes before the switch
        self.assertLess(sh.index("Local changes detected"), sh.index('git checkout -q -B "$BRANCH"'))
        self.assertLess(bat.index("local changes detected"), bat.index("git checkout -q -B !BRANCH!"))

    def test_the_install_commands_fetch_the_bootstrap_from_main(self):
        pages = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "docs").glob("**/install/index.html"))   # the site, in every language
        self.assertIn("docs/install/index.html", pages)
        for name in ("README.md", "docs/easy_install.md", *pages):
            text = (REPO / name).read_text(encoding="utf-8")
            found = re.findall(re.escape(RAW) + r"([^/]+)/install\.(?:sh|bat)", text)
            self.assertTrue(found, name)
            self.assertEqual(set(found), {"main"}, name)

    def test_every_bootstrap_fetches_the_installer_from_release(self):
        sh, bat = (REPO / "install.sh").read_text(), (REPO / "install.bat").read_text()
        frozen = (REPO / "installer_bootstrap.py").read_text(encoding="utf-8")
        for text in (sh, bat, frozen):
            self.assertEqual(re.findall(re.escape(RAW) + r"([^/]+)/installer\.py", text), ["release"])
        self.assertIn('if [[ "$BRANCH" == "release" ]]', sh)
        self.assertIn('if "!BRANCH!"=="release"', bat)

    def test_install_bat_does_not_overwrite_synced_repo_installer_py(self):
        raw = (REPO / "install.bat").read_bytes()
        raw.decode("ascii")
        bat = raw.decode("ascii")
        self.assertNotIn(r'copy /y "!INSTALLER_BACKUP!" "!CD!\installer.py"', bat)
        self.assertNotIn(r'copy /y "!INSTALLER_BACKUP!" "%CD%\installer.py"', bat)
        self.assertIn('set "INSTALLER_PY=!INSTALLER_BACKUP!"', bat)
        self.assertIn('if defined INSTALLER_BACKUP del /q "!INSTALLER_BACKUP!"', bat)
        self.assertIn('if exist "!INSTALLER_VENV!" rmdir /s /q "!INSTALLER_VENV!"', bat)
        self.assertIn('if not defined HEADLESS pause', bat)
        # Only explicit --headless skips pause (not the interactive WebView2 fallback).
        self.assertEqual(bat.count('set "HEADLESS=1"'), 1)


class ReleasePushDocsTest(unittest.TestCase):
    def test_a_release_is_pushed_to_main_and_release_in_one_atomic_push(self):
        names = ("SECURITY.md", "docs/guides/release-signing.md", "README.md", "docs/guides/autoupdate.md",
                 "docs/CHANGELOG.md", "scripts/sign_release.py")
        for name in names:
            text = (REPO / name).read_text(encoding="utf-8")
            flat = re.sub(r"[\s#]+", " ", text)
            self.assertIn("git push --atomic origin main main:release", flat, name)
            self.assertNotIn("git push origin main:release", flat, name)
            self.assertNotIn("push of `main` first", flat, name)


class WorkflowTest(unittest.TestCase):
    def read(self, name):
        return (REPO / ".github" / "workflows" / name).read_text(encoding="utf-8")

    def test_the_signature_check_runs_on_release_and_pull_requests_targeting_it(self):
        text = self.read("checks.yml")
        step = text[text.index("name: Release signature matches client files"):]
        step = step[:step.index("run: python scripts/sign_release.py verify")]
        self.assertIn("github.ref == 'refs/heads/release'", step)
        self.assertIn("github.event_name == 'push' || github.event_name == 'workflow_dispatch'", step)
        self.assertIn("github.base_ref == 'release'", step)
        self.assertIn("!github.event.repository.fork", step)
        self.assertNotIn("main", step)

    def test_the_images_are_published_from_release(self):
        for name in ("rocm-images.yml", "xpu-cuda-cpu-images.yml"):
            text = self.read(name)
            self.assertIn("branches: [release]", text, name)
            self.assertIn("github.ref == 'refs/heads/release'", text, name)
            self.assertNotIn("refs/heads/main", text, name)
        for name in ("DOCKER.md", "SECURITY.md"):
            text = (REPO / name).read_text(encoding="utf-8")
            self.assertIn("@refs/heads/release", text, name)
            self.assertNotIn("@refs/heads/main", text, name)


if __name__ == "__main__":
    unittest.main()
