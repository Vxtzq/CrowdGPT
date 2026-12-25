"""scripts/changelog.py: the notes in changes/next/, CHANGELOG.md and the changelog page.

The cases that matter most are the ones a release would get wrong quietly: a second signature
of the same version, a note that slips HTML onto crowdgpt.net, a page edited by hand around the
generated part, and the signed release files, which the tool must never write.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import changelog as cl  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

CHANGELOG = """# Changelog

Intro line.

## 4.31 - 2026-12-16

### New
- The leaderboard shows tokens a second (#323).

### Fixed
- Stop finishes the Cross-check step (#319).

## 4.24 - 2026-12-10

This is the oldest version the server still accepts.

### Changed
- Smaller uploads for the lookup table (#261).
"""

PAGE = """<!doctype html><html lang="{lang}"><body><article><h1>Hand-written title</h1>
<!-- changelog:versions -->old<!-- /changelog:versions -->
<p>Hand-written footer</p></article>
<nav class="toc"><ul><!-- changelog:toc --><!-- /changelog:toc --></ul></nav></body></html>
"""

SERVER = """# Changelog

Server intro.

## 3.1 - 2026-12-20

### Security
- Two fixes that were reported privately (#105).

## 3.0 - 2026-12-19

### New
- The server has a version (#102).
"""


class _Repo(unittest.TestCase):
    """A throwaway copy of the parts of the repository the tool reads and writes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "changes" / "next").mkdir(parents=True)
        (self.root / "CHANGELOG.md").write_text(CHANGELOG)
        (self.root / "client.py").write_text('CLIENT_VERSION = "4.32"\n')
        for lang, spec in cl.LANGS.items():
            page = self.root / "docs" / spec["dir"] / "changelog" / "index.html"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(PAGE.format(lang=lang))

    def note(self, name, text):
        (self.root / "changes" / "next" / name).write_text(text + "\n")

    def changelog(self):
        return (self.root / "CHANGELOG.md").read_text()

    def server(self, text=SERVER):
        path = self.root / "changes" / "server" / "CHANGELOG.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def page(self, lang="en"):
        return (self.root / "docs" / cl.LANGS[lang]["dir"] / "changelog" / "index.html").read_text(encoding="utf-8")


class RepositoryFilesTest(unittest.TestCase):
    def test_the_real_changelog_and_notes_are_well_formed(self):
        self.assertTrue(cl.check(REPO).startswith("OK:"))

    def test_the_real_changelog_is_written_back_unchanged(self):
        text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(cl.format_changelog(*cl.parse_changelog(text)), text)


class ParseTest(unittest.TestCase):
    def test_versions_compare_as_numbers(self):
        self.assertLess(cl.version_key("4.9"), cl.version_key("4.10"))
        self.assertLess(cl.version_key("0.12"), cl.version_key("1"))

    def test_problems_name_the_line(self):
        for text, words in (
            ("## 4.31 - 16/12/2026\n", "not a date"),
            ("## four - 2026-12-16\n", "not a version"),
            ("## 4.31 - 2026-12-16\n### Added\n- A thing (#1).\n", "unknown kind"),
            ("## 4.31 - 2026-12-16\n### Fixed\n- a.\n### New\n- b.\n", "order"),
            ("## 4.31 - 2026-12-16\n### Fixed\n- <b>bold</b>.\n", "no HTML"),
            ("## 4.31 - 2026-12-16\n### Fixed\n- No full stop\n", "full stop"),
            ("## 4.24 - 2026-12-10\n## 4.31 - 2026-12-16\n", "newest first"),
            ("## Unreleased\n", "expected"),
        ):
            with self.subTest(text=text), self.assertRaises(cl.ChangelogError) as e:
                cl.parse_changelog(text)
            self.assertIn(words, str(e.exception))


class NotesTest(_Repo):
    def test_notes_that_break_the_rules_are_refused(self):
        cases = {
            "332.added.md": "Fine sentence.",
            "notes.md": "Fine sentence.",
            "333.fixed.md": "",
            "334.fixed.md": "No full stop",
            "335.fixed.md": "Uses <script>alert(1)</script> here.",
            "336.fixed.md": "See [this](https://example.com) for more.",
            "337.fixed.md": "Already numbered (#337).",
            "338.fixed.md": "# A heading\nThen text.",
            "339.fixed.md": "Too long. " * 60,
            "340.fixed.md": "An `open code span.",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                folder = self.root / "changes" / "next"
                shutil.rmtree(folder)
                folder.mkdir()
                self.note(name, text)
                with self.assertRaises(cl.ChangelogError):
                    cl.read_notes(self.root)

    def test_the_number_goes_inside_the_last_sentence(self):
        self.note("270-272-273.fixed.md", "A finished task is no longer lost.")
        self.assertEqual(cl.read_notes(self.root)[0].entry(), "A finished task is no longer lost (#270, #272, #273).")


class ReleaseTest(_Repo):
    def test_release_moves_the_notes_and_sorts_them(self):
        self.note("332.fixed.md", "Slow uploads work.")
        self.note("281.fixed.md", "The memory check is back.")
        self.note("340.new.md", "Windows gets the `crowdgpt` command.")
        self.assertTrue(cl.release("4.32", "2026-12-18", self.root))
        _, versions = cl.parse_changelog(self.changelog())
        top = versions[0]
        self.assertEqual((top.number, top.day), ("4.32", "2026-12-18"))
        self.assertEqual(top.items["fixed"], ["The memory check is back (#281).", "Slow uploads work (#332)."])
        self.assertEqual(top.items["new"], ["Windows gets the `crowdgpt` command (#340)."])
        self.assertEqual(cl.read_notes(self.root), [])

    def test_running_it_twice_changes_nothing(self):
        self.note("332.fixed.md", "Slow uploads work.")
        cl.release("4.32", "2026-12-18", self.root)
        before = self.changelog()
        self.assertFalse(cl.release("4.32", "2026-12-18", self.root))
        self.assertEqual(self.changelog(), before)

    def test_a_new_signature_adds_notes_and_keeps_the_date(self):
        self.note("332.fixed.md", "Slow uploads work.")
        cl.release("4.32", "2026-12-18", self.root)
        self.note("341.changed.md", "AMD cards show by family.")
        self.assertTrue(cl.release("4.32", "2026-12-20", self.root))
        top = cl.parse_changelog(self.changelog())[1][0]
        self.assertEqual(top.day, "2026-12-18")
        self.assertEqual(top.items["changed"], ["AMD cards show by family (#341)."])
        self.assertEqual(top.items["fixed"], ["Slow uploads work (#332)."])

    def test_only_the_notes_of_the_signed_commit_are_used(self):
        self.note("332.fixed.md", "Slow uploads work.")
        self.note("341.changed.md", "Merged after the signature.")
        cl.release("4.32", "2026-12-18", self.root, only={"332.fixed.md"})
        self.assertNotIn("341", self.changelog())
        self.assertEqual([n.path.name for n in cl.read_notes(self.root)], ["341.changed.md"])

    def test_a_version_without_notes_says_so(self):
        cl.release("4.32", "2026-12-18", self.root)
        top = cl.parse_changelog(self.changelog())[1][0]
        self.assertEqual(top.note, cl.INTERNAL_ONLY)
        self.note("332.fixed.md", "Slow uploads work.")
        cl.release("4.32", "2026-12-18", self.root)
        self.assertEqual(cl.parse_changelog(self.changelog())[1][0].note, "")

    def test_an_older_version_goes_in_its_place(self):
        cl.release("4.25", "2026-12-13", self.root)
        numbers = [v.number for v in cl.parse_changelog(self.changelog())[1]]
        self.assertEqual(numbers, ["4.31", "4.25", "4.24"])

    def test_bad_arguments_are_refused(self):
        for number, day in (("4.x", "2026-12-18"), ("4.32", "18-12-2026")):
            with self.subTest(number=number, day=day), self.assertRaises(cl.ChangelogError):
                cl.release(number, day, self.root)


class RenderTest(_Repo):
    def test_inline_escapes_html_and_links_pull_requests(self):
        out = cl.inline("Don't run <script> (#332), use `--doctor <x>`.")
        self.assertNotIn("<script>", out)
        self.assertIn("&lt;script&gt;", out)
        self.assertIn('<a href="https://github.com/Vxtzq/CrowdGPT/pull/332">332</a>', out)
        self.assertIn("<code>--doctor &lt;x&gt;</code>", out)
        self.assertIn("Don\u2019t", out)

    def test_render_fills_every_language_and_keeps_the_hand_written_parts(self):
        self.note("332.fixed.md", "Slow uploads work.")
        written = cl.render(self.root)
        self.assertEqual(len(written), len(cl.LANGS) + 1)   # the pages and the feed
        en = (self.root / "docs" / "changelog" / "index.html").read_text()
        self.assertIn("Hand-written title", en)
        self.assertIn("Hand-written footer", en)
        self.assertNotIn(">old<", en)
        self.assertIn('id="v4-32"', en)                     # client.py says 4.32 is next
        self.assertIn("Not released yet", en)
        self.assertIn('<time datetime="2026-12-16">16 December 2026</time>', en)
        self.assertIn('<a href="#v4-31">4.31, 16 Dec</a>', en)
        self.assertIn("Older versions are in the", en)      # 4.24 is not the first version
        pt = (self.root / "docs" / "pt" / "changelog" / "index.html").read_text()
        self.assertIn("16 de dezembro de 2026", pt)
        self.assertIn("Corrigido", pt)
        self.assertIn('<ul lang="en">', pt)
        self.assertEqual(cl.render(self.root), [])          # nothing left to change

    def test_render_needs_the_markers(self):
        (self.root / "docs" / "fr" / "changelog" / "index.html").write_text("<html>no markers</html>")
        with self.assertRaises(cl.ChangelogError) as e:
            cl.render(self.root)
        self.assertIn("docs/fr/changelog/index.html", str(e.exception))

    def test_no_next_section_without_notes_and_no_number_when_unknown(self):
        cl.render(self.root)
        self.assertNotIn("rel-next", (self.root / "docs" / "changelog" / "index.html").read_text())
        (self.root / "client.py").write_text('CLIENT_VERSION = "4.31"\n')
        self.note("332.fixed.md", "Slow uploads work.")
        cl.render(self.root)
        en = (self.root / "docs" / "changelog" / "index.html").read_text()
        self.assertIn('id="next"', en)
        self.assertIn("Next version", en)

    def test_dates_read_naturally_in_each_language(self):
        want = {"en": "16 December 2026", "pt": "16 de dezembro de 2026", "es": "16 de diciembre de 2026",
                "fr": "16 décembre 2026", "de": "16. Dezember 2026", "zh": "2026年12月16日", "ja": "2026年12月16日"}
        for lang, text in want.items():
            self.assertEqual(cl.nice_date("2026-12-16", lang), text)

    def test_the_feed_is_valid_atom(self):
        cl.render(self.root)
        doc = xml.dom.minidom.parse(str(self.root / "docs" / "changelog" / "feed.xml"))
        self.assertEqual(len(doc.getElementsByTagName("entry")), 2)

    def test_release_notes_for_github(self):
        text = cl.notes_markdown("4.31", self.root)
        self.assertTrue(text.startswith("### New\n- The leaderboard shows tokens a second (#323)."))
        self.assertTrue(text.rstrip().endswith("https://www.crowdgpt.net/changelog/#v4-31"))

    def test_the_signed_release_files_are_never_written(self):
        signed = {"docs/version.txt": "4.31\n", "docs/version.txt.sig": "sig\n", "docs/CNAME": "www.crowdgpt.net\n"}
        for rel, text in signed.items():
            (self.root / rel).write_text(text)
        self.note("332.fixed.md", "Slow uploads work.")
        cl.render(self.root)
        cl.release("4.32", "2026-12-18", self.root)
        written = cl.render(self.root)
        for rel, text in signed.items():
            self.assertEqual((self.root / rel).read_text(), text)
        allowed = ("CHANGELOG.md", "changes/next/", "docs/changelog/") + tuple(
            f"docs/{s['dir']}changelog/" for s in cl.LANGS.values())
        for path in written:
            self.assertTrue(path.relative_to(self.root).as_posix().startswith(allowed), path)


class ServerTest(_Repo):
    """The server's versions, from the copy of its CHANGELOG.md, on the same page."""

    def test_without_the_server_copy_the_page_has_no_tabs(self):
        cl.render(self.root)
        en = self.page()
        self.assertNotIn("rel-tabs", en)
        self.assertNotIn('id="server"', en)

    def test_the_server_versions_get_their_own_panel(self):
        self.server()
        cl.render(self.root)
        en = self.page()
        self.assertIn('<a class="rel-tab" href="#client">Client</a><a class="rel-tab" href="#server">Server</a>', en)
        self.assertIn('<div class="rel-panel" id="client">', en)
        self.assertIn('<div class="rel-panel" id="server">', en)
        self.assertLess(en.index('id="v4-31"'), en.index('id="server"'))
        self.assertIn('<h2 id="server-v3-1">', en)
        self.assertEqual(en.count('<span class="rel-badge">Latest</span>'), 2)
        self.assertIn('<a href="https://github.com/Vxtzq/CrowdGPT-Server/pull/102">102</a>', en)
        self.assertIn('<a href="https://github.com/Vxtzq/CrowdGPT/pull/323">323</a>', en)
        self.assertIn('<li class="rel-toc-server"><a href="#server-v3-1">3.1, 20 Dec</a></li>', en)
        self.assertIn('href="https://github.com/Vxtzq/CrowdGPT-Server/commits/main"', en)
        pt = self.page("pt")
        self.assertIn('href="#client">Cliente</a>', pt)
        self.assertIn('href="#server">Servidor</a>', pt)
        self.assertEqual(cl.render(self.root), [])          # nothing left to change

    def test_a_long_server_history_is_grouped_like_the_client(self):
        self.server("# Changelog\n\n" + "".join(
            f"## 3.{n} - 2026-12-{n + 1:02d}\n\n### Fixed\n- Fix {n} (#{100 + n}).\n\n" for n in range(23, -1, -1)))
        cl.render(self.root)
        en = self.page()
        toc = en[en.index('<li class="rel-toc-server rel-toc-head rel-toc-label">Server</li>'):]
        toc = toc[:toc.index("</ul>")]
        items = toc.split("</li>")[1:-1]
        self.assertEqual(len(items), 8 + 1 + 1, items)
        self.assertEqual(items[0], '<li class="rel-toc-server"><a href="#server-v3-23">3.23, 24 Dec</a>')
        self.assertEqual(items[7], '<li class="rel-toc-server"><a href="#server-v3-16">3.16, 17 Dec</a>')
        self.assertEqual(items[8], '<li class="rel-toc-server rel-toc-head">Older')
        self.assertEqual(items[9], '<li class="rel-toc-server"><a href="#server-v3-15">3.0 \u2013 3.15 '
                                   '<span class="rel-toc-count">(16)</span></a>')
        self.assertIn('<h2 id="server-v3-0">', en)            # every version still has its section
        self.assertEqual(cl.render(self.root), [])

    def test_server_anchors_never_clash_with_client_ones(self):
        self.server(SERVER.replace("3.1", "4.31"))
        cl.render(self.root)
        en = self.page()
        self.assertEqual(en.count('id="v4-31"'), 1)
        self.assertEqual(en.count('id="server-v4-31"'), 1)

    def test_every_language_names_both_parts(self):
        for spec in cl.LANGS.values():
            self.assertTrue(spec["client"] and spec["server"] and spec["server_intro"])
            self.assertIn("{link}", spec["server_older"])

    def test_the_feed_has_both(self):
        self.server()
        cl.render(self.root)
        doc = xml.dom.minidom.parse(str(self.root / "docs" / "changelog" / "feed.xml"))
        titles = [e.getElementsByTagName("title")[0].firstChild.data for e in doc.getElementsByTagName("entry")]
        self.assertEqual(titles, ["CrowdGPT server 3.1", "CrowdGPT server 3.0", "CrowdGPT 4.31", "CrowdGPT 4.24"])

    def test_a_broken_server_copy_names_its_file(self):
        self.server(SERVER.replace("## 3.0 - 2026-12-19", "## 3.0"))
        with self.assertRaises(cl.ChangelogError) as e:
            cl.render(self.root)
        self.assertIn("changes/server/CHANGELOG.md", str(e.exception))

    def test_check_counts_the_server_versions(self):
        self.server()
        self.assertIn("2 server versions", cl.check(self.root))

    def test_server_check_vets_a_download(self):
        good = self.server()
        bad = self.root / "bad.md"
        bad.write_text(SERVER.replace("### Security", "### Hotfix"))
        with open(os.devnull, "w") as quiet:
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = quiet
            try:
                self.assertEqual(cl.main(["server-check", str(good)]), 0)
                self.assertEqual(cl.main(["server-check", str(bad)]), 1)
            finally:
                sys.stdout, sys.stderr = old_out, old_err


class SideListTest(unittest.TestCase):
    """The list of versions beside the page: recent release lines one by one, the rest grouped."""

    NUMBERS = ["4.13.1", "4.13.0", "4.12", "4.11", "4.10", "4.9", "4.8", "4.7", "4.6",
               "4.5", "4.4", "3.1", "3.0", "2.0", "1", "0.5"]

    def items(self, lang="en"):
        text = "# Changelog\n\n" + "".join(
            f"## {n} - 2026-12-{31 - i:02d}\n\nNo notes were kept for this version.\n\n"
            for i, n in enumerate(self.NUMBERS))
        return cl.toc_items(cl.parse_changelog(text)[1], lang)

    def test_a_version_and_its_fixes_are_one_line(self):
        self.assertEqual(cl.release_line("4.33"), cl.release_line("4.33.1"))
        items = self.items()
        self.assertEqual(items[0], '<li><a href="#v4-13-1">4.13, 31 Dec</a></li>')
        self.assertFalse(any("#v4-13-0" in i for i in items))

    def test_older_versions_are_grouped_by_major(self):
        items = self.items()
        self.assertEqual(len(items), 8 + 1 + 5)
        self.assertEqual(items[8], '<li class="rel-toc-head">Older</li>')
        self.assertEqual(items[9], '<li><a href="#v4-5">4.4 \u2013 4.5 <span class="rel-toc-count">(2)</span></a></li>')
        self.assertIn('<a href="#v3-1">3.x <span class="rel-toc-count">(2)</span>', items[10])
        self.assertIn('<a href="#v0-5">0.x <span class="rel-toc-count">(1)</span>', items[13])
        self.assertIn("Mais antigas", self.items("pt")[8])

    def test_a_short_history_is_not_grouped(self):
        self.NUMBERS = ["4.31", "4.30", "4.29"]
        self.assertFalse(any("rel-toc-head" in i for i in self.items()))


@unittest.skipUnless(shutil.which("git"), "needs git")
class _GitRepo(_Repo):
    def git(self, *args):
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        return subprocess.run(["git", *args], cwd=self.root, env=env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self, files, title="change"):
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", title)
        return self.git("rev-parse", "HEAD")


class NeedsNoteTest(_GitRepo):
    def setUp(self):
        super().setUp()
        self.git("init", "-q", "-b", "main")
        self.base = self.commit({"tests/test_x.py": "x = 1\n"})

    def test_a_client_change_without_a_note_is_reported(self):
        head = self.commit({"client.py": 'CLIENT_VERSION = "4.33"\n', "docker/run.sh": "echo\n"})
        self.assertEqual(sorted(cl.needs_note(self.base, head, self.root)), ["client.py", "docker/run.sh"])

    def test_a_change_inside_the_client_package_is_reported(self):
        head = self.commit({"crowdgpt/client/model/kernels.py": "x = 1\n", "crowdgpt/ng/eval.py": "x = 1\n"})
        self.assertEqual(cl.needs_note(self.base, head, self.root), ["crowdgpt/client/model/kernels.py"])

    def test_a_note_or_a_change_nobody_runs_is_fine(self):
        head = self.commit({"client.py": "x\n", "changes/next/400.fixed.md": "Fixed a thing.\n"})
        self.assertEqual(cl.needs_note(self.base, head, self.root), [])
        self.git("checkout", "-q", "-b", "docs", self.base)
        head = self.commit({"tests/test_x.py": "x = 2\n", "docs/index.html": "<p>hi</p>\n"})
        self.assertEqual(cl.needs_note(self.base, head, self.root), [])


class UnnotedCommitsTest(_GitRepo):
    """Commits pushed straight to main never meet the pull request check, so their titles fill in."""

    def setUp(self):
        super().setUp()
        self.git("init", "-q", "-b", "main")
        self.sign("4.31", "Client v4.31")

    def sign(self, number, title):
        return self.commit({"client.py": f'CLIENT_VERSION = "{number}"\n', "docs/version.txt": f"{number}\nsha256: x\n",
                            "docs/version.txt.sig": f"signature of {number} {title}\n"}, title)

    def release(self, number, signed):
        cl.release(number, "2026-12-20", self.root, signed=signed)
        return cl.parse_changelog(self.changelog())[1][0]

    def test_titles_stand_in_for_missing_notes(self):
        self.commit({"client.html": "a"}, "Add loss chart selector")
        self.commit({"client.html": "b"}, "Fix UI renderer memory growth.")
        self.commit({"client.py": "c"}, "swap predictions and loss cards")
        self.commit({"installer.py": "d"}, "Remove the old welcome page")
        top = self.release("4.32", self.sign("4.32", "Client v4.32"))
        self.assertEqual(top.items, {"new": ["Add loss chart selector."], "changed": ["Swap predictions and loss cards."],
                                     "fixed": ["Fix UI renderer memory growth."], "removed": ["Remove the old welcome page."]})
        self.assertEqual(top.note, "")

    def test_titles_that_say_nothing_or_touch_nothing_people_run_are_left_out(self):
        self.commit({"client.py": "a"}, "Update client.py")
        self.commit({"install.sh": "b"}, "Add files via upload")
        self.commit({"client.html": "c"}, "Fix <b> in https://example.org")
        self.commit({"docs/index.html": "d"}, "Site: new chart")
        top = self.release("4.32", self.sign("4.32", "v4.32 client release"))
        self.assertEqual((top.items, top.note), ({}, cl.INTERNAL_ONLY))

    def test_pull_requests_and_commits_with_a_note_are_not_repeated(self):
        self.git("checkout", "-q", "-b", "work")
        self.commit({"client.py": "a"}, "Work inside a pull request")
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--no-ff", "-m", "Merge pull request #400 from someone/work", "work")
        self.commit({"client.py": "b"}, "Squashed pull request (#401)")
        self.commit({"client.py": "c", "changes/next/402.fixed.md": "Fixed a thing.\n"}, "Fix it and say so")
        top = self.release("4.32", self.sign("4.32", "Client v4.32"))
        self.assertEqual(top.items, {"fixed": ["Fixed a thing (#402)."]})

    def test_only_commits_since_the_version_before_count(self):
        self.commit({"client.py": "a"}, "Fix something in 4.32")
        self.sign("4.32", "Client v4.32")
        self.commit({"client.py": "b"}, "Fix something in 4.33")
        self.sign("4.33", "Client v4.33")
        signed = self.sign("4.33", "Sign 4.33 again")
        self.assertEqual(self.release("4.33", signed).items, {"fixed": ["Fix something in 4.33."]})

    def test_a_section_rewritten_by_hand_stays_that_way(self):
        self.commit({"client.py": "a"}, "Fix UI renderer memory growth")
        signed = self.sign("4.32", "Client v4.32")
        self.release("4.32", signed)
        path = self.root / "CHANGELOG.md"
        path.write_text(self.changelog().replace("Fix UI renderer memory growth.", "The window stays small."))
        self.assertFalse(cl.release("4.32", "2026-12-20", self.root, signed=signed))
        self.assertIn("The window stays small.", self.changelog())
        self.assertNotIn("renderer", self.changelog())


if __name__ == "__main__":
    unittest.main()
