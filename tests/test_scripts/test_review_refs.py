"""The documentation review in docs/review/ stays in sync with itself and with the code.

``changemap-data.json`` is the source; ``OPEN_QUESTIONS.md`` is generated from it and the page
``changemap.html`` fetches it. A reference that no longer holds at its recorded commit, a
duplicate question ID, or a Markdown file somebody edited by hand must fail here, not be found
by a reader.
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

from scripts import review_refs as rr  # noqa: E402


def _ref(file="a.py", lines="1-2", symbol="x"):
    return {"file": file, "lines": lines, "symbol": symbol}


def _data(**override):
    """A minimal well-formed data set: one contradiction, one change and one module with a question."""
    data = {
        "before": "b" * 40, "after": "a" * 40,
        "contradictions": [{"id": "Q001", "status": "open", "title": "t", "doc": [_ref()], "code": [_ref()],
                            "says_doc": "d", "says_code": "c", "question": "q"}],
        "entries": [{"id": "Q002", "status": "open", "scope": "s", "change": "c", "before": [], "after": [_ref()],
                     "docs": [], "coverage": "partial", "question": "q"}],
        "modules": [{"id": "Q003", "status": "open", "category": "behaviour", "area": "app", "item": "i",
                     "code": [_ref()], "docs": [], "coverage": "missing", "question": "q"}],
    }
    data.update(override)
    return data


class GeneratedFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = rr.load()

    def test_open_questions_is_what_build_generates(self):
        self.assertEqual(rr.MARKDOWN.read_text(encoding="utf-8"), rr.render(self.data),
                         "docs/review/OPEN_QUESTIONS.md is stale: run `python3 scripts/review_refs.py build`")

    def test_ids_are_unique_and_statuses_valid(self):
        self.assertEqual(rr.validate(self.data), [])
        ids = [i["id"] for _, i in rr.items(self.data) if i.get("id")]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [f"Q{n:03d}" for n in range(1, len(ids) + 1)], "IDs are stable and consecutive")

    def test_every_question_has_an_id(self):
        for kind, item in rr.items(self.data):
            if kind == "contradiction" or item.get("question"):
                self.assertTrue(item.get("id"), rr.title_of(kind, item))

    def test_every_reference_holds_at_its_recorded_revision(self):
        repo = rr.Repo()
        bad, checked = [], 0
        for label, side, ref, rev in rr.refs_of(self.data):
            if not repo.has(rev):
                continue                      # a clone without that commit cannot check it
            checked += 1
            why = rr.problem_with(repo, rev, ref)
            if why:
                bad.append(f"{label} [{side}] {ref['file']}:{ref['lines']} {ref.get('symbol')!r}: {why}")
        if not checked:
            self.skipTest("neither recorded revision is in this clone")
        self.assertEqual(bad, [])

    def test_dashboard_page_fetches_the_data_and_parses(self):
        page = rr.PAGE.read_text(encoding="utf-8")
        self.assertIn("changemap-data.json", page)
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        start, end = page.index("<script>") + len("<script>"), page.index("</script>")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write("new Function(require('fs').readFileSync(0, 'utf8'));")
            checker = f.name
        try:
            result = subprocess.run([node, checker], input=page[start:end], capture_output=True, text=True)
        finally:
            os.unlink(checker)
        self.assertEqual(result.returncode, 0, result.stderr)


class ValidateTest(unittest.TestCase):
    def test_a_well_formed_set_passes(self):
        self.assertEqual(rr.validate(_data()), [])

    def test_a_duplicate_id_is_reported(self):
        data = _data()
        data["modules"][0]["id"] = "Q001"
        self.assertTrue(any("used twice" in p for p in rr.validate(data)))

    def test_a_missing_or_malformed_id_is_reported(self):
        data = _data()
        data["entries"][0]["id"] = "7"
        del data["modules"][0]["id"]
        self.assertEqual(len(rr.validate(data)), 2)

    def test_a_status_must_be_open_or_resolved(self):
        data = _data()
        data["entries"][0]["status"] = "done"
        self.assertTrue(any("not one of" in p for p in rr.validate(data)))

    def test_resolved_needs_a_pointer_to_the_answer(self):
        data = _data()
        data["modules"][0]["status"] = "resolved"
        self.assertTrue(any("resolution" in p for p in rr.validate(data)))
        data["modules"][0]["resolution"] = [_ref("docs/x.md", "3-9", "why")]
        self.assertEqual(rr.validate(data), [])

    def test_an_item_without_a_question_has_no_id(self):
        data = _data()
        data["entries"].append({"scope": "s", "change": "no question", "coverage": "explained", "id": "Q009", "status": "open"})
        self.assertTrue(any("no question" in p for p in rr.validate(data)))


class CategoryTest(unittest.TestCase):
    def test_an_unknown_category_is_reported(self):
        data = _data()
        data["modules"][0]["category"] = "vibes"
        self.assertTrue(any("category" in p and "vibes" in p for p in rr.validate(data)))

    def test_client_sections_follow_the_category_order(self):
        data = _data()
        base = data["modules"][0]
        data["modules"] = [dict(base, id=f"Q{3 + n:03d}", category=c, item=f"item-{c}")
                           for n, c in enumerate(reversed(rr.CATEGORIES))]
        text = rr.render(data)
        positions = [text.index(f"### {c.capitalize()}") for c in rr.CATEGORIES]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(text.count("### Screen"), 1)


class RenderTest(unittest.TestCase):
    def test_links_are_relative_to_docs_review(self):
        self.assertEqual(rr.link(_ref("crowdgpt/client/x.py", "10-40")),
                         "[`crowdgpt/client/x.py:10-40`](../../crowdgpt/client/x.py#L10-L40)")
        self.assertEqual(rr.link(_ref("README.md", "7")), "[`README.md:7`](../../README.md#L7)")

    def test_html_outside_code_spans_is_escaped(self):
        self.assertEqual(rr.plain("the client.<module> namespace and `a<b`"), "the client.&#60;module&#62; namespace and `a<b`")

    def test_a_resolved_item_shows_its_answer(self):
        data = _data()
        data["modules"][0].update(status="resolved", resolution=[_ref("docs/x.md", "3-9", "why")])
        text = rr.render(data)
        self.assertIn("Status: `resolved`", text)
        self.assertIn("Answered in: [`docs/x.md:3-9`](../../docs/x.md#L3-L9)", text)

    def test_render_does_not_change_the_data(self):
        data = _data()
        before = copy.deepcopy(data)
        rr.render(data)
        self.assertEqual(data, before)


class CheckAtRevisionTest(unittest.TestCase):
    """``check --at`` with a revision that does not exist must fail loudly, not skip everything."""

    def run_check(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rr.main(["check", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_an_unknown_revision_exits_2_with_a_message(self):
        code, out, err = self.run_check("--at", "no-such-revision-" + "f" * 12)
        self.assertEqual(code, 2)
        self.assertIn("does not exist", err)
        self.assertNotIn("skipped", out)

    def test_an_existing_revision_is_accepted(self):
        if not rr.Repo().exists("HEAD"):
            self.skipTest("not a git checkout")
        code, _, err = self.run_check("--at", "HEAD")
        self.assertIn(code, (0, 1))
        self.assertEqual(err, "")


class CheckAgainstGitTest(unittest.TestCase):
    """problem_with on a real repository: a moved symbol is found, a vanished one is not."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="review-refs-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.git("init", "-q")
        with open(os.path.join(self.tmp, "a.py"), "w") as f:
            f.write("one\ntwo\ndef target():\n    pass\n")
        self.git("add", "a.py")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "first")
        self.repo = rr.Repo(Path(self.tmp))

    def git(self, *args):
        subprocess.run(["git", "-C", self.tmp, *args], check=True, capture_output=True)

    def test_holds_moved_and_vanished(self):
        ref = _ref("a.py", "3-4", "def target")
        self.assertIsNone(rr.problem_with(self.repo, "HEAD", ref))
        self.assertIn("found at [3]", rr.problem_with(self.repo, "HEAD", _ref("a.py", "1-2", "def target")))
        self.assertEqual(rr.problem_with(self.repo, "HEAD", _ref("a.py", "1-2", "gone")), "symbol not in the file")
        self.assertEqual(rr.problem_with(self.repo, "HEAD", _ref("b.py")), "file absent")
        self.assertIn("outside", rr.problem_with(self.repo, "HEAD", _ref("a.py", "1-99", "one")))

    def test_an_unknown_revision_is_reported_as_not_available(self):
        self.assertTrue(self.repo.has("HEAD"))
        self.assertFalse(self.repo.has("f" * 40))


if __name__ == "__main__":
    unittest.main()
