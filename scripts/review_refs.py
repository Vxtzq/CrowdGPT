#!/usr/bin/env python3
"""Keep the documentation review in ``docs/review/`` verifiable.

``docs/review/changemap-data.json`` holds the audit of PR #256: every change and every client
module or screen, the code and the documentation that explain it, and a question for what
nothing explains (or explains differently from the code). Each question has an ID (``Q001``...)
and a status (``open`` or ``resolved``). Every file/line reference in it is pinned to a revision:
``before`` references to the upstream ``main`` commit in ``before``, all others to the commit in
``after``. This script checks that they still hold and writes the Markdown list.

    python3 scripts/review_refs.py check            verify every reference at its recorded revision
    python3 scripts/review_refs.py check --at HEAD  report drift: references whose symbol moved or vanished
    python3 scripts/review_refs.py build            regenerate docs/review/OPEN_QUESTIONS.md
    python3 scripts/review_refs.py build --check    fail if that file is not what ``build`` writes

Each question can name the decision records of ``docs/for-agents/decision-records/`` that propose an
answer: ``"records": ["CD-017"]`` on the item, with the file names in the top-level ``record_files``.
``check`` and ``build`` verify that both directions agree with the record files (a record's ``Open
question:`` line names the question IDs). The record files are the source of that mapping.

A reference is ``{file, lines: "A-B", symbol}``; the symbol must occur inside the line range.
``check`` skips (and says so) when the recorded commit is not in this clone: a shallow clone or
a repository that never had it is not a failure. ``check --at REV`` is for the maintainer who
updates the audit after the code or the docs moved; it exits 1 when something drifted, and
prints where each symbol is now.

Exit codes: 0 fine, 1 a reference, ID, status or category is wrong (or ``--at`` found drift),
2 the data could not be read or the ``--at`` revision does not exist.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / "docs" / "review"
DATA = REVIEW / "changemap-data.json"
MARKDOWN = REVIEW / "OPEN_QUESTIONS.md"
PAGE = REVIEW / "changemap.html"
RECORDS = ROOT / "docs" / "for-agents" / "decision-records"

STATUSES = ("open", "resolved")
ID_RE = re.compile(r"^Q\d{3,}$")
RECORD_RE = re.compile(r"^CD-\d{3,}$")
COVERAGE = ("explained", "partial", "missing")
#: Order of the sections on the client in OPEN_QUESTIONS.md; ``build`` sorts the modules by it and
#: ``validate`` rejects a category that is not listed.
CATEGORIES = ("screen", "behaviour", "client architecture", "model design", "training process", "tooling")
#: Where the references of an item live, and at which revision each list is verified.
ENTRY_SIDES = (("before", "before"), ("after", "after"), ("docs", "after"))
MODULE_SIDES = (("code", "after"), ("docs", "after"))
CONTRADICTION_SIDES = (("doc", "after"), ("code", "after"))


# ---------------------------------------------------------------------------------------------
# data

def load(path: Path = DATA) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def items(data: dict):
    """Every item of the data as ``(kind, item)``, in the order of OPEN_QUESTIONS.md."""
    for c in data.get("contradictions", []):
        yield "contradiction", c
    for e in data["entries"]:
        yield "entry", e
    for m in data["modules"]:
        yield "module", m


def title_of(kind: str, item: dict) -> str:
    return item["title"] if kind == "contradiction" else item["change"] if kind == "entry" else item["item"]


def refs_of(data: dict):
    """Every reference as ``(label, side, ref, revision)``; the revision is a full commit SHA."""
    sides = {"contradiction": CONTRADICTION_SIDES, "entry": ENTRY_SIDES, "module": MODULE_SIDES}
    for kind, item in items(data):
        for side, which in sides[kind]:
            for ref in item.get(side) or []:
                yield title_of(kind, item), side, ref, data[which]
    for kind, item in items(data):
        for ref in item.get("resolution") or []:
            yield title_of(kind, item), "resolution", ref, data["after"]


def load_records(folder: Path = RECORDS) -> dict:
    """The decision records on disk: ``{"CD-002": {file, status, grounding, questions}}``.

    ``questions`` is the list of question IDs the record's ``Open question:`` line names (empty for
    ``none``). The record files are the source of the question-to-record mapping.
    """
    def field(text: str, name: str) -> str:
        m = re.search(rf"^- \*\*{name}:\*\* (.+)$", text, re.M)
        return m.group(1).strip() if m else ""

    records = {}
    for path in sorted(folder.glob("CD-*.md")):
        m = re.match(r"(CD-\d{3,})-", path.name)
        if not m:
            continue
        text = path.read_text(encoding="utf-8")
        records[m.group(1)] = {"file": path.name, "status": field(text, "Status"), "grounding": field(text, "Grounding"),
                               "questions": re.findall(r"Q\d{3,}", field(text, "Open question"))}
    return records


def record_problems(data: dict, records: dict) -> list[str]:
    """Where ``records`` of the data and the ``Open question`` lines of the record files disagree."""
    problems, linked, files = [], {}, data.get("record_files") or {}
    for kind, item in items(data):
        listed, qid = list(item.get("records") or []), item.get("id")
        if listed and not qid:
            problems.append(f"{title_of(kind, item)!r}: has `records` but no question ID")
        if listed != sorted(set(listed)):
            problems.append(f"{qid}: records must be sorted and without duplicates")
        for cd in listed:
            if not RECORD_RE.match(str(cd)):
                problems.append(f"{qid}: record {cd!r} is not a record ID (want CD-001)")
            elif cd not in records:
                problems.append(f"{qid}: record {cd} has no file in docs/for-agents/decision-records/")
            else:
                linked.setdefault(qid, set()).add(cd)
                if qid not in records[cd]["questions"]:
                    problems.append(f"{qid}: lists {cd}, whose Open question is {', '.join(records[cd]['questions']) or 'none'}")
                if files.get(cd) != records[cd]["file"]:
                    problems.append(f"{qid}: record_files[{cd!r}] is {files.get(cd)!r}, the file is {records[cd]['file']!r}")
    for cd in sorted(set(files) - set(records)):
        problems.append(f"record_files names {cd}, which has no file in docs/for-agents/decision-records/")
    ids = {i.get("id") for _, i in items(data) if i.get("id")}
    for cd, rec in records.items():
        for qid in rec["questions"]:
            if qid in ids and cd not in linked.get(qid, ()):
                problems.append(f"{cd} names {qid} as its open question, but {qid} does not list it in `records`")
    return problems


def validate(data: dict, records: dict | None = None) -> list[str]:
    """Problems with the IDs and statuses; an empty list means the data is well formed.

    With ``records`` (see ``load_records``) the links between questions and decision records are
    checked in both directions too.
    """
    problems, seen = [], {}
    for kind, item in items(data):
        has_question = kind == "contradiction" or bool(item.get("question"))
        qid = item.get("id")
        if not has_question:
            if qid or item.get("status"):
                problems.append(f"{title_of(kind, item)!r}: has an ID or a status but no question")
            continue
        if not qid or not ID_RE.match(qid):
            problems.append(f"{title_of(kind, item)!r}: missing or malformed ID {qid!r} (want Q001)")
            continue
        if qid in seen:
            problems.append(f"{qid}: used twice ({seen[qid]!r} and {title_of(kind, item)!r})")
        seen[qid] = title_of(kind, item)
        status = item.get("status")
        if status not in STATUSES:
            problems.append(f"{qid}: status {status!r} is not one of {STATUSES}")
        elif status == "resolved" and not item.get("resolution"):
            problems.append(f"{qid}: resolved without `resolution` (a list of references to the doc lines that answer it)")
        elif status == "open" and item.get("resolution"):
            problems.append(f"{qid}: open but has a `resolution`; set status to resolved or remove it")
        if kind == "module" and item.get("category") not in CATEGORIES:
            problems.append(f"{qid}: category {item.get('category')!r} is not one of {CATEGORIES}")
        if kind != "contradiction" and item.get("coverage") not in COVERAGE:
            problems.append(f"{qid}: coverage {item.get('coverage')!r} is not one of {COVERAGE}")
    if records is not None:
        problems += record_problems(data, records)
    return problems


# ---------------------------------------------------------------------------------------------
# git

class Repo:
    def __init__(self, root: Path = ROOT):
        self.root, self._files, self._have = root, {}, {}

    def _git(self, *args: str):
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, encoding="utf-8", errors="replace")

    def has(self, rev: str) -> bool:
        if rev not in self._have:
            self._have[rev] = self._git("cat-file", "-e", f"{rev}^{{commit}}").returncode == 0
        return self._have[rev]

    def exists(self, rev: str) -> bool:
        """True when ``rev`` names a commit of this clone (a branch, tag, SHA or ``HEAD``)."""
        return self._git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").returncode == 0

    def resolve(self, rev: str) -> str:
        return self._git("rev-parse", rev).stdout.strip() or rev

    def lines(self, rev: str, path: str):
        """The lines of ``path`` at ``rev``, or None when the file does not exist there."""
        key = (rev, path)
        if key not in self._files:
            r = self._git("show", f"{rev}:{path}")
            self._files[key] = r.stdout.split("\n") if r.returncode == 0 else None
        return self._files[key]


def parse_range(text: str):
    a, _, b = str(text).partition("-")
    try:
        a, b = int(a), int(b or a)
    except ValueError:
        return None
    return (a, b) if 1 <= a <= b else None


def problem_with(repo: Repo, rev: str, ref: dict):
    """None when the reference holds at ``rev``; otherwise why it does not."""
    text = repo.lines(rev, ref["file"])
    if text is None:
        return "file absent"
    span = parse_range(ref["lines"])
    if span is None:
        return f"bad range {ref['lines']!r}"
    a, b = span
    if b > len(text):
        return f"range outside 1-{len(text)}"
    symbol = ref.get("symbol")
    if symbol and symbol not in "\n".join(text[a - 1:b]):
        hits = [i + 1 for i, line in enumerate(text) if symbol in line][:5]
        return f"symbol not in range; found at {hits}" if hits else "symbol not in the file"
    return None


# ---------------------------------------------------------------------------------------------
# check

def cmd_check(args) -> int:
    data = load()
    repo = Repo()
    if args.at and not repo.exists(args.at):
        print(f"revision {args.at!r} does not exist in this clone (git rev-parse --verify failed); "
              f"fetch it or pass another commit, branch or tag", file=sys.stderr)
        return 2
    bad = validate(data, load_records())
    checked = skipped = drift = 0
    skipped_revs = set()
    seen = set()
    for label, side, ref, rev in refs_of(data):
        if args.at:
            if side == "before":
                continue                        # the "before" side is a fixed commit of upstream main
            rev = repo.resolve(args.at)
        key = (rev, side, ref["file"], ref["lines"], ref.get("symbol"))
        if key in seen:
            continue
        seen.add(key)
        if not repo.has(rev):
            skipped += 1
            skipped_revs.add(rev)
            continue
        checked += 1
        why = problem_with(repo, rev, ref)
        if why:
            drift += 1
            bad.append(f"{label} [{side}] {ref['file']}:{ref['lines']} ({ref.get('symbol')!r}): {why}")
    for rev in sorted(skipped_revs):
        print(f"revision not available: {rev[:12]} (not in this clone; its references were not checked)")
    where = f"at {args.at}" if args.at else "at their recorded revisions"
    print(f"{checked} references checked {where}, {skipped} skipped, {len(bad)} problem(s)")
    for line in bad:
        print(" -", line)
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------
# build

def plain(text: str, strict: bool = False) -> str:
    """Escape what Markdown or HTML would swallow, leaving `code spans` as they are."""
    chars = "<>*_" if strict else "<>"
    parts = re.split(r"(`[^`]*`)", text)
    return "".join(p if i % 2 else re.sub(f"[{re.escape(chars)}]", lambda m: f"&#{ord(m.group())};", p)
                   for i, p in enumerate(parts))


def link(ref: dict) -> str:
    a, _, b = str(ref["lines"]).partition("-")
    anchor = f"#L{a}" + (f"-L{b}" if b and b != a else "")
    return f"[`{ref['file']}:{ref['lines']}`](../../{ref['file']}{anchor})"


def links(refs) -> str:
    return ", ".join(link(r) for r in refs or []) or "none"


def counts(rows) -> str:
    return ", ".join(f"{sum(1 for r in rows if r.get('coverage') == k)} {k}" for k in COVERAGE)


def proposed(item: dict, records: dict) -> list[str]:
    """The ``Proposed answer:`` line of a question that has decision records, else nothing."""
    cds = item.get("records") or []
    if not cds:
        return []
    shown = ", ".join(
        f"[{cd}](../for-agents/decision-records/{records[cd]['file']}) "
        f"({records[cd]['status']}, grounding: {records[cd]['grounding']})" for cd in cds)
    return [f"Proposed answer: {shown}", ""]


def render(data: dict, records: dict | None = None) -> str:
    records = load_records() if records is None else records
    entries, modules, contradictions = data["entries"], data["modules"], data.get("contradictions", [])
    asked = [c for c in contradictions] + [i for i in entries + modules if i.get("question")]
    open_n = sum(1 for i in asked if i["status"] == "open")
    out = [
        "# Review of the documentation: open questions",
        "",
        "<!-- Generated by `python3 scripts/review_refs.py build` from changemap-data.json. Do not edit by hand. -->",
        "",
        "Every screen, behaviour, architectural decision, model design decision and training process of the",
        "client should be documented well enough that a reader can follow, step by step, why it exists and",
        "why it is done that way. This is the audit of what is not, and of where the documentation says",
        "something other than the code does. It records the gaps as questions; it does not answer them and",
        "changes no behaviour.",
        "",
        f"- **{len(entries)} changes** of PR #256 ({counts(entries)}) and **{len(modules)} client modules and screens** "
        f"({counts(modules)}) were mapped to the code and the Markdown that explains them.",
        f"- **{len(asked)} questions**: {len(contradictions)} contradictions, "
        f"{sum(1 for e in entries if e.get('question'))} on the changes, {sum(1 for m in modules if m.get('question'))} on the client. "
        f"{open_n} open, {len(asked) - open_n} resolved.",
        f"- Every reference is pinned to a commit and checked by `scripts/review_refs.py check`. Code and documentation "
        f"links on this page are to the files of this checkout; the page [changemap.html](changemap.html) "
        f"shows the same data with before/after links pinned to `{data['before'][:7]}` (upstream `main`) "
        f"and `{data['after'][:7]}` (`main` after #256 was merged, client 4.38).",
        "",
        "Coverage: *explained* = the documentation says how and why; *partial* = what, without why (or one table row); "
        "*missing* = no Markdown covers it.",
        "",
        "Decision records in `docs/for-agents/decision-records/` hold proposed answers. A question with a record shows "
        "a `Proposed answer:` line that links it and gives its status and how sure its reason is (its grounding). "
        "When the maintainer confirms a record, set its status to `confirmed` there and the question's `status` to "
        "`resolved` in `changemap-data.json`.",
        "",
        "## How to resolve a question",
        "",
        "1. Answer it (the maintainer, or whoever knows why).",
        "2. Write the explanation in the document the question names (or the nearest guide); explain the reason, "
        "not only the behaviour. For a contradiction, make the wrong side say what the right side says.",
        "3. In `changemap-data.json`, set the item's `status` to `resolved` and add `resolution`: a list of "
        "references (`file`, `lines`, `symbol`) to the lines that now answer it.",
        "4. Run `python3 scripts/review_refs.py build` to regenerate this file and `python3 scripts/review_refs.py check` "
        "to verify the references. `check --at HEAD` lists the references that moved since the audit.",
        "",
        "## For maintainers: the pinned commits",
        "",
        f"`before` is upstream `main` at `{data['before'][:7]}`, before #256; `after` is `{data['after'][:7]}`, a commit of "
        "upstream `main` after #256 was merged (and client 4.38 released). Both stay reachable, so `check` verifies "
        "every reference. When `main` moves on (the documentation and the client change), run "
        "`python3 scripts/review_refs.py check --at <new commit>`; fix the references it lists (or answer the questions "
        "they belong to), then set `after` in `changemap-data.json` to that commit (the dashboard links follow it) "
        "and re-run `build`.",
        "",
    ]

    def block(item: dict, title: str, lead: str, body: list[str]) -> list[str]:
        lines = [f"### {item['id']} · {plain(title, True)}", "", f"Status: `{item['status']}`{lead}", ""] + body
        if item.get("resolution"):
            lines += ["", f"Answered in: {links(item['resolution'])}"]
        return lines + [""]

    out += ["## Contradictions", "",
            "The documentation says one thing and the code does another. Which is right, and what should the other say?", ""]
    for c in contradictions:
        out += block(c, c["title"], "", [
            f"- Docs say: {plain(c['says_doc'])} {links(c['doc'])}",
            f"- Code does: {plain(c['says_code'])} {links(c['code'])}",
            f"- Question: {plain(c['question'])}"] + ([""] + proposed(c, records)[:1] if c.get("records") else []))

    out += ["## Questions on PR #256's changes", "",
            "One section per scope of the PR. The links go to the changed code and to the documentation that comes closest.", ""]
    scope = None
    for e in entries:
        if not e.get("question"):
            continue
        if e["scope"] != scope:
            scope = e["scope"]
            out += [f"### {plain(scope)}", ""]
        out += [f"#### {e['id']} · {plain(e['change'], True)}", "",
                f"Status: `{e['status']}` · coverage: {e['coverage']}", "",
                plain(e["question"]), "",
                f"Code: {links(e.get('after'))}. Docs: {links(e.get('docs'))}.", ""] + proposed(e, records)
        if e.get("resolution"):
            out += [f"Answered in: {links(e['resolution'])}", ""]

    out += ["## Questions on the client", "",
            "One section per category: screen, behaviour, client architecture, model design, training process, tooling.", ""]
    category = None
    for m in sorted(modules, key=lambda m: CATEGORIES.index(m["category"]) if m["category"] in CATEGORIES else len(CATEGORIES)):
        if not m.get("question"):
            continue
        if m["category"] != category:
            category = m["category"]
            out += [f"### {category.capitalize()}", ""]
        out += [f"#### {m['id']} · {plain(m['item'], True)}", "",
                f"Status: `{m['status']}` · coverage: {m['coverage']}", "",
                plain(m["question"]), "",
                f"Code: {links(m.get('code'))}. Docs: {links(m.get('docs'))}.", ""] + proposed(m, records)
        if m.get("resolution"):
            out += [f"Answered in: {links(m['resolution'])}", ""]
    return "\n".join(out).rstrip("\n") + "\n"


def cmd_build(args) -> int:
    data = load()
    problems = validate(data, load_records())
    # The page is static and fetches the data file; it must keep pointing at it.
    if "changemap-data.json" not in PAGE.read_text(encoding="utf-8"):
        problems.append(f"{PAGE.name} does not fetch changemap-data.json")
    for line in problems:
        print(" -", line)
    if problems:
        return 1
    text = render(data)
    if args.check:
        if not MARKDOWN.exists() or MARKDOWN.read_text(encoding="utf-8") != text:
            print(f"{MARKDOWN.relative_to(ROOT)} is not what `build` writes; run `python3 scripts/review_refs.py build`")
            return 1
        print(f"{MARKDOWN.relative_to(ROOT)} is up to date")
        return 0
    MARKDOWN.write_text(text, encoding="utf-8")
    n = sum(1 for _, i in items(data) if i.get("id"))
    print(f"wrote {MARKDOWN.relative_to(ROOT)}: {n} questions")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="verify every reference at its recorded revision")
    c.add_argument("--at", metavar="REV", help="verify the after/docs/code references at REV instead and report drift")
    b = sub.add_parser("build", help="regenerate docs/review/OPEN_QUESTIONS.md")
    b.add_argument("--check", action="store_true", help="only fail when the file is out of date")
    args = ap.parse_args(argv)
    try:
        return {"check": cmd_check, "build": cmd_build}[args.command](args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot read the review data: {exc!r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
