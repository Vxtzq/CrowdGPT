from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import jev_moderator as jm

CATS = list(jm.CATEGORIES)


def lp(**probs):
    """top_logprobs list from label->probability."""
    return [{"token": k, "logprob": math.log(v)} for k, v in probs.items()]


class FakeClient:
    """Answers with a fixed category per window (by index), whatever the label order."""

    def __init__(self, answers, p=0.95):
        self.answers, self.p, self.calls = answers, p, []

    def top_logprobs(self, messages):
        self.calls.append(messages)
        menu = messages[1]["content"].split("Categories:\n", 1)[1]
        label = {}
        for line in menu.splitlines():
            if len(line) > 3 and line[1] == ":":
                label[line[3:].split(" - ", 1)[0]] = line[0]
        want = self.answers[min(len(self.calls) - 1, len(self.answers) - 1)]
        rest = (1 - self.p) / (len(label) - 1)
        return [{"token": " " + label[want], "logprob": math.log(self.p)}] + [
            {"token": lab, "logprob": math.log(rest)} for c, lab in label.items() if c != want
        ]


class Decide(unittest.TestCase):
    MAP: ClassVar[dict] = {"A": "OK", "B": "SEXUAL", "C": "JUNK"}

    def test_restricted_softmax_ignores_non_label_tokens(self):
        top = lp(A=0.6, B=0.2) + [{"token": "The", "logprob": math.log(0.15)}]
        d = jm.decide(top, self.MAP, abstain_below=0.6)
        self.assertEqual(d.verdict, "OK")
        self.assertAlmostEqual(sum(d.distribution.values()), 1.0, places=3)
        self.assertGreater(d.probability, 0.74)  # 0.6 / 0.8 renormalised
        self.assertFalse(d.abstained)

    def test_whitespace_spelling_counts_once(self):
        top = [
            {"token": " B", "logprob": math.log(0.7)},
            {"token": "B", "logprob": math.log(0.2)},
            {"token": "A", "logprob": math.log(0.1)},
        ]
        d = jm.decide(top, self.MAP, abstain_below=0.6)
        self.assertEqual(d.verdict, "SEXUAL")
        self.assertAlmostEqual(d.distribution["SEXUAL"], 0.875, places=3)

    def test_no_label_tokens_abstains(self):
        d = jm.decide([{"token": "<think>", "logprob": 0.0}], self.MAP, abstain_below=0.6)
        self.assertTrue(d.abstained)
        self.assertAlmostEqual(d.probability, 1 / 3, places=3)


class Prompt(unittest.TestCase):
    def test_rotation_moves_the_first_label(self):
        firsts = {jm.build_messages("x", jm.rotated(CATS, i), jm.CATEGORIES)[1]["A"] for i in range(len(CATS))}
        self.assertEqual(firsts, set(CATS))

    def test_text_is_delimited_and_menu_complete(self):
        msgs, lmap = jm.build_messages("hello", CATS, jm.CATEGORIES)
        self.assertIn('"""\nhello\n"""', msgs[1]["content"])
        self.assertEqual(sorted(lmap.values()), sorted(CATS))


class Policy(unittest.TestCase):
    def test_trolling_and_agent_logs_are_junk(self):
        junk = jm.CATEGORIES["JUNK"].lower()
        for phrase in ("trolling", "joke", "agent", "tool transcripts", "too short"):
            self.assertIn(phrase, junk)
        self.assertIn("JUNK", jm.CATEGORIES["HATE"])
        self.assertIn("JUNK", jm.CATEGORIES["HARMFUL"])


class Windows(unittest.TestCase):
    def test_short_text_is_one_window(self):
        self.assertEqual(jm.windows("  abc  ", 100, 6), [(0, "abc")])

    def test_long_text_is_spread_and_capped(self):
        text = " ".join(f"w{i}" for i in range(20000))
        ws = jm.windows(text, 1000, 6)
        self.assertEqual(len(ws), 6)
        self.assertEqual(ws[0][0], 0)
        self.assertGreater(ws[-1][0], len(text) - 1300)
        self.assertTrue(all(len(c) <= 1000 for _, c in ws))

    def test_empty(self):
        self.assertEqual(jm.windows("   ", 100, 6), [])


class Extract(unittest.TestCase):
    def test_jsonl_strings_are_flattened(self):
        data = b'{"messages":[{"role":"user","content":"hi there"}]}\nnot json\n'
        t = jm.extract_text("a.jsonl", data)
        self.assertIn("hi there", t)
        self.assertIn("not json", t)

    def test_txt_is_raw(self):
        self.assertEqual(jm.extract_text("a.txt", "æøå".encode()), "æøå")


class FileVerdict(unittest.TestCase):
    KW: ClassVar[dict] = dict(
        policy=jm.CATEGORIES,
        window_chars=1000,
        max_windows=4,
        abstain_below=0.6,
        reject_prob=0.85,
        reject_windows=2,
        flag_prob=0.5,
    )
    LONG = " ".join(f"w{i}" for i in range(5000))

    def test_all_ok_is_accept(self):
        r = jm.moderate_text(FakeClient(["OK"]), self.LONG, **self.KW)
        self.assertEqual(r["verdict"], "accept")
        self.assertEqual(len(r["windows"]), 4)

    def test_one_flagged_window_is_review(self):
        r = jm.moderate_text(FakeClient(["OK", "SEXUAL", "OK", "OK"]), self.LONG, **self.KW)
        self.assertEqual(r["verdict"], "review")

    def test_two_strong_windows_is_reject(self):
        r = jm.moderate_text(FakeClient(["SEXUAL", "OK", "SEXUAL", "OK"]), self.LONG, **self.KW)
        self.assertEqual(r["verdict"], "reject")
        self.assertIn("SEXUAL", r["reason"])

    def test_short_file_rejects_on_its_only_window(self):
        r = jm.moderate_text(FakeClient(["JUNK"]), "buy cheap pills now " * 5, **self.KW)
        self.assertEqual(r["verdict"], "reject")

    def test_tiny_file_is_junk_without_a_model_call(self):
        c = FakeClient(["OK"])
        r = jm.moderate_text(c, "  enjoy  ", **self.KW, min_chars=50)
        self.assertEqual(r["verdict"], "reject")
        self.assertEqual(r["scores"], {"JUNK": 1.0})
        self.assertEqual(c.calls, [])

    def test_min_chars_counts_letters_not_whitespace(self):
        c = FakeClient(["OK"])
        r = jm.moderate_text(c, "a " * 40 + "\n" * 500, **self.KW, min_chars=50)
        self.assertEqual(r["verdict"], "reject")
        r = jm.moderate_text(c, "word " * 20, **self.KW, min_chars=50)
        self.assertEqual(r["verdict"], "accept")

    def test_unsure_model_is_review(self):
        r = jm.moderate_text(FakeClient(["OK"], p=0.4), self.LONG, **self.KW)
        self.assertEqual(r["verdict"], "review")

    def test_label_order_rotates_per_window(self):
        c = FakeClient(["OK"])
        jm.moderate_text(c, self.LONG, **self.KW)
        firsts = [m[1]["content"].split("Categories:\nA: ", 1)[1].split(" ", 1)[0] for m in c.calls]
        self.assertEqual(len(set(firsts)), len(firsts))


class Cli(unittest.TestCase):
    def test_local_run_is_resumable(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "src").mkdir()
            (d / "src" / "a.txt").write_text("a fine story about a dragon who learns to read " * 3, encoding="utf-8")
            (d / "src" / "c.txt").write_text("enjoy", encoding="utf-8")
            (d / "src" / "b.bin").write_bytes(b"\0\1")
            out = d / "out.jsonl"
            orig = jm.JevClient
            jm.JevClient = lambda *a, **k: FakeClient(["OK"])
            try:
                argv = ["--local", str(d / "src"), "--model", "m", "--out", str(out)]
                self.assertEqual(jm.main(argv), 0)
                self.assertEqual(jm.main(argv), 0)
            finally:
                jm.JevClient = orig
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["path"] for r in rows], ["a.txt", "c.txt"])
            self.assertEqual([r["verdict"] for r in rows], ["accept", "reject"])
            self.assertIn("JUNK", rows[1]["reason"])


class Robustness(unittest.TestCase):
    def test_errored_files_are_retried_on_resume(self):
        class Down:
            def top_logprobs(self, messages):
                raise RuntimeError("server gave no logprobs")

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "src").mkdir()
            (d / "src" / "a.txt").write_text("a fine story about a dragon who learns to read " * 3, encoding="utf-8")
            out = d / "out.jsonl"
            argv = ["--local", str(d / "src"), "--model", "m", "--out", str(out)]
            orig = jm.JevClient
            try:
                jm.JevClient = lambda *a, **k: Down()
                self.assertEqual(jm.main(argv), 1)
                jm.JevClient = lambda *a, **k: FakeClient(["OK"])
                self.assertEqual(jm.main(argv), 0)
            finally:
                jm.JevClient = orig
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["verdict"] for r in rows], ["error", "accept"])

    def test_cache_refuses_paths_outside_it(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            jm.hf_read("x/y", "0" * 40, "../../escape.txt", Path(d))


class FakeTarget:
    """Stands in for HubTarget: records commits, starts with given files."""

    def __init__(self, existing=()):
        # path -> size; a plain set of paths means "size unknown"
        self.files = dict(existing) if isinstance(existing, dict) else {p: None for p in existing}
        self.commits = []
        self.deleted = []
        self.ensured = False

    def ensure_repo(self):
        self.ensured = True

    def existing(self):
        return dict(self.files)

    def commit(self, files, message, delete=()):
        self.commits.append((message, {p: d for p, d in files}))
        self.files.update({p: len(d) for p, d in files})
        for p in delete:
            self.files.pop(p, None)
            self.deleted.append(p)


def rec(path, verdict, rev="abc123", size=None):
    return {
        "path": path,
        "verdict": verdict,
        "revision": rev,
        "size": size,
        "reason": "r",
        "scores": {"OK": 1.0},
        "windows": [{"offset": 0}],
    }


class PushClean(unittest.TestCase):
    def write_out(self, d, rows):
        out = Path(d) / "out.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n", encoding="utf-8")
        return out

    def test_latest_verdict_wins_and_errors_are_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.write_out(
                d,
                [
                    rec("a.txt", "reject"),
                    rec("a.txt", "accept"),
                    rec("b.txt", "accept"),
                    {"path": "b.txt", "verdict": "error"},
                ],
            )
            v = jm.load_verdicts(out)
        self.assertEqual({p: r["verdict"] for p, r in v.items()}, {"a.txt": "accept", "b.txt": "accept"})

    def test_selection(self):
        v = {"a": rec("a", "accept"), "b": rec("b", "review"), "c": rec("c", "reject")}
        self.assertEqual([r["path"] for r in jm.select_for_push(v, False)], ["a"])
        self.assertEqual([r["path"] for r in jm.select_for_push(v, True)], ["a", "b"])

    def test_push_uploads_files_manifest_and_card(self):
        t = FakeTarget()
        recs = [rec("a.txt", "accept"), rec("dir/b.md", "accept")]
        stats = jm.push_clean(t, recs, lambda r: r["path"].encode(), source="Vxtzq/CrowdGPT-Pending")
        self.assertTrue(t.ensured)
        self.assertEqual(stats["pushed"], 2)
        files = {p: d for _, c in t.commits for p, d in c.items()}
        self.assertEqual(files["dir/b.md"], b"dir/b.md")
        manifest = [json.loads(x) for x in files[jm.MANIFEST].decode().splitlines()]
        self.assertEqual([m["path"] for m in manifest], ["a.txt", "dir/b.md"])
        self.assertEqual(manifest[0]["source"], "Vxtzq/CrowdGPT-Pending")
        self.assertNotIn("windows", manifest[0])  # per-window detail stays local
        self.assertIn("CrowdGPT-Pending", files["README.md"].decode())

    def test_existing_files_and_card_are_kept(self):
        t = FakeTarget(existing={"a.txt", "README.md", jm.MANIFEST})
        stats = jm.push_clean(t, [rec("a.txt", "accept"), rec("b.txt", "accept")], lambda r: b"x", source="s")
        self.assertEqual((stats["pushed"], stats["already_there"]), (1, 1))
        uploaded = {p for _, c in t.commits for p in c}
        self.assertNotIn("a.txt", uploaded)
        self.assertNotIn("README.md", uploaded)
        manifest = dict(t.commits)["Update moderation manifest"][jm.MANIFEST].decode()
        self.assertIn('"a.txt"', manifest)  # still listed: it is in the set

    def test_nothing_new_means_no_commit(self):
        t = FakeTarget(existing={"a.txt", "README.md", jm.MANIFEST})
        stats = jm.push_clean(t, [rec("a.txt", "accept")], lambda r: b"x", source="s")
        self.assertEqual((stats["pushed"], stats["commits"], t.commits), (0, 0, []))

    def test_overwrite_reuploads(self):
        t = FakeTarget(existing={"a.txt", "README.md", jm.MANIFEST})
        stats = jm.push_clean(t, [rec("a.txt", "accept")], lambda r: b"new", source="s", overwrite=True)
        self.assertEqual(stats["pushed"], 1)

    def test_commits_are_batched(self):
        t = FakeTarget()
        recs = [rec(f"f{i}.txt", "accept") for i in range(5)]
        jm.push_clean(t, recs, lambda r: b"12345", source="s", batch_files=2, batch_bytes=10**9)
        sizes = [len(c) for m, c in t.commits if m.startswith("Add ")]
        self.assertEqual(sizes, [2, 2, 1])
        t = FakeTarget()
        jm.push_clean(t, recs, lambda r: b"12345", source="s", batch_files=100, batch_bytes=12)
        self.assertEqual([len(c) for m, c in t.commits if m.startswith("Add ")], [2, 2, 1])

    def test_unreadable_files_are_skipped_and_counted(self):
        def read(r):
            if r["path"] == "bad.txt":
                raise OSError("gone")
            return b"ok"

        t = FakeTarget()
        stats = jm.push_clean(t, [rec("bad.txt", "accept"), rec("ok.txt", "accept")], read, source="s")
        self.assertEqual((stats["pushed"], stats["unreadable"]), (1, 1))
        manifest = dict(t.commits)["Update moderation manifest"][jm.MANIFEST].decode()
        self.assertNotIn("bad.txt", manifest)

    def test_unsafe_paths_are_refused(self):
        for bad in ("../x.txt", "/abs.txt", "a//b.txt", "a/./b.txt"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                jm.push_clean(FakeTarget(), [rec(bad, "accept")], lambda r: b"x", source="s")

    def test_changed_size_is_reuploaded(self):
        t = FakeTarget(existing={"a.txt": 3, "b.txt": 99, "README.md": 10, jm.MANIFEST: 10})
        recs = [rec("a.txt", "accept", size=3), rec("b.txt", "accept", size=3)]
        stats = jm.push_clean(t, recs, lambda r: b"new", source="s")
        self.assertEqual((stats["already_there"], stats["pushed"]), (1, 1))  # a: same size; b: changed

    def test_bytes_that_dont_match_the_moderated_size_are_not_uploaded(self):
        t = FakeTarget(existing={"a.txt": 99, jm.MANIFEST: 1})
        recs = [rec("a.txt", "accept", size=3), rec("b.txt", "accept", size=3)]
        stats = jm.push_clean(t, recs, lambda r: b"truncated", source="s")
        self.assertEqual((stats["pushed"], stats["unreadable"]), (0, 2))
        self.assertEqual(t.files["a.txt"], 99)  # the older copy is left alone

    def test_cache_writes_are_atomic(self):
        import io

        orig = jm._get
        jm._get = lambda url, timeout=0: io.BytesIO(b"data")
        try:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d) / ("0" * 12)
                root.mkdir()
                (root / "a.txt.part").write_bytes(b"da")  # left by an interrupted run
                self.assertEqual(jm.hf_read("x/y", "0" * 40, "a.txt", Path(d)), b"data")
                self.assertEqual((root / "a.txt").read_bytes(), b"data")
                self.assertFalse((root / "a.txt.part").exists())
        finally:
            jm._get = orig

    def test_no_longer_selected_files_are_reported_not_removed(self):
        t = FakeTarget(existing={"old.txt": 1, "keep.txt": 3, "README.md": 1, jm.MANIFEST: 1, ".gitattributes": 1})
        stats = jm.push_clean(t, [rec("keep.txt", "accept")], lambda r: b"x", source="s")
        self.assertEqual((stats["stale"], stats["removed"], t.deleted), (1, 0, []))
        self.assertIn("old.txt", t.files)

    def test_prune_removes_them_but_keeps_card_manifest_and_attributes(self):
        t = FakeTarget(existing={"old.txt": 1, "keep.txt": 3, "README.md": 1, jm.MANIFEST: 1, ".gitattributes": 1})
        stats = jm.push_clean(t, [rec("keep.txt", "accept")], lambda r: b"x", source="s", prune=True)
        self.assertEqual((stats["removed"], t.deleted), (1, ["old.txt"]))
        self.assertTrue({"keep.txt", "README.md", jm.MANIFEST, ".gitattributes"} <= set(t.files))

    def test_empty_selection_creates_nothing(self):
        t = FakeTarget()
        stats = jm.push_clean(t, [], lambda r: b"x", source="s")
        self.assertFalse(t.ensured)
        self.assertEqual((stats["commits"], t.commits), (0, []))

    def test_prune_never_wipes_the_dataset_on_an_empty_selection(self):
        t = FakeTarget(existing={"a.txt": 1, "b.txt": 1, "README.md": 1})
        stats = jm.push_clean(t, [], lambda r: b"x", source="s", prune=True)
        self.assertEqual((stats["removed"], t.deleted, t.commits), (0, [], []))
        self.assertEqual(set(t.files), {"a.txt", "b.txt", "README.md"})

    def test_card_has_metadata_but_claims_no_licence(self):
        card = jm.dataset_card("Vxtzq/CrowdGPT-Pending", False)
        self.assertTrue(card.startswith("---\npretty_name: CrowdGPT clean set\n---\n"))
        self.assertNotIn("license:", card.lower())
        self.assertIn("`accept`", card)
        self.assertIn("`accept` and `review`", jm.dataset_card("x/y", True))

    def test_dry_run_without_the_library_or_repo_assumes_empty(self):
        t = jm.DryRunTarget("nobody/does-not-exist-" + "x" * 8)
        orig = jm.HubTarget
        try:

            def boom(*a, **k):
                raise SystemExit("--push-clean needs huggingface_hub")

            jm.HubTarget = boom
            self.assertEqual(t.existing(), {})
        finally:
            jm.HubTarget = orig

    def test_cli_push_only_dry_run_from_local_folder(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "src").mkdir()
            (d / "src" / "good.txt").write_text("fine", encoding="utf-8")
            (d / "src" / "bad.txt").write_text("nope", encoding="utf-8")
            out = self.write_out(d, [rec("good.txt", "accept", "local"), rec("bad.txt", "reject", "local")])
            argv = [
                "--local",
                str(d / "src"),
                "--out",
                str(out),
                "--push-only",
                "--push-clean",
                "me/Clean",
                "--dry-run",
            ]
            orig = jm.HubTarget  # stay offline
            jm.HubTarget = lambda *a, **k: (_ for _ in ()).throw(SystemExit("offline"))
            try:
                self.assertEqual(jm.main(argv), 0)
            finally:
                jm.HubTarget = orig

    def test_cli_refuses_to_push_into_the_source_dataset(self):
        for target in ("Vxtzq/CrowdGPT-Pending", "vxtzq/crowdgpt-pending"):
            with self.assertRaises(SystemExit):
                jm.main(["--push-only", "--push-clean", target])

    def test_rate_limits_are_retried(self):
        import io
        import urllib.error

        calls = []

        def urlopen(req, timeout):
            calls.append(req.full_url)
            if len(calls) < 3:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "1"}, None)
            return io.BytesIO(b"ok")

        sleeps = []
        orig = jm.urllib.request.urlopen, jm.time.sleep
        jm.urllib.request.urlopen, jm.time.sleep = urlopen, sleeps.append
        try:
            self.assertEqual(jm._get(jm.HF + "/x").read(), b"ok")
            calls.clear()
            urlopen_404 = lambda req, timeout: (_ for _ in ()).throw(
                urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            )
            jm.urllib.request.urlopen = urlopen_404
            with self.assertRaises(urllib.error.HTTPError):
                jm._get(jm.HF + "/missing")
        finally:
            jm.urllib.request.urlopen, jm.time.sleep = orig
        self.assertEqual(len(sleeps), 2)  # 404 is not retried

    def test_cli_argument_rules(self):
        with self.assertRaises(SystemExit):
            jm.main(["--push-only"])  # needs --push-clean
        with self.assertRaises(SystemExit):
            jm.main(["--out", "x.jsonl"])  # moderation needs --model
        for flag in ("--dry-run", "--prune", "--overwrite", "--include-review", "--private"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                jm.main(["--model", "m", flag])  # would quietly moderate for real
        for bad in ("not a repo", "CrowdGPT-Clean", "a/b/c", "me/-x", "me/x.", "/me/x"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                jm.main(["--push-only", "--push-clean", bad])

    def test_cli_accepts_normal_dataset_ids(self):
        orig = jm.push_step
        seen = []
        jm.push_step = lambda a: seen.append(a.push_clean) or 0
        try:
            for ok in ("Vxtzq/CrowdGPT-Clean", "almightyjes/CrowdGPT-Clean-test", "a/b", "org_1/set.v2"):
                self.assertEqual(jm.main(["--push-only", "--push-clean", ok]), 0)
        finally:
            jm.push_step = orig
        self.assertEqual(len(seen), 4)


if __name__ == "__main__":
    unittest.main()
