from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import jev_moderator as jm  # noqa: E402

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
            {"token": lab, "logprob": math.log(rest)} for c, lab in label.items() if c != want]


class Decide(unittest.TestCase):
    MAP = {"A": "OK", "B": "SEXUAL", "C": "JUNK"}

    def test_restricted_softmax_ignores_non_label_tokens(self):
        top = lp(A=0.6, B=0.2) + [{"token": "The", "logprob": math.log(0.15)}]
        d = jm.decide(top, self.MAP, abstain_below=0.6)
        self.assertEqual(d.verdict, "OK")
        self.assertAlmostEqual(sum(d.distribution.values()), 1.0, places=3)
        self.assertGreater(d.probability, 0.74)           # 0.6 / 0.8 renormalised
        self.assertFalse(d.abstained)

    def test_whitespace_spelling_counts_once(self):
        top = [{"token": " B", "logprob": math.log(0.7)}, {"token": "B", "logprob": math.log(0.2)},
               {"token": "A", "logprob": math.log(0.1)}]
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
    KW = dict(policy=jm.CATEGORIES, window_chars=1000, max_windows=4, abstain_below=0.6,
              reject_prob=0.85, reject_windows=2, flag_prob=0.5)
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
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                jm.hf_read("x/y", "0" * 40, "../../escape.txt", Path(d))


if __name__ == "__main__":
    unittest.main()
