"""Overview dashboard data: the local task journal and what is built from public coordinator data.

Standard library only, so it runs in the plain `python -m unittest discover -s tests` CI job.
"""
import datetime as dt
import json
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.app import dash as cd  # noqa: E402

H = 3600.0


def task(ts, tid, pool, chunk, epoch=1):
    return {"ts": ts, "kind": "task", "taskId": tid, "pool": pool, "chunk": chunk, "steps": 480, "round": 7, "epoch": epoch}


def st(ts, s):
    return {"ts": ts, "kind": "status", "s": s}


class PeerTaskTests(unittest.TestCase):
    def test_shadow_receipt_has_no_pending_points_or_paired_label(self):
        t = dict(task(10, "t1", "p1", 5), asyncRole="trainer", asyncMode="shadow", poolSize=2)
        items = [t, st(12, "training"), st(100, "uploading"),
                 dict(ts=110, kind="task_end", taskId="t1", result="submitted"), st(115, "waiting")]
        self.assertEqual(cd.task_result(t, items, now=40000), "shadow")
        self.assertEqual(cd.build_prev(items, now=120)["k"], "shadow")
        self.assertEqual(cd.build_tasks(items, now=120)[0]["k"], "shadow")
        activity = cd.build_activity(items, now=120)
        self.assertFalse(any(e["a"].startswith("Paired") for e in activity))
        self.assertTrue(any("No model update" in e["b"] for e in activity))
        items[3]["result"] = "lost"
        self.assertEqual(cd.task_result(t, items, now=120), "bad")


class TaskIntervalTests(unittest.TestCase):
    def test_task_ends_when_waiting_after_upload(self):
        items = [st(0, "waiting"), task(10, "t1", "p1", 5), st(11, "training"), st(100, "uploading"), st(105, "waiting")]
        (t, s, e, ended), = cd.task_intervals(items, now=500)
        self.assertEqual((s, e, ended), (10, 105, True))

    def test_waiting_before_upload_does_not_end_the_task(self):
        # "previous upload still in progress" puts the client in 'waiting' between training and uploading
        items = [task(10, "t1", "p1", 5), st(11, "training"), st(90, "waiting"), st(100, "uploading"), st(120, "waiting")]
        (_, _, e, _), = cd.task_intervals(items, now=500)
        self.assertEqual(e, 120)

    def test_task_stopped_before_upload_ends_at_idle(self):
        items = [task(10, "t1", "p1", 5), st(11, "training"), st(50, "idle")]
        (_, _, e, ended), = cd.task_intervals(items, now=500)
        self.assertEqual((e, ended), (50, True))

    def test_running_task_ends_now(self):
        items = [task(10, "t1", "p1", 5), st(11, "training")]
        (_, _, e, ended), = cd.task_intervals(items, now=500)
        self.assertEqual((e, ended), (500, False))


class RestartTests(unittest.TestCase):
    # the client can be closed at any time without writing anything; a 'start' entry marks the next run
    def test_task_cut_by_a_restart_ends_where_the_journal_stopped(self):
        items = cd.with_sessions([task(0, "t1", "p1", 1), st(1, "training"), {"ts": 30, "kind": "log", "k": "info", "text": "x"},
                                  {"ts": 5000, "kind": "start"}, st(5001, "idle")])
        (_, s, e, ended), = cd.task_intervals(items, now=6000)
        self.assertEqual((e, ended), (30, True))
        self.assertEqual(cd.build_strip(items, 6000)["segs"][0]["k"], "abort")

    def test_wait_cut_by_a_restart_is_not_stretched(self):
        items = cd.with_sessions([st(0, "waiting"), st(400, "waiting"), {"ts": 9000, "kind": "start"}, st(9001, "idle")])
        waits = [a for a in cd.build_activity(items, now=9100) if a["k"] == "wait"]
        self.assertEqual([w["b"] for w in waits], ["7 min"])

    def test_downtime_does_not_count_as_running(self):
        items = cd.with_sessions([task(0, "t1", "p1", 1), st(1, "training"), st(1000, "uploading"), st(1001, "waiting"),
                                  {"ts": 50000, "kind": "start"}, task(50001, "t2", "p2", 2), st(50002, "training")])
        # without the restart boundary the client would look idle for 13 hours (busy about 4%)
        self.assertAlmostEqual(cd.build_strip(items, 51001, window=60000)["busy"], 1.0, places=2)


class StripTests(unittest.TestCase):
    def test_outcomes_colour_the_tasks_and_waits_fill_the_gaps(self):
        now = 10 * H
        items = [st(now - 5 * H, "waiting"),
                 task(now - 4 * H, "t1", "p1", 1), st(now - 4 * H + 1, "training"), st(now - 3 * H, "uploading"), st(now - 3 * H + 5, "waiting"),
                 {"ts": now - 3 * H + 600, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": now - 3 * H + 900, "kind": "outcome", "pool": "p1", "passed": True},
                 task(now - 2 * H, "t2", "p2", 2), st(now - 2 * H + 1, "training"), st(now - H, "uploading"), st(now - H + 5, "waiting"),
                 {"ts": now - H + 900, "kind": "outcome", "pool": "p2", "passed": False, "clients": 2, "submitted": 1},
                 task(now - 0.5 * H, "t3", "p3", 3), st(now - 0.5 * H + 1, "training")]
        strip = cd.build_strip(items, now)
        kinds = [s["k"] for s in strip["segs"]]
        self.assertEqual(kinds, ["wait", "ok", "wait", "bad", "wait", "run"])
        self.assertEqual((strip["accepted"], strip["discarded"]), (1, 1))
        self.assertAlmostEqual(strip["busy"], (H + H + 0.5 * H + 10) / (5 * H), places=2)

    def test_uploaded_without_outcome_is_pending(self):
        items = [task(0, "t1", "p1", 1), st(1, "uploading"), st(2, "waiting"),
                 {"ts": 3, "kind": "task_end", "taskId": "t1", "result": "submitted"}]
        self.assertEqual(cd.build_strip(items, 100)["segs"][0]["k"], "pend")

    def test_pool_that_kept_only_some_results_is_unclear(self):
        # pool_passed says some delta survived, not that ours did
        items = [task(0, "t1", "p1", 1), st(1, "uploading"), st(2, "waiting"),
                 {"ts": 3, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 4, "kind": "outcome", "pool": "p1", "passed": True, "clients": 2, "submitted": 2, "survivors": 1}]
        self.assertEqual(cd.build_strip(items, 100)["segs"][0]["k"], "part")
        self.assertEqual(cd.build_activity(items)[0]["a"], "Your pool passed, 1 of 2 results kept")

    def test_pool_passed_but_our_upload_was_lost_is_bad(self):
        items = [task(0, "t1", "p1", 1), st(1, "uploading"), st(2, "waiting"),
                 {"ts": 3, "kind": "task_end", "taskId": "t1", "result": "lost"},
                 {"ts": 4, "kind": "outcome", "pool": "p1", "passed": True, "clients": 2, "submitted": 1, "survivors": 1}]
        self.assertEqual(cd.build_strip(items, 100)["segs"][0]["k"], "bad")

    def test_upload_without_a_result_after_three_hours_is_marked_not_found(self):
        # a pool settles within its own deadline, well under 3 h; after that the result isn't coming
        # (11 Dec: chunk 3,381 still "waiting for the cross-check" 11 h later)
        items = [task(0, "t1", "p1", 1), st(1, "training"), st(50, "uploading"), st(60, "waiting"),
                 {"ts": 70, "kind": "task_end", "taskId": "t1", "result": "submitted"}]
        self.assertEqual(cd.build_strip(items, 70 + H)["segs"][0]["k"], "pend")
        late = 70 + 3 * H + 1
        self.assertEqual(cd.build_strip(items, late)["segs"][0]["k"], "unk")
        self.assertEqual(cd.build_tasks(items, late)[0]["k"], "unk")
        up = [a for a in cd.build_activity(items, now=late) if a["a"] == "Uploaded chunk 1"]
        self.assertEqual(up[0]["b"], "no result found")

    def test_upload_still_running_is_sending_not_stopped(self):
        # the upload runs in the background after 'waiting'; task_end comes later
        # (12 Dec: chunk 4,533 showed "waiting for the cross-check" while the client was still retrying it)
        items = [task(0, "t1", "p1", 1), st(1, "training"), st(50, "uploading"), st(60, "waiting")]
        self.assertEqual(cd.build_strip(items, 100)["segs"][0]["k"], "send")
        self.assertEqual(cd.build_tasks(items, 100)[0]["k"], "send")

    def test_upload_cut_off_without_a_result_is_pending(self):
        # the client was stopped or restarted before the coordinator answered: it may still count
        base = [task(0, "t1", "p1", 1), st(1, "training"), st(50, "uploading"), st(60, "waiting")]
        for after in ([st(70, "idle")], [{"ts": 70, "kind": "status", "s": "off"}],
                      [task(80, "t2", "p2", 2), st(81, "training")]):
            self.assertEqual(cd.build_strip(base + after, 100)["segs"][0]["k"], "pend", after)
        self.assertEqual(cd.build_strip(base, 50 + 3 * H + 1)["segs"][0]["k"], "pend")

    def test_task_stopped_before_upload_is_marked_stopped(self):
        items = [task(0, "t1", "p1", 1), st(1, "training"), st(50, "idle")]
        self.assertEqual(cd.build_strip(items, 100)["segs"][0]["k"], "abort")

    def test_lost_upload_is_bad(self):
        items = [task(0, "t1", "p1", 1), st(1, "uploading"), st(2, "waiting"),
                 {"ts": 3, "kind": "task_end", "taskId": "t1", "result": "lost"}]
        self.assertEqual(cd.build_strip(items, 100)["segs"][0]["k"], "bad")

    def test_discarded_task_carries_a_short_reason_for_its_label(self):
        base = [task(0, "t1", "p1", 1), st(1, "training"), st(68 * 60, "uploading"), st(68 * 60 + 5, "waiting")]
        partner_gone = base + [{"ts": 68 * 60 + 9, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                               {"ts": 70 * 60, "kind": "outcome", "pool": "p1", "passed": False, "clients": 2, "submitted": 1}]
        mismatch = base + [{"ts": 68 * 60 + 9, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                           {"ts": 70 * 60, "kind": "outcome", "pool": "p1", "passed": False, "clients": 2, "submitted": 2}]
        lost = base + [{"ts": 68 * 60 + 9, "kind": "task_end", "taskId": "t1", "result": "lost"}]
        for items, why in ((partner_gone, "Partner didn't finish"), (mismatch, "Results didn't match"), (lost, "Upload failed")):
            seg = cd.build_strip(items, 2 * H)["segs"][0]
            self.assertEqual((seg["k"], seg.get("why")), ("bad", why))
        ok = base + [{"ts": 70 * 60, "kind": "outcome", "pool": "p1", "passed": True}]
        self.assertNotIn("why", cd.build_strip(ok, 2 * H)["segs"][0])

    def test_task_cut_short_by_the_round_end_is_lost_not_stopped(self):
        items = [task(0, "t1", "p1", 1), st(1, "training"),
                 {"ts": 1080, "kind": "log", "k": "bad", "text": "Round 7 ended before local training finished. Partial progress was not submitted."},
                 st(1084, "waiting")]
        seg = cd.build_strip(items, 2 * H)["segs"][0]
        self.assertEqual((seg["k"], seg.get("why")), ("bad", "Round ended first"))
        self.assertEqual(cd.build_tasks(items, 2 * H)[0]["k"], "bad")

    def test_old_tasks_are_clipped_to_the_window(self):
        now = 20 * H
        items = [task(now - 13 * H, "t1", "p1", 1), st(now - 13 * H + 1, "training"), st(now - 11.5 * H, "uploading"), st(now - 11.5 * H + 1, "waiting")]
        seg = cd.build_strip(items, now)["segs"][0]
        self.assertEqual(seg["s"], now - cd.WINDOW_S)


class ActivityTests(unittest.TestCase):
    def test_newest_first_with_readable_texts(self):
        items = [st(0, "waiting"), task(10, "t1", "p1", 2391),
                 {"ts": 20, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 30, "kind": "outcome", "pool": "p1", "chunk": 2391, "passed": True},
                 {"ts": 40, "kind": "log", "k": "upd", "text": "🔄 Updated to a new version"}]
        act = cd.build_activity(items, now=40)
        self.assertEqual([a["a"] for a in act],
                         ["🔄 Updated to a new version", "Chunk 2,391 accepted", "Training chunk 2,391"])

    def test_short_waits_are_left_out_and_long_ones_say_how_long(self):
        act = cd.build_activity([st(0, "waiting"), st(60, "training"), st(100, "waiting"), st(100 + 20 * 60, "training")], now=5000)
        waits = [a for a in act if a["k"] == "wait"]
        self.assertEqual([(w["ts"], w["b"]) for w in waits], [(100, "20 min")])

    def test_ongoing_wait_shows_once_it_is_long(self):
        self.assertEqual(sum(a["k"] == "wait" for a in cd.build_activity([st(0, "waiting")], now=200)), 0)
        self.assertEqual(sum(a["k"] == "wait" for a in cd.build_activity([st(0, "waiting")], now=600)), 1)

    def test_upload_line_goes_once_the_pool_result_is_in(self):
        items = [task(0, "t1", "p1", 5), {"ts": 2, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 task(10, "t2", "p2", 6), {"ts": 12, "kind": "task_end", "taskId": "t2", "result": "submitted"},
                 {"ts": 20, "kind": "outcome", "pool": "p1", "chunk": 5, "passed": True}]
        texts = [a["a"] for a in cd.build_activity(items, now=30)]
        self.assertNotIn("Uploaded chunk 5", texts)
        self.assertIn("Uploaded chunk 6", texts)

    def test_task_start_reads_pool_then_weights_then_training(self):
        items = [st(0, "waiting"), st(100, "downloading"),
                 {"ts": 141, "kind": "task", "taskId": "t1", "pool": "p1796962647025_0aefd8", "chunk": 2447, "steps": 480,
                  "round": 1286, "poolSize": 2, "dl_s": 41, "dl_mb": 1300},
                 st(142, "training"), st(3000, "uploading"), st(3005, "waiting")]
        act = cd.build_activity(items, now=3100)
        self.assertEqual([(a["a"], a["b"]) for a in act],
                         [("Training chunk 2,447", "480 steps"),
                          ("Weights for round 1,286 ready", "1.3 GB in 41 s"),
                          ("Paired with 1 other GPU", "pool 0aefd8")])
        self.assertEqual([a["ts"] for a in act][1:], [141 - 0.001, 100])

    def test_paired_line_names_the_partner_gpu_when_the_server_sends_it(self):
        items = [{"ts": 141, "kind": "task", "taskId": "t1", "pool": "p1_0aefd8", "chunk": 7, "steps": 480,
                  "round": 3, "poolSize": 2, "peers": ["NVIDIA GeForce RTX 3060"]}]
        line = [a for a in cd.build_activity(items, now=200) if a["a"].startswith("Paired")][0]
        self.assertEqual((line["a"], line["b"]), ("Paired with an RTX 3060", "pool 0aefd8"))

    def test_only_the_running_task_shows_its_estimate(self):
        items = [task(10, "t1", "p1", 2447), st(11, "training"), {"ts": 300, "kind": "eta", "taskId": "t1", "min": 71}]
        self.assertEqual(cd.build_activity(items, now=400)[0]["b"], "480 steps, about 71 min")
        items += [st(4000, "uploading"), st(4005, "waiting")]
        line = next(a for a in cd.build_activity(items, now=5000) if a["a"].startswith("Training"))
        self.assertEqual(line["b"], "480 steps")

    def test_accepted_names_the_partner_and_the_round(self):
        items = [task(10, "t1", "p1", 2391), {"ts": 20, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 30, "kind": "outcome", "pool": "p1", "chunk": 2391, "round": 1286, "passed": True, "partners": ["thekk"]}]
        self.assertEqual(cd.build_activity(items, now=40)[0]["b"], "cross-check passed with thekk, round 1,286")
        items[-1] = {**items[-1], "partners": []}
        self.assertEqual(cd.build_activity(items, now=40)[0]["b"], "cross-check passed, round 1,286")

    def test_waiting_for_a_partner_says_so(self):
        items = [st(0, "waiting"), {"ts": 5, "kind": "waitnote", "text": "⏳ Pool matchmaking 1/2 (waiting for peers)"},
                 st(15 * 60, "downloading")]
        w = [a for a in cd.build_activity(items, now=2000) if a["k"] == "wait"][0]
        self.assertEqual((w["a"], w["b"]), ("Waiting for a partner", "no GPU with matching hardware free, 15 min"))

    def test_retries_close_together_make_one_line(self):
        net = lambda ts, why: {"ts": ts, "kind": "net", "why": why}
        items = [net(0, "read timed out"), net(20, "read timed out"), net(40, "read timed out"), net(2000, "connection failed")]
        act = cd.build_activity(items, now=3000)
        self.assertEqual([(a["ts"], a["a"], a["b"]) for a in act],
                         [(2000, "Connection trouble", "1 retry, connection failed"),
                          (0, "Server slow to answer", "3 retries, read timed out")])

    def test_discard_reason_comes_from_the_public_event(self):
        self.assertEqual(cd.discard_reason({"clients": 2, "submitted": 1}), "your partner didn't deliver")
        self.assertEqual(cd.discard_reason({"clients": 2, "submitted": 2}), "the results in the pool didn't match")
        self.assertEqual(cd.discard_reason({}), "the cross-check didn't pass")

    def test_discard_reason_and_short_reason_prefer_server_reason_field(self):
        # Live server pool_discarded events omit `clients` and send `reason` + `closed_by`.
        self.assertEqual(cd.discard_reason({"reason": "missing_peer", "submitted": 1}),
                         "your partner didn't deliver")
        self.assertEqual(cd.discard_reason({"reason": "missing_peer", "closed_by": "round_end", "submitted": 1}),
                         "the round ended before your partner finished")
        self.assertEqual(cd.discard_reason({"reason": "cross_check", "submitted": 2}),
                         "the results in the pool didn't match")
        self.assertEqual(cd.discard_reason({"reason": "memory", "submitted": 2}),
                         "the coordinator ran short of memory while checking the pool")
        self.assertEqual(cd.discard_reason({"reason": "adaptive_solo:norm_envelope", "submitted": 1}),
                         "the solo sanity check didn't pass")

        base = [task(0, "t1", "p1", 1), st(1, "training"), st(68 * 60, "uploading"), st(68 * 60 + 5, "waiting"),
                {"ts": 68 * 60 + 9, "kind": "task_end", "taskId": "t1", "result": "submitted"}]
        cases = [
            ({"reason": "missing_peer", "submitted": 1}, "Partner didn't finish"),
            ({"reason": "missing_peer", "closed_by": "round_end", "submitted": 1}, "Round ended first"),
            ({"reason": "cross_check", "submitted": 2}, "Results didn't match"),
            ({"reason": "memory", "submitted": 2}, "Server busy"),
            ({"reason": "adaptive_solo:norm_envelope", "submitted": 1}, "Solo check failed"),
        ]
        for extra, want in cases:
            items = base + [{"ts": 70 * 60, "kind": "outcome", "pool": "p1", "passed": False, **extra}]
            self.assertEqual(cd.short_reason(items[0], items), want, extra)

    def test_poll_outcomes_persists_server_discard_reason_and_closed_by(self):
        with tempfile.TemporaryDirectory() as tmp:
            dash = cd.Dash(tmp, push=lambda *a: None, server_fn=lambda: "http://coord.invalid", user_fn=lambda: "twoffles")
            now = time.time()
            dash.journal.add("task", ts=now - 600, taskId="t1", pool="p_disc", chunk=2669, round=29, poolSize=2)
            dash.journal.add("task_end", ts=now - 300, taskId="t1", result="submitted")
            with mock.patch.object(dash, "_get", side_effect=[
                {"events": []},  # submissions
                {"events": []},  # pool_passed
                {"events": [{"ts": now - 10, "pool": "p_disc", "submitted": 1,
                             "reason": "missing_peer", "closed_by": "rescue_deadline", "rescued": True}]},
            ]):
                dash._poll_outcomes()
            outcomes = [e for e in dash.journal.snapshot() if e.get("kind") == "outcome"]
            self.assertEqual(len(outcomes), 1)
            self.assertEqual(outcomes[0]["reason"], "missing_peer")
            self.assertEqual(outcomes[0]["closed_by"], "rescue_deadline")
            self.assertIs(outcomes[0]["rescued"], True)


class PairedWithTests(unittest.TestCase):
    def test_names_the_gpu_with_the_right_article(self):
        self.assertEqual(cd.paired_with(["NVIDIA GeForce RTX 3060"], 2), "an RTX 3060")
        self.assertEqual(cd.paired_with(["NVIDIA GeForce GTX 1080 Ti"], 2), "a GTX 1080 Ti")
        self.assertEqual(cd.paired_with(["NVIDIA A100-SXM4-40GB"], 2), "an A100-SXM4-40GB")
        self.assertEqual(cd.paired_with(["Apple M2 Pro", "AMD Radeon RX 7900 XTX"], 3), "an Apple M2 Pro and a Radeon RX 7900 XTX")
        self.assertEqual(cd.paired_with(["Intel(R) Arc(TM) A770 Graphics"], 2), "an Arc A770")

    def test_unknown_peers_are_counted(self):
        self.assertEqual(cd.paired_with(["", "NVIDIA GeForce RTX 4090"], 3), "an RTX 4090 and 1 other GPU")
        self.assertEqual(cd.paired_with(None, 2), "1 other GPU")
        self.assertEqual(cd.paired_with(None, 3), "2 other GPUs")
        self.assertEqual(cd.paired_with(["", ""], 3), "2 other GPUs")
        self.assertIsNone(cd.paired_with(None, 1))
        self.assertIsNone(cd.paired_with(None, None))

    def test_three_peers_read_as_a_list(self):
        self.assertEqual(cd.paired_with(["NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 3070", "NVIDIA GeForce GTX 1660"], 4),
                         "an RTX 3060, an RTX 3070 and a GTX 1660")


class BoardTests(unittest.TestCase):
    ROWS = [{"username": f"u{i}", "tokens": 1000 - i, "submissions": 30 - i} for i in range(30)]

    def test_top_rows_ranked_by_tokens_with_you_marked(self):
        b = cd.build_board(list(reversed(self.ROWS)), "u3", "tokens", "submissions", top=5)
        self.assertEqual([r["name"] for r in b["rows"]], ["u0", "u1", "u2", "u3", "u4"])
        self.assertEqual([r["me"] for r in b["rows"]], [False, False, False, True, False])
        self.assertIsNone(b["me"])                                  # already in the list

    def test_you_outside_the_top_come_separately(self):
        b = cd.build_board(self.ROWS, "u17", "tokens", "submissions", top=5)
        self.assertEqual(b["me"], {"r": 18, "name": "u17", "tokens": 983, "n": 13, "me": True, "power": False})
        self.assertEqual(b["of"], 30)

    def test_power_users_are_flagged_both_in_the_top_and_apart(self):
        rows = [{"username": "a", "tokens": 100, "submissions": 1},
                {"username": "p", "tokens": 50, "submissions": 1, "power": True}]
        b = cd.build_board(rows, "p", "tokens", "submissions", top=1)
        self.assertFalse(b["rows"][0]["power"])
        self.assertEqual(b["me"], {"r": 2, "name": "p", "tokens": 50, "n": 1, "me": True, "power": True})

    def test_no_rows(self):
        self.assertIsNone(cd.build_board(None, "me", "tokens", "submissions"))

    def test_the_page_gets_enough_rows_to_fill_a_tall_window(self):
        rows = [{"username": f"u{i}", "tokens": 1000 - i, "submissions": 1} for i in range(150)]
        self.assertEqual(len(cd.build_board(rows, "u0", "tokens", "submissions")["rows"]), 100)

    def test_day_period_counts_from_utc_midnight_with_one_hour_at_least(self):
        midnight = dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc).timestamp()
        self.assertEqual(cd.period_seconds("today", midnight + 5 * H), 5 * H)
        self.assertEqual(cd.period_seconds("today", midnight + 60), H)          # just after midnight
        self.assertEqual(cd.period_seconds("week", midnight + 5 * H), 6 * 86400 + 5 * H)

    def test_rows_get_their_average_and_the_board_a_total(self):
        rows = [{"username": "a", "tokens": 7200, "steps": 2, "submissions": 1},
                {"username": "me", "tokens": 3600, "steps": 1, "submissions": 1}]
        b = cd.build_board(rows, "me", "tokens", "submissions", seconds=3600)
        self.assertEqual([r["rate"] for r in b["rows"]], [2.0, 1.0])
        self.assertEqual(b["total"], {"tokens": 10800, "steps": 3, "rate": 3.0, "stepsRate": 3 / 3600})

    def test_total_counts_people_below_the_top_and_rows_without_steps(self):
        rows = [{"username": f"u{i}", "tokens": 100, "submissions": 1} for i in range(5)]
        b = cd.build_board(rows, "u4", "tokens", "submissions", top=2, seconds=100)
        self.assertEqual((b["total"]["tokens"], b["total"]["steps"]), (500, 0))
        self.assertEqual(b["me"]["rate"], 1.0)

    def test_all_time_board_has_no_rates(self):
        b = cd.build_board(self.ROWS, "u3", "tokens", "submissions", top=5)
        self.assertNotIn("total", b)
        self.assertNotIn("rate", b["rows"][0])


class GoalTests(unittest.TestCase):
    NOW = dt.datetime(2026, 12, 16, 12, tzinfo=dt.timezone.utc).timestamp()

    def test_date_at_the_week_pace(self):
        secs = cd.period_seconds("week", self.NOW)
        g = cd.build_goal(60_000_000_000, 40_000_000_000, self.NOW)
        self.assertAlmostEqual(g["at"], self.NOW + 40e9 / (40e9 / secs))
        self.assertAlmostEqual(g["perDay"], 40e9 / secs * 86400)
        self.assertFalse(g["reached"])

    def test_goal_passed_says_done_and_gives_no_date(self):
        g = cd.build_goal(101_000_000_000, 30_000_000_000, self.NOW)
        self.assertTrue(g["reached"])
        self.assertIsNone(g["at"])

    def test_goal_passed_is_said_even_without_a_pace(self):
        for week in (0, None):
            g = cd.build_goal(101_000_000_000, week, self.NOW)
            self.assertEqual((g["reached"], g["at"]), (True, None))

    def test_a_pace_too_slow_gives_no_date(self):
        g = cd.build_goal(50_000_000_000, 5000, self.NOW)
        self.assertIsNone(g["at"])
        self.assertTrue(g["far"])
        self.assertFalse(cd.build_goal(60e9, 40e9, self.NOW)["far"])

    def test_no_pace_or_no_total_gives_nothing(self):
        self.assertIsNone(cd.build_goal(60e9, 0, self.NOW))
        self.assertIsNone(cd.build_goal(60e9, None, self.NOW))
        self.assertIsNone(cd.build_goal(None, 40e9, self.NOW))


class HardwareTests(unittest.TestCase):
    def test_pool_breakdown_reads_as_hardware(self):
        hw = cd.build_hardware({"CUDA-bf16-ada": {"training": 6, "forming": 1, "clients": 13},
                                "CUDA-fp32-pascal": {"training": 1, "forming": 0, "clients": 2},
                                "CPU-fp32-unknown": {"training": 1, "forming": 1, "clients": 3},
                                "ROCM-bf16-rdna3": {"training": 3, "forming": 0, "clients": 7},
                                "DIRECTML-fp32-rdna4": {"training": 2, "forming": 0, "clients": 5},
                                "ROCM-fp32-amd_igpu": {"training": 2, "forming": 0, "clients": 6},
                                "DIRECTML-fp32-rocm": {"training": 1, "forming": 0, "clients": 4},
                                "ROCM-bf16-rocm": {"training": 1, "forming": 0, "clients": 1}})
        self.assertEqual([(h["label"], h["pools"], h["gpus"]) for h in hw],
                         [("CUDA, bf16, Ada", 6, 13), ("ROCm, bf16, RDNA 3 (RX 7000)", 3, 7),
                          ("ROCm, fp32, Integrated graphics", 2, 6),
                          ("DirectML, fp32, RDNA 4 (RX 9000)", 2, 5), ("DirectML, fp32", 1, 4),
                          ("CPU, fp32", 1, 3), ("CUDA, fp32, Pascal", 1, 2), ("ROCm, bf16", 1, 1)])
        self.assertEqual(cd.build_hardware(None), [])


class TaskListTests(unittest.TestCase):
    def test_each_task_with_its_result_and_duration_newest_first(self):
        items = [task(0, "t1", "p1", 11), st(1, "training"), st(3600, "uploading"), st(3610, "waiting"),
                 {"ts": 3700, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 4000, "kind": "outcome", "pool": "p1", "passed": True, "submitted": 2, "survivors": 2},
                 task(4100, "t2", "p2", 12), st(4101, "training"), st(5000, "idle"),
                 task(6000, "t3", "p3", 13), st(6001, "training")]
        rows = cd.build_tasks(items, now=7000)
        self.assertEqual([(r["chunk"], r["k"], r["dur"]) for r in rows],
                         [(13, "run", 1000), (12, "abort", 900), (11, "ok", 3610)])


class PrevUploadTests(unittest.TestCase):
    # the cross-check and counted steps follow the last upload while the next task trains:
    # its pool settles minutes after the client took new work
    def test_last_delivered_task_while_the_next_one_trains(self):
        items = [task(0, "t1", "p1", 11), st(1, "training"), st(50, "uploading"), st(60, "waiting"),
                 {"ts": 70, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 task(90, "t2", "p2", 12), st(91, "training")]
        self.assertEqual(cd.build_prev(items, 100, "t2"), {"taskId": "t1", "chunk": 11, "k": "pend"})
        items.append({"ts": 200, "kind": "outcome", "pool": "p1", "chunk": 11, "passed": True,
                      "clients": 2, "submitted": 2, "survivors": 2})
        self.assertEqual(cd.build_prev(items, 300, "t2")["k"], "ok")

    def test_nothing_when_the_last_upload_failed(self):
        items = [task(0, "t1", "p1", 11), {"ts": 70, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 task(90, "t2", "p2", 12), {"ts": 170, "kind": "task_end", "taskId": "t2", "result": "lost"},
                 task(190, "t3", "p3", 13)]
        self.assertIsNone(cd.build_prev(items, 200, "t3"))

    def test_a_retry_of_the_running_task_is_not_its_own_previous_upload(self):
        # 11 Dec 23:18: a 409 on the finalize, then the client trained the same task again;
        # its failed upload shows on the upload step, so the steps after it keep the one before
        items = [task(0, "t1", "p1", 11), {"ts": 70, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 task(90, "t2", "p2", 12), {"ts": 170, "kind": "task_end", "taskId": "t2", "result": "lost"},
                 task(190, "t2", "p2", 12)]
        self.assertEqual(cd.build_prev(items, 200, "t2")["taskId"], "t1")
        self.assertIsNone(cd.build_prev(items[2:], 200, "t2"))

    def test_an_old_upload_is_not_shown(self):
        items = [task(0, "t1", "p1", 11), {"ts": 70, "kind": "task_end", "taskId": "t1", "result": "submitted"}]
        self.assertEqual(cd.build_prev(items, 70 + cd.NO_RESULT_S - 1)["taskId"], "t1")
        self.assertIsNone(cd.build_prev(items, 70 + cd.NO_RESULT_S + 1))


class LastResultTests(unittest.TestCase):
    def test_latest_settled_task_with_its_reason(self):
        items = [task(0, "t1", "p1", 11), {"ts": 2, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 3, "kind": "outcome", "pool": "p1", "chunk": 11, "passed": True, "clients": 2, "submitted": 2, "survivors": 2},
                 task(5, "t2", "p2", 12), {"ts": 6, "kind": "task_end", "taskId": "t2", "result": "submitted"},
                 {"ts": 7, "kind": "outcome", "pool": "p2", "chunk": 12, "passed": False, "clients": 2, "submitted": 1}]
        self.assertEqual(cd.build_last(items), {"ts": 7, "chunk": 12, "k": "bad", "why": "your partner didn't deliver"})

    def test_pool_passed_without_our_upload_reports_the_lost_upload(self):
        items = [task(0, "t1", "p1", 11), {"ts": 2, "kind": "task_end", "taskId": "t1", "result": "lost", "detail": "HTTP 403: x"},
                 {"ts": 3, "kind": "outcome", "pool": "p1", "chunk": 11, "passed": True, "clients": 2, "submitted": 1, "survivors": 1}]
        self.assertEqual(cd.build_last(items), {"ts": 3, "chunk": 11, "k": "bad", "why": "the upload didn't reach the server"})

    def test_nothing_settled_yet(self):
        self.assertIsNone(cd.build_last([task(0, "t1", "p1", 11)]))

    def test_pool_we_never_delivered_to_gets_no_banner(self):
        # 11 Dec: chunk 1,814 tried three times (two stops, then the round ended); the pool was
        # discarded with 1 of 2 deltas, and the missing one was ours, not the partner's
        items = [task(0, "t1", "p1", 11), {"ts": 2, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 3, "kind": "outcome", "pool": "p1", "chunk": 11, "passed": True, "clients": 2, "submitted": 2, "survivors": 2},
                 task(10, "t2", "p2", 12), st(11, "training"), st(500, "idle"),
                 task(600, "t2", "p2", 12), st(601, "training"),
                 {"ts": 900, "kind": "log", "k": "bad", "text": "Round 7 ended before local training finished. Partial progress was not submitted."},
                 st(901, "waiting"),
                 {"ts": 905, "kind": "outcome", "pool": "p2", "chunk": 12, "passed": False, "clients": 2, "submitted": 1}]
        self.assertEqual(cd.build_last(items)["chunk"], 11)
        self.assertNotIn("Chunk 12 discarded", [a["a"] for a in cd.build_activity(items, now=1000)])
        strip = cd.build_strip(items, 1000)
        self.assertEqual([(g["k"], g.get("why")) for g in strip["segs"] if g.get("chunk") == 12],
                         [("abort", None), ("bad", "Round ended first")])
        self.assertEqual((strip["accepted"], strip["discarded"]), (1, 1))

    def test_a_retry_of_the_same_task_does_not_take_the_upload_of_another_attempt(self):
        items = [task(0, "t1", "p1", 11), st(1, "training"), st(50, "idle"),
                 task(60, "t1", "p1", 11), st(61, "training"), st(100, "uploading"), st(105, "waiting"),
                 {"ts": 110, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 120, "kind": "outcome", "pool": "p1", "chunk": 11, "passed": True, "clients": 2, "submitted": 2, "survivors": 2}]
        self.assertEqual([g["k"] for g in cd.build_strip(items, 200)["segs"] if g["k"] != "wait"], ["abort", "ok"])

    def test_the_banner_goes_away_after_ten_minutes(self):
        items = [task(0, "t1", "p1", 11), {"ts": 2, "kind": "task_end", "taskId": "t1", "result": "submitted"},
                 {"ts": 1000, "kind": "outcome", "pool": "p1", "chunk": 11, "passed": False, "clients": 2, "submitted": 1}]
        self.assertEqual(cd.build_last(items, now=1000 + 9 * 60)["k"], "bad")
        self.assertIsNone(cd.build_last(items, now=1000 + 11 * 60))


class LogFilterTests(unittest.TestCase):
    def test_keeps_updates_and_errors_but_not_upload_lines(self):
        self.assertEqual(cd.classify_log("🔄 Updated to a new version — restarting..."), "upd")
        self.assertEqual(cd.classify_log("⛔ Cannot train: x"), "bad")
        self.assertIsNone(cd.classify_log("✅ Submitted successfully!"))
        self.assertIsNone(cd.classify_log("❌ Round lost — submit failed (HTTP 500): x"))
        self.assertIsNone(cd.classify_log("Preparing model..."))
        self.assertIsNone(cd.classify_log(None))
        self.assertEqual(cd.classify_log("Training stopped: no work for this GPU. Choose another backend or retry when compatible work is available."), "bad")

    def test_round_ending_under_a_task_is_kept(self):
        line = "Round 2585 ended before local training finished. Partial progress was not submitted."
        self.assertEqual(cd.classify_log(line), "bad")
        self.assertIsNone(cd.classify_log("Training interrupted. Partial progress was not submitted."))

    def test_retries_are_recognised_with_their_cause(self):
        T = "HTTPSConnectionPool(host='server.crowdgpt.net', port=443): Read timed out. (read timeout=10)"
        self.assertEqual(cd.classify_retry("GET retry 1/4: " + T), "read timed out")
        self.assertEqual(cd.classify_retry("POST retry 2/4 on https://x: ConnectionError(Max retries exceeded)"), "connection failed")
        self.assertEqual(cd.classify_retry("Download retry 1 for weights: HTTP 502"), "HTTP 502")
        self.assertEqual(cd.classify_retry("Chunk 3/9 retry 1: Read timed out."), "read timed out")
        self.assertEqual(cd.classify_retry("[wait] coordinator status request failed: HTTP 503 — retrying in 10s"), "HTTP 503")
        self.assertIsNone(cd.classify_retry("[step 212] loss 3.41"))


class EpochTests(unittest.TestCase):
    def test_done_and_assigned_from_public_dataset_stats(self):
        ds = {"permutationSize": 5659, "consumedThroughPos": 2430, "permutationProgress": 2445, "currentEpoch": 1}
        items = [{"ts": 1, "kind": "outcome", "passed": True, "epoch": 1}, {"ts": 2, "kind": "outcome", "passed": False, "epoch": 1},
                 {"ts": 3, "kind": "outcome", "passed": True, "epoch": 0}]
        e = cd.build_epoch(ds, items)
        self.assertEqual((e["size"], e["done"], e["assigned"], e["mine"]), (5659, 2431, 2445, 1))

    def test_missing_stats_give_none(self):
        self.assertIsNone(cd.build_epoch(None, []))
        self.assertIsNone(cd.build_epoch({"permutationSize": 0}, []))


class RankTests(unittest.TestCase):
    ROWS = [{"username": n, "tokens": t, "submissions": s} for n, t, s in
            [("a", 900, 9), ("b", 700, 7), ("nightowl", 500, 5), ("me", 400, 4), ("c", 100, 1)]]

    def test_neighbours_and_gap(self):
        r = cd.build_rank(self.ROWS, "me")
        self.assertEqual(r["rank"], 4)
        self.assertEqual([x["name"] for x in r["rows"]], ["b", "nightowl", "me", "c"])
        self.assertEqual(r["next"], {"name": "nightowl", "gap_tokens": 100, "gap_tasks": 2})

    def test_first_place_has_no_next(self):
        self.assertIsNone(cd.build_rank(self.ROWS, "a")["next"])

    def test_not_on_the_board_yet(self):
        r = cd.build_rank(self.ROWS, "newcomer")
        self.assertIsNone(r["rank"])
        self.assertEqual(r["of"], 5)


class StreakTests(unittest.TestCase):
    TODAY = dt.date(2026, 12, 11)

    def per(self, active):
        return {(self.TODAY - dt.timedelta(days=i)).isoformat(): 3 for i in active}

    def test_current_streak_counts_back_from_today(self):
        s = cd.build_streak(self.per(range(0, 9)), self.TODAY)
        self.assertEqual((s["cur"], s["best"]), (9, 9))
        self.assertEqual(len(s["days"]), cd.STREAK_DAYS)

    def test_today_without_work_keeps_yesterdays_streak(self):
        s = cd.build_streak(self.per(range(1, 5)), self.TODAY)
        self.assertEqual(s["cur"], 4)

    def test_gap_breaks_it_and_best_is_kept(self):
        s = cd.build_streak(self.per(list(range(0, 3)) + list(range(12, 26))), self.TODAY)
        self.assertEqual((s["cur"], s["best"]), (3, 14))
        self.assertEqual(s["bestMonth"], "November")


class JournalTests(unittest.TestCase):
    def test_survives_restart_and_prunes_old_entries(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "j.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps({"ts": 1.0, "kind": "status", "s": "idle"}) + "\n")
                f.write("not json\n")
            j = cd.Journal(p)
            self.assertEqual(j.snapshot(), [])
            j.add("status", s="waiting")
            self.assertEqual([e["s"] for e in cd.Journal(p).snapshot()], ["waiting"])


class ObserveTests(unittest.TestCase):
    def make(self, d):
        return cd.Dash(d, push=lambda ev, data: None, server_fn=lambda: "", user_fn=lambda: "me")

    def test_events_land_in_the_journal_and_never_raise(self):
        with tempfile.TemporaryDirectory() as d:
            dash = self.make(d)
            dash.observe("status", "downloading")
            dash.observe("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "epoch": 1})
            dash.observe("stats", {"step": 10, "target": 480, "loss": 3.2})
            dash.observe("status", "status")
            dash.observe("log", "🔄 Updated to a new version")
            dash.observe("model_preview", {"cards": [{"match": True}, {"match": False}]})
            dash.observe("task", None)
            dash.observe("stats", "garbage")
            kinds = [e["kind"] for e in dash.journal.snapshot()]
            self.assertIsNotNone(dash.snapshot()["since"])
            self.assertEqual(kinds, ["start", "status", "task", "status", "log", "pred"])
            self.assertEqual(dash.cur["step"], 10)

    def test_snapshot_says_where_the_current_task_is(self):
        with tempfile.TemporaryDirectory() as d:
            dash = self.make(d)
            dash.observe("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2})
            dash.observe("status", "training")
            self.assertEqual(dash.snapshot()["cur"]["result"], "abort")   # not finished yet
            dash.observe("status", "uploading")
            dash.observe("status", "waiting")
            dash.observe("task_end", {"taskId": "t1", "result": "submitted"})
            snap = dash.snapshot()
            self.assertEqual((snap["cur"]["result"], snap["cur"]["poolSize"]), ("pend", 2))
            self.assertIsNone(snap["prev"])
            dash.observe("status", "preparing")
            dash.observe("task", {"taskId": "t2", "pool": "p2", "chunk": 8, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2})
            snap = dash.snapshot()
            self.assertEqual((snap["cur"]["taskId"], snap["prev"]), ("t2", {"taskId": "t1", "chunk": 7, "k": "pend"}))

    def test_snapshot_keeps_the_last_tasks_result_when_idle(self):
        # stopping sends 'idle' before the pool outcome lands; the page can only leave
        # "waiting for your pool" if the snapshot still carries that task's result while idle
        with tempfile.TemporaryDirectory() as d:
            dash = self.make(d)
            dash.observe("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2})
            dash.observe("status", "uploading")
            dash.observe("task_end", {"taskId": "t1", "result": "submitted"})
            dash.observe("status", "idle")
            self.assertEqual(dash.snapshot()["cur"], {"taskId": "t1", "result": "pend"})
            dash.journal.add("outcome", pool="p1", chunk=7, epoch=1, round=3, passed=True,
                             clients=2, submitted=2, survivors=2, partners=[])
            self.assertEqual(dash.snapshot()["cur"], {"taskId": "t1", "result": "ok"})

    def test_snapshot_without_network_data(self):
        with tempfile.TemporaryDirectory() as d:
            snap = self.make(d).snapshot()
            json.dumps(snap)
            self.assertIsNone(snap["rank"])
            self.assertIsNone(snap["net"])


class ObserveJournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = [1000.0]
        p = mock.patch.object(cd.time, "time", lambda: self.clock[0])
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        self.dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: "", user_fn=lambda: "me")

    def kinds(self, k):
        return [e for e in self.dash.journal.snapshot() if e["kind"] == k]

    def test_download_time_and_size_go_with_the_task_that_follows(self):
        d = self.dash
        d.observe("status", "downloading")
        d.observe("overlay_progress", {"done": 5e8, "total": 1.3e9})
        self.clock[0] = 1041
        d.observe("status", "preparing")
        d.observe("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "poolSize": 2})
        t = self.kinds("task")[0]
        self.assertEqual((t["dl_s"], t["dl_mb"]), (41, 1300))
        self.assertEqual(d.snapshot()["cur"]["dl_s"], 41)

    def test_task_keeps_its_peers_and_the_snapshot_says_who(self):
        self.dash.observe("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "poolSize": 2,
                                   "peers": ["NVIDIA GeForce RTX 3060"]})
        self.dash.observe("status", "training")
        self.assertEqual(self.kinds("task")[0]["peers"], ["NVIDIA GeForce RTX 3060"])
        self.assertEqual(self.dash.snapshot()["cur"]["paired"], "an RTX 3060")

    def test_estimate_is_written_once_the_task_is_under_way(self):
        d = self.dash
        self.clock[0] = 0.0
        d.observe("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "poolSize": 2})
        d.observe("status", "training")
        self.clock[0] = 60
        d.observe("stats", {"step": 2, "target": 480, "time_left": 90})          # too early to trust
        self.clock[0] = 300
        d.observe("stats", {"step": 30, "target": 480, "time_left": 66})
        self.clock[0] = 360
        d.observe("stats", {"step": 36, "target": 480, "time_left": 65})
        self.assertEqual([(e["taskId"], e["min"]) for e in self.kinds("eta")], [("t1", 71)])

    def test_retries_go_to_the_journal_not_as_raw_text(self):
        self.dash.observe("log", "GET retry 1/4: HTTPSConnectionPool(host='server.crowdgpt.net', port=443): Read timed out. (read timeout=10)")
        self.dash.observe("log", "[step 212] loss 3.41 · 562 tok/s")
        self.assertEqual([(e["kind"], e.get("why")) for e in self.dash.journal.snapshot() if e["kind"] in ("net", "log")],
                         [("net", "read timed out")])

    def test_wait_messages_are_kept_once_each(self):
        d = self.dash
        d.observe("status", "waiting")
        for _ in range(3):
            d.observe("log", "⏳ Pool matchmaking 1/2 (waiting for peers)")
        d.observe("log", "⏳ waiting for available work")
        d.observe("status", "downloading")
        d.observe("status", "waiting")
        d.observe("log", "⏳ waiting for available work")
        self.assertEqual([e["text"] for e in self.kinds("waitnote")],
                         ["⏳ Pool matchmaking 1/2 (waiting for peers)", "⏳ waiting for available work", "⏳ waiting for available work"])


class PollTests(unittest.TestCase):
    """poll() against a local stand-in for the coordinator's public endpoints."""

    def setUp(self):
        if cd.requests is None:
            self.skipTest("needs requests")
        import http.server
        import threading
        import urllib.parse
        test = self
        self.calls = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                u = urllib.parse.urlparse(self.path)
                q = dict(urllib.parse.parse_qsl(u.query))
                test.calls.append((u.path, q))
                body = test.route(u.path, q)
                data = json.dumps(body).encode()
                self.send_response(200 if body is not None else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.tmp = tempfile.TemporaryDirectory()
        self.history_from = "2000-01-01"
        now = int(time.time())
        self.events = {"pool_passed": [{"t": "", "ts": now, "type": "pool_passed", "pool": "p_mine", "clients": 2, "submitted": 2, "survivors": 2},
                                       {"t": "", "ts": now, "type": "pool_passed", "pool": "p_other", "clients": 2, "submitted": 2, "survivors": 2}],
                       "pool_discarded": [],
                       "submission": [{"ts": now - 60, "type": "submission", "user": "me", "pool": "p_mine"},
                                      {"ts": now - 50, "type": "submission", "user": "thekk", "pool": "p_mine"},
                                      {"ts": now - 40, "type": "submission", "user": "zed", "pool": "p_other"}]}

    def tearDown(self):
        if hasattr(self, "srv"):
            self.srv.shutdown()
            self.srv.server_close()
            self.tmp.cleanup()

    def route(self, path, q):
        if path == "/api/stats":
            return {"activeGpus": 31, "currentRound": 1283, "totalTokens": 14_500_000_000, "globalStep": 2457, "totalUsers": 351,
                    "matchmaking": {"trainingPools": 14, "poolBreakdown": {"CUDA-bf16-ada": {"training": 6, "clients": 13}}},
                    "datasetStats": {"permutationSize": 5659, "consumedThroughPos": 2430, "permutationProgress": 2447, "currentEpoch": 1}}
        if path == "/api/public_log":
            return {"events": self.events.get(q.get("type"), [])}
        if path == "/api/leaderboard/daily" and str(q.get("days")) == "7":
            return {"participants": 2, "totalTokens": 5000,
                    "leaderboard": [{"username": "me", "tokens": 3000, "submissions": 30}, {"username": "a", "tokens": 2000, "submissions": 20}]}
        if path == "/api/leaderboard/daily":
            d = q.get("date")
            if d and d < self.history_from:            # before the endpoint existed: an empty day
                return {"participants": 0, "leaderboard": []}
            return {"participants": 2, "leaderboard": [{"username": "a", "tokens": 900, "submissions": 9}, {"username": "me", "tokens": 400, "submissions": 4}]}
        if path == "/api/leaderboard":
            return [{"username": "me", "contributions": 93, "totalTokens": 5000}, {"username": "a", "contributions": 7, "totalTokens": 300}]
        if path == "/api/loss_history":
            return {"rounds": [{"round": 10, "ts": 1, "loss": 4.1, "lossMin": 3.0, "lossMax": 5.0}, {"round": 11, "ts": 2, "loss": 3.9, "lossMin": 3.1, "lossMax": 4.6},
                               {"round": 12, "ts": 3, "loss": None}], "pools": []}
        return None

    def test_poll_fills_network_rank_total_and_matches_our_pool(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        dash.observe("task", {"taskId": "t1", "pool": "p_mine", "chunk": 7, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2})
        dash.observe("status", "uploading")
        dash.observe("status", "waiting")
        dash.observe("task_end", {"taskId": "t1", "result": "submitted"})
        dash.poll()
        snap = dash.snapshot()
        self.assertEqual(snap["net"]["gpus"], 31)
        self.assertEqual((snap["epoch"]["done"], snap["epoch"]["assigned"]), (2431, 2447))
        self.assertEqual(snap["rank"]["rank"], 2)
        self.assertEqual(snap["total"], 93)
        self.assertEqual(snap["last"], {"ts": snap["last"]["ts"], "chunk": 7, "k": "ok", "why": None})
        outcomes = [e for e in dash.journal.snapshot() if e["kind"] == "outcome"]
        self.assertEqual([o["pool"] for o in outcomes], ["p_mine"])        # the other pool is not ours
        dash.poll()                                                          # already settled: no second outcome
        self.assertEqual(len([e for e in dash.journal.snapshot() if e["kind"] == "outcome"]), 1)

    def test_signed_out_still_gets_the_goal(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "anonymous")
        dash.poll()
        snap = dash.snapshot()
        self.assertEqual((snap["goal"]["done"], snap["goal"]["reached"]), (14_500_000_000, False))
        self.assertIsNone(snap["board"])

    def test_averages_use_the_time_the_rows_were_fetched(self):
        # rows fetched at 23:59 hold a whole day; shown at 00:00:30 they must not be divided by one hour
        midnight = dt.datetime(2026, 12, 17, tzinfo=dt.timezone.utc).timestamp()
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        dash.daily_rows = [{"username": "me", "tokens": 86_340_000, "steps": 21_079, "submissions": 9}]
        dash.daily_at = midnight - 60
        dash.week_rows = [{"username": "me", "tokens": 604_740_000, "steps": 147_642, "submissions": 60}]
        dash.week_at = midnight - 60
        dash.week_total = 604_740_000
        dash.net = {"tokens": 50_000_000_000}
        with mock.patch.object(cd.time, "time", return_value=midnight + 30):
            snap = dash.snapshot()
        self.assertAlmostEqual(snap["board"]["today"]["rows"][0]["rate"], 1000.0)
        self.assertAlmostEqual(snap["board"]["week"]["rows"][0]["rate"], 1000.0)
        self.assertAlmostEqual(snap["goal"]["perDay"], 86_400_000)

    def test_a_failed_week_request_does_not_stop_the_daily_board(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        real = dash._get

        def get(path, **params):
            if params.get("days") == 7:
                raise TimeoutError("slow")
            return real(path, **params)
        with mock.patch.object(dash, "_get", side_effect=get):
            dash.poll()
        snap = dash.snapshot()
        self.assertEqual([r["name"] for r in snap["board"]["today"]["rows"]], ["a", "me"])
        self.assertIsNone(snap["goal"])

    def test_signing_in_fetches_the_whole_week_at_once(self):
        user = ["anonymous"]
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: user[0])
        dash.poll()                                      # signed out: one row is enough for the total
        user[0] = "me"
        dash.poll()                                      # right after signing in, not 10 minutes later
        week = [q.get("limit") for p, q in self.calls if p == "/api/leaderboard/daily" and q.get("days") == "7"]
        self.assertEqual(week, ["1", "1000"])
        self.assertEqual([r["name"] for r in dash.snapshot()["board"]["week"]["rows"]], ["me", "a"])

    def _uploaded(self, dash):
        dash.observe("task", {"taskId": "t1", "pool": "p_mine", "chunk": 7, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2})
        dash.observe("status", "uploading")
        dash.observe("status", "waiting")
        dash.observe("task_end", {"taskId": "t1", "result": "submitted"})

    def test_outcome_keeps_the_round_and_who_else_delivered(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        self._uploaded(dash)
        dash.poll()
        o = [e for e in dash.journal.snapshot() if e["kind"] == "outcome"][0]
        self.assertEqual((o["round"], o["partners"]), (3, ["thekk"]))

    def test_result_of_an_upload_from_before_a_long_pause_is_still_found(self):
        # 11 Dec: chunk 3,381 uploaded at 05:57, the client was closed from 06:01 to 17:13, and its
        # cross-check was never looked up again because the task was more than 6 h old by then
        t0 = time.time() - 11 * 3600
        self.events["pool_passed"] = [{"ts": int(t0 + 1800), "type": "pool_passed", "pool": "p_mine", "clients": 2, "submitted": 2, "survivors": 2}]
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        dash.journal.add("task", ts=t0, taskId="t1", pool="p_mine", chunk=7, steps=480, round=3, epoch=1, poolSize=2)
        dash.journal.add("status", ts=t0 + 1000, s="uploading")
        dash.journal.add("status", ts=t0 + 1005, s="waiting")
        dash.journal.add("task_end", ts=t0 + 1010, taskId="t1", result="submitted")
        dash.poll()
        self.assertEqual([e["pool"] for e in dash.journal.snapshot() if e["kind"] == "outcome"], ["p_mine"])

    def test_discard_without_a_client_count_uses_our_pool_size(self):
        # the server's pool_discarded event has 'submitted' but no 'clients'
        self.events["pool_passed"] = []
        self.events["pool_discarded"] = [{"ts": int(time.time()), "type": "pool_discarded", "pool": "p_mine", "submitted": 1}]
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        self._uploaded(dash)
        dash.poll()
        self.assertEqual(dash.snapshot()["last"]["why"], "your partner didn't deliver")

    def test_history_is_fetched_in_the_background_and_fills_the_streak(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        with mock.patch.object(cd, "PAST_DAYS_PAUSE_S", 0):
            dash._start_past_days("me")
            self.assertTrue(dash._past_thread.is_alive() or dash._past_thread.ident)   # not run inline
            dash._past_thread.join(30)
        days = {q.get("date") for p, q in self.calls if p == "/api/leaderboard/daily"}
        self.assertEqual(len(days), cd.STREAK_DAYS - 1)                       # every finished day, once
        dash.poll()                                                            # today's count comes from poll()
        self.assertEqual(dash.snapshot()["streak"]["cur"], cd.STREAK_DAYS)

    def test_history_stops_where_the_server_has_none_and_is_not_asked_again(self):
        import datetime as dt
        today = dt.datetime.now(dt.timezone.utc).date()
        self.history_from = (today - dt.timedelta(days=3)).isoformat()
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        with mock.patch.object(cd, "PAST_DAYS_PAUSE_S", 0):
            dash._poll_past_days("me")
            first = [q["date"] for p, q in self.calls if p == "/api/leaderboard/daily"]
            self.assertEqual(len(first), 4)                 # 3 days with data, then the first empty one
            self.calls.clear()
            dash._poll_past_days("me")
            again = [q["date"] for p, q in self.calls if p == "/api/leaderboard/daily"]
        self.assertEqual(again, [(today - dt.timedelta(days=1)).isoformat()])   # only yesterday may still change
        dash.poll()
        s = dash.snapshot()["streak"]
        self.assertEqual((s["cur"], s["best"]), (4, 4))

    def test_pending_refreshes_from_a_short_history_request(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        dash.poll()
        loss_calls = [q for p, q in self.calls if p == "/api/loss_history"]
        self.assertTrue(any(q.get("rounds") == "20000" for q in loss_calls))
        self.assertTrue(any(q.get("rounds") == "6" and q.get("pools") == "600" for q in loss_calls))
        self.assertEqual(dash.pending_body["rounds"][-1]["round"], 12)

    def test_poll_keeps_what_the_other_pages_show(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        dash.poll()
        snap = dash.snapshot()
        self.assertEqual([r["name"] for r in snap["board"]["today"]["rows"]], ["a", "me"])
        self.assertEqual(snap["board"]["all"]["rows"][0], {"r": 1, "name": "me", "tokens": 5000, "n": 93, "me": True, "power": False})
        # the website's Weekly tab: the last 7 days from the same endpoint
        week = dict(snap["board"]["week"]["rows"][0])
        rate = week.pop("rate")
        self.assertEqual(week, {"r": 1, "name": "me", "tokens": 3000, "n": 30, "me": True, "power": False})
        self.assertAlmostEqual(rate, 3000 / cd.period_seconds("week", dash.week_at), places=6)
        self.assertEqual(snap["board"]["week"]["total"]["tokens"], 5000)
        self.assertEqual([r["round"] for r in snap["rounds"]], [10, 11])
        self.assertEqual(snap["net"]["tokens"], 14_500_000_000)
        self.assertEqual(snap["net"]["hardware"][0]["label"], "CUDA, bf16, Ada")

    def test_anonymous_session_asks_only_public_numbers(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "anonymous")
        dash.poll()
        self.assertEqual(sorted({p for p, _ in self.calls}), ["/api/leaderboard/daily", "/api/loss_history", "/api/stats"])
        # only the 7-day total, for the goal date; nothing about today or one's own place
        self.assertEqual([(q.get("days"), q.get("limit")) for p, q in self.calls if p == "/api/leaderboard/daily"], [("7", "1")])
        self.assertIsNone(dash.snapshot()["rank"])

    def test_server_down_leaves_the_last_numbers(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: "http://127.0.0.1:9", user_fn=lambda: "me")
        dash.net = {"gpus": 5, "pools": 1, "round": 1}
        try:
            dash.poll()
        except Exception:
            pass                                    # the run loop catches this; the snapshot must still work
        self.assertEqual(dash.snapshot()["net"]["gpus"], 5)


    def test_the_name_typed_at_login_may_differ_in_case(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "ME")
        dash.journal.add("task", taskId="t1", pool="p_mine", chunk=7)
        dash.poll()
        snap = dash.snapshot()
        self.assertEqual(snap["total"], 93)
        self.assertEqual(snap["streak"]["today"], 4)
        self.assertIsNotNone(snap["rank"])
        self.assertEqual([r["name"] for r in snap["board"]["all"]["rows"] if r["me"]], ["me"])
        out = [e for e in dash.journal.snapshot() if e["kind"] == "outcome"]
        self.assertEqual([e["partners"] for e in out], [["thekk"]])          # not "with me"

    def test_days_saved_without_a_match_are_asked_again(self):
        path = Path(self.tmp.name) / "dash_cache.json"
        path.write_text(json.dumps({"perDay": {"2026-12-01": 0}}), encoding="utf-8")
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "Me")
        dash.poll()
        self.assertNotIn("2026-12-01", dash.cache["perDay"])

    def test_the_cache_follows_the_account(self):
        path = Path(self.tmp.name) / "dash_cache.json"
        path.write_text(json.dumps({"perDay": {"2026-12-01": 6}, "contributions": 90}), encoding="utf-8")
        who = ["me"]
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: who[0])
        dash.poll()
        self.assertEqual(dash.cache["perDay"]["2026-12-01"], 6)              # it had a total: the name matched
        who[0] = "ME"; dash.poll()
        self.assertEqual(dash.cache["perDay"]["2026-12-01"], 6)
        who[0] = "a"; dash.poll()
        self.assertNotIn("2026-12-01", dash.cache["perDay"])
        self.assertEqual(dash.snapshot()["total"], 7)

    def test_past_days_aborts_without_corrupting_cache_on_account_switch(self):
        who = ["me"]
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: who[0])
        real_get = dash._get
        seen_dates = []

        def fake_get(path, **params):
            if path == "/api/leaderboard/daily" and "date" in params:
                seen_dates.append(params["date"])
                resp = real_get(path, **params)
                if len(seen_dates) == 1:
                    # Simulate another account signing in while the first day request was in flight.
                    who[0] = "a"
                    dash._cache_for("a")
                return resp
            return real_get(path, **params)

        with mock.patch.object(cd, "PAST_DAYS_PAUSE_S", 0), \
             mock.patch.object(dash, "_get", side_effect=fake_get):
            dash._poll_past_days("me")

        # Stopped after the first in-flight request and did not write 'me' counts into 'a's cache.
        self.assertEqual(len(seen_dates), 1)
        self.assertEqual(dash.cache.get("account"), "a")
        self.assertNotIn(seen_dates[0], dash.cache.get("perDay") or {})

    def test_past_days_late_start_for_previous_account_does_not_wipe_new_cache(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "a")
        dash.poll()
        self.assertEqual(dash.cache.get("account"), "a")
        self.assertEqual(dash.cache.get("contributions"), 7)
        # Stale history thread started for "me" enters _poll_past_days after "a" is active.
        dash._poll_past_days("me")
        self.assertEqual(dash.cache.get("account"), "a")
        self.assertEqual(dash.cache.get("contributions"), 7)

    def test_failed_polls_back_off_exponentially_up_to_normal_interval_and_reset_on_success(self):
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: "me")
        real_get = dash._get
        fail = [True]
        clock = [10_000.0]
        seen = []

        def flaky_get(path, **params):
            seen.append((path, dict(params)))
            if fail[0] and path in ("/api/loss_history", "/api/leaderboard/daily", "/api/leaderboard"):
                return None
            return real_get(path, **params)

        def calls_for(path, **want):
            return sum(1 for p, kw in seen if p == path and all(kw.get(k) == v for k, v in want.items()))

        with mock.patch.object(cd.time, "time", side_effect=lambda: clock[0]), \
             mock.patch.object(dash, "_get", side_effect=flaky_get):
            # Repeated failures on heavy ALLTIME_EVERY_S (600 s) endpoints back off:
            # 60 s -> 120 s -> 240 s -> 480 s -> 600 s (capped at normal interval).
            dash.poll()
            for expected_wait in (60, 120, 240, 480, 600, 600):
                seen.clear()
                clock[0] += expected_wait - 1
                dash.poll()
                self.assertEqual(calls_for("/api/loss_history", rounds=20000), 0, f"retried rounds early at +{expected_wait - 1}s")
                self.assertEqual(calls_for("/api/leaderboard/daily", days=7), 0, f"retried week early at +{expected_wait - 1}s")
                self.assertEqual(calls_for("/api/leaderboard"), 0, f"retried alltime early at +{expected_wait - 1}s")

                seen.clear()
                clock[0] += 1
                dash.poll()
                self.assertEqual(calls_for("/api/loss_history", rounds=20000), 1, f"missed rounds retry at +{expected_wait}s")
                self.assertEqual(calls_for("/api/leaderboard/daily", days=7), 1, f"missed week retry at +{expected_wait}s")
                self.assertEqual(calls_for("/api/leaderboard"), 1, f"missed alltime retry at +{expected_wait}s")

            # Once the server recovers, the next due retry succeeds and resets backoff.
            fail[0] = False
            clock[0] += cd.ALLTIME_EVERY_S
            dash.poll()
            self.assertEqual(dash._fails, {})
            snap = dash.snapshot()
            self.assertEqual([r["round"] for r in snap["rounds"]], [10, 11])
            self.assertEqual(snap["total"], 93)
            self.assertEqual([r["name"] for r in snap["board"]["today"]["rows"]], ["a", "me"])
            self.assertEqual(snap["board"]["week"]["total"]["tokens"], 5000)

            # A subsequent transient failure (including a read timeout on the heavy rounds endpoint)
            # restarts backoff at POLL_S (60 s), not 600 s.
            def timeout_rounds(path, **params):
                seen.append((path, dict(params)))
                if path == "/api/loss_history" and params.get("rounds") == 20000:
                    raise TimeoutError("server overloaded")
                if path == "/api/leaderboard/daily" and "days" not in params:
                    return None
                return real_get(path, **params)

            with mock.patch.object(dash, "_get", side_effect=timeout_rounds):
                clock[0] += cd.ALLTIME_EVERY_S
                dash.poll()
                self.assertEqual(dash._fails.get("rounds"), 1)
                self.assertEqual(dash._fails.get("daily"), 1)
                seen.clear()
                clock[0] += cd.POLL_S - 1
                dash.poll()
                self.assertEqual(calls_for("/api/loss_history", rounds=20000), 0)
                self.assertEqual(calls_for("/api/leaderboard/daily", limit=1000), 0)
                seen.clear()
                clock[0] += 1
                dash.poll()
                self.assertEqual(calls_for("/api/loss_history", rounds=20000), 1)
                self.assertEqual(calls_for("/api/leaderboard/daily", limit=1000), 1)
                # Second daily failure caps at DAILY_EVERY_S (120 s).
                seen.clear()
                clock[0] += cd.DAILY_EVERY_S - 1
                dash.poll()
                self.assertEqual(calls_for("/api/leaderboard/daily", limit=1000), 0)
                seen.clear()
                clock[0] += 1
                dash.poll()
                self.assertEqual(calls_for("/api/leaderboard/daily", limit=1000), 1)

    def test_account_switch_clears_daily_and_alltime_backoff(self):
        who = ["me"]
        dash = cd.Dash(self.tmp.name, push=lambda *a: None, server_fn=lambda: self.url, user_fn=lambda: who[0])
        real_get = dash._get
        fail = [True]
        clock = [20_000.0]

        def flaky_get(path, **params):
            if fail[0] and path in ("/api/leaderboard/daily", "/api/leaderboard"):
                return None
            return real_get(path, **params)

        with mock.patch.object(cd.time, "time", side_effect=lambda: clock[0]), \
             mock.patch.object(dash, "_get", side_effect=flaky_get):
            dash.poll()
            self.assertEqual(dash._fails.get("daily"), 1)
            self.assertEqual(dash._fails.get("alltime"), 1)

            # Switching account resets personal cooldowns and backoff so the new account loads immediately.
            fail[0] = False
            who[0] = "a"
            clock[0] += 5
            dash.poll()
            self.assertNotIn("daily", dash._fails)
            self.assertNotIn("alltime", dash._fails)
            self.assertEqual(dash.snapshot()["total"], 7)


class BuildRoundsHistoryTests(unittest.TestCase):
    """All-time loss chart keeps the whole history, not just the last 60 rounds."""

    def test_all_rounds_are_kept_and_sorted(self):
        rounds = [{"round": i, "ts": 1000 + i, "loss": 9.0 - i * .05, "lossMin": 1, "lossMax": 9.2}
                  for i in range(85)]
        got = cd.build_rounds({"rounds": list(reversed(rounds))})
        self.assertEqual(len(got), 85)
        self.assertEqual(got[0]["round"], 0)
        self.assertEqual(got[-1]["round"], 84)


class PendingTests(unittest.TestCase):
    """The overview's next-update grid, from /api/loss_history."""

    def body(self):
        rounds = [{"round": 10 + i, "ts": 1000 + i * 100, "loss": 4.0 - i * .1} for i in range(7)]
        pools = []
        for i, r in enumerate(rounds):                 # 2..8 results went into each merge
            pools += [{"round": r["round"], "ts": r["ts"] - 50 + j, "loss": 3.0} for j in range(2 + i)]
        pools += [{"round": 17, "ts": 1700 + j * 10, "loss": 2.5 + j * .1} for j in range(5)]
        return {"rounds": list(reversed(rounds)), "pools": pools}

    def test_results_after_the_last_merge_oldest_first(self):
        p = cd.build_pending(self.body(), [])
        self.assertEqual(p["since"], 1600)
        self.assertEqual(p["n"], 5)
        self.assertEqual([r["ts"] for r in p["results"]], [1700, 1710, 1720, 1730, 1740])
        self.assertEqual(p["mine"], 0)

    def test_usual_is_the_middle_of_the_last_six_merges(self):
        # the last six merges took 3, 4, 5, 6, 7 and 8 results
        self.assertEqual(cd.build_pending(self.body(), [])["usual"], 6)

    def test_ours_match_an_accepted_outcome_by_its_timestamp(self):
        items = [{"kind": "outcome", "ts": 1720.0, "pool": "p1", "passed": True, "submitted": 2, "survivors": 2},
                 {"kind": "outcome", "ts": 1730.0, "pool": "p2", "passed": False},      # discarded: not in the update
                 {"kind": "outcome", "ts": 1550.0, "pool": "p3", "passed": True}]      # went into the last merge
        p = cd.build_pending(self.body(), items)
        self.assertEqual(p["mine"], 1)
        self.assertEqual([r["mine"] for r in p["results"]], [False, False, True, False, False])

    def test_only_the_latest_are_listed_but_all_are_counted(self):
        p = cd.build_pending(self.body(), [], show=3)
        self.assertEqual(p["n"], 5)
        self.assertEqual([r["ts"] for r in p["results"]], [1720, 1730, 1740])

    def test_nothing_usable(self):
        self.assertIsNone(cd.build_pending(None, []))
        self.assertIsNone(cd.build_pending({"rounds": [], "pools": []}, []))
        p = cd.build_pending({"rounds": [{"round": 1, "ts": 5}], "pools": [{"ts": "x"}, 3]}, [])
        self.assertEqual((p["n"], p["results"], p["usual"]), (0, [], None))


class MergedTokensTests(unittest.TestCase):
    """"tokens merged" in the 12-hour numbers: our accepted results, matched to the server's by timestamp."""

    body = {"rounds": [{"round": 1, "ts": 1000}, {"round": 2, "ts": 2000}],
            "pools": [{"ts": 900, "tokens": 100}, {"ts": 1500, "tokens": 300}, {"ts": 1600, "tokens": 50},
                      {"ts": 2500, "tokens": 700}, {"ts": 2600, "tokens": 9}]}

    def ok(self, ts, **kw):
        return {"kind": "outcome", "ts": float(ts), "pool": "p%d" % ts, "passed": True, "submitted": 2, "survivors": 2, **kw}

    def test_merged_and_waiting(self):
        items = [self.ok(1500), self.ok(2500)]
        self.assertEqual(cd.merged_tokens(self.body, items, 0, 3000), {"merged": 300, "waiting": 700})

    def test_only_results_kept_whole_and_inside_the_window(self):
        items = [self.ok(900),                                  # before the window
                 self.ok(1600, survivors=1),                    # only part kept: ours may be out
                 {"kind": "outcome", "ts": 2600.0, "pool": "x", "passed": False},
                 self.ok(2700)]                                 # no server result with that time
        self.assertEqual(cd.merged_tokens(self.body, items, 1000, 3000), {"merged": 0, "waiting": 0})

    def test_none_until_the_server_list_is_in(self):
        self.assertIsNone(cd.merged_tokens(None, [self.ok(1500)], 0, 3000))


class GpuQueryTests(unittest.TestCase):
    """The sidebar's GPU box: memory in use and temperature, from one nvidia-smi query."""
    ONE = "GPU-1b2c3d4e-0000-1111-2222-333344445555, 10035, 11264, 71\n"
    TWO = ("GPU-aaaaaaaa-0000-1111-2222-333344445555, 512, 24576, 40\n"
           "GPU-1b2c3d4e-0000-1111-2222-333344445555, 10035, 11264, 71\n")

    def test_one_gpu(self):
        self.assertEqual(cd.parse_gpu_query(self.ONE), {"used_gb": 9.8, "total_gb": 11.0, "temp_c": 71})

    def test_the_gpu_we_train_on_is_found_by_its_uuid(self):
        # torch gives the uuid without the "GPU-" prefix, and nvidia-smi can list the cards in another order
        r = cd.parse_gpu_query(self.TWO, uuid="1b2c3d4e-0000-1111-2222-333344445555", index=0)
        self.assertEqual(r["temp_c"], 71)

    def test_an_unknown_uuid_among_several_gpus_gives_nothing_rather_than_the_wrong_card(self):
        self.assertIsNone(cd.parse_gpu_query(self.TWO, uuid="ffffffff-0000-1111-2222-333344445555"))

    def test_fields_the_driver_does_not_report(self):
        self.assertEqual(cd.parse_gpu_query("GPU-1, 900, 4096, [N/A]\n"), {"used_gb": 0.9, "total_gb": 4.0})
        self.assertIsNone(cd.parse_gpu_query("GPU-1, [N/A], [N/A], [N/A]\n"))

    def test_no_output(self):
        self.assertIsNone(cd.parse_gpu_query(""))
        self.assertIsNone(cd.parse_gpu_query("NVIDIA-SMI has failed because it couldn't communicate with the driver\n"))

    ROCM = ("GPU[0]          : Management temperature (Sensor edge): 42.0°C\n"
            "GPU[0]          : Management temperature (Sensor junction): 55.0°C\n"
            "GPU[0]          : Management temperature (Sensor mem): 38.0°C\n"
            "GPU[1]          : Management temperature (Sensor edge): 38.0°C\n")

    def test_rocm_edge_temperature_of_one_gpu(self):
        self.assertEqual(cd.parse_rocm_temp(self.ROCM), {"temp_c": 42})
        self.assertEqual(cd.parse_rocm_temp(self.ROCM, index=1), {"temp_c": 38})
        self.assertIsNone(cd.parse_rocm_temp(self.ROCM, index=2))
        self.assertIsNone(cd.parse_rocm_temp(""))

    def test_rocm_without_an_edge_line_takes_the_first_reading(self):
        out = "GPU[0]          : Management temperature (Sensor junction): 55.0°C\n"
        self.assertEqual(cd.parse_rocm_temp(out), {"temp_c": 55})

    def test_rocm_gpu_index_is_not_a_substring_match(self):
        out = ("GPU[1]          : Management temperature (Sensor edge): 50.0°C\n"
               "GPU[10]         : Management temperature (Sensor edge): 70.0°C\n")
        self.assertEqual(cd.parse_rocm_temp(out, index=1), {"temp_c": 50})
        self.assertEqual(cd.parse_rocm_temp(out, index=10), {"temp_c": 70})
        self.assertIsNone(cd.parse_rocm_temp("GPU[10]         : Management temperature (Sensor edge): 70.0°C\n", index=1))

    def test_rocm_older_output_format_and_negative_reading(self):
        old = "GPU[0] : Temperature (Sensor edge) (C): 42.0 c\n"
        self.assertEqual(cd.parse_rocm_temp(old), {"temp_c": 42})
        cold = "GPU[0] : Management temperature (Sensor edge): -5.0°C\n"
        self.assertEqual(cd.parse_rocm_temp(cold), {"temp_c": -5})

    def test_hwmon_edge_preferred_over_other_sensors(self):
        pairs = [("junction", 71_000), ("edge", 62_000), ("mem", 48_000)]
        self.assertEqual(cd.parse_hwmon_temp(pairs), {"temp_c": 62})

    def test_hwmon_without_a_headline_label_takes_the_first_reading(self):
        self.assertEqual(cd.parse_hwmon_temp([("sensor1", 55_500)]), {"temp_c": 56})
        self.assertEqual(cd.parse_hwmon_temp([("Package", 60_000)]), {"temp_c": 60})

    def test_hwmon_no_usable_reading(self):
        self.assertIsNone(cd.parse_hwmon_temp([]))
        self.assertIsNone(cd.parse_hwmon_temp(None))
        self.assertIsNone(cd.parse_hwmon_temp([("edge", "hot"), ("mem", None)]))

    def test_non_numeric_total_tokens_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dash = cd.Dash(tmp, push=lambda *a: None, server_fn=lambda: "http://coord.invalid", user_fn=lambda: "anonymous")
            with mock.patch.object(dash, "_get", side_effect=[{"totalTokens": "<img src=x onerror=1>"}, None, None]):
                dash.poll()
            self.assertIsNone(dash.net["tokens"])
            with mock.patch.object(dash, "_get", side_effect=[{"totalTokens": True}, None, None]):
                dash.poll()
            self.assertIsNone(dash.net["tokens"])
            with mock.patch.object(dash, "_get", side_effect=[{"totalTokens": 123456}, None, None]):
                dash.poll()
            self.assertEqual(dash.net["tokens"], 123456)


if __name__ == "__main__":
    unittest.main()
