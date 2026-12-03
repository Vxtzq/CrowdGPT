"""Engram tail error feedback: what the 10% row cap drops is carried, not lost.

Production logged, on every task, "22,786 rows (10.00% of table, 66.8 MB) cover 24.68% of
update mass [cap 10% cut 75.32%]": the rows are dense (~10 hits per bucket per task), so the
cap cut three quarters of every engram update for good. These tests run a stream of tasks
through the real `_engram_sparse_delta` on a small table (4,096 x 32) whose rows have a fixed
direction plus per-task noise, near-uniform heavy-tailed masses and Poisson hit counts, and
check the contract the base delta already has: delivered + carried = produced.

Which rows go is decided by this task's update alone, as on main, unless the client is alone in
its pool: duo members train the same slice with the same seed, so they must pick the same rows
or the coordinator (which averages a row over the members that sent it) over-applies the rows
only one of them sent. A solo client ranks rows by update + residual. Pools of 3 or more send
as main does (`_engram_ef_mode`): simulated, they over-apply when their members' data differ.

Delivered after T tasks is ``1 - |U - S|_1 / |U|_1`` with U the sum of the updates the tasks
produced and S the sum of the rows the coordinator received (bf16, as decoded).

Needs torch; skipped without it, like tests/test_ng_engram_mass.py.
"""

from __future__ import annotations

import os
import shutil
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import torch
except Exception:  # pragma: no cover - optional stack
    np = torch = None

N, D = 4096, 32
SERVER_ROW_NORM_MAX = 8.0   # server.py HARDEN["ENGRAM_ROW_NORM_MAX"]


def _real_client():
    try:
        from test_ng_codec import _REAL
    except ImportError:
        from tests.test_ng_codec import _REAL
    return _REAL[0] if _REAL else None


class _Stream:
    """A deterministic stream of dense engram updates (no global RNG: runs are comparable)."""

    def __init__(self, seed=0, n=N, d=D, sigma=0.5, alpha=3.0, scale=0.02):
        self.g = torch.Generator().manual_seed(seed)
        self.n, self.d, self.sigma, self.scale = n, d, sigma, scale
        u = torch.randn(n, d, generator=self.g)
        self.u = u / u.norm(dim=1, keepdim=True)
        # Pareto(alpha) row scale: most rows within 2x the median, a heavy tail on top.
        self.a = (1.0 - torch.rand(n, generator=self.g)).pow(-1.0 / alpha)
        self.ref = (torch.randn(n, d, generator=self.g) * 0.05).to(torch.bfloat16)

    def next(self):
        hits = torch.poisson(torch.full((self.n, 1), 10.0), generator=self.g) / 10.0
        noise = torch.randn(self.n, self.d, generator=self.g) * (self.sigma / self.d ** 0.5)
        return self.scale * self.a[:, None] * hits * (self.u + noise)


def _decode(si, sv):
    idx = torch.from_numpy(si.astype(np.int64))
    vals = torch.from_numpy(sv.astype(np.int16)).view(torch.bfloat16).float()
    return idx, vals


@unittest.skipIf(torch is None, "torch is not installed")
class EngramErrorFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = _real_client()

    def setUp(self):
        if self.client is None:
            self.skipTest("torch is not installed")
        self.tmp = Path(tempfile.mkdtemp(prefix="engram-ef-"))
        self.path = self.tmp / "engram_residual.f16"
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for k in ("CROWDGPT_ENGRAM_EF", "CROWDGPT_ENGRAM_EF_DECAY", "CROWDGPT_ENGRAM_DELTA_MAX_FRAC", "CROWDGPT_ENGRAM_DELTA_MASS"):
            self.addCleanup(os.environ.pop, k, None)
            os.environ.pop(k, None)

    # -- helpers -------------------------------------------------------------------------------

    def _residual(self, step, shape=(N, D)):
        # None on a client without engram error feedback (origin/main): the same stream then
        # measures that client instead of stopping at an AttributeError.
        cls = getattr(self.client, "_EngramResidual", None)
        return None if cls is None else cls(self.path, shape, step)

    def _encode(self, table, ref, res, solo=False):
        if res is None:
            return self.client._engram_sparse_delta(table, ref)
        return self.client._engram_sparse_delta(table, ref, residual=res, solo=solo)

    def _carried(self, shape=(N, D)):
        res = self._residual(10 ** 9, shape)
        r = None if res is None else res.read(0, shape[0])
        return torch.zeros(shape) if r is None else torch.from_numpy(r).float()

    def _run(self, tasks, feedback=True, accepted=lambda t: True, stream=None, solo=False):
        """Run ``tasks`` tasks; return (delivered after each task, U, S, largest sent row norm)."""
        st = stream or _Stream()
        U = torch.zeros(N, D); S = torch.zeros(N, D); out = []; top = 0.0
        for t in range(tasks):
            d = st.next()
            res = self._residual(t) if feedback else None
            si, sv = self._encode(st.ref.float() + d, st.ref, res, solo=solo)
            ok = accepted(t)
            if res is not None:
                res.settle(ok)
            U += d
            if ok and len(si):
                idx, vals = _decode(si, sv)
                S[idx] += vals
                top = max(top, float(vals.norm(dim=1).max()))
            out.append(1.0 - float((U - S).abs().sum() / U.abs().sum()))
        return out, U, S, top

    # -- the stream ----------------------------------------------------------------------------

    def test_a_solo_client_delivers_the_mass_the_cap_drops(self):
        got, U, S, _ = self._run(20, solo=True)
        msg = f"delivered after 1/5/20 tasks: {got[0]:.3f} / {got[4]:.3f} / {got[19]:.3f}"
        # Task 1 has nothing carried: it covers what the cap covers, as before.
        self.assertLess(got[0], 0.35, msg)
        # Then the dropped rows come through, and nothing stays behind for good.
        self.assertGreater(got[4], got[0] + 0.10, msg)
        self.assertGreater(got[19], 0.70, msg)
        self.assertTrue(all(b >= a - 1e-3 for a, b in zip(got, got[1:])), msg)
        lost = float((U - S - self._carried()).abs().sum() / U.abs().sum())
        self.assertLess(lost, 0.01, f"{msg}; lost for good {lost:.4f}")

    def test_in_a_pool_nothing_is_lost_without_decay(self):
        # The bookkeeping: with CROWDGPT_ENGRAM_EF_DECAY=1 what is not delivered is all carried.
        os.environ["CROWDGPT_ENGRAM_EF_DECAY"] = "1"
        got, U, S, _ = self._run(20)
        msg = f"delivered after 1/5/20 tasks: {got[0]:.3f} / {got[4]:.3f} / {got[19]:.3f}"
        self.assertLess(got[0], 0.35, msg)
        self.assertGreater(got[19], got[0] + 0.10, msg)
        lost = float((U - S - self._carried()).abs().sum() / U.abs().sum())
        self.assertLess(lost, 0.01, f"{msg}; lost for good {lost:.4f}")

    def test_in_a_pool_the_carried_rows_stay_bounded(self):
        # Rows ranked by this task's update only: a row that rarely ranks high never gets its
        # residual out, so without decay it piles up; 0.9 per task caps it at 9 tasks' worth.
        st = _Stream(); own = torch.zeros(N)                         # each row's largest update
        for _ in range(20): own = torch.maximum(own, st.next().norm(dim=1))
        os.environ["CROWDGPT_ENGRAM_EF_DECAY"] = "1"
        self._run(20)
        piled = float((self._carried().norm(dim=1) / own).max())
        self.path.unlink()
        os.environ.pop("CROWDGPT_ENGRAM_EF_DECAY")
        got, U, S, _ = self._run(20)
        bounded = float((self._carried().norm(dim=1) / own).max())
        self.assertGreater(piled, 12, piled)                        # ~20 tasks' worth, never sent
        self.assertLess(bounded, 9, bounded)                        # 0.9 + 0.81 + ... < 9
        msg = f"delivered after 1/5/20 tasks: {got[0]:.3f} / {got[4]:.3f} / {got[19]:.3f}"
        self.assertGreater(got[19], got[0] + 0.10, msg)             # still well above main

    def test_only_a_shared_pool_decays_the_residual(self):
        decay = self.client._engram_ef_decay
        self.assertEqual(decay(solo=True), 1.0)
        self.assertEqual(decay(), 0.9)
        for raw, want in (("0.5", 0.5), ("2", 1.0), ("-1", 0.0), ("x", 0.9)):
            os.environ["CROWDGPT_ENGRAM_EF_DECAY"] = raw
            self.assertEqual(decay(), want, raw)
            self.assertEqual(decay(solo=True), 1.0, raw)

    def test_in_a_pool_the_rows_are_the_ones_main_picks(self):
        st = _Stream(seed=11)
        self._run(3, stream=_Stream(seed=12))                            # some residual to carry
        res = self._residual(3)
        table = st.ref.float() + st.next()
        si, _ = self._encode(table, st.ref, res)
        if res is not None:
            res.settle(True)
        plain, _ = self.client._engram_sparse_delta(table, st.ref)
        self.assertEqual(si.tolist(), plain.tolist())

    def test_duo_members_with_the_same_update_send_the_same_rows(self):
        # Same slice, same seed: equal updates. Different partners before: different residuals.
        st = _Stream(seed=13)
        member = {}
        for name, seed in (("a", 21), ("b", 22)):
            self.path = self.tmp / f"{name}.f16"
            self._run(4, stream=_Stream(seed=seed))                      # each its own history
            member[name] = self.path
        d = st.next(); sent = {}
        for name in ("a", "b"):
            for solo in (False, True):
                self.path = member[name]
                res = self._residual(4)
                self.assertIsNotNone(res, "client has no engram error feedback")
                si, sv = self._encode(st.ref.float() + d, st.ref, res, solo=solo)
                res.settle(False)                                        # keep the history for the other call
                sent[name, solo] = (si.tolist(), sv)
        self.assertEqual(sent["a", False][0], sent["b", False][0])
        # Each sends its own carried mass with them, so the values differ.
        self.assertFalse(np.array_equal(sent["a", False][1], sent["b", False][1]))
        # Ranked by update + residual they would pick different rows: what the coordinator over-applies.
        self.assertNotEqual(sent["a", True][0], sent["b", True][0])

    def test_pool_size_from_the_task(self):
        solo = self.client._engram_pool_is_solo
        self.assertTrue(solo({"crossCheck": {"cohortSize": 1}}))
        self.assertTrue(solo({"shardConfig": {"total": 1}}))
        self.assertFalse(solo({"crossCheck": {"cohortSize": 2}, "shardConfig": {"total": 1}}))
        for md in ({}, None, {"crossCheck": None}, {"crossCheck": {"cohortSize": "x"}}, {"crossCheck": {"cohortSize": 0}}):
            self.assertFalse(solo(md), md)

    def test_only_solo_pools_and_duos_carry_a_residual(self):
        if not hasattr(self.client, "_engram_ef_mode"):
            self.fail("client has no _engram_ef_mode")
        mode = self.client._engram_ef_mode
        pool = lambda n, **cc: {"crossCheck": {"enabled": True, "cohortSize": n, **cc}}
        self.assertEqual(mode(pool(1), True), ("solo", None))
        self.assertEqual(mode(pool(1), False), ("solo", None))         # nobody to agree with
        self.assertEqual(mode({"shardConfig": {"total": 1}}, False), ("solo", None))
        self.assertEqual(mode(pool(2), True), ("shared", None))
        for md, cohort, why in ((pool(2), False, "pool of 2 is not training one shared slice"),
                                (pool(3), True, "pool of 3 (only solo pools and duos carry a residual)"),
                                (pool(16), True, "pool of 16 (only solo pools and duos carry a residual)"),
                                ({}, True, "the task states no pool size"),
                                (None, True, "the task states no pool size")):
            self.assertEqual(mode(md, cohort), ("skip", why), md)

    def test_the_coordinator_or_the_volunteer_can_switch_it_off(self):
        if not hasattr(self.client, "_engram_ef_mode"):
            self.fail("client has no _engram_ef_mode")
        mode = self.client._engram_ef_mode
        off = {"crossCheck": {"cohortSize": 1, "engramErrorFeedback": False}}
        self.assertEqual(mode(off, True)[0], "off")
        self.assertIn("coordinator", mode(off, True)[1])
        self.assertEqual(mode({"crossCheck": {"cohortSize": 1, "engramErrorFeedback": True}}, True)[0], "solo")
        os.environ["CROWDGPT_ENGRAM_EF"] = "0"
        self.assertEqual(mode({"crossCheck": {"cohortSize": 1}}, True), ("off", None))
        del os.environ["CROWDGPT_ENGRAM_EF"]
        res = self.client._engram_ef_open((N, D), 0, path=self.path)
        st = _Stream(seed=8)
        self._encode(st.ref.float() + st.next(), st.ref, res); res.settle(True)
        self.assertTrue(self.path.exists())
        self.client._engram_ef_drop(self.path)
        self.assertFalse(self.path.exists())

    def test_the_training_loop_follows_the_mode(self):
        import inspect
        src = inspect.getsource(self.client.run_single_round_wrapper)
        self.assertIn("ef_mode, ef_why = _engram_ef_mode(md, cohort_mode)", src)
        self.assertIn('if ef_mode == "off": _engram_ef_drop()', src)
        self.assertIn('elif ef_mode != "skip": eng_ef = _engram_ef_open(', src)
        self.assertIn('residual=eng_ef, solo=ef_mode == "solo")', src)

    def test_without_feedback_the_cap_loses_the_same_share_every_task(self):
        got, U, S, _ = self._run(20, feedback=False)
        msg = f"delivered after 1/5/20 tasks: {got[0]:.3f} / {got[4]:.3f} / {got[19]:.3f}"
        self.assertLess(got[0], 0.35, msg)
        for t in (4, 19):
            self.assertAlmostEqual(got[t], got[0], delta=0.03, msg=msg)
        self.assertFalse(self.path.exists())

    def test_the_residual_is_exactly_what_was_not_sent(self):
        st = _Stream(seed=1)
        d = st.next()
        res = self._residual(0)
        self.assertIsNotNone(res, "client has no engram error feedback")
        si, sv = self._encode(st.ref.float() + d, st.ref, res)
        res.settle(True)
        idx, vals = _decode(si, sv)
        want = d.clone(); want[idx] -= vals
        # fp16 storage: relative error ~5e-4 of each value, nothing systematic.
        self.assertTrue(torch.allclose(self._carried(), want, rtol=2e-3, atol=1e-6))

    def test_residual_survives_a_restart(self):
        st = _Stream(seed=2)
        res = self._residual(5)
        self.assertIsNotNone(res, "client has no engram error feedback")
        si, sv = self._encode(st.ref.float() + st.next(), st.ref, res)
        res.settle(True)
        before = self._carried()
        self.assertGreater(float(before.abs().sum()), 0.0)
        # A restart (or an auto-update) is a new object over the same file.
        del res
        again = self._residual(6)
        self.assertTrue(again.loaded)
        self.assertTrue(torch.equal(torch.from_numpy(again.read(0, N)).float(), before))
        # The next task, with no new update at all, sends the rows that were held back (solo).
        si2, sv2 = self._encode(st.ref.float(), st.ref, again, solo=True)
        again.settle(True)
        self.assertGreater(len(si2), 0)
        self.assertFalse(set(si.tolist()) & set(si2.tolist()))

    def test_no_sent_row_exceeds_the_server_cap_and_the_excess_is_kept(self):
        st = _Stream(seed=3)
        big = torch.zeros(N, D); big[[7, 99]] = 50.0 / D ** 0.5        # rows of L2 norm 50
        sent = torch.zeros(N, D); top = 0.0
        for t in range(10):
            d = big if t == 0 else torch.zeros(N, D)
            res = self._residual(t)
            self.assertIsNotNone(res, "client has no engram error feedback")
            si, sv = self._encode(st.ref.float() + d, st.ref, res, solo=True)
            res.settle(True)
            if len(si):
                idx, vals = _decode(si, sv)
                sent[idx] += vals
                top = max(top, float(vals.norm(dim=1).max()))
        self.assertLessEqual(top, SERVER_ROW_NORM_MAX)
        # 50 / (8 * 0.98) -> 7 tasks to drain; after 10 the rows arrived whole.
        self.assertTrue(torch.allclose(sent[[7, 99]], big[[7, 99]], rtol=1e-2))
        self.assertLess(float(self._carried().abs().max()), 1e-3)

    def test_no_sent_row_exceeds_the_server_cap_on_the_stream(self):
        for solo in (False, True):
            self.path = self.tmp / f"cap-{solo}.f16"
            _, _, _, top = self._run(10, stream=_Stream(scale=0.5), solo=solo)   # rows of norm ~0.5..20
            self.assertLessEqual(top, SERVER_ROW_NORM_MAX, f"solo={solo}")

    # -- commit only after the coordinator accepted ----------------------------------------------

    def test_a_failed_upload_does_not_lose_the_carried_mass(self):
        st = _Stream(seed=4)
        res = self._residual(0)
        self.assertIsNotNone(res, "client has no engram error feedback")
        self._encode(st.ref.float() + st.next(), st.ref, res)
        res.settle(True)
        committed = self.path.read_bytes()
        # Task 2 is encoded, then its upload is refused: the residual must be the one from task 1.
        res = self._residual(1)
        si, _ = self._encode(st.ref.float() + st.next(), st.ref, res)
        self.assertGreater(len(si), 0)
        self.assertTrue(res.pending.exists())
        res.settle(False)
        self.assertEqual(self.path.read_bytes(), committed)
        self.assertFalse(res.pending.exists())

    def test_failed_uploads_in_a_stream_lose_only_their_own_update(self):
        os.environ["CROWDGPT_ENGRAM_EF_DECAY"] = "1"   # exact bookkeeping; decay is tested above
        fail = {3, 8, 9, 14}
        got, U, S, _ = self._run(20, accepted=lambda t: t not in fail)
        # What is neither delivered nor carried is exactly the update of the failed tasks.
        st = _Stream(); dropped = torch.zeros(N, D)
        for t in range(20):
            d = st.next()
            if t in fail:
                dropped += d
        resid = U - S - self._carried() - dropped
        self.assertLess(float(resid.abs().sum() / U.abs().sum()), 0.01)

    def test_the_uploader_commits_only_on_acceptance(self):
        st = _Stream(seed=5)
        for accepted in (False, True):
            res = self._residual(0)
            self.assertIsNotNone(res, "client has no engram error feedback")
            self._encode(st.ref.float() + st.next(), st.ref, res)
            delta = self.tmp / "delta.gz"; delta.write_bytes(b"x")
            with mock.patch.object(self.client, "_upload_delta_file", return_value=accepted):
                self.client._submit_delta_background("http://srv", {}, str(delta), 1, {"taskId": "t"},
                                                     lambda *a, **k: None, threading.Event(),
                                                     after=res.settle)
                self.client._join_upload()
            self.assertEqual(self.path.exists(), accepted)
            self.assertFalse(res.pending.exists())

    def test_a_delta_discarded_before_the_upload_drops_the_pending_residual(self):
        st = _Stream(seed=6)
        res = self._residual(0)
        self.assertIsNotNone(res, "client has no engram error feedback")
        self._encode(st.ref.float() + st.next(), st.ref, res)
        delta = self.tmp / "delta.gz"; delta.write_bytes(b"x")
        hb = mock.Mock(rejected="refused"); hb.commit.return_value = False
        self.assertFalse(self.client._submit_delta_background("http://srv", {}, str(delta), 1, {"taskId": "t"},
                                                              lambda *a, **k: None, threading.Event(),
                                                              hb=hb, after=res.settle))
        self.assertFalse(self.path.exists())
        self.assertFalse(res.pending.exists())

    # -- layout, switches, failures --------------------------------------------------------------

    def test_a_residual_for_another_layout_or_a_later_step_is_discarded(self):
        st = _Stream(seed=7)
        res = self._residual(10)
        self.assertIsNotNone(res, "client has no engram error feedback")
        self._encode(st.ref.float() + st.next(), st.ref, res)
        res.settle(True)
        self.assertTrue(self._residual(11).loaded)
        self.assertFalse(self._residual(11, shape=(N + 1, D)).loaded)      # table grew
        self.assertFalse(self.path.exists())
        res = self._residual(10); self._encode(st.ref.float() + st.next(), st.ref, res); res.settle(True)
        self.assertFalse(self._residual(3).loaded)                         # new run / rollback
        self.path.write_bytes(b"CGER" + struct.pack("<I", 99) + bytes(56))  # unknown version
        self.assertFalse(self._residual(4).loaded)
        self.path.write_bytes(b"\0" * 10)                                  # garbage
        self.assertFalse(self._residual(4).loaded)

    def test_switch_off_deletes_the_residual(self):
        if not hasattr(self.client, "_engram_ef_open"):
            self.fail("client has no engram error feedback")
        res = self.client._engram_ef_open((N, D), 0, path=self.path)
        self.assertIsNotNone(res)
        st = _Stream(seed=8)
        self._encode(st.ref.float() + st.next(), st.ref, res); res.settle(True)
        self.assertTrue(self.path.exists())
        os.environ["CROWDGPT_ENGRAM_EF"] = "0"
        self.assertIsNone(self.client._engram_ef_open((N, D), 1, path=self.path))
        self.assertFalse(self.path.exists())

    def test_a_nearly_full_disk_turns_feedback_off_for_the_task(self):
        if not hasattr(self.client, "_engram_ef_open"):
            self.fail("client has no engram error feedback")
        usage = shutil.disk_usage(self.tmp)
        with mock.patch.object(self.client.shutil, "disk_usage", return_value=usage._replace(free=10 * 2 ** 20)):
            self.assertIsNone(self.client._engram_ef_open((N, D), 0, path=self.path))
        with mock.patch.object(self.client.shutil, "disk_usage", return_value=usage._replace(free=100 * 2 ** 30)):
            self.assertIsNotNone(self.client._engram_ef_open((N, D), 0, path=self.path))

    def test_non_finite_values_never_reach_the_residual(self):
        res = self._residual(0, shape=(4, 3))
        self.assertIsNotNone(res, "client has no engram error feedback")
        res.write(np.array([[np.nan, np.inf, -np.inf], [1e6, -1e6, 0.5], [0, 0, 0], [1, 2, 3]], np.float32))
        res.finish(); res.settle(True)
        got = self._residual(1, shape=(4, 3)).read(0, 4)
        self.assertTrue(np.isfinite(got).all())
        self.assertEqual(got[0].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(got[1].tolist(), [65504.0, -65504.0, 0.5])

    def test_a_full_disk_falls_back_to_the_plain_rows_and_keeps_the_old_residual(self):
        st = _Stream(seed=9)
        res = self._residual(0)
        self.assertIsNotNone(res, "client has no engram error feedback")
        self._encode(st.ref.float() + st.next(), st.ref, res); res.settle(True)
        committed = self.path.read_bytes()
        d = st.next(); res = self._residual(1)
        with mock.patch.object(type(res), "write", side_effect=OSError(28, "No space left on device")):
            si, sv = self._encode(st.ref.float() + d, st.ref, res)
        res.settle(True)
        self.assertEqual(self.path.read_bytes(), committed)
        self.assertFalse(res.pending.exists())
        idx, vals = _decode(si, sv)
        self.assertTrue(torch.allclose(vals, d[idx], rtol=1e-2, atol=1e-6))   # this task's rows, as before


if __name__ == "__main__":
    unittest.main()
