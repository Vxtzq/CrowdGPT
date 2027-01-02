"""Solo-task SparseLoCo error feedback: carry across solo tasks, pause on paired checks, decay across step gaps."""
import gzip
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as missing:
    raise unittest.SkipTest(str(missing))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _tiny_model(scale=1.0):
    model = torch.nn.Module()
    # Small uniform-ish ramp plus one large spike so top-1/16 drops the smaller coordinates.
    w = torch.full((8192,), 0.01 * scale, dtype=torch.float32)
    w[:256] = 1.0 * scale
    w[4096:4352] = 1.0 * scale
    model.register_parameter("matrix", torch.nn.Parameter(w))
    model.register_parameter("gate", torch.nn.Parameter(torch.tensor(0.25 * scale)))
    return model


def _read_block(path):
    with gzip.open(path, "rb") as f:
        hdr_len = struct.unpack("<I", f.read(4))[0]
        meta = json.loads(f.read(hdr_len))
        block = f.read()
    return meta, block


class TestSoloErrorFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from support.real_client import _REAL
        if _REAL is None:
            raise unittest.SkipTest("real client stack (torch/numpy/requests) not available")
        cls.client = _REAL[0]
        cls.delta_codec = cls.client.delta_codec
        cls.delta_encode = cls.client.delta_encode
        cls.sparse_delta = cls.client.sparse_delta
        from crowdgpt.client.transfer import sparse, spk2, spk3
        cls.sparse = sparse
        cls.spk2 = spk2
        cls.spk3 = spk3

    def _fresh_sparse_dict(self):
        return {"feedback": None, "cfg": None, "key": ("unset",), "residual": None, "ef_meta": None}

    def test_solo_carries_residual_and_paired_spot_check_pauses_cleanly(self):
        model_t1 = _tiny_model(1.0)
        model_t2 = _tiny_model(1.0)
        ref = torch.zeros(8193, dtype=torch.bfloat16)
        digest = hashlib.sha256(struct.pack("<II", 8192, 1)).hexdigest()

        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
                self.spk3, MODEL=8193, COMPACT=8192, CONTROLS=1, SPAN_BYTES=8, PREFIX=20, LAYOUT=digest), \
                patch.object(self.delta_encode.storage, "_state_dir", return_value=tmp), \
                patch.object(self.delta_codec, "SPARSE_CONTAINER", "sk2"), \
                patch.object(self.sparse_delta, "_has_ram_for_residual", return_value=True), \
                patch.dict(os.environ, CROWDGPT_DELTA_CODEC="", CROWDGPT_SOLO_ERROR_FEEDBACK="1",
                           CROWDGPT_EF_DECAY="0.90", CROWDGPT_EF_MAX_STEP_GAP="16"), \
                patch.dict(self.sparse_delta._SPARSE, self._fresh_sparse_dict(), clear=True), \
                patch.dict(self.delta_codec._SERVER_CODEC, codec="sparse", frac=0.0625):
            # Reference clean paired encoding (zero residual).
            clean_path, _, _ = self.delta_encode.encode(
                model_t1, ref, None, {}, {"controlCodec": self.spk3.TAG}, lambda *_: None)
            _, clean_block = _read_block(clean_path)

            # Task 1 (solo, step 10): allocates compact SPK3 residual and populates dropped mass.
            p1, _, m1 = self.delta_encode.encode(
                model_t1, ref, None, {}, {"controlCodec": self.spk3.TAG}, lambda *_: None,
                error_feedback_ctx={"is_solo": True, "global_step": 10, "model_version": "v1.7"})
            self.assertTrue(m1["errorFeedbackUsed"])
            resid = self.sparse_delta._SPARSE["residual"]
            self.assertIsNotNone(resid)
            self.assertEqual(resid.size, self.spk3.COMPACT)
            self.assertGreater(float(np.abs(resid).sum()), 0.0)
            resid_after_t1 = resid.copy()

            # Task 2 (paired spot-check, step 11): pauses residual untouched and matches clean peer byte-for-byte.
            p2, _, m2 = self.delta_encode.encode(
                model_t1, ref, None, {}, {"controlCodec": self.spk3.TAG}, lambda *_: None,
                error_feedback_ctx={"is_solo": False, "global_step": 11, "model_version": "v1.7"})
            _, b2 = _read_block(p2)
            self.assertFalse(m2["errorFeedbackUsed"])
            self.assertEqual(b2, clean_block)
            np.testing.assert_array_equal(self.sparse_delta._SPARSE["residual"], resid_after_t1)
            self.assertEqual(self.sparse_delta._SPARSE["ef_meta"]["last_step"], 10)

            # Task 3 (solo, step 11 — back-to-back with step 10): uses carried residual without extra decay.
            # Set the previously-spiked coordinates to zero so the carried small coordinates win top-k!
            quiet_model = torch.nn.Module()
            quiet_w = torch.zeros(8192, dtype=torch.float32)
            quiet_model.register_parameter("matrix", torch.nn.Parameter(quiet_w))
            quiet_model.register_parameter("gate", torch.nn.Parameter(torch.tensor(0.0)))
            p3, _, m3 = self.delta_encode.encode(
                quiet_model, ref, None, {}, {"controlCodec": self.spk3.TAG}, lambda *_: None,
                error_feedback_ctx={"is_solo": True, "global_step": 11, "model_version": "v1.7"})
            _, b3 = _read_block(p3)
            self.assertTrue(m3["errorFeedbackUsed"])
            # Because residual carried the dropped 0.01 mass from task 1, even a zero delta on task 3 transmits it!
            ix3, vals3 = self.spk2.decode_spk2(b3[self.spk3.PREFIX:], self.spk3.COMPACT)
            self.assertGreater(float(vals3.abs().sum()), 0.0)
            self.assertEqual(self.sparse_delta._SPARSE["ef_meta"]["last_step"], 11)
            self.assertEqual(self.sparse_delta._SPARSE["ef_meta"]["tasks"], 2)

            # Suppress unused variable warning.
            self.assertIsNotNone(p1)
            self.assertIsNotNone(model_t2)

    def test_step_gap_decay_staleness_reset_rollback_and_layout_switch(self):
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        with patch.object(self.sparse_delta, "_has_ram_for_residual", return_value=True), \
                patch.dict(os.environ, CROWDGPT_SOLO_ERROR_FEEDBACK="1",
                           CROWDGPT_EF_DECAY="0.50", CROWDGPT_EF_MAX_STEP_GAP="8"), \
                patch.dict(self.sparse_delta._SPARSE, self._fresh_sparse_dict(), clear=True):
            # Fresh solo at step 100.
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=100, model_version="v1.7")
            self.assertTrue(info["active"])
            self.assertEqual(info["status"], "fresh")
            buf[:] = 4.0
            self.sparse_delta._commit_solo_feedback(layout=info["layout"], global_step=100, prev_tasks=0)

            # Gap = 1 (step 101): extra_gap = 0 -> no decay (scale=1.0).
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=101, model_version="v1.7")
            self.assertEqual(info["status"], "carried")
            self.assertAlmostEqual(info["scale"], 1.0)
            np.testing.assert_allclose(buf.astype(np.float32), 4.0, rtol=1e-2)
            self.sparse_delta._commit_solo_feedback(layout=info["layout"], global_step=101, prev_tasks=1)

            # Gap = 3 (step 104): extra_gap = 2 -> decay by 0.5^2 = 0.25 (4.0 -> 1.0).
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=104, model_version="v1.7")
            self.assertEqual(info["status"], "decayed")
            self.assertAlmostEqual(info["scale"], 0.25)
            np.testing.assert_allclose(buf.astype(np.float32), 1.0, rtol=1e-2)
            self.sparse_delta._commit_solo_feedback(layout=info["layout"], global_step=104, prev_tasks=2)

            # Gap > max_step_gap (step 120, gap=16 > 8): stale reset to zero!
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=120, model_version="v1.7")
            self.assertEqual(info["status"], "reset_stale")
            np.testing.assert_array_equal(buf, np.zeros(16, dtype=np.float16))
            buf[:] = 2.0
            self.sparse_delta._commit_solo_feedback(layout=info["layout"], global_step=120, prev_tasks=0)

            # Negative step gap (server rollback to step 50): reset to zero!
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=50, model_version="v1.7")
            self.assertEqual(info["status"], "reset_rollback")
            np.testing.assert_array_equal(buf, np.zeros(16, dtype=np.float16))
            buf[:] = 3.0
            self.sparse_delta._commit_solo_feedback(layout=info["layout"], global_step=50, prev_tasks=0)

            # Layout switch (spk2 -> spk3 with different compact size): resets cleanly!
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk3", total=12, frac=0.0625, cfg=cfg,
                global_step=51, model_version="v1.7")
            self.assertEqual(buf.size, 12)
            np.testing.assert_array_equal(buf, np.zeros(12, dtype=np.float16))
            self.sparse_delta._commit_solo_feedback(layout=info["layout"], global_step=51, prev_tasks=0)

            # Paired task after buffer expired frees the stale residual immediately.
            buf_p, info_p = self.sparse_delta._prepare_solo_feedback(
                is_solo=False, container="spk3", total=12, frac=0.0625, cfg=cfg,
                global_step=80, model_version="v1.7")
            self.assertIsNone(buf_p)
            self.assertEqual(info_p["status"], "paused_expired")
            self.assertIsNone(self.sparse_delta._SPARSE["residual"])

    def test_low_ram_guard_and_env_opt_out(self):
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        logs = []
        with patch.object(self.sparse_delta, "_available_ram_bytes", return_value=2 * 1024 ** 3), \
                patch.dict(os.environ, CROWDGPT_SOLO_ERROR_FEEDBACK="1", CROWDGPT_EF_MIN_AVAIL_GB="3.0"), \
                patch.dict(self.sparse_delta._SPARSE, self._fresh_sparse_dict(), clear=True):
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=661_049_233, frac=0.0625, cfg=cfg,
                global_step=10, model_version="v1.7", emit=lambda *a: logs.append(a))
            self.assertIsNone(buf)
            self.assertFalse(info["active"])
            self.assertEqual(info["status"], "low_ram")
            self.assertIsNone(self.sparse_delta._SPARSE["residual"])
            self.assertTrue(any("low RAM" in str(x) for x in logs))

        # Unknown RAM (e.g. psutil unavailable) fails closed so we never allocate blindly.
        with patch.object(self.sparse_delta, "_available_ram_bytes", return_value=None), \
                patch.dict(os.environ, CROWDGPT_SOLO_ERROR_FEEDBACK="1", CROWDGPT_EF_MIN_AVAIL_GB="3.0"), \
                patch.dict(self.sparse_delta._SPARSE, self._fresh_sparse_dict(), clear=True):
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=661_049_233, frac=0.0625, cfg=cfg,
                global_step=10, model_version="v1.7")
            self.assertIsNone(buf)
            self.assertEqual(info["status"], "low_ram")

        with patch.object(self.sparse_delta, "_has_ram_for_residual", return_value=True), \
                patch.dict(os.environ, CROWDGPT_SOLO_ERROR_FEEDBACK="0"), \
                patch.dict(self.sparse_delta._SPARSE, self._fresh_sparse_dict(), clear=True):
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=10, model_version="v1.7")
            self.assertIsNone(buf)
            self.assertEqual(info["status"], "disabled")

    def test_short_solo_task_pauses_residual_and_defaults_match_online_cadence(self):
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        with patch.dict(os.environ, {}, clear=False):
            for k in ("CROWDGPT_EF_DECAY", "CROWDGPT_EF_MAX_STEP_GAP", "CROWDGPT_EF_MIN_SCALE_RATIO"):
                os.environ.pop(k, None)
            defaults = self.sparse_delta._solo_ef_config()
            self.assertAlmostEqual(defaults["decay"], 0.985)
            self.assertEqual(defaults["max_step_gap"], 64)
            self.assertAlmostEqual(defaults["min_scale_ratio"], 0.65)

        s_full = self.sparse_delta._effective_step_scale(100, warmup_steps=10, target_lr=4e-4)
        s_short = self.sparse_delta._effective_step_scale(2, warmup_steps=10, target_lr=4e-4)
        self.assertLess(s_short / s_full, 0.05)

        with patch.object(self.sparse_delta, "_has_ram_for_residual", return_value=True), \
                patch.dict(os.environ, CROWDGPT_SOLO_ERROR_FEEDBACK="1",
                           CROWDGPT_EF_DECAY="0.985", CROWDGPT_EF_MAX_STEP_GAP="64",
                           CROWDGPT_EF_MIN_SCALE_RATIO="0.65"), \
                patch.dict(self.sparse_delta._SPARSE, self._fresh_sparse_dict(), clear=True):
            # Full 100-step solo task at global_step 100 populates the residual.
            buf, info = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=100, model_version="v1.7", task_scale=s_full)
            self.assertTrue(info["active"])
            buf[:] = 5.0
            self.sparse_delta._commit_solo_feedback(
                layout=info["layout"], global_step=100, prev_tasks=0, resid_scale=info["resid_scale"])

            # Short 2-step solo task at global_step 110 pauses EF untouched so norm_envelope stays safe.
            buf_s, info_s = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=110, model_version="v1.7", task_scale=s_short)
            self.assertIsNone(buf_s)
            self.assertFalse(info_s["active"])
            self.assertEqual(info_s["status"], "paused_short")
            np.testing.assert_allclose(self.sparse_delta._SPARSE["residual"].astype(np.float32), 5.0, rtol=1e-2)
            self.assertEqual(self.sparse_delta._SPARSE["ef_meta"]["last_step"], 100)

            # Next full 100-step solo task at global_step 125 (gap=25 <= 64) resumes with decayed residual!
            buf_n, info_n = self.sparse_delta._prepare_solo_feedback(
                is_solo=True, container="spk2", total=16, frac=0.0625, cfg=cfg,
                global_step=125, model_version="v1.7", task_scale=s_full)
            self.assertIsNotNone(buf_n)
            self.assertTrue(info_n["active"])
            self.assertEqual(info_n["status"], "decayed")
            self.assertAlmostEqual(info_n["scale"], 0.985 ** 24, places=5)
            np.testing.assert_allclose(buf_n.astype(np.float32), 5.0 * (0.985 ** 24), rtol=2e-2)

    def test_sk1_error_feedback_scale_and_spk2_fp16_finite_guard(self):
        fb = self.sparse.ErrorFeedback()
        fb.keep("w", torch.tensor([2.0, float("nan"), float("inf")]))
        self.assertTrue(bool(torch.isfinite(fb.residual["w"]).all()))
        fb.scale(0.5)
        self.assertAlmostEqual(float(fb.residual["w"][0].item()), 1.0, places=2)

        # SPK2Writer clamps fp16 residual safely against overflow / NaN.
        resid = np.zeros(4096, dtype=np.float16)
        w = self.spk2.SPK2Writer(4096, 0.0625, residual=resid)
        chunk = np.full(4096, 100_000.0, dtype=np.float32)
        chunk[1000] = float("nan")
        w.feed(chunk)
        w.finish()
        self.assertTrue(bool(np.isfinite(resid).all()))

    def test_rounds_passes_solo_error_feedback_ctx_without_unconditional_reset(self):
        rounds_py = Path(__file__).resolve().parents[3] / "crowdgpt" / "client" / "training" / "rounds.py"
        src = rounds_py.read_text(encoding="utf-8")
        # Must not reset unconditionally at task start (before weight fetch).
        pre_weights = src[:src.index("fetch_weights_from_hf")]
        self.assertNotIn("sparse_delta._sparse_reset_feedback()", pre_weights)
        # Must free residual on OOM placement step-down and when training stops.
        step_down = src[src.index("def _on_step_down("):src.index("ladder = degrade_ladder")]
        self.assertIn("sparse_delta._sparse_reset_feedback()", step_down)
        finally_blk = src[src.index("finally:"):]
        self.assertIn("if se.is_set():\n            sparse_delta._sparse_reset_feedback()", finally_blk)
        self.assertIn("error_feedback_ctx=", src)
        self.assertIn('"opt_steps": int(nfg.applied)', src)
        self.assertIn("_is_solo_task = solo_adamw.is_solo_task(md, cohort_mode)", src)
        self.assertIn('"is_solo": _is_solo_task', src)
        self.assertTrue(self.client.solo_adamw.is_solo_task({"crossCheck": {"cohortSize": 1}}, True))
        self.assertFalse(self.client.solo_adamw.is_solo_task({"crossCheck": {"cohortSize": 2}}, True))
        self.assertTrue(self.client.solo_adamw.is_solo_task({"crossCheck": {"isSolo": True, "cohortSize": 2}}, True))


if __name__ == "__main__":
    unittest.main()
