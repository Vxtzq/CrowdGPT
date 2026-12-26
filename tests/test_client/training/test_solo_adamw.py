"""Tests for persisting inner AdamW state across consecutive solo tasks."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
    import client
    HAS_TORCH = getattr(torch, "__crowdgpt_stub__", False) is not True
except ImportError:
    torch = None
    HAS_TORCH = False
    from support.stub_client import client

solo_adamw = client.solo_adamw


class SoloAdamWPolicyTests(unittest.TestCase):
    """Pure-logic tests that run in both stub-torch and real-torch CI environments."""

    def test_is_solo_task_classification(self):
        self.assertTrue(solo_adamw.is_solo_task({"crossCheck": {"enabled": True, "cohortSize": 1}}, True))
        self.assertFalse(solo_adamw.is_solo_task({"crossCheck": {"enabled": True, "cohortSize": 2}}, True))
        self.assertFalse(solo_adamw.is_solo_task({"crossCheck": {"enabled": True, "cohortSize": 3}}, True))
        self.assertTrue(solo_adamw.is_solo_task({"crossCheck": {"enabled": True, "isSolo": True, "cohortSize": 2}}, True))
        self.assertFalse(solo_adamw.is_solo_task({"crossCheck": {"enabled": True, "isSolo": False, "cohortSize": 1}}, True))
        self.assertTrue(solo_adamw.is_solo_task({}, False))
        # Fail closed when cohort_mode is True but cohortSize is absent/malformed.
        self.assertFalse(solo_adamw.is_solo_task({"crossCheck": {"enabled": True}}, True))
        self.assertFalse(solo_adamw.is_solo_task({"crossCheck": {"enabled": True, "cohortSize": "bad"}}, True))

    def test_should_skip_warmup_guards_short_round_end_tasks(self):
        cfg_on = {"skip_warmup": True}
        cfg_off = {"skip_warmup": False}
        # Normal task (32 opt steps >= 10 warmup) and short DiLoCo task (8 >= 5) skip warmup.
        self.assertTrue(solo_adamw._should_skip_warmup(cfg=cfg_on, warmup_steps=10, expected_opt_steps=32))
        self.assertTrue(solo_adamw._should_skip_warmup(cfg=cfg_on, warmup_steps=10, expected_opt_steps=10))
        self.assertTrue(solo_adamw._should_skip_warmup(cfg=cfg_on, warmup_steps=5, expected_opt_steps=8))
        # Tiny round-end scrap (4 opt steps < 10 warmup) keeps warmup to protect norm_envelope.
        self.assertFalse(solo_adamw._should_skip_warmup(cfg=cfg_on, warmup_steps=10, expected_opt_steps=4))
        # Legacy non-cohort task (expected_opt_steps=None) skips warmup.
        self.assertTrue(solo_adamw._should_skip_warmup(cfg=cfg_on, warmup_steps=10, expected_opt_steps=None))
        # No warmup configured or skip disabled -> False.
        self.assertFalse(solo_adamw._should_skip_warmup(cfg=cfg_on, warmup_steps=0, expected_opt_steps=32))
        self.assertFalse(solo_adamw._should_skip_warmup(cfg=cfg_off, warmup_steps=10, expected_opt_steps=32))

    def test_meta_expiry_reasons(self):
        cfg = {"max_step_gap": 64, "max_age_s": 14400.0}
        base = {"schema": solo_adamw.SCHEMA, "token": "abc", "model_version": "v1.7", "global_step": 100, "saved_at": 1000.0}
        self.assertIsNone(solo_adamw._meta_expiry_reason(base, model_version="v1.7", global_step=100, now_ts=1500.0, cfg=cfg))
        self.assertIsNone(solo_adamw._meta_expiry_reason(base, model_version="v1.7", global_step=164, now_ts=1500.0, cfg=cfg))
        self.assertEqual(solo_adamw._meta_expiry_reason(base, model_version="v1.6", global_step=110, now_ts=1500.0, cfg=cfg), "reset_model")
        self.assertEqual(solo_adamw._meta_expiry_reason(base, model_version="v1.7", global_step=99, now_ts=1500.0, cfg=cfg), "reset_rollback")
        self.assertEqual(solo_adamw._meta_expiry_reason(base, model_version="v1.7", global_step=165, now_ts=1500.0, cfg=cfg), "reset_stale")
        self.assertEqual(solo_adamw._meta_expiry_reason(base, model_version="v1.7", global_step=110, now_ts=16000.0, cfg=cfg), "reset_expired")
        self.assertEqual(solo_adamw._meta_expiry_reason({"schema": "wrong"}, model_version="v1.7", global_step=110, now_ts=1500.0, cfg=cfg), "reset_corrupt")

    def test_unsupported_fake_optimizer_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(client.storage, "CHECKPOINT_DIR", Path(tmp)):
            fake = SimpleNamespace(zero_grad=lambda **kw: None)
            info = solo_adamw.maybe_restore(fake, is_solo=True, global_step=10, model_version="v1.7")
            self.assertFalse(info["warm"])
            self.assertEqual(info["status"], "unsupported")
            res = solo_adamw.maybe_save(fake, global_step=10, model_version="v1.7", opt_steps=5)
            self.assertFalse(res["saved"])
            self.assertEqual(res["status"], "unsupported")

    def test_ram_guard_fails_closed_when_unavailable(self):
        with mock.patch.object(solo_adamw, "_available_ram_bytes", return_value=None):
            self.assertFalse(solo_adamw._has_ram_for_state(1024, 3.0))


@unittest.skipUnless(HAS_TORCH, "needs real PyTorch")
class SoloAdamWPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(client.storage, "CHECKPOINT_DIR", self.tmp))
        self.enterContext(mock.patch.object(solo_adamw, "_available_ram_bytes", return_value=64 * 1024 ** 3))
        self.enterContext(mock.patch.object(solo_adamw, "_has_disk_for_state", return_value=True))
        self.enterContext(mock.patch.dict(os.environ, {
            "CROWDGPT_SOLO_ADAMW_PERSIST": "1",
            "CROWDGPT_SOLO_ADAMW_SKIP_WARMUP": "1",
            "CROWDGPT_SOLO_ADAMW_MAX_STEP_GAP": "64",
            "CROWDGPT_SOLO_ADAMW_MAX_AGE_S": "14400",
        }))

    def _make_model_and_opt(self, *, seed=7, lr=1e-3, wd=0.01, mode="adamw32", hidden=32):
        torch.manual_seed(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden, bias=False),
            torch.nn.LayerNorm(hidden),
            torch.nn.Linear(hidden, hidden, bias=False),
        )
        if mode == "mps8bit":
            from crowdgpt.client.training import mps_adamw8bit
            decay_ps = [p for n, p in model.named_parameters() if p.dim() >= 2]
            nodecay_ps = [p for n, p in model.named_parameters() if p.dim() < 2]
            o = mps_adamw8bit.MpsAdamW8bit(
                [{"params": decay_ps, "weight_decay": wd}, {"params": nodecay_ps, "weight_decay": 0.0}],
                lr=lr, betas=(0.9, 0.95), min_8bit_size=256,
            )
            ob = client.adamw._MultiOpt([o])
        elif mode == "offload":
            decay_ps = [p for n, p in model.named_parameters() if p.dim() >= 2]
            nodecay_ps = [p for n, p in model.named_parameters() if p.dim() < 2]
            o = client.offload_adamw._OffloadAdamW(
                [{"params": decay_ps, "weight_decay": wd}, {"params": nodecay_ps, "weight_decay": 0.0}],
                lr=lr, betas=(0.9, 0.95), weight_decay=wd,
            )
            ob = client.adamw._MultiOpt([o])
        else:
            ob, _ = client.adamw._build_optimizers(model, lr=lr, force_mode="adamw32", force_lr=True)
        return model, ob

    def _step_batch(self, model, ob, x):
        ob.zero_grad(set_to_none=True)
        loss = model(x).square().mean()
        loss.backward()
        ob.step()
        ob.zero_grad(set_to_none=True)

    def test_round_trip_matches_uninterrupted_adamw_and_updates_lr(self):
        torch.manual_seed(123)
        batches = [torch.randn(4, 32) for _ in range(6)]

        # Reference: uninterrupted optimizer with an LR change at step 3 (simulating WSD schedule).
        m_ref, ob_ref = self._make_model_and_opt(seed=7, lr=1e-3)
        for b in batches[:3]:
            self._step_batch(m_ref, ob_ref, b)
        # Simulate new downloaded weights on task 2 (small outer step applied)
        with torch.no_grad():
            for p in m_ref.parameters():
                p.add_(0.005)
        new_weights = [p.detach().clone() for p in m_ref.parameters()]
        for o in ob_ref.opts:
            for g in o.param_groups:
                g["lr"] = 5e-4
        for b in batches[3:]:
            self._step_batch(m_ref, ob_ref, b)

        # Persisted solo path across task 1 -> save -> task 2 (new optimizer & new LR) -> restore.
        m1, ob1 = self._make_model_and_opt(seed=7, lr=1e-3)
        for b in batches[:3]:
            self._step_batch(m1, ob1, b)
        saved = solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=3, prev_tasks=0, now_ts=1000.0)
        self.assertTrue(saved["saved"])
        self.assertEqual(saved["tasks"], 1)

        m2, ob2 = self._make_model_and_opt(seed=99, lr=5e-4)
        with torch.no_grad():
            for p, nw in zip(m2.parameters(), new_weights):
                p.copy_(nw)
        info = solo_adamw.maybe_restore(
            ob2, is_solo=True, global_step=118, model_version="v1.7",
            warmup_steps=10, expected_opt_steps=32, now_ts=2000.0,
        )
        self.assertTrue(info["warm"])
        self.assertTrue(info["skip_warmup"])
        self.assertEqual(info["tasks"], 1)
        self.assertEqual(info["step_gap"], 18)
        # Current task's new LR (5e-4) must win over saved task 1 LR (1e-3).
        for o in ob2.opts:
            for g in o.param_groups:
                self.assertAlmostEqual(g["lr"], 5e-4)
        for b in batches[3:]:
            self._step_batch(m2, ob2, b)

        for p_ref, p2 in zip(m_ref.parameters(), m2.parameters()):
            torch.testing.assert_close(p2, p_ref, atol=0.0, rtol=0.0)

    def test_mps_adamw8bit_round_trip_preserves_uint8_states(self):
        torch.manual_seed(456)
        batches = [torch.randn(4, 32) for _ in range(6)]

        m_ref, ob_ref = self._make_model_and_opt(seed=11, lr=1e-3, mode="mps8bit")
        for b in batches[:3]:
            self._step_batch(m_ref, ob_ref, b)
        snap = [p.detach().clone() for p in m_ref.parameters()]
        for b in batches[3:]:
            self._step_batch(m_ref, ob_ref, b)

        m1, ob1 = self._make_model_and_opt(seed=11, lr=1e-3, mode="mps8bit")
        for b in batches[:3]:
            self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=50, model_version="v1.7", opt_steps=3)["saved"])

        m2, ob2 = self._make_model_and_opt(seed=99, lr=1e-3, mode="mps8bit")
        with torch.no_grad():
            for p, s in zip(m2.parameters(), snap):
                p.copy_(s)
        info = solo_adamw.maybe_restore(ob2, is_solo=True, global_step=55, model_version="v1.7", warmup_steps=10, expected_opt_steps=20)
        self.assertTrue(info["warm"])
        # Verify uint8 quantization buffers survived without float32 upcasting.
        large_param = next(p for p in m2.parameters() if p.numel() >= 256)
        st = ob2.opts[0].state[large_param]
        self.assertEqual(st["state1"].dtype, torch.uint8)
        self.assertEqual(st["state2"].dtype, torch.uint8)
        self.assertEqual(st["step"], 3)

        for b in batches[3:]:
            self._step_batch(m2, ob2, b)
        for p_ref, p2 in zip(m_ref.parameters(), m2.parameters()):
            torch.testing.assert_close(p2, p_ref, atol=0.0, rtol=0.0)

    def test_offload_adamw_round_trip_syncs_new_base_weights(self):
        torch.manual_seed(789)
        b1, b2 = torch.randn(4, 32), torch.randn(4, 32)
        with mock.patch.object(torch.cuda, "synchronize", lambda *_a, **_kw: None):
            m1, ob1 = self._make_model_and_opt(seed=5, lr=1e-3, mode="offload")
            self._step_batch(m1, ob1, b1)
            self.assertTrue(solo_adamw.maybe_save(ob1, global_step=10, model_version="v1.7", opt_steps=1)["saved"])

            # Task 2 starts from shifted base weights; _OffloadAdamW.load_state_dict must sync host masters.
            m2, ob2 = self._make_model_and_opt(seed=5, lr=1e-3, mode="offload")
            with torch.no_grad():
                for p in m2.parameters():
                    p.fill_(0.25)
            info = solo_adamw.maybe_restore(ob2, is_solo=True, global_step=12, model_version="v1.7", warmup_steps=5, expected_opt_steps=10)
            self.assertTrue(info["warm"])
            for h in ob2.opts[0].host:
                torch.testing.assert_close(h, torch.full_like(h, 0.25))
            self._step_batch(m2, ob2, b2)

    def test_paired_task_pauses_without_loading_and_next_solo_resumes(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3)
        self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=200, model_version="v1.7", opt_steps=1, now_ts=1000.0)["saved"])

        # Paired task must NOT restore state and must NOT skip warmup, while preserving disk state.
        m_pair, ob_pair = self._make_model_and_opt(seed=3)
        p_info = solo_adamw.maybe_restore(
            ob_pair, is_solo=False, global_step=210, model_version="v1.7",
            warmup_steps=10, expected_opt_steps=32, now_ts=2000.0,
        )
        self.assertFalse(p_info["warm"])
        self.assertFalse(p_info["skip_warmup"])
        self.assertEqual(p_info["status"], "paused")
        self.assertEqual(len(ob_pair.opts[0].state), 0)

        # Following solo task within step_gap resumes cleanly.
        m_solo, ob_solo = self._make_model_and_opt(seed=3)
        s_info = solo_adamw.maybe_restore(
            ob_solo, is_solo=True, global_step=225, model_version="v1.7",
            warmup_steps=10, expected_opt_steps=32, now_ts=3000.0,
        )
        self.assertTrue(s_info["warm"])
        self.assertTrue(s_info["skip_warmup"])
        self.assertEqual(s_info["tasks"], 1)
        self.assertGreater(len(ob_solo.opts[0].state), 0)

    def test_paired_task_prunes_already_expired_state(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3)
        self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1, now_ts=1000.0)["saved"])

        m_pair, ob_pair = self._make_model_and_opt(seed=3)
        info = solo_adamw.maybe_restore(ob_pair, is_solo=False, global_step=200, model_version="v1.7", now_ts=2000.0)
        self.assertEqual(info["status"], "paused_expired")
        meta_path, state_path = solo_adamw._paths()
        self.assertFalse(meta_path.exists())
        self.assertFalse(state_path.exists())

    def test_layout_mismatch_resets_and_clears_disk(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3, hidden=32)
        self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)["saved"])

        m2, ob2 = self._make_model_and_opt(seed=3, hidden=16)
        info = solo_adamw.maybe_restore(ob2, is_solo=True, global_step=105, model_version="v1.7")
        self.assertFalse(info["warm"])
        self.assertEqual(info["status"], "reset_layout")
        self.assertFalse(solo_adamw._paths()[1].exists())

    def test_corrupt_or_token_mismatched_state_recovers_cleanly(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3, lr=1e-3)
        self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)["saved"])

        # Corrupt token in meta.json (simulating crash mid-save)
        meta_path, state_path = solo_adamw._paths()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["token"] = "stale-token"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        m2, ob2 = self._make_model_and_opt(seed=3, lr=2e-4)
        info = solo_adamw.maybe_restore(ob2, is_solo=True, global_step=105, model_version="v1.7", warmup_steps=10, expected_opt_steps=32)
        self.assertFalse(info["warm"])
        self.assertEqual(info["status"], "load_error")
        self.assertEqual(len(ob2.opts[0].state), 0)
        self.assertAlmostEqual(ob2.opts[0].param_groups[0]["lr"], 2e-4)
        self.assertFalse(state_path.exists())

    def test_nonfinite_state_refused_on_save_and_load(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3)
        self._step_batch(m1, ob1, b)
        # Inject NaN into exp_avg before save
        first_p = next(iter(ob1.opts[0].state.keys()))
        ob1.opts[0].state[first_p]["exp_avg"].fill_(float("nan"))
        res = solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)
        self.assertFalse(res["saved"])
        self.assertEqual(res["status"], "nonfinite")

        # Save finite state, then corrupt tensor on disk with Inf
        m2, ob2 = self._make_model_and_opt(seed=3)
        self._step_batch(m2, ob2, b)
        self.assertTrue(solo_adamw.maybe_save(ob2, global_step=100, model_version="v1.7", opt_steps=1)["saved"])
        _, state_path = solo_adamw._paths()
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        first_st = next(iter(payload["optim_base"]["optimizers"][0]["state"].values()))
        first_st["exp_avg_sq"].fill_(float("inf"))
        torch.save(payload, state_path)

        m3, ob3 = self._make_model_and_opt(seed=3)
        info = solo_adamw.maybe_restore(ob3, is_solo=True, global_step=102, model_version="v1.7")
        self.assertFalse(info["warm"])
        self.assertEqual(info["status"], "load_error")
        self.assertEqual(len(ob3.opts[0].state), 0)

    def test_low_ram_and_low_disk_guards(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3)
        self._step_batch(m1, ob1, b)

        with mock.patch.object(solo_adamw, "_has_disk_for_state", return_value=False):
            res = solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)
            self.assertFalse(res["saved"])
            self.assertEqual(res["status"], "low_disk")

        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)["saved"])
        m2, ob2 = self._make_model_and_opt(seed=3)
        with mock.patch.object(solo_adamw, "_available_ram_bytes", return_value=1024):
            info = solo_adamw.maybe_restore(ob2, is_solo=True, global_step=102, model_version="v1.7")
            self.assertFalse(info["warm"])
            self.assertEqual(info["status"], "low_ram")

    def test_unit_checkpoint_resume_takes_precedence(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3)
        self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)["saved"])

        m2, ob2 = self._make_model_and_opt(seed=3)
        info = solo_adamw.maybe_restore(ob2, is_solo=True, resumed_unit=True, global_step=102, model_version="v1.7")
        self.assertFalse(info["warm"])
        self.assertEqual(info["status"], "unit_resumed")
        self.assertEqual(len(ob2.opts[0].state), 0)

    def test_disabled_env_clears_existing_state(self):
        b = torch.randn(4, 32)
        m1, ob1 = self._make_model_and_opt(seed=3)
        self._step_batch(m1, ob1, b)
        self.assertTrue(solo_adamw.maybe_save(ob1, global_step=100, model_version="v1.7", opt_steps=1)["saved"])
        self.assertTrue(solo_adamw._paths()[1].exists())

        with mock.patch.dict(os.environ, {"CROWDGPT_SOLO_ADAMW_PERSIST": "0"}):
            m2, ob2 = self._make_model_and_opt(seed=3)
            info = solo_adamw.maybe_restore(ob2, is_solo=True, global_step=101, model_version="v1.7")
            self.assertEqual(info["status"], "disabled")
            self.assertFalse(solo_adamw._paths()[1].exists())


if __name__ == "__main__":
    unittest.main()
