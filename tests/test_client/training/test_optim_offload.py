"""Optimizer offload ("rung 0"): planner, mode parsing and update equivalence.

Run:  python3 -m unittest tests.test_optim_offload -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

CUDA = torch.device("cuda")


class PlannerTest(unittest.TestCase):
    def test_offload_keeps_more_on_the_gpu_on_a_small_card(self):
        budget = 4.88  # what an 8 GB card leaves after the client's safety margins
        std = client.placement._plan_placement(CUDA, "CUDA", budget, bs=2, sl=2048, u8=False, act_bytes=4)
        off = client.placement._plan_placement(CUDA, "CUDA", budget, bs=2, sl=2048, u8=False, act_bytes=4, offload=True)
        self.assertGreater((off[0], off[1]), (std[0], std[1]))

    def test_offload_is_a_no_op_when_everything_already_fits(self):
        std = client.placement._plan_placement(CUDA, "CUDA", 60.0, bs=2, sl=2048, u8=False, act_bytes=4)
        off = client.placement._plan_placement(CUDA, "CUDA", 60.0, bs=2, sl=2048, u8=False, act_bytes=4, offload=True)
        self.assertEqual(std[:2], (True, client.config.N_LAYERS))
        self.assertEqual(off[:2], std[:2])

    def test_gain_helper(self):
        with mock.patch.object(client.placement, "_placement_budget_gb", return_value=60.0):
            self.assertIsNone(client.offload_plan._offload_placement_gain(CUDA, "CUDA", 2, 2048, 4))
        with mock.patch.object(client.placement, "_placement_budget_gb", return_value=4.88):
            self.assertIsNotNone(client.offload_plan._offload_placement_gain(CUDA, "CUDA", 2, 2048, 4))

    def test_v17_12gb_offload_keeps_head_on_gpu_and_disables_serial_rows(self):
        cfg = {
            "architecture": "CrowdV17",
            "dim": 1536,
            "vocabSize": 65536,
            "mlpHidden": 4352,
            "numEntryLayers": 6,
            "numCoreLayers": 8,
            "numExitLayers": 6,
            "numLoops": 2,
            "engramBuckets": 0,
            "chunkedCeTokens": 1024,
        }
        # Re-estimating with offload=True on a 12 GB (10.5 GiB usable) or 16 GB (13.0 GiB usable)
        # CUDA card avoids pre-degrading the head and keeps parallel bs=2 without serial rows.
        for ram_gb in (10.5, 13.0):
            with self.subTest(ram_gb=ram_gb), \
                 mock.patch.object(client.device_state, "train_backend", "CUDA"), \
                 mock.patch.dict(client.device_state.memory_config, {"ram_gb": ram_gb, "unified": False}):
                std_est = client.batch_sizing.recommend_batch_size_v17(
                    4096, force_mode="adamw32", model_cfg=cfg, offload=False, act_bytes=4
                )
                off_est = client.batch_sizing.recommend_batch_size_v17(
                    4096, force_mode="adamw32", model_cfg=cfg, offload=True, act_bytes=4
                )
                self.assertEqual(std_est, 1)
                self.assertGreaterEqual(off_est, 2)
                forced = client.placement._cohort_predegrade(2, off_est)
                self.assertFalse(forced)
                head_gpu, gpu_layers, loss_chunk = client.crowd_v17._v17_plan_placement(
                    cfg, CUDA, "CUDA", client.placement._placement_budget_gb(), bs=2, sl=4096, u8=False, act_bytes=4, offload=True,
                )
                self.assertTrue(head_gpu)
                self.assertEqual(gpu_layers, 20)
                self.assertEqual(loss_chunk, 1024)
        # Verify CrowdV17 honors force_head_cpu=False + optim_offload=True without enabling serial_cohort_rows.
        small_cfg = {**cfg, "dim": 64, "vocabSize": 128, "mlpHidden": 128, "nHeads": 4, "nKvHeads": 2, "headDim": 16,
                     "numEntryLayers": 1, "numCoreLayers": 1, "numExitLayers": 1, "numLoops": 1, "maxLoops": 1}
        with mock.patch.object(client.crowd_v17, "_v17_plan_placement", return_value=(True, 3, 1024)), \
             mock.patch.object(client.device_state, "train_backend", "CUDA"), \
             mock.patch.dict(client.device_state.memory_config, {"ram_gb": 10.5, "unified": False}):
            model = client.crowd_v17.CrowdV17(
                "CUDA", torch.device("meta"), model_cfg=small_cfg, bs=2, sl=4096,
                u8_override=False, act_bytes_override=4, force_head_cpu=False,
                optim_offload=True, deltanet_kernel="torch",
            )
        self.assertTrue(model.head_on_gpu)
        self.assertTrue(model.optim_offload)
        self.assertFalse(model.serial_cohort_rows)
        self.assertEqual(model.loss_chunk_hint, 1024)


class ModeTest(unittest.TestCase):
    def test_mode_parsing(self):
        for raw, want in (("", "auto"), ("auto", "auto"), ("1", "1"), ("0", "0"), (" AUTO ", "auto"), ("yes", "auto")):
            with mock.patch.dict(os.environ, {"CROWDGPT_OPTIM_OFFLOAD": raw}):
                self.assertEqual(client.offload_plan._optim_offload_mode(), want)

    def test_off_switch_and_non_cuda_are_refused(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_OPTIM_OFFLOAD": "0"}):
            self.assertFalse(client.offload_plan._optim_offload_ok("CUDA", CUDA, "adamw32"))
        self.assertFalse(client.offload_plan._optim_offload_ok("ROCM", CUDA, "adamw32"))
        self.assertFalse(client.offload_plan._optim_offload_ok("CPU", torch.device("cpu"), "adamw32"))


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class EquivalenceTest(unittest.TestCase):
    def test_matches_on_device_adamw(self):
        torch.manual_seed(0)
        ref = [torch.randn(64, 32, device="cuda", requires_grad=True), torch.randn(32, device="cuda", requires_grad=True)]
        off = [p.detach().clone().requires_grad_(True) for p in ref]
        o_ref = torch.optim.AdamW(ref, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        o_off = client.offload_adamw._OffloadAdamW(off, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        for step in range(5):
            g = [torch.randn_like(p) for p in ref]
            for p, gg in zip(ref, g): p.grad = gg.clone()
            for p, gg in zip(off, g): p.grad = gg.clone()
            if step == 2: ref[1].grad = None; off[1].grad = None   # no grad: AdamW skips it
            o_ref.step(); o_off.step(); o_ref.zero_grad(); o_off.zero_grad()
        for a, b in zip(ref, off):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
