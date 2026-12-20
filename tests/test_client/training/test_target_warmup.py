"""Tests for per-pool linear LR warmup (targetWarmupSteps) in client.py and crowdgpt/hivemind/bridge.py."""

from __future__ import annotations

import ast
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.client_files import client_source  # noqa: E402

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crowdgpt.hivemind import bridge as hb

try:
    import torch
    import torch.nn as nn
except ImportError:  # stdlib-only CI runner
    torch = None
    nn = None

CLIENT_PATH = REPO_ROOT / "client.py"


def _load_warmup_helpers():
    """Extract pure warmup helpers from client.py so stdlib-only CI runs them without torch."""
    src = client_source()  # client.py and the crowdgpt.client modules as one text
    tree = ast.parse(src)
    ns = {"math": math, "MAX_TARGET_WARMUP_STEPS": 32}
    for name in ("_parse_target_warmup_steps", "_warmup_lr_scale"):
        fn_src = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                fn_src = ast.get_source_segment(src, node)
                break
        assert fn_src is not None, f"{name} not found in client.py"
        exec(fn_src, ns)
    return ns["_parse_target_warmup_steps"], ns["_warmup_lr_scale"]


class ParseAndScaleWarmupTests(unittest.TestCase):
    def test_missing_warmup_defaults_to_zero(self):
        parse_fn, _ = _load_warmup_helpers()
        steps, from_srv = parse_fn({"crossCheck": {"enabled": True}})
        self.assertEqual(steps, 0)
        self.assertFalse(from_srv)

    def test_valid_warmup_parsed(self):
        parse_fn, _ = _load_warmup_helpers()
        steps, from_srv = parse_fn({"crossCheck": {"enabled": True, "targetWarmupSteps": 10}})
        self.assertEqual(steps, 10)
        self.assertTrue(from_srv)

    def test_invalid_warmup_rejected_safely(self):
        parse_fn, _ = _load_warmup_helpers()
        for bad in (-1, 33, 501, True, False, 1.5, float("nan"), "ten"):
            logs = []
            steps, from_srv = parse_fn(
                {"crossCheck": {"enabled": True, "targetWarmupSteps": bad}},
                emit=lambda _k, m: logs.append(m),
            )
            self.assertEqual(steps, 0)
            self.assertFalse(from_srv)
            self.assertTrue(logs, f"Expected warning log for invalid targetWarmupSteps={bad!r}")

    def test_linear_warmup_ramp(self):
        _, scale_fn = _load_warmup_helpers()
        self.assertAlmostEqual(scale_fn(0, 0), 1.0)
        self.assertAlmostEqual(scale_fn(0, 10), 0.1)
        self.assertAlmostEqual(scale_fn(4, 10), 0.5)
        self.assertAlmostEqual(scale_fn(9, 10), 1.0)
        self.assertAlmostEqual(scale_fn(25, 10), 1.0)


@unittest.skipIf(torch is None, "torch not installed")
class WarmupRuntimeTests(unittest.TestCase):
    def _tiny_model(self):
        class _Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.wte = nn.Embedding(16, 8)
                self.lin = nn.Linear(8, 8, bias=False)
                self.engram = nn.Module()
                self.engram.table = nn.Embedding(16, 8, sparse=True)

        return _Tiny()

    def _step_once(self, m, nfg, ob, oe, x_idx):
        ob.zero_grad(set_to_none=True)
        oe.zero_grad(set_to_none=True)
        h = m.wte(x_idx) + m.engram.table(x_idx)
        loss = m.lin(h).pow(2).mean()
        loss.backward()
        return nfg.step(m, ob, oe, emb_shared=1.0)

    def test_warmup_ramps_base_and_engram_and_skips_nan_without_advancing(self):
        import client

        torch.manual_seed(0)
        m = self._tiny_model()
        ob, oe = client.adamw._build_optimizers(m, lr=2e-4, force_mode="adamw32", force_lr=True)
        nfg = client.guard._NonFiniteGuard(warmup_steps=4, base_lr=2e-4, eng_lr=2e-4)
        idx = torch.tensor([1, 2, 3])

        # Step 0 -> 1/4 * 2e-4 = 5e-5
        self.assertTrue(self._step_once(m, nfg, ob, oe, idx))
        self.assertAlmostEqual(ob.opts[0].param_groups[0]["lr"], 5e-5)
        self.assertAlmostEqual(oe.lr, 5e-5)
        self.assertEqual(nfg.applied, 1)

        # Non-finite gradient step must NOT advance applied or warmup scale
        m.lin.weight.grad = torch.full_like(m.lin.weight, float("nan"))
        self.assertTrue(nfg.step(m, ob, oe, emb_shared=1.0))
        self.assertEqual(nfg.applied, 1)

        # Next finite step -> 2/4 * 2e-4 = 1e-4
        self.assertTrue(self._step_once(m, nfg, ob, oe, idx))
        self.assertAlmostEqual(ob.opts[0].param_groups[0]["lr"], 1e-4)
        self.assertAlmostEqual(oe.lr, 1e-4)

        # Steps 2, 3, 4 -> reaches and holds 2e-4
        for expected in (1.5e-4, 2e-4, 2e-4):
            self.assertTrue(self._step_once(m, nfg, ob, oe, idx))
            self.assertAlmostEqual(ob.opts[0].param_groups[0]["lr"], expected)
            self.assertAlmostEqual(oe.lr, expected)

    def test_mid_warmup_checkpoint_resume_is_bitwise_identical(self):
        import client

        torch.manual_seed(42)
        m_full = self._tiny_model()
        init_sd = {k: v.clone() for k, v in m_full.state_dict().items()}
        batches = [torch.tensor([i % 16, (i + 3) % 16, (i + 7) % 16]) for i in range(6)]

        # Uninterrupted 6-step run with warmup=4
        ob_f, oe_f = client.adamw._build_optimizers(m_full, lr=2e-4, force_mode="adamw32", force_lr=True)
        nfg_f = client.guard._NonFiniteGuard(warmup_steps=4, base_lr=2e-4, eng_lr=2e-4)
        for bx in batches:
            self._step_once(m_full, nfg_f, ob_f, oe_f, bx)

        # Interrupted after step 2, saved via UnitCheckpoint, resumed with peak lr=2e-4
        with tempfile.TemporaryDirectory() as tmp:
            m_res = self._tiny_model()
            m_res.load_state_dict(init_sd)
            ob_r, oe_r = client.adamw._build_optimizers(m_res, lr=2e-4, force_mode="adamw32", force_lr=True)
            nfg_r = client.guard._NonFiniteGuard(warmup_steps=4, base_lr=2e-4, eng_lr=2e-4)
            uck = client.unit_checkpoint.UnitCheckpoint("t_warm", 1)
            uck.path = Path(tmp) / "t_warm.pt"
            for bx in batches[:2]:
                self._step_once(m_res, nfg_r, ob_r, oe_r, bx)
            uck.maybe_save(
                m_res,
                [ob_r, oe_r],
                micro_step=16,
                tt=100,
                loss_sum=1.0,
                loss_sq=1.0,
                loss_count=1,
                opt_steps=nfg_r.applied,
            )
            self.assertTrue(uck.path.exists())

            # Fresh model + optimizers (peak captured BEFORE load, matching client.py!)
            m_res2 = self._tiny_model()
            ob_r2, oe_r2 = client.adamw._build_optimizers(m_res2, lr=2e-4, force_mode="adamw32", force_lr=True)
            peak_b = ob_r2.opts[0].param_groups[0]["lr"]
            peak_e = float(oe_r2.lr)
            uck2 = client.unit_checkpoint.UnitCheckpoint("t_warm", 1)
            uck2.path = uck.path
            resumed = uck2.load(m_res2, [ob_r2, oe_r2])
            self.assertIsNotNone(resumed)
            nfg_r2 = client.guard._NonFiniteGuard(warmup_steps=4, base_lr=peak_b, eng_lr=peak_e)
            nfg_r2.applied = int(resumed["opt_steps"])
            for bx in batches[2:]:
                self._step_once(m_res2, nfg_r2, ob_r2, oe_r2, bx)

            for k in m_full.state_dict():
                self.assertTrue(
                    torch.equal(m_full.state_dict()[k], m_res2.state_dict()[k]),
                    f"Mismatch on {k} after mid-warmup checkpoint resume",
                )

    def test_predict_compiled_and_header_reflect_runtime_state(self):
        import client

        prev_ok = client.compiling._COMPILE_RUNTIME_OK
        prev_dev = client.device_state.train_device
        try:
            client.compiling._COMPILE_RUNTIME_OK = None
            client.device_state.train_device = torch.device("cpu")
            expected = hasattr(torch.nn.Module, "compile")
            self.assertEqual(client.compiling._predict_compiled(), expected)
            self.assertEqual(
                client.client_headers._hardware_headers().get("X-Client-Compiled"),
                "1" if expected else "0",
            )
            # Runtime compile failure flips header to "0" so subsequent matchmaking pairs with eager peers.
            client.compiling._COMPILE_RUNTIME_OK = False
            self.assertFalse(client.compiling._predict_compiled())
            self.assertEqual(client.client_headers._hardware_headers().get("X-Client-Compiled"), "0")
            # DirectML is never compiled regardless of runtime flag.
            client.compiling._COMPILE_RUNTIME_OK = None
            from types import SimpleNamespace

            self.assertFalse(client.compiling._predict_compiled(device=SimpleNamespace(type="privateuseone")))
        finally:
            client.compiling._COMPILE_RUNTIME_OK = prev_ok
            client.device_state.train_device = prev_dev


class ClientWarmupContractTests(unittest.TestCase):
    def test_client_advertises_warmup_capability_and_wires_nfg(self):
        src = client_source()
        ast.parse(src)
        self.assertIn('"X-Client-Target-Warmup": "1"', src)
        self.assertIn('"X-Client-Compiled":', src)
        self.assertIn("MAX_TARGET_WARMUP_STEPS = 32", src)
        self.assertNotIn("CROWDGPT_COMPILE=1 compiles every block", src)
        self.assertIn("def _parse_target_warmup_steps(", src)
        self.assertIn("def _warmup_lr_scale(", src)
        self.assertIn("_NonFiniteGuard(warmup_steps=cc_warmup, base_lr=_peak_base_lr, eng_lr=_peak_eng_lr)", src)

    def test_hivemind_bridge_parses_optional_target_warmup(self):
        spec = hb.parse_crowdgpt_task_crosscheck(
            {
                "taskId": "t1",
                "globalStep": 1,
                "crossCheck": {
                    "enabled": True,
                    "targetSeed": 1,
                    "targetLocalSteps": 100,
                    "targetBatchSize": 2,
                    "targetAccumSteps": 8,
                    "targetAutocast": "fp32",
                    "targetLr": 2e-4,
                    "targetWarmupSteps": 10,
                },
            }
        )
        self.assertEqual(spec.target_warmup_steps, 10)

        over_cap = hb.parse_crowdgpt_task_crosscheck(
            {
                "taskId": "t1b",
                "globalStep": 1,
                "crossCheck": {
                    "enabled": True,
                    "targetSeed": 1,
                    "targetLocalSteps": 100,
                    "targetBatchSize": 2,
                    "targetAccumSteps": 8,
                    "targetAutocast": "fp32",
                    "targetWarmupSteps": 33,
                },
            }
        )
        self.assertEqual(over_cap.target_warmup_steps, 0)

        legacy = hb.parse_crowdgpt_task_crosscheck(
            {
                "taskId": "t2",
                "globalStep": 1,
                "crossCheck": {
                    "enabled": True,
                    "targetSeed": 1,
                    "targetLocalSteps": 100,
                    "targetBatchSize": 2,
                    "targetAccumSteps": 8,
                    "targetAutocast": "fp32",
                },
            }
        )
        self.assertEqual(legacy.target_warmup_steps, 0)


if __name__ == "__main__":
    unittest.main()
