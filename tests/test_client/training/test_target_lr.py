"""Tests for server-driven crossCheck.targetLr handling in client.py and crowdgpt/hivemind/bridge.py."""

from __future__ import annotations

import ast
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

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


def _load_parse_target_lr():
    """Extract _parse_target_lr from client.py so stdlib-only CI runs it without torch."""
    src = client_source()   # client.py and the crowdgpt.client modules as one text
    tree = ast.parse(src)
    fn_src = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_target_lr":
            fn_src = ast.get_source_segment(src, node)
            break
    assert fn_src is not None, "_parse_target_lr not found in client.py"
    ns = {"math": math, "DEFAULT_CLIENT_LR": 1e-4, "MAX_TARGET_LR": 1e-2}
    exec(fn_src, ns)
    return ns["_parse_target_lr"]


class ParseTargetLrTests(unittest.TestCase):
    def test_missing_target_lr_falls_back_to_default(self):
        fn = _load_parse_target_lr()
        lr, from_srv = fn({"crossCheck": {"enabled": True}})
        self.assertAlmostEqual(lr, 1e-4)
        self.assertFalse(from_srv)

    def test_valid_target_lr_parsed(self):
        fn = _load_parse_target_lr()
        lr, from_srv = fn({"crossCheck": {"enabled": True, "targetLr": 2e-4}})
        self.assertAlmostEqual(lr, 2e-4)
        self.assertTrue(from_srv)

    def test_invalid_or_out_of_range_target_lr_rejected_safely(self):
        fn = _load_parse_target_lr()
        for bad in (0, -1e-4, float("nan"), float("inf"), 0.5, "not-a-number", True, False):
            logs = []
            lr, from_srv = fn(
                {"crossCheck": {"enabled": True, "targetLr": bad}},
                emit=lambda _k, m: logs.append(m),
            )
            self.assertAlmostEqual(lr, 1e-4)
            self.assertFalse(from_srv)
            self.assertTrue(logs, f"Expected warning log for invalid targetLr={bad!r}")


@unittest.skipIf(torch is None, "torch not installed")
class BuildOptimizersTargetLrTests(unittest.TestCase):
    def _tiny_model(self):
        class _Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.wte = nn.Embedding(16, 8)
                self.lin = nn.Linear(8, 8, bias=False)
                self.engram = nn.Module()
                self.engram.table = nn.Embedding(16, 8, sparse=True)

        return _Tiny()

    def test_parse_task_meta_preserves_10_tuple_and_logs_lr(self):
        import client

        logs = []
        md = {
            "taskId": "t_lr",
            "globalStep": 10,
            "crossCheck": {
                "enabled": True,
                "targetSeed": 7,
                "targetLocalSteps": 500,
                "targetBatchSize": 2,
                "targetAccumSteps": 8,
                "targetAutocast": "bf16",
                "targetOptimizer": "adamw_fp32",
                "targetLr": 2e-4,
            },
        }
        got = client.task_meta._parse_task_meta(md, lambda _k, m: logs.append(m))
        self.assertEqual(len(got), 10)
        self.assertTrue(any("lr=0.0002" in m for m in logs), f"Expected lr in logs: {logs}")

    def test_force_lr_overrides_local_env_for_cohort_safety(self):
        import client

        m = self._tiny_model()
        with mock.patch.dict(
            os.environ,
            {"CROWDGPT_CLIENT_LR": "9e-4", "CROWDGPT_CLIENT_ENGRAM_LR": "8e-4"},
        ):
            ob_cohort, oe_cohort = client.adamw._build_optimizers(
                m, lr=2e-4, force_mode="adamw32", force_lr=True
            )
            lrs_cohort = [g["lr"] for o in ob_cohort.opts for g in o.param_groups]
            self.assertTrue(lrs_cohort and all(abs(lr - 2e-4) < 1e-12 for lr in lrs_cohort))
            self.assertAlmostEqual(oe_cohort.lr, 2e-4)

            # Without force_lr (legacy server / non-cohort), env override keeps working
            ob_env, oe_env = client.adamw._build_optimizers(
                m, lr=2e-4, force_mode="adamw32", force_lr=False
            )
            lrs_env = [g["lr"] for o in ob_env.opts for g in o.param_groups]
            self.assertTrue(lrs_env and all(abs(lr - 9e-4) < 1e-12 for lr in lrs_env))
            self.assertAlmostEqual(oe_env.lr, 8e-4)


class ClientTargetLrContractTests(unittest.TestCase):
    def test_client_advertises_capability_and_preserves_lr_on_step_down(self):
        src = client_source()
        ast.parse(src)
        self.assertIn('"X-Client-Target-Lr": "1"', src)
        # Both initial optimizer build and _on_step_down rebuild must pass cc_lr and _force_lr
        self.assertGreaterEqual(
            src.count("_build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr)"),
            2,
        )

    def test_hivemind_bridge_parses_optional_target_lr(self):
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
                    "targetOptimizer": "adamw_fp32",
                    "targetLr": 2e-4,
                },
            }
        )
        self.assertAlmostEqual(spec.target_lr, 2e-4)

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
        self.assertIsNone(legacy.target_lr)


if __name__ == "__main__":
    unittest.main()
