"""Guards preventing silent client divergence in cross-checked cohorts."""
import ast
import sys
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

ROUNDS_SRC = (ROOT / "crowdgpt" / "client" / "training" / "rounds.py").read_text(encoding="utf-8")
MULTIGPU_SRC = (ROOT / "crowdgpt" / "client" / "training" / "multigpu.py").read_text(encoding="utf-8")


class CohortDivergenceGuardsTests(unittest.TestCase):
    def test_cohort_nonfinite_guard_aborts_on_first_skipped_step_and_releases_task(self):
        ast.parse(ROUNDS_SRC)
        self.assertIn("if cohort_mode:\n            nfg.limit = 1", ROUNDS_SRC)
        abandon_idx = ROUNDS_SRC.index("def _abandon_nonfinite():")
        abandon_block = ROUNDS_SRC[abandon_idx:abandon_idx + 800]
        self.assertIn("_release_task_on_coordinator(srv, h, tid", abandon_block)

    def test_mid_round_oom_placement_change_aborts_cohort_and_releases_task(self):
        step_down_idx = ROUNDS_SRC.index("def _on_step_down(_ladder):")
        step_down_block = ROUNDS_SRC[step_down_idx:step_down_idx + 900]
        self.assertIn('if cohort_mode and (nfg.applied > 0 or optim_mode == "adamw8bit"):', step_down_block)
        self.assertIn("raise errors.CohortMemoryAbort(", step_down_block)
        self.assertIn("except errors.CohortAbort as e:", ROUNDS_SRC)
        abort_idx = ROUNDS_SRC.index("except errors.CohortAbort as e:")
        self.assertIn("_release_task_on_coordinator(srv, h, tid", ROUNDS_SRC[abort_idx:abort_idx + 300])

    def test_multigpu_forwards_allow_bf16_saved_acts(self):
        tree = ast.parse(MULTIGPU_SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_MultiGpuMicrobatchRunner")
        init_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        arg_names = [a.arg for a in init_fn.args.args] + [a.arg for a in init_fn.args.kwonlyargs]
        self.assertIn("allow_bf16_saved_acts", arg_names)
        self.assertIn("allow_bf16_saved_acts=allow_bf16_saved_acts", MULTIGPU_SRC)
        self.assertIn("allow_bf16_saved_acts=_allow_bf16_saved_acts", ROUNDS_SRC)


@unittest.skipUnless(_HAS_TORCH, "needs torch")
class CohortNonFiniteLimitBehaviorTests(unittest.TestCase):
    def test_limit_one_rejects_immediately_without_stepping(self):
        import client

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(4, 4)

            def forward(self, x):
                return self.lin(x).pow(2).mean()

        m = Tiny()
        before = m.lin.weight.detach().clone()
        ob = torch.optim.AdamW(m.parameters(), lr=1e-2)
        oe = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-2)
        g = client.guard._NonFiniteGuard(limit=1)
        x = torch.randn(2, 4)
        x[0, 0] = float("nan")
        m(x).backward()
        self.assertFalse(g.step(m, ob, oe, micro_step=8))
        self.assertEqual(g.skipped, 1)
        self.assertEqual(g.applied, 0)
        self.assertTrue(torch.equal(before, m.lin.weight))


if __name__ == "__main__":
    unittest.main()
