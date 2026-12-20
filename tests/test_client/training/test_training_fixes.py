"""Regression tests for critical client training & v2 module bug fixes."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the stdlib-only CI job
    np = None

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.client_files import client_source  # noqa: E402

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if np is not None:
    from crowdgpt.ng import diloco  # noqa: E402


@unittest.skipIf(np is None, "numpy is required for the outer-loop tests")
class DilocoOuterOptimizerRegressionTests(unittest.TestCase):
    """OuterOptimizer must match canonical PyTorch Nesterov / heavy-ball SGD."""

    def _reference_sgd(self, grads, *, lr: float, momentum: float, nesterov: bool):
        theta = np.zeros_like(grads[0], dtype=np.float32)
        v = np.zeros_like(grads[0], dtype=np.float32)
        for g in grads:
            v = momentum * v + g
            step = (g + momentum * v) if nesterov else v
            theta = theta - lr * step
        return theta

    def test_nesterov_matches_canonical_velocity_recurrence(self):
        rng = np.random.default_rng(42)
        grads = [rng.standard_normal(16).astype(np.float32) for _ in range(12)]
        opt = diloco.OuterOptimizer(lr=0.7, momentum=0.9, nesterov=True)
        theta = np.zeros(16, dtype=np.float32)
        for g in grads:
            theta = opt.step(theta, g)
        ref = self._reference_sgd(grads, lr=0.7, momentum=0.9, nesterov=True)
        np.testing.assert_allclose(theta, ref, atol=1e-5)

    def test_heavy_ball_matches_canonical_velocity_recurrence(self):
        rng = np.random.default_rng(43)
        grads = [rng.standard_normal(16).astype(np.float32) for _ in range(12)]
        opt = diloco.OuterOptimizer(lr=0.5, momentum=0.9, nesterov=False)
        theta = np.zeros(16, dtype=np.float32)
        for g in grads:
            theta = opt.step(theta, g)
        ref = self._reference_sgd(grads, lr=0.5, momentum=0.9, nesterov=False)
        np.testing.assert_allclose(theta, ref, atol=1e-5)

    def test_constant_gradient_accelerates_across_steps(self):
        opt = diloco.OuterOptimizer(lr=0.1, momentum=0.9, nesterov=True)
        theta = np.zeros(1, dtype=np.float32)
        for _ in range(20):
            theta = opt.step(theta, np.array([1.0], dtype=np.float32))
        # Plain SGD moves -2.0; true Nesterov(beta=0.9) compounds > 6x.
        self.assertLess(float(theta[0]), -12.0)


class ClientSourceContractTests(unittest.TestCase):
    """Static checks that run even in stdlib-only CI without torch."""

    @classmethod
    def setUpClass(cls):
        cls.client_src = client_source()
        cls.dust_src = (REPO_ROOT / "crowdgpt/client/training/paradigms/dust.py").read_text(encoding="utf-8")
        cls.mtp_src = (REPO_ROOT / "crowdgpt/client/training/mtp.py").read_text(encoding="utf-8")
        cls.sparse_src = (REPO_ROOT / "crowdgpt/client/transfer/sparse.py").read_text(encoding="utf-8")

    def test_modified_modules_parse_cleanly(self):
        for src in (self.client_src, self.dust_src, self.mtp_src, self.sparse_src):
            ast.parse(src)

    def test_force_head_cpu_is_honored(self):
        self.assertIn("not bool(force_head_cpu)", self.client_src)

    def test_needs_new_subchunk_does_not_force_500_step_overfit(self):
        self.assertNotIn("max(self.STEPS_PER_SUBCHUNK, cover)", self.client_src)

    def test_mtp_receives_loss_scale(self):
        self.assertIn("_add_mtp(model, lo, x, y, loss_scale=ls)", self.client_src)
        self.assertIn("y[:, depth:].to(logits.device)", self.mtp_src)

    def test_offload_adamw_syncs_projected_wte(self):
        self.assertIn("def sync_param(self, param):", self.client_src)
        self.assertIn("ob.sync_param(wte.weight)", self.client_src)

    def test_submit_extra_reports_optimizer_steps_and_honest_schema(self):
        self.assertIn('"deltaSchema": "embproj1" if _beta_step < 1.0 else "plain"', self.client_src)
        self.assertIn('"optimizerSteps": int(nfg.applied)', self.client_src)
        self.assertIn('"accum": int(as_)', self.client_src)

    def test_dust_perturbs_by_sigma(self):
        self.assertIn("_Perturb(layers, noise, +cfg.sigma)", self.dust_src)
        self.assertIn("_Perturb(layers, noise, -cfg.sigma)", self.dust_src)

    def test_sparse_decode_checks_full_header_length(self):
        self.assertIn("if len(raw) < HEADER_BYTES:", self.sparse_src)


try:
    import torch  # noqa: E402
    import torch.nn as nn  # noqa: E402
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch required for runtime optimizer/guard tests")
class ClientTorchRuntimeTests(unittest.TestCase):
    def test_build_optimizers_excludes_1d_and_wte_from_weight_decay(self):
        import client

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.wte = nn.Embedding(16, 8)
                self.ln = nn.LayerNorm(8)
                self.fc = nn.Linear(8, 8, bias=False)
                self.engram = nn.Module()
                self.engram.table = nn.Embedding(8, 8, sparse=True)

        m = TinyModel()
        ob, _oe = client.adamw._build_optimizers(m, lr=1e-4, force_mode="adamw32")
        decay_ids, nodecay_ids = set(), set()
        for opt in ob.opts:
            for g in opt.param_groups:
                target = decay_ids if g["weight_decay"] > 0 else nodecay_ids
                for p in g["params"]:
                    target.add(id(p))
        self.assertIn(id(m.fc.weight), decay_ids)
        self.assertIn(id(m.wte.weight), nodecay_ids)
        self.assertIn(id(m.ln.weight), nodecay_ids)
        self.assertIn(id(m.ln.bias), nodecay_ids)

    def test_rescale_partial_grads_restores_mean_scale(self):
        import client

        m = nn.Linear(4, 4, bias=False)
        m.weight.grad = torch.ones_like(m.weight) * 0.25  # 2 of 8 micro-steps
        client.gradients._rescale_partial_grads(m, accum_target=8, accum_count=2)
        self.assertTrue(torch.allclose(m.weight.grad, torch.ones_like(m.weight)))

    def test_engram_grads_finite_catches_sparse_nan(self):
        import client

        m = nn.Module()
        m.engram = nn.Module()
        m.engram.table = nn.Embedding(8, 4, sparse=True)
        idx = torch.tensor([1, 2])
        loss = m.engram.table(idx).sum()
        loss.backward()
        self.assertTrue(client.gradients._engram_grads_finite(m))
        m.engram.table.weight.grad._values()[0, 0] = float("nan")
        self.assertFalse(client.gradients._engram_grads_finite(m))


if __name__ == "__main__":
    unittest.main()
