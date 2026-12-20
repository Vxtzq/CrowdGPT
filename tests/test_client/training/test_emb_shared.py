"""The wte shared-component projection must run on every backend, MPS included.

MPS has no float64, so `_wte_row_mean` may not accumulate in fp64 there.

Run:  python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402


def _model():
    m = torch.nn.Module()
    m.wte = torch.nn.Embedding(64, 8)
    return m


@unittest.skipUnless(torch.backends.mps.is_available(), "needs an MPS device")
class WteSharedMpsTest(unittest.TestCase):
    def test_row_mean_uses_a_dtype_mps_supports(self):
        m = _model().to("mps")
        got = client.projection._wte_row_mean(m)
        torch.mps.synchronize()
        self.assertEqual(got.device.type, "mps")
        want = m.wte.weight.detach().float().mean(0)
        self.assertTrue(torch.allclose(got.float(), want, atol=1e-6))

    def test_project_step_runs_on_mps(self):
        m = _model().to("mps")
        m0 = client.projection._wte_row_mean(m).clone()
        with torch.no_grad():
            m.wte.weight[0] += 1.0
        before = client.projection._wte_row_mean(m).clone()
        client.projection._wte_project_step(m, m0, beta=0.5)
        torch.mps.synchronize()
        after = client.projection._wte_row_mean(m)
        # Only beta of the step's shared component is kept.
        self.assertTrue(torch.allclose(before - after, (before - m0) * 0.5, atol=1e-5))


class WteSharedCpuTest(unittest.TestCase):
    def test_row_mean_is_the_column_mean(self):
        m = _model()
        got = client.projection._wte_row_mean(m)
        want = m.wte.weight.detach().double().mean(0)
        self.assertTrue(torch.allclose(got.float().cpu(), want.float().cpu(), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
