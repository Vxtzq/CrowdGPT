"""torch.compile on the MPS trunk is gated and compiles run_blocks, not forward_features.

Compiling forward_features recompiled per batch: the engram lookup's torch.unique
has a data-dependent output size, so Dynamo specializes on it (observed as a
multi-minute stall with unique_graphs climbing on an M1 Max). run_blocks has fixed
shapes and compiled once (unique_graphs: 1).

Run:  python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import client  # noqa: E402


class FakeModel:
    def __init__(self, use_ckpt=False, gpu_layers=None):
        self.use_ckpt = use_ckpt
        self.gpu_layers = client.N_LAYERS if gpu_layers is None else gpu_layers
        self.run_blocks = lambda x: x
        self.forward_features = lambda x: x


def maybe_compile(model, backend="MPS", env=None):
    with mock.patch.dict("os.environ", env or {}, clear=False), \
         mock.patch.object(torch, "compile", side_effect=lambda fn, **kw: ("compiled", fn, kw)) as comp:
        client._maybe_compile(model, backend)
    return comp


class CompileGateTest(unittest.TestCase):
    def test_compiles_run_blocks_on_mps(self):
        m = FakeModel()
        comp = maybe_compile(m, env={"CROWDBPT_COMPILE": "1"})
        self.assertEqual(comp.call_count, 1)
        obj = m.run_blocks
        self.assertEqual(obj[0], "compiled")
        self.assertEqual(obj[2], {"dynamic": False})

    def test_forward_features_is_never_compiled(self):
        m = FakeModel()
        before = m.forward_features
        maybe_compile(m, env={"CROWDBPT_COMPILE": "1"})
        self.assertIs(m.forward_features, before)

    def test_env_opt_out(self):
        self.assertEqual(maybe_compile(FakeModel(), env={"CROWDBPT_COMPILE": "0"}).call_count, 0)

    def test_other_backends_are_left_alone(self):
        self.assertEqual(maybe_compile(FakeModel(), backend="CUDA", env={"CROWDBPT_COMPILE": "1"}).call_count, 0)
        self.assertEqual(maybe_compile(FakeModel(), backend="CPU", env={"CROWDBPT_COMPILE": "1"}).call_count, 0)

    def test_checkpointing_keeps_eager(self):
        # Recompute already trades memory for time; the compiled graph holds
        # activations live and could undo it.
        self.assertEqual(maybe_compile(FakeModel(use_ckpt=True), env={"CROWDBPT_COMPILE": "1"}).call_count, 0)

    def test_streamed_layers_keep_eager(self):
        m = FakeModel(gpu_layers=client.N_LAYERS - 1)
        self.assertEqual(maybe_compile(m, env={"CROWDBPT_COMPILE": "1"}).call_count, 0)

    def test_compile_failure_falls_back_to_eager(self):
        m = FakeModel()
        with mock.patch.dict("os.environ", {"CROWDBPT_COMPILE": "1"}, clear=False), \
             mock.patch.object(torch, "compile", side_effect=RuntimeError("dynamo unavailable")):
            logs = []
            client._maybe_compile(m, "MPS", emit=lambda kind, msg: logs.append(msg))
        self.assertTrue(any("skipped" in str(x) for x in logs))
        self.assertTrue(callable(m.run_blocks))


if __name__ == "__main__":
    unittest.main()
