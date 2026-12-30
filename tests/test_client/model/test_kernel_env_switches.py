"""The per-kernel on/off variables accept the same words as CROWDGPT_CUDA_KERNELS.

1/true/yes/on and 0/false/no/off both work, so CROWDGPT_GDN_CUDA=off really turns the kernel off.

Run:  python3 -m unittest discover -s tests -v
"""
import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

SWITCHES = {
    "deltanet_cuda": "CROWDGPT_GDN_CUDA",
    "deltanet_metal": "CROWDGPT_GDN_METAL",
    "engram_cuda": "CROWDGPT_ENGRAM_CUDA",
    "linear_cuda": "CROWDGPT_LINEAR_CUDA",
    "qk_norm_rope_cuda": "CROWDGPT_QK_ROPE_CUDA",
    "rmsnorm_cuda": "CROWDGPT_RMSNORM_CUDA",
    "swiglu_cuda": "CROWDGPT_LEAN_SWIGLU_CUDA",
    "swiglu_metal": "CROWDGPT_LEAN_SWIGLU_METAL",
    "vocab_head_cuda": "CROWDGPT_VOCAB_HEAD_CUDA",
}


class KernelSwitchTests(unittest.TestCase):
    def test_off_words_disable_and_unset_keeps_the_kernel_on(self):
        for name, var in SWITCHES.items():
            mod = importlib.import_module(f"crowdgpt.client.model.{name}")
            for raw, disabled in ((None, False), ("1", False), ("on", False), ("0", True), ("false", True),
                                  ("no", True), ("off", True), ("OFF", True)):
                with self.subTest(var=var, raw=raw), mock.patch.dict(os.environ):
                    os.environ.pop(var, None)
                    if raw is not None:
                        os.environ[var] = raw
                    self.assertIs(mod._env_disabled(), disabled)

    def test_gdn_fp32_accepts_on(self):
        from crowdgpt.client.model import deltanet_cuda
        for raw, forced in ((None, False), ("1", True), ("on", True), ("true", True), ("0", False), ("off", False)):
            with self.subTest(raw=raw), mock.patch.dict(os.environ):
                os.environ.pop("CROWDGPT_GDN_CUDA_FP32", None)
                if raw is not None:
                    os.environ["CROWDGPT_GDN_CUDA_FP32"] = raw
                self.assertIs(deltanet_cuda._fp32_forced(), forced)

    def test_bmm_head_metal_accepts_the_same_off_words(self):
        from crowdgpt.client.model import vocab_head_metal
        dev = mock.Mock(type="mps")
        h = mock.Mock(device=dev, dtype=torch.float32)
        w = mock.Mock(device=dev, dtype=torch.float32, ndim=2, shape=(65536, 1536))
        with mock.patch.object(vocab_head_metal, "_VOCAB_HEAD_METAL_OK", True):
            for raw, on in ((None, True), ("1", True), ("on", True), ("0", False), ("false", False),
                            ("no", False), ("off", False), ("OFF", False)):
                with self.subTest(raw=raw), mock.patch.dict(os.environ):
                    os.environ.pop("CROWDGPT_BMM_HEAD_METAL", None)
                    if raw is not None:
                        os.environ["CROWDGPT_BMM_HEAD_METAL"] = raw
                    self.assertIs(vocab_head_metal.can_use(h, w), on)


class RocmSdpaSwitchTests(unittest.TestCase):
    def setUp(self):
        client.kernel_select._reset_attention_choice()
        env = mock.patch.dict(os.environ); env.start(); self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_ROCM_SDPA", None)
        self.addCleanup(client.kernel_select._reset_attention_choice)

    def test_false_and_off_turn_sdpa_off_and_unset_keeps_the_arch_default(self):
        dev = torch.device("cuda", 0)
        with mock.patch.object(torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client.kernels, "_ROCM_SDPA_DEFAULT", "1"), \
                mock.patch.object(client.kernels, "_rocm_gfx", return_value="gfx1102"):
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["sdpa", "chunked"])
            for raw in ("0", "false", "no", "off"):
                os.environ["CROWDGPT_ROCM_SDPA"] = raw
                self.assertEqual(client.kernel_select._attn_default_order(dev), ["chunked"], raw)
            for raw in ("1", "true", "on"):
                os.environ["CROWDGPT_ROCM_SDPA"] = raw
                self.assertEqual(client.kernel_select._attn_default_order(dev), ["sdpa", "chunked"], raw)


if __name__ == "__main__":
    unittest.main()
