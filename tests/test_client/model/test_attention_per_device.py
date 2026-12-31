"""Attention choices follow the card, the length, the dtype and the shape they run at.

Standard library only. The client is imported through the torch stubs in support.stub_client.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from support import stub_client as base

client = base.client
ks = client.kernel_select
kernels = client.kernels


def _cuda(index):
    return SimpleNamespace(type="cuda", index=index)


class _Clean(unittest.TestCase):
    def setUp(self):
        ks._reset_attention_choice()
        self.addCleanup(ks._reset_attention_choice)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start(); self.addCleanup(env.stop)
        for k in ("CROWDGPT_ATTN", "CROWDGPT_ROCM_SDPA", "CROWDGPT_ATTN_CHUNK"):
            os.environ.pop(k, None)
        names = ("_ROCM_GFX", "_ROCM_GFX_DEVICE", "_ROCM_SDPA_DEFAULT", "_ROCM_SDPA_DEVICE",
                 "_ROCM_CHUNK_CS", "_ROCM_CHUNK_DEVICE")
        saved = {n: getattr(kernels, n) for n in names}
        saved_dev = client.device_state.train_device
        saved_low = client.device_state.low_vram_device

        def restore():
            for n, v in saved.items(): setattr(kernels, n, v)
            client.device_state.train_device = saved_dev
            client.device_state.low_vram_device = saved_low
        self.addCleanup(restore)
        for n in names: setattr(kernels, n, None)
        client.device_state.low_vram_device = None


class RocmReplicaArchTests(_Clean):
    """A replica card gets the defaults of its own arch, not the primary's."""

    def setUp(self):
        super().setUp()
        arches = {0: "gfx1030:xnack-", 1: "gfx1100"}
        cuda = SimpleNamespace(current_device=lambda: 0,
                               get_device_properties=lambda idx=0: SimpleNamespace(gcnArchName=arches[idx]))
        p = mock.patch.object(client.torch, "cuda", cuda); p.start(); self.addCleanup(p.stop)
        client.device_state.train_device = _cuda(0)

    def test_helpers_read_the_card_they_are_given(self):
        self.assertEqual(kernels._rocm_gfx(_cuda(1)), "gfx1100")
        self.assertEqual(kernels._rocm_sdpa_default(_cuda(1)), "1")
        self.assertEqual(kernels._rocm_chunk_cs(_cuda(1)), 64)
        # The primary keeps its own values, and asking for it by device is the same as not.
        for dev in (None, _cuda(0), SimpleNamespace(type="cuda", index=None)):
            self.assertEqual(kernels._rocm_gfx(dev), "gfx1030")
            self.assertEqual(kernels._rocm_sdpa_default(dev), "0")
            self.assertEqual(kernels._rocm_chunk_cs(dev), 256)
        # The replica's lookups do not touch the primary's cache.
        self.assertEqual(kernels._ROCM_GFX, "gfx1030")
        self.assertEqual(kernels._ROCM_SDPA_DEFAULT, "0")
        self.assertEqual(kernels._ROCM_CHUNK_CS, 256)

    def test_non_cuda_tensors_keep_the_primary_values(self):
        self.assertEqual(kernels._rocm_chunk_cs(SimpleNamespace(type="cpu", index=None)), 256)
        self.assertEqual(kernels._rocm_chunk_cs(SimpleNamespace(type="mps", index=0)), 256)

    def test_chunk_override_applies_to_every_card(self):
        os.environ["CROWDGPT_ATTN_CHUNK"] = "512"
        self.assertEqual(kernels._rocm_chunk_cs(_cuda(1)), 512)
        self.assertEqual(kernels._rocm_chunk_cs(), 512)

    def test_default_order_follows_each_card(self):
        with mock.patch.object(client.torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client.accel, "_is_directml_device", return_value=False):
            self.assertEqual(ks._attn_default_order(_cuda(0)), ["chunked", "sdpa"])
            self.assertEqual(ks._attn_default_order(_cuda(1)), ["sdpa", "chunked"])

    def test_reset_forgets_replica_arches(self):
        kernels._rocm_gfx(_cuda(1))
        self.assertTrue(kernels._ROCM_BY_INDEX)
        ks._reset_attention_choice()
        self.assertEqual(kernels._ROCM_BY_INDEX, {})


class ReselectTests(_Clean):
    """A cached pick is checked again when the length, dtype or shape changes."""

    CPU = SimpleNamespace(type="cpu", index=None)
    FP32 = object()
    BF16 = object()

    def setUp(self):
        super().setUp()
        for target, kw in ((ks, dict(_attn_default_order=mock.Mock(return_value=["sdpa", "sdpa_expanded"]))),
                           (client.accel, dict(_clear_accel_cache=mock.Mock()))):
            for name, value in kw.items():
                p = mock.patch.object(target, name, value); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(client.torch, "float32", self.FP32); p.start(); self.addCleanup(p.stop)
        self.calls = []
        self.fail = set()

    def probe(self, name, device, sl, dtype, timed=False, reps=3, shape=None):
        self.calls.append((name, sl, timed, shape))
        if (name, sl) in self.fail: raise RuntimeError("bad at this length")
        return {"sdpa": 0.02, "sdpa_expanded": 0.01}.get(name, 0.03)

    def select(self, sl, autocast=(False, None), shape=None):
        with mock.patch.object(ks, "_attn_probe", side_effect=self.probe):
            return ks._select_attention(self.CPU, sl, autocast, shape=shape)

    def test_same_length_is_not_probed_again(self):
        self.assertEqual(self.select(64), "sdpa")
        self.assertEqual(self.select(64), "sdpa")
        self.assertEqual(self.calls, [("sdpa", 64, False, (16, 4, 96))])

    def test_new_length_checks_the_pick_and_keeps_it(self):
        self.select(64)
        self.calls.clear()
        self.assertEqual(self.select(128), "sdpa")
        self.assertEqual(self.calls, [("sdpa", 128, False, (16, 4, 96))])
        self.assertEqual(ks._ATTN_REPORT[("cpu", None)]["sl"], 128)
        self.calls.clear()
        self.select(128)
        self.assertEqual(self.calls, [])

    def test_new_length_where_the_pick_fails_selects_again(self):
        self.select(64)
        self.fail.add(("sdpa", 256))
        self.calls.clear()
        self.assertEqual(self.select(256), "sdpa_expanded")
        self.assertEqual([c[0] for c in self.calls], ["sdpa", "sdpa", "sdpa_expanded"])

    def test_demoted_pick_is_kept_when_it_still_passes(self):
        self.select(64)
        ks._attn_demote(self.CPU, "sdpa", RuntimeError("runtime"))
        self.calls.clear()
        self.assertEqual(self.select(128), "sdpa_expanded")
        self.assertEqual(self.calls, [("sdpa_expanded", 128, False, (16, 4, 96))])

    def test_new_dtype_checks_the_pick(self):
        self.select(64)
        self.calls.clear()
        self.assertEqual(self.select(64, (True, self.BF16)), "sdpa")
        self.assertEqual(len(self.calls), 1)

    def test_fastest_times_again_at_a_new_length(self):
        os.environ["CROWDGPT_ATTN"] = "fastest"
        with mock.patch.object(kernels, "_ATTN_FORCEABLE", ("sdpa", "sdpa_expanded")):
            self.assertEqual(self.select(64), "sdpa_expanded")
            self.calls.clear()
            self.select(128)
        self.assertEqual(sorted(c[0] for c in self.calls), ["sdpa", "sdpa_expanded"])
        self.assertTrue(all(c[2] for c in self.calls))

    def test_model_shape_reaches_the_probe_and_the_order(self):
        self.select(64, shape=(8, 2, 128))
        self.assertEqual(self.calls, [("sdpa", 64, False, (8, 2, 128))])
        self.assertEqual(ks._attn_default_order.call_args.args[1], 128)
        self.calls.clear()
        self.select(64)
        self.assertEqual(self.calls, [("sdpa", 64, False, (16, 4, 96))])


class ShapeDefaultsTests(unittest.TestCase):
    def test_v17_shape_uses_the_model_defaults(self):
        self.assertEqual(client.crowd_v17._v17_attn_shape(None), (16, 4, 96))
        self.assertEqual(client.crowd_v17._v17_attn_shape({"headDim": 128, "nKvHeads": 8}), (16, 8, 128))
        self.assertEqual(client.crowd_v17._v17_attn_shape(mock.Mock()), (16, 4, 96))

    def test_mps_default_order_uses_the_given_head_dim(self):
        mps = SimpleNamespace(type="mps", index=0)
        with mock.patch.object(kernels, "_SDPA_GQA", True), mock.patch.object(kernels, "_FLASH_METAL_OK", True), \
                mock.patch.object(kernels, "_MLX_METAL_OK", False), \
                mock.patch.object(client.accel, "_is_directml_device", return_value=False), \
                mock.patch.object(client.device_state, "low_vram_device", None):
            self.assertEqual(ks._attn_default_order(mps)[0], "flash_metal")
            self.assertEqual(ks._attn_default_order(mps, 128), ["sdpa_chunkbwd", "sdpa", "sdpa_expanded"])


if __name__ == "__main__":
    unittest.main()
