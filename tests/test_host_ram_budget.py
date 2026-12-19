"""Host-RAM guardrail: footprint accounting, ladder refusal, offload gate, RSS.

Run:  python3 -m unittest tests.test_host_ram_budget -v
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

GIB = 1024 ** 3
HEAD = client.VOCAB_SIZE * client.DIM


class _StubModel:
    """Placement attributes DegradeLadder/_model_host_ram_bytes read."""

    def __init__(self, head_on_gpu=True, gpu_layers=client.N_LAYERS, backend_name="CUDA"):
        self.head_on_gpu = head_on_gpu
        self.gpu_layers = gpu_layers
        self.backend_name = backend_name
        self.main_device = torch.device("cuda", 0)
        self.accel_device = self.main_device
        self.loss_chunk_hint = 256
        self.optim_offload = False
        self.engram_on_gpu = False
        self.calls = []

    def force_head_cpu(self):
        self.calls.append(("force_head_cpu",))
        self.head_on_gpu = False

    def set_gpu_layers(self, n):
        self.calls.append(("set_gpu_layers", n))
        self.gpu_layers = n
        if n < client.N_LAYERS:
            self.head_on_gpu = False

    def to_cpu_only(self):
        self.calls.append(("to_cpu_only",))
        self.head_on_gpu = False
        self.gpu_layers = 0
        self.main_device = torch.device("cpu")


class _Emit:
    def __init__(self):
        self.events = []

    def __call__(self, kind, data=None):
        self.events.append((kind, data))

    def text(self):
        return "\n".join(str(d) for _, d in self.events)


class FootprintTest(unittest.TestCase):
    def test_streamed_costs_more_host_ram_than_resident(self):
        resident = client._host_ram_footprint_bytes(True, client.N_LAYERS)
        streamed = client._host_ram_footprint_bytes(False, 0)
        self.assertGreater(streamed, resident)
        # Every streamed dense param pays weights+grads+moments (16 B) on the host.
        self.assertEqual(streamed - resident, client._dense_param_count() * 16)

    def test_head_on_cpu_alone_costs_16_bytes_per_param(self):
        on_gpu = client._host_ram_footprint_bytes(True, client.N_LAYERS)
        head_cpu = client._host_ram_footprint_bytes(False, client.N_LAYERS)
        self.assertEqual(head_cpu - on_gpu, HEAD * 16)

    def test_offload_counts_resident_params_on_host(self):
        plain = client._host_ram_footprint_bytes(True, client.N_LAYERS)
        offloaded = client._host_ram_footprint_bytes(True, client.N_LAYERS, optim_offload=True)
        self.assertEqual(offloaded - plain, client._dense_param_count() * 16)

    def test_engram_off_saves_table_moments_and_flat(self):
        on = client._host_ram_footprint_bytes(False, 0, engram_active=True)
        off = client._host_ram_footprint_bytes(False, 0, engram_active=False)
        self.assertEqual(on - off, client.EXPECTED_ENGRAM_BYTES + client.EXPECTED_ENGRAM_SIZE * 12)

    def test_unified_counts_resident_params_on_host(self):
        discrete = client._host_ram_footprint_bytes(True, client.N_LAYERS)
        unified = client._host_ram_footprint_bytes(True, client.N_LAYERS, unified=True)
        self.assertEqual(unified - discrete, client._dense_param_count() * 16)


class FitsTest(unittest.TestCase):
    def test_only_the_unallocated_rest_must_fit(self):
        total = 10 * GIB
        now = 4 * GIB
        # 6 GiB still to allocate; 9 GiB available with the default 2 GiB reserve fits.
        self.assertTrue(client._host_ram_fits(total, allocated_now=now, avail=9 * GIB))
        # 7 GiB available leaves 5 GiB, short of the 6 GiB still needed.
        self.assertFalse(client._host_ram_fits(total, allocated_now=now, avail=7 * GIB))

    def test_guard_disabled_always_fits(self):
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HOST_RAM_GUARD": "0"}):
            self.assertFalse(client._host_ram_guard_enabled())
            self.assertTrue(client._host_ram_fits(10 ** 12, avail=0))

    def test_reserve_env_override(self):
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HOST_RAM_RESERVE_GB": "3.5"}):
            self.assertEqual(client._host_ram_reserve_bytes(), int(3.5 * GIB))
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HOST_RAM_RESERVE_GB": "bogus"}):
            self.assertEqual(client._host_ram_reserve_bytes(), int(client.HOST_RAM_RESERVE_GB * GIB))


class LadderGuardTest(unittest.TestCase):
    def test_rungs_that_would_exceed_the_reserve_are_skipped(self):
        model = _StubModel()
        ladder = client.DegradeLadder(model)
        emit = _Emit()
        with mock.patch.object(client, "_available_training_ram", return_value=1 * GIB), \
             mock.patch.object(client, "_clear_accel_cache"):
            self.assertTrue(ladder.step_down(emit))
        # Rungs 1-3 skipped (placement untouched); the loss-chunk rung still applies.
        self.assertEqual(model.calls, [])
        self.assertTrue(model.head_on_gpu)
        self.assertEqual(model.gpu_layers, client.N_LAYERS)
        self.assertEqual(ladder.stage, 4)
        self.assertIn("host-RAM guard", emit.text())

    def test_rung_applies_when_ram_is_plentiful(self):
        model = _StubModel()
        ladder = client.DegradeLadder(model)
        with mock.patch.object(client, "_available_training_ram", return_value=64 * GIB), \
             mock.patch.object(client, "_clear_accel_cache"):
            self.assertTrue(ladder.step_down(_Emit()))
        self.assertEqual(model.calls, [("force_head_cpu",)])
        self.assertFalse(model.head_on_gpu)

    def _rung6_ladder(self):
        model = _StubModel(head_on_gpu=False, gpu_layers=0)
        ladder = client.DegradeLadder(model)
        ladder.stage = 5
        return model, ladder

    def test_rung6_cpu_only_skipped_when_ram_is_short(self):
        model, ladder = self._rung6_ladder()
        emit = _Emit()
        with mock.patch.object(client, "_available_training_ram", return_value=1 * GIB), \
             mock.patch.object(client, "_clear_accel_cache"):
            self.assertFalse(ladder.step_down(emit))
        self.assertNotIn(("to_cpu_only",), model.calls)
        self.assertEqual(model.main_device.type, "cuda")
        self.assertIn("rung 6 (CPU-only) would exceed the RAM reserve", emit.text())

    def test_rung6_cpu_only_applies_when_ram_is_plentiful(self):
        model, ladder = self._rung6_ladder()
        with mock.patch.object(client, "_available_training_ram", return_value=256 * GIB), \
             mock.patch.object(client, "_clear_accel_cache"):
            self.assertTrue(ladder.step_down(_Emit()))
        self.assertIn(("to_cpu_only",), model.calls)


class PostBuildGuardTest(unittest.TestCase):
    """run_single_round_wrapper needs a full round, so check the call site in the source."""

    @classmethod
    def setUpClass(cls):
        import inspect
        cls.src = inspect.getsource(client.run_single_round_wrapper)

    def test_guard_sits_between_model_build_and_first_use(self):
        src = self.src
        build = src.index("model = _build_model(")
        cohort_bs = src.index("Insufficient memory for the required cohort batch size")
        guard = src.index("_host_ram_fits(")
        first_use = src.index("iew = ie.view(")
        self.assertLess(build, cohort_bs)
        self.assertLess(cohort_bs, guard)
        self.assertLess(guard, first_use)
        block = src[cohort_bs:first_use]
        for name in ("_trim_heap()", "_model_host_ram_bytes(", "_host_ram_allocated_now_bytes(",
                     "_available_training_ram()", "Host RAM guard"):
            self.assertIn(name, block)

    def test_guard_warns_but_does_not_abort_after_model_build(self):
        src = self.src
        block = src[src.index("_host_ram_fits("):src.index("iew = ie.view(")]
        self.assertNotIn("raise CohortAbort(", block)
        self.assertIn("continuing because the model is already built", block)
        self.assertNotIn("if cohort_mode:", block)


class OffloadGateTest(unittest.TestCase):
    def _ok(self, avail_gib):
        with mock.patch.object(client, "_predict_optim", return_value="adamw32"), \
             mock.patch.object(client, "_available_training_ram", return_value=int(avail_gib * GIB)), \
             mock.patch.dict(client.os.environ, {"CROWDGPT_OPTIM_OFFLOAD": "auto"}):
            return client._optim_offload_ok("CUDA", torch.device("cuda", 0), None)

    def test_gate_charges_worst_case_engram_moments(self):
        need = (client._optim_offload_host_bytes()
                + (client.EXPECTED_ENGRAM_SIZE * 8 if client.ENGRAM_ACTIVE else 0)
                + int(client.OFFLOAD_HOST_MARGIN_GB * GIB))
        self.assertFalse(self._ok(need / GIB - 1))
        self.assertTrue(self._ok(need / GIB + 1))


class RssTest(unittest.TestCase):
    def test_rss_reports_on_any_platform_with_psutil(self):
        try:
            import psutil  # noqa: F401
        except ImportError:
            self.skipTest("needs psutil")
        self.assertGreater(client._rss_gb(), 0.0)



class CompileProbeTest(unittest.TestCase):
    def test_inductor_skipped_without_triton_on_cuda(self):
        import importlib.util
        import types
        if importlib.util.find_spec("triton") is not None:
            self.skipTest("triton installed; probe would not skip")
        block = mock.Mock()
        model = types.SimpleNamespace(
            blocks=[block], main_device=torch.device("cuda", 0), gpu_layer_set={0})
        with mock.patch.object(client, "_compile_backend", return_value="inductor"):
            self.assertFalse(client._apply_block_compile(model, 1, 16))
        block.compile.assert_not_called()
        self.assertEqual(model._compile_status, "off (no triton)")

class AllocatorConfTest(unittest.TestCase):
    def test_expandable_segments_off_on_rocm(self):
        # Fresh-interpreter check: client.py sets the allocator conf at import,
        # before any CUDA allocation in this process could mask the default.
        import subprocess
        code = ("import client, os, torch;"
                "print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF',''));"
                "print(os.environ.get('PYTORCH_ALLOC_CONF',''));"
                "print('hip' if getattr(torch.version,'hip',None) else 'nohip')")
        env = {k: v for k, v in client.os.environ.items()
               if k not in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=str(Path(client.__file__).resolve().parent), env=env, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        cuda_conf, alloc_conf, flavor = r.stdout.strip().splitlines()[-3:]
        want = "expandable_segments:False" if flavor == "hip" else "expandable_segments:True"
        self.assertEqual(cuda_conf, want)
        self.assertEqual(alloc_conf, want)
if __name__ == "__main__":
    unittest.main()
