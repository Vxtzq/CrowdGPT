"""Host-RAM guardrail: footprint accounting, ladder refusal, offload gate, RSS.

Run:  python3 -m unittest tests.test_host_ram_budget -v
"""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

GIB = 1024 ** 3
HEAD = client.config.VOCAB_SIZE * client.config.DIM


class _StubModel:
    """Placement attributes DegradeLadder/_model_host_ram_bytes read."""

    def __init__(self, head_on_gpu=True, gpu_layers=client.config.N_LAYERS, backend_name="CUDA"):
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
        if n < client.config.N_LAYERS:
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
        resident = client.offload_plan._host_ram_footprint_bytes(True, client.config.N_LAYERS)
        streamed = client.offload_plan._host_ram_footprint_bytes(False, 0)
        self.assertGreater(streamed, resident)
        # Every streamed dense param pays weights+grads+moments (16 B) on the host.
        self.assertEqual(streamed - resident, client.offload_plan._dense_param_count() * 16)

    def test_head_on_cpu_alone_costs_16_bytes_per_param(self):
        on_gpu = client.offload_plan._host_ram_footprint_bytes(True, client.config.N_LAYERS)
        head_cpu = client.offload_plan._host_ram_footprint_bytes(False, client.config.N_LAYERS)
        self.assertEqual(head_cpu - on_gpu, HEAD * 16)

    def test_offload_counts_resident_params_on_host(self):
        plain = client.offload_plan._host_ram_footprint_bytes(True, client.config.N_LAYERS)
        offloaded = client.offload_plan._host_ram_footprint_bytes(True, client.config.N_LAYERS, optim_offload=True)
        self.assertEqual(offloaded - plain, client.offload_plan._dense_param_count() * 16)

    def test_engram_off_saves_table_moments_and_flat(self):
        on = client.offload_plan._host_ram_footprint_bytes(False, 0, engram_active=True)
        off = client.offload_plan._host_ram_footprint_bytes(False, 0, engram_active=False)
        self.assertEqual(on - off, client.config.EXPECTED_ENGRAM_BYTES + client.config.EXPECTED_ENGRAM_SIZE * 12)

    def test_unified_counts_resident_params_on_host(self):
        discrete = client.offload_plan._host_ram_footprint_bytes(True, client.config.N_LAYERS)
        unified = client.offload_plan._host_ram_footprint_bytes(True, client.config.N_LAYERS, unified=True)
        self.assertEqual(unified - discrete, client.offload_plan._dense_param_count() * 16)

    def test_v17_footprint_uses_v17_head_and_20_blocks(self):
        v17_cfg = {
            "architecture": "CrowdV17",
            "dim": 1536,
            "vocabSize": 65536,
            "mlpHidden": 4352,
            "numEntryLayers": 6,
            "numCoreLayers": 8,
            "numExitLayers": 6,
            "engramBuckets": 683593,
            "engramDim": 512,
            "mtpWeight": 0.2,
            "weightTying": True,
        }
        on_gpu = client.offload_plan._host_ram_footprint_bytes(True, 20, model_cfg=v17_cfg)
        head_cpu = client.offload_plan._host_ram_footprint_bytes(False, 20, model_cfg=v17_cfg)
        # v1.7 head is 65536 * 1536 = 100,663,296 params (~1.50 GiB at 16 B/param), not v1.6's 3.47 GiB.
        self.assertEqual(head_cpu - on_gpu, 65536 * 1536 * 16)
        self.assertLess((head_cpu - on_gpu) / GIB, 1.6)
        # Fully resident v1.7 model (20/20 blocks + head) has zero CPU dense blocks (no 4 phantom v1.6 blocks).
        alloc_now = client.offload_plan._host_ram_allocated_now_bytes(True, 20, model_cfg=v17_cfg, engram_active=False)
        spec = client.offload_plan._host_ram_spec(v17_cfg)
        self.assertEqual(alloc_now, spec["model_flat_bytes"])

    def test_v17_ladder_rung1_fits_when_host_ram_allows_1_5_gib_but_not_3_5_gib(self):
        v17_cfg = {"architecture": "CrowdV17", "dim": 1536, "vocabSize": 65536, "mlpHidden": 4352,
                   "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6}
        model = _StubModel(head_on_gpu=True, gpu_layers=20)
        model._is_crowd_v17 = True
        model.model_cfg = v17_cfg
        model.blocks = [None] * 20
        ladder = client.degrade_ladder.DegradeLadder(model)
        # 4 GiB available - 2 GiB default reserve = 2 GiB headroom: fits v1.7 head (1.50 GiB), not v1.6 (3.47 GiB).
        with mock.patch.object(client.offload_plan, "_available_training_ram", return_value=4 * GIB), \
             mock.patch.object(client.accel, "_clear_accel_cache"):
            self.assertTrue(ladder.step_down(_Emit()))
        self.assertEqual(model.calls, [("force_head_cpu",)])
        self.assertFalse(model.head_on_gpu)

    def test_v17_decide_uses_v17_placement_and_20_layer_log(self):
        for v17_cfg in (
            {"architecture": "CrowdV17", "dim": 1536, "vocabSize": 65536, "mlpHidden": 4352,
             "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6},
            {"architecture": "CrowdV17"},
        ):
            with self.subTest(cfg_keys=sorted(v17_cfg)):
                emit = _Emit()
                with mock.patch.object(client.optim_capability, "_predict_optim", return_value="adamw32"), \
                     mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB), \
                     mock.patch.object(client.placement, "_placement_budget_gb", return_value=8.0), \
                     mock.patch.dict(client.os.environ, {"CROWDGPT_OPTIM_OFFLOAD": "auto"}):
                    offload = client.offload_plan.decide("CUDA", torch.device("cuda", 0), "adamw32", 2, 4096, 2, emit, model_cfg=v17_cfg)
                self.assertTrue(offload)
                self.assertIn("/20", emit.text())
                self.assertNotIn("/24", emit.text())

    def test_v17_batch_sizing_uses_actual_mtp_and_engram_proj_size(self):
        v17_cfg = {"architecture": "CrowdV17", "dim": 1536, "vocabSize": 65536, "mlpHidden": 4352,
                   "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
                   "engramBuckets": 683593, "engramDim": 512, "mtpWeight": 0.2, "weightTying": True}
        with_extra = client.batch_sizing.estimate_vram_bytes_v17(1, 4096, u8=True, model_cfg=v17_cfg)
        no_extra_cfg = {**v17_cfg, "mtpWeight": 0.0, "engramBuckets": 0}
        without_extra = client.batch_sizing.estimate_vram_bytes_v17(1, 4096, u8=True, model_cfg=no_extra_cfg)
        # Exact CrowdV17 extra params: MTP (2 * 1536^2 + 3 * 1536) + Engram dense (512 + 512 * 1536 + 1)
        # = 5,510,145 params * 10 B/param (fp32 + grad + 8bit Adam).
        self.assertEqual(
            with_extra - without_extra,
            ((2 * 1536 * 1536 + 3 * 1536) + (512 + 512 * 1536 + 1)) * 10,
        )


class FitsTest(unittest.TestCase):
    def test_only_the_unallocated_rest_must_fit(self):
        total = 10 * GIB
        now = 4 * GIB
        # 6 GiB still to allocate; 9 GiB available with the default 2 GiB reserve fits.
        self.assertTrue(client.offload_plan._host_ram_fits(total, allocated_now=now, avail=9 * GIB))
        # 7 GiB available leaves 5 GiB, short of the 6 GiB still needed.
        self.assertFalse(client.offload_plan._host_ram_fits(total, allocated_now=now, avail=7 * GIB))

    def test_guard_disabled_always_fits(self):
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HOST_RAM_GUARD": "0"}):
            self.assertFalse(client.offload_plan._host_ram_guard_enabled())
            self.assertTrue(client.offload_plan._host_ram_fits(10 ** 12, avail=0))

    def test_reserve_env_override(self):
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HOST_RAM_RESERVE_GB": "3.5"}):
            self.assertEqual(client.offload_plan._host_ram_reserve_bytes(), int(3.5 * GIB))
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HOST_RAM_RESERVE_GB": "bogus"}):
            self.assertEqual(client.offload_plan._host_ram_reserve_bytes(), int(client.config.HOST_RAM_RESERVE_GB * GIB))


class LadderGuardTest(unittest.TestCase):
    def test_rungs_that_would_exceed_the_reserve_are_skipped(self):
        model = _StubModel()
        ladder = client.degrade_ladder.DegradeLadder(model)
        emit = _Emit()
        with mock.patch.object(client.offload_plan, "_available_training_ram", return_value=1 * GIB), \
             mock.patch.object(client.accel, "_clear_accel_cache"):
            self.assertTrue(ladder.step_down(emit))
        # Rungs 1-3 skipped (placement untouched); the loss-chunk rung still applies.
        self.assertEqual(model.calls, [])
        self.assertTrue(model.head_on_gpu)
        self.assertEqual(model.gpu_layers, client.config.N_LAYERS)
        self.assertEqual(ladder.stage, 4)
        self.assertIn("host-RAM guard", emit.text())

    def test_rung_applies_when_ram_is_plentiful(self):
        model = _StubModel()
        ladder = client.degrade_ladder.DegradeLadder(model)
        with mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB), \
             mock.patch.object(client.accel, "_clear_accel_cache"):
            self.assertTrue(ladder.step_down(_Emit()))
        self.assertEqual(model.calls, [("force_head_cpu",)])
        self.assertFalse(model.head_on_gpu)

    def _last_rung(self, avail_gib):
        model = _StubModel(head_on_gpu=False, gpu_layers=0)
        ladder = client.degrade_ladder.DegradeLadder(model)
        ladder.stage = 5                                     # rungs 1-5 already taken
        emit = _Emit()
        with mock.patch.object(client.offload_plan, "_available_training_ram", return_value=int(avail_gib * GIB)), \
             mock.patch.object(client.accel, "_clear_accel_cache"):
            stepped = ladder.step_down(emit)
        return model, stepped, emit

    def test_cpu_only_rung_is_skipped_when_it_would_exceed_the_reserve(self):
        model, stepped, emit = self._last_rung(1)
        self.assertFalse(stepped)                            # nothing left to try: the round gives up
        self.assertNotIn(("to_cpu_only",), model.calls)
        self.assertIn("rung 6 (CPU-only) would exceed the RAM reserve", emit.text())

    def test_cpu_only_rung_applies_when_ram_is_plentiful(self):
        model, stepped, _ = self._last_rung(256)
        self.assertTrue(stepped)
        self.assertEqual(model.calls, [("to_cpu_only",)])


class PostBuildGuardTest(unittest.TestCase):
    """run_single_round_wrapper needs a full round, so check the call site in the source."""

    @classmethod
    def setUpClass(cls):
        import inspect
        cls.src = inspect.getsource(client.rounds.run_single_round_wrapper)

    def test_guard_sits_between_model_build_and_first_use(self):
        src = self.src
        build = src.index("model_build.build_with_oom_retry(")
        guard = src.index("offload_plan._host_ram_fits(")
        first_use = src.index("iew = ie.view(")
        self.assertLess(build, guard)
        self.assertLess(guard, first_use)
        block = src[build:first_use]
        for name in ("heap._trim_heap()", "offload_plan._model_host_ram_bytes(",
                     "offload_plan._host_ram_allocated_now_bytes(", "offload_plan._available_training_ram()",
                     "Host RAM guard"):
            self.assertIn(name, block)

    def test_guard_warns_but_does_not_abort_after_model_build(self):
        src = self.src
        block = src[src.index("offload_plan._host_ram_fits("):src.index("iew = ie.view(")]
        self.assertNotIn("raise errors.CohortAbort(", block)
        self.assertIn("continuing because the model is already built", block)
        self.assertNotIn("if cohort_mode:", block)


class OffloadGateTest(unittest.TestCase):
    def _ok(self, avail_gib):
        with mock.patch.object(client.optim_capability, "_predict_optim", return_value="adamw32"), \
             mock.patch.object(client.offload_plan, "_available_training_ram", return_value=int(avail_gib * GIB)), \
             mock.patch.dict(client.os.environ, {"CROWDGPT_OPTIM_OFFLOAD": "auto"}):
            return client.offload_plan._optim_offload_ok("CUDA", torch.device("cuda", 0), None)

    def test_gate_charges_worst_case_engram_moments(self):
        need = (client.offload_plan._optim_offload_host_bytes()
                + (client.config.EXPECTED_ENGRAM_SIZE * 8 if client.config.ENGRAM_ACTIVE else 0)
                + int(client.config.OFFLOAD_HOST_MARGIN_GB * GIB))
        self.assertFalse(self._ok(need / GIB - 1))
        self.assertTrue(self._ok(need / GIB + 1))


class RssTest(unittest.TestCase):
    def test_rss_reports_on_any_platform_with_psutil(self):
        try:
            import psutil  # noqa: F401
        except ImportError:
            self.skipTest("needs psutil")
        self.assertGreater(client.heap._rss_gb(), 0.0)



class CompileProbeTest(unittest.TestCase):
    def test_inductor_skipped_without_triton_on_cuda(self):
        import importlib.util
        import types
        if importlib.util.find_spec("triton") is not None:
            self.skipTest("triton installed; probe would not skip")
        block = mock.Mock()
        model = types.SimpleNamespace(
            blocks=[block], main_device=torch.device("cuda", 0), gpu_layer_set={0})
        with mock.patch.object(client.compiling, "_compile_backend", return_value="inductor"):
            self.assertFalse(client.compiling._apply_block_compile(model, 1, 16))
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


class ReplicaHostRamTests(unittest.TestCase):
    """Host RAM a second local GPU needs, checked after the primary's optimizer is built."""
    CFG = {"architecture": "CrowdV17", "modelVersion": "v1.7"}

    def _primary(self, *, gpu_layers=20, head_on_gpu=True, engram_on_gpu=False, optim_offload=True):
        return types.SimpleNamespace(
            head_on_gpu=head_on_gpu, gpu_layers=gpu_layers, engram_on_gpu=engram_on_gpu,
            optim_offload=optim_offload, backend_name="CUDA", model_cfg=self.CFG, _is_crowd_v17=True,
            main_device=types.SimpleNamespace(type="cuda", index=0))

    def _need(self, primary, **kw):
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True):
            return client.offload_plan._replica_host_ram_bytes(primary, **kw)

    def test_offload_counts_only_the_moments_still_to_come(self):
        spec = client.offload_plan._host_ram_spec(self.CFG)
        # Primary: 8 B/param of Adam moments + 8 B/entry of engram moments. Replica: its engram table.
        self.assertEqual(self._need(self._primary()), spec["dense_params"] * 8 + spec["engram_size"] * (8 + 4))

    def test_v17_offload_needs_about_11_gib_with_the_reserve(self):
        # Counting the primary's optimizer again for the replica used to ask for ~16 GiB here.
        need = self._need(self._primary()) + 2 * GIB
        self.assertLess(need, 12 * GIB)
        self.assertGreater(need, 10 * GIB)

    def test_without_offload_a_resident_replica_needs_only_the_engram(self):
        spec = client.offload_plan._host_ram_spec(self.CFG)
        self.assertEqual(self._need(self._primary(optim_offload=False)), spec["engram_size"] * (8 + 4))
        self.assertEqual(self._need(self._primary(optim_offload=False, engram_on_gpu=True)), 0)

    def test_cpu_blocks_count_for_primary_and_replica(self):
        spec = client.offload_plan._host_ram_spec(self.CFG)
        kw = dict(optim_offload=False, engram_on_gpu=True)
        need = self._need(self._primary(gpu_layers=10, **kw))
        # Primary: grads + moments (12 B/param). Replica: weights + grads (8 B/param), no optimizer.
        self.assertEqual(need, 10 * spec["per_block"] * (12 + 8))
        # A replica built earlier still has its grads to allocate.
        more = self._need(self._primary(gpu_layers=10, **kw), built_replicas=1)
        self.assertEqual(more - need, 10 * spec["per_block"] * 4)
