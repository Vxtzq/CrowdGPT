"""Tests for zero-dependency CUDA/PTX Crowd-v1.7 kernels and CUDA checkpoint planning."""
import gc
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402
from crowdgpt.client.model import (  # noqa: E402
    crowd_v17,
    cuda_rtc,
    deltanet_cuda,
    engram_cuda,
    linear_cuda,
    qk_norm_rope_cuda,
    rmsnorm_cuda,
    swiglu_cuda,
    vocab_head_cuda,
)

def _probe_has_cuda_rtc():
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None) is None):
        return False
    with mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "1"}):
        return bool(cuda_rtc.is_available(torch.device("cuda:0")))


_HAS_CUDA_RTC = _probe_has_cuda_rtc()
_ON_CUDA = unittest.skipUnless(_HAS_CUDA_RTC, "needs NVIDIA CUDA with NVRTC + libcuda")


def _rel(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))


def _cos(a, b):
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    return float(torch.dot(af, bf).item() / max((af.norm() * bf.norm()).item(), 1e-24))


class CudaRtcGuardTest(unittest.TestCase):
    def test_opt_in_master_switch_defaults_off_and_env_overrides_ui(self):
        from crowdgpt.client.core import training_opts
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(cuda_rtc, "_OPT_IN_SYNCED", True), \
             mock.patch.object(training_opts, "_SAVED_CUDA_KERNELS", False), \
             mock.patch.dict(cuda_rtc._AVAIL_CACHE, {0: True}, clear=False):
            os.environ.pop("CROWDGPT_CUDA_KERNELS", None)
            self.assertFalse(cuda_rtc.is_enabled())
            self.assertFalse(cuda_rtc.is_available(mock.Mock(type="cuda", index=0)))
            with mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "1"}):
                self.assertTrue(cuda_rtc.is_enabled())
                with mock.patch.object(cuda_rtc, "_is_rocm", return_value=False):
                    self.assertTrue(cuda_rtc.is_available(mock.Mock(type="cuda", index=0)))
            with mock.patch.object(training_opts, "_SAVED_CUDA_KERNELS", True):
                self.assertTrue(cuda_rtc.is_enabled())
                with mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "0"}):
                    self.assertFalse(cuda_rtc.is_enabled())

    def test_non_cuda_and_rocm_rejected(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "1"}):
            self.assertFalse(cuda_rtc.is_available(torch.device("cpu")))
            with mock.patch.object(cuda_rtc, "_is_rocm", return_value=True):
                self.assertFalse(cuda_rtc.is_available(mock.Mock(type="cuda")))

    def test_select_compute_arch_clamps_to_supported_archs(self):
        with mock.patch.object(cuda_rtc, "_SUPPORTED_ARCHS", (75, 80, 86, 89, 90)):
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
                self.assertEqual(cuda_rtc._select_compute_arch(0), 90)
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)):
                self.assertEqual(cuda_rtc._select_compute_arch(0), 86)
            # PTX is not backward-compatible: sm_70 must fail closed (None) if min arch is 75.
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 0)):
                self.assertIsNone(cuda_rtc._select_compute_arch(0))
        with mock.patch.object(cuda_rtc, "_SUPPORTED_ARCHS", (75, 80, 86, 89, 90, 100, 120)):
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
                self.assertEqual(cuda_rtc._select_compute_arch(0), 120)

    def test_cublas_candidates_match_torch_cuda_major(self):
        with mock.patch.object(cuda_rtc, "_cuda_major", return_value="12"):
            cands = cuda_rtc._cublas_candidates()
            self.assertTrue(cands)
            for c in cands:
                self.assertNotIn("13", os.path.basename(c))
                self.assertNotIn("11", os.path.basename(c))
        with mock.patch.object(cuda_rtc, "_cuda_major", return_value=None):
            self.assertEqual(cuda_rtc._cublas_candidates(), [])

    def test_launch_activates_tensor_device_on_multigpu(self):
        dev1 = mock.Mock(type="cuda", index=1)
        t1 = mock.Mock(spec=torch.Tensor)
        t1.is_cuda = True
        t1.device = dev1
        t1.data_ptr.return_value = 0x1000
        entered = []

        class _DevCtx:
            def __init__(self, idx): self.idx = idx
            def __enter__(self): entered.append(self.idx)
            def __exit__(self, *a): pass

        fake_lib = mock.Mock()
        fake_lib.cuLaunchKernel.return_value = 0
        fake_stream = mock.Mock(cuda_stream=0x2000)
        with mock.patch.object(cuda_rtc, "_LIBCUDA", fake_lib), \
             mock.patch.object(torch.cuda, "current_device", return_value=0), \
             mock.patch.object(torch.cuda, "device", side_effect=_DevCtx), \
             mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream) as m_stream:
            cuda_rtc.launch(0x3000, 1, 32, t1)
        self.assertEqual(entered, [1])
        m_stream.assert_called_once_with(1)

    def test_lock_is_reentrant(self):
        # load_module calls _ensure_init inside _LOCK; verify RLock never self-deadlocks.
        with cuda_rtc._LOCK:
            with cuda_rtc._LOCK:
                self.assertTrue(True)


class DeltaNetCudaGuardTest(unittest.TestCase):
    def test_cpu_rejected(self):
        h = torch.randn(1, 64, 384)
        w = torch.ones(96)
        self.assertFalse(deltanet_cuda.can_use(h, 64, 96, 1e-6, w))

    def test_env_disable_and_shapes(self):
        dev = mock.Mock(type="cuda")
        h = mock.Mock(device=dev, dtype=torch.float32, ndim=3, shape=(1, 128, 384))
        w = mock.Mock(device=dev, dtype=torch.float32)
        with mock.patch.object(deltanet_cuda, "_GDN_CUDA_OK", True), \
             mock.patch.object(cuda_rtc, "is_available", return_value=True), \
             mock.patch.object(torch, "is_autocast_enabled", return_value=False):
            with mock.patch.dict(os.environ, {"CROWDGPT_GDN_CUDA": "0"}):
                self.assertFalse(deltanet_cuda.can_use(h, 64, 96, 1e-6, w))
            with mock.patch.dict(os.environ, {"CROWDGPT_GDN_CUDA": "1"}):
                self.assertTrue(deltanet_cuda.can_use(h, 64, 96, 1e-6, w))
                for shape, dtype, cs, hd, eps in (
                    ((1, 64, 384), torch.float16, 64, 96, 1e-6),
                    ((1, 96, 384), torch.float32, 64, 96, 1e-6),
                    ((1, 32, 384), torch.float32, 64, 96, 1e-6),
                    ((1, 64, 256), torch.float32, 64, 64, 1e-6),
                    ((1, 64, 384), torch.float32, 32, 96, 1e-6),
                    ((1, 64, 384), torch.float32, 64, 96, 1e-5),
                ):
                    hb = mock.Mock(device=dev, dtype=dtype, ndim=3, shape=shape)
                    self.assertFalse(deltanet_cuda.can_use(hb, cs, hd, eps, w), (shape, dtype, cs, hd, eps))

    def test_can_plan_matches_runtime_guards(self):
        cfg = {"useDeltanet": True, "deltanetChunkSize": 64, "headDim": 96, "rmsNormEps": 1e-6}
        dev = mock.Mock(type="cuda", index=0)
        with mock.patch.object(deltanet_cuda, "_GDN_CUDA_OK", True), \
             mock.patch.object(cuda_rtc, "is_available", return_value=True), \
             mock.patch.dict(os.environ, {"CROWDGPT_GDN_CUDA": "1", "CROWDGPT_GDN_CUDA_FP32": "0"}):
            self.assertTrue(deltanet_cuda.can_plan(cfg, 4096, 2, is_cuda=True))
            self.assertTrue(deltanet_cuda.can_plan(cfg, 4096, 4, is_cuda=True))
            self.assertFalse(deltanet_cuda.can_plan(cfg, 4096, 2, is_cuda=False))
            self.assertFalse(deltanet_cuda.can_plan(cfg, 96, 2, is_cuda=True))
            self.assertFalse(deltanet_cuda.can_plan({**cfg, "useDeltanet": False}, 4096, 2, is_cuda=True))
            self.assertFalse(deltanet_cuda.can_plan({**cfg, "headDim": 64}, 4096, 2, is_cuda=True))
            with mock.patch.object(deltanet_cuda, "_can_use_bf16_tc", return_value=True):
                self.assertTrue(deltanet_cuda.can_plan_bf16_tc(cfg, 4096, 2, is_cuda=True, device=dev))
                self.assertFalse(deltanet_cuda.can_plan_bf16_tc(cfg, 4096, 4, is_cuda=True, device=dev))
            with mock.patch.object(deltanet_cuda, "_can_use_bf16_tc", return_value=False):
                self.assertFalse(deltanet_cuda.can_plan_bf16_tc(cfg, 4096, 2, is_cuda=True, device=dev))
            with mock.patch.dict(os.environ, {"CROWDGPT_GDN_CUDA": "0"}):
                self.assertFalse(deltanet_cuda.can_plan(cfg, 4096, 2, is_cuda=True))


class VocabSwiGLUQKRMSNormLinearEngramGuardTest(unittest.TestCase):
    def test_vocab_head_guards(self):
        dev = mock.Mock(type="cuda")
        h = mock.Mock(device=dev, dtype=torch.float32)
        w = mock.Mock(device=dev, dtype=torch.float32, ndim=2, shape=(65536, 1536))
        with mock.patch.object(cuda_rtc, "is_available", return_value=True), \
             mock.patch.object(torch, "is_autocast_enabled", return_value=False):
            with mock.patch.dict(os.environ, {"CROWDGPT_VOCAB_HEAD_CUDA": "0"}):
                self.assertFalse(vocab_head_cuda.can_use(h, w))
            with mock.patch.dict(os.environ, {"CROWDGPT_VOCAB_HEAD_CUDA": "1"}):
                self.assertTrue(vocab_head_cuda.can_use(h, w))
                w_odd = mock.Mock(device=dev, dtype=torch.float32, ndim=2, shape=(65535, 1536))
                self.assertFalse(vocab_head_cuda.can_use(h, w_odd))

    def test_swiglu_and_linear_cuda_guards(self):
        dev = mock.Mock(type="cuda")
        h = mock.Mock(device=dev, dtype=torch.bfloat16, shape=(2, 64, 64))
        h.numel = lambda: 2 * 64 * 64

        class _Wrapped(nn.Linear):
            pass

        down_ok = nn.Linear(128, 64, bias=False)
        down_bias = nn.Linear(128, 64, bias=True)
        down_odd = nn.Linear(126, 64, bias=False)
        down_wrap = _Wrapped(128, 64, bias=False)
        gate_ok = nn.Linear(64, 128, bias=False)
        up_ok = nn.Linear(64, 128, bias=False)
        for mod in (down_ok, down_bias, down_odd, down_wrap, gate_ok, up_ok):
            mod._parameters["weight"] = mock.Mock(device=dev, dtype=torch.float32, ndim=2, shape=mod.weight.shape)

        with mock.patch.object(swiglu_cuda, "_SWIGLU_CUDA_OK", True), \
             mock.patch.object(linear_cuda, "_LINEAR_CUDA_OK", True), \
             mock.patch.object(cuda_rtc, "is_available", return_value=True), \
             mock.patch.object(torch, "is_autocast_enabled", return_value=False):
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_CUDA": "0", "CROWDGPT_LINEAR_CUDA": "1"}):
                self.assertFalse(swiglu_cuda.can_use(h, down_ok))
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_CUDA": "1", "CROWDGPT_LINEAR_CUDA": "1"}):
                self.assertTrue(swiglu_cuda.can_use(h, down_ok))
                self.assertTrue(swiglu_cuda.can_use_mlp_bf16(h, gate_ok, up_ok, down_ok))
                self.assertTrue(linear_cuda.can_use_bf16(h, gate_ok.weight, up_ok.weight))
                self.assertFalse(swiglu_cuda.can_use(h, down_bias))
                self.assertFalse(swiglu_cuda.can_use(h, down_odd))
                self.assertFalse(swiglu_cuda.can_use(h, down_wrap))
                self.assertTrue(swiglu_cuda.can_plan({"mlpHidden": 4352}, 2, is_cuda=True))
                self.assertFalse(swiglu_cuda.can_plan({"mlpHidden": 4352}, 2, is_cuda=False))
                self.assertFalse(swiglu_cuda.can_plan({"mlpHidden": 124}, 2, is_cuda=True))
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_CUDA": "1", "CROWDGPT_LINEAR_CUDA": "0"}):
                self.assertFalse(linear_cuda.can_use_bf16(h, gate_ok.weight))
                self.assertFalse(swiglu_cuda.can_use_mlp_bf16(h, gate_ok, up_ok, down_ok))

    def test_qk_rope_rmsnorm_and_engram_guards(self):
        dev = mock.Mock(type="cuda")
        qkv = mock.Mock(device=dev, dtype=torch.bfloat16, ndim=3, shape=(2, 64, 24 * 96))
        qn = mock.Mock(weight=mock.Mock(device=dev))
        kn = mock.Mock(weight=mock.Mock(device=dev))
        v0 = mock.Mock(device=dev, dtype=torch.bfloat16)
        va = mock.Mock(device=dev)
        va.numel = lambda: 1
        with mock.patch.object(qk_norm_rope_cuda, "_QK_ROPE_CUDA_OK", True), \
             mock.patch.object(cuda_rtc, "is_available", return_value=True):
            with mock.patch.dict(os.environ, {"CROWDGPT_QK_ROPE_CUDA": "0"}):
                self.assertFalse(qk_norm_rope_cuda.can_use(qkv, qn, kn, 16, 4, 96))
            with mock.patch.dict(os.environ, {"CROWDGPT_QK_ROPE_CUDA": "1"}):
                self.assertTrue(qk_norm_rope_cuda.can_use(qkv, qn, kn, 16, 4, 96))
                self.assertTrue(qk_norm_rope_cuda.can_use(qkv, qn, kn, 16, 4, 96, v0=v0, v_res_alpha=va))
                self.assertFalse(qk_norm_rope_cuda.can_use(qkv, qn, kn, 16, 4, 96, v0=v0, v_res_alpha=None))
                self.assertFalse(qk_norm_rope_cuda.can_use(qkv, None, kn, 16, 4, 96))
                self.assertFalse(qk_norm_rope_cuda.can_use(qkv, qn, kn, 16, 4, 80))

        x = mock.Mock(device=dev, dtype=torch.float32, shape=(2, 64, 1536))
        x.numel = lambda: 2 * 64 * 1536
        sub = mock.Mock(device=dev, dtype=torch.bfloat16, shape=(2, 64, 1536))
        w = mock.Mock(device=dev, dtype=torch.float32)
        with mock.patch.object(rmsnorm_cuda, "_RMSNORM_CUDA_OK", True), \
             mock.patch.object(cuda_rtc, "is_available", return_value=True):
            with mock.patch.dict(os.environ, {"CROWDGPT_RMSNORM_CUDA": "0"}):
                self.assertFalse(rmsnorm_cuda.can_use(x, w))
                self.assertFalse(rmsnorm_cuda.can_use_residual(x, sub, w))
            with mock.patch.dict(os.environ, {"CROWDGPT_RMSNORM_CUDA": "1"}):
                self.assertTrue(rmsnorm_cuda.can_use(x, w))
                self.assertTrue(rmsnorm_cuda.can_use_residual(x, sub, w))

        tab_cpu = mock.Mock(device=torch.device("cpu"), dtype=torch.float32)
        tab_gpu = mock.Mock(device=dev, dtype=torch.float32)
        with mock.patch.object(cuda_rtc, "is_available", return_value=True):
            with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CUDA": "0"}):
                self.assertFalse(engram_cuda.can_use(dev, tab_cpu, 512, torch.float32))
            with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CUDA": "1"}):
                self.assertTrue(engram_cuda.can_use(dev, tab_cpu, 512, torch.float32))
                self.assertTrue(engram_cuda.can_use(dev, tab_cpu, 512, torch.bfloat16))
                self.assertFalse(engram_cuda.can_use(dev, tab_gpu, 512, torch.float32))
                self.assertFalse(engram_cuda.can_use(dev, tab_cpu, 510, torch.float32))


class CudaCheckpointPlannerTest(unittest.TestCase):
    def test_cuda_ckpt_plan_tiers_monotonicity_and_credits(self):
        cfg = {
            "dim": 1536, "mlpHidden": 4352, "vocabSize": 65536,
            "useDeltanet": True, "mtpWeight": 0.2, "zLossWeight": 1e-4,
        }

        def plan(budget, u8=True, act_bytes=2, is_cuda=True,
                 cuda_gdn=False, cuda_gdn_bf16=False, cuda_lean_swiglu=False, dn="torch"):
            return crowd_v17._v17_initial_ckpt_plan(
                cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
                u8=u8, act_bytes=act_bytes, offload=False, budget_gb=budget,
                deltanet_kernel=dn, is_cuda=is_cuda,
                cuda_gdn=cuda_gdn, cuda_gdn_bf16=cuda_gdn_bf16, cuda_lean_swiglu=cuda_lean_swiglu,
            )

        # 8 GB budget stays safely at full checkpointing.
        self.assertEqual(plan(8.0, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True), (28, True))
        # 16 GB WDDM/Linux with v3 BF16-TC unlocks 15-18 uncheckpointed blocks with >=1.9 GiB headroom.
        self.assertEqual(plan(13.84, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True), (13, True))
        self.assertEqual(plan(14.4, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True), (12, True))
        self.assertEqual(plan(15.5, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True), (10, True))
        # 24 GB fits 0/28 with v3 BF16-TC (vs 4/28 on v2 FP32); 32 GB fits 0/28 on both.
        self.assertEqual(plan(22.0, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True), (0, True))
        self.assertEqual(plan(22.0, cuda_gdn=True, cuda_gdn_bf16=False, cuda_lean_swiglu=True), (4, True))
        self.assertEqual(plan(30.0, cuda_gdn=True, cuda_gdn_bf16=False, cuda_lean_swiglu=True), (0, True))

        # Monotonic with budget and non-increasing with each CUDA kernel credit.
        for u8 in (True, False):
            for cg in (False, True):
                for cb in ((False, True) if cg else (False,)):
                    for cs in (False, True):
                        prev = 28
                        for b2 in range(16, 70):
                            ck, lck = plan(b2 / 2.0, u8=u8, cuda_gdn=cg, cuda_gdn_bf16=cb, cuda_lean_swiglu=cs)
                            self.assertTrue(lck)
                            self.assertLessEqual(ck, prev)
                            prev = ck

        for budget in (14.4, 22.0, 30.0):
            c_none, _ = plan(budget)
            c_sw, _ = plan(budget, cuda_lean_swiglu=True)
            c_gdn, _ = plan(budget, cuda_gdn=True)
            c_both, _ = plan(budget, cuda_gdn=True, cuda_lean_swiglu=True)
            c_v3, _ = plan(budget, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True)
            self.assertLessEqual(c_sw, c_none)
            self.assertLessEqual(c_gdn, c_none)
            self.assertLessEqual(c_both, c_sw)
            self.assertLessEqual(c_both, c_gdn)
            self.assertLessEqual(c_v3, c_both)
            self.assertLess(c_v3, c_none)

        # Legacy non-CUDA path (is_cuda=False) is untouched when CUDA flags are passed.
        self.assertEqual(
            plan(22.0, is_cuda=False, cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True),
            plan(22.0, is_cuda=False),
        )

        # In a 'fla' cohort with deltanet_cuda v3 BF16-TC active, planner uses the leaner v3
        # budget (<= fla's budget) rather than over-checkpointing for fla's larger saved acts.
        c_fla_only, _ = plan(21.5, dn="fla", cuda_lean_swiglu=True)
        c_fla_v3, _ = plan(21.5, dn="fla", cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True)
        self.assertLessEqual(c_fla_v3, c_fla_only)

        # An 'auto' model plans as 'fla' but runs deltanet_cuda v2 first without BF16-TC.
        # The plan must then use the v2 budget, not the leaner fla one.
        for budget in (14.4, 18.0, 22.0, 26.0, 30.0):
            self.assertEqual(
                plan(budget, dn="fla", cuda_gdn=True, cuda_lean_swiglu=True),
                plan(budget, dn="torch", cuda_gdn=True, cuda_lean_swiglu=True),
            )
        self.assertGreater(
            plan(22.0, dn="fla", cuda_gdn=True, cuda_lean_swiglu=True)[0],
            plan(22.0, dn="fla", cuda_lean_swiglu=True)[0],
        )
        # With BF16-TC the v3 budget wins as before, whatever the planned kernel.
        for budget in (14.4, 22.0):
            self.assertEqual(
                plan(budget, dn="fla", cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True),
                plan(budget, dn="torch", cuda_gdn=True, cuda_gdn_bf16=True, cuda_lean_swiglu=True),
            )

    def test_fla_cohort_prefers_deltanet_cuda_v3_on_sm80_bf16_and_falls_back_when_disabled(self):
        cfg = {"dim": 4 * 96, "nHeads": 4, "headDim": 96, "deltanetChunkSize": 64, "rmsNormEps": 1e-6}
        mod = crowd_v17._v17_GatedDeltaNetAttention(cfg, deltanet_kernel="fla").to(torch.bfloat16)
        h = torch.randn(1, 64, cfg["dim"], dtype=torch.bfloat16)
        fake_out = torch.zeros_like(h)

        # 1. Opted in on sm_80+ BF16: deltanet_cuda.forward runs even in a strict 'fla' cohort.
        with mock.patch.object(deltanet_cuda, "can_use", return_value=True), \
             mock.patch.object(deltanet_cuda, "_can_use_bf16_tc", return_value=True), \
             mock.patch.object(deltanet_cuda, "forward", return_value=fake_out) as m_gdn, \
             mock.patch.object(crowd_v17, "_v17_run_fla_gated_delta_rule") as m_fla:
            y = mod(h)
        self.assertEqual(tuple(y.shape), tuple(h.shape))
        m_gdn.assert_called_once()
        m_fla.assert_not_called()

        # 2. Without sm_80+ BF16-TC (or when deltanet_cuda disabled): strict 'fla' still enforces fla / aborts.
        with mock.patch.object(deltanet_cuda, "can_use", return_value=True), \
             mock.patch.object(deltanet_cuda, "_can_use_bf16_tc", return_value=False), \
             mock.patch.object(crowd_v17, "_v17_fla_compatible_for_device", return_value=False):
            with self.assertRaises(crowd_v17.errors.CohortKernelAbort):
                mod(h)


@_ON_CUDA
class CudaZerolangGpuParityTest(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cuda:0")
        torch.cuda.set_device(self.dev)
        p = mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "1"})
        p.start()
        self.addCleanup(p.stop)

    def test_deltanet_cuda_fp32_and_bf16_tc_parity_and_zero_graph_breaks(self):
        torch.manual_seed(123)
        cfg = {"dim": 4 * 96, "nHeads": 4, "headDim": 96, "deltanetChunkSize": 64, "rmsNormEps": 1e-6}
        mod = crowd_v17._v17_GatedDeltaNetAttention(cfg, deltanet_kernel="torch").to(self.dev)
        h = torch.randn(2, 128, cfg["dim"], device=self.dev) * 0.2
        dy = torch.randn(2, 128, cfg["dim"], device=self.dev) * 0.2

        def run(use_cuda, use_ac=False, force_fp32=False):
            hi = h.detach().clone().requires_grad_(True)
            mod.zero_grad(set_to_none=True)
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                env = {
                    "CROWDGPT_GDN_CUDA": "1" if use_cuda else "0",
                    "CROWDGPT_GDN_CUDA_FP32": "1" if force_fp32 else "0",
                    "CROWDGPT_LINEAR_CUDA": "1" if use_cuda else "0",
                }
                with mock.patch.dict(os.environ, env):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                        out = mod(hi)
                    out.backward(dy.to(out.dtype))
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.synchronize()
            return out.detach().cpu(), hi.grad.detach().cpu(), {n: p.grad.detach().cpu().clone() for n, p in mod.named_parameters()}

        # Exact FP32 v2 path
        r_o, r_dh, r_g = run(False, use_ac=False)
        g_o, g_dh, g_g = run(True, use_ac=False)
        self.assertLess(_rel(g_o, r_o), 1e-5)
        self.assertLess(_rel(g_dh, r_dh), 1e-4)
        for n, rg in r_g.items():
            self.assertLess(_rel(g_g[n], rg), 1e-4, n)

        # v3 BF16 Tensor-Core path (sm_80+) vs PyTorch BF16 autocast + bitwise determinism
        rb_o, rb_dh, rb_g = run(False, use_ac=True)
        gb_o, gb_dh, gb_g = run(True, use_ac=True, force_fp32=False)
        gb2_o, gb2_dh, gb2_g = run(True, use_ac=True, force_fp32=False)
        self.assertGreater(_cos(gb_o, rb_o), 0.999)
        self.assertGreater(_cos(gb_dh, rb_dh), 0.999)
        self.assertTrue(torch.equal(gb_o, gb2_o))
        self.assertTrue(torch.equal(gb_dh, gb2_dh))
        for n, rg in rb_g.items():
            self.assertGreater(_cos(gb_g[n], rg), 0.998, n)
            self.assertTrue(torch.equal(gb_g[n], gb2_g[n]), n)

        with mock.patch.dict(os.environ, {"CROWDGPT_GDN_CUDA": "1", "CROWDGPT_LINEAR_CUDA": "1"}):
            torch._dynamo.reset()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ex = torch._dynamo.explain(lambda inp: mod(inp).sum())(h.detach().requires_grad_(True))
            self.assertEqual(ex.graph_break_count, 0, ex.break_reasons)

    def test_vocab_head_cuda_parity_and_all_ignored(self):
        torch.manual_seed(42)
        V, D, B, T = 4096, 128, 2, 64
        xe = torch.randn(B, T, D, device=self.dev) * 0.5
        mtp = torch.randn(B, T - 1, D, device=self.dev) * 0.5
        w = torch.randn(V, D, device=self.dev) * 0.1
        ym = torch.randint(0, V, (B, T), device=self.dev)
        ym[0, :5] = -100
        yp = torch.randint(0, V, (B, T - 1), device=self.dev)
        yp[1, -3:] = -100

        for use_ac in (False, True):
            xr = xe.clone().requires_grad_(True); mr = mtp.clone().requires_grad_(True); wr = w.clone().requires_grad_(True)
            xf = xe.clone().requires_grad_(True); mf = mtp.clone().requires_grad_(True); wf = w.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                lr, cer = crowd_v17._v17_fused_head_loss(xr, mr, wr, ym, yp, z_weight=1e-4, mtp_weight=0.2, chunk_tokens=32)
                lr.backward()
                lf, cef = vocab_head_cuda.fused_v17_head_loss(xf, mf, wf, ym, yp, z_weight=1e-4, mtp_weight=0.2, chunk_tokens=32)
                lf.backward()
            tol_g = 5e-3 if use_ac else 1e-5
            self.assertLess(abs(float(lf.item()) - float(lr.item())) / abs(float(lr.item())), 1e-5)
            self.assertLess(abs(float(cef.item()) - float(cer.item())) / abs(float(cer.item())), 1e-5)
            self.assertLess(_rel(xf.grad, xr.grad), tol_g)
            self.assertLess(_rel(mf.grad, mr.grad), tol_g)
            self.assertLess(_rel(wf.grad, wr.grad), tol_g)

        xe0 = torch.randn(1, 16, D, device=self.dev, requires_grad=True)
        w0 = torch.randn(V, D, device=self.dev, requires_grad=True)
        y0 = torch.full((1, 16), -100, dtype=torch.long, device=self.dev)
        lo0, ce0 = vocab_head_cuda.fused_v17_head_loss(xe0, None, w0, y0, None, z_weight=1e-4, mtp_weight=0.0, chunk_tokens=16)
        lo0.backward()
        self.assertEqual(float(lo0.item()), 0.0)
        self.assertEqual(float(ce0.item()), 0.0)
        self.assertEqual(float(xe0.grad.abs().max().item()), 0.0)
        self.assertEqual(float(w0.grad.abs().max().item()), 0.0)

    def test_swiglu_linear_qk_rope_vres_rmsnorm_v2_and_engram_parity(self):
        torch.manual_seed(7)
        # 1. SwiGLU FP32 sep + BF16 fused MLP (direct FP32 dW)
        g = torch.randn(2, 64, 256, device=self.dev) * 0.5
        u = torch.randn(2, 64, 256, device=self.dev) * 0.5
        wd = torch.randn(128, 256, device=self.dev) * 0.1
        dy = torch.randn(2, 64, 128, device=self.dev) * 0.5
        g1 = g.clone().requires_grad_(True); u1 = u.clone().requires_grad_(True); w1 = wd.clone().requires_grad_(True)
        F.linear(F.silu(g1) * u1, w1).backward(dy)
        g2 = g.clone().requires_grad_(True); u2 = u.clone().requires_grad_(True); w2 = wd.clone().requires_grad_(True)
        swiglu_cuda.forward_sep(g2, u2, w2).backward(dy)
        self.assertLess(_rel(g2.grad, g1.grad), 1e-5)
        self.assertLess(_rel(u2.grad, u1.grad), 1e-5)
        self.assertLess(_rel(w2.grad, w1.grad), 1e-5)

        hm = torch.randn(2, 64, 128, device=self.dev, dtype=torch.bfloat16) * 0.3
        wg = torch.randn(256, 128, device=self.dev) * 0.05
        wu = torch.randn(256, 128, device=self.dev) * 0.05
        dom = torch.randn(2, 64, 128, device=self.dev, dtype=torch.bfloat16) * 0.3
        h1, wg1, wu1, wd1 = hm.clone().requires_grad_(True), wg.clone().requires_grad_(True), wu.clone().requires_grad_(True), wd.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gr, ur = F.linear(h1, torch.cat((wg1, wu1), dim=0)).split(256, dim=-1)
            ym_r = F.linear(F.silu(gr) * ur, wd1)
        ym_r.backward(dom)
        h2, wg2, wu2, wd2 = hm.clone().requires_grad_(True), wg.clone().requires_grad_(True), wu.clone().requires_grad_(True), wd.clone().requires_grad_(True)
        ym_c = swiglu_cuda.forward_mlp(h2, wg2, wu2, wd2)
        ym_c.backward(dom)
        self.assertLess(_rel(ym_c, ym_r), 1e-2)
        self.assertLess(_rel(h2.grad, h1.grad), 1e-2)
        self.assertLess(_rel(wg2.grad, wg1.grad), 1e-2)
        self.assertLess(_rel(wu2.grad, wu1.grad), 1e-2)
        self.assertLess(_rel(wd2.grad, wd1.grad), 1e-2)

        # 2. RMSNorm v2 standalone + fused residual-add (out_bf16=True)
        x = torch.randn(2, 64, 1536, device=self.dev)
        sub = torch.randn(2, 64, 1536, device=self.dev, dtype=torch.bfloat16) * 0.3
        wn = torch.ones(1536, device=self.dev) + 0.05 * torch.randn(1536, device=self.dev)
        sm = 0.1 * torch.randn(1, 1, 1536, device=self.dev)
        dx_g = torch.randn_like(x)
        dy_b = torch.randn(2, 64, 1536, device=self.dev, dtype=torch.bfloat16) * 0.3
        xr = x.clone().requires_grad_(True); sr = sub.clone().requires_grad_(True); wr = wn.clone().requires_grad_(True); mr = sm.clone().requires_grad_(True)
        xn_r = xr + sr.float()
        yr = F.rms_norm(xn_r, (1536,), wr * (1.0 + mr.reshape(-1)), 1e-6).to(torch.bfloat16)
        (xn_r * dx_g).sum().add((yr.float() * dy_b.float()).sum()).backward()
        xf = x.clone().requires_grad_(True); sf = sub.clone().requires_grad_(True); wf = wn.clone().requires_grad_(True); mf = sm.clone().requires_grad_(True)
        xn_f, yf = rmsnorm_cuda.forward_residual(xf, sf, wf, mf, 1e-6, out_bf16=True)
        torch.autograd.backward((xn_f, yf), (dx_g, dy_b))
        self.assertEqual(_rel(xn_f, xn_r), 0.0)
        self.assertLess(_rel(yf, yr), 1e-4)
        self.assertLess(_rel(xf.grad, xr.grad), 1e-5)
        self.assertLess(_rel(sf.grad, sr.grad), 1e-4)
        self.assertLess(_rel(wf.grad, wr.grad), 1e-5)
        self.assertLess(_rel(mf.grad, mr.grad), 1e-5)

        # 3. QK-Norm + RoPE v2 with fused value residual (v0, v_res_alpha)
        cos, sin = crowd_v17._v17_build_rope_tables(64, 96, device=self.dev)
        qkv = torch.randn(2, 64, 24 * 96, device=self.dev, dtype=torch.bfloat16) * 0.3
        wq = torch.ones(96, device=self.dev); wk = torch.ones(96, device=self.dev)
        v0 = torch.randn(2, 64, 4, 96, device=self.dev, dtype=torch.bfloat16).transpose(1, 2) * 0.3
        va = torch.tensor(0.5, device=self.dev)
        dq = torch.randn(2, 16, 64, 96, device=self.dev, dtype=torch.bfloat16) * 0.2
        dk = torch.randn(2, 4, 64, 96, device=self.dev, dtype=torch.bfloat16) * 0.2
        dv = torch.randn(2, 4, 64, 96, device=self.dev, dtype=torch.bfloat16) * 0.2

        qkv_r = qkv.clone().requires_grad_(True); wq_r = wq.clone().requires_grad_(True); wk_r = wk.clone().requires_grad_(True)
        v0_r = v0.clone().detach().requires_grad_(True); va_r = va.clone().requires_grad_(True)
        qr, kr, vr = qkv_r.split((16 * 96, 4 * 96, 4 * 96), dim=-1)
        qr = crowd_v17._v17_apply_rope(F.rms_norm(qr.view(2, 64, 16, 96).transpose(1, 2), (96,), wq_r.to(torch.bfloat16), 1e-6), cos, sin)
        kr = crowd_v17._v17_apply_rope(F.rms_norm(kr.view(2, 64, 4, 96).transpose(1, 2), (96,), wk_r.to(torch.bfloat16), 1e-6), cos, sin)
        vr = vr.view(2, 64, 4, 96).transpose(1, 2)
        lam = torch.sigmoid(va_r).to(vr.dtype)
        vr = (1.0 - lam) * vr + lam * v0_r
        torch.autograd.backward((qr, kr, vr), (dq, dk, dv))

        qkv_f = qkv.clone().requires_grad_(True); wq_f = wq.clone().requires_grad_(True); wk_f = wk.clone().requires_grad_(True)
        v0_f = v0.clone().detach().requires_grad_(True); va_f = va.clone().requires_grad_(True)
        qf, kf, vf = qk_norm_rope_cuda.forward(qkv_f, wq_f, wk_f, cos, sin, 16, 4, 96, 1e-6, v0=v0_f, v_res_alpha=va_f)
        torch.autograd.backward((qf, kf, vf), (dq, dk, dv))
        self.assertLess(_rel(qf, qr), 1e-2)
        self.assertLess(_rel(kf, kr), 1e-2)
        self.assertLess(_rel(vf, vr), 1e-2)
        self.assertLess(_rel(qkv_f.grad, qkv_r.grad), 1e-2)
        self.assertLess(_rel(v0_f.grad, v0_r.grad), 1e-2)
        self.assertLess(_rel(va_f.grad, va_r.grad), 5e-3)

        # 4. Engram GPU bit-exactness under strict torch.use_deterministic_algorithms(True)
        eng = crowd_v17._v17_CompactEngramTable(1024, 64, 128, device=self.dev, table_device=torch.device("cpu"))
        eng.norm.to(self.dev); eng.proj.to(self.dev); eng.gate.data = eng.gate.data.to(self.dev)
        ids = torch.randint(0, 512, (2, 128), device=self.dev, dtype=torch.long)
        ge = torch.randn(2, 128, 128, device=self.dev) * 0.2
        with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CUDA": "0"}):
            o_cpu = eng(ids, torch.float32); o_cpu.backward(ge)
            gt_cpu = eng.table.weight.grad.coalesce().clone()
            gp_cpu = eng.proj.weight.grad.clone()
        eng.zero_grad(set_to_none=True); eng.table.weight.grad = None
        with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CUDA": "1"}):
            o_gpu = eng(ids, torch.float32); o_gpu.backward(ge)
            gt_gpu = eng.table.weight.grad.coalesce().clone()
            gp_gpu = eng.proj.weight.grad.clone()
        self.assertEqual(_rel(o_gpu, o_cpu), 0.0)
        self.assertTrue(torch.equal(gt_gpu.indices(), gt_cpu.indices()))
        self.assertEqual(_rel(gt_gpu.values(), gt_cpu.values()), 0.0)
        self.assertEqual(_rel(gp_gpu, gp_cpu), 0.0)
        # Verify engram_cuda forward+backward itself obeys strict deterministic algorithms
        # (avoiding torch.bincount which raises under use_deterministic_algorithms(True),
        # without triggering cuBLAS CUBLAS_WORKSPACE_CONFIG requirements in eng.proj).
        eng.table.weight.grad = None
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            from crowdgpt.client.model import engram_cuda
            e_det = engram_cuda.lookup(ids, eng.table, eng.buckets, self.dev, torch.float32)
            e_det.backward(torch.ones_like(e_det))
            self.assertIsNotNone(eng.table.weight.grad)
            self.assertTrue(torch.isfinite(eng.table.weight.grad.coalesce().values()).all())
        finally:
            torch.use_deterministic_algorithms(prev_det)

    def test_qk_rope_odd_heads_small_bx_partial_grad_and_deltanet_nan_propagation(self):
        # Regression: odd H+HKV (half-warp shuffle mask) + bx < HD (64 < 96) + partial None grads.
        torch.manual_seed(11)
        B, S, nh, nkv, hd = 2, 32, 2, 1, 96
        cos, sin = crowd_v17._v17_build_rope_tables(S, hd, device=self.dev)
        qkv = torch.randn(B, S, (nh + 2 * nkv) * hd, device=self.dev, dtype=torch.bfloat16) * 0.3
        wq = torch.randn(hd, device=self.dev) * 0.2 + 1.0
        wk = torch.randn(hd, device=self.dev) * 0.2 + 1.0
        v0 = torch.randn(B, S, nkv, hd, device=self.dev, dtype=torch.bfloat16).transpose(1, 2) * 0.3
        va = torch.tensor(0.3, device=self.dev)

        qkv_r = qkv.clone().requires_grad_(True); wq_r = wq.clone().requires_grad_(True); wk_r = wk.clone().requires_grad_(True)
        qr, kr, vr = qkv_r.split((nh * hd, nkv * hd, nkv * hd), dim=-1)
        qr = crowd_v17._v17_apply_rope(F.rms_norm(qr.view(B, S, nh, hd).transpose(1, 2), (hd,), wq_r.to(torch.bfloat16), 1e-6), cos, sin)
        kr = crowd_v17._v17_apply_rope(F.rms_norm(kr.view(B, S, nkv, hd).transpose(1, 2), (hd,), wk_r.to(torch.bfloat16), 1e-6), cos, sin)
        (qr.float().sum() + kr.float().sum()).backward()  # dv is None!

        qkv_f = qkv.clone().requires_grad_(True); wq_f = wq.clone().requires_grad_(True); wk_f = wk.clone().requires_grad_(True)
        qf, kf, _vf = qk_norm_rope_cuda.forward(qkv_f, wq_f, wk_f, cos, sin, nh, nkv, hd, 1e-6, v0=v0, v_res_alpha=va)
        (qf.float().sum() + kf.float().sum()).backward()  # dv is None!
        self.assertLess(_rel(wq_f.grad, wq_r.grad), 2e-2)
        self.assertLess(_rel(wk_f.grad, wk_r.grad), 2e-2)
        self.assertTrue(torch.isfinite(wq_f.grad).all() and torch.isfinite(wk_f.grad).all())

        # Regression: NaN in deltanet ab must propagate (never swallowed by fminf/fmaxf).
        qkvg_n = torch.randn(1, 64, 4 * 2 * 96, device=self.dev, dtype=torch.bfloat16) * 0.1
        ab_n = torch.zeros(1, 64, 4, device=self.dev, dtype=torch.bfloat16)
        ab_n[0, 5, 0] = float("nan")
        ow_n = torch.ones(96, device=self.dev)
        y_n = deltanet_cuda.forward(qkvg_n, ab_n, ow_n, 64, 2, 96, out_dtype=torch.bfloat16)
        self.assertTrue(torch.isnan(y_n).any())

    def test_checkpoint_zero_refcycle_leak_under_gc_disable(self):
        # Regression test: saving custom-op output tensors in setup_context without
        # mark_non_differentiable + detach() creates a C++/Python reference cycle under
        # torch.utils.checkpoint(use_reentrant=False) that holds recomputed frames alive
        # until cyclic GC. Verify zero frame retention even with gc.disable().
        cfg = {
            "dim": 1536, "mlpHidden": 4352, "nHeads": 16, "nKvHeads": 4, "headDim": 96,
            "rmsNormEps": 1e-6, "qkNorm": True, "useLoopFilm": False,
            "useValueResidual": False, "deltanetChunkSize": 64,
        }
        blk = crowd_v17._v17_Block(cfg, is_core=False, accept_value_residual=False, use_deltanet=False).to(self.dev)
        cos, sin = crowd_v17._v17_build_rope_tables(128, 96, device=self.dev)
        # Warm up 1 step so persistent cuBLAS workspaces are allocated before snapshotting base_alloc.
        xw = torch.randn(2, 128, 1536, device=self.dev, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hw, _ = checkpoint(lambda inp: blk(inp, cos, sin, -1, None, False), xw, use_reentrant=False)
        hw.sum().backward()
        del hw, xw
        blk.zero_grad(set_to_none=True)
        gc.collect(); torch.cuda.empty_cache()
        base_alloc = torch.cuda.memory_allocated(self.dev)
        gc.disable()
        try:
            x = torch.randn(2, 128, 1536, device=self.dev, requires_grad=True)
            h = x
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(12):
                    h, _ = checkpoint(lambda inp: blk(inp, cos, sin, -1, None, False), h, use_reentrant=False)
            h.sum().backward()
            del h, x
            blk.zero_grad(set_to_none=True)
            leaked_mb = (torch.cuda.memory_allocated(self.dev) - base_alloc) / 1024**2
        finally:
            gc.enable(); gc.collect()
        # Any unreleased checkpoint frames across 12 blocks would leak >100 MiB without GC.
        self.assertLess(leaked_mb, 1.0, f"checkpoint frames leaked {leaked_mb:.1f} MiB without cyclic GC")


if __name__ == "__main__":
    unittest.main()
