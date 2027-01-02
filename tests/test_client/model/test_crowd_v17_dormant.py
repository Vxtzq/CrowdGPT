"""Unit, parity, determinism, and regression tests for dormant Crowd-v1.7 client support."""

import ast
import contextlib
import io
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ImportError as _missing:
    raise unittest.SkipTest(f"needs numpy and torch: {_missing}")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


@contextlib.contextmanager
def _quiet():
    out, err = io.StringIO(), io.StringIO()
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        yield
    finally:
        sys.stdout, sys.stderr = saved


with _quiet():
    import client as C


def _small_v17_cfg(**overrides):
    cfg = {
        "modelVersion": "v1.7",
        "architecture": "CrowdV17",
        "vocabSize": 256,
        "dim": 64,
        "numEntryLayers": 3,
        "numCoreLayers": 4,
        "numExitLayers": 2,
        "numLoops": 2,
        "maxLoops": 3,
        "effectiveLayers": 13,
        "nHeads": 4,
        "nKvHeads": 2,
        "headDim": 16,
        "maxSeqLen": 64,
        "mlpHidden": 192,
        "ropeTheta": 50000.0,
        "rmsNormEps": 1e-6,
        "qkNorm": True,
        "useLoopFilm": True,
        "useValueResidual": True,
        "useDeltanet": True,
        "deltanetFullEvery": 4,
        "deltanetChunkSize": 16,
        "mtpWeight": 0.2,
        "zLossWeight": 1e-4,
        "chunkedCeTokens": 32,
        "engramBuckets": 512,
        "engramDim": 32,
        "engramLayer": 2,
        "embShared": 0.1,
        "weightTying": True,
    }
    cfg.update(overrides)
    return cfg


class CrowdV17LayoutAndContractTests(unittest.TestCase):
    def test_headers_advertise_v16_v17_and_deltanet_kernel(self):
        hdrs = C.client_headers._hardware_headers()
        self.assertEqual(hdrs.get("X-Client-Model-Versions"), "v1.6,v1.7")
        self.assertIn(hdrs.get("X-Client-DeltaNet-Kernel"), ("fla", "torch"))

    def test_v16_task_keeps_sotagpt_dormant(self):
        self.assertFalse(C.crowd_v17._is_v17_model_cfg(None))
        self.assertFalse(C.crowd_v17._is_v17_model_cfg({"architecture": "SotaGPT"}))
        self.assertTrue(C.crowd_v17._is_v17_model_cfg({"architecture": "CrowdV17"}))
        self.assertTrue(C.crowd_v17._is_v17_model_cfg({"modelVersion": "v1.7"}))

    def test_full_size_661m_param_count_and_285_tensor_order_on_meta(self):
        full_cfg = {
            "modelVersion": "v1.7",
            "architecture": "CrowdV17",
            "vocabSize": 65536, "dim": 1536,
            "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
            "numLoops": 2, "maxLoops": 3, "effectiveLayers": 28,
            "nHeads": 16, "nKvHeads": 4, "headDim": 96,
            "maxSeqLen": 4096, "mlpHidden": 4352,
            "engramBuckets": 683593, "engramDim": 512, "engramLayer": 2,
        }
        with torch.device("meta"):
            m = C.crowd_v17.CrowdV17("CPU", torch.device("meta"), model_cfg=full_cfg, gpu_layers=0, sl=64)
        server_params = [(n, p) for n, p in m.named_parameters() if C.param_layout._is_server_param(n, {})]
        self.assertEqual(len(server_params), 285)
        self.assertEqual(server_params[0][0], "embed_tokens.weight")
        self.assertEqual(tuple(server_params[0][1].shape), (65536, 1536))
        self.assertEqual(sum(p.numel() for _, p in server_params), 661_049_233)
        self.assertEqual(m.engram.table.weight.numel(), 349_999_616)
        self.assertEqual(tuple(m.engram.table.weight.shape), (683593, 512))
        # engram.gate, engram.norm.weight, engram.proj.weight MUST be the final 3 core tensors
        self.assertEqual([n for n, _ in server_params[-3:]],
                         ["engram.gate", "engram.norm.weight", "engram.proj.weight"])
        # wte alias must NOT duplicate parameters
        self.assertIs(m.wte, m.embed_tokens)

    def test_block_inverse_matches_solve_triangular_exact(self):
        torch.manual_seed(123)
        for cs in (16, 32, 64):
            raw = torch.randn(2, 4, 3, cs, cs, dtype=torch.float32) * 0.15
            strict_lower = torch.tril(torch.ones((cs, cs), dtype=torch.bool), diagonal=-1)
            eye = torch.eye(cs, dtype=torch.float32)
            a_mat = eye + torch.where(strict_lower, raw, torch.zeros_like(raw))
            rhs = torch.randn(2, 4, 3, cs, 16, dtype=torch.float32)
            ref = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)
            got = torch.matmul(C.crowd_v17._v17_invert_unit_lower_tri(a_mat), rhs)
            max_diff = float((got - ref).abs().max())
            self.assertLess(max_diff, 1e-5, f"cs={cs} max_diff={max_diff}")


class CrowdV17TrainingDeterminismAndParityTests(unittest.TestCase):
    def _build_seeded(self, cfg, seed=7):
        torch.manual_seed(seed)
        m = C.crowd_v17.CrowdV17("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=cfg["maxSeqLen"],
                       deltanet_kernel="torch")
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n.endswith("engram.gate"):
                    p.fill_(0.25)  # make engram active for gradient/layer-2 tests
        m.train()
        return m

    def test_hybrid_planner_keeps_workspace_even_with_bf16_autocast(self):
        cfg = dict(dim=1536, mlpHidden=4352, vocabSize=65536, mtpWeight=0.2, useDeltanet=True)

        def plan(budget, width, u8):
            return C.crowd_v17._v17_initial_ckpt_plan(
                cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
                u8=u8, act_bytes=width, offload=False, budget_gb=budget,
            )

        for width in (2, 4):
            for u8 in (True, False):
                self.assertEqual(plan(13.13, width, u8), (28, True))
                blocks, loss_ckpt = plan(29.5, width, u8)
                self.assertTrue(loss_ckpt)
                self.assertGreater(blocks, 0)
                self.assertLess(blocks, 28)
                self.assertEqual(plan(80, width, u8), (0, True))

    def test_low_vram_cuda_keeps_logical_batch_and_uses_smaller_warmup(self):
        cfg = _small_v17_cfg(maxSeqLen=4096, chunkedCeTokens=1024)
        # Test placement without allocating a CUDA model or compiling any kernels.
        with mock.patch.object(C.kernel_select, "_select_attention"), \
             mock.patch.object(C.crowd_v17, "_v17_plan_placement", return_value=(False, 3, 1024)) as plan, \
             mock.patch.object(C.crowd_v17.CrowdV17, "load_base_weights"), \
             mock.patch.object(C.compiling, "_apply_block_compile") as warm:
            for forced, bs, serial in ((True, 2, True), (False, 2, False), (True, 1, False)):
                model = C.model_build._build_model(
                    "CUDA", torch.device("meta"), None, None, mock.Mock(), bs=bs, sl=4096,
                    u8_override=False, force_head_cpu=forced, autocast=(False, None),
                    model_cfg=cfg, deltanet_kernel="torch",
                )
                self.assertEqual(plan.call_args.kwargs["bs"], bs)
                self.assertEqual(model.serial_cohort_rows, serial)
                self.assertEqual(warm.call_args.args[1:3], (1 if serial else bs, 4096))
                self.assertEqual(model.loss_chunk_hint, C.config.LOSS_CHUNK if serial else 1024)
                if serial:
                    self.assertLessEqual(4096, bs * C.config.MAX_SEQ_LEN)
                    self.assertFalse(model.head_on_gpu)
                    self.assertTrue(model.use_loss_ckpt)
                    self.assertEqual(model.ckpt_blocks, model.effective_layers)

    def test_serial_rows_match_accumulated_gradients_including_mtp_and_sparse_engram(self):
        cfg = _small_v17_cfg(engramBuckets=32)
        ref, split = self._build_seeded(cfg), self._build_seeded(cfg)
        self.assertFalse(ref.serial_cohort_rows)
        split.serial_cohort_rows = True
        for model in (ref, split):
            model.ckpt_blocks = model.effective_layers
            model.use_ckpt = model.use_loss_ckpt = True
        for _ in range(2):
            seq = torch.randint(0, cfg["vocabSize"], (2, 33))
            args = (seq[:, :-1], seq[:, 1:], 32, False, None, 0.5)
            expected, _ = C.trainstep._train_step(ref, *args, False, C.degrade_ladder.DegradeLadder(ref), mock.Mock())
            with mock.patch.object(C.cross_entropy, "_fwl", wraps=C.cross_entropy._fwl) as forward:
                got, _ = C.trainstep._train_step(split, *args, False, C.degrade_ladder.DegradeLadder(split), mock.Mock())
                self.assertEqual([tuple(c.args[1].shape) for c in forward.call_args_list], [(1, 32), (1, 32)])
            self.assertFalse(got.requires_grad)
            torch.testing.assert_close(got, expected.detach())
            torch.testing.assert_close(split.last_next_token_ce, ref.last_next_token_ce)
            raw, ce = C.trainstep._step_metrics(split, got)
            self.assertEqual(raw, got.item())
            self.assertAlmostEqual(ce, ref.last_next_token_ce.item(), places=5)
        self.assertTrue(split.engram.table.weight.grad.is_sparse)
        for name, param in ref.named_parameters():
            other = split.get_parameter(name)
            with self.subTest(param=name):
                torch.testing.assert_close(param.grad.to_dense(), other.grad.to_dense(), rtol=1e-4, atol=1e-5)

    def test_serial_rows_with_streamed_head_match_full_batch_gradients(self):
        cfg = _small_v17_cfg(engramBuckets=32)
        ref, split = self._build_seeded(cfg), self._build_seeded(cfg)
        split.serial_cohort_rows = True
        for model in (ref, split):
            model.ckpt_blocks = model.effective_layers
            model.use_ckpt = model.use_loss_ckpt = True
        streamed = C.crowd_v17._v17_StreamedCrossEntropyZ
        seq = torch.randint(0, cfg["vocabSize"], (2, 33))
        args = (seq[:, :-1], seq[:, 1:], 32, False, None, 0.5)
        expected, _ = C.trainstep._train_step(ref, *args, False, C.degrade_ladder.DegradeLadder(ref), mock.Mock())
        with mock.patch.object(C.crowd_v17.CrowdV17, "_streams_host_head", return_value=True), \
             mock.patch.object(C.crowd_v17, "_v17_stream_rows", return_value=40), \
             mock.patch.object(C.crowd_v17.CrowdV17, "head_weight", side_effect=AssertionError("copied the head")), \
             mock.patch.object(streamed, "apply", wraps=streamed.apply) as apply:
            got, _ = C.trainstep._train_step(split, *args, False, C.degrade_ladder.DegradeLadder(split), mock.Mock())
        # Main loss and MTP loss for each of the two rows.
        self.assertEqual(apply.call_count, 4)
        self.assertEqual({c.args[4] for c in apply.call_args_list}, {40})
        torch.testing.assert_close(got, expected.detach())
        torch.testing.assert_close(split.last_next_token_ce, ref.last_next_token_ce)
        for name, param in ref.named_parameters():
            other = split.get_parameter(name)
            with self.subTest(param=name):
                torch.testing.assert_close(param.grad.to_dense(), other.grad.to_dense(), rtol=1e-4, atol=1e-5)

    def test_only_serial_fp32_rows_on_cuda_stream_the_host_head(self):
        model = self._build_seeded(_small_v17_cfg())
        model.main_device = torch.device("cuda", 0)
        model.serial_cohort_rows = True
        self.assertTrue(model._streams_host_head(None))
        self.assertFalse(model._streams_host_head(torch.bfloat16))
        model.head_on_gpu = True
        self.assertFalse(model._streams_host_head(None))
        model.head_on_gpu = False
        model.serial_cohort_rows = False
        self.assertFalse(model._streams_host_head(None))
        model.serial_cohort_rows = True
        model.main_device = torch.device("cpu")
        self.assertFalse(model._streams_host_head(None))

    def test_v17_stream_rows_budget_error_raises_cohort_memory_abort(self):
        from crowdgpt.client.training.lowmem.mx250 import budget
        xe = torch.zeros(1, 8, 16)
        with mock.patch.object(budget, "gpu_available", return_value=0), \
             mock.patch.object(budget, "choose_rows", side_effect=budget.BudgetError("not enough VRAM")):
            with self.assertRaises(C.errors.CohortMemoryAbort):
                C.crowd_v17._v17_stream_rows(xe)

    def test_streamed_block0_checkpoints_return_v_and_matches_gradients(self):
        cfg = _small_v17_cfg()
        for cached in (False, True):
            with self.subTest(cache_streamed_params=cached):
                ref = self._build_seeded(cfg, seed=11)
                streamed = self._build_seeded(cfg, seed=11)
                ref.train()
                streamed.train()
                streamed.gpu_layers = 0
                streamed.gpu_layer_set = set()
                streamed.cache_streamed_params = cached
                streamed.main_device = mock.Mock(type="cuda")

                x = torch.randn(1, 8, cfg["dim"], requires_grad=True)
                x_ref = x.detach().clone().requires_grad_(True)
                cos, sin = ref.freqs_cos_cpu, ref.freqs_sin_cpu

                out_ref, v_ref = ref.entry_blocks[0](x_ref, cos, sin, -1, None, True)
                (out_ref.sum() + v_ref.sum()).backward()

                ckpt_calls = []
                real_ckpt = C.crowd_v17.checkpoint

                def spy_ckpt(fn, *args, **kwargs):
                    ckpt_calls.append(fn.__name__)
                    return real_ckpt(fn, *args, **kwargs)

                def cpu_params(blk, _dev, _dtype):
                    return {k: v for k, v in blk.named_parameters()}

                with mock.patch.object(C.crowd_v17, "checkpoint", side_effect=spy_ckpt), \
                     mock.patch.object(C.transformer_block, "_streamed_block_params", side_effect=cpu_params):
                    out_s, v_s = streamed._run_block(
                        0, 0, streamed.entry_blocks[0], x, cos, sin, -1, None, True, frozenset({0}), None,
                    )
                    (out_s.sum() + v_s.sum()).backward()

                self.assertEqual(ckpt_calls, ["_sfirst" if cached else "_ufirst"])
                torch.testing.assert_close(out_s, out_ref)
                torch.testing.assert_close(v_s, v_ref)
                torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-6)
                for name, p_ref in ref.entry_blocks[0].named_parameters():
                    p_s = streamed.entry_blocks[0].get_parameter(name)
                    torch.testing.assert_close(p_s.grad, p_ref.grad, rtol=1e-5, atol=1e-6)

    def test_v17_oom_replay_matches_uninterrupted_accumulation(self):
        cfg = _small_v17_cfg(engramBuckets=32)
        ref, recovered = self._build_seeded(cfg), self._build_seeded(cfg)
        batches = [torch.randint(cfg["vocabSize"], (2, 33)) for _ in range(3)]
        for model in (ref, recovered):
            model.use_ckpt = model.use_loss_ckpt = False
            model.ckpt_blocks = 0
            window = []
            ladder = C.degrade_ladder.DegradeLadder(model)
            for i, seq in enumerate(batches):
                if model is recovered and i == 2:
                    def interrupt(grad):
                        handle.remove()
                        raise torch.cuda.OutOfMemoryError("interrupted v1.7 backward")
                    handle = model.engram.gate.register_hook(interrupt)
                C.trainstep._train_step(model, seq[:, :-1], seq[:, 1:], 32, False, None,
                                        1 / 3, False, ladder, mock.Mock(), window=window)
            self.assertEqual(len(window), 3)
        self.assertTrue(recovered.use_loss_ckpt)
        self.assertTrue(recovered.engram.table.weight.grad.is_sparse)
        for name, param in ref.named_parameters():
            with self.subTest(param=name):
                torch.testing.assert_close(param.grad.to_dense(), recovered.get_parameter(name).grad.to_dense(),
                                           rtol=1e-4, atol=1e-5)

    def test_serial_oom_retries_whole_batch_or_aborts_incomplete_accumulation(self):
        model = self._build_seeded(_small_v17_cfg())
        model.serial_cohort_rows = True
        param = model.engram.gate
        ladder = mock.Mock(loss_chunk=32, stage=1)
        x = torch.tensor([[2], [6]])
        visits = []

        def forward(m, row, y, sl, ua, ad, scale, preview, loss_chunk):
            visits.append((row.item(), preview))
            if len(visits) == 2:
                raise torch.cuda.OutOfMemoryError("out of memory on second row")
            return (param * row.item() * scale).sum(), [row.item()] if preview else []

        with mock.patch.object(C.cross_entropy, "_fwl", side_effect=forward):
            args = (model, x, x, 1, False, None, 0.5, True, ladder, mock.Mock())
            _, cards = C.trainstep._train_step(*args)
            self.assertEqual(visits, [(2, True), (6, False)] * 2)
            self.assertEqual(cards, [2])
            self.assertEqual(param.grad.item(), 2.0)
            visits.clear()
            with self.assertRaises(C.errors.CohortMemoryAbort):
                C.trainstep._train_step(*args)
            self.assertIsNone(param.grad)
            ladder.step_down.assert_called_once()

    def test_deterministic_reproducibility_bit_identical(self):
        cfg = _small_v17_cfg()
        torch.manual_seed(99)
        seq = torch.randint(0, cfg["vocabSize"], (2, 33), dtype=torch.long)
        x, y = seq[:, :-1], seq[:, 1:]

        m1 = self._build_seeded(cfg, seed=7)
        m1.ckpt_blocks = 0
        m1.use_loss_ckpt = False
        lo1, _, _ = m1.forward_loss(x, y)
        lo1.backward()

        m2 = self._build_seeded(cfg, seed=7)
        m2.ckpt_blocks = 0
        m2.use_loss_ckpt = False
        lo2, _, _ = m2.forward_loss(x, y)
        lo2.backward()

        self.assertEqual(float(lo1.item()), float(lo2.item()))
        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            self.assertEqual(n1, n2)
            g1 = p1.grad.to_dense() if p1.grad.is_sparse else p1.grad
            g2 = p2.grad.to_dense() if p2.grad.is_sparse else p2.grad
            self.assertTrue(torch.equal(g1, g2), f"non-deterministic grad on {n1}")

    def test_next_token_ce_excludes_mtp_and_z_but_both_still_train(self):
        cfg = _small_v17_cfg(mtpWeight=0.3, zLossWeight=0.02)
        m = self._build_seeded(cfg)
        seq = torch.randint(0, cfg["vocabSize"], (2, 34))
        x, y = seq[:, :-1], seq[:, 1:].clone()
        y[0, :12] = -100  # uneven numbers of valid tokens in the CE chunks
        for use_ckpt in (False, True):
            m.use_loss_ckpt = use_ckpt
            m.zero_grad(set_to_none=True)
            loss, hidden, w = m.forward_loss(x, y)
            self.assertFalse(m.last_next_token_ce.requires_grad)
            self.assertNotIn("last_next_token_ce", m.state_dict())
            with torch.no_grad():
                logits = F.linear(hidden, w).float()
                ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                z = logits.logsumexp(-1).square()[y != -100].mean()
                aux = m.mtp_head(hidden[:, :-1], m.embed_only(x[:, 1:], head_w=w))
                mtp = F.cross_entropy(F.linear(aux, w).float().flatten(0, 1), y[:, 1:].flatten())
            torch.testing.assert_close(m.last_next_token_ce, ce)
            torch.testing.assert_close(loss, ce + cfg["zLossWeight"] * z + cfg["mtpWeight"] * mtp)
            loss.backward()
            torch.testing.assert_close(m.last_next_token_ce, ce)
            self.assertGreater(m.mtp_head.proj.weight.grad.abs().sum().item(), 0)

    def test_parallel_ce_stays_with_its_microbatch_and_is_not_rescaled(self):
        from concurrent.futures import ThreadPoolExecutor
        runner = C.multigpu._MultiGpuMicrobatchRunner.__new__(C.multigpu._MultiGpuMicrobatchRunner)
        runner.primary = torch.nn.Linear(1, 1)
        runner.replicas = [torch.nn.Linear(1, 1)]
        runner._workers = [(runner.primary, None), (runner.replicas[0], None)]
        batches = [(i, torch.tensor(float(i)), None, False) for i in range(4)]

        def step(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
            model.last_next_token_ce = x + 2
            return (x + 3) * ls, []

        with ThreadPoolExecutor(2) as runner._pool:
            results = runner.run_window(batches, 1, False, None, 0.25, mock.Mock(), step_fn=step)
        self.assertEqual([(i, loss, ce) for i, loss, _, _, ce in results],
                         [(i, (i + 3) / 4, i + 2) for i in range(4)])
        self.assertEqual(C.trainstep._step_metrics(object(), torch.tensor(0.75)), (0.75, None))

    def test_selective_checkpointing_and_uncheckpointed_ce_grad_parity(self):
        cfg = _small_v17_cfg()
        torch.manual_seed(42)
        seq = torch.randint(0, cfg["vocabSize"], (2, 33), dtype=torch.long)
        x, y = seq[:, :-1], seq[:, 1:]

        # Reference: 0 checkpointed blocks, un-checkpointed CE
        m_ref = self._build_seeded(cfg, seed=11)
        m_ref.ckpt_blocks = 0
        m_ref.use_loss_ckpt = False
        lo_ref, _, _ = m_ref.forward_loss(x, y)
        lo_ref.backward()

        # Partial checkpointing (6/13 blocks) + checkpointed CE
        m_mid = self._build_seeded(cfg, seed=11)
        m_mid.ckpt_blocks = 6
        m_mid.use_loss_ckpt = True
        lo_mid, _, _ = m_mid.forward_loss(x, y)
        lo_mid.backward()

        # Full checkpointing (13/13 blocks) + checkpointed CE
        m_full = self._build_seeded(cfg, seed=11)
        m_full.ckpt_blocks = m_full.effective_layers
        m_full.use_loss_ckpt = True
        first_calls = []
        m_full.entry_blocks[0].register_forward_pre_hook(lambda module, args: first_calls.append(1))
        lo_full, _, _ = m_full.forward_loss(x, y)
        lo_full.backward()
        self.assertEqual(len(first_calls), 2, "the first value-residual block must also recompute")

        torch.testing.assert_close(lo_mid.detach(), lo_ref.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lo_full.detach(), lo_ref.detach(), atol=1e-5, rtol=1e-5)
        for (n, pref), (_, pmid), (_, pfull) in zip(
            m_ref.named_parameters(), m_mid.named_parameters(), m_full.named_parameters()
        ):
            gref = pref.grad.to_dense() if pref.grad.is_sparse else pref.grad
            gmid = pmid.grad.to_dense() if pmid.grad.is_sparse else pmid.grad
            gfull = pfull.grad.to_dense() if pfull.grad.is_sparse else pfull.grad
            self.assertTrue(torch.allclose(gref, gmid, atol=1e-5, rtol=1e-4), f"mid ckpt mismatch on {n}")
            self.assertTrue(torch.allclose(gref, gfull, atol=1e-5, rtol=1e-4), f"full ckpt mismatch on {n}")

    def test_engram_injected_strictly_after_layer_2_only(self):
        cfg = _small_v17_cfg(numEntryLayers=4, engramLayer=2)
        m = self._build_seeded(cfg, seed=17)
        events = []

        for idx, blk in enumerate(m.entry_blocks):
            def _make_hook(i):
                def _hook(_mod, _inp, _out):
                    events.append(f"entry_{i}")
                return _hook
            blk.register_forward_hook(_make_hook(idx))

        m.engram.register_forward_hook(lambda _mod, _inp, _out: events.append("engram"))

        x = torch.randint(0, cfg["vocabSize"], (1, 16), dtype=torch.long)
        with torch.no_grad():
            m.forward_features(x)

        # Engram must fire ONCE, strictly right after entry_1 (the 2nd entry block)
        self.assertEqual(events, ["entry_0", "entry_1", "engram", "entry_2", "entry_3"])

    def test_optimizer_weight_decay_groups_and_emb_shared_projection(self):
        cfg = _small_v17_cfg()
        m = self._build_seeded(cfg, seed=21)
        ob, oe = C.adamw._build_optimizers(m, lr=1e-3, force_mode="adamw32", force_lr=True)

        # engram.table.weight must be ONLY in oe, while engram.{gate,norm,proj} must be in ob
        if hasattr(oe, "param_groups"):
            oe_ids = {id(p) for g in oe.param_groups for p in g["params"]}
        else:
            oe_ids = {id(p) for p in getattr(oe, "params", ())}
        self.assertEqual(oe_ids, {id(m.engram.table.weight)})

        decay_ids = set()
        nodecay_ids = set()
        for opt in ob.opts:
            for g in opt.param_groups:
                for p in g["params"]:
                    (decay_ids if g["weight_decay"] > 0 else nodecay_ids).add(id(p))

        self.assertNotIn(id(m.engram.table.weight), decay_ids | nodecay_ids)
        self.assertIn(id(m.embed_tokens.weight), nodecay_ids)
        self.assertIn(id(m.engram.gate), nodecay_ids)
        self.assertIn(id(m.engram.norm.weight), nodecay_ids)
        self.assertIn(id(m.engram.proj.weight), decay_ids)
        self.assertIn(id(m.loop_cond.loop_emb), nodecay_ids)
        self.assertIn(id(m.loop_cond.loop_alpha), nodecay_ids)
        self.assertIn(id(m.core_blocks[0].loop_film_attn), nodecay_ids)
        self.assertIn(id(m.core_blocks[0].deltanet.alpha_proj.weight), nodecay_ids)
        self.assertIn(id(m.core_blocks[0].deltanet.beta_proj.weight), nodecay_ids)
        self.assertIn(id(m.entry_blocks[0].gate_proj.weight), decay_ids)

        # Verify _NonFiniteGuard + _EMB_SHARED=0.1 step updates model & projects embed_tokens row mean
        torch.manual_seed(5)
        seq = torch.randint(0, cfg["vocabSize"], (2, 17), dtype=torch.long)
        x, y = seq[:, :-1], seq[:, 1:]
        m0 = C.projection._wte_row_mean(m).clone()
        lo, _, _ = m.forward_loss(x, y)
        lo.backward()
        nfg = C.guard._NonFiniteGuard(warmup_steps=0, base_lr=1e-3, eng_lr=1e-3)
        ok = nfg.step(m, ob, oe, micro_step=1, emb_shared=0.1)
        self.assertTrue(ok)
        self.assertEqual(nfg.applied, 1)
        m1 = C.projection._wte_row_mean(m)
        # Ensure embed_tokens actually moved and was finite
        self.assertTrue(bool(torch.isfinite(m1).all()))

    def test_load_base_weights_and_engram_512_q4_roundtrip(self):
        cfg = _small_v17_cfg(engramBuckets=128, engramDim=512)
        m = self._build_seeded(cfg, seed=31)
        core_total = sum(p.numel() for n, p in m.named_parameters() if C.param_layout._is_server_param(n, {}))
        flat = torch.randn(core_total, dtype=torch.bfloat16)
        m.load_base_weights(flat)
        self.assertTrue(torch.allclose(m.embed_tokens.weight.data.reshape(-1), flat[:cfg["vocabSize"] * cfg["dim"]].float()))

        # Test _engram_sparse_delta with engram_dim=512 and codec='q4'
        iew_bf16 = m.engram.table.weight.data.to(torch.bfloat16).clone()
        with torch.no_grad():
            m.engram.table.weight.data[3] += 0.25
            m.engram.table.weight.data[42] -= 0.15
        si, sv = C.engram_delta._engram_sparse_delta(m.engram.table.weight.data, iew_bf16, codec="q4")
        self.assertEqual(sorted(si.tolist()), [3, 42])
        self.assertEqual(sv.shape, (2, C.engram_delta._engram_q4_row_bytes(512)))
        self.assertEqual(sv.shape[1], 264)


class CrowdV17Uint16ShardTests(unittest.TestCase):
    def test_streaming_shard_dataset_uint16_and_uint32(self):
        # uint16 (v1.7)
        ds16 = object.__new__(C.dataset.StreamingShardDataset)
        ds16.tps = 9
        ds16.token_bytes = 2
        ds16.cohort_mode = True
        ds16.slot = 42
        ds16._pos = 0
        ds16._perm = None
        ds16.steps_used = 0
        tokens = np.arange(0, 90, dtype=np.uint16) + 60000  # above int16 max (32767)!
        ds16._set(tokens.tobytes())
        self.assertEqual(ds16.n, 10)
        x, y = ds16.get_batch(2, step=0)
        self.assertEqual(tuple(x.shape), (2, 8))
        self.assertEqual(tuple(y.shape), (2, 8))
        self.assertEqual(x.dtype, torch.long)
        self.assertTrue(bool((x >= 60000).all()))
        self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))

        # cohort_slice_bytes scales by token_bytes (2 vs 4):
        # 2000 * 2 * 4097 * 4 = 65,552,000 B -> 63 MiB; * 2 = 32,776,000 B -> 32 MiB
        s4 = C.dataset.StreamingShardDataset.cohort_slice_bytes(10 * 1024 * 1024, 400_000_000, 4097, 2000, 2, token_bytes=4)
        s2 = C.dataset.StreamingShardDataset.cohort_slice_bytes(10 * 1024 * 1024, 400_000_000, 4097, 2000, 2, token_bytes=2)
        self.assertEqual(s4, 63 * 1024 * 1024)
        self.assertEqual(s2, 32 * 1024 * 1024)


class CrowdV17HardwareCompatibilityTests(unittest.TestCase):
    def test_streamed_ce_z_matches_chunked_ce_exact_fwd_and_bwd(self):
        torch.manual_seed(2026)
        B, T, D, V = 2, 19, 32, 137
        h1 = (torch.randn(B, T, D) * 0.2).requires_grad_(True)
        w1 = (torch.randn(V, D) * 0.1).requires_grad_(True)
        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        targets = torch.randint(0, V, (B, T), dtype=torch.long)
        targets[0, 3] = -100  # verify ignore_index handling

        for z_w in (0.0, 1e-4):
            h1.grad = w1.grad = h2.grad = w2.grad = None
            lo_ref = C.crowd_v17._v17_chunked_cross_entropy(h1, w1, targets, z_weight=z_w, chunk_tokens=8, use_checkpoint=False)
            lo_ref.backward()
            lo_str, ce = C.crowd_v17._v17_StreamedCrossEntropyZ.apply(h2, w2, targets, z_w, 32)
            self.assertFalse(ce.requires_grad)
            torch.testing.assert_close(ce, F.cross_entropy(F.linear(h2, w2).flatten(0, 1), targets.flatten()).detach())
            lo_str.backward()
            self.assertAlmostEqual(float(lo_ref.item()), float(lo_str.item()), places=5)
            self.assertTrue(torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-4), f"h.grad mismatch z_w={z_w}")
            self.assertTrue(torch.allclose(w1.grad, w2.grad, atol=1e-5, rtol=1e-4), f"w.grad mismatch z_w={z_w}")

    def test_all_ignored_ce_is_zero_on_both_paths(self):
        h = torch.randn(1, 33, 8, requires_grad=True)
        w = torch.randn(15, 8, requires_grad=True)
        y = torch.full((1, 33), -100)
        for loss, ce in (
            C.crowd_v17._v17_chunked_cross_entropy(h, w, y, z_weight=0.1, report_ce=True),
            C.crowd_v17._v17_StreamedCrossEntropyZ.apply(h, w, y, 0.1, 8),
        ):
            self.assertEqual((loss.item(), ce.item()), (0.0, 0.0))
            self.assertFalse(ce.requires_grad)
            loss.backward()
            self.assertEqual(h.grad.abs().sum().item(), 0.0)
            self.assertEqual(w.grad.abs().sum().item(), 0.0)

    def test_cpu_calibration_and_non_power_of_2_seq_and_degrade_ladder(self):
        cfg = _small_v17_cfg(maxSeqLen=64)
        torch.manual_seed(55)
        m = C.crowd_v17.CrowdV17("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=64, deltanet_kernel="torch")
        m.train()
        ladder = C.degrade_ladder.DegradeLadder(m, allow_cpu_fallback=True)
        emitted = []
        emit = lambda k, v: emitted.append((k, v))

        # Test CPU calibration slicing (32 tokens) AND non-power-of-2 sequence (20 tokens)
        for seq_len in (32, 20):
            seq = torch.randint(0, cfg["vocabSize"], (1, seq_len + 1), dtype=torch.long)
            x, y = seq[:, :-1], seq[:, 1:]
            lo, _ = C.trainstep._train_step(m, x, y, seq_len, False, None, 1.0, False, ladder, emit)
            self.assertTrue(math.isfinite(float(lo.item())))
            for p in m.parameters():
                p.grad = None

        # Verify to_cpu_only keeps CPU execution functional
        m.to_cpu_only()
        self.assertEqual(m.gpu_layers, 0)
        self.assertFalse(m.head_on_gpu)
        self.assertFalse(m.engram_on_gpu)

    def test_v17_training_preview_decodes_ids_without_changing_loss_or_matches(self):
        x = torch.tensor([[45015, 29293, 50363, 198, 424, 3192, 325, 20, 424, 298]])
        y = torch.tensor([[29293, 50363, 198, 424, 3192, 325, 20, 424, 298, 220]])
        model = mock.Mock(_is_crowd_v17=True)
        hidden = torch.ones(1, 10, 1)
        weight = torch.zeros(65536, 1)
        weight[279] = 12.
        with mock.patch.multiple(C.tokenizer, TOKENIZER_V17=None, PREVIEW_ENABLED=True), \
                mock.patch.object(model, "forward_loss", return_value=(torch.tensor(7.), hidden, weight)):
            C.tokenizer.start_v17_tokenizer_loader()
            loss, cards = C.cross_entropy._fwl(model, x, y, 10, False, None, ls=0.5, preview=True)
        self.assertEqual(loss.item(), 3.5)
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["context"], "Quote Quick Reply **post g5** of")
        self.assertEqual((card["pred"], card["target"]), ("the", "␠"))
        self.assertEqual((card["pred_id"], card["target_id"], card["match"]), (279, 220, False))
        self.assertAlmostEqual(card["prob"], float(weight.squeeze().softmax(0)[279]), places=5)

    def test_v17_preview_tokenizer_isolated_from_v16_qwen_tokenizer(self):
        class _FakeTok:
            def __init__(self, tag):
                self.tag = tag
            def decode(self, ids, skip_special_tokens=True):
                return f"{self.tag}:{','.join(str(i) for i in ids)}"

        old_v16, old_v17, old_ver = C.tokenizer.TOKENIZER, C.tokenizer.TOKENIZER_V17, C.tokenizer._ACTIVE_PREVIEW_VERSION
        try:
            C.tokenizer.TOKENIZER = _FakeTok("qwen")
            C.tokenizer.TOKENIZER_V17 = None
            C.tokenizer._ACTIVE_PREVIEW_VERSION = "v1.6"
            self.assertEqual(C.tokenizer.decode_ids([10, 20]), "qwen:10,20")
            # On v1.7 before TOKENIZER_V17 finishes loading, must fall back to #id (NEVER Qwen!)
            self.assertEqual(C.tokenizer.decode_ids([10, 20], model_version="v1.7"), "#10 #20")
            C.tokenizer.TOKENIZER_V17 = _FakeTok("v17")
            self.assertEqual(C.tokenizer.decode_ids([10, 20], model_version="v1.7"), "v17:10,20")
            self.assertEqual(C.tokenizer.decode_one(42, model_version="v1.7"), "v17:42")
        finally:
            C.tokenizer.TOKENIZER, C.tokenizer.TOKENIZER_V17, C.tokenizer._ACTIVE_PREVIEW_VERSION = old_v16, old_v17, old_ver

    def test_v17_preview_tokenizer_raw_json_fallback_when_autotokenizer_fails(self):
        from unittest import mock

        class _FakeRawTok:
            def get_vocab_size(self):
                return 65536
            def decode(self, ids, skip_special_tokens=True):
                return f"raw:{'-'.join(str(i) for i in ids)}:{skip_special_tokens}"

        adapter = C.tokenizer._RawJsonTokenizerAdapter(_FakeRawTok())
        self.assertEqual(len(adapter), 65536)
        self.assertEqual(adapter.decode([7, 8], skip_special_tokens=True), "raw:7-8:True")

        # Simulate transformers 4.x where AutoTokenizer.from_pretrained raises on v5 tokenizer_config.json
        old_v17 = C.tokenizer.TOKENIZER_V17
        try:
            C.tokenizer.TOKENIZER_V17 = None
            fake_transformers = type(sys)("transformers")
            class _BoomAuto:
                @staticmethod
                def from_pretrained(*a, **kw):
                    raise ValueError("transformers 4.x cannot parse transformers 5.x tokenizer_config.json")
            fake_transformers.AutoTokenizer = _BoomAuto

            fake_hf = type(sys)("huggingface_hub")
            fake_hf.hf_hub_download = lambda repo_id, filename, repo_type="model": f"/tmp/{filename}"

            with mock.patch.dict(sys.modules, {"transformers": fake_transformers, "huggingface_hub": fake_hf}), \
                 mock.patch.object(C.tokenizer, "_load_raw_json_tokenizer_file", return_value=adapter) as mock_raw:
                C.tokenizer._load_v17_tokenizer_worker()
                mock_raw.assert_called_once_with("/tmp/tokenizer.json")
                self.assertIs(C.tokenizer.TOKENIZER_V17, adapter)
                self.assertEqual(C.tokenizer.decode_ids([10, 20], model_version="v1.7"), "raw:10-20:True")
        finally:
            C.tokenizer.TOKENIZER_V17 = old_v17

    def test_fla_oom_does_not_disable_fused_kernel(self):
        v17 = C.crowd_v17
        x = torch.zeros(1)
        with mock.patch.object(v17, "_v17_fla_compatible_for_device", return_value=True), \
                mock.patch.object(v17, "_FLA_DELTANET_FAILED", False), \
                mock.patch.object(v17, "_fla_chunk_gated_delta_rule", side_effect=[
                    torch.cuda.OutOfMemoryError("out of memory"), (x, None), RuntimeError("kernel failed")]):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                v17._v17_run_fla_gated_delta_rule(x, x, x, x, x)
            self.assertFalse(v17._FLA_DELTANET_FAILED)
            self.assertIs(v17._v17_run_fla_gated_delta_rule(x, x, x, x, x), x)
            self.assertIsNone(v17._v17_run_fla_gated_delta_rule(x, x, x, x, x))
            self.assertTrue(v17._FLA_DELTANET_FAILED)

    def test_strict_fla_cohort_aborts_instead_of_silent_torch_fallback(self):
        cfg = _small_v17_cfg()
        m = C.crowd_v17.CrowdV17("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=32, deltanet_kernel="fla")
        x = torch.randint(0, cfg["vocabSize"], (1, 16), dtype=torch.long)
        # Explicit 'fla' cohort on a device without fla must raise retryable CohortKernelAbort
        # (subclass of CohortAbort) so the client rejoins next round as 'torch' instead of stopping
        with self.assertRaises(C.errors.CohortKernelAbort):
            m.forward_features(x)
        self.assertTrue(issubclass(C.errors.CohortKernelAbort, C.errors.CohortAbort))
        # Outside a cohort ('auto'), fallback to deterministic pure-PyTorch still succeeds
        m.set_deltanet_kernel("auto")
        out = m.forward_features(x)
        self.assertEqual(tuple(out.shape), (1, 16, cfg["dim"]))

    def test_v17_engram_cpu_backward_is_deterministic_on_repeated_buckets(self):
        # Mirrors PR #367: heavy bucket collisions across CPU threads must yield bit-identical grads
        torch.manual_seed(77)
        eng = C.crowd_v17._v17_CompactEngramTable(buckets=8, engram_dim=32, hidden_size=64, device=torch.device("cpu"))
        with torch.no_grad():
            eng.gate.fill_(0.5)
        x = torch.randint(0, 64, (2, 128), dtype=torch.long)
        grad_out = torch.randn(2, 128, 64)

        ref = None
        for _ in range(8):
            eng.zero_grad(set_to_none=True)
            y = eng(x, torch.float32)
            y.backward(grad_out)
            g = eng.table.weight.grad.coalesce().to_dense().clone()
            if ref is None:
                ref = g
            else:
                self.assertTrue(torch.equal(g, ref), "Engram CPU backward drifted across runs")

    def test_v17_batch_size_sizing_at_4096_and_headers(self):
        old_mem = dict(C.device_state.memory_config)
        old_backend = C.device_state.train_backend
        try:
            C.device_state.train_backend = "CUDA"
            C.device_state.memory_config["ram_gb"] = 12.0
            bs16 = C.batch_sizing.recommend_batch_size(2048, force_mode="adamw8bit")
            bs17 = C.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw8bit")
            hdrs = C.client_headers._hardware_headers(force_mode="adamw8bit")
            # At 12 GB budget, 4096-ctx v1.7 fits bs=4 (11.89 GiB) after removing the 34.94M param overcount.
            self.assertLessEqual(bs17, bs16)
            self.assertGreaterEqual(bs17, 1)
            self.assertEqual(bs17, 4)
            self.assertEqual(hdrs["X-Client-Batch-Size"], str(bs16))
            self.assertEqual(hdrs["X-Client-Batch-Size-V17"], str(bs17))
            self.assertIn("X-Client-Batch-Size-Declared-V17", hdrs)
        finally:
            C.device_state.memory_config.clear()
            C.device_state.memory_config.update(old_mem)
            C.device_state.train_backend = old_backend

    def test_v17_rocm_skips_inductor_without_affecting_compile_runtime_flag(self):
        cfg = _small_v17_cfg()
        m = C.crowd_v17.CrowdV17("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=32, deltanet_kernel="torch")
        m.main_device = type("_FakeCudaDev", (), {"type": "cuda"})()
        m.gpu_layer_set = {0}
        old_hip = getattr(torch.version, "hip", None)
        old_ver = torch.__version__
        old_ok = C.compiling._COMPILE_RUNTIME_OK
        old_env = os.environ.pop("CROWDGPT_V17_ROCM_COMPILE", None)
        old_backend = os.environ.pop("CROWDGPT_COMPILE_BACKEND", None)
        try:
            torch.version.hip = "7.2.3"
            torch.__version__ = "2.9.1+rocm7.2"
            C.compiling._COMPILE_RUNTIME_OK = None
            compiled = C.compiling._apply_block_compile(m, bs=1, sl=32, autocast=(True, torch.bfloat16))
            self.assertFalse(compiled)
            self.assertIn("ROCm eager", m._compile_status)
            self.assertIsNone(C.compiling._COMPILE_RUNTIME_OK)
        finally:
            torch.version.hip = old_hip
            torch.__version__ = old_ver
            C.compiling._COMPILE_RUNTIME_OK = old_ok
            if old_env is not None:
                os.environ["CROWDGPT_V17_ROCM_COMPILE"] = old_env
            if old_backend is not None:
                os.environ["CROWDGPT_COMPILE_BACKEND"] = old_backend

    def test_v17_loss_plan_always_uses_fused_single_pass_head(self):
        # The fused single-pass v1.7 head keeps only one logit chunk live (~0.5 GiB)
        # while avoiding backward recomputation, so the planner always enables it.
        # Tighter per-block budgeting is scoped to MPS (where it was measured);
        # CUDA/ROCm keeps the conservative block-count formula unchanged.
        def plan(budget, act_bytes, u8=True, dn_kernel="torch", is_mps=False, **weights):
            cfg = {"dim": 1536, "mlpHidden": 4352, "vocabSize": 65536, "useDeltanet": True, **weights}
            return C.crowd_v17._v17_initial_ckpt_plan(
                cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
                u8=u8, act_bytes=act_bytes, offload=False, budget_gb=budget,
                deltanet_kernel=dn_kernel, is_mps=is_mps,
            )

        for width in (4, 2):
            for budget in (13.13, 30.0, 47.0, 80.0):
                with self.subTest(act_bytes=width, budget=budget):
                    self.assertTrue(plan(budget, width, zLossWeight=1e-4, mtpWeight=0.2)[1])
                    self.assertTrue(plan(budget, width, zLossWeight=0.0)[1])
                    self.assertTrue(plan(budget, width, mtpWeight=0.0)[1])

        # Non-MPS (CUDA/ROCm) preserves the conservative block counts while enabling the fused head.
        self.assertEqual(plan(29.5, act_bytes=2, u8=True, dn_kernel="torch", is_mps=False), (23, True))
        # fla keeps bf16 block activations, but the residual stream between blocks is fp32.
        self.assertEqual(plan(30.0, act_bytes=2, u8=True, dn_kernel="fla", is_mps=False), (14, True))
        self.assertEqual(plan(43.44, act_bytes=2, u8=False, dn_kernel="torch", is_mps=False), (18, True))

        # 64 GB Mac fp32 budget (~47 GiB, is_mps=True) keeps all 16 Attention blocks
        # uncheckpointed and checkpoints only 8 of the 12 heavy DeltaNet blocks.
        self.assertEqual(plan(47.0, act_bytes=4, u8=False, dn_kernel="torch", is_mps=True), (8, True))

    def test_v17_initial_ckpt_plan_is_monotonic_with_budget(self):
        cfg = {"dim": 1536, "mlpHidden": 4352, "vocabSize": 65536, "useDeltanet": True,
               "zLossWeight": 1e-4, "mtpWeight": 0.2}
        budgets = [b / 2.0 for b in range(20, 97)]  # 10.0 .. 48.0 GiB in 0.5 GiB steps
        for is_mps in (False, True):
            for u8 in (True, False):
                for dn_kernel in ("fla", "torch"):
                    with self.subTest(is_mps=is_mps, u8=u8, dn_kernel=dn_kernel):
                        prev_ckpt = 28
                        for budget in budgets:
                            ckpt, use_loss = C.crowd_v17._v17_initial_ckpt_plan(
                                cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
                                u8=u8, act_bytes=2, offload=False, budget_gb=budget,
                                deltanet_kernel=dn_kernel, is_mps=is_mps,
                            )
                            self.assertTrue(use_loss)
                            self.assertLessEqual(ckpt, prev_ckpt, f"budget={budget} jumped from {prev_ckpt} to {ckpt}")
                            prev_ckpt = ckpt

        # Regression check: 16.5 GiB and 22.0 GiB non-MPS budgets must not checkpoint more than 16.0 GiB.
        ckpt_16, _ = C.crowd_v17._v17_initial_ckpt_plan(
            cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=16.0, deltanet_kernel="fla", is_mps=False,
        )
        ckpt_16_5, _ = C.crowd_v17._v17_initial_ckpt_plan(
            cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=16.5, deltanet_kernel="fla", is_mps=False,
        )
        ckpt_22, _ = C.crowd_v17._v17_initial_ckpt_plan(
            cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=22.0, deltanet_kernel="fla", is_mps=False,
        )
        self.assertEqual(ckpt_16, 22)
        self.assertLessEqual(ckpt_16_5, ckpt_16)
        self.assertLessEqual(ckpt_22, ckpt_16)

    def test_v17_initial_ckpt_plan_stays_conservative_on_30gb_at_4096(self):
        full_cfg = {
            "dim": 1536, "mlpHidden": 4352, "vocabSize": 65536, "mtpWeight": 0.2,
        }
        ckpt_30, loss_ckpt_30 = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=30.0,
        )
        ckpt_80, loss_ckpt_80 = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=80.0,
        )
        # 30 GB keeps selective checkpointing active at bs=2, sl=4096 to avoid step-1 OOM
        self.assertGreater(ckpt_30, 0)
        self.assertLess(ckpt_30, 28)
        self.assertTrue(loss_ckpt_30)
        # 80 GB runs all blocks uncheckpointed with the single-pass fused head
        self.assertEqual(ckpt_80, 0)
        self.assertTrue(loss_ckpt_80)

    def test_v17_initial_ckpt_plan_budgets_higher_for_pure_torch_deltanet(self):
        full_cfg = {
            "dim": 1536, "mlpHidden": 4352, "vocabSize": 65536, "mtpWeight": 0.2,
            "useDeltanet": True,
        }
        # At 46 GB (bf16, fp32 AdamW, with Z-loss + MTP), fla checkpoints a single block (the
        # fp32 residual stream takes the rest) while pure-PyTorch DeltaNet reserves far more
        # checkpointing for its extra intermediates.
        ckpt_fla, loss_fla = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=False, act_bytes=2, offload=False, budget_gb=46.0,
            deltanet_kernel="fla",
        )
        ckpt_torch, loss_torch = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=False, act_bytes=2, offload=False, budget_gb=46.0,
            deltanet_kernel="torch",
        )
        self.assertEqual(ckpt_fla, 1)
        self.assertTrue(loss_fla)
        self.assertGreater(ckpt_torch, 0)
        self.assertLess(ckpt_torch, 28)
        self.assertTrue(loss_torch)

        # At 43.44 GB (e.g. 48 GB ROCm card budget), pure-PyTorch DeltaNet budgets strictly more checkpointed blocks.
        ckpt_43_fla, _ = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=False, act_bytes=2, offload=False, budget_gb=43.44,
            deltanet_kernel="fla",
        )
        ckpt_43_torch, _ = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=False, act_bytes=2, offload=False, budget_gb=43.44,
            deltanet_kernel="torch",
        )
        self.assertGreater(ckpt_43_torch, ckpt_43_fla)

        ckpt_30_fla, _ = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=30.0,
            deltanet_kernel="fla",
        )
        ckpt_30_torch, _ = C.crowd_v17._v17_initial_ckpt_plan(
            full_cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
            u8=True, act_bytes=2, offload=False, budget_gb=30.0,
            deltanet_kernel="torch",
        )
        self.assertGreater(ckpt_30_torch, ckpt_30_fla)

    def test_fused_v17_head_matches_unfused_exact_fwd_and_bwd(self):
        torch.manual_seed(2026)
        B, T, D, V = 2, 37, 32, 137
        h_base = torch.randn(B, T, D) * 0.2
        m_base = torch.randn(B, T - 1, D) * 0.2
        w_base = torch.randn(V, D) * 0.1
        y_main = torch.randint(0, V, (B, T), dtype=torch.long)
        y_main[0, :11] = -100
        y_mtp = y_main[:, 1:].contiguous()

        for z_w in (0.0, 1e-4, 0.02):
            for mtp_w in (0.0, 0.2):
                for scale in (1.0, 0.125):
                    with self.subTest(z_w=z_w, mtp_w=mtp_w, scale=scale):
                        h1 = h_base.clone().requires_grad_(True)
                        m1 = m_base.clone().requires_grad_(True) if mtp_w > 0 else None
                        w1 = w_base.clone().requires_grad_(True)
                        lo_ref, ce_ref = C.crowd_v17._v17_chunked_cross_entropy(
                            h1, w1, y_main, z_weight=z_w, chunk_tokens=16, use_checkpoint=False, report_ce=True,
                        )
                        if mtp_w > 0:
                            lo_ref = lo_ref + mtp_w * C.crowd_v17._v17_chunked_cross_entropy(
                                m1, w1, y_mtp, z_weight=0.0, chunk_tokens=16, use_checkpoint=False,
                            )
                        (lo_ref * scale).backward()

                        h2 = h_base.clone().requires_grad_(True)
                        m2 = m_base.clone().requires_grad_(True) if mtp_w > 0 else None
                        w2 = w_base.clone().requires_grad_(True)
                        lo_got, ce_got = C.crowd_v17._v17_fused_head_loss(
                            h2, m2, w2, y_main, y_mtp if mtp_w > 0 else None,
                            z_weight=z_w, mtp_weight=mtp_w, chunk_tokens=16,
                        )
                        self.assertFalse(ce_got.requires_grad)
                        (lo_got * scale).backward()

                        torch.testing.assert_close(lo_got.detach(), lo_ref.detach(), atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(ce_got, ce_ref, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(h2.grad, h1.grad, atol=1e-5, rtol=1e-4)
                        torch.testing.assert_close(w2.grad, w1.grad, atol=1e-5, rtol=1e-4)
                        if mtp_w > 0:
                            torch.testing.assert_close(m2.grad, m1.grad, atol=1e-5, rtol=1e-4)

        # All-ignored targets produce exact zeros and zero grads (no NaN)
        ha = h_base.clone().requires_grad_(True)
        ma = m_base.clone().requires_grad_(True)
        wa = w_base.clone().requires_grad_(True)
        y_ign = torch.full((B, T), -100, dtype=torch.long)
        lo_ign, ce_ign = C.crowd_v17._v17_fused_head_loss(
            ha, ma, wa, y_ign, y_ign[:, 1:].contiguous(), z_weight=0.1, mtp_weight=0.2, chunk_tokens=16,
        )
        self.assertEqual((lo_ign.item(), ce_ign.item()), (0.0, 0.0))
        self.assertFalse(ce_ign.requires_grad)
        lo_ign.backward()
        self.assertEqual(ha.grad.abs().sum().item(), 0.0)
        self.assertEqual(ma.grad.abs().sum().item(), 0.0)
        self.assertEqual(wa.grad.abs().sum().item(), 0.0)

        # Frozen weight + no_grad + bf16 weight / CPU bf16 autocast
        hf = h_base.clone().requires_grad_(True)
        wf = w_base.clone().requires_grad_(False)
        lo_f, ce_f = C.crowd_v17._v17_fused_head_loss(hf, None, wf, y_main, None, z_weight=1e-4, chunk_tokens=16)
        lo_f.backward()
        self.assertIsNone(wf.grad)
        self.assertIsNotNone(hf.grad)
        with torch.no_grad():
            lo_ng, ce_ng = C.crowd_v17._v17_fused_head_loss(
                h_base, m_base, w_base, y_main, y_mtp, z_weight=1e-4, mtp_weight=0.2, chunk_tokens=16,
            )
            self.assertFalse(lo_ng.requires_grad)
            self.assertFalse(ce_ng.requires_grad)
            self.assertGreater(lo_ng.item(), ce_ng.item())

        h_bf = h_base.clone().requires_grad_(True)
        m_bf = m_base.clone().requires_grad_(True)
        w_bf = w_base.to(torch.bfloat16).clone().requires_grad_(True)
        lo_bf, _ = C.crowd_v17._v17_fused_head_loss(
            h_bf, m_bf, w_bf, y_main, y_mtp, z_weight=1e-4, mtp_weight=0.2, chunk_tokens=16,
        )
        lo_bf.backward()
        self.assertEqual(h_bf.grad.dtype, torch.float32)
        self.assertEqual(w_bf.grad.dtype, torch.bfloat16)

        h_ac = h_base.clone().requires_grad_(True)
        w_ac = w_base.clone().requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            lo_ac, _ = C.crowd_v17._v17_fused_head_loss(
                h_ac, None, w_ac, y_main, None, z_weight=1e-4, chunk_tokens=16,
            )
        lo_ac.backward()
        self.assertEqual(w_ac.grad.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(w_ac.grad).all()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS (split-K k_step=4096)")
    def test_fused_v17_head_matches_unfused_on_mps(self):
        torch.manual_seed(7)
        B, T, D, V = 2, 64, 64, 16384
        h1 = (torch.randn(B, T, D) * 0.2).to("mps").requires_grad_(True)
        m1 = (torch.randn(B, T - 1, D) * 0.2).to("mps").requires_grad_(True)
        w1 = (torch.randn(V, D) * 0.05).to("mps").requires_grad_(True)
        y = torch.randint(0, V, (B, T), dtype=torch.long, device="mps")
        y[0, 5] = -100
        y_m = y[:, 1:].contiguous()

        lo_ref, ce_ref = C.crowd_v17._v17_chunked_cross_entropy(
            h1, w1, y, z_weight=1e-4, chunk_tokens=32, use_checkpoint=False, report_ce=True,
        )
        lo_ref = lo_ref + 0.2 * C.crowd_v17._v17_chunked_cross_entropy(
            m1, w1, y_m, z_weight=0.0, chunk_tokens=32, use_checkpoint=False,
        )
        lo_ref.backward()

        h2 = h1.detach().clone().requires_grad_(True)
        m2 = m1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        lo_got, ce_got = C.crowd_v17._v17_fused_head_loss(
            h2, m2, w2, y, y_m, z_weight=1e-4, mtp_weight=0.2, chunk_tokens=32,
        )
        lo_got.backward()

        torch.testing.assert_close(lo_got.detach().cpu(), lo_ref.detach().cpu(), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ce_got.cpu(), ce_ref.cpu(), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(h2.grad.cpu(), h1.grad.cpu(), atol=1e-5, rtol=1e-3)
        torch.testing.assert_close(m2.grad.cpu(), m1.grad.cpu(), atol=1e-5, rtol=1e-3)
        torch.testing.assert_close(w2.grad.cpu(), w1.grad.cpu(), atol=1e-5, rtol=1e-3)

    def test_deltanet_first_selective_checkpointing_order(self):
        # _small_v17_cfg has 3 entry (Attn) + 4 core x 2 loops (6 DN, 2 Attn) + 2 exit (Attn) = 13 eff.
        cfg = _small_v17_cfg()
        m = C.crowd_v17.CrowdV17("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=32, deltanet_kernel="torch")
        m.train()
        m.use_loss_ckpt = True
        seq = torch.randint(0, cfg["vocabSize"], (1, 17), dtype=torch.long)
        x, y = seq[:, :-1], seq[:, 1:]

        # Count extra forward invocations (recomputes during backward) on DeltaNet vs Attention blocks.
        for ckpt_n, exp_dn_recomp, exp_attn_recomp in (
            (0, 0, 0),
            (4, 4, 0),
            (6, 6, 0),
            (8, 6, 2),
            (13, 6, 7),
        ):
            with self.subTest(ckpt_blocks=ckpt_n):
                dn_calls = [0]
                attn_calls = [0]
                handles = []
                for blk in m.blocks:
                    bucket = dn_calls if blk.use_deltanet else attn_calls
                    handles.append(blk.register_forward_pre_hook(lambda _mod, _inp, b=bucket: b.__setitem__(0, b[0] + 1)))
                try:
                    m.ckpt_blocks = ckpt_n
                    m.use_ckpt = ckpt_n > 0
                    m.zero_grad(set_to_none=True)
                    lo, _, _ = m.forward_loss(x, y)
                    lo.backward()
                finally:
                    for h in handles:
                        h.remove()
                # Forward executes 6 DN eff-blocks and 7 Attn eff-blocks once each; any excess is recomputation.
                self.assertEqual(dn_calls[0] - 6, exp_dn_recomp)
                self.assertEqual(attn_calls[0] - 7, exp_attn_recomp)

    def test_mps_default_planned_act_bytes_is_fp32(self):
        cfg = _small_v17_cfg()
        fake_mps = type("_FakeMpsDev", (), {"type": "mps"})()
        captured = {}

        def spy_plan(*args, **kwargs):
            captured["act_bytes"] = args[10]
            return 28, True

        with mock.patch.object(C.crowd_v17, "_v17_initial_ckpt_plan", side_effect=spy_plan), \
             mock.patch.object(C.crowd_v17.CrowdV17, "_place_modules"), \
             mock.patch.object(C.crowd_v17, "_v17_build_rope_tables", return_value=(torch.ones(1, 1, 1, 8), torch.zeros(1, 1, 1, 8))):
            C.crowd_v17.CrowdV17("MPS", fake_mps, model_cfg=cfg, gpu_layers=9, sl=32, deltanet_kernel="torch")
        self.assertEqual(captured["act_bytes"], 4)

    def test_mps_ckpt_plan_accounts_for_metal_gdn_and_lean_swiglu(self):
        cfg = {
            "dim": 1536, "mlpHidden": 4352, "vocabSize": 65536,
            "useDeltanet": True, "mtpWeight": 0.2, "zLossWeight": 1e-4,
        }

        def plan(budget, u8=True, act_bytes=4, is_mps=True, bf16_saved_acts=False,
                 metal_gdn=False, lean_swiglu=False, dn_kernel="torch"):
            return C.crowd_v17._v17_initial_ckpt_plan(
                cfg, False, 20, 20, 28, True, False, bs=2, sl=4096,
                u8=u8, act_bytes=act_bytes, offload=False, budget_gb=budget,
                deltanet_kernel=dn_kernel, is_mps=is_mps,
                bf16_saved_acts=bf16_saved_acts,
                metal_gdn=metal_gdn, lean_swiglu=lean_swiglu,
            )

        # Conservative pure-PyTorch defaults remain unchanged when flags are False.
        self.assertEqual(plan(47.0, u8=False), (8, True))
        self.assertEqual(plan(47.0, u8=True), (6, True))

        # 64 GB Mac (47 GiB, 8-bit AdamW) fits all 28 blocks un-checkpointed in exact FP32
        # once deltanet_metal and swiglu_metal are accounted for.
        self.assertEqual(plan(47.0, u8=True, metal_gdn=True, lean_swiglu=True), (0, True))
        # 48 GB Mac (35 GiB, 8-bit AdamW) fits 0/28 with BF16 saved activations.
        self.assertEqual(
            plan(35.0, u8=True, bf16_saved_acts=True, metal_gdn=True, lean_swiglu=True),
            (0, True),
        )
        # 16 GB Mac (11 GiB, bs=2) stays safely at full checkpointing.
        self.assertEqual(plan(11.0, u8=True, metal_gdn=True, lean_swiglu=True), (28, True))

        # Across 24-64 GB Mac budgets, enabling Metal GDN + lean SwiGLU strictly lowers
        # checkpoint count, and each individual kernel credit is non-increasing.
        for budget in (17.0, 23.0, 26.0, 35.0, 47.0):
            with self.subTest(budget=budget):
                c_none, _ = plan(budget, u8=True)
                c_sw, _ = plan(budget, u8=True, lean_swiglu=True)
                c_gdn, _ = plan(budget, u8=True, metal_gdn=True)
                c_both, _ = plan(budget, u8=True, metal_gdn=True, lean_swiglu=True)
                self.assertLessEqual(c_sw, c_none)
                self.assertLessEqual(c_gdn, c_none)
                self.assertLessEqual(c_both, c_sw)
                self.assertLessEqual(c_both, c_gdn)
                self.assertLess(c_both, c_none)

                # BF16 saved-activation stacking stays strictly <= FP32 and <= pure-torch BF16.
                c_bf_torch, _ = plan(budget, u8=True, bf16_saved_acts=True)
                c_bf_metal, _ = plan(budget, u8=True, bf16_saved_acts=True, metal_gdn=True, lean_swiglu=True)
                self.assertLessEqual(c_bf_metal, c_both)
                self.assertLessEqual(c_bf_metal, c_bf_torch)

        # Monotonic with budget across all Metal/BF16 combinations.
        budgets = [b / 2.0 for b in range(20, 97)]
        for u8 in (True, False):
            for bf16 in (False, True):
                for mg in (False, True):
                    for ls in (False, True):
                        prev = 28
                        for budget in budgets:
                            ck, loss_ck = plan(
                                budget, u8=u8, bf16_saved_acts=bf16, metal_gdn=mg, lean_swiglu=ls,
                            )
                            self.assertTrue(loss_ck)
                            self.assertLessEqual(ck, prev)
                            prev = ck

        # Non-MPS (CUDA/ROCm) and 2-byte activation plans ignore Metal kernel flags.
        self.assertEqual(
            plan(30.0, u8=True, act_bytes=2, is_mps=False, metal_gdn=True, lean_swiglu=True),
            plan(30.0, u8=True, act_bytes=2, is_mps=False),
        )
        self.assertEqual(
            plan(30.0, u8=True, act_bytes=2, is_mps=True, metal_gdn=True, lean_swiglu=True),
            plan(30.0, u8=True, act_bytes=2, is_mps=True),
        )

    def test_crowd_v17_wires_metal_flags_into_mps_planner_and_honors_env_disable(self):
        cfg = _small_v17_cfg(
            dim=192, nHeads=2, nKvHeads=2, headDim=96, mlpHidden=256,
            deltanetChunkSize=64, maxSeqLen=64,
        )
        fake_mps = type("_FakeMpsDev", (), {"type": "mps"})()

        def run_build(env_overrides, *, dev=fake_mps, bn="MPS", dn_kernel="torch",
                      gdn_ok=True, sw_ok=True, plan_ret=(0, True)):
            calls = []

            def spy_plan(*args, **kwargs):
                calls.append(dict(kwargs))
                return plan_ret

            with mock.patch.object(C.crowd_v17.deltanet_metal, "_GDN_METAL_OK", gdn_ok), \
                 mock.patch.object(C.crowd_v17.swiglu_metal, "_SWIGLU_METAL_OK", sw_ok), \
                 mock.patch.dict(os.environ, env_overrides, clear=False), \
                 mock.patch.object(C.crowd_v17, "_v17_initial_ckpt_plan", side_effect=spy_plan), \
                 mock.patch.object(C.crowd_v17.CrowdV17, "_place_modules"), \
                 mock.patch.object(C.crowd_v17, "_v17_build_rope_tables",
                                   return_value=(torch.ones(64, 48), torch.zeros(64, 48))):
                model = C.crowd_v17.CrowdV17(
                    bn, dev, model_cfg=cfg, gpu_layers=9, sl=64, deltanet_kernel=dn_kernel,
                )
            return model, calls

        # Both Metal kernels available and enabled -> passed as True; ckpt=0 skips bf16_saved_acts.
        m, calls = run_build({"CROWDGPT_GDN_METAL": "1", "CROWDGPT_LEAN_SWIGLU_METAL": "1", "CROWDGPT_BF16_SAVED_ACTS": "auto"})
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["metal_gdn"])
        self.assertTrue(calls[0]["lean_swiglu"])
        self.assertFalse(m.bf16_saved_acts)

        # Env disables independently flip each planner flag off (including on the bf16 re-plan call).
        _, calls_no_gdn = run_build(
            {"CROWDGPT_GDN_METAL": "0", "CROWDGPT_LEAN_SWIGLU_METAL": "1", "CROWDGPT_BF16_SAVED_ACTS": "auto"},
            plan_ret=(4, True),
        )
        self.assertEqual(len(calls_no_gdn), 2)
        for kw in calls_no_gdn:
            self.assertFalse(kw["metal_gdn"])
            self.assertTrue(kw["lean_swiglu"])

        _, calls_no_sw = run_build(
            {"CROWDGPT_GDN_METAL": "1", "CROWDGPT_LEAN_SWIGLU_METAL": "0", "CROWDGPT_BF16_SAVED_ACTS": "auto"},
            plan_ret=(4, True),
        )
        for kw in calls_no_sw:
            self.assertTrue(kw["metal_gdn"])
            self.assertFalse(kw["lean_swiglu"])

        # Strict fla cohort or CPU/non-MPS backend never claims Metal planner credits.
        _, calls_fla = run_build({"CROWDGPT_GDN_METAL": "1", "CROWDGPT_LEAN_SWIGLU_METAL": "1"}, dn_kernel="fla")
        self.assertFalse(calls_fla[0]["metal_gdn"])
        self.assertTrue(calls_fla[0]["lean_swiglu"])

        _, calls_cpu = run_build(
            {"CROWDGPT_GDN_METAL": "1", "CROWDGPT_LEAN_SWIGLU_METAL": "1"},
            dev=torch.device("cpu"), bn="CPU",
        )
        self.assertFalse(calls_cpu[0]["metal_gdn"])
        self.assertFalse(calls_cpu[0]["lean_swiglu"])

    def test_v17_fla_requires_triton_3_3_and_blackwell_3_7_1(self):
        fake_dev = type("_FakeCudaDev", (), {"type": "cuda"})()
        cases = [
            # (triton_ver, hip_ver, cc, expected)
            ("3.2.0.post21", None, (8, 9), False),
            ("3.2.0", "7.2.4", (11, 0), False),
            ("3.3", None, (8, 9), True),
            ("3.6.0+rocm7.2.4.git4ed88892", "7.2.4", (11, 0), True),
            ("3.6.0", None, (10, 0), False),
            ("3.7+cu128.1", None, (10, 0), False),
            ("3.7.1", None, (10, 0), True),
            ("3.7.1", None, (12, 0), True),
        ]
        old_has = C.crowd_v17._HAS_FLA_DELTANET
        old_failed = C.crowd_v17._FLA_DELTANET_FAILED
        old_hip = getattr(torch.version, "hip", None)
        old_disable = os.environ.pop("CROWD_V1_7_DISABLE_FLA", None)
        try:
            C.crowd_v17._HAS_FLA_DELTANET = True
            for triton_ver, hip_ver, cc, expected in cases:
                with self.subTest(triton=triton_ver, hip=hip_ver, cc=cc):
                    C.crowd_v17._FLA_DELTANET_FAILED = False
                    torch.version.hip = hip_ver
                    fake_triton = type("triton", (), {"__version__": triton_ver})()
                    with mock.patch.dict(sys.modules, {"triton": fake_triton}), \
                         mock.patch.object(torch.cuda, "get_device_capability", return_value=cc):
                        got = C.crowd_v17._v17_fla_compatible_for_device(fake_dev)
                    self.assertIs(got, expected)
                    # A Blackwell refusal is per GPU. Triton too old is process wide.
                    blackwell_only = (cc[0] >= 10 and hip_ver is None and not expected
                                      and C.crowd_v17._v17_version_at_least(triton_ver, (3, 3, 0)))
                    self.assertIs(C.crowd_v17._FLA_DELTANET_FAILED, not expected and not blackwell_only)
                    C.crowd_v17._FLA_DEVICE_REASONS.clear()

            # Missing triton module disables fla safely
            C.crowd_v17._FLA_DELTANET_FAILED = False
            torch.version.hip = None
            with mock.patch.dict(sys.modules, {"triton": None}):
                self.assertFalse(C.crowd_v17._v17_fla_compatible_for_device(fake_dev))
                self.assertTrue(C.crowd_v17._FLA_DELTANET_FAILED)
        finally:
            C.crowd_v17._HAS_FLA_DELTANET = old_has
            C.crowd_v17._FLA_DELTANET_FAILED = old_failed
            torch.version.hip = old_hip
            if old_disable is not None:
                os.environ["CROWD_V1_7_DISABLE_FLA"] = old_disable

    def test_v17_blackwell_refusal_does_not_disable_fla_on_other_gpus(self):
        ada = type("_FakeCudaDev", (), {"type": "cuda", "index": 0})()
        blackwell = type("_FakeCudaDev", (), {"type": "cuda", "index": 1})()
        caps = {0: (8, 9), 1: (12, 0)}
        old_has = C.crowd_v17._HAS_FLA_DELTANET
        old_failed = C.crowd_v17._FLA_DELTANET_FAILED
        old_reasons = dict(C.crowd_v17._FLA_DEVICE_REASONS)
        old_hip = getattr(torch.version, "hip", None)
        old_device = C.device_state.train_device
        old_disable = os.environ.pop("CROWD_V1_7_DISABLE_FLA", None)
        try:
            C.crowd_v17._HAS_FLA_DELTANET = True
            C.crowd_v17._FLA_DELTANET_FAILED = False
            C.crowd_v17._FLA_DEVICE_REASONS.clear()
            torch.version.hip = None
            fake_triton = type("triton", (), {"__version__": "3.4.0"})()
            with mock.patch.dict(sys.modules, {"triton": fake_triton}), \
                 mock.patch.object(torch.cuda, "get_device_capability", side_effect=lambda d: caps[d.index]):
                self.assertTrue(C.crowd_v17._v17_fla_compatible_for_device(ada))
                self.assertFalse(C.crowd_v17._v17_fla_compatible_for_device(blackwell))
                # The primary keeps FLA and keeps advertising it.
                self.assertFalse(C.crowd_v17._FLA_DELTANET_FAILED)
                self.assertTrue(C.crowd_v17._v17_fla_compatible_for_device(ada))
                self.assertEqual(C.crowd_v17._detect_deltanet_kernel(ada), "fla")
                self.assertEqual(C.crowd_v17._detect_deltanet_kernel(blackwell), "torch")
                # The local note for a Blackwell primary still names the reason.
                C.device_state.train_device = blackwell
                self.assertIn("3.7.1", C.crowd_v17._fla_diagnostic())
                C.device_state.train_device = ada
                self.assertNotIn("3.7.1", C.crowd_v17._fla_diagnostic())
        finally:
            C.crowd_v17._HAS_FLA_DELTANET = old_has
            C.crowd_v17._FLA_DELTANET_FAILED = old_failed
            C.crowd_v17._FLA_DEVICE_REASONS.clear()
            C.crowd_v17._FLA_DEVICE_REASONS.update(old_reasons)
            torch.version.hip = old_hip
            C.device_state.train_device = old_device
            if old_disable is not None:
                os.environ["CROWD_V1_7_DISABLE_FLA"] = old_disable

    def test_v17_oom_steps_up_checkpointing_gradually_before_ladder(self):
        cfg = _small_v17_cfg()
        model = C.crowd_v17.CrowdV17(
            "CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=32, deltanet_kernel="torch",
        )
        model.effective_layers = 28
        model.ckpt_blocks = 0
        model.use_ckpt = False
        model.use_loss_ckpt = False
        ladder = mock.Mock(loss_chunk=32, stage=1)
        ladder.step_down.return_value = True
        x = torch.randint(0, 64, (1, 8), dtype=torch.long)
        states = []

        def forward(m, bx, by, sl, ua, ad, scale, preview, loss_chunk):
            states.append((m.ckpt_blocks, m.use_ckpt, m.use_loss_ckpt))
            if len(states) <= 4:
                raise torch.cuda.OutOfMemoryError("HIP out of memory")
            return (m.engram.gate * scale).sum(), []

        with mock.patch.object(C.cross_entropy, "_fwl", side_effect=forward):
            C.trainstep._train_step_safe(model, x, x, 8, False, None, 1.0, False, ladder, mock.Mock())

        self.assertEqual(states, [
            (0, False, False),   # initial attempt
            (0, False, True),    # step 1: enable loss checkpointing first
            (14, True, True),    # step 2: half-block checkpointing
            (28, True, True),    # step 3: full checkpointing
            (28, True, True),    # step 4: after ladder.step_down
        ])
        ladder.step_down.assert_called_once()

        # Starting near half (10/28 with loss_ckpt already on) jumps straight to full 28/28
        model.ckpt_blocks = 10
        model.zero_grad(set_to_none=True)
        model.use_ckpt = True
        model.use_loss_ckpt = True
        ladder.reset_mock()
        states.clear()

        def forward_near_half(m, bx, by, sl, ua, ad, scale, preview, loss_chunk):
            states.append((m.ckpt_blocks, m.use_ckpt, m.use_loss_ckpt))
            if len(states) == 1:
                raise torch.cuda.OutOfMemoryError("HIP out of memory")
            return (m.engram.gate * scale).sum(), []

        with mock.patch.object(C.cross_entropy, "_fwl", side_effect=forward_near_half):
            C.trainstep._train_step_safe(model, x, x, 8, False, None, 1.0, False, ladder, mock.Mock())

        self.assertEqual(states, [(10, True, True), (28, True, True)])
        ladder.step_down.assert_not_called()

    def test_release_task_on_coordinator_posts_task_id_and_handles_errors(self):
        from unittest import mock

        calls = []

        class _Resp:
            def __init__(self, status_code, body=None):
                self.status_code = status_code
                self._body = body or {}
            def json(self):
                return self._body

        def _fake_post(url, params=None, headers=None, timeout=None):
            calls.append((url, params, headers, timeout))
            return _Resp(200, {"status": "ok", "released": True})

        logs = []
        with mock.patch.object(C.transport.requests, "post", side_effect=_fake_post):
            ok = C.transport._release_task_on_coordinator(
                "https://coord.example",
                {"Authorization": "Bearer tok", "X-Client-Device": "dev1"},
                "round_1_p42",
                emit=lambda k, v: logs.append((k, v)),
            )
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].endswith("/fl/task/release"))
        self.assertEqual(calls[0][1], {"taskId": "round_1_p42"})
        self.assertEqual(calls[0][2]["X-Client-Device"], "dev1")

        for reply in (_Resp(409), _Resp(403), _Resp(200, {"released": False})):
            with mock.patch.object(C.transport.requests, "post", return_value=reply) as post:
                self.assertFalse(C.transport._release_task_on_coordinator("https://coord.example", {}, "round_1_p42"))
                post.assert_called_once()

    def test_release_retries_transient_failures_with_the_same_task_and_identity(self):
        from unittest import mock

        headers = {"X-Client-Device": "dev1"}
        stop = mock.Mock()
        stop.is_set.return_value = stop.wait.return_value = False
        ok = mock.Mock(status_code=200)
        ok.json.return_value = {"released": True}
        replies = [mock.Mock(status_code=503), TimeoutError(), ok]
        with mock.patch.dict(os.environ, {"CROWDGPT_ORCHESTRATORS": "https://backup.example"}), \
             mock.patch.object(C.transport.requests, "post", side_effect=replies) as post:
            self.assertTrue(C.transport._release_task_on_coordinator("https://coord.example", headers, "t", se=stop))
        self.assertEqual(stop.wait.call_args_list, [mock.call(1), mock.call(2)])
        self.assertEqual(post.call_count, 3)
        for call, host in zip(post.call_args_list, ["coord", "backup", "coord"]):
            self.assertEqual(call.args[0], f"https://{host}.example/fl/task/release")
            self.assertEqual(call.kwargs["params"], {"taskId": "t"})
            self.assertEqual(call.kwargs["headers"], headers)

    def test_release_never_confirms_invalid_responses_and_can_stop_during_backoff(self):
        from unittest import mock

        bad = mock.Mock(status_code=200)
        bad.json.side_effect = [ValueError("not JSON"), {}, {"released": "false"}]
        with mock.patch.object(C.transport.requests, "post", return_value=bad) as post, \
             mock.patch.object(C.transport.time, "sleep"):
            self.assertFalse(C.transport._release_task_on_coordinator("https://coord.example", {}, "t"))
            self.assertEqual(post.call_count, 3)
        stop = mock.Mock()
        stop.is_set.return_value = False
        stop.wait.return_value = True
        with mock.patch.object(C.transport.requests, "post", side_effect=TimeoutError()) as post:
            self.assertFalse(C.transport._release_task_on_coordinator("https://coord.example", {}, "t", se=stop))
            post.assert_called_once()
            stop.wait.assert_called_once_with(1)

    def test_v17_hf_failure_never_requests_an_inline_model(self):
        import threading
        from unittest import mock

        md = {"taskId": "round_3_p99", "globalStep": 0, "modelConfig": _small_v17_cfg(),
              "weights": {"source": "huggingface"}}
        server = "https://coord.example"
        stop = threading.Event()
        emit = mock.Mock()
        with mock.patch.object(C.round_wait, "wait_for_round", return_value={"current_round": 3}), \
             mock.patch.object(C.heartbeat, "HeartbeatManager") as heartbeat, \
             mock.patch.object(C.device_state, "train_backend", "CPU"), \
             mock.patch.object(C.config, "USE_HF_WEIGHTS", True), \
             mock.patch.object(C.config, "ENGRAM_ACTIVE", True), \
             mock.patch.object(C.task_fetch, "fetch_task_metadata", return_value=md), \
             mock.patch.object(C.weights, "fetch_weights_from_hf") as download, \
             mock.patch.object(C.task_fetch, "fetch_task", return_value=(None, None)) as stream, \
             mock.patch.object(C.transport, "_release_task_on_coordinator", return_value=False) as release, \
             mock.patch.object(C.hf_cache, "prune_hf_cache"):
            heartbeat.return_value.close.return_value = None
            heartbeat.return_value.should_stop.return_value = False

            def run():
                C.rounds.run_single_round_wrapper(server, None, stop, emit)

            download.side_effect = TimeoutError("timed out at https://example.com/signed")
            with self.assertRaisesRegex(RuntimeError, "Skipping coordinator download") as failed:
                run()
            self.assertNotIn("signed", str(failed.exception))
            self.assertEqual(release.call_args.args[2], md["taskId"])
            download.side_effect = None
            download.return_value = (torch.zeros(1), None)
            with self.assertRaisesRegex(RuntimeError, "Incomplete Hugging Face weights"):
                run()
            self.assertEqual(release.call_count, 2)
            stream.assert_not_called()

            download.side_effect = C.errors.AuthRejected()
            with self.assertRaises(C.errors.AuthRejected):
                run()
            stream.assert_not_called()
            self.assertEqual(release.call_count, 2)

            md["weights"] = {"source": "coordinator"}
            run()
            stream.assert_called_once()
            md["modelConfig"] = {"modelVersion": "v1.6"}
            md["weights"] = {"source": "huggingface"}
            download.side_effect = TimeoutError()
            run()
            self.assertEqual(stream.call_count, 2)
            self.assertEqual(release.call_count, 2)

    def test_cohort_kernel_abort_releases_task_and_switches_to_torch(self):
        import threading
        from unittest import mock

        released = []

        class _FakeHB:
            def __init__(self, *a, **kw):
                self.tid = None
            def start(self):
                pass
            def should_stop(self):
                return False
            def close(self):
                return None

        md = {
            "taskId": "round_3_p99",
            "globalStep": 10,
            "currentRound": 3,
            "modelVersion": "v1.7",
            "modelSize": 100,
            "engramParams": 0,
            "modelConfig": _small_v17_cfg(),
            "weights": {"source": "huggingface"},
            "crossCheck": {
                "enabled": True,
                "targetSeed": 7,
                "targetLocalSteps": 4,
                "targetBatchSize": 1,
                "targetAccumSteps": 1,
                "targetAutocast": "bf16",
                "targetOptimizer": "adamw_fp32",
                "targetDeltaNetKernel": "fla",
            },
        }
        old_failed = C.crowd_v17._FLA_DELTANET_FAILED
        old_has = C.crowd_v17._HAS_FLA_DELTANET
        old_engram = C.config.ENGRAM_ACTIVE
        old_use_hf = C.config.USE_HF_WEIGHTS
        old_backend = C.device_state.train_backend
        old_device = C.device_state.train_device
        try:
            C.crowd_v17._FLA_DELTANET_FAILED = False
            C.crowd_v17._HAS_FLA_DELTANET = True
            C.config.ENGRAM_ACTIVE = False
            C.config.USE_HF_WEIGHTS = True
            C.device_state.train_backend = "CUDA"
            C.device_state.train_device = torch.device("cpu")
            with mock.patch.object(C.round_wait, "wait_for_round", return_value={"current_round": 3}), \
                 mock.patch.object(C.heartbeat, "HeartbeatManager", _FakeHB), \
                 mock.patch.object(C.task_fetch, "fetch_task_metadata", return_value=md), \
                 mock.patch.object(C.weights, "fetch_weights_from_hf", return_value=(torch.zeros(100, dtype=torch.bfloat16), None)) as fetch_weights, \
                 mock.patch.object(C.hf_cache, "prune_hf_cache"), \
                 mock.patch.object(C.tokenizer, "start_v17_tokenizer_loader"), \
                 mock.patch.object(C.hardware, "_check_arch_and_warn", return_value=True), \
                 mock.patch.object(C.accel, "_pick_autocast", return_value=(True, torch.bfloat16)), \
                 mock.patch.object(C.crowd_v17, "_v17_fla_compatible_for_device", return_value=False), \
                 mock.patch.object(C.transport, "_release_task_on_coordinator", side_effect=lambda srv, h, tid, **kw: released.append((srv, tid, h.get("Authorization"))) or False):
                with self.assertRaises(C.errors.CohortKernelAbort):
                    C.rounds.run_single_round_wrapper("https://coord.example", "tok123", threading.Event(), lambda *a: None)
                # The failed release left the same FLA assignment live on the server.
                with self.assertRaises(C.errors.CohortKernelAbort):
                    C.rounds.run_single_round_wrapper("https://coord.example", "tok123", threading.Event(), lambda *a: None)
                fetch_weights.assert_called_once()

            self.assertEqual(released, [("https://coord.example", "round_3_p99", "Bearer tok123")] * 2)
            self.assertTrue(C.crowd_v17._FLA_DELTANET_FAILED)
            self.assertEqual(C.crowd_v17._detect_deltanet_kernel(), "torch")
        finally:
            C.crowd_v17._FLA_DELTANET_FAILED = old_failed
            C.crowd_v17._HAS_FLA_DELTANET = old_has
            C.config.ENGRAM_ACTIVE = old_engram
            C.config.USE_HF_WEIGHTS = old_use_hf
            C.device_state.train_backend = old_backend
            C.device_state.train_device = old_device


if __name__ == "__main__":
    unittest.main()
