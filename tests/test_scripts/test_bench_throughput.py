"""Tests for the throughput harness (``scripts/bench_throughput.py``).

The harness drives ``client.py``'s production training step, so these tests
check the parts that must not drift: the projection arithmetic and one real
(but heavily trimmed) CPU run. The numbers from a trimmed run are a smoke test,
never a throughput claim -- ``config.trimmedLayers`` records the trim.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
except ImportError:  # pragma: no cover - the stdlib-only CI job has neither
    numpy = torch = None

_NEEDS_STACK = unittest.skipIf(torch is None or numpy is None, "torch and numpy are required")


def _total_ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3
    except (AttributeError, ValueError, OSError):  # not POSIX: unknown, let the test run
        return None


# Even trimmed to one layer, the real model keeps the full vocab embedding and the
# engram table (~580M params): fp32 weights + grads + AdamW state need ~10 GB.
_MIN_RAM_GB = 16
_RAM_GB = _total_ram_gb()
_NEEDS_RAM = unittest.skipIf(
    _RAM_GB is not None and _RAM_GB < _MIN_RAM_GB,
    f"the real-model smoke run needs >= {_MIN_RAM_GB} GB RAM (have {_RAM_GB or 0:.1f} GB)",
)


@_NEEDS_STACK
class ProjectionTests(unittest.TestCase):
    def test_projection_matches_the_definition(self):
        import bench_throughput

        throughput = {"tokensPerSecond": 1000.0, "tokensPerGpuDay": 86_400_000}
        out = bench_throughput.project(throughput, round_steps=500, round_seq=2048, devices=2)
        self.assertEqual(out["tokensPerGpuDay"], 86_400_000)
        self.assertEqual(out["tokensPerDayAtThisSize"], 172_800_000)
        self.assertAlmostEqual(out["roundHours"], round(500 * 2048 / 1000.0 / 3600, 2))

    def test_projection_is_linear_in_devices(self):
        import bench_throughput

        base = bench_throughput.project(
            {"tokensPerSecond": 10.0, "tokensPerGpuDay": 864_000}, round_steps=10, round_seq=100, devices=1
        )
        more = bench_throughput.project(
            {"tokensPerSecond": 10.0, "tokensPerGpuDay": 864_000}, round_steps=10, round_seq=100, devices=4
        )
        self.assertEqual(more["tokensPerDayAtThisSize"], 4 * base["tokensPerDayAtThisSize"])


@_NEEDS_STACK
@_NEEDS_RAM
class SmokeTests(unittest.TestCase):
    def test_trimmed_cpu_run_emits_the_schema(self):
        import bench_throughput

        model, dev, backend, cfg = bench_throughput.build("real", seq=16, batch=1, layers=1, device="cpu")
        self.assertEqual(str(dev), "cpu")
        self.assertGreater(cfg["trimmedLayers"], 0)
        client = bench_throughput.load_client_module(REPO_ROOT)
        result = bench_throughput.run(model, client, dev, backend, cfg["seq"], cfg["batch"], 1, 0, 64)
        self.assertGreater(result["tokensPerSecond"], 0)
        self.assertEqual(result["tokens"], 16)
        self.assertIn("tokensPerGpuDay", result)


@_NEEDS_STACK
class VramBudgetTests(unittest.TestCase):
    """The client plans placement and checkpointing from its memory budget; the bench must be able to too."""

    def setUp(self):
        from unittest import mock
        import bench_throughput as bt

        self.bt = bt
        self.client = bt.load_client_module(REPO_ROOT)
        patch = mock.patch.dict(self.client.device_state.memory_config, {"ram_gb": 12, "is_auto_detected": False})
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.client.device_state.memory_config.pop, "auto_gb", None)

    def test_default_keeps_the_built_in_budget(self):
        self.assertEqual(self.bt.set_vram_budget(self.client, "CPU", None), 12)
        self.assertEqual(self.client.device_state.memory_config["ram_gb"], 12)

    def test_explicit_budget_in_gb(self):
        self.assertEqual(self.bt.set_vram_budget(self.client, "CPU", "7.5"), 7.5)
        self.assertEqual(self.client.device_state.memory_config["ram_gb"], 7.5)

    def test_auto_detects_like_the_client(self):
        from unittest import mock

        def detect():
            self.assertEqual(self.client.device_state.train_backend, "MPS")  # detection reads the global backend
            self.client.device_state.memory_config["ram_gb"] = 47.0

        with (
            mock.patch.object(self.client.vram_budget, "auto_detect_vram_budget", detect),
            mock.patch.object(self.client.device_state, "train_backend", None),
            mock.patch.object(self.client.vram_budget, "apply_vram_override") as override,
        ):
            self.assertEqual(self.bt.set_vram_budget(self.client, "MPS", "auto"), 47.0)
        override.assert_called_once_with(0.0)  # CROWDGPT_VRAM_GB still caps it
        self.assertEqual(self.client.device_state.memory_config["auto_gb"], 47.0)

    def test_rejects_nonsense(self):
        with self.assertRaises(SystemExit):
            self.bt.set_vram_budget(self.client, "CPU", "lots")

    @_NEEDS_RAM  # builds the real model, like SmokeTests
    def test_build_reports_budget_and_placement(self):
        _, _, _, cfg = self.bt.build("real", seq=16, batch=1, layers=1, device="cpu", vram="9")
        self.assertEqual(cfg["vramBudgetGb"], 9.0)
        for key in ("gpuLayers", "headOnGpu", "lossCheckpointing"):
            self.assertIn(key, cfg)


_SMALL = dict(
    DIM=64,
    N_LAYERS=2,
    N_HEADS=4,
    N_KV_HEADS=2,
    HEAD_DIM=16,
    MLP_HIDDEN=128,
    VOCAB_SIZE=512,
    MAX_SEQ_LEN=32,
    ENG_NUM_BUCKETS=64,
)
_SMALL_CFG = {
    "dim": 64,
    "nLayers": 2,
    "nHeads": 4,
    "nKvHeads": 2,
    "headDim": 16,
    "mlpHidden": 128,
    "vocabSize": 512,
    "maxSeqLen": 32,
}


@_NEEDS_STACK
class ProfileTests(unittest.TestCase):
    """``--profile`` on a toy-sized model: phases, the MPS head split, and clean-up."""

    def _run(self, force_splitk=False):
        from unittest import mock
        import bench_throughput as bt

        client = bt.load_client_module(REPO_ROOT)
        with mock.patch.multiple(client.config, **_SMALL), mock.patch.dict(client.config.MODEL_CONFIG, _SMALL_CFG):
            torch.manual_seed(0)
            dev = torch.device("cpu")
            model = client.transformer.SotaGPT("CPU", dev, gpu_layers=None, bs=2, sl=16, u8_override=False)
            model.train()
            patches = []
            if force_splitk:  # CPU never takes the MPS split-K path; force it to test the split timing
                model.use_loss_ckpt = False  # the fused head (tight memory) has no backward to split
                patches.append(
                    mock.patch.object(
                        client.head_projection,
                        "_head_linear",
                        lambda x, w: client.head_projection._SplitKLinear.apply(x, w),
                    )
                )
            for p in patches:
                p.start()
            try:
                prof = bt.profile(model, client, dev, "CPU", 16, 2, 2, 16)
            finally:
                for p in patches:
                    p.stop()
        return client, model, prof

    def test_every_phase_is_reported(self):
        import bench_throughput as bt

        _, model, prof = self._run()
        self.assertEqual(list(prof["phases"]), [name for name, _ in bt.PROFILE_PHASES])
        self.assertTrue(all(row["msPerStep"] >= 0 for row in prof["phases"].values()))
        self.assertAlmostEqual(sum(row["pct"] for row in prof["phases"].values()), 100, delta=1)
        self.assertGreater(prof["phases"]["blocks.bwd"]["msPerStep"], 0)
        self.assertNotIn("headBackwardSplit", prof)
        self.assertIn("blocks.fwd", bt.format_profile(prof))

    def test_instrumentation_is_removed_afterwards(self):
        client, model, _ = self._run(force_splitk=True)
        self.assertNotIn("embed", model.__dict__)
        self.assertNotIn("run_blocks", model.__dict__)
        self.assertEqual(client.head_projection._SplitKLinear.backward.__qualname__, "_SplitKLinear.backward")

    def test_split_k_head_backward_is_split_and_exact(self):
        from unittest import mock
        import bench_throughput as bt

        client, _, prof = self._run(force_splitk=True)
        split = prof["headBackwardSplit"]
        self.assertGreaterEqual(split["head.bwd.gradInput"], 0)
        self.assertGreaterEqual(split["head.bwd.gradWeight"], 0)
        # The timed backward must return exactly what the real one does.
        x = torch.randn(3, 5, 8, requires_grad=True)
        w = torch.randn(40, 8, requires_grad=True)
        client.head_projection._SplitKLinear.apply(x, w).square().sum().backward()
        want = (x.grad.clone(), w.grad.clone())
        x.grad = w.grad = None
        sink = {"head.bwd.gradInput": 0.0, "head.bwd.gradWeight": 0.0, "calls": 0}
        timed = bt.timed_splitk_backward(client, torch.device("cpu"), sink)
        with mock.patch.object(client.head_projection._SplitKLinear, "backward", staticmethod(timed)):
            client.head_projection._SplitKLinear.apply(x, w).square().sum().backward()
        self.assertEqual(sink["calls"], 1)
        self.assertTrue(torch.equal(x.grad, want[0]) and torch.equal(w.grad, want[1]))


@_NEEDS_STACK
class CompareTests(unittest.TestCase):
    """``--compare-attn``: one build, interleaved arms, and proof of which kernel ran."""

    def _toy(self):
        from unittest import mock
        import bench_throughput as bt

        client = bt.load_client_module(REPO_ROOT)
        patches = [
            mock.patch.multiple(client.config, **_SMALL),
            mock.patch.dict(client.config.MODEL_CONFIG, _SMALL_CFG),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        client.kernel_select._reset_attention_choice()
        self.addCleanup(client.kernel_select._reset_attention_choice)
        torch.manual_seed(0)
        model = client.transformer.SotaGPT("CPU", torch.device("cpu"), gpu_layers=None, bs=2, sl=16, u8_override=False)
        model.train()
        return bt, client, model

    def test_summary_flags_a_difference_smaller_than_the_noise(self):
        import bench_throughput as bt

        s = bt.summarize_compare({"a": [100.0, 102.0], "b": [112.0, 113.0]}, baseline="a")
        self.assertEqual(s["a"]["median"], 101.0)
        self.assertEqual(s["a"]["spread"], 2.0)
        self.assertAlmostEqual(s["b"]["deltaPct"], 11.39, places=2)
        self.assertTrue(s["b"]["conclusive"])
        noisy = bt.summarize_compare({"a": [100.0, 110.0], "b": [104.0, 108.0]}, baseline="a")
        self.assertFalse(noisy["b"]["conclusive"])
        self.assertNotIn("deltaPct", noisy["a"])

    def test_arms_are_interleaved_and_each_runs_its_kernel(self):
        bt, client, model = self._toy()
        ran = []
        real_run = bt.run

        def fake_run(*a, **k):
            ran.append(client.kernel_select._attention_kernel(next(model.parameters()).device))
            return real_run(*a, **k)

        from unittest import mock

        with mock.patch.object(bt, "run", fake_run):
            out = bt.compare_attention(
                model,
                client,
                torch.device("cpu"),
                "CPU",
                16,
                2,
                ["sdpa", "sdpa_expanded"],
                rounds=2,
                steps=1,
                warmup=0,
                loss_chunk=16,
            )
        self.assertEqual(ran, ["sdpa", "sdpa_expanded", "sdpa", "sdpa_expanded"])
        self.assertEqual(list(out["runs"]), ["sdpa", "sdpa_expanded"])
        self.assertTrue(all(len(v) == 2 and all(t > 0 for t in v) for v in out["runs"].values()))
        self.assertEqual(out["kernelsSeen"], {"sdpa": ["sdpa"], "sdpa_expanded": ["sdpa_expanded"]})
        self.assertIn("conclusive", out["summary"]["sdpa_expanded"])

    def test_an_arm_that_runs_another_kernel_is_an_error(self):
        # The bug this guards against: the selection was stored under one device key and
        # looked up under another, so every arm silently ran the same kernel.
        from unittest import mock

        bt, client, model = self._toy()
        with (
            mock.patch.object(bt, "use_attention", lambda *a, **k: None),
            self.assertRaisesRegex(RuntimeError, "sdpa_expanded"),
        ):
            bt.compare_attention(
                model,
                client,
                torch.device("cpu"),
                "CPU",
                16,
                2,
                ["sdpa", "sdpa_expanded"],
                rounds=1,
                steps=1,
                warmup=0,
                loss_chunk=16,
            )

    def test_unknown_kernel_is_rejected(self):
        import bench_throughput as bt

        client = bt.load_client_module(REPO_ROOT)
        with self.assertRaises(SystemExit):
            bt.parse_compare_attn(client, "sdpa,warp_drive")
        with self.assertRaises(SystemExit):
            bt.parse_compare_attn(client, "sdpa")  # one arm compares nothing
        self.assertEqual(bt.parse_compare_attn(client, "sdpa, chunked"), ["sdpa", "chunked"])

    def test_cli_checks_the_kernels_before_the_slow_build(self):
        from unittest import mock
        import bench_throughput as bt

        with mock.patch.object(bt, "build", side_effect=AssertionError("built")), self.assertRaises(SystemExit):
            bt.main(["--compare-attn", "sdpa,warp_drive"])

    def test_cli_compare_uses_short_runs_and_skips_the_main_run(self):
        from unittest import mock
        import bench_throughput as bt

        _, client, model = self._toy()
        cfg = {"seq": 16, "batch": 2}
        fake = {
            "runs": {"sdpa": [1.0], "chunked": [2.0]},
            "summary": bt.summarize_compare({"sdpa": [1.0], "chunked": [2.0]}, baseline="sdpa"),
        }
        with (
            mock.patch.object(bt, "build", return_value=(model, torch.device("cpu"), "CPU", cfg)),
            mock.patch.object(bt, "run", side_effect=AssertionError("main run")),
            mock.patch.object(bt, "compare_attention", return_value=fake) as cmp,
            mock.patch("sys.stdout"),
            mock.patch("sys.stderr"),
        ):
            self.assertEqual(bt.main(["--compare-attn", "sdpa,chunked"]), 0)
        kw = cmp.call_args.kwargs
        self.assertEqual((kw["rounds"], kw["steps"], kw["warmup"]), (2, 3, 1))

    def test_report_names_every_arm(self):
        import bench_throughput as bt

        runs = {"a": [100.0, 102.0], "b": [112.0, 113.0]}
        text = bt.format_compare({"runs": runs, "summary": bt.summarize_compare(runs, baseline="a")})
        for word in ("a", "b", "+11.4%", "conclusive"):
            self.assertIn(word, text)


@_NEEDS_STACK
class AccumTests(unittest.TestCase):
    """The client steps the optimizer once per accumulation window, not once per micro-step.

    Stepping it every micro-step made the bench read ~4% slow on an M1 Max (1165 vs 1208 tok/s
    at bs 2, seq 2048, where the window is 32 micro-steps).
    """

    def _toy(self):
        from unittest import mock
        import bench_throughput as bt

        client = bt.load_client_module(REPO_ROOT)
        patches = [
            mock.patch.multiple(client.config, **_SMALL),
            mock.patch.dict(client.config.MODEL_CONFIG, _SMALL_CFG),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        torch.manual_seed(0)
        model = client.transformer.SotaGPT("CPU", torch.device("cpu"), gpu_layers=None, bs=2, sl=16, u8_override=False)
        model.train()
        return bt, client, model

    def _run(self, accum, steps=3, warmup=0):
        from unittest import mock

        bt, client, model = self._toy()
        fwl, guard = client.cross_entropy._fwl, client.guard._NonFiniteGuard.step
        calls = {"fwl": [], "guard": 0}

        def spy_fwl(m, x, y, sl, ua, ad, ls, *a, **k):
            calls["fwl"].append((x.device.type, ls))
            return fwl(m, x, y, sl, ua, ad, ls, *a, **k)

        def spy_guard(self_, *a, **k):
            calls["guard"] += 1
            return guard(self_, *a, **k)

        with (
            mock.patch.object(client.cross_entropy, "_fwl", spy_fwl),
            mock.patch.object(client.guard._NonFiniteGuard, "step", spy_guard),
        ):
            res = bt.run(model, client, torch.device("cpu"), "CPU", 16, 2, steps, warmup, 16, accum=accum)
        return res, calls

    def test_default_window_is_the_clients(self):
        import bench_throughput as bt

        self.assertEqual(bt.default_accum(2, 2048), 32)  # 131072 tokens per optimizer step
        self.assertEqual(bt.default_accum(1, 2048), 64)
        self.assertEqual(bt.default_accum(64, 4096), 1)

    def test_optimizer_steps_once_per_window_not_per_micro_step(self):
        res, calls = self._run(accum=4, steps=3)
        self.assertEqual(len(calls["fwl"]), 3)
        self.assertEqual(calls["guard"], 1)  # the window end, timed once on its own
        res, calls = self._run(accum=4, steps=3, warmup=2)
        self.assertEqual(len(calls["fwl"]), 5)
        self.assertEqual(calls["guard"], 2)  # warm-up window end allocates the Adam state

    def test_micro_steps_look_like_the_clients(self):
        _, calls = self._run(accum=4)
        self.assertEqual({c for c in calls["fwl"]}, {("cpu", 0.25)})  # host batches, loss scaled by 1/window

    def test_throughput_charges_each_micro_step_its_share_of_the_window_end(self):
        res, _ = self._run(accum=4)
        self.assertEqual(res["accum"], 4)
        per_step = res["microStepSeconds"] + res["windowEndSeconds"] / 4
        self.assertAlmostEqual(res["tokensPerSecond"], 2 * 16 / per_step, delta=0.01 * res["tokensPerSecond"])
        self.assertAlmostEqual(
            res["tokensPerSecond"], res["tokens"] / res["seconds"], delta=0.01 * res["tokensPerSecond"]
        )

    def test_cli_defaults_to_the_clients_window(self):
        from unittest import mock
        import bench_throughput as bt

        _, client, model = self._toy()
        out = {"tokensPerSecond": 1.0, "tokensPerGpuDay": 1}
        for argv, want in (([], 32), (["--accum", "1"], 1)):
            with (
                mock.patch.object(
                    bt, "build", return_value=(model, torch.device("cpu"), "CPU", {"seq": 2048, "batch": 2})
                ),
                mock.patch.object(bt, "run", return_value=out) as run,
                mock.patch("sys.stdout"),
            ):
                bt.main(argv)
            self.assertEqual(run.call_args.kwargs["accum"], want, argv)

    def test_compare_arms_use_the_window_too(self):
        from unittest import mock

        bt, client, model = self._toy()
        with (
            mock.patch.object(bt, "run", return_value={"tokensPerSecond": 1.0}) as run,
            mock.patch.object(bt, "use_attention"),
        ):
            try:
                bt.compare_attention(
                    model,
                    client,
                    torch.device("cpu"),
                    "CPU",
                    16,
                    2,
                    ["sdpa", "sdpa_expanded"],
                    rounds=1,
                    steps=1,
                    warmup=0,
                    loss_chunk=16,
                    accum=8,
                )
            except RuntimeError:
                pass  # the fake run calls no kernel; only the argument matters
        self.assertEqual(run.call_args.kwargs["accum"], 8)


if __name__ == "__main__":
    unittest.main()
