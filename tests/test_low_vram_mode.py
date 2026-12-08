"""Low-VRAM CUDA mode: when it turns on, the automatic switch after a cohort OOM, and the activity monitor.

Uses the stubbed client from test_coordinator_rejected (no torch, no GPU, no network).

    python -m unittest discover -s tests -v
"""
import os
import shutil
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import test_coordinator_rejected as tcr

client = tcr.client
GIB = 1024 ** 3


def _env(**values):
    keys = ("CROWDGPT_LOW_VRAM", "CROWDGPT_MX250_ATTN64")
    clean = {k: v for k, v in os.environ.items() if k not in keys}
    clean.update(values)
    return mock.patch.dict(os.environ, clean, clear=True)


class LowVramReason(unittest.TestCase):
    def test_mx250_is_on_without_any_setting(self):
        with _env():
            self.assertIn("MX250", client._low_vram_reason(0, "NVIDIA GeForce MX250"))

    def test_vram_2_gb_choice_turns_it_on_for_any_cuda_card(self):
        with _env():
            self.assertIsNotNone(client._low_vram_reason(2, "NVIDIA GeForce GTX 1050"))
            self.assertIsNotNone(client._low_vram_reason(1.5, "NVIDIA GeForce GTX 1050"))

    def test_other_choices_and_cards_stay_off(self):
        with _env():
            self.assertIsNone(client._low_vram_reason(0, "NVIDIA GeForce GTX 1050"))
            self.assertIsNone(client._low_vram_reason(3, "NVIDIA GeForce GTX 1050"))
            self.assertIsNone(client._low_vram_reason("bad", "NVIDIA GeForce RTX 4090"))

    def test_environment_forces_it_on_and_the_old_switch_still_works(self):
        with _env(CROWDGPT_LOW_VRAM="1"):
            self.assertEqual(client._low_vram_reason(0, "NVIDIA GeForce RTX 3060"), "CROWDGPT_LOW_VRAM=1")
        with _env(CROWDGPT_MX250_ATTN64="1"):
            self.assertIsNotNone(client._low_vram_reason(0, "NVIDIA GeForce MX250"))

    def test_environment_off_wins_over_everything(self):
        with _env(CROWDGPT_LOW_VRAM="0", CROWDGPT_MX250_ATTN64="1"):
            self.assertIsNone(client._low_vram_reason(2, "NVIDIA GeForce MX250"))


class LowVramFallback(unittest.TestCase):
    def _ok(self, backend="CUDA", total_gib=2.0, active=False, **env):
        props = types.SimpleNamespace(total_memory=int(total_gib * GIB))
        with _env(**env), \
             mock.patch.object(client, "train_backend", backend, create=True), \
             mock.patch.object(client, "train_device", types.SimpleNamespace(index=0), create=True), \
             mock.patch.object(client, "_MX250_ATTN_DEVICE", object() if active else None), \
             mock.patch.object(client.torch.cuda, "get_device_properties", return_value=props, create=True):
            return client._low_vram_fallback_ok()

    def test_small_cuda_cards_switch(self):
        self.assertTrue(self._ok(total_gib=1.95))
        self.assertTrue(self._ok(total_gib=4.0))

    def test_larger_cards_other_backends_and_an_active_mode_do_not(self):
        self.assertFalse(self._ok(total_gib=6.0))
        self.assertFalse(self._ok(backend="ROCM"))
        self.assertFalse(self._ok(backend="CPU"))
        self.assertFalse(self._ok(active=True))

    def test_environment_off_blocks_the_switch(self):
        self.assertFalse(self._ok(CROWDGPT_LOW_VRAM="0"))


class GuiSwitch(unittest.TestCase):
    """Api._rs: a memory abort on a small CUDA card switches to VRAM <= 2 GB and trains on."""

    def setUp(self):
        tmp = Path(tempfile.mkdtemp(prefix="crowdgpt_lowvram_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        token_file = tmp / "auth_token.json"
        token_file.write_text('{"token": "tok"}')
        self.api = client.Api.__new__(client.Api)
        self.api.emit = self.events = tcr._Events()
        self.api.stop_event = threading.Event()
        self.api.auth_token = "tok"; self.api.server_url = tcr.SERVER
        self.api.selected_backend = "cuda"; self.api.vram_gb = 0.0
        self.api.thread = None
        self.api._vram_file = tmp / "selected_vram.json"
        self.api._check_updates_between_rounds = mock.MagicMock()
        p = mock.patch.multiple(client, _do_backend_setup=mock.DEFAULT, apply_vram_override=mock.DEFAULT,
                                prune_hf_cache=mock.DEFAULT, _submit_delta_background=mock.DEFAULT,
                                _gpu_preflight=mock.DEFAULT, AUTH_TOKEN_FILE=token_file)
        self.patched = p.start(); self.addCleanup(p.stop)
        self.patched["_gpu_preflight"].return_value = True
        self.sleep = tcr._fast_sleep(self.api.stop_event)
        p = mock.patch.object(client.time, "sleep", side_effect=self.sleep); p.start(); self.addCleanup(p.stop)

    def _run(self, outcomes, fallback_ok):
        calls = []
        def round_fn(*a, **k):
            calls.append(1)
            outcome = outcomes[len(calls) - 1] if len(calls) <= len(outcomes) else None
            if len(calls) >= len(outcomes): self.api.stop_event.set()
            if outcome is not None: raise outcome
        with mock.patch.object(client, "run_single_round_wrapper", side_effect=round_fn), \
             mock.patch.object(client, "_low_vram_fallback_ok", return_value=fallback_ok):
            self.api._rs()
        return len(calls)

    def test_memory_abort_switches_to_low_vram_and_continues(self):
        rounds = self._run([client.CohortMemoryAbort("GPU memory exhausted."), None], fallback_ok=True)
        self.assertEqual(rounds, 2)
        self.assertEqual(self.api.vram_gb, client.LOW_VRAM_GB)
        self.assertIn(("vram", {"current": client.LOW_VRAM_GB}), self.events.items)
        self.assertIn('"vram_gb": 2.0', self.api._vram_file.read_text())
        setup = self.patched["_do_backend_setup"]
        self.assertEqual(setup.call_count, 2)            # once at start, once more for the switch
        self.assertEqual(setup.call_args_list[-1].args[1], client.LOW_VRAM_GB)
        logs = self.events.logs()
        self.assertTrue(any("Switching to the low-VRAM mode" in l for l in logs), logs)
        self.assertFalse(any(l.startswith("Training stopped") for l in logs), logs)

    def test_memory_abort_without_fallback_still_stops(self):
        rounds = self._run([client.CohortMemoryAbort("GPU memory exhausted."), None], fallback_ok=False)
        self.assertEqual(rounds, 1)
        self.assertEqual(self.api.vram_gb, 0.0)
        logs = self.events.logs()
        self.assertEqual(len([l for l in logs if l.startswith("Training stopped")]), 1, logs)
        self.assertIn(("status", "idle"), self.events.items)

    def test_other_cohort_aborts_never_switch(self):
        rounds = self._run([client.CohortAbort("This task requires AdamW8bit."), None], fallback_ok=True)
        self.assertEqual(rounds, 1)
        self.assertEqual(self.api.vram_gb, 0.0)


class CliSwitch(unittest.TestCase):
    """_run_headless: the switch does not spend one of the requested rounds."""

    def _run_cli(self, side_effect, fallback_ok, rounds=1):
        with mock.patch.object(client, "run_single_round_wrapper", side_effect=side_effect) as run, \
             mock.patch.object(client, "_low_vram_fallback_ok", return_value=fallback_ok), \
             mock.patch.object(client, "_join_upload"):
            rc = tcr.Cli._run_cli(self, {}, rounds=rounds)
        return rc, run.call_count

    def test_memory_abort_switches_and_runs_the_requested_round(self):
        rc, calls = self._run_cli([client.CohortMemoryAbort("GPU memory exhausted."), None], fallback_ok=True)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 2)
        self.assertTrue(any("Switching to the low-VRAM mode" in l for l in self.events.logs()))

    def test_memory_abort_without_fallback_exits_6(self):
        rc, calls = self._run_cli([client.CohortMemoryAbort("GPU memory exhausted."), None], fallback_ok=False)
        self.assertEqual(rc, 6)
        self.assertEqual(calls, 1)


class ActivityMonitorInLowVramMode(unittest.TestCase):
    def test_low_ram_does_not_pause_the_low_vram_mode(self):
        stop = threading.Event()
        monitor = client.UserActivityMonitor(stop, tcr._Events())
        monitor.interval_s = 0.01
        monitor.samples_needed = 10_000
        with mock.patch.object(client, "_available_training_ram", return_value=0), \
             mock.patch.object(client, "_MX250_ATTN_DEVICE", object()):
            monitor.start()
            try:
                self.assertFalse(stop.wait(0.3))
            finally:
                monitor.stop()


if __name__ == "__main__":
    unittest.main()
