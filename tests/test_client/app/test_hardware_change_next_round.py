"""Picking a GPU applies from the next round; picking another backend restarts training.

A GPU change keeps the current round and is picked up before the next one. A backend change is
confirmed in the UI and then stops the current run and starts a fresh one on the new backend, so
the screen never claims a backend the running worker is not using.

    python -m unittest discover -s tests -p test_hardware_change_next_round.py -v
"""

import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import SERVER, _Events, _fast_sleep, client

ROUNDS = 3


class HardwareChangeMidRound(unittest.TestCase):
    def setUp(self):
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.events = _Events()
        api.stop_event = threading.Event()
        api.auth_token = "tok"
        api.server_url = SERVER
        api.selected_backend = "cuda"
        api.vram_gb = 0.0
        api._hw_changed = False
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        api._backend_file = Path(tmp) / "selected_backend.json"
        api._vram_file = Path(tmp) / "selected_vram.json"
        api.thread = mock.MagicMock()
        api.thread.is_alive.return_value = True  # a run is in progress
        api.get_backends = mock.MagicMock()
        api._check_updates_between_rounds = mock.MagicMock()
        self.patched = {}
        for p in (
            mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.DEFAULT),
            mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
            mock.patch.multiple(client.gpu_pin, _save_saved_gpu_idx=mock.DEFAULT),
            mock.patch.multiple(client.tokenizer, start_tokenizer_loader=mock.DEFAULT),
            mock.patch.multiple(client.storage, _GPU_PIN=None),
        ):
            self.patched.update(p.start())
            self.addCleanup(p.stop)
        self.patched["_gpu_preflight"].return_value = True
        p = mock.patch.object(client.time, "sleep", side_effect=_fast_sleep(api.stop_event))
        p.start()
        self.addCleanup(p.stop)

    def _run(self, change):
        """Run _rs for ROUNDS rounds, calling `change` during the first. Returns each round's outcome."""
        outcome = []

        def round_fn(srv, tok, se, emit, **_kw):
            if len(outcome) == 0:
                change()
            # run_single_round_wrapper's loop ends on se and then skips the upload
            outcome.append((self.api.selected_backend, "discarded" if se.is_set() else "submitted"))
            if len(outcome) >= ROUNDS:
                se.set()

        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            self.api._rs()
        return outcome

    def test_backend_change_stops_and_restarts_training(self):
        old_started = threading.Event()
        restarted = threading.Event()

        def old_run():
            old_started.set()
            self.api.stop_event.wait(5)

        old = threading.Thread(target=old_run, daemon=True)
        old.start()
        self.assertTrue(old_started.wait(1))
        self.api.thread = old
        self.api.start = mock.MagicMock(side_effect=restarted.set)
        self.api.set_backend("cpu")
        self.assertEqual(self.api.selected_backend, "cpu")
        self.assertEqual(json.loads(self.api._backend_file.read_text()), {"backend": "cpu"})
        self.assertIn("stopped", self.events.names())
        self.assertTrue(self.api.stop_event.is_set())
        self.assertIn("Backend → cpu (restarting training)", self.events.logs())
        self.assertTrue(restarted.wait(2), "training did not restart after the backend change")
        self.api.start.assert_called_once()
        self.assertFalse(self.api._hw_changed)
        self.assertFalse(getattr(self.api, "_restart_pending", False))

    def test_backend_change_while_stopping_only_saves_the_choice(self):
        self.api.stop_event.set()
        self.api.start = mock.MagicMock()
        self.api.set_backend("cpu")
        self.assertEqual(self.api.selected_backend, "cpu")
        self.assertNotIn("stopped", self.events.names())
        self.api.start.assert_not_called()

    def test_gpu_change_finishes_the_round_then_switches(self):
        outcome = self._run(lambda: self.api.set_gpu(1))
        self.assertEqual([o[1] for o in outcome], ["submitted"] * ROUNDS)
        self.patched["_save_saved_gpu_idx"].assert_called_once_with(1)
        self.assertEqual(self.patched["_do_backend_setup"].call_count, 2)
        self.assertIn("GPU → 1 (applies from the next round)", self.events.logs())

    def test_change_while_idle_waits_for_start(self):
        self.api.thread.is_alive.return_value = False
        self.api.set_backend("cpu")
        self.assertFalse(self.api._hw_changed)
        outcome = self._run(lambda: None)
        self.assertEqual(len(outcome), ROUNDS)
        self.assertEqual(self.patched["_do_backend_setup"].call_count, 1)  # Start's own setup reads the choice

    def test_failed_switch_stops_with_the_error(self):
        self.patched["_do_backend_setup"].side_effect = [None, RuntimeError("no such device")]
        outcome = self._run(lambda: self.api.set_gpu(3))
        self.assertEqual(len(outcome), 1)
        self.assertIn("Error: no such device", self.events.logs())
        self.assertNotIn("👋 Training stopped by user.", self.events.logs())


if __name__ == "__main__":
    unittest.main()
