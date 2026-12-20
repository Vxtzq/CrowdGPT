"""Picking a GPU or backend while training applies from the next round; it does not stop training.

Both selectors say the change "applies from the next round". set_gpu and set_backend used to set
Api.stop_event instead, which inside the round is the user's Stop: the round returned with
"Partial progress was not submitted." and _rs then ended training, so no next round ran at all.
The fake round below only stands in for run_single_round_wrapper's stop-event checks; the rest
is the real Api.

    python -m unittest discover -s tests -p test_hardware_change_next_round.py -v
"""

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

    def test_backend_change_finishes_the_round_then_switches(self):
        outcome = self._run(lambda: self.api.set_backend("cpu"))
        self.assertEqual(outcome, [("cpu", "submitted")] * ROUNDS)
        setup = self.patched["_do_backend_setup"]
        self.assertEqual([c.args[0] for c in setup.call_args_list], ["cuda", "cpu"])  # at Start, then once
        self.assertIn("Backend → cpu (applies from the next round)", self.events.logs())
        self.assertNotIn("👋 Training stopped by user.", self.events.logs()[:-1])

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
