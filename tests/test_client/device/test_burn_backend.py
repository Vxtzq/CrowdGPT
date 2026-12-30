"""Burn backends exposed by the normal client."""
from __future__ import annotations

import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client
burn_backend = client.burn_backend
backend_setup = client.backend_setup


class BurnBackendTest(unittest.TestCase):
    def test_v17_is_explicit_and_credentials_stay_out_of_command_log(self):
        for enabled, anonymous in [("0", False), ("1", False), ("1", True)]:
            with self.subTest(enabled=enabled, anonymous=anonymous), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
                    mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
                    mock.patch.dict(burn_backend.os.environ, CROWDGPT_BURN_V17=enabled, CROWDGPT_TOKEN="old"), \
                    mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen:
                burn_backend.run_session("burn-cuda", server="http://localhost", token="session-example",
                                         anon=anonymous, stop_event=None, emit=lambda *_: None)
                cmd = popen.call_args.args[0]
                self.assertEqual("--v17" in cmd, enabled == "1")
                self.assertEqual("--anon" in cmd, anonymous)
                self.assertEqual(popen.call_args.kwargs["env"].get("CROWDGPT_TOKEN"),
                                 None if anonymous else "session-example")
                self.assertNotIn("session-example", cmd)
                log = (Path(tmp) / "crowdgpt-burn" / "burn.log").read_text(encoding="utf-8")
                self.assertNotIn("session-example", log)

    def test_gpu_pin_is_refused_for_engines_without_a_device_index(self):
        # Only v2 takes cuda:N. rs and Burn pick their own card and would train there under the pinned worker's id.
        for backend in ("rs-cuda", "burn-cuda", "burn-vulkan"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(burn_backend, "engine_bin", return_value="/bin/engine"), \
                    mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
                    mock.patch.multiple(burn_backend.storage, _GPU_PIN=1, _MULTI_GPU_INDICES=[]), \
                    mock.patch.object(burn_backend.subprocess, "Popen") as popen:
                logs = []
                rc = burn_backend.run_session(backend, server="http://localhost", anon=True,
                                              stop_event=None, emit=lambda kind, msg=None: logs.append(msg))
                self.assertEqual(rc, 3)
                popen.assert_not_called()
                self.assertTrue(any("--gpu 1" in str(m) and backend in str(m) for m in logs), logs)

    def test_gpus_worker_still_starts_engines_without_a_device_index(self):
        # --gpus also sets the pin to its first card. Those workers ran rs and Burn before and still do.
        for backend in ("rs-cuda", "burn-cuda"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(burn_backend, "engine_bin", return_value="/bin/engine"), \
                    mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
                    mock.patch.multiple(burn_backend.storage, _GPU_PIN=1, _MULTI_GPU_INDICES=[1, 0]), \
                    mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen:
                logs = []
                burn_backend.run_session(backend, server="http://localhost", anon=True,
                                         stop_event=None, emit=lambda kind, msg=None: logs.append(msg))
                popen.assert_called_once()
                self.assertFalse(any("--gpu 1" in str(m) for m in logs), logs)

    def test_no_binary_means_no_burn_entries(self):
        with mock.patch.object(burn_backend, "find_burn_bin", return_value=None), \
             mock.patch.object(burn_backend, "torch_available", return_value=True):
            self.assertEqual(burn_backend.available_backends({"available": {"cuda": True}}), {})
            self.assertEqual(burn_backend.with_available({"cpu": True}, {}), {"cpu": True})

    def test_flash_without_torch_greys_pytorch_backends(self):
        with mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend, "torch_available", return_value=False), \
             mock.patch.object(burn_backend.sys, "platform", "linux"), \
             mock.patch.object(burn_backend, "_has_nvidia", return_value=True), \
             mock.patch.object(burn_backend, "_has_amd", return_value=False):
            out = burn_backend.with_available(
                {"cpu": True, "cuda": True, "rocm": True, "mps": True, "xpu": True, "directml": True}, {})
            self.assertTrue(out["burn-cuda"])
            self.assertTrue(out["burn-vulkan"])
            for key in ("cpu", "cuda", "rocm", "mps", "xpu", "directml"):
                self.assertFalse(out[key], key)
            probe = burn_backend.burn_only_probe()
            self.assertEqual(probe["preferred"], "burn-cuda")
            self.assertFalse(probe["available"]["cuda"])
            self.assertTrue(probe["available"]["burn-cuda"])

    def test_macos_exposes_burn_metal(self):
        with mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.sys, "platform", "darwin"):
            out = burn_backend.available_backends()
        self.assertTrue(out["burn-metal"])
        self.assertFalse(out["burn-cuda"])

    def test_nvidia_exposes_cuda_and_vulkan(self):
        with mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.sys, "platform", "linux"), \
             mock.patch.object(burn_backend, "_has_nvidia", return_value=True), \
             mock.patch.object(burn_backend, "_has_amd", return_value=False):
            out = burn_backend.available_backends({"available": {"cuda": True}})
        self.assertTrue(out["burn-cuda"])
        self.assertTrue(out["burn-vulkan"])
        self.assertFalse(out["burn-metal"])

    def test_burn_layout_choices(self):
        self.assertEqual(burn_backend.burn_layout("cuda", 0), "head")
        self.assertEqual(burn_backend.burn_layout("vulkan", 0), "max")
        self.assertEqual(burn_backend.burn_layout("vulkan", 2), "max")
        self.assertEqual(burn_backend.burn_layout("metal", 0), "max")

    def test_amd_linux_exposes_rocm_and_vulkan(self):
        with mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.sys, "platform", "linux"), \
             mock.patch.object(burn_backend, "_has_nvidia", return_value=False), \
             mock.patch.object(burn_backend, "_has_amd", return_value=True):
            out = burn_backend.available_backends({"available": {"rocm": True}})
        self.assertTrue(out["burn-rocm"])
        self.assertTrue(out["burn-vulkan"])

    def test_backend_setup_sets_burn_runtime_without_touching_torch(self):
        events = []
        api = object.__new__(type("A", (), {}))
        device_state = client.device_state
        old = (device_state.train_backend, device_state.train_device)
        try:
            with mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
                 mock.patch.object(backend_setup.hardware, "detect_training_backend") as detect:
                backend_setup._do_backend_setup("burn-cuda", 0.0, lambda ev, data: events.append((ev, data)))
            detect.assert_not_called()
            self.assertEqual(device_state.train_backend, "BURN-CUDA")
            self.assertIsNone(device_state.train_device)
            self.assertTrue(any(ev == "meta" for ev, _ in events))
        finally:
            device_state.train_backend, device_state.train_device = old

    def test_line_parser_emits_status_train_progress_and_preview(self):
        events = []
        p = burn_backend._LineParser(lambda ev, data: events.append((ev, data)))
        p.handle("12:00:00 [INFO] [status] training")
        p.handle("12:00:01 [INFO] [train] step 3/100 loss=2.345 tps=1234 left=12.5m")
        p.handle("12:00:02 [INFO] [progress] 50.0% (10.0/20.0 MB)")
        p.handle("12:00:03 [INFO] [preview] {\"step\": 3, \"cards\": [{\"context_ids\": [1, 2], \"target_id\": 3, \"pred_id\": 3, \"prob\": 0.5}]}")
        kinds = [ev for ev, _ in events]
        self.assertEqual(kinds, ["status", "stats", "overlay_progress", "model_preview"])
        self.assertEqual(events[1][1]["step"], 3)
        self.assertEqual(events[1][1]["tps"], 1234.0)
        self.assertTrue(events[3][1]["cards"][0]["match"])

    def test_line_parser_tracks_stop_after_readiness_across_round_and_upload(self):
        p = burn_backend._LineParser(lambda *_: None)
        self.assertTrue(p.stop_after_ready(is_windows=True))

        p.handle("12:00:00 [INFO] [status] training")
        self.assertFalse(p.stop_after_ready(is_windows=True))
        self.assertFalse(p.stop_after_ready(is_windows=False))

        p.handle("12:00:10 [INFO] [status] uploading")
        self.assertFalse(p.stop_after_ready(is_windows=True))

        # Burn logs Round complete before tokio polls the spawned background upload task.
        p.handle("12:00:11 [INFO] Round complete. Next round in 10s...")
        self.assertFalse(p.stop_after_ready(now=p.between_since + 1.0, is_windows=True))
        self.assertFalse(p.stop_after_ready(now=p.between_since + 1.0, is_windows=False))
        # On POSIX, if the upload outlives the between-rounds sleep, SIGINT stops before Round 2.
        self.assertTrue(p.stop_after_ready(now=p.between_since + 9.0, is_windows=False))
        self.assertFalse(p.stop_after_ready(now=p.between_since + 9.0, is_windows=True))

        p.handle("12:00:12 [INFO] Uploading 12.5 MB delta to server (in background)...")
        self.assertFalse(p.stop_after_ready(now=p.between_since + 2.0, is_windows=True))

        p.handle("12:00:14 [INFO] Submitted successfully!")
        self.assertTrue(p.stop_after_ready(is_windows=True))
        self.assertTrue(p.stop_after_ready(is_windows=False))

    def test_line_parser_protects_overlapping_handover_and_prior_uploads(self):
        # Round 1 upload is still running when Round 2 enters hand_over (submit.rs:88-91).
        p = burn_backend._LineParser(lambda *_: None)
        p.handle("12:00:00 [INFO] Round 1")
        p.handle("12:00:01 [INFO] [status] uploading")
        p.handle("12:00:02 [INFO] Round complete. Next round in 10s...")
        r1_between = p.between_since
        p.handle("12:00:03 [INFO] Uploading 20.0 MB delta to server (in background)...")

        # Round 2 starts while Round 1 is still uploading: stale between_since must clear.
        p.handle("12:00:12 [INFO] Round 2")
        p.handle("12:00:12 [INFO] [status] waiting")
        self.assertIsNone(p.between_since)
        self.assertFalse(p.stop_after_ready(now=r1_between + 20.0, is_windows=False))
        self.assertFalse(p.stop_after_ready(now=r1_between + 20.0, is_windows=True))

        # Round 2 finishes training and waits for Round 1's upload before spawning its own.
        p.handle("12:00:20 [INFO] [status] training")
        p.handle("12:00:30 [INFO] [status] uploading")
        p.handle("12:00:31 [INFO] Previous upload still in progress; this round's delta will upload right after it.")
        p.handle("12:00:31 [INFO] [status] waiting")
        # Round 1 finishes while Round 2's delta is still awaiting handover: must NOT stop yet.
        p.handle("12:00:32 [INFO] Submitted successfully!")
        self.assertFalse(p.stop_after_ready(is_windows=True))
        self.assertFalse(p.stop_after_ready(is_windows=False))

        # Round 2 hands over its delta and completes upload: now safe to stop.
        p.handle("12:00:33 [INFO] Round complete. Next round in 10s...")
        self.assertFalse(p.stop_after_ready(now=p.between_since + 1.0, is_windows=True))
        p.handle("12:00:34 [INFO] Uploading 18.0 MB delta to server (in background)...")
        self.assertFalse(p.stop_after_ready(now=p.between_since + 1.0, is_windows=True))
        p.handle("12:00:35 [INFO] Submitted successfully!")
        self.assertTrue(p.stop_after_ready(is_windows=True))
        self.assertTrue(p.stop_after_ready(is_windows=False))

    def test_line_parser_round_failed_preserves_prior_in_flight_upload(self):
        p = burn_backend._LineParser(lambda *_: None)
        p.handle("12:00:01 [INFO] [status] uploading")
        p.handle("12:00:02 [INFO] Round complete. Next round in 10s...")
        p.handle("12:00:03 [INFO] Uploading 20.0 MB delta to server (in background)...")
        p.handle("12:00:12 [INFO] Round 2")
        p.handle("12:00:13 [INFO] [status] downloading")
        p.handle("12:00:14 [ERROR] Round failed: network timeout")
        p.handle("12:00:14 [INFO] Round failed (1 in a row). Retrying in 10s...")
        # Round 1's upload is still in flight; Windows must wait for it to finish.
        self.assertFalse(p.stop_after_ready(now=p.between_since + 1.0, is_windows=True))
        p.handle("12:00:16 [INFO] Submitted successfully!")
        self.assertTrue(p.stop_after_ready(is_windows=True))

    def test_line_parser_handles_upload_starting_before_round_complete(self):
        # heartbeat.close().await can yield before Round complete logs, letting
        # Uploading... (and even Submitted!) print first.
        p = burn_backend._LineParser(lambda *_: None)
        p.handle("12:00:01 [INFO] [status] uploading")
        p.handle("12:00:02 [INFO] Uploading 10.0 MB delta to server (in background)...")
        self.assertFalse(p.stop_after_ready(is_windows=True))
        p.handle("12:00:03 [INFO] Round complete. Next round in 10s...")
        self.assertFalse(p.stop_after_ready(now=p.between_since + 1.0, is_windows=True))
        p.handle("12:00:04 [INFO] Submitted successfully!")
        self.assertTrue(p.stop_after_ready(is_windows=True))
        self.assertTrue(p.stop_after_ready(is_windows=False))

        # Fast upload finishes during heartbeat.close() before Round complete logs.
        p2 = burn_backend._LineParser(lambda *_: None)
        p2.handle("12:00:01 [INFO] [status] uploading")
        p2.handle("12:00:02 [INFO] Uploading 2.0 MB delta to server (in background)...")
        p2.handle("12:00:03 [INFO] Submitted successfully!")
        self.assertFalse(p2.stop_after_ready(is_windows=True))
        p2.handle("12:00:04 [INFO] Round complete. Next round in 10s...")
        self.assertTrue(p2.stop_after_ready(is_windows=True))
        self.assertTrue(p2.stop_after_ready(is_windows=False))

    def _fake_burn_proc(self):
        lines = queue.Queue()
        stopped = threading.Event()
        stop_calls = []

        class _FakeProc:
            def __init__(self):
                self._rc = None
                self.stdout = self._iter_stdout()

            def _iter_stdout(self):
                while True:
                    item = lines.get()
                    if item is None:
                        return
                    yield item

            def poll(self):
                return self._rc

            def wait(self):
                return 0 if self._rc is None else self._rc

            def _record_stop(self, kind):
                stop_calls.append(kind)
                self._rc = 1
                stopped.set()
                lines.put(None)

            def terminate(self):
                self._record_stop("terminate")

            def send_signal(self, sig):
                self._record_stop(("signal", sig))

            def kill(self):
                self._record_stop("kill")

        return _FakeProc(), lines, stopped, stop_calls

    def test_stop_after_event_waits_for_current_task_and_upload_to_finish(self):
        proc, lines, stopped, stop_calls = self._fake_burn_proc()
        stop_event = threading.Event()
        stop_after = threading.Event()
        events = []

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
             mock.patch.object(burn_backend.subprocess, "Popen", return_value=proc):
            result = []
            t = threading.Thread(
                target=lambda: result.append(burn_backend.run_session(
                    "burn-vulkan", server="http://localhost", anon=True,
                    stop_event=stop_event, stop_after_event=stop_after,
                    emit=lambda ev, data: events.append((ev, data)),
                ))
            )
            t.start()
            try:
                lines.put("12:00:00 [INFO] [status] training\n")
                lines.put("12:00:01 [INFO] [train] step 1/10 loss=2.500 tps=500 left=1.0m\n")
                deadline = threading.Event()
                for _ in range(50):
                    if any(ev == "stats" for ev, _ in events):
                        break
                    deadline.wait(0.02)
                self.assertTrue(any(ev == "stats" for ev, _ in events))

                # Arm stop-after-current mid-task: Burn must keep running through upload.
                stop_after.set()
                self.assertFalse(stopped.wait(0.2))
                self.assertEqual(stop_calls, [])

                lines.put("12:00:09 [INFO] [status] uploading\n")
                lines.put("12:00:10 [INFO] Round complete. Next round in 10s...\n")
                lines.put("12:00:11 [INFO] Uploading 10.0 MB delta to server (in background)...\n")
                self.assertFalse(stopped.wait(0.2))
                self.assertEqual(stop_calls, [])

                # Once the upload finishes, Burn is stopped promptly without error logs.
                lines.put("12:00:12 [INFO] Submitted successfully!\n")
                self.assertTrue(stopped.wait(2.0))
            finally:
                lines.put(None)
                t.join(timeout=5.0)

        self.assertEqual(len(stop_calls), 1)
        self.assertEqual(result, [1])
        logs = [data for ev, data in events if ev == "log"]
        self.assertTrue(any("Stopping Burn after the current task" in m for m in logs))
        self.assertFalse(any("Burn exited with code" in m for m in logs))

    def test_cancelling_stop_after_event_mid_task_lets_burn_continue(self):
        proc, lines, stopped, stop_calls = self._fake_burn_proc()
        stop_event = threading.Event()
        stop_after = threading.Event()
        events = []

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
             mock.patch.object(burn_backend.subprocess, "Popen", return_value=proc):
            t = threading.Thread(
                target=lambda: burn_backend.run_session(
                    "burn-vulkan", server="http://localhost", anon=True,
                    stop_event=stop_event, stop_after_event=stop_after,
                    emit=lambda ev, data: events.append((ev, data)),
                )
            )
            t.start()
            try:
                lines.put("12:00:00 [INFO] [status] training\n")
                deadline = threading.Event()
                for _ in range(50):
                    if any(ev == "status" and data == "training" for ev, data in events):
                        break
                    deadline.wait(0.02)
                stop_after.set()
                self.assertFalse(stopped.wait(0.15))
                stop_after.clear()
                lines.put("12:00:10 [INFO] Round complete. Next round in 10s...\n")
                lines.put("12:00:12 [INFO] Submitted successfully!\n")
                self.assertFalse(stopped.wait(0.2))
                self.assertEqual(stop_calls, [])
            finally:
                lines.put(None)
                t.join(timeout=5.0)

    def test_immediate_stop_event_still_stops_mid_task(self):
        proc, lines, stopped, stop_calls = self._fake_burn_proc()
        stop_event = threading.Event()
        stop_after = threading.Event()
        events = []

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
             mock.patch.object(burn_backend.subprocess, "Popen", return_value=proc):
            t = threading.Thread(
                target=lambda: burn_backend.run_session(
                    "burn-vulkan", server="http://localhost", anon=True,
                    stop_event=stop_event, stop_after_event=stop_after,
                    emit=lambda ev, data: events.append((ev, data)),
                )
            )
            t.start()
            try:
                lines.put("12:00:00 [INFO] [status] training\n")
                deadline = threading.Event()
                for _ in range(50):
                    if any(ev == "status" and data == "training" for ev, data in events):
                        break
                    deadline.wait(0.02)
                stop_event.set()
                self.assertTrue(stopped.wait(2.0))
            finally:
                lines.put(None)
                t.join(timeout=5.0)

        self.assertEqual(len(stop_calls), 1)
        logs = [data for ev, data in events if ev == "log"]
        self.assertTrue(any("Stopping Burn at the next safe step" in m for m in logs))

    def test_engine_output_is_read_as_utf8_whatever_the_system_encoding_is(self):
        # The engines write UTF-8. A Chinese Windows would decode their output as cp936, which has no
        # such sequence as the "…," of the first line, and the reader died there.
        line = "Training on RTX 3060 (BURN-CUDA), device id 1a2b3c4d…, coordinator http://localhost"
        code = f"import sys; sys.stdout.buffer.write({(line + chr(10)).encode('utf-8')!r} + b'bad \\xff byte\\n')"
        real_popen = subprocess.Popen

        def popen_on_chinese_windows(_cmd, **kwargs):
            kwargs.setdefault("encoding", "cp936")
            return real_popen([sys.executable, "-c", code], **kwargs)

        events = []
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
             mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
             mock.patch.object(burn_backend.subprocess, "Popen", side_effect=popen_on_chinese_windows):
            rc = burn_backend.run_session("burn-cuda", server="http://localhost", anon=True, stop_event=None,
                                          emit=lambda ev, data: events.append((ev, data)))
        self.assertEqual(rc, 0)
        logs = [data for ev, data in events if ev == "log"]
        self.assertIn(line, logs)
        self.assertIn("bad \ufffd byte", logs)      # a stray byte is replaced, it does not end the session


if __name__ == "__main__":
    unittest.main()
