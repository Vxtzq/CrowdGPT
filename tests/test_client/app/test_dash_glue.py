"""The client hands its events to the overview dashboard (app/dash.py), and the dashboard's
snapshot comes back to the page as one 'dash' event.

Uses the stubbed client from support.stub_client: no torch, no GUI, no network
(the server URL is empty, so the dashboard's poller asks nothing).
"""

import json
import os
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

from support.stub_client import client


class _Sink:
    def __init__(self):
        self.got = []

    def send(self, ev, data):
        self.got.append((ev, data))


class DashGlue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ckpt = Path(tmp.name)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", self.ckpt)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch("builtins.print")
        p.start()
        self.addCleanup(p.stop)
        # The GPU box's reader never ends (it polls every 5 s); left running it would sleep through
        # whatever later test patches time.sleep. GpuLiveTests covers its reading.
        p = mock.patch.object(client.dash_glue, "_gpu_live_start")
        p.start()
        self.addCleanup(p.stop)
        self.api = client.jsapi.Api.__new__(client.jsapi.Api)  # skip __init__: no backend probing, no files
        self.api._lp = 0.0
        self.api.server_url = ""
        self.api.username = "me"
        self.sink = _Sink()
        self.api._add_sink(self.sink)

    def _stop(self):
        d = getattr(self.api, "_dash", None)
        if d is not None:
            d.stop()
            if d._thread is not None:
                d._thread.join(5)
            if d._past_thread is not None:
                d._past_thread.join(5)

    def _wait_for(self, cond, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.05)
        return False

    def test_nothing_runs_until_the_window_starts_it(self):
        self.api.emit("status", "training")
        self.assertIsNone(getattr(self.api, "_dash", None))
        self.assertEqual(list(self.ckpt.iterdir()), [])
        self.assertEqual([e for e, _ in self.sink.got], ["status"])

    def test_events_reach_the_journal_and_the_snapshot_reaches_the_page(self):
        client.dash_glue._dash_start(self.api)
        self.addCleanup(self._stop)
        self.assertIsNotNone(self.api._dash)
        self.api.emit(
            "task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2}
        )
        self.api.emit("status", "training")
        self.assertTrue(
            self._wait_for(
                lambda: any(e == "dash" and (d.get("cur") or {}).get("chunk") == 7 for e, d in self.sink.got)
            )
        )
        snap = next(d for e, d in reversed(self.sink.got) if e == "dash")
        json.dumps(snap)  # it went through sanitize_for_json and stays JSON
        lines = (self.ckpt / "dash_journal.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x)["kind"] for x in lines], ["start", "task", "status"])

    def test_switched_off_by_the_environment(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_DASH": "0"}):
            client.dash_glue._dash_start(self.api)
        self.assertIsNone(getattr(self.api, "_dash", None))

    def test_a_broken_dashboard_leaves_emit_working(self):
        client.dash_glue._dash_start(self.api)
        self.addCleanup(self._stop)
        with mock.patch.object(self.api._dash.journal, "add", side_effect=OSError("disk full")):
            self.api.emit("status", "uploading")
        self.assertIn(("status", "uploading"), self.sink.got)

    def test_dash_stop_stops_dashboard_promptly_and_calls_gpu_live_stop(self):
        slept = []
        # Replace only dash's module-local `time` binding so unrelated daemon threads
        # from other tests (e.g. Windows icon-retry) cannot pollute `slept`.
        fake_time = types.SimpleNamespace(**{**vars(time), "sleep": slept.append})
        with mock.patch.object(client.dash, "time", fake_time):
            client.dash_glue._dash_start(self.api)
            self.addCleanup(self._stop)
            d = self.api._dash
            self.assertIsNotNone(d)
            self.assertTrue(self._wait_for(lambda: any(e == "dash" for e, _ in self.sink.got)))
            with mock.patch.object(client.dash_glue, "_gpu_live_stop") as gpu_stop:
                client.dash_glue._dash_stop(self.api)
                d._thread.join(5.0)
                if d._past_thread is not None:
                    d._past_thread.join(5.0)
        self.assertTrue(d._stop.is_set())
        self.assertFalse(d._thread.is_alive())
        if d._past_thread is not None:
            self.assertFalse(d._past_thread.is_alive())
        self.assertEqual(slept, [])  # waited on _stop Event, never time.sleep(1.0)
        gpu_stop.assert_called_once_with(self.api)
        # Stopping an unstarted or mock API is harmless.
        client.dash_glue._dash_stop(mock.Mock(spec=[]))
        client.dash_glue._dash_stop(mock.Mock())

    def test_concurrent_observe_and_snapshot_stay_thread_safe(self):
        d = client.dash.Dash(self.ckpt, push=lambda *a: None, server_fn=lambda: "", user_fn=lambda: "me")
        errors = []
        reads = [0]
        stop = threading.Event()
        start_barrier = threading.Barrier(2)

        def writer():
            try:
                start_barrier.wait(5.0)
                for i in range(40):
                    d.observe("status", "downloading")
                    d.observe("overlay_progress", {"total": 100_000_000})
                    d.observe("status", "training")
                    d.observe(
                        "task",
                        {
                            "taskId": f"t{i}",
                            "pool": "p1",
                            "chunk": i,
                            "steps": 100,
                            "round": 1,
                            "epoch": 0,
                            "poolSize": 2,
                            "peers": ["RTX"],
                        },
                    )
                    for s in range(1, 25):
                        d.observe("stats", {"step": s, "target": 100, "time_left": 5.0, "tps": 2500.0, "loss": 3.1})
                    d.observe("status", "idle")
            except BaseException as exc:  # noqa: BLE001 - capture any worker thread failure
                errors.append(exc)
            finally:
                stop.set()

        def reader():
            try:
                start_barrier.wait(5.0)
                while not stop.is_set():
                    snap = d.snapshot()
                    reads[0] += 1
                    if snap["status"] == "idle" and snap["cur"] is not None:
                        self.assertEqual(set(snap["cur"].keys()), {"taskId", "result"})
                    if snap["cur"] is not None and snap["prev"] is not None:
                        self.assertNotEqual(snap["prev"].get("taskId"), snap["cur"].get("taskId"))
                    time.sleep(0)
            except BaseException as exc:  # noqa: BLE001 - capture any worker thread failure
                errors.append(exc)

        tw = threading.Thread(target=writer)
        tr = threading.Thread(target=reader)
        tw.start()
        tr.start()
        tw.join(10)
        tr.join(10)
        self.assertFalse(tw.is_alive())
        self.assertFalse(tr.is_alive())
        self.assertGreater(reads[0], 0)
        self.assertEqual(errors, [])


class TaskEventTests(unittest.TestCase):
    MD: ClassVar[dict] = {
        "taskId": "round_7_p1_ab12",
        "shardConfig": {"shardId": "p1_ab12", "slot": 0, "total": 2},
        "datasetConfig": {"chunkIdx": 1814, "epoch": 0},
    }

    def test_task_event_from_the_metadata(self):
        ev = client.task_meta._task_event(self.MD, "round_7_p1_ab12", 527, 2585)
        self.assertEqual(
            ev,
            {
                "taskId": "round_7_p1_ab12",
                "pool": "p1_ab12",
                "chunk": 1814,
                "steps": 527,
                "round": 2585,
                "epoch": 0,
                "poolSize": 2,
                "peers": None,
            },
        )

    def test_peer_gpus_from_a_server_that_sends_them(self):
        md = json.loads(json.dumps(self.MD))
        md["shardConfig"]["peerGpus"] = ["NVIDIA GeForce RTX 3060", 42, "x" * 300]
        self.assertEqual(
            client.task_meta._task_event(md, "t", 527, 2585)["peers"], ["NVIDIA GeForce RTX 3060", "42", "x" * 64]
        )


class GpuLiveTests(unittest.TestCase):
    """The reading behind the sidebar's GPU box."""

    def test_precision_is_what_the_client_reports_to_the_coordinator(self):
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "fp32"),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            self.assertEqual(client.dash_glue._gpu_live_reading("cuda", 0), {"precision": "fp32"})

    def test_memory_and_temperature_from_nvidia_smi(self):
        out = "GPU-1b2c3d4e-0000-1111-2222-333344445555, 10035, 11264, 71\n"
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(
                client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)
            ) as run,
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("cuda", 0), {"used_gb": 9.8, "total_gb": 11.0, "temp_c": 71}
            )
        self.assertIn("--query-gpu=uuid,memory.used,memory.total,temperature.gpu", run.call_args[0][0])

    def test_burn_backends_report_nvidia_memory_and_precision(self):
        out = "GPU-1b2c3d4e-0000-1111-2222-333344445555, 10035, 11264, 71\n"
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)),
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("burn-vulkan", 0),
                {"precision": "fp32", "used_gb": 9.8, "total_gb": 11.0, "temp_c": 71},
            )
            self.assertEqual(
                client.dash_glue._gpu_live_reading("burn-cuda", 0),
                {"precision": "bf16", "used_gb": 9.8, "total_gb": 11.0, "temp_c": 71},
            )

    def _rocm_torch(self, free_gb=18.0, total_gb=20.0, initialized=True):
        GB = 1024**3
        fake = mock.MagicMock()
        fake.cuda.is_initialized.return_value = bool(initialized)
        fake.cuda.mem_get_info.return_value = (int(free_gb * GB), int(total_gb * GB))
        self._rocm_fake = fake
        return mock.patch.object(client.dash_glue, "torch", fake)

    def test_rocm_memory_from_torch_and_temperature_from_rocm_smi(self):
        out = "GPU[0]          : Management temperature (Sensor edge): 42.0°C\n"
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            self._rocm_torch(),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/rocm-smi"),
            mock.patch.object(
                client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)
            ) as run,
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("rocm", 0),
                {"precision": "bf16", "used_gb": 2.0, "total_gb": 20.0, "temp_c": 42},
            )
        self.assertIn("--showtemp", run.call_args[0][0])

    def test_rocm_without_rocm_smi_still_reports_memory(self):
        # The Windows ROCm install ships no rocm-smi: memory yes, temperature unknown.
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            self._rocm_torch(),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            self.assertEqual(client.dash_glue._gpu_live_reading("rocm", 0), {"used_gb": 2.0, "total_gb": 20.0})

    def test_rocm_idle_window_reads_the_temperature_and_leaves_the_card_alone(self):
        out = "GPU[0]          : Management temperature (Sensor edge): 42.0°C\n"
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            self._rocm_torch(initialized=False),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/rocm-smi"),
            mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)),
        ):
            fake = self._rocm_fake
            self.assertEqual(client.dash_glue._gpu_live_reading("rocm", 0), {"temp_c": 42})
        fake.cuda.mem_get_info.assert_not_called()

    def test_rocm_idle_window_without_rocm_smi_gives_nothing(self):
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            self._rocm_torch(initialized=False),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            fake = self._rocm_fake
            self.assertIsNone(client.dash_glue._gpu_live_reading("rocm", 0))
        fake.cuda.mem_get_info.assert_not_called()

    def test_xpu_memory_from_torch_and_temperature_from_hwmon(self):
        GB = 1024**3
        fake = mock.MagicMock()
        fake.xpu.is_initialized.return_value = True
        fake.xpu.mem_get_info.return_value = (int(3 * GB), int(16 * GB))
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", return_value=71),
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("xpu", 0),
                {"precision": "bf16", "used_gb": 13.0, "total_gb": 16.0, "temp_c": 71},
            )
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", return_value=None),
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("xpu", 0), {"precision": "bf16", "used_gb": 13.0, "total_gb": 16.0}
            )

    def test_xpu_without_a_working_mem_get_info_gives_nothing(self):
        fake = mock.MagicMock()
        fake.xpu.is_initialized.return_value = True
        fake.xpu.mem_get_info.side_effect = RuntimeError("no xpu")
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", return_value=None),
        ):
            self.assertIsNone(client.dash_glue._gpu_live_reading("xpu", 0))

    def test_xpu_idle_window_reads_the_temperature_only(self):
        fake = mock.MagicMock()
        fake.xpu.is_initialized.return_value = False
        fake.xpu.mem_get_info = mock.Mock()
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", return_value=71),
        ):
            self.assertEqual(client.dash_glue._gpu_live_reading("xpu", 0), {"temp_c": 71})
        fake.xpu.mem_get_info.assert_not_called()
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", return_value=None),
        ):
            self.assertIsNone(client.dash_glue._gpu_live_reading("xpu", 0))
        fake.xpu.mem_get_info.assert_not_called()

    def test_a_backend_without_the_check_is_treated_as_not_ready(self):
        GB = 1024**3
        torch = types.SimpleNamespace(xpu=types.SimpleNamespace(mem_get_info=mock.Mock(return_value=(3 * GB, 16 * GB))))
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue, "torch", torch),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", return_value=None),
        ):
            self.assertIsNone(client.dash_glue._gpu_live_reading("xpu", 0))
        torch.xpu.mem_get_info.assert_not_called()

    def test_mps_memory_is_driver_allocated_over_physical_ram(self):
        GB = 1024**3
        fake = mock.MagicMock()
        fake.mps.driver_allocated_memory.return_value = int(6.25 * GB)
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "fp32"),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(
                client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=f"{int(16 * GB)}\n")
            ) as run,
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("mps", 0), {"precision": "fp32", "used_gb": 6.2, "total_gb": 16.0}
            )
        self.assertEqual(run.call_args[0][0][:3], ["sysctl", "-n", "hw.memsize"])

    def test_mps_without_sysctl_gives_nothing(self):
        fake = mock.MagicMock()
        fake.mps.driver_allocated_memory.return_value = 1 << 30
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="")),
        ):
            self.assertIsNone(client.dash_glue._gpu_live_reading("mps", 0))

    def test_xpu_temperature_walks_the_intel_cards_hwmon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            amd = root / "card0" / "device"
            amd.mkdir(parents=True)
            (amd / "vendor").write_text("0x1002\n")  # not Intel: skipped, idx 0 is the next card
            intel = root / "card1" / "device"
            intel.mkdir(parents=True)
            (intel / "vendor").write_text("0x8086\n")
            hwmon = intel / "hwmon" / "hwmon3"
            hwmon.mkdir(parents=True)
            (hwmon / "temp1_label").write_text("edge\n")
            (hwmon / "temp1_input").write_text("62000\n")
            (hwmon / "temp2_label").write_text("junction\n")
            (hwmon / "temp2_input").write_text("71000\n")
            self.assertEqual(client.dash_glue._xpu_temp_c(0, root), 62)
            self.assertIsNone(client.dash_glue._xpu_temp_c(1, root))
            self.assertIsNone(client.dash_glue._xpu_temp_c(0, root / "missing"))

    def test_xpu_temperature_without_labels_and_in_numeric_card_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, temp in (("card2", "40000\n"), ("card10", "70000\n")):
                card = root / name / "device"
                card.mkdir(parents=True)
                (card / "vendor").write_text("0x8086\n")
                hwmon = card / "hwmon" / "hwmon0"
                hwmon.mkdir(parents=True)
                (hwmon / "temp1_input").write_text(temp)  # i915 exposes no tempN_label
            self.assertEqual(client.dash_glue._xpu_temp_c(0, root), 40)  # card2, not card10
            self.assertEqual(client.dash_glue._xpu_temp_c(1, root), 70)
            self.assertIsNone(client.dash_glue._xpu_temp_c(2, root))

    def test_other_backends_and_a_failing_query_give_nothing(self):
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(client.dash_glue.subprocess, "run", side_effect=OSError("boom")),
        ):
            self.assertIsNone(client.dash_glue._gpu_live_reading("cuda", 0))
            self.assertIsNone(client.dash_glue._gpu_live_reading("mps", 0))

    def test_the_reader_ends_when_it_is_stopped_and_never_sleeps_through_a_patched_clock(self):
        emitted, slept = [], []
        api = mock.Mock(selected_backend="cuda")
        api.emit = lambda ev, data: emitted.append((ev, data))
        with (
            mock.patch.object(client.dash_glue, "_gpu_live_reading", return_value={"precision": "fp32"}),
            mock.patch.object(client.dash_glue.time, "sleep", slept.append),
        ):
            before = set(threading.enumerate())
            client.dash_glue._gpu_live_start(api, every=60.0)  # a minute: only a stop can end it in time
            thread = next(t for t in threading.enumerate() if t.name == "crowdgpt-gpu-live" and t not in before)
            deadline = time.time() + 5
            while not emitted and time.time() < deadline:
                threading.Event().wait(0.01)
            self.assertEqual(emitted[0], ("gpu_live", {"precision": "fp32"}))
            client.dash_glue._gpu_live_stop(api)
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertNotIn(60.0, slept)  # it waited on its event, not on time.sleep

    def test_stopping_what_never_started_is_harmless(self):
        client.dash_glue._gpu_live_stop(mock.Mock(spec=[]))
        client.dash_glue._gpu_live_stop(mock.Mock())  # a mock's attribute is not an event

    def test_auto_backend_resolves_from_active_training_or_probe_cache(self):
        # --web-autostart can start training while selected_backend is still "auto".
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            self._rocm_torch(),
            mock.patch.object(client.device_state, "train_backend", "ROCM"),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("auto", 0), {"precision": "bf16", "used_gb": 2.0, "total_gb": 20.0}
            )

        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            self._rocm_torch(),
            mock.patch.object(client.device_state, "train_backend", None),
            mock.patch.dict(client.hwprobe._BACKEND_CACHE, {"preferred": "rocm"}, clear=False),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            self.assertEqual(client.dash_glue._gpu_live_reading("auto", 0), {"used_gb": 2.0, "total_gb": 20.0})

        # Active train_backend takes precedence over a disagreeing probe cache.
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            self._rocm_torch(),
            mock.patch.object(client.device_state, "train_backend", "CPU"),
            mock.patch.dict(client.hwprobe._BACKEND_CACHE, {"preferred": "rocm"}, clear=False),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            self.assertEqual(client.dash_glue._effective_live_backend("auto"), "cpu")
            self.assertIsNone(client.dash_glue._gpu_live_reading("auto", 0))

        # Explicit non-auto backend is never overridden by train_backend or cache.
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None),
            self._rocm_torch(),
            mock.patch.object(client.device_state, "train_backend", "ROCM"),
            mock.patch.dict(client.hwprobe._BACKEND_CACHE, {"preferred": "rocm"}, clear=False),
            mock.patch.object(client.dash_glue.shutil, "which", return_value=None),
        ):
            self.assertIsNone(client.dash_glue._gpu_live_reading("cpu", 0))

    def test_publish_backends_resolves_auto_even_when_autostart_is_running(self):
        live_thread = types.SimpleNamespace(is_alive=lambda: True)
        data = {"available": {"cpu": True, "rocm": True}, "preferred": "rocm", "gpus": []}

        with mock.patch.dict(client.os.environ, {}, clear=False):
            client.os.environ.pop("CROWDGPT_HONOR_SAVED_BACKEND", None)

            # Active autostart with resolved train_backend.
            events = []
            api = types.SimpleNamespace(
                thread=live_thread,
                selected_backend="auto",
                _initial_backend="auto",
                emit=lambda ev, d: events.append((ev, d)),
            )
            with mock.patch.object(client.device_state, "train_backend", "ROCM"):
                client.hwprobe._publish_backends(api, data)
            self.assertEqual(api.selected_backend, "rocm")
            self.assertEqual([d for ev, d in events if ev == "backends"][0]["current"], "rocm")

            # Autostart before _do_backend_setup() finishes (train_backend still None) falls back to pref.
            api_early = types.SimpleNamespace(
                thread=live_thread,
                selected_backend="auto",
                _initial_backend="auto",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client.device_state, "train_backend", None):
                client.hwprobe._publish_backends(api_early, data)
            self.assertEqual(api_early.selected_backend, "rocm")

            # CLI set selected_backend="auto" over a saved _initial_backend="cpu" (--web --gpu N).
            api_cli = types.SimpleNamespace(
                thread=live_thread,
                selected_backend="auto",
                _initial_backend="cpu",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client.device_state, "train_backend", "ROCM"):
                client.hwprobe._publish_backends(api_cli, data)
            self.assertEqual(api_cli.selected_backend, "rocm")

            # An explicit non-auto backend like "cpu" is still left alone while training runs.
            api_cpu = types.SimpleNamespace(
                thread=live_thread,
                selected_backend="cpu",
                _initial_backend="cpu",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client.device_state, "train_backend", "CPU"):
                client.hwprobe._publish_backends(api_cpu, data)
            self.assertEqual(api_cpu.selected_backend, "cpu")

        # CROWDGPT_HONOR_SAVED_BACKEND=1 still resolves "auto" (not a valid UI dropdown option).
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HONOR_SAVED_BACKEND": "1"}, clear=False):
            api_honor = types.SimpleNamespace(
                thread=live_thread,
                selected_backend="auto",
                _initial_backend="auto",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client.device_state, "train_backend", "ROCM"):
                client.hwprobe._publish_backends(api_honor, data)
            self.assertEqual(api_honor.selected_backend, "rocm")


if __name__ == "__main__":
    unittest.main()
