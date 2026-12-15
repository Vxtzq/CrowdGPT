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
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client


class _Sink:
    def __init__(self): self.got = []
    def send(self, ev, data): self.got.append((ev, data))


class DashGlue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.ckpt = Path(tmp.name)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", self.ckpt); p.start(); self.addCleanup(p.stop)
        p = mock.patch("builtins.print"); p.start(); self.addCleanup(p.stop)
        # The GPU box's reader never ends (it polls every 5 s); left running it would sleep through
        # whatever later test patches time.sleep. GpuLiveTests covers its reading.
        p = mock.patch.object(client.dash_glue, "_gpu_live_start"); p.start(); self.addCleanup(p.stop)
        self.api = client.jsapi.Api.__new__(client.jsapi.Api)   # skip __init__: no backend probing, no files
        self.api._lp = 0.0
        self.api.server_url = ""
        self.api.username = "me"
        self.sink = _Sink()
        self.api._add_sink(self.sink)

    def _stop(self):
        d = getattr(self.api, "_dash", None)
        if d is not None:
            d.stop(); d._thread.join(5)

    def _wait_for(self, cond, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond(): return True
            time.sleep(0.05)
        return False

    def test_nothing_runs_until_the_window_starts_it(self):
        self.api.emit("status", "training")
        self.assertIsNone(getattr(self.api, "_dash", None))
        self.assertEqual(list(self.ckpt.iterdir()), [])
        self.assertEqual([e for e, _ in self.sink.got], ["status"])

    def test_events_reach_the_journal_and_the_snapshot_reaches_the_page(self):
        client.dash_glue._dash_start(self.api); self.addCleanup(self._stop)
        self.assertIsNotNone(self.api._dash)
        self.api.emit("task", {"taskId": "t1", "pool": "p1", "chunk": 7, "steps": 480, "round": 3, "epoch": 1, "poolSize": 2})
        self.api.emit("status", "training")
        self.assertTrue(self._wait_for(lambda: any(e == "dash" and (d.get("cur") or {}).get("chunk") == 7 for e, d in self.sink.got)))
        snap = next(d for e, d in reversed(self.sink.got) if e == "dash")
        json.dumps(snap)                                            # it went through sanitize_for_json and stays JSON
        lines = (self.ckpt / "dash_journal.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x)["kind"] for x in lines], ["start", "task", "status"])

    def test_switched_off_by_the_environment(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_DASH": "0"}):
            client.dash_glue._dash_start(self.api)
        self.assertIsNone(getattr(self.api, "_dash", None))

    def test_a_broken_dashboard_leaves_emit_working(self):
        client.dash_glue._dash_start(self.api); self.addCleanup(self._stop)
        with mock.patch.object(self.api._dash.journal, "add", side_effect=OSError("disk full")):
            self.api.emit("status", "uploading")
        self.assertIn(("status", "uploading"), self.sink.got)


class TaskEventTests(unittest.TestCase):
    MD = {"taskId": "round_7_p1_ab12", "shardConfig": {"shardId": "p1_ab12", "slot": 0, "total": 2},
          "datasetConfig": {"chunkIdx": 1814, "epoch": 0}}

    def test_task_event_from_the_metadata(self):
        ev = client.task_meta._task_event(self.MD, "round_7_p1_ab12", 527, 2585)
        self.assertEqual(ev, {"taskId": "round_7_p1_ab12", "pool": "p1_ab12", "chunk": 1814, "steps": 527,
                              "round": 2585, "epoch": 0, "poolSize": 2, "peers": None})

    def test_peer_gpus_from_a_server_that_sends_them(self):
        md = json.loads(json.dumps(self.MD))
        md["shardConfig"]["peerGpus"] = ["NVIDIA GeForce RTX 3060", 42, "x" * 300]
        self.assertEqual(client.task_meta._task_event(md, "t", 527, 2585)["peers"], ["NVIDIA GeForce RTX 3060", "42", "x" * 64])



class GpuLiveTests(unittest.TestCase):
    """The reading behind the sidebar's GPU box."""

    def test_precision_is_what_the_client_reports_to_the_coordinator(self):
        with mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "fp32"), \
             mock.patch.object(client.dash_glue.shutil, "which", return_value=None):
            self.assertEqual(client.dash_glue._gpu_live_reading("cuda", 0), {"precision": "fp32"})

    def test_memory_and_temperature_from_nvidia_smi(self):
        out = "GPU-1b2c3d4e-0000-1111-2222-333344445555, 10035, 11264, 71\n"
        with mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)) as run:
            self.assertEqual(client.dash_glue._gpu_live_reading("cuda", 0), {"used_gb": 9.8, "total_gb": 11.0, "temp_c": 71})
        self.assertIn("--query-gpu=uuid,memory.used,memory.total,temperature.gpu", run.call_args[0][0])

    def test_other_backends_and_a_failing_query_give_nothing(self):
        with mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(client.dash_glue.subprocess, "run", side_effect=OSError("boom")):
            self.assertIsNone(client.dash_glue._gpu_live_reading("cuda", 0))
            self.assertIsNone(client.dash_glue._gpu_live_reading("mps", 0))

    def test_the_reader_ends_when_it_is_stopped_and_never_sleeps_through_a_patched_clock(self):
        emitted, slept = [], []
        api = mock.Mock(selected_backend="cuda"); api.emit = lambda ev, data: emitted.append((ev, data))
        with mock.patch.object(client.dash_glue, "_gpu_live_reading", return_value={"precision": "fp32"}), \
             mock.patch.object(client.dash_glue.time, "sleep", slept.append):
            before = set(threading.enumerate())
            client.dash_glue._gpu_live_start(api, every=60.0)          # a minute: only a stop can end it in time
            thread = next(t for t in threading.enumerate() if t.name == "crowdgpt-gpu-live" and t not in before)
            deadline = time.time() + 5
            while not emitted and time.time() < deadline: threading.Event().wait(0.01)
            self.assertEqual(emitted[0], ("gpu_live", {"precision": "fp32"}))
            client.dash_glue._gpu_live_stop(api)
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertNotIn(60.0, slept)                                  # it waited on its event, not on time.sleep

    def test_stopping_what_never_started_is_harmless(self):
        client.dash_glue._gpu_live_stop(mock.Mock(spec=[]))
        client.dash_glue._gpu_live_stop(mock.Mock())                  # a mock's attribute is not an event


if __name__ == "__main__":
    unittest.main()
