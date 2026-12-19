"""client.py hands its events to the overview dashboard (crowd_dash.py), and the dashboard's
snapshot comes back to the page as one 'dash' event.

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network
(the server URL is empty, so the dashboard's poller asks nothing).
"""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # crowd_dash.py sits next to client.py
from test_coordinator_rejected import client  # noqa: E402


class _Sink:
    def __init__(self): self.got = []
    def send(self, ev, data): self.got.append((ev, data))


class DashGlue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.ckpt = Path(tmp.name)
        p = mock.patch.object(client, "CHECKPOINT_DIR", self.ckpt); p.start(); self.addCleanup(p.stop)
        p = mock.patch("builtins.print"); p.start(); self.addCleanup(p.stop)
        self.api = client.Api.__new__(client.Api)   # skip __init__: no backend probing, no files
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
        client._dash_start(self.api); self.addCleanup(self._stop)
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
            client._dash_start(self.api)
        self.assertIsNone(getattr(self.api, "_dash", None))

    def test_a_broken_dashboard_leaves_emit_working(self):
        client._dash_start(self.api); self.addCleanup(self._stop)
        with mock.patch.object(self.api._dash.journal, "add", side_effect=OSError("disk full")):
            self.api.emit("status", "uploading")
        self.assertIn(("status", "uploading"), self.sink.got)


class TaskEventTests(unittest.TestCase):
    MD = {"taskId": "round_7_p1_ab12", "shardConfig": {"shardId": "p1_ab12", "slot": 0, "total": 2},
          "datasetConfig": {"chunkIdx": 1814, "epoch": 0}}

    def test_task_event_from_the_metadata(self):
        ev = client._task_event(self.MD, "round_7_p1_ab12", 527, 2585)
        self.assertEqual(ev, {"taskId": "round_7_p1_ab12", "pool": "p1_ab12", "chunk": 1814, "steps": 527,
                              "round": 2585, "epoch": 0, "poolSize": 2, "peers": None})

    def test_peer_gpus_from_a_server_that_sends_them(self):
        md = json.loads(json.dumps(self.MD))
        md["shardConfig"]["peerGpus"] = ["NVIDIA GeForce RTX 3060", 42, "x" * 300]
        self.assertEqual(client._task_event(md, "t", 527, 2585)["peers"], ["NVIDIA GeForce RTX 3060", "42", "x" * 64])



class DeliveryTests(unittest.TestCase):
    """crowd_dash.py is new, and an update only brings client.py/client.html: the release pins it like
    the MX250 modules, and the client fetches it the first time the window opens."""

    def test_pinned_by_the_release_tool_and_the_client(self):
        src = (Path(__file__).resolve().parents[1] / "tools" / "sign_release.py").read_text(encoding="utf-8")
        self.assertIn('"crowd_dash.py": "sha256_crowddash"', src)
        self.assertEqual(client._EXTRA_MODULES.get("crowd_dash.py"), "sha256_crowddash")
        self.assertNotIn("crowd_dash.py", client._MX250_MODULES)

    def test_fetches_only_the_module_asked_for_and_checks_its_hash(self):
        import hashlib
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        src = "X = 1\n"
        got = []
        def fake_get(url, timeout=None):
            got.append(url); return mock.Mock(text=src, raise_for_status=lambda: None)
        def fake_manifest():
            client._REMOTE_EXTRA["crowd_dash.py"] = hashlib.sha256(src.encode()).hexdigest()
        with mock.patch.object(client, "__file__", str(Path(tmp.name) / "client.py")), \
             mock.patch.object(client, "_fetch_remote_version", side_effect=fake_manifest), \
             mock.patch.object(client.requests, "get", side_effect=fake_get):
            client._ensure_extra_modules(["crowd_dash.py"])
        self.assertEqual(got, [client.EXTRA_URL + "crowd_dash.py"])     # no mx250_*.py along with it
        self.assertEqual((Path(tmp.name) / "crowd_dash.py").read_text(), src)

    def test_a_missing_module_is_fetched_in_the_background(self):
        api = client.Api.__new__(client.Api); api.server_url = ""; api.username = "me"
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        asked = []
        def fake_ensure(names=None):
            asked.append(names); sys.modules.pop("crowd_dash", None)    # "downloaded": importable again
        with mock.patch.dict(sys.modules, {"crowd_dash": None}), \
             mock.patch.object(client, "_ensure_extra_modules", side_effect=fake_ensure), \
             mock.patch.object(client, "_gpu_live_start"), mock.patch("builtins.print"), \
             mock.patch.object(client, "CHECKPOINT_DIR", Path(tmp.name)):
            client._dash_start(api)
            for t in __import__("threading").enumerate():    # not listed if it has already finished
                if t.name == "dash-fetch": t.join(5)
        self.assertEqual(asked, [["crowd_dash.py"]])
        self.assertIsNotNone(api._dash)
        api._dash.stop(); api._dash._thread.join(5)

    def test_a_wrong_hash_is_refused(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        def fake_manifest():
            client._REMOTE_EXTRA["crowd_dash.py"] = "0" * 64
        with mock.patch.object(client, "__file__", str(Path(tmp.name) / "client.py")), \
             mock.patch.object(client, "_fetch_remote_version", side_effect=fake_manifest), \
             mock.patch.object(client.requests, "get", return_value=mock.Mock(text="X = 2\n", raise_for_status=lambda: None)):
            with self.assertRaises(RuntimeError):
                client._ensure_extra_modules(["crowd_dash.py"])
        self.assertFalse((Path(tmp.name) / "crowd_dash.py").exists())

    def _run(self, name, **patches):
        """_dash_start with these client functions replaced; returns the Api once the named thread is done."""
        import threading
        api = client.Api.__new__(client.Api); api.server_url = ""; api.username = "me"
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        started, real = [], threading.Thread
        def thread(*a, **k):
            t = real(*a, **k); started.append(t); return t
        with mock.patch.multiple(client, _gpu_live_start=mock.DEFAULT, CHECKPOINT_DIR=Path(tmp.name), **patches), \
             mock.patch.object(client.threading, "Thread", side_effect=thread), mock.patch("builtins.print"):
            client._dash_start(api)
            first = getattr(api, "_dash", None)
            for t in [t for t in started if t.name == name]: t.join(10)
        self.addCleanup(lambda: api._dash and (api._dash.stop(), api._dash._thread.join(5)))
        return api, first, [t.name for t in started]

    def test_a_failed_download_is_tried_again(self):
        tries = []
        def ensure(names=None, refresh=False):
            tries.append(names)
            if len(tries) < 3: raise RuntimeError("could not download crowd_dash.py: 429")
            sys.modules.pop("crowd_dash", None)
        with mock.patch.dict(sys.modules, {"crowd_dash": None}):
            api, first, _ = self._run("dash-fetch", _ensure_extra_modules=ensure, DASH_FETCH_RETRY_S=0.01)
        self.assertIsNone(first)
        self.assertEqual(len(tries), 3)
        self.assertIsNotNone(api._dash)

    def test_an_outdated_copy_is_replaced_and_the_new_one_runs(self):
        got = []
        with mock.patch.dict(sys.modules):
            api, first, _ = self._run("dash-refresh", _extra_module_outdated=lambda name: name == "crowd_dash.py",
                                      _ensure_extra_modules=lambda names=None, refresh=False: got.append((names, refresh)))
        self.assertEqual(got, [(["crowd_dash.py"], True)])
        self.assertIsNot(api._dash, first)
        self.assertTrue(first._stop.is_set())
        self.assertFalse(first._thread.is_alive())

    def test_a_failed_replacement_keeps_the_old_copy_running(self):
        with mock.patch.dict(sys.modules):
            api, first, _ = self._run("dash-refresh", _extra_module_outdated=lambda name: True,
                                      _ensure_extra_modules=mock.Mock(side_effect=RuntimeError("offline")))
        self.assertIs(api._dash, first)
        self.assertFalse(first._stop.is_set())

    def test_updates_turned_off_leave_the_copy_alone(self):
        _, _, names = self._run("dash-refresh", _update_mode=lambda: "off")
        self.assertNotIn("dash-refresh", names)

    def test_what_counts_as_outdated(self):
        import hashlib
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); base = Path(tmp.name)
        pinned = hashlib.sha256(b"X = 2\n").hexdigest()
        def outdated(version=client.CLIENT_VERSION):
            def manifest():
                client._REMOTE_EXTRA["crowd_dash.py"] = pinned; return version, "", ""
            with mock.patch.object(client, "__file__", str(base / "client.py")), \
                 mock.patch.object(client, "_fetch_remote_version", side_effect=manifest):
                return client._extra_module_outdated("crowd_dash.py")
        self.assertFalse(outdated())                                     # no copy: that is the download's job
        (base / "crowd_dash.py").write_bytes(b"X = 2\r\n")
        self.assertFalse(outdated())                                     # the same text, as Windows saves it
        (base / "crowd_dash.py").write_bytes(b"X = 1\n")
        self.assertTrue(outdated())
        self.assertFalse(outdated("99.0"))                               # pinned for another client
        self.assertFalse(outdated(None))                                 # no manifest
        (base / ".git").mkdir()
        self.assertFalse(outdated())


class GpuLiveTests(unittest.TestCase):
    """The reading behind the sidebar's GPU box."""

    def test_precision_is_what_the_client_reports_to_the_coordinator(self):
        with mock.patch.object(client, "_LAST_AUTOCAST", "fp32"), \
             mock.patch.object(client.shutil, "which", return_value=None):
            self.assertEqual(client._gpu_live_reading("cuda", 0), {"precision": "fp32"})

    def test_memory_and_temperature_from_nvidia_smi(self):
        out = "GPU-1b2c3d4e-0000-1111-2222-333344445555, 10035, 11264, 71\n"
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(client.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)) as run:
            self.assertEqual(client._gpu_live_reading("cuda", 0), {"used_gb": 9.8, "total_gb": 11.0, "temp_c": 71})
        self.assertIn("--query-gpu=uuid,memory.used,memory.total,temperature.gpu", run.call_args[0][0])

    def _rocm_torch(self, free_gb=18.0, total_gb=20.0, initialized=True):
        GB = 1024**3
        fake = mock.MagicMock()
        fake.cuda.is_initialized.return_value = bool(initialized)
        fake.cuda.mem_get_info.return_value = (int(free_gb * GB), int(total_gb * GB))
        self._rocm_fake = fake
        return mock.patch.object(client, "torch", fake)

    def test_rocm_memory_from_torch_and_temperature_from_rocm_smi(self):
        out = "GPU[0]          : Management temperature (Sensor edge): 42.0°C\n"
        with mock.patch.object(client, "_LAST_AUTOCAST", "bf16"), self._rocm_torch(), \
             mock.patch.object(client.shutil, "which", return_value="/usr/bin/rocm-smi"), \
             mock.patch.object(client.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)) as run:
            self.assertEqual(client._gpu_live_reading("rocm", 0),
                             {"precision": "bf16", "used_gb": 2.0, "total_gb": 20.0, "temp_c": 42})
        self.assertIn("--showtemp", run.call_args[0][0])

    def test_rocm_without_rocm_smi_still_reports_memory(self):
        # The Windows ROCm install ships no rocm-smi: memory yes, temperature unknown.
        with mock.patch.object(client, "_LAST_AUTOCAST", None), self._rocm_torch(), \
             mock.patch.object(client.shutil, "which", return_value=None):
            self.assertEqual(client._gpu_live_reading("rocm", 0), {"used_gb": 2.0, "total_gb": 20.0})

    def test_rocm_idle_window_reads_the_temperature_and_leaves_the_card_alone(self):
        out = "GPU[0]          : Management temperature (Sensor edge): 42.0°C\n"
        with mock.patch.object(client, "_LAST_AUTOCAST", None), self._rocm_torch(initialized=False), \
             mock.patch.object(client.shutil, "which", return_value="/usr/bin/rocm-smi"), \
             mock.patch.object(client.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)):
            fake = self._rocm_fake
            self.assertEqual(client._gpu_live_reading("rocm", 0), {"temp_c": 42})
        fake.cuda.mem_get_info.assert_not_called()

    def test_rocm_idle_window_without_rocm_smi_gives_nothing(self):
        with mock.patch.object(client, "_LAST_AUTOCAST", None), self._rocm_torch(initialized=False), \
             mock.patch.object(client.shutil, "which", return_value=None):
            fake = self._rocm_fake
            self.assertIsNone(client._gpu_live_reading("rocm", 0))
        fake.cuda.mem_get_info.assert_not_called()

    def test_xpu_memory_from_torch_and_temperature_from_hwmon(self):
        GB = 1024**3
        fake = mock.MagicMock()
        fake.xpu.is_initialized.return_value = True
        fake.xpu.mem_get_info.return_value = (int(3 * GB), int(16 * GB))
        with mock.patch.object(client, "_LAST_AUTOCAST", "bf16"), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client, "_xpu_temp_c", return_value=71):
            self.assertEqual(client._gpu_live_reading("xpu", 0),
                             {"precision": "bf16", "used_gb": 13.0, "total_gb": 16.0, "temp_c": 71})
        with mock.patch.object(client, "_LAST_AUTOCAST", "bf16"), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client, "_xpu_temp_c", return_value=None):
            self.assertEqual(client._gpu_live_reading("xpu", 0),
                             {"precision": "bf16", "used_gb": 13.0, "total_gb": 16.0})

    def test_xpu_without_a_working_mem_get_info_gives_nothing(self):
        fake = mock.MagicMock()
        fake.xpu.is_initialized.return_value = True
        fake.xpu.mem_get_info.side_effect = RuntimeError("no xpu")
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client, "_xpu_temp_c", return_value=None):
            self.assertIsNone(client._gpu_live_reading("xpu", 0))

    def test_xpu_idle_window_reads_the_temperature_only(self):
        fake = mock.MagicMock()
        fake.xpu.is_initialized.return_value = False
        fake.xpu.mem_get_info = mock.Mock()
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client, "_xpu_temp_c", return_value=71):
            self.assertEqual(client._gpu_live_reading("xpu", 0), {"temp_c": 71})
        fake.xpu.mem_get_info.assert_not_called()
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client, "_xpu_temp_c", return_value=None):
            self.assertIsNone(client._gpu_live_reading("xpu", 0))
        fake.xpu.mem_get_info.assert_not_called()

    def test_a_backend_without_the_check_is_treated_as_not_ready(self):
        GB = 1024**3
        torch = types.SimpleNamespace(xpu=types.SimpleNamespace(
            mem_get_info=mock.Mock(return_value=(3 * GB, 16 * GB))))
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client, "torch", torch), \
             mock.patch.object(client, "_xpu_temp_c", return_value=None):
            self.assertIsNone(client._gpu_live_reading("xpu", 0))
        torch.xpu.mem_get_info.assert_not_called()

    def test_mps_memory_is_driver_allocated_over_physical_ram(self):
        GB = 1024**3
        fake = mock.MagicMock()
        fake.mps.driver_allocated_memory.return_value = int(6.25 * GB)
        with mock.patch.object(client, "_LAST_AUTOCAST", "fp32"), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client.subprocess, "run",
                               return_value=mock.Mock(returncode=0, stdout=f"{int(16 * GB)}\n")) as run:
            self.assertEqual(client._gpu_live_reading("mps", 0),
                             {"precision": "fp32", "used_gb": 6.2, "total_gb": 16.0})
        self.assertEqual(run.call_args[0][0][:3], ["sysctl", "-n", "hw.memsize"])

    def test_mps_without_sysctl_gives_nothing(self):
        fake = mock.MagicMock()
        fake.mps.driver_allocated_memory.return_value = 1 << 30
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client, "torch", fake), \
             mock.patch.object(client.subprocess, "run",
                               return_value=mock.Mock(returncode=1, stdout="")):
            self.assertIsNone(client._gpu_live_reading("mps", 0))

    def test_xpu_temperature_walks_the_intel_cards_hwmon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            amd = root / "card0" / "device"; amd.mkdir(parents=True)
            (amd / "vendor").write_text("0x1002\n")   # not Intel: skipped, idx 0 is the next card
            intel = root / "card1" / "device"; intel.mkdir(parents=True)
            (intel / "vendor").write_text("0x8086\n")
            hwmon = intel / "hwmon" / "hwmon3"; hwmon.mkdir(parents=True)
            (hwmon / "temp1_label").write_text("edge\n"); (hwmon / "temp1_input").write_text("62000\n")
            (hwmon / "temp2_label").write_text("junction\n"); (hwmon / "temp2_input").write_text("71000\n")
            self.assertEqual(client._xpu_temp_c(0, root), 62)
            self.assertIsNone(client._xpu_temp_c(1, root))
            self.assertIsNone(client._xpu_temp_c(0, root / "missing"))

    def test_xpu_temperature_without_labels_and_in_numeric_card_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, temp in (("card2", "40000\n"), ("card10", "70000\n")):
                card = root / name / "device"; card.mkdir(parents=True)
                (card / "vendor").write_text("0x8086\n")
                hwmon = card / "hwmon" / "hwmon0"; hwmon.mkdir(parents=True)
                (hwmon / "temp1_input").write_text(temp)   # i915 exposes no tempN_label
            self.assertEqual(client._xpu_temp_c(0, root), 40)     # card2, not card10
            self.assertEqual(client._xpu_temp_c(1, root), 70)
            self.assertIsNone(client._xpu_temp_c(2, root))

    def test_other_backends_and_a_failing_query_give_nothing(self):
        with mock.patch.object(client, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(client.subprocess, "run", side_effect=OSError("boom")):
            self.assertIsNone(client._gpu_live_reading("cuda", 0))
            self.assertIsNone(client._gpu_live_reading("mps", 0))

    def test_auto_backend_resolves_from_active_training_or_probe_cache(self):
        # --web-autostart can start training while selected_backend is still "auto".
        with mock.patch.object(client, "_LAST_AUTOCAST", "bf16"), self._rocm_torch(), \
             mock.patch.object(client, "train_backend", "ROCM"), \
             mock.patch.object(client.shutil, "which", return_value=None):
            self.assertEqual(client._gpu_live_reading("auto", 0),
                             {"precision": "bf16", "used_gb": 2.0, "total_gb": 20.0})

        with mock.patch.object(client, "_LAST_AUTOCAST", None), self._rocm_torch(), \
             mock.patch.object(client, "train_backend", None), \
             mock.patch.dict(client._BACKEND_CACHE, {"preferred": "rocm"}, clear=False), \
             mock.patch.object(client.shutil, "which", return_value=None):
            self.assertEqual(client._gpu_live_reading("auto", 0), {"used_gb": 2.0, "total_gb": 20.0})

        # Active train_backend takes precedence over a disagreeing probe cache.
        with mock.patch.object(client, "_LAST_AUTOCAST", None), self._rocm_torch(), \
             mock.patch.object(client, "train_backend", "CPU"), \
             mock.patch.dict(client._BACKEND_CACHE, {"preferred": "rocm"}, clear=False), \
             mock.patch.object(client.shutil, "which", return_value=None):
            self.assertEqual(client._effective_live_backend("auto"), "cpu")
            self.assertIsNone(client._gpu_live_reading("auto", 0))

        # Explicit non-auto backend is never overridden by train_backend or cache.
        with mock.patch.object(client, "_LAST_AUTOCAST", None), self._rocm_torch(), \
             mock.patch.object(client, "train_backend", "ROCM"), \
             mock.patch.dict(client._BACKEND_CACHE, {"preferred": "rocm"}, clear=False), \
             mock.patch.object(client.shutil, "which", return_value=None):
            self.assertIsNone(client._gpu_live_reading("cpu", 0))

    def test_publish_backends_resolves_auto_even_when_autostart_is_running(self):
        live_thread = types.SimpleNamespace(is_alive=lambda: True)
        data = {"available": {"cpu": True, "rocm": True}, "preferred": "rocm", "gpus": []}

        with mock.patch.dict(client.os.environ, {}, clear=False):
            client.os.environ.pop("CROWDGPT_HONOR_SAVED_BACKEND", None)

            # Active autostart with resolved train_backend.
            events = []
            api = types.SimpleNamespace(
                thread=live_thread, selected_backend="auto", _initial_backend="auto",
                emit=lambda ev, d: events.append((ev, d)),
            )
            with mock.patch.object(client, "train_backend", "ROCM"):
                client._publish_backends(api, data)
            self.assertEqual(api.selected_backend, "rocm")
            self.assertEqual([d for ev, d in events if ev == "backends"][0]["current"], "rocm")

            # Autostart before _do_backend_setup() finishes (train_backend still None) falls back to pref.
            api_early = types.SimpleNamespace(
                thread=live_thread, selected_backend="auto", _initial_backend="auto",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client, "train_backend", None):
                client._publish_backends(api_early, data)
            self.assertEqual(api_early.selected_backend, "rocm")

            # CLI set selected_backend="auto" over a saved _initial_backend="cpu" (--web --gpu N).
            api_cli = types.SimpleNamespace(
                thread=live_thread, selected_backend="auto", _initial_backend="cpu",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client, "train_backend", "ROCM"):
                client._publish_backends(api_cli, data)
            self.assertEqual(api_cli.selected_backend, "rocm")

            # An explicit non-auto backend like "cpu" is still left alone while training runs.
            api_cpu = types.SimpleNamespace(
                thread=live_thread, selected_backend="cpu", _initial_backend="cpu",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client, "train_backend", "CPU"):
                client._publish_backends(api_cpu, data)
            self.assertEqual(api_cpu.selected_backend, "cpu")

        # CROWDGPT_HONOR_SAVED_BACKEND=1 still resolves "auto" (not a valid UI dropdown option).
        with mock.patch.dict(client.os.environ, {"CROWDGPT_HONOR_SAVED_BACKEND": "1"}, clear=False):
            api_honor = types.SimpleNamespace(
                thread=live_thread, selected_backend="auto", _initial_backend="auto",
                emit=lambda ev, d: None,
            )
            with mock.patch.object(client, "train_backend", "ROCM"):
                client._publish_backends(api_honor, data)
            self.assertEqual(api_honor.selected_backend, "rocm")


if __name__ == "__main__":
    unittest.main()
