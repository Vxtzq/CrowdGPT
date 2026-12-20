"""Training on several GPUs picked in the window (Settings > GPUs).

One box ticked is what the window always did. Several ticked turn on the engine behind --gpus from the next
round, without the command line. The GPUs are fakes: what is checked here is the choice, who wins over whom,
what the page is told, and that every card plans its memory from its own VRAM.

    python -m unittest discover -s tests -p test_window_gpus.py -v
"""

import contextlib
import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _Events, client

GB = 1024**3
CARDS = [
    {"idx": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch_ok": True, "arch_needed": "sm_89"},
    {"idx": 1, "name": "RTX 3060", "vram_gb": 12.0, "arch_ok": True, "arch_needed": "sm_86"},
    {"idx": 2, "name": "GT 710", "vram_gb": 2.0, "arch_ok": False, "arch_needed": "sm_35"},
]


class _torch(contextlib.ExitStack):
    """A torch of our own for the modules that use it: the stub in client.torch is shared with the other test files."""

    def __init__(self, initialized=True, **cuda):
        super().__init__()
        self.fake = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: initialized, **cuda),
            device=lambda name: types.SimpleNamespace(type="cuda", index=int(name.split(":")[1])),
        )

    def __enter__(self):
        super().__enter__()
        for module in (client.gpu_pin, client.vram_budget, client.backend_setup, client.dash_glue, client.multigpu):
            self.enter_context(mock.patch.object(module, "torch", self.fake))
        return self

    def start(self):
        self.__enter__()

    def stop(self):
        self.close()


class _Choice(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.file = Path(tmp) / "selected_gpu.json"
        for p in (
            mock.patch.multiple(client.storage, GPU_SELECTION_FILE=self.file, _GPU_PIN=None, _MULTI_GPU_INDICES=[]),
            mock.patch.multiple(
                client.hwprobe, _BACKEND_CACHE={"available": {"cuda": True, "cpu": True}, "gpus": CARDS}
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.events = _Events()
        api.selected_backend = "cuda"
        api.vram_gb = 0.0
        api._hw_changed = False
        api.thread = None

    def told(self):
        """The last 'gpus' event the page got."""
        return [d for e, d in self.events.items if e == "gpus"][-1]


class PickInTheWindow(_Choice):
    def test_several_gpus_are_saved_and_shown_ticked(self):
        self.api.set_gpu([1, 0])
        self.assertEqual(json.loads(self.file.read_text()), {"index": 0, "indices": [0, 1]})
        self.assertEqual((self.told()["current"], self.told()["selected"]), (0, [0, 1]))
        self.assertIn("GPUs → 0, 1", self.events.logs())

    def test_one_gpu_is_saved_the_way_older_clients_read_it(self):
        self.api.set_gpu([0, 1])
        self.api.set_gpu([1])
        self.assertEqual(json.loads(self.file.read_text()), {"index": 1})
        self.assertEqual(self.told()["selected"], [1])
        self.assertIn("GPU → 1", self.events.logs())

    def test_an_empty_or_broken_choice_changes_nothing(self):
        self.api.set_gpu([0, 1])
        for bad in ([], None, "x", [0, "x"], [0, None]):
            with self.subTest(bad=bad):
                self.events.items.clear()
                self.api.set_gpu(bad)
                self.assertEqual(self.told()["selected"], [0, 1])  # told again, so the page redraws its boxes

    def test_updating_the_client_keeps_only_the_gpu_in_use(self):
        self.file.write_text(json.dumps({"index": 1}))  # written by a client without the boxes
        self.api.get_backends()
        self.assertEqual((self.told()["current"], self.told()["selected"]), (1, [1]))

    def test_a_gpu_that_is_gone_is_not_shown_ticked(self):
        self.file.write_text(json.dumps({"index": 1, "indices": [1, 5]}))
        self.api.get_backends()
        self.assertEqual(self.told()["selected"], [1])
        self.file.write_text(json.dumps({"index": 5, "indices": [5, 6]}))
        self.api.get_backends()
        self.assertEqual((self.told()["current"], self.told()["selected"]), (0, [0]))

    def test_the_command_line_wins(self):
        self.api.set_gpu([0, 1])
        saved = self.file.read_text()
        for multi, shown in (([1, 2], [1, 2]), ([], [1])):  # --gpus 1,2 and --gpu 1
            with self.subTest(multi=multi), mock.patch.multiple(client.storage, _GPU_PIN=1, _MULTI_GPU_INDICES=multi):
                self.api.set_gpu([0])
                self.assertEqual(self.told()["selected"], shown)
                self.assertEqual(self.file.read_text(), saved)


class FromTheNextRound(_Choice):
    """_do_backend_setup is what runs at Start and between rounds after a change."""

    def _setup(self, backend="CUDA", device=0, count=3):
        dev = types.SimpleNamespace(type="cuda" if backend != "CPU" else "cpu", index=device)
        ok = {c["idx"]: c["arch_ok"] for c in CARDS}
        with (
            mock.patch.multiple(client.hardware, detect_training_backend=lambda _b: (dev, backend)),
            mock.patch.multiple(client.device_state, train_device=None, train_backend=None),
            mock.patch.multiple(
                client.vram_budget,
                auto_detect_vram_budget=mock.DEFAULT,
                apply_vram_override=mock.DEFAULT,
                install_hard_vram_cap=mock.DEFAULT,
            ),
            mock.patch.multiple(client.kernel_select, _reset_attention_choice=mock.DEFAULT),
            mock.patch.multiple(client.low_vram, _low_vram_reason=lambda *_a: None),
            mock.patch.multiple(client.memory_estimate, _rocm_profile=lambda: {}),
            mock.patch.multiple(client.accel, _check_arch_compat=lambda i: (ok.get(i, False), "", "")),
            mock.patch.dict(client.device_state.memory_config, {"ram_gb": 1.0}),
            _torch(device_count=lambda: count, get_device_name=lambda _i: "RTX 4090"),
        ):
            client.backend_setup._do_backend_setup("auto", 0.0, self.events)
        return list(client.storage._MULTI_GPU_INDICES)

    def test_ticked_gpus_train_together(self):
        self.api.set_gpu([0, 1])
        self.assertEqual(self._setup(), [0, 1])

    def test_the_gpu_the_model_lives_on_comes_first(self):
        self.api.set_gpu([0, 1])
        self.assertEqual(self._setup(device=1), [1, 0])

    def test_back_to_one_gpu(self):
        self.api.set_gpu([0, 1])
        self._setup()
        self.api.set_gpu([1])
        self.assertEqual(self._setup(device=1), [])

    def test_unusable_gpus_are_left_out(self):
        self.api.set_gpu([0, 1, 2])
        self.assertEqual(self._setup(), [0, 1])  # 2 is not supported by this PyTorch build
        self.assertEqual(self._setup(count=1), [])  # 1 was taken out of the computer

    def test_only_on_backends_that_can_do_it(self):
        self.api.set_gpu([0, 1])
        self.assertEqual(self._setup(backend="ROCM"), [0, 1])
        self.assertEqual(self._setup(backend="CPU"), [])

    def test_a_gpus_run_from_the_command_line_is_left_alone(self):
        self.api.set_gpu([0, 1])
        with mock.patch.multiple(client.storage, _GPU_PIN=2, _MULTI_GPU_INDICES=[2, 0]):
            self.assertEqual(self._setup(device=2), [2, 0])


class EachCardItsOwnMemory(unittest.TestCase):
    def setUp(self):
        self.free = {0: (23 * GB, 24 * GB), 1: (11 * GB, 12 * GB)}
        for p in (
            _torch(mem_get_info=lambda i: self.free[i]),
            mock.patch.object(client.vram_budget, "_uma_ram_ceiling_gb", return_value=None),
            mock.patch.dict(client.device_state.memory_config, clear=True),
            mock.patch.multiple(
                client.device_state, train_backend="CUDA", train_device=types.SimpleNamespace(type="cuda", index=0)
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.memory_config = client.device_state.memory_config
        client.vram_budget.auto_detect_vram_budget()
        self.memory_config["auto_gb"] = self.memory_config["ram_gb"]
        client.vram_budget.apply_vram_override(0.0)
        self.margin = client.config.SAFETY_MARGIN_GB + client.config.ALLOCATOR_RESERVE_GB
        self.second = types.SimpleNamespace(type="cuda", index=1)

    def test_the_second_card_is_planned_with_its_own_vram(self):
        self.assertAlmostEqual(self.memory_config["ram_gb"], 23 - self.margin, places=2)
        with client.vram_budget._card_budget(self.second):
            self.assertAlmostEqual(self.memory_config["ram_gb"], 11 - self.margin, places=2)
        self.assertAlmostEqual(self.memory_config["ram_gb"], 23 - self.margin, places=2)

    def test_the_vram_limit_holds_on_every_card(self):
        self.free[0] = (7 * GB, 8 * GB)
        client.vram_budget.auto_detect_vram_budget()
        self.memory_config["auto_gb"] = self.memory_config["ram_gb"]
        client.vram_budget.apply_vram_override(9.0)  # above what the first card has, below the second
        with client.vram_budget._card_budget(self.second):
            self.assertEqual(self.memory_config["ram_gb"], 9.0)

    def test_the_first_cards_budget_comes_back_after_an_error(self):
        with self.assertRaises(RuntimeError), client.vram_budget._card_budget(self.second):
            raise RuntimeError("out of memory")
        self.assertAlmostEqual(self.memory_config["ram_gb"], 23 - self.margin, places=2)

    def test_an_unreadable_card_keeps_the_first_cards_plan(self):
        self.free.pop(1)
        with client.vram_budget._card_budget(self.second):
            self.assertAlmostEqual(self.memory_config["ram_gb"], 23 - self.margin, places=2)

    def test_the_runner_builds_each_replica_inside_its_budget(self):
        seen = []

        def build(_bn, dev, **_kw):
            seen.append((dev.index, self.memory_config["ram_gb"]))
            raise RuntimeError("stop here")

        with (
            mock.patch.multiple(client.transformer, SotaGPT=build),
            mock.patch.multiple(client.hardware, _check_arch_and_warn=lambda *_a: True),
            mock.patch.multiple(client.offload_plan, _host_ram_guard_enabled=lambda: False),
            mock.patch.multiple(client.vram_budget, install_hard_vram_cap=mock.DEFAULT),
            mock.patch.multiple(client.accel, _clear_accel_cache=mock.DEFAULT),
        ):
            primary = types.SimpleNamespace(main_device=types.SimpleNamespace(type="cuda", index=0))
            client.multigpu._MultiGpuMicrobatchRunner(
                primary, None, [0, 1], "CUDA", 2, 2048, None, None, False, _Events()
            )
        self.assertEqual([i for i, _ in seen], [1])
        self.assertAlmostEqual(seen[0][1], 11 - self.margin, places=2)


class SidebarReadings(unittest.TestCase):
    OUT = "GPU-aaaa, 20000, 24576, 71\nGPU-bbbb, 9000, 12288, 64\n"

    def _reading(self, *args):
        uuids = {0: "bbbb", 1: "aaaa"}  # nvidia-smi lists the cards in another order than CUDA
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            _torch(get_device_properties=lambda i: types.SimpleNamespace(uuid=uuids[i])),
            mock.patch.object(
                client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=self.OUT)
            ) as run,
        ):
            return client.dash_glue._gpu_live_reading(*args), run.call_count

    def test_every_training_gpu_gets_its_own_reading_from_one_query(self):
        got, queries = self._reading("cuda", 0, [0, 1])
        self.assertEqual(queries, 1)
        self.assertEqual([(g["idx"], g["total_gb"], g["temp_c"]) for g in got["gpus"]], [(0, 12.0, 64), (1, 24.0, 71)])
        self.assertEqual((got["precision"], got["total_gb"], got["temp_c"]), ("bf16", 12.0, 64))

    def test_one_gpu_reads_as_before(self):
        for args in (("cuda", 1), ("cuda", 1, [1])):
            got, _ = self._reading(*args)
            self.assertEqual(got, {"precision": "bf16", "used_gb": 19.5, "total_gb": 24.0, "temp_c": 71})

    def test_rocm_every_gpu_gets_memory_and_temperature(self):
        out = (
            "GPU[0]          : Management temperature (Sensor edge): 64.0°C\n"
            "GPU[1]          : Management temperature (Sensor edge): 71.0°C\n"
        )
        sizes = {0: (3 * GB, 12 * GB), 1: (5 * GB, 24 * GB)}  # (free, total) per card
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/rocm-smi"),
            _torch(mem_get_info=lambda i: sizes[i]),
            mock.patch.object(
                client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)
            ) as run,
        ):
            got = client.dash_glue._gpu_live_reading("rocm", 0, [0, 1])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(
            [(g["idx"], g["used_gb"], g["total_gb"], g["temp_c"]) for g in got["gpus"]],
            [(0, 9.0, 12.0, 64), (1, 19.0, 24.0, 71)],
        )
        self.assertEqual((got["precision"], got["used_gb"], got["total_gb"], got["temp_c"]), ("bf16", 9.0, 12.0, 64))

    def test_rocm_idle_window_gives_every_gpu_its_temperature_only(self):
        out = (
            "GPU[0]          : Management temperature (Sensor edge): 64.0°C\n"
            "GPU[1]          : Management temperature (Sensor edge): 71.0°C\n"
        )
        sizes = {0: (3 * GB, 12 * GB), 1: (5 * GB, 24 * GB)}  # (free, total) per card
        calls = []
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/rocm-smi"),
            _torch(initialized=False, mem_get_info=lambda i: calls.append(i) or sizes[i]),
            mock.patch.object(
                client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)
            ) as run,
        ):
            got = client.dash_glue._gpu_live_reading("rocm", 0, [0, 1])
        self.assertEqual(calls, [])
        self.assertEqual([(g["idx"], g.get("temp_c")) for g in got["gpus"]], [(0, 64), (1, 71)])
        self.assertNotIn("used_gb", got)
        self.assertNotIn("total_gb", got)
        self.assertEqual(got["precision"], "bf16")
        self.assertEqual(run.call_count, 1)

    def test_xpu_every_gpu_gets_memory_and_temperature(self):
        sizes = {0: (3 * GB, 12 * GB), 1: (5 * GB, 24 * GB)}  # (free, total) per card
        temps = {0: 64, 1: 71}
        fake = types.SimpleNamespace(
            xpu=types.SimpleNamespace(is_initialized=lambda: True, mem_get_info=lambda i: sizes[i])
        )
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", side_effect=lambda i: temps[i]),
        ):
            got = client.dash_glue._gpu_live_reading("xpu", 0, [0, 1])
        self.assertEqual(
            [(g["idx"], g["used_gb"], g["total_gb"], g["temp_c"]) for g in got["gpus"]],
            [(0, 9.0, 12.0, 64), (1, 19.0, 24.0, 71)],
        )
        self.assertEqual((got["precision"], got["used_gb"], got["total_gb"], got["temp_c"]), ("bf16", 9.0, 12.0, 64))

    def test_xpu_idle_window_gives_every_gpu_its_temperature_only(self):
        sizes = {0: (3 * GB, 12 * GB), 1: (5 * GB, 24 * GB)}  # (free, total) per card
        temps = {0: 64, 1: 71}
        calls = []
        fake = types.SimpleNamespace(
            xpu=types.SimpleNamespace(is_initialized=lambda: False, mem_get_info=lambda i: calls.append(i) or sizes[i])
        )
        with (
            mock.patch.object(client.client_headers, "_LAST_AUTOCAST", "bf16"),
            mock.patch.object(client.dash_glue, "torch", fake),
            mock.patch.object(client.dash_glue, "_xpu_temp_c", side_effect=lambda i: temps[i]),
        ):
            got = client.dash_glue._gpu_live_reading("xpu", 0, [0, 1])
        self.assertEqual(calls, [])
        self.assertEqual([(g["idx"], g.get("temp_c")) for g in got["gpus"]], [(0, 64), (1, 71)])
        self.assertNotIn("used_gb", got)
        self.assertNotIn("total_gb", got)
        self.assertEqual(got["precision"], "bf16")

    def test_the_window_asks_for_the_ticked_gpus(self):
        sent = []

        def emit(ev, data):
            sent.append((ev, data))
            raise SystemExit  # one pass of the loop is enough

        with (
            mock.patch.object(client.hwprobe, "_BACKEND_CACHE", {"gpus": CARDS}),
            mock.patch.object(client.gpu_pin, "_load_saved_gpus", return_value=[0, 1]),
            mock.patch.object(client.dash_glue, "_gpu_live_reading", side_effect=lambda *args: {"asked": args}),
        ):
            with mock.patch.object(client.dash_glue.threading, "Thread") as thread:
                client.dash_glue._gpu_live_start(types.SimpleNamespace(selected_backend="cuda", emit=emit))
            with self.assertRaises(SystemExit):
                thread.call_args.kwargs["target"]()
        self.assertEqual(sent, [("gpu_live", {"asked": ("cuda", 0, [0, 1])})])


if __name__ == "__main__":
    unittest.main()
