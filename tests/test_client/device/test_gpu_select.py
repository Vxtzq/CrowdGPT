"""--gpu N / CROWDGPT_GPU: one headless process per GPU from one install.

Each test imports a fresh copy of client.py from a temporary install folder (one import = one process start, so two
imports from the same folder are a restart). CUDA device enumeration is stubbed: no GPU, no network.

    PYTHONPATH=tests python -m unittest test_gpu_select -v
"""

import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.client_files import copy_client, private_package

BASE_ID = "0123456789abcdef"
UUID_A = "6a7c1b3e-5f21-4c8e-9d0a-1b2c3d4e5f60"
UUID_B = "f0e1d2c3-b4a5-4697-8879-6a5b4c3d2e1f"
_SEQ = itertools.count()


class _NeverClosedBytesIO(io.BytesIO):
    def close(self):
        pass


def _gpu(name, uuid):
    return types.SimpleNamespace(name=name, uuid=uuid, total_memory=24 * 1024**3)


TWO_GPUS = [_gpu("Fake RTX 4090 A", UUID_A), _gpu("Fake RTX 4090 B", UUID_B)]


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CROWDGPT_")}


def _new_home(base_id=BASE_ID):
    # The -client suffix lets coverage find this copy of client.py: see [tool.coverage] in pyproject.toml.
    home = Path(tempfile.mkdtemp(prefix="crowdgpt-gpu-", suffix="-client"))
    if base_id:
        (home / "checkpoints").mkdir()
        (home / "checkpoints" / "device_id.json").write_text(json.dumps({"id": base_id, "created": 1700000000.0}))
    return home


def _load(home):
    """Import client.py as a process started from `home` would: its checkpoints/ is home/checkpoints."""
    copy_client(home)
    saved_stdio, saved_cwd, saved_env = (sys.stdout, sys.stderr), os.getcwd(), dict(os.environ)
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    spec = importlib.util.spec_from_file_location(f"crowdgpt_client_gpu_{next(_SEQ)}", home / "client.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        # client.py rewraps sys.stdout/stderr at import; hand it throwaway streams and restore the real ones.
        sys.stdout, sys.stderr = (io.TextIOWrapper(_NeverClosedBytesIO(), encoding="utf-8") for _ in range(2))
        os.chdir(home)
        sys.modules[spec.name] = mod  # client.py finds itself there to forward `client.X = ...`
        with private_package():
            spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
        os.chdir(saved_cwd)
        sys.stdout, sys.stderr = saved_stdio
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        os.environ.clear()
        os.environ.update(saved_env)
    return mod


@contextlib.contextmanager
def _fake_cuda(gpus):
    """torch.cuda reports `gpus`, as an NVIDIA build of torch would; yields the set_device mock.

    The fake cards are NVIDIA ones, so `torch.version.hip` is cleared too: on a machine whose
    torch is the ROCm build the client would otherwise, correctly, call the backend ROCM.
    """
    cuda = torch.cuda
    with (
        mock.patch.object(torch.version, "hip", None, create=True),
        mock.patch.object(cuda, "is_available", return_value=True),
        mock.patch.object(cuda, "device_count", return_value=len(gpus)),
        mock.patch.object(cuda, "get_device_properties", side_effect=lambda i: gpus[int(i)]),
        mock.patch.object(cuda, "get_device_name", side_effect=lambda i: gpus[int(i)].name),
        mock.patch.object(cuda, "set_device") as set_device,
    ):
        yield set_device


def _parse(mod, *argv, env=None):
    with (
        mock.patch.object(sys, "argv", ["client.py", *argv]),
        mock.patch.dict(os.environ, {**_clean_env(), **(env or {})}, clear=True),
    ):
        return mod.arguments.parse_args()


def _start_worker(home, gpu, gpus=TWO_GPUS):
    """A process start with `--headless --gpu N`: import, parse, pin (what __main__ does), then pick the device."""
    mod = _load(home)
    args = _parse(mod, "--headless", "--gpu", str(gpu))
    with _fake_cuda(gpus) as set_device:
        mod.gpu_pin._pin_gpu(args.gpu, args.backend)
        device, backend = mod.hardware.detect_training_backend(args.backend)
    return mod, device, backend, set_device


class GpuFlag(unittest.TestCase):
    def setUp(self):
        self.home = _new_home()
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def test_gpu_1_selects_device_index_1(self):
        mod, device, backend, set_device = _start_worker(self.home, 1)
        self.assertEqual((str(device), backend), ("cuda:1", "CUDA"))
        set_device.assert_called_with(1)
        self.assertEqual(mod.gpu_pin._load_saved_gpu_idx(), 1)

    def test_gpu_beats_the_windows_saved_choice(self):
        (self.home / "checkpoints" / "selected_gpu.json").write_text(json.dumps({"index": 0}))
        mod, device, _backend, _sd = _start_worker(self.home, 1)
        self.assertEqual(str(device), "cuda:1")
        self.assertEqual(json.loads((self.home / "checkpoints" / "selected_gpu.json").read_text()), {"index": 0})

    def test_env_sets_the_flag_and_the_flag_wins(self):
        mod = _load(self.home)
        self.assertEqual(_parse(mod, "--headless", env={"CROWDGPT_GPU": "1"}).gpu, 1)
        self.assertEqual(_parse(mod, "--headless", "--gpu", "0", env={"CROWDGPT_GPU": "1"}).gpu, 0)
        self.assertIsNone(_parse(mod, "--headless").gpu)

    def test_out_of_range_index_names_the_available_devices(self):
        mod = _load(self.home)
        with _fake_cuda(TWO_GPUS), self.assertRaises(RuntimeError) as cm:
            mod.gpu_pin._pin_gpu(2)
        msg = str(cm.exception)
        self.assertIn("there is no GPU 2", msg)
        self.assertIn("0 = Fake RTX 4090 A, 1 = Fake RTX 4090 B", msg)
        self.assertEqual(
            (mod.device_id.DEVICE_ID, mod.storage._GPU_PIN, mod.storage._state_dir()),
            (BASE_ID, None, mod.storage.CHECKPOINT_DIR),
        )

    def test_out_of_range_index_exits_2_from_the_command_line(self):
        # The real entry point on this machine: no stub, so torch sees no GPU at all.
        copy_client(self.home)
        r = subprocess.run(
            [sys.executable, str(self.home / "client.py"), "--headless", "--gpu", "64"],
            cwd=self.home,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        self.assertEqual(r.returncode, 2, r.stderr[-2000:])
        self.assertIn("--gpu 64: there is no GPU 64. Available:", r.stderr)

    def test_flag_misuse_is_a_usage_error(self):
        mod = _load(self.home)
        for argv in (("--gpu", "1"), ("--headless", "--gpu", "-1"), ("--headless", "--gpu", "1", "--backend", "cpu")):
            with (
                self.subTest(argv=argv),
                self.assertRaises(SystemExit) as cm,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                _parse(mod, *argv)
            self.assertEqual(cm.exception.code, 2)

    def test_web_workers_get_their_own_port(self):
        mod = _load(self.home)
        self.assertEqual(_parse(mod, "--web", "--gpu", "1").web_port, 8766)
        self.assertEqual(_parse(mod, "--web", "--gpu", "1", "--web-port", "9000").web_port, 9000)
        self.assertIsNone(_parse(mod, "--web", "--gpu", "1", env={"CROWDGPT_WEB_PORT": "9100"}).web_port)
        self.assertIsNone(_parse(mod, "--web").web_port)


class Identity(unittest.TestCase):
    def setUp(self):
        self.home = _new_home()
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def test_without_the_flag_the_device_id_is_the_base_id_byte_for_byte(self):
        # Also passes on a client without --gpu: this is the behaviour the flag must leave alone.
        before = (self.home / "checkpoints" / "device_id.json").read_bytes()
        mod = _load(self.home)
        self.assertIsNone(getattr(_parse(mod, "--headless"), "gpu", None))
        self.assertEqual(mod.device_id.DEVICE_ID, BASE_ID)
        self.assertEqual(mod.device_id.DEVICE_ID.encode(), json.loads(before)["id"].encode())
        self.assertEqual((self.home / "checkpoints" / "device_id.json").read_bytes(), before)
        ck = mod.storage.CHECKPOINT_DIR
        self.assertEqual(mod.unit_checkpoint.UnitCheckpoint("task-1", 0).path, ck / "unit_resume" / "task-1.pt")
        self.assertEqual(sorted(p.name for p in ck.iterdir()), ["device_id.json"])  # no per-GPU folder

    def test_without_the_flag_nothing_moves(self):
        mod = _load(self.home)
        self.assertEqual(
            (mod.storage._GPU_PIN, mod.storage._state_dir(), mod.storage._PART_SUFFIX),
            (None, mod.storage.CHECKPOINT_DIR, ".part"),
        )

    def test_fresh_install_without_the_flag_keeps_one_id_across_restarts(self):
        home = _new_home(base_id=None)
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        first = _load(home).device_id.DEVICE_ID
        self.assertRegex(first, r"^[0-9a-f]{16}$")
        self.assertEqual(_load(home).device_id.DEVICE_ID, first)

    def test_two_gpus_get_distinct_ids_that_survive_restarts(self):
        m0, *_ = _start_worker(self.home, 0)
        m1, *_ = _start_worker(self.home, 1)
        id0, id1 = m0.device_id.DEVICE_ID, m1.device_id.DEVICE_ID
        self.assertNotEqual(id0, id1)
        for dev_id, uuid in ((id0, UUID_A), (id1, UUID_B)):
            self.assertNotEqual(dev_id, BASE_ID)
            # Format pinned on purpose: changing it changes every multi-GPU volunteer's coordinator identity.
            want = BASE_ID + "-" + hashlib.sha256(f"{BASE_ID}|uuid:{uuid.replace('-', '')}".encode()).hexdigest()[:8]
            self.assertEqual(dev_id, want)
            self.assertRegex(dev_id, r"^[A-Za-z0-9_-]{1,32}$")  # survives the server's _sanitize_device_id
        # Restart both (fresh imports from the same install): same ids.
        self.assertEqual(_start_worker(self.home, 1)[0].device_id.DEVICE_ID, id1)
        self.assertEqual(_start_worker(self.home, 0)[0].device_id.DEVICE_ID, id0)
        # A process without --gpu is still the install itself.
        self.assertEqual(_load(self.home).device_id.DEVICE_ID, BASE_ID)

    def test_the_id_follows_the_card_not_its_slot(self):
        id_b = _start_worker(self.home, 1)[0].device_id.DEVICE_ID
        swapped = list(reversed(TWO_GPUS))  # card B now enumerates first
        self.assertEqual(_start_worker(self.home, 0, swapped)[0].device_id.DEVICE_ID, id_b)

    def test_blank_or_shared_uuids_fall_back_to_the_index(self):
        for uuids in (("", ""), ("00000000-0000-0000-0000-000000000000",) * 2, (UUID_A, UUID_A)):
            gpus = [_gpu("A", uuids[0]), _gpu("B", uuids[1])]
            with self.subTest(uuids=uuids):
                i0 = _start_worker(self.home, 0, gpus)[0].device_id.DEVICE_ID
                i1 = _start_worker(self.home, 1, gpus)[0].device_id.DEVICE_ID
                self.assertNotEqual(i0, i1)
                self.assertEqual(i1, BASE_ID + "-" + hashlib.sha256(f"{BASE_ID}|index:1".encode()).hexdigest()[:8])

    def test_a_long_base_id_keeps_the_suffix_within_32_characters(self):
        mod = _load(self.home)
        a, b = mod.gpu_pin._gpu_worker_id("x" * 32, "index:0"), mod.gpu_pin._gpu_worker_id("x" * 32, "index:1")
        self.assertEqual((len(a), len(b)), (32, 32))
        self.assertNotEqual(a, b)


class PerProcessFiles(unittest.TestCase):
    def setUp(self):
        self.home = _new_home()
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def test_state_paths_differ_per_gpu_and_are_stable(self):
        m0, *_ = _start_worker(self.home, 0)
        m1, *_ = _start_worker(self.home, 1)
        ck = m0.storage.CHECKPOINT_DIR
        self.assertNotEqual(m0.storage._state_dir(), m1.storage._state_dir())
        self.assertNotIn(ck, (m0.storage._state_dir(), m1.storage._state_dir()))
        for m in (m0, m1):
            self.assertEqual(m.storage._state_dir().parent, ck)
            self.assertTrue(m.storage._state_dir().is_dir())
            self.assertEqual(m.storage._state_dir().name, "gpu-" + m.device_id.DEVICE_ID.rsplit("-", 1)[1])
            self.assertEqual(m.storage._PART_SUFFIX, f".{m.storage._state_dir().name}.part")
        self.assertNotEqual(
            m0.unit_checkpoint.UnitCheckpoint("t", 1).path, m1.unit_checkpoint.UnitCheckpoint("t", 1).path
        )
        self.assertNotEqual(m0.storage._PART_SUFFIX, m1.storage._PART_SUFFIX)
        self.assertEqual(_start_worker(self.home, 1)[0].storage._state_dir(), m1.storage._state_dir())

    def test_delta_prune_only_touches_this_processs_folder(self):
        m0, *_ = _start_worker(self.home, 0)
        m1, *_ = _start_worker(self.home, 1)
        old = time.time() - 2 * 3600
        files = {}
        for owner, d in (
            ("root", m0.storage.CHECKPOINT_DIR),
            ("gpu0", m0.storage._state_dir()),
            ("gpu1", m1.storage._state_dir()),
        ):
            f = d / "delta-abc.gz"
            f.write_bytes(b"x")
            os.utime(f, (old, old))
            files[owner] = f
        m1.hf_cache.prune_hf_cache()
        self.assertEqual({k: f.exists() for k, f in files.items()}, {"root": True, "gpu0": True, "gpu1": False})
        plain = _load(self.home)  # a process without --gpu prunes only the shared folder's deltas
        plain.hf_cache.prune_hf_cache()
        self.assertEqual({k: f.exists() for k, f in files.items()}, {"root": False, "gpu0": True, "gpu1": False})

    def _fetch_cached_weights(self, mod):
        """fetch_weights_from_hf on a cache hit: no download, then its leftover-.part cleanup runs."""
        blobs = mod.storage.CHECKPOINT_DIR / "hf_weights" / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        (blobs / "model__cid1__16.safetensors").write_bytes(b"\0" * 16)
        md = {
            "weights": {
                "source": "huggingface",
                "revision": "r1",
                "files": {"model": {"url": "https://huggingface.co/x/resolve/r1/m", "size": 16}},
            }
        }
        with (
            mock.patch.object(mod.weights, "_hf_head_identity", return_value=("cid1", 16)),
            mock.patch.object(mod.config, "ENGRAM_ACTIVE", False),
            mock.patch.object(mod.weights, "_load_safetensors_flat", return_value="weights"),
        ):
            self.assertEqual(
                mod.weights.fetch_weights_from_hf(md, threading.Event(), lambda *a: None), ("weights", None)
            )
        return blobs

    def test_weight_downloads_never_share_or_delete_another_workers_part_file(self):
        m0, *_ = _start_worker(self.home, 0)
        m1, *_ = _start_worker(self.home, 1)
        dest = m0.storage.CHECKPOINT_DIR / "hf_weights" / "blobs" / "model__cid2__99.safetensors"
        parts = {
            "plain": dest.with_name(dest.name + ".part"),
            "gpu0": dest.with_name(dest.name + m0.storage._PART_SUFFIX),
            "gpu1": dest.with_name(dest.name + m1.storage._PART_SUFFIX),
        }
        self.assertEqual(len(set(parts.values())), 3)
        blobs = self._fetch_cached_weights(m1)
        for p in parts.values():
            p.write_bytes(b"partial")
        self._fetch_cached_weights(m1)  # worker 1 cleans only its own leftover
        self.assertEqual({k: p.exists() for k, p in parts.items()}, {"plain": True, "gpu0": True, "gpu1": False})
        self._fetch_cached_weights(_load(self.home))  # no --gpu: its own .part only, never a worker's
        self.assertEqual({k: p.exists() for k, p in parts.items()}, {"plain": False, "gpu0": True, "gpu1": False})
        self.assertTrue((blobs / "model__cid1__16.safetensors").exists())

    def test_download_writes_this_workers_part_file(self):
        m1, *_ = _start_worker(self.home, 1)
        dest = m1.storage.CHECKPOINT_DIR / "hf_weights" / "blobs" / "model__cid3__4.safetensors"
        seen = []
        real_open = open

        def spy_open(path, *a, **kw):
            seen.append(Path(path).name)
            return real_open(path, *a, **kw)

        resp = mock.MagicMock(status_code=200, headers={"content-length": "4"})
        resp.iter_content.return_value = [b"abcd"]
        with mock.patch.object(m1.requests, "get", return_value=resp), mock.patch("builtins.open", spy_open):
            m1.download._download_file_with_progress(
                "https://hf.invalid/m", dest, lambda *a: None, threading.Event(), expected_size=4
            )
        self.assertEqual(dest.read_bytes(), b"abcd")
        self.assertIn(dest.name + m1.storage._PART_SUFFIX, seen)


class WebWorker(unittest.TestCase):
    def setUp(self):
        self.home = _new_home()
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def test_pinned_web_worker_keeps_its_gpu_and_the_windows_saved_choices(self):
        ck = self.home / "checkpoints"
        (ck / "selected_backend.json").write_text(json.dumps({"backend": "cpu"}))
        (ck / "selected_gpu.json").write_text(json.dumps({"index": 0}))
        mod, *_ = _start_worker(self.home, 1)
        api = mod.jsapi.Api()
        api.emit = mock.MagicMock()
        self.assertEqual(api.selected_backend, "cpu")  # what the window saved
        mod.web_runner._apply_cli_settings(api, _parse(mod, "--web", "--gpu", "1"))
        self.assertEqual(api.selected_backend, "auto")  # a --gpu worker trains on its GPU, not the saved CPU choice
        with mock.patch.object(mod.hwprobe, "probe_backends_async"):  # no hardware-probe child process
            api.set_gpu(0)
        self.assertEqual(json.loads((ck / "selected_gpu.json").read_text()), {"index": 0})
        self.assertEqual(mod.gpu_pin._load_saved_gpu_idx(), 1)


if __name__ == "__main__":
    unittest.main()
