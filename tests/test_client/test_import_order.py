"""Regression tests verifying that client and installer modules are order-independent on import.

Module imports must not rely on fragile import-order side effects (such as loading pywebview
before torch via import order, creating checkpoints/ on disk, migrating CWD files, generating
device_id.json, mutating WebKit env vars, registering atexit hooks, or rewrapping stdio/logging).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from support.client_files import REPO, copy_client, module_source


def _write_fake_packages(stub_dir: Path, log_path: Path):
    """Write minimal recording stubs for torch, webview, and requests into stub_dir."""
    stub_dir.mkdir(parents=True, exist_ok=True)
    helper = (
        "import json, os\n"
        f"LOG = {str(log_path)!r}\n"
        "def record(name):\n"
        "    entry = {\n"
        "        'event': name,\n"
        "        'webkit_comp': os.environ.get('WEBKIT_DISABLE_COMPOSITING_MODE'),\n"
        "        'webkit_dmabuf': os.environ.get('WEBKIT_DISABLE_DMABUF_RENDERER'),\n"
        "    }\n"
        "    with open(LOG, 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps(entry) + '\\n')\n"
    )
    (stub_dir / "_rec.py").write_text(helper, encoding="utf-8")

    # Minimal numpy stub (the minimal pytest env has no numpy wheel)
    (stub_dir / "numpy.py").write_text(
        "class ndarray: pass\n"
        "class floating: pass\n"
        "class integer: pass\n"
        "class bool_: pass\n",
        encoding="utf-8",
    )

    # Minimal webview stub
    (stub_dir / "webview.py").write_text(
        "import _rec\n"
        "_rec.record('webview')\n"
        "windows = []\n"
        "screens = []\n"
        "def create_window(*a, **kw): return None\n"
        "def start(*a, **kw): return None\n",
        encoding="utf-8",
    )

    # Minimal requests stub (for isolated client.py subprocess loads without network deps)
    req_pkg = stub_dir / "requests"
    req_pkg.mkdir(exist_ok=True)
    (req_pkg / "__init__.py").write_text(
        "from . import exceptions\n"
        "class Session:\n"
        "    def __init__(self): self.headers = {}\n"
        "def get(*a, **kw): raise OSError('no network in test')\n"
        "def post(*a, **kw): raise OSError('no network in test')\n"
        "def head(*a, **kw): raise OSError('no network in test')\n",
        encoding="utf-8",
    )
    (req_pkg / "exceptions.py").write_text(
        "class RequestException(Exception): pass\n"
        "class ChunkedEncodingError(RequestException): pass\n"
        "class SSLError(RequestException): pass\n",
        encoding="utf-8",
    )

    # Minimal torch package stub (delegates to crowdgpt.client.core.torch_stub shape)
    torch_pkg = stub_dir / "torch"
    torch_pkg.mkdir(exist_ok=True)
    (torch_pkg / "__init__.py").write_text(
        "import types, _rec\n"
        "_rec.record('torch')\n"
        "__version__ = '2.6.0+test'\n"
        "class Tensor: pass\n"
        "class dtype: pass\n"
        "class device:\n"
        "    def __init__(self, *a, **kw): self.type = 'cpu'; self.index = None\n"
        "class _NoGrad:\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *a): return False\n"
        "    def __call__(self, fn=None): return fn if fn is not None else self\n"
        "float32 = dtype(); bfloat16 = dtype(); float16 = dtype(); int64 = dtype(); long = dtype()\n"
        "no_grad = _NoGrad()\n"
        "version = types.SimpleNamespace(hip=None, cuda=None)\n"
        "cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0, "
        "current_device=lambda: 0, is_initialized=lambda: False, empty_cache=lambda: None, "
        "synchronize=lambda *a, **k: None, mem_get_info=lambda *a, **k: (0, 0), "
        "memory_reserved=lambda *a, **k: 0)\n"
        "backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))\n"
        "xpu = types.SimpleNamespace(is_available=lambda: False, is_initialized=lambda: False, "
        "mem_get_info=lambda *a, **k: (0, 0))\n"
        "mps = types.SimpleNamespace()\n"
        "library = types.SimpleNamespace()\n"
        "ops = types.SimpleNamespace()\n"
        "from . import nn, utils, autograd, compiler, _dynamo\n",
        encoding="utf-8",
    )
    (torch_pkg / "nn").mkdir(exist_ok=True)
    (torch_pkg / "nn" / "__init__.py").write_text(
        "class Module: pass\n"
        "class Parameter: pass\n"
        "from . import functional\n",
        encoding="utf-8",
    )
    (torch_pkg / "nn" / "functional.py").write_text("", encoding="utf-8")
    (torch_pkg / "utils").mkdir(exist_ok=True)
    (torch_pkg / "utils" / "__init__.py").write_text("from . import checkpoint\n", encoding="utf-8")
    (torch_pkg / "utils" / "checkpoint.py").write_text("def checkpoint(*a, **k): raise RuntimeError('stub')\n", encoding="utf-8")
    (torch_pkg / "autograd.py").write_text("class Function: pass\n", encoding="utf-8")
    (torch_pkg / "compiler.py").write_text("def is_compiling(): return False\n", encoding="utf-8")
    (torch_pkg / "_dynamo.py").write_text(
        "def disable(fn=None, *a, **k):\n"
        "    if fn is not None and callable(fn) and not a and not k: return fn\n"
        "    return lambda f: f\n",
        encoding="utf-8",
    )


def _run_py(code: str, *, cwd: Path, pythonpath: list[Path], extra_env: dict | None = None):
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("WEBKIT_DISABLE_COMPOSITING_MODE", "WEBKIT_DISABLE_DMABUF_RENDERER", "CROWDGPT_WEBKIT_GPU")
    }
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in pythonpath)
    if extra_env:
        env.update(extra_env)
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return r


def _read_events(log_path: Path):
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


class GuiAndWebviewOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-import-order-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stub_dir = self.tmp / "stubs"
        self.log_path = self.tmp / "events.jsonl"
        _write_fake_packages(self.stub_dir, self.log_path)

    def test_gui_and_app_modules_import_cleanly_in_any_order_without_side_effects(self):
        orders = [
            ["dash_glue", "hw_warmup", "update_policy", "webviewlib", "gui"],
            ["webviewlib", "gui", "dash_glue", "hw_warmup", "update_policy"],
            ["gui"],
            ["webviewlib", "update_policy", "hw_warmup", "gui", "dash_glue"],
        ]
        for order in orders:
            with self.subTest(order=order):
                self.log_path.unlink(missing_ok=True)
                code = (
                    "import importlib, json, logging, os, sys\n"
                    f"order = {order!r}\n"
                    "handlers_before = list(logging.getLogger().handlers)\n"
                    "pywv_level_before = logging.getLogger('pywebview').level\n"
                    "for name in order:\n"
                    "    importlib.import_module('crowdgpt.client.app.' + name)\n"
                    "from crowdgpt.client.app import webviewlib\n"
                    "out = {\n"
                    "    'webview_in_sys': 'webview' in sys.modules,\n"
                    "    'webview_ok': webviewlib._WEBVIEW_OK,\n"
                    "    'webview_loaded': webviewlib._LOADED,\n"
                    "    'webkit_comp': os.environ.get('WEBKIT_DISABLE_COMPOSITING_MODE'),\n"
                    "    'webkit_dmabuf': os.environ.get('WEBKIT_DISABLE_DMABUF_RENDERER'),\n"
                    "    'root_handlers_changed': list(logging.getLogger().handlers) != handlers_before,\n"
                    "    'pywv_level_changed': logging.getLogger('pywebview').level != pywv_level_before,\n"
                    "}\n"
                    "ok1 = webviewlib.ensure_loaded()\n"
                    "ok2 = webviewlib.ensure_loaded()\n"
                    "out['loaded_ok'] = [ok1, ok2]\n"
                    "out['after_webview_in_sys'] = 'webview' in sys.modules\n"
                    "out['after_pywv_level'] = logging.getLogger('pywebview').level\n"
                    "out['after_webkit_comp'] = os.environ.get('WEBKIT_DISABLE_COMPOSITING_MODE')\n"
                    "out['after_webkit_dmabuf'] = os.environ.get('WEBKIT_DISABLE_DMABUF_RENDERER')\n"
                    "print(json.dumps(out))\n"
                )
                r = _run_py(code, cwd=self.tmp, pythonpath=[self.stub_dir, REPO])
                self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}")
                data = json.loads(r.stdout.strip().splitlines()[-1])
                self.assertFalse(data["webview_in_sys"])
                self.assertFalse(data["webview_ok"])
                self.assertFalse(data["webview_loaded"])
                self.assertIsNone(data["webkit_comp"])
                self.assertIsNone(data["webkit_dmabuf"])
                self.assertFalse(data["root_handlers_changed"])
                self.assertFalse(data["pywv_level_changed"])

                # After explicit ensure_loaded(), webview loads once and silences its logger
                self.assertEqual(data["loaded_ok"], [True, True])
                self.assertTrue(data["after_webview_in_sys"])
                self.assertEqual(data["after_pywv_level"], 50)  # logging.CRITICAL
                events = _read_events(self.log_path)
                webview_events = [e for e in events if e["event"] == "webview"]
                self.assertEqual(len(webview_events), 1)
                if sys.platform.startswith("linux"):
                    self.assertEqual(webview_events[0]["webkit_comp"], "1")
                    self.assertEqual(webview_events[0]["webkit_dmabuf"], "1")

    def test_webkit_gpu_opt_in_is_respected_by_ensure_loaded(self):
        code = (
            "import json, os\n"
            "from crowdgpt.client.app import webviewlib\n"
            "webviewlib.ensure_loaded()\n"
            "print(json.dumps({\n"
            "    'comp': os.environ.get('WEBKIT_DISABLE_COMPOSITING_MODE'),\n"
            "    'dmabuf': os.environ.get('WEBKIT_DISABLE_DMABUF_RENDERER'),\n"
            "}))\n"
        )
        r = _run_py(code, cwd=self.tmp, pythonpath=[self.stub_dir, REPO], extra_env={"CROWDGPT_WEBKIT_GPU": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertIsNone(data["comp"])
        self.assertIsNone(data["dmabuf"])


class CoreStateSideEffectsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-core-import-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_storage_migration_device_id_icons_have_no_import_time_side_effects(self):
        orders = [
            ["crowdgpt.client.core.device_id", "crowdgpt.client.core.migration", "crowdgpt.client.core.storage", "crowdgpt.client.app.icons"],
            ["crowdgpt.client.core.storage", "crowdgpt.client.core.migration", "crowdgpt.client.core.device_id", "crowdgpt.client.app.icons"],
        ]
        for idx, order in enumerate(orders):
            with self.subTest(order=order):
                case_dir = self.tmp / f"case_{idx}"
                install_dir = case_dir / "install"
                cwd_dir = case_dir / "cwd"
                install_dir.mkdir(parents=True)
                (cwd_dir / "checkpoints").mkdir(parents=True)
                (cwd_dir / "checkpoints" / "auth_token.json").write_text('{"token":"legacy"}', encoding="utf-8")

                code = (
                    "import importlib, json\n"
                    "from pathlib import Path\n"
                    "from crowdgpt.client.core import launcher\n"
                    f"install_dir = Path({str(install_dir)!r})\n"
                    "launcher.bind({'CLIENT_FILE': install_dir / 'client.py', '_DOCTOR_ONLY': False})\n"
                    f"for name in {order!r}:\n"
                    "    importlib.import_module(name)\n"
                    "from crowdgpt.client.core import device_id, migration, storage\n"
                    "from crowdgpt.client.app import icons\n"
                    "before = {\n"
                    "    'ckpt_exists': (install_dir / 'checkpoints').exists(),\n"
                    "    'device_id': device_id.DEVICE_ID,\n"
                    "    'legacy_present': (Path.cwd() / 'checkpoints' / 'auth_token.json').exists(),\n"
                    "    'icons_atexit': icons._cleanup_registered,\n"
                    "}\n"
                    "# Explicit init works even if init_device_id runs before migrate_if_needed\n"
                    "d1 = device_id.init_device_id()\n"
                    "d2 = device_id.init_device_id()\n"
                    "migration.migrate_if_needed()\n"
                    "after = {\n"
                    "    'ckpt_exists': (install_dir / 'checkpoints').exists(),\n"
                    "    'device_id_same': d1 == d2 and bool(d1),\n"
                    "    'device_id_file': (install_dir / 'checkpoints' / 'device_id.json').is_file(),\n"
                    "    'migrated_token': (install_dir / 'checkpoints' / 'auth_token.json').is_file(),\n"
                    "    'legacy_gone': not (Path.cwd() / 'checkpoints' / 'auth_token.json').exists(),\n"
                    "}\n"
                    "print(json.dumps({'before': before, 'after': after}))\n"
                )
                r = _run_py(code, cwd=cwd_dir, pythonpath=[REPO])
                self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}")
                res = json.loads(r.stdout.strip().splitlines()[-1])
                self.assertEqual(res["before"], {
                    "ckpt_exists": False,
                    "device_id": None,
                    "legacy_present": True,
                    "icons_atexit": False,
                })
                self.assertEqual(res["after"], {
                    "ckpt_exists": True,
                    "device_id_same": True,
                    "device_id_file": True,
                    "migrated_token": True,
                    "legacy_gone": True,
                })


class ClientEntrypointOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-entry-order-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.install = self.tmp / "install"
        self.install.mkdir()
        copy_client(self.install)
        self.stub_dir = self.tmp / "stubs"
        self.log_path = self.tmp / "events.jsonl"
        _write_fake_packages(self.stub_dir, self.log_path)

    def test_import_client_as_module_leaves_stdio_logging_and_webview_untouched(self):
        code = (
            "import json, logging, os, sys\n"
            "orig_out, orig_err = sys.stdout, sys.stderr\n"
            "orig_handlers = list(logging.getLogger().handlers)\n"
            "import client\n"
            "print(json.dumps({\n"
            "    'stdout_same': sys.stdout is orig_out,\n"
            "    'stderr_same': sys.stderr is orig_err,\n"
            "    'handlers_same': list(logging.getLogger().handlers) == orig_handlers,\n"
            "    'webview_in_sys': 'webview' in sys.modules,\n"
            "    'webkit_comp': os.environ.get('WEBKIT_DISABLE_COMPOSITING_MODE'),\n"
            "    'device_id_set': bool(client.device_id.DEVICE_ID),\n"
            "}))\n"
        )
        r = _run_py(code, cwd=self.install, pythonpath=[self.stub_dir, self.install])
        self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}")
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(data["stdout_same"])
        self.assertTrue(data["stderr_same"])
        self.assertTrue(data["handlers_same"])
        self.assertFalse(data["webview_in_sys"])
        self.assertIsNone(data["webkit_comp"])
        self.assertTrue(data["device_id_set"])
        self.assertEqual([e["event"] for e in _read_events(self.log_path)], ["torch"])

    def test_headless_and_doctor_cli_runs_do_not_load_webview(self):
        for argv in (["--headless", "--version"], ["--web", "--version"], ["--doctor", "--version"]):
            with self.subTest(argv=argv):
                self.log_path.unlink(missing_ok=True)
                shutil.rmtree(self.install / "checkpoints", ignore_errors=True)
                env = {
                    k: v for k, v in os.environ.items()
                    if k not in ("WEBKIT_DISABLE_COMPOSITING_MODE", "WEBKIT_DISABLE_DMABUF_RENDERER", "CROWDGPT_WEBKIT_GPU")
                }
                env["PYTHONPATH"] = str(self.stub_dir)
                r = subprocess.run(
                    [sys.executable, str(self.install / "client.py"), *argv],
                    cwd=str(self.install),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}")
                events = [e["event"] for e in _read_events(self.log_path)]
                self.assertNotIn("webview", events)
                if "--doctor" in argv:
                    self.assertFalse((self.install / "checkpoints").exists())

    def test_desktop_main_loads_webview_explicitly_before_torch(self):
        # Run client.py as __main__ in desktop mode, exiting cleanly as soon as create_window is reached.
        (self.stub_dir / "webview.py").write_text(
            "import sys, _rec\n"
            "_rec.record('webview')\n"
            "windows = []\n"
            "screens = []\n"
            "def create_window(*a, **kw):\n"
            "    raise SystemExit(0)\n"
            "def start(*a, **kw):\n"
            "    raise SystemExit(0)\n",
            encoding="utf-8",
        )
        (self.install / "client.html").write_text(
            "<html>__LOGO____LOGO_DARK____VERSION__</html>", encoding="utf-8"
        )
        env = {
            k: v for k, v in os.environ.items()
            if k not in ("WEBKIT_DISABLE_COMPOSITING_MODE", "WEBKIT_DISABLE_DMABUF_RENDERER", "CROWDGPT_WEBKIT_GPU")
        }
        env["PYTHONPATH"] = str(self.stub_dir)
        r = subprocess.run(
            [sys.executable, str(self.install / "client.py")],
            cwd=str(self.install),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}")
        events = _read_events(self.log_path)
        names = [e["event"] for e in events]
        self.assertIn("webview", names)
        self.assertIn("torch", names)
        self.assertLess(names.index("webview"), names.index("torch"))
        if sys.platform.startswith("linux"):
            wv = next(e for e in events if e["event"] == "webview")
            self.assertEqual(wv["webkit_comp"], "1")
            self.assertEqual(wv["webkit_dmabuf"], "1")


class InstallerLazyWebviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-installer-import-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stub_dir = self.tmp / "stubs"
        self.log_path = self.tmp / "events.jsonl"
        _write_fake_packages(self.stub_dir, self.log_path)

    def test_installer_import_and_headless_do_not_import_webview(self):
        code = (
            "import json, sys\n"
            "from unittest import mock\n"
            "import installer\n"
            "after_import = {'webview_in_sys': 'webview' in sys.modules, 'attr_is_none': installer.webview is None}\n"
            "with mock.patch.object(installer, 'run_headless', return_value=0), \\\n"
            "     mock.patch.object(sys, 'argv', ['installer.py', '--headless', '--repo-dir', '.']):\n"
            "    rc = installer.main()\n"
            "after_headless = {'rc': rc, 'webview_in_sys': 'webview' in sys.modules}\n"
            "loaded = installer._load_webview()\n"
            "after_load = {'loaded': loaded is not None, 'webview_in_sys': 'webview' in sys.modules}\n"
            "print(json.dumps({'import': after_import, 'headless': after_headless, 'load': after_load}))\n"
        )
        r = _run_py(code, cwd=REPO, pythonpath=[self.stub_dir, REPO])
        self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}")
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(data["import"], {"webview_in_sys": False, "attr_is_none": True})
        self.assertEqual(data["headless"], {"rc": 0, "webview_in_sys": False})
        self.assertEqual(data["load"], {"loaded": True, "webview_in_sys": True})


class NoIsortWorkaroundTest(unittest.TestCase):
    def test_gui_and_client_have_no_isort_off_or_before_torch_import_hack(self):
        for mod_name in ("app/gui", "client"):
            src = module_source(mod_name)
            self.assertNotIn("isort: off", src)
            self.assertNotIn("from crowdgpt.client.app import webviewlib      # before torch", src)


if __name__ == "__main__":
    unittest.main()
