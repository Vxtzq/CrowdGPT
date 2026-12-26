"""client.py loaded with the real torch and numpy, for tests that need real numerics.

`_REAL` is `(module, temporary folder)`, or None when torch or numpy is not installed.
"""
import atexit
import importlib.util
import io
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

from support.client_files import copy_client, private_package

try:
    import numpy as _np
    import torch as _torch
except Exception:  # pragma: no cover - optional stack; the stub job has no wheels
    _np = _torch = None


class _NeverClosedBytesIO(io.BytesIO):
    def close(self): pass


def _load_real_client():
    """Import client.py from a temp copy with the real torch/numpy, or None without them.

    Only ``webview`` is stubbed (to force the "no GUI toolkit" branch); the module's own numpy
    and torch must be the real ones, since the numeric tests call into them.
    """
    tmp = tempfile.mkdtemp(prefix="crowdgpt-real-", suffix="-client")
    copy_client(tmp)
    saved_stdio, saved_cwd, saved_env = (sys.stdout, sys.stderr), os.getcwd(), set(os.environ)
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    missing = object()
    saved_webview = sys.modules.get("webview", missing)
    sys.modules["webview"] = None
    spec = importlib.util.spec_from_file_location("crowdgpt_codec_client", Path(tmp) / "client.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        # client.py rewraps sys.stdout/stderr at import time; hand it throwaway streams whose
        # buffer ignores close() so the real ones are never wrapped and later closed.
        fakes = [io.TextIOWrapper(_NeverClosedBytesIO(), encoding="utf-8") for _ in range(2)]
        sys.stdout, sys.stderr = fakes
        # Import migrates $CWD/checkpoints; run from the temp dir so a real profile is untouched.
        os.chdir(tmp)
        sys.modules[spec.name] = mod   # client.py finds itself there to forward `client.X = ...`
        with private_package():
            spec.loader.exec_module(mod)
    except ImportError:
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    finally:
        sys.modules.pop(spec.name, None)
        os.chdir(saved_cwd)
        sys.stdout, sys.stderr = saved_stdio
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        for k in set(os.environ) - saved_env:
            del os.environ[k]
        if saved_webview is missing:
            sys.modules.pop("webview", None)
        else:
            sys.modules["webview"] = saved_webview
    return mod, tmp


_REAL = _load_real_client() if (_np is not None and _torch is not None) else None
if _REAL is not None:
    atexit.register(shutil.rmtree, _REAL[1], ignore_errors=True)
