"""client.py loaded with torch, numpy and requests replaced by stubs.

Standard library only. client.py is imported once, from a temporary copy and a temporary working
directory (so its checkpoints/ migration never touches a real folder); `client` is that module.
`_load_client()` loads another private copy for a test that needs fresh module state. The small
doubles below (fake HTTP response, event recorder, fast sleep, argument parsing) are the ones
several test modules use.
"""
import atexit
import importlib.util
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest import mock

from support.client_files import REPO, copy_client, private_package  # noqa: F401  (REPO is re-exported)

_real_sleep = time.sleep


def _stub(name, **attrs):
    m = mock.MagicMock(name=name)
    m.__name__ = name
    m.__spec__ = None
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def _install_stubs():
    nn = _stub("torch.nn", Module=type("Module", (), {}))
    functional = _stub("torch.nn.functional")
    utils = _stub("torch.utils")
    checkpoint = _stub("torch.utils.checkpoint")
    _stub("torch", nn=nn, utils=utils)
    nn.functional = functional
    utils.checkpoint = checkpoint
    _stub("numpy")
    exc = types.ModuleType("requests.exceptions")
    exc.ChunkedEncodingError = type("ChunkedEncodingError", (Exception,), {})
    exc.SSLError = type("SSLError", (Exception,), {})
    sys.modules["requests.exceptions"] = exc
    _stub("requests", exceptions=exc)
    sys.modules["webview"] = None  # force the "no GUI toolkit" branch


_STUBBED = ("torch", "torch.nn", "torch.nn.functional", "torch.utils", "torch.utils.checkpoint",
            "numpy", "requests", "requests.exceptions", "webview")




class _NeverClosedBytesIO(io.BytesIO):
    def close(self): pass




def _load_client():
    tmp = tempfile.mkdtemp(prefix="crowdgpt-test-", suffix="-client")   # the suffix is what [tool.coverage.paths] matches
    copy_client(tmp)
    saved_stdio, saved_cwd, saved_env = (sys.stdout, sys.stderr), os.getcwd(), set(os.environ)
    root = logging.getLogger(); saved_handlers, saved_level = list(root.handlers), root.level
    missing = object()  # distinguishes "no entry" from an entry whose value is None (a blocked import)
    saved_modules = {name: sys.modules.get(name, missing) for name in _STUBBED}
    _install_stubs()
    spec = importlib.util.spec_from_file_location("crowdgpt_client_under_test", Path(tmp) / "client.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        # client.py rewraps sys.stdout/stderr around their .buffer at import time; a wrapper that is later
        # garbage-collected closes that buffer. Give it throwaway streams (whose buffer ignores close())
        # so the real ones are never wrapped, then restore the real ones below.
        fakes = [io.TextIOWrapper(_NeverClosedBytesIO(), encoding="utf-8") for _ in range(2)]
        sys.stdout, sys.stderr = fakes
        # client.py migrates $CWD/checkpoints into its own folder at import time; run it from the temp
        # folder so a developer's real checkpoints/ (saved login, weight cache) is never moved or deleted.
        os.chdir(tmp)
        sys.modules[spec.name] = mod   # client.py finds itself there to forward `client.X = ...`
        with private_package():
            spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
        os.chdir(saved_cwd)
        sys.stdout, sys.stderr = saved_stdio
        root.handlers[:] = saved_handlers; root.setLevel(saved_level)  # undo logging.basicConfig()
        for k in set(os.environ) - saved_env: del os.environ[k]          # undo os.environ.setdefault()
        for name, orig in saved_modules.items():                          # keep the stubs private to this module
            if orig is missing: sys.modules.pop(name, None)
            else: sys.modules[name] = orig
    return mod, tmp


client, _TMP = _load_client()


atexit.register(shutil.rmtree, _TMP, ignore_errors=True)


# ── fake HTTP and small test doubles ───────────────────────────────────────────────────────────────

class _FastEvent(threading.Event):
    """An Event whose timed waits last 10 ms: the 10 s pause between CLI rounds becomes 10 ms."""
    def wait(self, timeout=None): return super().wait(0.01 if timeout else timeout)


def _response(status, body=None, headers=None, json_error=False):
    r = mock.MagicMock()
    r.status_code = status
    r.headers = headers or {}
    if json_error:
        r.json.side_effect = ValueError("not json"); r.text = "<html>oops</html>"
    else:
        r.json.return_value = body if body is not None else {}
        r.text = json.dumps(body) if body is not None else ""
    return r


SERVER = "http://coord.invalid"


def _fast_sleep(stop_event, deadline_s=5.0):
    """time.sleep replacement: yields briefly; past the deadline it sets stop_event so a regression can't hang."""
    end = time.monotonic() + deadline_s; state = {"expired": False}
    def _sleep(*_):
        _real_sleep(0.002)
        if time.monotonic() > end: state["expired"] = True; stop_event.set()
    _sleep.expired = lambda: state["expired"]
    return _sleep


class _Events:
    def __init__(self):
        self.items = []; self._lock = threading.Lock()

    def __call__(self, ev, data=None):
        with self._lock: self.items.append((ev, data))

    def names(self):
        return [ev for ev, _ in self.items]

    def logs(self):
        return [str(d) for ev, d in self.items if ev == "log"]


def reset_restart_state(testcase):
    """Forget, now and when `testcase` ends, that this process installed an update and is restarting: both are
    process-wide, so a test that installs would otherwise make the next one restart without downloading."""
    def forget():
        client.update_policy._RESTART_PENDING.clear(); client.update_policy._RESUME_AFTER_RESTART.clear()
        if client.update_policy._RESTARTING.locked(): client.update_policy._RESTARTING.release()
    forget(); testcase.addCleanup(forget)


_TEMPLATE = "<html><img src='__LOGO__'><img src='__LOGO_DARK__'>v__VERSION__<script>page()</script></html>"


def _parse(*argv):
    with mock.patch("sys.argv", ["client.py", *argv]):
        return client.arguments.parse_args()
