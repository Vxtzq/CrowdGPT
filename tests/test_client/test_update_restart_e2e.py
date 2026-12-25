"""An update that installs while a round runs restarts into the new version at the round boundary, for real.

A copy of the client is installed as a signed release (test key). A second, signed release, version 999.0, is
served from memory by a `sitecustomize` that replaces `requests.get` in every Python process of the test, so
nothing reaches the network (the proxy variables point at a closed port as well). A driver script then runs, in a
child process, the sequence of the bug: the hardware warm-up installs the release while a round "runs" (no
restart), and the check between rounds must restart into it. The restart is the client's own `_restart_self`
(os.execv on POSIX, a detached Popen and os._exit on Windows). The new client.py writes what it is to a mark file.

Needs the real torch (the client imports it at start): skipped in the job that stubs it.

    python -m pytest tests/test_client/test_update_restart_e2e.py
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import release_signing as rs  # noqa: E402
from support.client_files import REPO, copy_client  # noqa: E402
from support.real_client import _REAL  # noqa: E402

NEW_VERSION = "999.0"
MARK_ENV = "CROWDGPT_TEST_RESTART_MARK"

SITECUSTOMIZE = '''\
"""Serves the signed release from a folder, logs every URL asked for (one line each), reaches no network."""
import os, types
import requests

_ROOT, _LOG = os.environ["CROWDGPT_TEST_SERVED"], os.environ["CROWDGPT_TEST_URL_LOG"]

def _get(url, timeout=None, **_kw):
    with open(_LOG, "a", encoding="utf-8") as f: f.write(url + "\\n")
    name = url.split("/release/", 1)[-1]
    path = os.path.join(_ROOT, name.replace("/", "__"))
    if "/release/" not in url or not os.path.isfile(path): raise requests.ConnectionError("not served: " + url)
    with open(path, "rb") as f: body = f.read()
    return types.SimpleNamespace(content=body, text=body.decode("utf-8"), raise_for_status=lambda: None)

requests.get = _get
'''

DRIVER = '''\
import importlib.util, os, sys, types
tmp = sys.argv[1]
sys.argv = [os.path.join(tmp, "client.py"), "--version"]          # what the restart runs again
spec = importlib.util.spec_from_file_location("crowdgpt_e2e_client", os.path.join(tmp, "client.py"))
c = importlib.util.module_from_spec(spec); sys.modules[spec.name] = c; spec.loader.exec_module(c)
assert c.package_state.STATE == "release", c.package_state.STATE
c.hwprobe._probe_backends_now = lambda api: None                  # the real probe (a child process) is not what is tested
api = types.SimpleNamespace(emit=lambda *a: None, thread=types.SimpleNamespace(is_alive=lambda: True))   # a round runs
before = c.CLIENT_VERSION
c.hw_warmup._hw_warmup(api, True)
assert c.CLIENT_VERSION == before, "the running code does not change"
assert open(os.path.join(tmp, "client.py"), encoding="utf-8").read().count('CLIENT_VERSION = "%s"' % os.environ["CROWDGPT_TEST_NEW"]), "installed on disk"
assert c.update_policy._RESTART_PENDING.is_set(), "the warm-up did not mark the install as pending"
open(os.path.join(tmp, "round-boundary.txt"), "w").write("at the boundary")
c.update_policy._check_updates_between_rounds(lambda *a: None, stop=lambda: False, resume=lambda: False)
print("NOT RESTARTED"); sys.exit(3)
'''


@unittest.skipIf(_REAL is None, "needs the real torch (the stubbed job has none)")
class RestartIntoTheInstalledRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-e2e-")).resolve(); self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.work = Path(tempfile.mkdtemp(prefix="crowdgpt-e2e-work-")).resolve(); self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        copy_client(self.tmp); shutil.copy(REPO / "client.html", self.tmp / "client.html")
        text = (self.tmp / "client.py").read_bytes().decode("utf-8")
        text = re.sub(r"UPDATE_PUBKEYS = \[.*?\]", f'UPDATE_PUBKEYS = ["{rs.PUBLIC_KEY}"]', text, count=1, flags=re.S)
        old_version = re.search(r'CLIENT_VERSION = "([^"]+)"', text).group(1)
        tail = 'if __name__ == "__main__":\n    cli.main()'
        self.assertTrue(text.rstrip().endswith(tail))
        mark = (f'if os.environ.get("{MARK_ENV}"):\n'
                f'    open(os.environ["{MARK_ENV}"], "wb").write(f"{{CLIENT_VERSION}} {{package_state.STATE}}".encode())\n')
        new_text = text.replace(f'CLIENT_VERSION = "{old_version}"', f'CLIENT_VERSION = "{NEW_VERSION}"', 1)
        new_text = new_text[:new_text.rindex(tail)] + mark + tail + "\n"
        html = (self.tmp / "client.html").read_bytes()
        names = [n for n in (self.tmp / "crowdgpt").rglob("*") if n.is_file() and "__pycache__" not in n.parts and n.suffix != ".pyc"]
        pins = {n.relative_to(self.tmp).as_posix(): hashlib.sha256(n.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in names}

        def release(version, code):
            m = rs.manifest_bytes(None, version, pins, hashlib.sha256(code.encode("utf-8")).hexdigest(), hashlib.sha256(html).hexdigest())
            return m, (rs.sign(rs.SEED, m) + "\n").encode("ascii")
        (self.tmp / "client.py").write_bytes(text.encode("utf-8"))
        m, sig = release(old_version, text)                                  # what is installed: a signed release
        (self.tmp / "crowdgpt" / "release.txt").write_bytes(m); (self.tmp / "crowdgpt" / "release.txt.sig").write_bytes(sig)
        m, sig = release(NEW_VERSION, new_text)                              # what the "server" has
        served = self.work / "served"; served.mkdir()
        for name, body in (("docs__version.txt", m), ("docs__version.txt.sig", sig), ("client.py", new_text.encode("utf-8")), ("client.html", html)):
            (served / name).write_bytes(body)
        (self.work / "sitecustomize.py").write_bytes(SITECUSTOMIZE.encode("utf-8"))
        (self.work / "driver.py").write_bytes(DRIVER.encode("utf-8"))
        self.mark, self.urls = self.tmp / "mark.txt", self.work / "urls.log"
        self.env = {**os.environ, "HOME": str(self.tmp), "USERPROFILE": str(self.tmp), "APPDATA": str(self.tmp), "LOCALAPPDATA": str(self.tmp),
                    "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
                    "http_proxy": "http://127.0.0.1:9", "NO_PROXY": "", "no_proxy": "", MARK_ENV: str(self.mark),
                    "CROWDGPT_PREWARM_GPU": "0", "CROWDGPT_UPDATE_POLICY": "auto", "CROWDGPT_TEST_NEW": NEW_VERSION, "CROWDGPT_TEST_SERVED": str(served), "CROWDGPT_TEST_URL_LOG": str(self.urls),
                    "PYTHONPATH": os.pathsep.join(filter(None, (str(self.work), os.environ.get("PYTHONPATH")))), "PYTHONDONTWRITEBYTECODE": "1"}
        for k in ("CROWDGPT_NO_UPDATE", "CROWDGPT_ROCM_AUTOUPDATE", "CROWDGPT_RESUME_TRAINING"): self.env.pop(k, None)

    def test_the_boundary_restarts_into_the_release_the_warmup_installed(self):
        run = subprocess.run([sys.executable, str(self.work / "driver.py"), str(self.tmp)], cwd=self.tmp, env=self.env,
                             capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, f"stdout: {run.stdout}\nstderr: {run.stderr[-3000:]}")
        end = time.monotonic() + 60                       # on Windows the new process is detached: it ends after this one
        while not self.mark.exists() and time.monotonic() < end: time.sleep(0.2)
        self.assertTrue(self.mark.exists(), f"the new client never wrote its mark; stderr: {run.stderr[-3000:]}")
        end = time.monotonic() + 10
        while not self.mark.read_bytes() and time.monotonic() < end: time.sleep(0.2)
        self.assertEqual(self.mark.read_bytes().decode("utf-8"), f"{NEW_VERSION} release")
        self.assertTrue((self.tmp / "round-boundary.txt").exists())
        kept = (self.tmp / "crowdgpt" / "release.txt").read_bytes().decode("utf-8")
        self.assertEqual(kept.splitlines()[0], NEW_VERSION)
        self.assertFalse((self.tmp / "crowdgpt" / "release-pending.txt").exists(), "the handoff is done")
        asked = self.urls.read_text(encoding="utf-8").splitlines()
        self.assertEqual(sum(u.endswith("/client.py") for u in asked), 1, asked)
        self.assertEqual(sum(u.endswith("/client.html") for u in asked), 1, asked)


if __name__ == "__main__":
    unittest.main()
