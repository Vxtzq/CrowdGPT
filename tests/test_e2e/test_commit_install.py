"""A release signed for real, installed from its commit, end to end.

The release is signed by the repository's own scripts/sign_release.py in a scratch git repository
(throwaway key, which the scratch client.py trusts). A change is then committed on top, as a merge
into `main` after signing would. The repository's files are served over HTTP from a local server,
under `/<commit>/...` for each commit and `/main/...` for the tip, and the real client.py of that
repository is started in a folder of its own, as a single-file install: it has client.py and
client.html and nothing else. Only the address changes: a `sitecustomize.py` makes `requests` ask
the local server wherever the client asks raw.githubusercontent.com; no line of client.py is edited.

Checked:

  - the first start reads the manifest from `/main/` and every package file from `/<commit>/`, and
    never a package file from `/main/`; what it installs is exactly the signed commit, not what
    `main` has become;
  - the start after it is a release, without the network (the server is gone): no request,
    no update screen, and `package_state` says `release`.

torch is replaced by a stub that ends the process: what the client does after the package is
installed is not what this test is about. Needs git and the `cryptography` package; skipped without.
"""
import http.server
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr  # noqa: E402
from support.signed_repo import SignedRepo, needs_signing  # noqa: E402

client = tcr.client   # only for its package_state; the files under test are the scratch repository's own

STOP = 77
PKG = "crowdgpt/client/core/config.py"
PREFIX = "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/"

_SITECUSTOMIZE = '''
import os, requests
_prefix, _base = "%s", os.environ.get("CROWDGPT_TEST_SERVER", "")
_request = requests.sessions.Session.request
def request(self, method, url, *args, **kwargs):
    if str(url).startswith(_prefix):
        if not _base: raise requests.ConnectionError("no network in this test: " + str(url))
        url = _base + str(url)[len(_prefix):]
    return _request(self, method, url, *args, **kwargs)
requests.sessions.Session.request = request
''' % PREFIX


def _serve(root):
    """A local HTTP server for the folder `root`; (server, the paths it was asked for)."""
    asked = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw): super().__init__(*a, directory=str(root), **kw)
        def do_GET(self): asked.append(self.path); super().do_GET()
        def log_message(self, *args): pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, asked


def _export(repo, ref, dest):
    """The files of commit `ref` in folder `dest`."""
    data = subprocess.run(["git", "archive", "--format=tar", ref], cwd=repo.root, capture_output=True, check=True).stdout
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(dest, filter="data")


@needs_signing
class InstallFromCommitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-commit-e2e-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo = SignedRepo(parent=self.tmp)
        self.addCleanup(self.repo.cleanup)
        repo = self.repo
        repo.write(PKG, (repo.root / PKG).read_bytes() + b"\n# part of the release\n")
        repo.release()
        self.commit = re.search(r"^commit: (\S+)$", repo.git("show", "HEAD:docs/version.txt"), re.M).group(1)
        self.assertNotEqual(self.commit, repo.head())                           # the manifest commit is on top of it
        repo.write(PKG, (repo.root / PKG).read_bytes() + b"\n# merged into main after signing\n")
        repo.git("commit", "-q", "-am", "a change merged after signing")
        self.main = repo.head()
        self.assertNotEqual(repo.git("show", f"{self.commit}:{PKG}"), repo.git("show", f"{self.main}:{PKG}"))

        self.served = self.tmp / "served"
        _export(repo, self.commit, self.served / self.commit)
        _export(repo, self.main, self.served / "main")
        self.server, self.asked = _serve(self.served)
        self.addCleanup(self.server.shutdown)

        self.home, self.stubs = self.tmp / "install", self.tmp / "stubs"
        self.home.mkdir(); self.stubs.mkdir()
        for name in ("client.py", "client.html"):                               # a single-file install, as the old updater leaves it
            (self.home / name).write_bytes(subprocess.run(["git", "show", f"{self.commit}:{name}"], cwd=repo.root,
                                                          capture_output=True, check=True).stdout)
        (self.stubs / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
        (self.stubs / "torch.py").write_text(f"raise SystemExit({STOP})\n", encoding="utf-8")

    def start(self, server=True):
        env = {k: v for k, v in os.environ.items() if not k.startswith("CROWDGPT_")}
        env.update(PYTHONPATH=str(self.stubs), PYTHONDONTWRITEBYTECODE="1", HOME=str(self.tmp), CUDA_VISIBLE_DEVICES="")
        if server: env["CROWDGPT_TEST_SERVER"] = f"http://127.0.0.1:{self.server.server_port}/"
        return subprocess.run([sys.executable, str(self.home / "client.py"), "--headless"], cwd=self.tmp, env=env,
                              capture_output=True, text=True, timeout=300)

    def test_a_single_file_install_fetches_the_signed_commit_and_then_starts_as_a_release_offline(self):
        done = self.start()
        self.assertEqual(done.returncode, STOP, done.stderr[-3000:])           # it got past the install, up to the stub
        self.assertIn("[update] Update finished.", done.stderr)

        manifest = (self.home / "crowdgpt/release.txt").read_text(encoding="utf-8")
        self.assertIn(f"commit: {self.commit}", manifest)
        listed = re.findall(r"^file (\S+): ", manifest, re.M)
        self.assertGreater(len(listed), 100)
        # What was asked for: the manifest on main, every package file at the signed commit, nothing else.
        docs = [p for p in self.asked if p.startswith("/main/docs/")]
        self.assertEqual(docs, ["/main/docs/version.txt", "/main/docs/version.txt.sig"])
        self.assertEqual(sorted(p for p in self.asked if p not in docs), sorted(f"/{self.commit}/{n}" for n in listed))
        # What was installed: the signed commit's bytes, not what main has become.
        for name in listed:
            self.assertEqual((self.home / name).read_bytes(), (self.served / self.commit / name).read_bytes(), name)
        self.assertNotEqual((self.home / PKG).read_bytes(), (self.served / "main" / PKG).read_bytes())
        self.assertIn(b"# part of the release", (self.home / PKG).read_bytes())
        self.assertNotIn(b"merged into main after signing", (self.home / PKG).read_bytes())
        self.assertFalse((self.home / "crowdgpt/release-pending.txt").exists())
        self.assertEqual(list(self.home.rglob("*.new")), [])

        # The next start: the network is gone, and nothing needs it.
        self.server.shutdown(); self.server.server_close()
        before = len(self.asked)
        again = self.start(server=False)
        self.assertEqual(again.returncode, STOP, again.stderr[-3000:])
        self.assertNotIn("[update]", again.stderr)
        self.assertEqual(len(self.asked), before)
        with mock.patch.object(client, "UPDATE_PUBKEYS", [self.repo.pub]):
            self.assertEqual(client.package_state._package_state(self.home), ("release", ()))


if __name__ == "__main__":
    unittest.main()
