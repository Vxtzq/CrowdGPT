"""A scratch git repository holding the client, and the real scripts/sign_release.py to sign it with.

For tests that sign a release for real: the repository is a copy of the checkout's release files
in a temporary folder, `client.py` trusts a throwaway key generated here (the real key is never
involved), and the script is the repository's own, loaded from the copy so that its `ROOT` is the
scratch folder. Needs `git` and the `cryptography` package (both are skipped without).
"""
import argparse
import base64
import contextlib
import importlib.util
import io
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.client_files import PACKAGE, REPO

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError:  # pragma: no cover - environment
    serialization = Ed25519PrivateKey = None

HAVE_GIT = shutil.which("git") is not None
PASSPHRASE = "pw"
needs_signing = unittest.skipUnless(HAVE_GIT and serialization is not None, "needs git and the cryptography package")


def new_key():
    """(private key, its PEM encrypted with PASSPHRASE, its public half in the form UPDATE_PUBKEYS holds)."""
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.BestAvailableEncryption(PASSPHRASE.encode()))
    pub = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    return key, pem, pub


class SignedRepo:
    """The scratch repository. `root` is its folder; `tool` is its copy of scripts/sign_release.py."""

    def __init__(self, parent=None):
        self.root = Path(tempfile.mkdtemp(prefix="crowdgpt-signing-", dir=parent))
        self.key, pem, self.pub = new_key()
        self.pem = self.root.parent / (self.root.name + ".pem")
        self.pem.write_bytes(pem)
        self.git("init", "-q", "-b", "main")
        for k, v in (("user.email", "signer@example.invalid"), ("user.name", "Signer"), ("commit.gpgsign", "false"),
                     ("core.autocrlf", "false")):
            self.git("config", k, v)
        shutil.copy(REPO / "client.html", self.root)
        src = (REPO / "client.py").read_text(encoding="utf-8")
        src, n = re.subn(r"UPDATE_PUBKEYS = \[.*?\]", f'UPDATE_PUBKEYS = ["{self.pub}"]', src, count=1, flags=re.S)
        assert n == 1
        (self.root / "client.py").write_text(src, encoding="utf-8", newline="\n")
        shutil.copytree(REPO / PACKAGE, self.root / PACKAGE, ignore=shutil.ignore_patterns(
            "__pycache__", "release.txt*", "release-pending.txt*", "*.bak", "*.new", "ng", "hivemind", "research"))
        (self.root / "scripts").mkdir()
        shutil.copy(REPO / "scripts" / "sign_release.py", self.root / "scripts")
        (self.root / "docs").mkdir()
        (self.root / "docs" / "README.md").write_text("docs\n", encoding="utf-8")
        (self.root / "README.md").write_text("an unrelated file\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "initial")
        spec = importlib.util.spec_from_file_location(f"sign_release_{self.root.name.replace('-', '_')}", self.root / "scripts" / "sign_release.py")
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.pem.unlink(missing_ok=True)

    def git(self, *args, check=True):
        done = subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True)
        if check and done.returncode: raise AssertionError(f"git {' '.join(args)}: {done.stderr}")
        return done.stdout.strip()

    def head(self):
        return self.git("rev-parse", "HEAD")

    def commits(self):
        """Commit ids, newest first."""
        return self.git("rev-list", "HEAD").split()

    def files_of(self, commit):
        """Paths a commit changes (not the ones it starts from)."""
        return sorted(self.git("diff-tree", "--no-commit-id", "--name-only", "-r", "--root", commit).split())

    def write(self, name, data):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(data if isinstance(data, bytes) else data.encode())

    def release(self, key=None):
        """Run `release` as a maintainer would, with the passphrase typed. Returns what it printed;
        a refusal raises SystemExit (its message is `.code`)."""
        out = io.StringIO()
        with mock.patch.object(self.tool.getpass, "getpass", return_value=PASSPHRASE), contextlib.redirect_stdout(out):
            self.tool.cmd_release(argparse.Namespace(key=str(key or self.pem)))
        return out.getvalue()

    def verify(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.tool.cmd_verify(argparse.Namespace())
        return out.getvalue()

    def sign_manifest(self, manifest):
        """Write `manifest` (bytes) as docs/version.txt, signed by this repository's key."""
        self.write("docs/version.txt", manifest)
        self.write("docs/version.txt.sig", base64.b64encode(self.key.sign(manifest)).decode() + "\n")
