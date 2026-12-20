"""Helpers for tests that need client.py together with its crowdgpt.client package.

Standard library only. client.py is the entry point and the package holds the code, so a test
that loads a private copy has to copy both, and a test that reads the client's source has to look
in both.
"""

import contextlib
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = "crowdgpt"
CLIENT_PACKAGE = REPO / PACKAGE / "client"


def copy_client(dest, repo=REPO):
    """Copy client.py, its package and the checkout's signed manifest into `dest`, as a checkout has them.

    The manifest is what tells client.py at start-up that the package is its own version: without it
    the copy would try to fetch the package from the signed release.
    """
    dest = Path(dest)
    shutil.copy(repo / "client.py", dest)
    shutil.copytree(
        repo / PACKAGE,
        dest / PACKAGE,
        ignore=shutil.ignore_patterns("__pycache__", "release.txt*", "release-pending.txt*"),
        dirs_exist_ok=True,
    )
    (dest / "docs").mkdir(exist_ok=True)
    for name in ("version.txt", "version.txt.sig"):
        shutil.copy(repo / "docs" / name, dest / "docs" / name)


def _package_modules():
    return [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]


@contextlib.contextmanager
def private_package():
    """Give the client.py loaded inside this block its own instances of the package modules.

    client.py imports its package by name, so without this a second copy would reuse the modules
    (and the state, and the stubbed torch) of the first. The copy keeps its modules alive through
    its own references; sys.modules and sys.path are put back as they were.
    """
    saved = {n: sys.modules.pop(n) for n in _package_modules()}
    path = list(sys.path)
    try:
        yield
    finally:
        for n in _package_modules():
            del sys.modules[n]
        sys.modules.update(saved)
        sys.path[:] = path


def module_path(name):
    """Path of client.py ("client") or of one client module, by name ("rounds") or by path ("training/rounds")."""
    if name == "client":
        return REPO / "client.py"
    found = [p for p in CLIENT_PACKAGE.rglob("*.py") if p.with_suffix("").as_posix().endswith("/" + name)]
    assert len(found) == 1, (name, found)
    return found[0]


def module_source(name):
    return module_path(name).read_text(encoding="utf-8")


def client_source():
    """client.py and every package module as one text, for checks on what the client's code contains."""
    files = [REPO / "client.py"] + sorted(CLIENT_PACKAGE.rglob("*.py"))
    return "\n".join(f.read_text(encoding="utf-8") for f in files)
