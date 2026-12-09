"""Helpers for tests that need client.py together with its crowdgpt_client package.

Standard library only. client.py is the entry point and the package holds the code, so a test
that loads a private copy has to copy both, and a test that reads the client's source has to look
in both.
"""
import contextlib
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE = "crowdgpt_client"


def copy_client(dest, repo=REPO):
    """Copy client.py and its package into `dest`, as an install has them."""
    dest = Path(dest)
    shutil.copy(repo / "client.py", dest)
    shutil.copytree(repo / PACKAGE, dest / PACKAGE, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)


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
    """Path of client.py ("client") or of one package module ("rounds")."""
    return REPO / "client.py" if name == "client" else REPO / PACKAGE / f"{name}.py"


def module_source(name):
    return module_path(name).read_text(encoding="utf-8")


def client_source():
    """client.py and every package module as one text, for checks on what the client's code contains."""
    files = [REPO / "client.py"] + sorted((REPO / PACKAGE).glob("*.py"))
    return "\n".join(f.read_text(encoding="utf-8") for f in files)
