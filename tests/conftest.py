"""pytest configuration. `python -m unittest discover -s tests` does not use this file.

pytest's own output capture cannot be used here (`-s` in pyproject.toml turns it off): client.py
rewraps sys.stdout and sys.stderr around their `.buffer` when it is imported, and when the
wrapper it made is garbage-collected it closes that buffer. With capture on, that buffer is
pytest's capture file and the session stops; with capture off, it is the terminal pytest writes
its summary to.

So this file does the capturing itself, in every process of the run (the main one and each
pytest-xdist worker):

  1. pytest reports through a stream whose buffer ignores close(), so its summary always comes out;
  2. the code under test gets its own stdout and stderr, also on such a buffer. By default they
     go to one log file, so a run shows pytest's progress and summary and nothing else. The log
     is deleted when everything passes; when a test fails, the summary says where it is.

`pytest --show-output` sends that output to the terminal instead: every log line and message of
the code under test, as it happens (use it with `-n 0`, workers have no terminal of their own).
"""
import gc
import io
import os
import sys
import tempfile

import pytest

LOG_ENV = "CROWDGPT_TEST_OUTPUT_LOG"       # set by the main process, read by its xdist workers


class _KeepOpen(io.BufferedWriter):
    def close(self):
        if not self.closed:
            self.flush()


def _stream(raw):
    return io.TextIOWrapper(_KeepOpen(raw), encoding="utf-8", errors="replace", line_buffering=True)


def pytest_addoption(parser):
    parser.addoption("--show-output", action="store_true", default=False,
                     help="print what the code under test writes to stdout/stderr instead of logging it to a file")


def pytest_configure(config):
    # Runs before pytest creates its terminal reporter, which keeps the sys.stdout it finds here.
    for name, fd in (("stdout", 1), ("stderr", 2)):
        try:
            setattr(sys, name, _stream(io.FileIO(os.dup(fd), "w")))
        except OSError:
            pass


def pytest_sessionstart(session):
    # Runs after the reporter exists and before any test module is imported.
    config = session.config
    config._crowdgpt_output_log = None
    if config.getoption("--show-output"):
        return
    worker = hasattr(config, "workerinput")
    log = os.environ.get(LOG_ENV) if worker else None
    if not log:
        fd, log = tempfile.mkstemp(prefix="crowdgpt-tests-", suffix=".log")
        os.close(fd)
        os.environ[LOG_ENV] = log
    if not worker:
        config._crowdgpt_output_log = log
    for name in ("stdout", "stderr"):
        try:
            setattr(sys, name, _stream(io.FileIO(log, "a")))
        except OSError:
            pass


def pytest_sessionfinish(session, exitstatus):
    # Every copy of client.py a test loaded made its own block-buffered streams. Without this,
    # what tests wrote to them would come out at interpreter exit, after pytest's summary.
    for obj in gc.get_objects():
        try:
            if type(obj) is io.TextIOWrapper and not obj.closed and obj.writable(): obj.flush()
        except (OSError, ValueError, ReferenceError):
            pass


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    log = getattr(config, "_crowdgpt_output_log", None)
    if not log:
        return
    os.environ.pop(LOG_ENV, None)
    try:
        if exitstatus == 0 or os.path.getsize(log) == 0:
            os.unlink(log)
            return
    except OSError:
        return
    terminalreporter.write_line(f"output of the code under test: {log}   (pytest -n 0 --show-output prints it live)")



@pytest.fixture(autouse=True)
def _forget_installed_updates():
    """The client's "update installed, restart pending" state is process-wide: a test that installs must not make
    a later test in the same worker restart (for real, if it does not mock `_restart_self`)."""
    yield
    seen = set()
    for name, mod in list(sys.modules.items()):
        found = getattr(mod, "__dict__", None) or {}            # never getattr: modules such as torch import on a missing name
        for policy in (mod if name.endswith("update_policy") else None, found.get("update_policy")):
            if id(policy) in seen or not hasattr(policy, "_RESTART_PENDING") or not hasattr(policy, "_RESTARTING"): continue
            seen.add(id(policy))
            policy._RESTART_PENDING.clear()
            if hasattr(policy, "_RESUME_AFTER_RESTART"): policy._RESUME_AFTER_RESTART.clear()
            if policy._RESTARTING.locked():
                try: policy._RESTARTING.release()
                except RuntimeError: pass
