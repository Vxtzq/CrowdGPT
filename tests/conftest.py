"""pytest configuration. `python -m unittest discover -s tests` does not use this file.

client.py rewraps sys.stdout and sys.stderr around their `.buffer` when it is imported. Once a
test puts the previous streams back, the wrapper client.py made is garbage-collected and closes
that buffer, which is the terminal pytest itself writes to: the run goes on, but the summary is
never printed. So before any test module is imported, the session gets streams on a duplicate
file descriptor whose buffer ignores close(). pytest keeps its own, untouched.

This needs output capture off (`-s`, set in pyproject.toml): with capture on, the stream client.py
would wrap is pytest's capture file, and closing that one stops the session.
"""
import gc
import io
import os
import sys


class _KeepOpen(io.BufferedWriter):
    def close(self):
        if not self.closed:
            self.flush()


def pytest_configure(config):
    for name, fd in (("stdout", 1), ("stderr", 2)):
        try:
            raw = io.FileIO(os.dup(fd), "w")
        except OSError:
            continue
        setattr(sys, name, io.TextIOWrapper(_KeepOpen(raw), encoding="utf-8", errors="replace", line_buffering=True))


def pytest_sessionfinish(session, exitstatus):
    # Every copy of client.py a test loaded made its own block-buffered streams. Without this,
    # what tests wrote to them would come out at interpreter exit, after pytest's summary.
    for obj in gc.get_objects():
        try:
            if type(obj) is io.TextIOWrapper and not obj.closed and obj.writable(): obj.flush()
        except (OSError, ValueError, ReferenceError):
            pass
