"""The terminal dashboard's keyboard controls, on POSIX and Windows."""

import os
import sys
import threading
import time

try:
    import msvcrt
except Exception:
    msvcrt = None

try:
    import select
    import termios
    import tty

    _POSIX_KEYS = True
except Exception:
    termios = tty = select = None
    _POSIX_KEYS = False


class DashboardKeys:
    """Keyboard controls of the dashboard: pause, resume, stop."""

    def bind_controls(self, on_toggle, on_quit, on_stop_after_current=None):
        """Read single keys from the terminal without blocking Rich's refresh."""
        self._on_toggle = on_toggle
        self._on_quit = on_quit
        self._on_stop_after_current = on_stop_after_current
        try:
            if not sys.stdin or not sys.stdin.isatty():
                return False
        except Exception:
            return False
        if self._key_thread is not None and self._key_thread.is_alive():
            return True
        self._key_stop.clear()
        self._key_thread = threading.Thread(target=self._key_loop, name="crowdgpt-tui-keys", daemon=True)
        self._key_thread.start()
        return True

    def unbind_controls(self):
        self._key_stop.set()
        thread, self._key_thread = self._key_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)

    def _handle_key(self, key):
        key = (key or "").lower()
        if key in ("s", " "):
            if self._on_toggle:
                self._on_toggle()
        elif key == "x":
            if getattr(self, "_on_stop_after_current", None):
                self._on_stop_after_current()
        elif key in ("q", "\x03"):
            self._key_stop.set()
            if self._on_quit:
                self._on_quit()

    def _key_loop(self):
        try:
            if msvcrt is not None:
                self._key_loop_windows()
            elif _POSIX_KEYS:
                self._key_loop_posix()
            else:
                self.add_log("Keyboard controls are not supported on this platform.", "WARNING")
        except Exception as exc:
            self.add_log(f"Keyboard controls unavailable: {exc}", "WARNING")

    def _key_loop_windows(self):
        while not self._key_stop.is_set():
            if msvcrt.kbhit():
                self._handle_key(msvcrt.getwch())
            else:
                time.sleep(0.05)

    def _key_loop_posix(self):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self._key_stop.is_set():
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                data = os.read(fd, 1)
                if not data:
                    break
                self._handle_key(data.decode("utf-8", "ignore"))
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass  # terminal may already be closed during shutdown
