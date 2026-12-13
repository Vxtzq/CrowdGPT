"""Resident-memory reading and heap trimming between tasks."""
import ctypes, gc, os, sys


def _rss_gb():
    """Resident set of this process in GB, or 0.0 where it cannot be measured.
    psutil first so Windows/macOS report too; the /proc fallback is Linux-only."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 ** 3)
    except Exception:
        pass
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0

def _trim_heap():
    """Hand freed memory back to the OS.

    Every task allocates and drops about 2.5 GB (the flat base weights plus the engram
    copy) and the engram optimizer holds two full-size moment tensors. Python's free()
    returns those blocks to the allocator, not to the system, so without this the
    process keeps the high-water mark of the biggest task it ever ran. On Windows that
    is the difference between 12 GB and 30 GB, because the CRT heap never coalesces.
    """
    gc.collect()
    try:
        if sys.platform == "win32":
            # _heapmin merges free blocks inside the CRT heap and releases whole pages;
            # SetProcessWorkingSetSize(-1, -1) then pushes what is still resident into the
            # standby list. Together they are the Windows equivalent of malloc_trim.
            ctypes.CDLL("msvcrt")._heapmin()
            k32 = ctypes.WinDLL("kernel32")
            k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1),
                                         ctypes.c_size_t(-1))
        elif sys.platform == "darwin":
            # macOS has no malloc_trim; this asks every malloc zone to return free pages.
            ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief(None, 0)
        else:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError): pass  # no trim call on this libc (e.g. musl); gc already ran
