"""Isolated adapter for the SENECA Lab desktop v1 protocol."""
from contextlib import contextmanager
from functools import partial
import importlib.util
from itertools import count
import sys
import time
from types import SimpleNamespace


class Transfer:
    """Track overall position, but measure only bytes fetched in this run."""

    def __init__(self, emit, phase, size, count=1):
        self.emit, self.phase, self.size, self.count = emit, phase, size, count
        self.started = self.last = time.monotonic()
        self.moved = self.index = 0

    def update(self, index, received, delta=0):
        self.moved += delta
        now = time.monotonic()
        if index == self.index and received < self.size and now - self.last < .25:
            return
        self.index, self.last = index, now
        elapsed = now - self.started
        rate = round(self.moved / elapsed) if elapsed >= .05 else 0
        self.emit("transfer", phase=self.phase, received=received, size=self.size,
                  bps=rate, index=index, count=self.count)


def observe_files(app, emit):
    """The kit checks the HTTP range and file hashes. Observe its reads only."""
    request = app.request

    @contextmanager
    def download(url, offset, last):
        sample = url == app.DATA_URL
        # The sample is a byte range in a larger dataset. Only model files resume.
        start = 0 if sample else offset
        meter = Transfer(emit, "sample" if sample else "model", last - offset + 1 + start)
        meter.update(1, start)
        with request(url, offset, last) as response:
            def read(size):
                # The kit reads the sample in a single call, including an extra
                # byte to detect overlong responses. Preserve that check.
                data = bytearray()
                while len(data) < size:
                    chunk = response.read(min(size - len(data), 512 * 1024))
                    if not chunk:
                        break
                    data.extend(chunk)
                    meter.update(1, start + meter.moved + len(chunk), len(chunk))
                return bytes(data)
            yield SimpleNamespace(read=read)

    app.request = download


def observe_history(client, emit):
    """Observe the validated parts of a snapshot and its ordered Async updates.

    The pinned kit still owns cache checks, resume offsets, cancellation and
    integrity checks. Only the history call uses this counter, never submissions.
    """
    if getattr(client, "PARALLEL_HISTORY", False):
        # The ordered writer reports completed ranges and cache hits itself.
        return
    history = client.history

    def load(folder, ticket, assignment, check):
        items = list(assignment["history"])
        if assignment.get("snapshot"):
            items.insert(0, assignment["snapshot"])
        offsets = {}
        total = 0
        for index, item in enumerate(items, 1):
            offsets[item["version"]] = index, total
            total += item["size"]
        request = client.request
        meter = None

        def part(path, *args, **kwargs):
            nonlocal meter
            # The receipt poller can run concurrently with the download.
            if not path.startswith(("snapshot/", "packet/")):
                return request(path, *args, **kwargs)
            _, version, pos = path.split("/")
            index, base = offsets[int(version)]
            offset = base + int(pos)
            if meter is None:
                meter = Transfer(emit, "updates", total, len(items))
            meter.update(index, offset)
            payload = request(path, *args, **kwargs)
            meter.update(index, offset + len(payload), len(payload))
            return payload

        client.request = part
        try:
            return history(folder, ticket, assignment, check)
        finally:
            client.request = request

    client.history = load


def observe_blocks(app, desktop):
    """4.10 reports both calibration and block failures as profile_failed."""
    invoke, event = app.invoke, desktop.event
    reason = None

    def run(*args, **kwargs):
        nonlocal reason
        reason = None
        result = invoke(*args, **kwargs)
        if isinstance(result, dict):
            # The kit may retry with another plan. Only surface the last
            # attempt if the kit ultimately declares the block unsuccessful.
            status = result.get("status")
            if status in ("oom", "low_budget", "grad_error", "kernel_fallback", "runtime_exit",
                          "identity_unavailable", "dependency", "time_limit", "retry_memory"):
                reason = status
            elif kwargs.get("relay") is not None and status != "ok":
                reason = "unknown"
        return result

    def report(name, **fields):
        nonlocal reason
        if name in ("upload", "session"):
            reason = None
        if name == "profile_failed" and reason:
            return event("block_failed", phase=reason)
        return event(name, **fields)

    app.invoke, desktop.event = run, report


def study_folder(root):
    # Never submit the standalone launcher's unfinished work or reuse its ticket.
    # Each new consent resumes unfinished stages or starts a fresh comparison.
    root = root / "desktop-reference"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("Invalid reference folder")
    for index in count(1):
        folder = root / str(index)
        if folder.is_symlink():
            raise ValueError("Invalid study folder")
        if not (folder / "received.txt").is_file():
            return folder


def prepare_reference(app):
    upload = app.upload

    def send(ticket, archive):
        # Beta 4.3 writes its last upload percentage without a newline.
        # Keep the next LAB event on a line of its own even on a retry.
        try:
            return upload(ticket, archive)
        finally:
            print(flush=True)

    app.upload = send
    app.FOLDER = study_folder(app.FOLDER)


FP32_PROFILES = {"fp32": "torch-fp32", "mps": "torch-mps", "cpu": "torch-cpu"}


def device_folders(client, target):
    """Keep resumable packets separate by device as well as by peer consent."""
    original = client.study_folder

    def folder(root, start, *, peer=False):
        base = original(root, start, peer=peer)
        if start:
            return base.with_name(f"{base.name}-{target}") if target else base
        # Last Async result also covers existing BF16 and standalone receipts.
        candidates = [base]
        for is_peer in (False, True):
            prefix = original(root, True, peer=is_peer)
            candidates.append(prefix)
            candidates.extend(prefix.with_name(f"{prefix.name}-{t}") for t in FP32_PROFILES)
        return max((p for p in candidates if (p / "session.token").is_file()),
                   key=lambda p: (p / "session.token").stat().st_mtime_ns, default=base)

    client.study_folder = folder


def select_fp32(desktop, target):
    """Use the verified kit's device probe and its normal desktop lifecycle."""
    import setup_env
    choose = setup_env.choose_async

    def selected(work, requested, *, install=None):
        if requested != target:
            raise ValueError("Unexpected Async device")
        try:
            exe = choose(work, target, install=False)
        except RuntimeError:
            return None
        if exe and setup_env.async_profile(exe) == FP32_PROFILES[target]:
            return exe
        return None

    setup_env.choose_async = selected
    desktop.execute = partial(desktop.execute, target=target)


def main(entry, args):
    # Only the parent supplies the entry point from the hash-checked ZIP.
    spec = importlib.util.spec_from_file_location("seneca_entry", entry)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.check_kit()
    import desktop

    if args is None:
        import full_client
        hooks = (desktop.main, desktop.event, app.invoke, app.request, app.upload,
                 full_client.history, full_client.request)
        if not all(map(callable, hooks)) or not app.DATA_URL or not app.FOLDER:
            raise SystemExit(2)
        return

    if len(args) == 4:
        target = args[3]
        if args[0] not in ("pilot_direct", "pilot_peer") or target not in FP32_PROFILES:
            raise SystemExit(2)
        args = args[:3]
        import full_client
        device_folders(full_client, target)
        select_fp32(desktop, target)
    elif args[0] == "pilot_receipt":
        import full_client
        device_folders(full_client, None)

    def emit(event, **fields):
        # The model downloader prints carriage-return percentages without LF.
        print()
        desktop.event(event, **fields)

    if args[0] != "pilot_receipt":
        observe_files(app, emit)
    if args[0] in ("pilot", "pilot_direct", "pilot_optimize", "pilot_peer"):
        import full_client
        observe_history(full_client, emit)
        observe_blocks(app, desktop)
    if args[0] == "reference":
        prepare_reference(app)
    desktop.main(app, args)


if __name__ == "__main__":
    if sys.flags.isolated and len(sys.argv) == 3 and sys.argv[2] == "--check":
        main(sys.argv[1], None)
        raise SystemExit(0)
    if not sys.flags.isolated or len(sys.argv) not in (6, 7) or sys.argv[2] != "--desktop":
        raise SystemExit(2)
    sys.argv.pop(0)
    main(sys.argv[0], sys.argv[2:])
