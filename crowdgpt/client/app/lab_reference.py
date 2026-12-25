"""Use the pinned desktop reference test with its own resumable results folder."""
from itertools import count
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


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


def main(entry, setup):
    # Only the parent runner supplies the entry point, freshly unpacked from
    # the hash-checked ZIP. Keep the kit's shared GPU lock and model cache.
    app = SimpleNamespace(**runpy.run_path(str(entry)))
    app.check_kit()
    import desktop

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
    desktop.main(app, ["reference", setup, "consent-v1"])


if __name__ == "__main__":
    if not sys.flags.isolated or len(sys.argv) != 3 or sys.argv[2] not in ("ask", "existing"):
        raise SystemExit(2)
    main(Path(sys.argv[1]), sys.argv[2])
