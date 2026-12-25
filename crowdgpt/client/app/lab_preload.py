"""Optional installer step. Cache the signed client's pinned ZIP without running it."""
from pathlib import Path
import sys
import tempfile
import zipfile


def preload(package):
    cache = Path.home() / ".cache" / "crowdgpt-lab"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        package(Path(tmp), cache, lambda: None)


if __name__ == "__main__":
    if sys.argv[1:] != ["--cache-only"]:
        raise SystemExit(2)
    # The installer runs this helper in isolated mode in the new client venv.
    # Load only its adjacent stdlib-only runner. The ZIP is data, never an entry point.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from lab_runner import package

        preload(package)
    except (ImportError, OSError, ValueError, zipfile.BadZipFile):
        raise SystemExit(1) from None
