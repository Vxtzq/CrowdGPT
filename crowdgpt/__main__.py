"""`crowdgpt` on the command line (and `python -m crowdgpt`): run client.py.

client.py, next to this package, is the entry point: it checks the package against the signed
release and owns the self-update. This runs it exactly as `python client.py` would, with the same
arguments, so the command works from any directory once the checkout is installed (`uv sync`).
"""
import runpy
import sys
from pathlib import Path


def main():
    client = Path(__file__).resolve().parent.parent / "client.py"
    if not client.is_file():
        sys.exit(f"client.py not found next to the crowdgpt package ({client}). "
                 "Run from a checkout installed in editable mode (uv sync, or pip install -e .).")
    sys.argv[0] = str(client)
    runpy.run_path(str(client), run_name="__main__")


if __name__ == "__main__":
    main()
