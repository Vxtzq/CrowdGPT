#!/usr/bin/env python3
"""One command to sign a CrowdGPT release:   python3 sign.py   [--key ~/release.pem]
Hashes client.py, client.html and every package file, writes docs/version.txt, signs it, and self-verifies. Asks for your passphrase once."""

import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "release"] + sys.argv[1:]
runpy.run_path(str(Path(__file__).resolve().parent / "scripts" / "sign_release.py"), run_name="__main__")
