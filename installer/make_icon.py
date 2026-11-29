#!/usr/bin/env python3
"""Write the multi-size app icon embedded in client.py to installer/build/crowdgpt.ico.

The Windows setup (installer/CrowdGPT.iss) uses it as SetupIconFile, so the
.exe carries the same icon as the client window and the shortcuts, without a
second copy of the artwork in the repository.

    python installer/make_icon.py            # -> installer/build/crowdgpt.ico
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    src = (ROOT / "client.py").read_text(encoding="utf-8")
    m = re.search(r'^_EMBEDDED_ICO_B64\s*=\s*"([A-Za-z0-9+/=]+)"', src, re.M)
    if not m:
        print("client.py has no _EMBEDDED_ICO_B64", file=sys.stderr)
        return 1
    data = base64.b64decode(m.group(1))
    if data[:4] != b"\x00\x00\x01\x00":
        print("embedded icon is not an ICO file", file=sys.stderr)
        return 1
    out = ROOT / "installer" / "build" / "crowdgpt.ico"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
