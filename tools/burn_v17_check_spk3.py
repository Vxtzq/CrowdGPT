"""Verify the deterministic Rust test vector using the SPK3 server draft."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="Checkout of CrowdGPT-Server with draft 112")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("block", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.server.resolve()))
    import krum_stream
    import spk3

    raw = args.block.read_bytes()
    lengths = json.loads(args.fixture.read_text())["lengths"]
    assert len(raw) == spk3.block_bytes() == 94_836_356
    spans, controls, scale = spk3.unpack(raw, spk3.MODEL)
    assert scale == 1 and len(spans) == 124 and len(controls) == 151_441
    ix, val = krum_stream._parse_sparse(raw, spk3.MODEL)
    ix, val = ix.numpy(), val.numpy()
    assert len(ix) == 41_457_553 and np.all(ix[1:] > ix[:-1]) and ix[-1] < spk3.MODEL
    offset = total = 0
    gate = None
    for i, n in enumerate(lengths):
        lo, hi = ix.searchsorted([offset, offset + n])
        if n <= 6144:
            np.testing.assert_array_equal(ix[lo:hi], np.arange(offset, offset + n))
            expected = np.float32(i + 1) * np.float32(1e-9)
            np.testing.assert_array_equal(val[lo:hi], np.full(n, expected, np.float32))
            if offset == 660_262_288:
                gate = val[lo].item()
                assert gate == expected and n == 1
            total += n
        else:
            assert hi > lo
            assert np.all(val[lo:hi] == np.float32(1 / 4096))
        offset += n
    assert total == 151_441 and offset == spk3.MODEL and gate is not None
    print(json.dumps(dict(bytes=len(raw), entries=len(ix), controls=total, gate=gate, scale=scale)))


if __name__ == "__main__":
    main()
