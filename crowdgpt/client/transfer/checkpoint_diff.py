"""Bounded, one-hop BF16 checkpoint reconstruction. No tensor or pickle deserialization."""
import hashlib
import os
from pathlib import Path
import re
import struct
import tempfile
import zlib

CODEC = "xor-zlib-v1"
BLOCK = 256 * 1024
MAX_BYTES = 4 * 1024**3


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise KeyboardInterrupt("Stop requested")


def digest(path, stop):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            check_stop(stop)
            sha.update(chunk)
    return sha.hexdigest()


def validate(meta, role, revision, repo, target_hash, size, step):
    """The coordinator pins the target independently. Never accept a path or URL from a patch."""
    if (not isinstance(meta, dict) or meta.get("codec") != CODEC or type(meta.get("patchOnly")) is not bool
            or role not in ("model", "engram") or not isinstance(meta.get("files"), dict)
            or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*/[a-zA-Z0-9_][a-zA-Z0-9_.-]*", repo)
            or not re.fullmatch("[a-f0-9]{40}", revision)
            or not re.fullmatch("[a-f0-9]{40}", meta.get("baseRevision", ""))
            or meta["baseRevision"] == revision or type(step) is not int
            or type(meta.get("step")) is not int or meta["step"] != step
            or type(meta.get("baseStep")) is not int or not 0 <= meta["baseStep"] < step):
        raise ValueError("Invalid checkpoint diff")
    row = meta["files"].get(role)
    if (not isinstance(row, dict) or row.get("targetSha256") != target_hash
            or any(not re.fullmatch("[a-f0-9]{64}", row.get(k, "")) for k in
                   ("targetSha256", "baseSha256", "patchSha256"))
            or row["baseSha256"] == target_hash or type(size) is not int or not 0 < size <= MAX_BYTES
            or type(row.get("size")) is not int or row["size"] != size
            or type(row.get("patchSize")) is not int or not 0 < row["patchSize"] * 10 <= size * 9):
        raise ValueError("Incompatible checkpoint diff")
    return row


def _read(stream, n):
    buf = stream.read(n)
    if len(buf) != n:
        raise ValueError("Short checkpoint diff")
    return buf


def reconstruct(base, patch, dest, row, stop):
    """Caller owns the destination lock. Only expose a completely verified file."""
    size = row["size"]
    if base.stat().st_size != size or patch.stat().st_size != row["patchSize"]:
        raise ValueError("Checkpoint diff size mismatch")
    old, new, delta = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".rebuild-") as tmp:
        staged = Path(tmp)/"weights"
        with base.open("rb") as a, patch.open("rb") as b, staged.open("xb") as out:
            for offset in range(0, size, BLOCK):
                check_stop(stop)
                n = min(BLOCK, size-offset)
                before = _read(a, n)
                header = _read(b, 4)
                length, = struct.unpack("<I", header)
                if not 0 < length <= BLOCK + 1024:
                    raise ValueError("Invalid checkpoint frame")
                part = _read(b, length)
                decoder = zlib.decompressobj()
                diff = decoder.decompress(part, n+1)
                if len(diff) != n or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                    raise ValueError("Invalid checkpoint block")
                after = (int.from_bytes(before, "little") ^ int.from_bytes(diff, "little")).to_bytes(n, "little")
                old.update(before)
                new.update(after)
                delta.update(header)
                delta.update(part)
                out.write(after)
            if a.read(1) or b.read(1) or (old.hexdigest(), new.hexdigest(), delta.hexdigest()) != (
                    row["baseSha256"], row["targetSha256"], row["patchSha256"]):
                raise ValueError("Checkpoint diff verification failed")
        check_stop(stop)
        os.replace(staged, dest)
