"""Signed SENECA desktop packages. Only the CrowdGPT release can change trust or protocol."""
import hashlib
import json
import logging
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import urllib.request
from contextlib import closing

from crowdgpt.client.core import launcher

CHANNEL = "seneca-lab-desktop-v1"
FEED = "https://raw.githubusercontent.com/seneca-lm/seneca-lm/lab-updates/desktop-v1.json"
RELEASE = "https://github.com/seneca-lm/seneca-lm/releases/download/lab-v1.0.0-beta.{}/SENECA-Lab.zip"
MAX_DESCRIPTOR = 4096
MAX_PACKAGE = 8 * 1024**2
PIN = "4.17"
# Ed25519 for SENECA desktop v1 only. A signed client release controls delegation.
LAB_PUBKEY = "4W+Xtc2j2Ww00bjH+BSuK0Qf4ulW5SXzPxn9BdynI0A="
log = logging.getLogger(__name__)


def trusted_keys():
    # Keep the channel disabled in builds without a permanent release key.
    # Temporary keys cannot authorise an independently cached Lab.
    temporary = launcher.UPDATE_PUBKEY_EXPIRES
    permanent = tuple(k for k in launcher.UPDATE_PUBKEYS if k not in temporary)
    if not permanent or LAB_PUBKEY in temporary:
        return permanent
    return (*permanent, LAB_PUBKEY)


def message(fields):
    return b"SENECA Lab desktop update v1\n" + json.dumps(
        fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def version_number(version):
    if not isinstance(version, str) or not re.fullmatch(r"[1-9][0-9]{0,2}\.(?:0|[1-9][0-9]{0,4})", version):
        raise ValueError("Invalid Lab version")
    major, minor = map(int, version.split("."))
    return major * 100000 + minor


def verify(raw, *, installed=False):
    if len(raw) > MAX_DESCRIPTOR:
        raise ValueError("Oversized Lab manifest")
    envelope = json.loads(raw.decode("ascii"))
    if not isinstance(envelope, dict) or set(envelope) != {"signed", "signature"}:
        raise ValueError("Invalid Lab envelope")
    fields = envelope["signed"]
    if not isinstance(fields, dict) or set(fields) != {
            "channel", "version", "size", "sha256", "issued", "expires"}:
        raise ValueError("Invalid Lab manifest")
    if (fields["channel"] != CHANNEL or version_number(fields["version"]) < version_number(PIN)
            or not isinstance(fields["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", fields["sha256"])
            or any(type(fields[k]) is not int for k in ("size", "issued", "expires"))
            or not 0 < fields["size"] <= MAX_PACKAGE
            or not 0 < fields["expires"] - fields["issued"] <= 90 * 86400):
        raise ValueError("Unsupported Lab release")
    # Expiry prevents fresh installs from stale metadata. Offline reuse still
    # requires a valid signature and the exact previously installed bytes.
    if not installed and not fields["issued"] - 300 <= time.time() < fields["expires"]:
        raise ValueError("Lab metadata outside its validity window")
    if not isinstance(envelope["signature"], str) or not launcher._verify_manifest(
            message(fields), envelope["signature"], trusted_keys()):
        raise ValueError("Untrusted Lab release")
    return fields


def fetch(url, limit, timeout, check):
    check()
    deadline = time.monotonic() + timeout
    data = bytearray()
    with urllib.request.urlopen(url, timeout=timeout) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("Expected HTTPS")
        while len(data) <= limit:
            check()
            if time.monotonic() >= deadline:
                raise TimeoutError("Lab download timed out")
            chunk = response.read(min(128 * 1024, limit + 1 - len(data)))
            if not chunk:
                return bytes(data)
            data.extend(chunk)
    raise ValueError("Oversized Lab download")


def _save(db, number, descriptor, payload):
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT number, descriptor FROM kits ORDER BY number DESC LIMIT 1").fetchone()
        if row and row[0] >= number:
            if row[0] > number or verify(row[1], installed=True)["sha256"] != verify(descriptor)["sha256"]:
                raise ValueError("Lab cache changed during download")
        db.execute("INSERT OR REPLACE INTO kits VALUES (?, ?, ?)", (number, descriptor, payload))
        db.execute("DELETE FROM kits WHERE number NOT IN (SELECT number FROM kits ORDER BY number DESC LIMIT 2)")


def _select(db, folder, check, unpack, probe, pin_digest):
    db.execute("CREATE TABLE IF NOT EXISTS kits(number INTEGER PRIMARY KEY, descriptor BLOB, payload BLOB)")
    rows = db.execute("SELECT number, descriptor, payload FROM kits WHERE length(descriptor)<=? "
                      "AND length(payload)<=? ORDER BY number DESC LIMIT 2",
                      (MAX_DESCRIPTOR, MAX_PACKAGE)).fetchall()
    highest = db.execute("SELECT MAX(number) FROM kits").fetchone()[0] or version_number(PIN)

    # A failed extraction must never leave files in the next candidate's import path.
    def prepare(fields, data):
        check()
        if len(data) != fields["size"]:
            raise ValueError("Truncated Lab package")
        entry = unpack(Path(tempfile.mkdtemp(dir=folder)), data, fields["sha256"])
        check()
        probe(entry, check)
        check()
        return entry

    fallback = False
    try:
        raw = fetch(FEED, MAX_DESCRIPTOR, 5, check)
        fields = verify(raw)
        version = fields["version"]
        number = version_number(version)
        if number < highest or (version == PIN and fields["sha256"] != pin_digest):
            raise ValueError("Lab rollback or changed pin")
        repair = False
        if number == highest and version != PIN:
            if not rows or rows[0][0] != highest or verify(rows[0][1], installed=True)["sha256"] != fields["sha256"]:
                raise ValueError("Changed Lab release")
            repair = hashlib.sha256(rows[0][2]).hexdigest() != fields["sha256"]
        if number > highest or repair:
            data = fetch(RELEASE.format(version), fields["size"], 20, check)
            entry = prepare(fields, data)
            _save(db, number, raw, data)
            return entry, version, False
    except InterruptedError:
        raise
    except Exception as exc:
        # Keep network, archive and child failures away from the task runner.
        log.warning("SENECA update unavailable (%s)", type(exc).__name__)
        fallback = True

    for number, descriptor, data in rows:
        try:
            fields = verify(descriptor, installed=True)
            # A signed download may become the next client's built-in fallback.
            # Keep the verified offline copy only when its digest matches the pin.
            if (version_number(fields["version"]) != number
                    or (fields["version"] == PIN and fields["sha256"] != pin_digest)):
                raise ValueError("Mismatched installed version")
            return prepare(fields, data), fields["version"], fallback or number != highest
        except InterruptedError:
            raise
        except Exception as exc:
            log.warning("SENECA cached package unavailable (%s)", type(exc).__name__)
            fallback = True
    return None, PIN, fallback or highest > version_number(PIN)


def select(folder, cache, check, unpack, probe, pin_digest):
    if not trusted_keys():
        return None, PIN, False
    try:
        with closing(sqlite3.connect(cache / "desktop-v1.sqlite3", timeout=2)) as db:
            return _select(db, folder, check, unpack, probe, pin_digest)
    except InterruptedError:
        raise
    except (OSError, sqlite3.Error) as exc:
        log.warning("SENECA cache unavailable (%s)", type(exc).__name__)
        return None, PIN, True
