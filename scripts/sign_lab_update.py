"""Offline Lab signing for maintainers. Never imports the downloaded kit or publishes files.

From a reviewed CrowdGPT checkout, use the dedicated encrypted Ed25519 Lab PEM
and the cryptography package. Keep the key outside both repositories. Check
the source, ZIP and desktop v1 integration before signing.

    python -I scripts/sign_lab_update.py 4.15 /path/to/SENECA-Lab.zip --key /secure/lab.pem

Publish those exact ZIP bytes as SENECA-Lab.zip on seneca-lm/seneca-lm at
lab-v1.0.0-beta.4.15 first. Verify the public download, then commit ONLY the
resulting desktop-v1.json to the root of that repository's lab-updates branch.
Use the same version and identical ZIP to renew the 30-day signature. For a
fix or rollback, publish a higher version. A bridge change requires a client
release and a new channel. See lab_update.py for the exact URLs and policy.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import sign_release
from crowdgpt.client.app import lab_runner, lab_update


def sign(version, payload, key):
    digest = hashlib.sha256(payload).hexdigest()
    if lab_update.version_number(version) < lab_update.version_number(lab_update.PIN):
        raise ValueError("Older than the client fallback")
    if version == lab_update.PIN and digest != lab_runner.DIGEST:
        raise ValueError("The fallback version is immutable")
    with tempfile.TemporaryDirectory() as work:
        lab_runner.unpack(Path(work), payload, digest)
    if sign_release._pub_b64(key) not in lab_update.trusted_keys():
        raise ValueError("Use a trusted long-term Lab signing key")
    now = int(time.time())
    fields = dict(channel=lab_update.CHANNEL, version=version, sha256=digest, size=len(payload),
                  issued=now, expires=now + 30 * 86400)
    signature = base64.b64encode(key.sign(lab_update.message(fields))).decode("ascii")
    raw = (json.dumps(dict(signed=fields, signature=signature), indent=2) + "\n").encode("ascii")
    lab_update.verify(raw)
    return raw


def sign_archive(version, archive, key, out):
    """Use a key loaded by the operator's keystore or the encrypted PEM CLI."""
    src = sign_release.CLIENT.read_text(encoding="utf-8")
    verifier = sign_release._client_manifest_code(src)
    verifier.UPDATE_PUBKEYS = sign_release._embedded_keys(src)
    lab_update.launcher.bind(vars(verifier))
    with archive.open("rb") as f:
        payload = f.read(lab_update.MAX_PACKAGE + 1)
    raw = sign(version, payload, key)
    with out.open("xb") as f:
        f.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version")
    parser.add_argument("zip", type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("desktop-v1.json"))
    args = parser.parse_args()
    sign_archive(args.version, args.zip, sign_release._load(args.key), args.out)
    print("Signed and verified", args.out, "for", lab_update.RELEASE.format(args.version))


if __name__ == "__main__":
    main()
