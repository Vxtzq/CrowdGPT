"""Sign a release manifest with a throwaway Ed25519 key, for tests of the client's signature checks.

Standard library only (RFC 8032, written for clarity, not speed, and not for real secrets): the
tests must be able to produce a manifest the client accepts once the test has put `PUBLIC_KEY`
in the client's `UPDATE_PUBKEYS`, without the `cryptography` package and without any real key.
"""
import base64
import hashlib
from pathlib import Path

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_GY = 4 * pow(5, _P - 2, _P) % _P
_GX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
_G = (_GX, _GY, 1, _GX * _GY % _P)


def _add(p, q):
    a = (p[1] - p[0]) * (q[1] - q[0]) % _P
    b = (p[1] + p[0]) * (q[1] + q[0]) % _P
    c = 2 * p[3] * q[3] * _D % _P
    d = 2 * p[2] * q[2] % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _mul(s, p):
    r = (0, 1, 1, 0)
    while s > 0:
        if s & 1: r = _add(r, p)
        p = _add(p, p)
        s >>= 1
    return r


def _encode(p):
    zinv = pow(p[2], _P - 2, _P)
    x, y = p[0] * zinv % _P, p[1] * zinv % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _expand(seed):
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a = (a & ((1 << 254) - 8)) | (1 << 254)
    return a, h[32:]


def public_key(seed):
    """Base64 public key of the 32-byte `seed`, in the form `UPDATE_PUBKEYS` holds."""
    return base64.b64encode(_encode(_mul(_expand(seed)[0], _G))).decode()


def sign(seed, message):
    """Base64 signature of `message`, in the form of docs/version.txt.sig."""
    a, prefix = _expand(seed)
    pub = _encode(_mul(a, _G))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    big_r = _encode(_mul(r, _G))
    k = int.from_bytes(hashlib.sha512(big_r + pub + message).digest(), "little") % _L
    return base64.b64encode(big_r + ((r + k * a) % _L).to_bytes(32, "little")).decode()


SEED = hashlib.sha256(b"crowdgpt tests: throwaway release key").digest()
PUBLIC_KEY = public_key(SEED)
OTHER_SEED = hashlib.sha256(b"crowdgpt tests: a key the client does not know").digest()


def signed_release(client, version, pins, hash_py="a" * 64, hash_html="b" * 64, seed=SEED, commit=None):
    """Make `client` hold a signed manifest of `version` as `_fetch_remote_version` would, and return
    what that function returns. `pins` maps package file names to their sha256.

    For a fake `_fetch_remote_version` in tests: `_save_release` then keeps this manifest next to the
    package, which is how the next start knows the package is this version's. The client must trust
    `PUBLIC_KEY` (patch `UPDATE_PUBKEYS`) for the kept manifest to count.
    """
    manifest = manifest_bytes(client, version, pins, hash_py, hash_html, commit)
    client._REMOTE_EXTRA.clear(); client._REMOTE_EXTRA.update(pins); client._REMOTE_ROOTS[:] = ROOTS
    client._REMOTE_MANIFEST[:] = [manifest, sign(seed, manifest)]
    return version, hash_py, hash_html


def _setting(name):
    """A tuple that scripts/sign_release.py declares, read from the script itself."""
    return tuple(__import__("ast").literal_eval(next(
        l.split("=", 1)[1].strip() for l in (Path(__file__).resolve().parents[2] / "scripts" / "sign_release.py")
        .read_text(encoding="utf-8").splitlines() if l.startswith(f"{name} = "))))


# The root folders and single files a release made by scripts/sign_release.py has.
ROOTS, FILES = _setting("ROOTS"), _setting("FILES")


def manifest_bytes(client, version, pins, hash_py="a" * 64, hash_html="b" * 64, commit=None):
    """A manifest as scripts/sign_release.py writes it; `commit` is the `commit:` line's value, left out when None."""
    lines = [version, f"sha256_clientpy: {hash_py}", f"sha256_clienthtml: {hash_html}"]
    lines += ([f"commit: {commit}"] if commit is not None else [])
    lines += [f"root: {r}" for r in ROOTS] + [f"file {name}: {h}" for name, h in pins.items()]
    return ("\n".join(lines) + "\n").encode()


def release_files(client):
    """The files of a release made from this checkout: everything in ROOTS, and FILES."""
    from support.client_files import REPO
    return tuple(sorted(client._signed_files_on_disk(REPO, ROOTS) | set(FILES)))


def keep_release(client, home, version, pins, seed=SEED, name=None, commit=None):
    """Write the signed manifest an install of `version` keeps next to its package (crowdgpt/release.txt),
    or, with `name=client.PENDING_FILE`, the one an update hands over to the new client.py."""
    name = name or client.RELEASE_FILE
    manifest = manifest_bytes(client, version, pins, commit=commit)
    target = home / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(manifest)
    (home / (name + ".sig")).write_text(sign(seed, manifest) + "\n", encoding="ascii")


def kept_version(client, home):
    """Version of the signed manifest of this client's version on disk in `home`, or None."""
    m = client._local_release(home)
    return m["version"] if m else None
