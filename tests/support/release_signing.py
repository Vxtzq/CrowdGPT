"""Sign a release manifest with a throwaway Ed25519 key, for tests of the client's signature checks.

Standard library only (RFC 8032, written for clarity, not speed, and not for real secrets): the
tests must be able to produce a manifest the client accepts once the test has put `PUBLIC_KEY`
in the client's `UPDATE_PUBKEYS`, without the `cryptography` package and without any real key.
"""
import base64
import hashlib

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
