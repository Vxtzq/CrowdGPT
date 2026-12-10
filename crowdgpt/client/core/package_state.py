"""Whether the client's files are those of the signed release: "release", "dev" or "unknown" (dev mode)."""
import hashlib, logging

from crowdgpt.client.core import launcher

log = logging.getLogger("client")


# Judged at every start, without the network, once the package is imported:
#   "release"  client.py, client.html and every package file have the hash that the signed manifest
#              of this version pins;
#   "dev"      at least one differs or is not pinned (DIFFERS names them). The files are used as they
#              are: this is what a checkout with local changes looks like, and nothing here repairs,
#              downloads or refuses anything;
#   "unknown"  no signed manifest of this version is on disk, so there is nothing to compare with.
# The manifest is the one the package was installed from, kept next to it by client.py
# (launcher.RELEASE_FILE), or the one a checkout or a fresh install (a git clone) has in docs/.
STATE, DIFFERS = "unknown", ()

def _local_release(base):
    """The signed manifest of this version found on disk, parsed, or None. Never raises.

    A file counts only if its signature verifies with the keys embedded in client.py. `expires` is
    not read: it stops an old release from being replayed as an update, and says nothing about
    files that are already installed.
    """
    for name in launcher._LOCAL_MANIFESTS:
        try:
            raw = (base / name).read_bytes()
            # A git checkout that converts line ends hands over CRLF; what was signed has LF.
            for manifest in dict.fromkeys((raw, raw.replace(b"\r\n", b"\n"))):
                m = launcher._parse_manifest(manifest)
                if m["version"] != launcher.CLIENT_VERSION: break            # of another release: not worth verifying
                if launcher._verify_manifest(manifest, (base / (name + ".sig")).read_text(encoding="ascii")): return m
        except Exception: continue
    return None

def _package_state(base):
    """("release" | "dev" | "unknown", files that differ from the signed manifest). Reads only."""
    try:
        m = _local_release(base)
        if m is None: return "unknown", ()
        differs = []
        for name, key in (("client.py", "sha256_clientpy"), ("client.html", "sha256_clienthtml"), *launcher._PACKAGE_PINS.items()):
            try: found = hashlib.sha256((base / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            except OSError: found = None
            if found is None or found != m.get(key, "").lower(): differs.append(name)
        return ("dev" if differs else "release"), tuple(differs)
    except Exception: return "unknown", ()

def _note_package_state(base=None):
    """Judge the files next to client.py and keep the result in STATE and DIFFERS; in dev mode, say so once."""
    global STATE, DIFFERS
    STATE, DIFFERS = _package_state(launcher.CLIENT_FILE.resolve().parent if base is None else base)
    if STATE == "dev":
        log.info(f"dev mode: {len(DIFFERS)} file(s) differ from the signed release {launcher.CLIENT_VERSION} "
                 f"({', '.join(DIFFERS[:3])}{', ...' if len(DIFFERS) > 3 else ''}); they are used as they are, "
                 f"and updates are offered, never installed unasked")
