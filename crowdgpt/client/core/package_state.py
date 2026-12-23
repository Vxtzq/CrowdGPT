"""Whether the client's files are those of the signed release: "release", "dev" or "unknown" (dev mode)."""

import logging

from crowdgpt.client.core import launcher

log = logging.getLogger("client")


# Judged at every start, without the network, once the package is imported:
#   "release"  client.py, client.html and every file the signed manifest of this version lists have
#              its hash, and the manifest's root folders hold no other file;
#   "dev"      at least one differs, is missing or is not listed (DIFFERS names them). The files are
#              used as they are: this is what a checkout with local changes looks like, and nothing
#              here repairs, downloads or refuses anything;
#   "unknown"  no signed manifest of this version is on disk, so there is nothing to compare with.
# The manifest is the one the package was installed from, kept next to it by client.py
# (launcher.RELEASE_FILE), or the one a checkout or a fresh install (a git clone) has in docs/;
# client.py's `_local_release` finds it and checks its signature.
STATE, DIFFERS = "unknown", ()


def _package_state(base):
    """("release" | "dev" | "unknown", files that differ from the signed manifest). Reads only."""
    try:
        m = launcher._local_release(base)
        if m is None:
            return "unknown", ()
        signed = {
            "client.py": m.get("sha256_clientpy", "").lower(),
            "client.html": m.get("sha256_clienthtml", "").lower(),
            **m["files"],
        }
        differs = [name for name, h in signed.items() if launcher._file_hash(base / name) != h]
        differs += sorted(
            launcher._signed_files_on_disk(base, m["roots"]) - set(signed)
        )  # added: no release lists them
        return ("dev" if differs else "release"), tuple(differs)
    except Exception:
        return "unknown", ()


def _note_package_state(base=None):
    """Judge the files next to client.py and keep the result in STATE and DIFFERS; in dev mode, say so once."""
    global STATE, DIFFERS
    STATE, DIFFERS = _package_state(launcher.CLIENT_FILE.resolve().parent if base is None else base)
    if STATE == "dev":
        log.info(
            f"dev mode: {len(DIFFERS)} file(s) differ from the signed release {launcher.CLIENT_VERSION} "
            f"({', '.join(DIFFERS[:3])}{', ...' if len(DIFFERS) > 3 else ''}); they are used as they are, "
            f"and updates are offered, never installed unasked"
        )
