#!/usr/bin/env python3
"""Offline release signing for CrowdGPT's auto-updater.   Dev-machine tool: clients never run this.

    python scripts/sign_release.py gen-key --out ~/secure/crowdgpt_release.pem     # once; prints the line for client.py
    python scripts/sign_release.py release                                         # every release: hash + sign + self-check
    python scripts/sign_release.py verify                                          # re-check what you are about to push
(`release` uses ~/release.pem unless you pass --key.  Asks for the passphrase once.)

`release` reads CLIENT_VERSION, hashes client.py, client.html and every file under ROOTS (below), writes
docs/version.txt (line 1 = version, then sha256_clientpy:, sha256_clienthtml:, one `root:` line per root, one
`file <path>:` line per file, then the crowdgpt-rs lines below) and signs those exact bytes into docs/version.txt.sig. The manifest is
the whole definition of a release: what a client fetches, and where an unlisted file makes a development
build. client.py names no path of it. `release` commits and pushes nothing: you commit the release files and
the manifest together on `main`, then push `main` and that same commit to `release` in one atomic push
(`git push --atomic origin main main:release`: both refs or neither, so `release` never lags behind
`main`'s release commit), the branch clients download from (see
docs/guides/release-signing.md). A release file deleted or renamed since HEAD (staged or not) is part of the
release: it is left out of the manifest, and you commit its removal with the rest. A file git would store
with CRLF line ends is refused: clients hash the bytes they download, which must be the bytes signed.
crowdgpt-rs: the binaries the CI built from HEAD's crowdgpt_rs/ (prerelease `crowdgpt-rs`, one per platform and
code tree) are downloaded and hashed here, and the manifest names the tree (`crowdgpt-rs: <tree>`) and each hash
(`crowdgpt-rs linux-x86_64: <sha256>`, `crowdgpt-rs macos-aarch64: <sha256>`). Clients fetch the binary of their
platform and run it only when it has that hash. `release` stops while crowdgpt_rs/ has changes not committed or a
binary of that tree is not published yet (push main and wait for the crowdgpt-rs workflow); `--without-crowdgpt-rs`
signs without these lines, and every client then keeps the crowdgpt-rs it has.
Needs:  pip install cryptography      (not a client dependency)
"""

import argparse
import base64
import datetime
import getpass
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIENT, HTML = ROOT / "client.py", ROOT / "client.html"
VERSION_TXT, SIG = ROOT / "docs" / "version.txt", ROOT / "docs" / "version.txt.sig"
# What a release is made of, besides client.py and client.html. ROOTS are folders the release owns
# whole: every file in them is signed, and a client treats any other file found there as a change
# (`root:` lines). FILES are single files signed as well, outside those folders. The rest of crowdgpt/
# (ng, hivemind, research) is not client code.
ROOTS = ("crowdgpt/client/",)
FILES = ("crowdgpt/__init__.py", "crowdgpt/__main__.py")
# crowdgpt-rs: where the CI publishes a binary per code tree and platform (.github/workflows/crowdgpt-rs.yml).
RS_DIR = "crowdgpt_rs"
RS_RELEASE_URL = "https://github.com/Vxtzq/CrowdGPT/releases/download/crowdgpt-rs/"
RS_PLATFORMS = ("linux-x86_64", "macos-aarch64")
RS_MAX_BYTES = 256 * 1024 * 1024


def _crypto():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

        return serialization, Ed25519PrivateKey, Ed25519PublicKey
    except ImportError:
        sys.exit("This tool needs the 'cryptography' package:  pip install cryptography")


def _pub_b64(priv):
    ser, *_ = _crypto()
    return base64.b64encode(priv.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).decode()


def _client_bytes(path=CLIENT):
    """A file of the working tree as a client compares its own copy with the manifest (client.py `_file_hash`):
    with the line ends of a Windows checkout not counted. These are the bytes clients download too, because
    `release` refuses a file git would store with CRLF (`_crlf_in_release`), so the stored file has no CR to drop."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def _client_manifest_code(src: str):
    """client.py's own manifest code (constants, Ed25519, parsing), run without importing the client."""
    import types

    mod = types.ModuleType("client_verify")
    mod.__dict__.update(base64=base64, hashlib=hashlib, datetime=datetime, re=re, UPDATE_PUBKEYS=[])
    # Found by the assignment, not its spacing: a formatter writes `2 ** 255` as `2**255`.
    start, end = re.search(r"^_ED_P\s*=", src, re.MULTILINE).start(), src.index("def _fetch_remote_version")
    exec(src[start:end], mod.__dict__)
    return mod


def _release_files(mod, roots=ROOTS, files=FILES):
    """Every file in the folders `roots`, as client.py's own code finds them, plus `files`; sorted. Stops
    when one of them is missing, or when a folder holds a file git does not track: what is signed must be
    what is pushed. A tracked file that is gone from the working tree (deleted, or renamed away) is not a
    stop: its removal belongs to the release (`_deleted_release_files`)."""
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        sys.exit(f"STOP: missing here: {', '.join(missing)}.")
    on_disk = mod._signed_files_on_disk(ROOT, roots) | set(files)
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *roots, *files], cwd=ROOT, capture_output=True, check=True
    ).stdout
    tracked = {f for f in out.decode().split("\0") if f and not mod._UNSIGNED.search(f)}
    bad = sorted(f for f in on_disk | tracked if not mod._signed_path(f))
    if bad:
        sys.exit(f"STOP: a client would refuse these paths: {', '.join(bad)}. Rename them.")
    if on_disk - tracked:
        sys.exit(
            f"STOP: not tracked by git, so not pushed with the release: {', '.join(sorted(on_disk - tracked))}. "
            "Commit or remove them."
        )
    return sorted(on_disk)


def _git(*args, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=check)


def _deleted_release_files(on_disk, roots=ROOTS, files=FILES):
    """Release files that HEAD holds and the working tree no longer has: deleted (staged or not) or renamed away.
    They are not in the manifest; the commit of the release must remove them, which `release` only reminds of."""
    try:
        out = _git("ls-tree", "-r", "-z", "--name-only", "HEAD", "--", *roots, *files).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        return []  # no HEAD yet: nothing to remove
    return sorted(f for f in out.split("\0") if f and f not in on_disk)


def _crlf_in_release(paths):
    """The `paths` that `git add` would store with CRLF line ends, tried in a throw-away index (the real one is
    not touched). Clients hash the bytes they download but compare their local copy with the
    line ends of a Windows checkout not counted, so a file stored with CRLF can never be both signed and recognised."""
    with tempfile.TemporaryDirectory(prefix="crowdgpt-index-") as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}

        def run(*args):
            return subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, check=True).stdout.decode()

        try:
            run("read-tree", "HEAD")
            run("add", "--", *paths)
            listing = run("ls-files", "--eol", "--", *paths).splitlines()
        except (OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"STOP: git failed: {getattr(e, 'stderr', b'').decode().strip() or e}")
    return sorted(l.split("\t", 1)[1] for l in listing if l.split()[0] in ("i/crlf", "i/mixed"))


def _rs_tree():
    """The git tree of crowdgpt_rs/ at HEAD (the CI names its binaries after it), or None when HEAD has no such
    folder. Stops when crowdgpt_rs/ has changes git has not committed: what is signed must be what was built."""
    found = _git("rev-parse", "--verify", "-q", f"HEAD:{RS_DIR}", check=False)
    if found.returncode:
        return None
    if _git("status", "--porcelain", "--untracked-files=all", "--", RS_DIR).stdout.strip():
        sys.exit(
            f"STOP: {RS_DIR}/ has changes that are not committed. The crowdgpt-rs binaries are built from "
            "committed code: commit them (and push main so the CI builds them), or undo them."
        )
    return found.stdout.decode().strip()


def _download(url):
    import urllib.request

    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "crowdgpt-sign-release"}), timeout=120
    ) as r:
        data = r.read(RS_MAX_BYTES + 1)
    if len(data) > RS_MAX_BYTES:
        raise ValueError(f"larger than {RS_MAX_BYTES} bytes")
    return data


def _rs_lines(tree, fetch=None):
    """The manifest lines for crowdgpt-rs: the tree, and the sha256 of each platform's binary, hashed here from the
    published file itself (never from its .sha256). Stops when one is missing."""
    lines = [f"crowdgpt-rs: {tree}"]
    for plat in RS_PLATFORMS:
        name = f"crowdgpt-rs-{tree[:12]}-{plat}"
        try:
            data = (fetch or _download)(RS_RELEASE_URL + name)
        except Exception as e:  # noqa: BLE001 - report any download failure and stop
            sys.exit(
                f"STOP: {name} could not be downloaded ({e}). The crowdgpt-rs workflow publishes it once main "
                "holds this crowdgpt_rs/: push main, wait for the workflow, then run `release` again. "
                "`--without-crowdgpt-rs` signs without crowdgpt-rs, and clients keep the one they have."
            )
        if len(data) < 1_000_000:
            sys.exit(f"STOP: {name} is only {len(data)} bytes, which is not a crowdgpt-rs binary.")
        lines.append(f"crowdgpt-rs {plat}: {hashlib.sha256(data).hexdigest()}")
        print(f"crowdgpt-rs {plat}: {name}, {len(data)} bytes")
    return lines


def _client_version(code: bytes):
    m = re.search(rb'^CLIENT_VERSION\s*=\s*["\']([^"\']+)["\']', code, re.MULTILINE)
    if not m:
        sys.exit("CLIENT_VERSION not found in client.py")
    return m.group(1).decode()


def cmd_gen_key(a):
    ser, Priv, _ = _crypto()
    out = Path(a.out).expanduser()
    if out.exists():
        sys.exit(f"{out} already exists; refusing to overwrite a signing key.")
    pw = getpass.getpass("Passphrase to encrypt the private key (do not leave empty): ").encode()
    if not pw or getpass.getpass("Repeat: ").encode() != pw:
        sys.exit("Empty or mismatching passphrase.")
    priv = Priv.generate()
    out.write_bytes(priv.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.BestAvailableEncryption(pw)))
    out.chmod(0o600)
    print(f"Private key written to {out}  (keep it OFFLINE, back it up; never commit it).")
    print("Public key line for client.py  UPDATE_PUBKEYS = [ ... ]:\n")
    print(f'    "{_pub_b64(priv)}",')


def _load(path):
    ser, *_ = _crypto()
    pw = getpass.getpass("Key passphrase: ").encode()
    return ser.load_pem_private_key(Path(path).expanduser().read_bytes(), pw)


def _embedded_keys(src):
    try:
        start = src.index("UPDATE_PUBKEYS")
    except ValueError:
        sys.exit(
            "ERROR: 'UPDATE_PUBKEYS' marker not found in client.py — "
            "update scripts/sign_release.py to match the client."
        )
    try:
        lb = src.index("[", start)
        rb = src.index("]", lb)
    except ValueError:
        sys.exit("ERROR: could not find UPDATE_PUBKEYS list boundaries in client.py")
    body = src[lb + 1 : rb]
    # tolerate a missing trailing comma on the last entry
    return set(re.findall(r'"([A-Za-z0-9+/=]{44})",?', body))


def cmd_release(a):
    code = _client_bytes()
    version = _client_version(code)
    if not HTML.exists():
        sys.exit("client.html not found: the client updates both files, so both hashes are required.")
    files = _release_files(_client_manifest_code(code.decode("utf-8")))  # ROOTS and FILES
    paths = ["client.py", "client.html", *files]
    crlf = _crlf_in_release(paths)  # refuse before the passphrase is asked for
    if crlf:
        sys.exit(
            f"STOP: these would be committed with CRLF line ends: {', '.join(crlf)}. Clients download the committed bytes and "
            "hash them as they are, but compare their own copy with CRLF not counted, so the file could not be both signed "
            "and recognised. Convert them to LF (the repository's .gitattributes does it on `git add`)."
        )
    gone = _deleted_release_files(set(paths))  # removed or renamed away since HEAD: part of this release
    if gone:
        print(f"NOTE: removed since HEAD, so left out of the release: {', '.join(gone)}. Commit their removal with it.")
    rs = []
    if getattr(a, "without_crowdgpt_rs", False):
        print("NOTE: signed without crowdgpt-rs; every client keeps the crowdgpt-rs it has.")
    else:
        tree = _rs_tree()
        if tree is not None:
            rs = _rs_lines(tree)  # also before the passphrase
    priv = _load(a.key)
    if _pub_b64(priv) not in _embedded_keys(CLIENT.read_text(encoding="utf-8")):
        sys.exit(
            "STOP: this key's public half is NOT in UPDATE_PUBKEYS in client.py, so clients would reject "
            f"the release.\nIts public key is: {_pub_b64(priv)}"
        )
    lines = [
        version,
        f"sha256_clientpy: {hashlib.sha256(code).hexdigest()}",
        f"sha256_clienthtml: {hashlib.sha256(_client_bytes(HTML)).hexdigest()}",
    ]
    # An install that updates from an older client receives client.py alone and fetches the rest,
    # exactly the files listed here, each against its hash; a start judges release or dev by them.
    lines += [f"root: {r}" for r in ROOTS]
    for fname in files:
        lines.append(f"file {fname}: {hashlib.sha256(_client_bytes(ROOT / fname)).hexdigest()}")
    lines += rs
    manifest = ("\n".join(lines) + "\n").encode()
    sig = base64.b64encode(priv.sign(manifest)).decode() + "\n"
    VERSION_TXT.write_bytes(manifest)
    SIG.write_text(sig, encoding="ascii", newline="\n")
    print(f"Signed release {version}\n{manifest.decode()}")
    print(f"signing key: {_pub_b64(priv)}")
    cmd_verify(a)  # prove a real client would accept it before you push
    print(
        "Now, on `main`: git add -A client.py client.html crowdgpt docs/version.txt docs/version.txt.sig && "
        f'git commit -m "Release {version}" && git push --atomic origin main main:release '
        "(one push: main and a fast-forward of release to that commit; nothing else is ever pushed to `release`)."
    )


def cmd_verify(a):
    """Verify with the client's own code path, so a green result means a real client would accept it."""
    src = CLIENT.read_text(encoding="utf-8")
    mod = _client_manifest_code(src)
    keys = _embedded_keys(src)
    if not keys:
        sys.exit("FAIL: UPDATE_PUBKEYS in client.py is empty.")
    manifest, sig = VERSION_TXT.read_bytes(), SIG.read_text()
    if not mod._verify_manifest(manifest, sig, keys):
        sys.exit("FAIL: docs/version.txt.sig does not verify against the keys in client.py.")
    m = mod._parse_manifest(manifest)
    if hashlib.sha256(_client_bytes()).hexdigest() != m.get("sha256_clientpy") or hashlib.sha256(
        _client_bytes(HTML)
    ).hexdigest() != m.get("sha256_clienthtml"):
        sys.exit("FAIL: client.py/client.html changed after signing (hash mismatch). Run `release` again.")
    # The manifest's own root folders, as a client reads them, and its files outside them.
    alone = [f for f in m["files"] if not any(f.startswith(r) for r in m["roots"])]
    files = _release_files(mod, m["roots"], alone)
    if set(m["roots"]) != set(ROOTS) or set(alone) != set(FILES):
        print("NOTE: the manifest's root folders or single files differ from ROOTS and FILES in this script.")
    if set(files) != set(m["files"]):
        sys.exit(
            f"FAIL: the manifest and the folder list different files ({', '.join(sorted(set(files) ^ set(m['files'])))}). "
            "Run `release` again."
        )
    for fname, want in m["files"].items():
        if hashlib.sha256(_client_bytes(ROOT / fname)).hexdigest() != want:
            sys.exit(f"FAIL: {fname} changed after signing (hash mismatch). Run `release` again.")
    print(f"OK: {len(files)} files listed and matching")
    if m.get("crowdgpt-rs"):
        hashes = [m.get(f"crowdgpt-rs {p}", "") for p in RS_PLATFORMS]
        if not all(mod._is_sha256(h) for h in hashes):
            sys.exit(
                "FAIL: the manifest names a crowdgpt-rs tree without a valid hash for every platform. Run `release` again."
            )
        found = _git("rev-parse", "--verify", "-q", f"HEAD:{RS_DIR}", check=False)
        if not found.returncode and found.stdout.decode().strip() != m["crowdgpt-rs"]:
            sys.exit(
                f"FAIL: the manifest names crowdgpt-rs tree {m['crowdgpt-rs'][:12]}, but HEAD's {RS_DIR}/ is "
                f"{found.stdout.decode().strip()[:12]}. Run `release` again."
            )
        print(f"OK: crowdgpt-rs {m['crowdgpt-rs'][:12]} for {', '.join(RS_PLATFORMS)}")
    elif not _git("rev-parse", "--verify", "-q", f"HEAD:{RS_DIR}", check=False).returncode:
        print("NOTE: no crowdgpt-rs lines; clients keep the crowdgpt-rs they have.")
    if m["version"] != _client_version(_client_bytes()):
        sys.exit("FAIL: version.txt and CLIENT_VERSION disagree.")
    print(f"OK: release {m['version']} verifies under the keys embedded in client.py.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-key")
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_gen_key)
    r = sub.add_parser("release")
    r.add_argument("--key", default="~/release.pem")
    r.add_argument("--without-crowdgpt-rs", action="store_true", help="sign without the crowdgpt-rs lines")
    r.set_defaults(fn=cmd_release)
    v = sub.add_parser("verify")
    v.set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    a.fn(a)
