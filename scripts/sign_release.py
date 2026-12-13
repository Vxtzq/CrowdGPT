#!/usr/bin/env python3
"""Offline release signing for CrowdGPT's auto-updater.   Dev-machine tool: clients never run this.

    python scripts/sign_release.py gen-key --out ~/secure/crowdgpt_release.pem     # once; prints the line for client.py
    python scripts/sign_release.py release                                         # every release: hash + sign + self-check
    python scripts/sign_release.py verify                                          # re-check what you are about to push
(`release` uses ~/release.pem unless you pass --key.  Asks for the passphrase once.)

`release` reads CLIENT_VERSION, hashes client.py, client.html and every file under ROOTS (below), writes
docs/version.txt (line 1 = version, then sha256_clientpy:, sha256_clienthtml:, `commit:`, one `root:` line per
root, one `file <path>:` line per file) and signs those exact bytes into docs/version.txt.sig. The manifest is
the whole definition of a release: what a client fetches, and where an unlisted file makes a development
build. client.py names no path of it. `commit:` is the commit clients download the files from. `release`
makes two commits (it never pushes): the release files, if they differ from HEAD (that commit, or HEAD
when nothing differs, is the `commit:`), then docs/version.txt and its .sig on top of it. A release file
deleted or renamed since HEAD (staged or not) is part of the release: the first commit removes it. The
hashes signed are those of the committed files byte for byte, which is what clients download; files
stored with CRLF line ends are refused.
Needs:  pip install cryptography      (not a client dependency)
"""
import argparse, base64, datetime, getpass, hashlib, os, re, subprocess, sys, tempfile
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
    with the line ends of a Windows checkout not counted. The hashes that are SIGNED are not taken from here but
    from the committed blobs (`_blob`), which are what clients download; `_release_blobs` refuses a blob with CRLF."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def _client_manifest_code(src: str):
    """client.py's own manifest code (constants, Ed25519, parsing), run without importing the client."""
    import types
    mod = types.ModuleType("client_verify"); mod.__dict__.update(base64=base64, hashlib=hashlib, datetime=datetime, re=re, UPDATE_PUBKEYS=[])
    start, end = src.index("_ED_P = 2 **"), src.index("def _fetch_remote_version")
    exec(src[start:end], mod.__dict__)
    return mod


def _release_files(mod, roots=ROOTS, files=FILES, allow_deleted=False):
    """Every file in the folders `roots`, as client.py's own code finds them, plus `files`; sorted. Stops
    when one of them is missing, when a folder holds a file git does not track, or git tracks one that
    is gone: what is signed must be what is pushed. With `allow_deleted` a tracked file that is gone is
    not a stop: it is a deletion that belongs to the release (`_deleted_release_files`)."""
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        sys.exit(f"STOP: missing here: {', '.join(missing)}.")
    on_disk = mod._signed_files_on_disk(ROOT, roots) | set(files)
    out = subprocess.run(["git", "ls-files", "-z", "--", *roots, *files], cwd=ROOT, capture_output=True, check=True).stdout
    tracked = {f for f in out.decode().split("\0") if f and not mod._UNSIGNED.search(f)}
    bad = sorted(f for f in on_disk | tracked if not mod._signed_path(f))
    if bad:
        sys.exit(f"STOP: a client would refuse these paths: {', '.join(bad)}. Rename them.")
    if on_disk - tracked:
        sys.exit(f"STOP: not tracked by git, so not pushed with the release: {', '.join(sorted(on_disk - tracked))}. "
                 "Commit or remove them.")
    if tracked - on_disk and not allow_deleted:
        sys.exit(f"STOP: tracked by git but missing here: {', '.join(sorted(tracked - on_disk))}. "
                 "`release` commits a deletion with the release (`git rm` it, or just delete it); a manifest signed "
                 "before the deletion must be signed again.")
    return sorted(on_disk)


def _deleted_release_files(on_disk, roots=ROOTS, files=FILES):
    """Release files that HEAD holds and the working tree no longer has: deleted (staged or not) or renamed away.
    A release that removes a file is the commit that removes it, so these are committed with it."""
    out = _git("ls-tree", "-r", "-z", "--name-only", "HEAD", "--", *roots, *files).stdout.decode()
    return sorted(f for f in out.split("\0") if f and f not in on_disk)


def _git(*args, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=check)


def _commit_release(paths, version, deleted=(), check_only=False):
    """Commit the release files `paths`, and the deletion of `deleted` (release files gone from the working
    tree: deleted or renamed away, staged or not), if they differ from HEAD, and return the commit that
    holds them.

    Clients download a release's files from the commit its manifest names, so that commit must hold
    exactly what is signed. Stops, before anything is committed, when anything else is staged (it would
    be swept into the release); with `check_only` it only makes those checks. A file of a root folder
    that git does not track is already refused by `_release_files`.
    """
    mine = [*paths, *deleted]
    try:
        staged = _git("diff", "--cached", "--name-only", "--no-renames").stdout.decode().splitlines()
        stray = sorted(set(staged) - set(mine) - {"docs/version.txt", "docs/version.txt.sig"})
        if stray:
            sys.exit(f"STOP: other changes are staged and would end up in the release commit: {', '.join(stray)}. "
                     "Commit or unstage them first.")
        dirty = _git("status", "--porcelain", "--no-renames", "--untracked-files=all", "--", *mine).stdout.decode().splitlines()
        if not check_only and dirty:
            _git("add", "-A", "--", *paths)       # new and changed files
            if deleted: _git("rm", "-q", "--cached", "--ignore-unmatch", "--", *deleted)      # and the removals, staged or not
            # A manifest an earlier run left staged is not part of this commit (it is written again afterwards).
            _git("reset", "-q", "--", "docs/version.txt", "docs/version.txt.sig", check=False)
            changed = _git("diff", "--cached", "--name-only", "--no-renames").stdout.decode().splitlines()
            if changed:       # nothing, when the only difference is a line end that git stores as LF anyway
                _git("commit", "-m", f"release {version}: client files")
                print(f"Committed the release files: {len(changed)} changed ({', '.join(changed[:5])}{', ...' if len(changed) > 5 else ''})"
                      + (f", {len(deleted)} of them removed." if deleted else "."))
        head = _git("rev-parse", "HEAD").stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"STOP: git failed: {getattr(e, 'stderr', b'').decode().strip() or e}")
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        sys.exit(f"STOP: HEAD is {head!r}, not a 40-digit sha1 commit id, which is what a client accepts.")
    return head


def _crlf_in_release(paths):
    """The `paths` that `git add` would store with CRLF line ends, tried in a throw-away index (the real one is
    not touched). Clients hash the bytes they download from the commit but compare their local copy with the
    line ends of a Windows checkout not counted, so a blob with CRLF can never be both signed and recognised."""
    with tempfile.TemporaryDirectory(prefix="crowdgpt-index-") as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        def run(*args): return subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, check=True).stdout.decode()
        try:
            run("read-tree", "HEAD"); run("add", "--", *paths)
            listing = run("ls-files", "--eol", "--", *paths).splitlines()
        except (OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"STOP: git failed: {getattr(e, 'stderr', b'').decode().strip() or e}")
    return sorted(l.split("\t", 1)[1] for l in listing if l.split()[0] in ("i/crlf", "i/mixed"))


def _blob(commit, path):
    """The bytes of `path` in `commit`, exactly as stored (and so as clients download them); None if it is not there."""
    out = _git("show", f"{commit}:{path}", check=False)
    return out.stdout if out.returncode == 0 else None


def _client_version(code: bytes):
    m = re.search(rb'^CLIENT_VERSION\s*=\s*["\']([^"\']+)["\']', code, re.M)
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
        sys.exit("ERROR: 'UPDATE_PUBKEYS' marker not found in client.py — "
                 "update scripts/sign_release.py to match the client.")
    try:
        lb = src.index("[", start)
        rb = src.index("]", lb)
    except ValueError:
        sys.exit("ERROR: could not find UPDATE_PUBKEYS list boundaries in client.py")
    body = src[lb + 1:rb]
    # tolerate a missing trailing comma on the last entry
    return set(re.findall(r'"([A-Za-z0-9+/=]{44})",?', body))

def cmd_release(a):
    code = _client_bytes()
    version = _client_version(code)
    if not HTML.exists():
        sys.exit("client.html not found: the client updates both files, so both hashes are required.")
    files = _release_files(_client_manifest_code(code.decode("utf-8")), allow_deleted=True)   # ROOTS and FILES
    paths = ["client.py", "client.html", *files]
    gone = _deleted_release_files(set(paths))               # removed or renamed away since HEAD: part of this release
    _commit_release(paths, version, gone, check_only=True)  # refuse before the passphrase is asked for
    crlf = _crlf_in_release(paths)
    if crlf:
        sys.exit(f"STOP: these would be committed with CRLF line ends: {', '.join(crlf)}. Clients download the committed bytes and "
                 "hash them as they are, but compare their own copy with CRLF not counted, so the file could not be both signed "
                 "and recognised. Convert them to LF (the repository's .gitattributes does it on `git add`).")
    priv = _load(a.key)
    if _pub_b64(priv) not in _embedded_keys(CLIENT.read_text(encoding="utf-8")):
        sys.exit("STOP: this key's public half is NOT in UPDATE_PUBKEYS in client.py, so clients would reject "
                 f"the release.\nIts public key is: {_pub_b64(priv)}")
    commit = _commit_release(paths, version, gone)          # 1. the release files; `commit:` is the commit that holds them
    # What is signed is what clients download from that commit: the blobs, byte for byte.
    blobs = {n: _blob(commit, n) for n in paths}
    absent = sorted(n for n, b in blobs.items() if b is None)
    if absent:
        sys.exit(f"STOP: not in the release commit {commit}: {', '.join(absent)}.")
    crlf = sorted(n for n, b in blobs.items() if b"\r\n" in b)
    if crlf:
        sys.exit(f"STOP: the release commit {commit} holds CRLF line ends in: {', '.join(crlf)}. Fix them and commit; nothing was signed.")
    sha = {n: hashlib.sha256(b).hexdigest() for n, b in blobs.items()}
    lines = [version, f"sha256_clientpy: {sha['client.py']}", f"sha256_clienthtml: {sha['client.html']}", f"commit: {commit}"]
    # An install that updates from an older client receives client.py alone and fetches the rest,
    # exactly the files listed here, each against its hash; a start judges release or dev by them.
    lines += [f"root: {r}" for r in ROOTS]
    for fname in files:
        lines.append(f"file {fname}: {sha[fname]}")
    manifest = ("\n".join(lines) + "\n").encode()
    sig = base64.b64encode(priv.sign(manifest)).decode() + "\n"
    VERSION_TXT.write_bytes(manifest)
    SIG.write_text(sig, encoding="ascii", newline="\n")
    print(f"Signed release {version}\n{manifest.decode()}")
    print(f"signing key: {_pub_b64(priv)}")
    cmd_verify(a)      # prove a real client would accept it before you push
    try:               # 2. the manifest and its signature, on top of the release commit
        _git("add", "--", "docs/version.txt", "docs/version.txt.sig")
        _git("commit", "-m", f"release {version}: signed manifest", "--", "docs/version.txt", "docs/version.txt.sig")
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"STOP: could not commit the manifest: {getattr(e, 'stderr', b'').decode().strip() or e}")
    print(f"Committed the manifest on top of {commit[:12]}. Clients download the release's files from that commit.\n"
          "Now push both commits together:  git push\n"
          "     The signed commit must stay reachable on GitHub: push the branch as it is, and merge it without squashing or\n"
          "     rebasing (or push straight to main). Until the next release, clients that still fetch client.py and\n"
          "     client.html from main need those two files unchanged there.")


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
    if (hashlib.sha256(_client_bytes()).hexdigest() != m.get("sha256_clientpy")
            or hashlib.sha256(_client_bytes(HTML)).hexdigest() != m.get("sha256_clienthtml")):
        sys.exit("FAIL: client.py/client.html changed after signing (hash mismatch). Run `release` again.")
    # The manifest's own root folders, as a client reads them, and its files outside them.
    alone = [f for f in m["files"] if not any(f.startswith(r) for r in m["roots"])]
    files = _release_files(mod, m["roots"], alone)
    if set(m["roots"]) != set(ROOTS) or set(alone) != set(FILES):
        print("NOTE: the manifest's root folders or single files differ from ROOTS and FILES in this script.")
    if set(files) != set(m["files"]):
        sys.exit(f"FAIL: the manifest and the folder list different files ({', '.join(sorted(set(files) ^ set(m['files'])))}). "
                 "Run `release` again.")
    for fname, want in m["files"].items():
        if hashlib.sha256(_client_bytes(ROOT / fname)).hexdigest() != want:
            sys.exit(f"FAIL: {fname} changed after signing (hash mismatch). Run `release` again.")
    print(f"OK: working tree: {len(files)} files listed and matching")
    if m["version"] != _client_version(_client_bytes()):
        sys.exit("FAIL: version.txt and CLIENT_VERSION disagree.")
    _verify_commit(manifest, m)
    print(f"OK: release {m['version']} verifies under the keys embedded in client.py.")


def _verify_commit(manifest, m):
    """The files at the commit the manifest names, which is where clients download them from, must be
    the signed ones, byte for byte: clients hash what they download, so no line-end conversion is made
    here. Checked when that commit is in this repository; otherwise said, not failed (a shallow CI
    checkout does not have it). A `commit:` line a client would not accept is a failure."""
    if re.search(rb"^commit\s*:", manifest, re.M | re.I) and not m.get("commit"):
        sys.exit("FAIL: the manifest's `commit:` line is not 40 lowercase hex digits, so clients would ignore it and "
                 "download from main. Run `release` again.")
    commit = m.get("commit")
    if not commit:
        print("NOTE: the manifest names no commit (a release from before `commit:`): clients download its files from main.")
        return
    if _git("cat-file", "-e", f"{commit}^{{commit}}", check=False).returncode != 0:
        print(f"NOTE: commit {commit} is not in this repository (fetch it, or this is a shallow checkout): "
              "only the working tree was checked, not what clients will download.")
        return
    pins = {"client.py": m["sha256_clientpy"], "client.html": m["sha256_clienthtml"], **m["files"]}
    for fname, want in pins.items():
        blob = _blob(commit, fname)       # byte for byte, as a client downloads it: no line-end conversion
        if blob is None:
            sys.exit(f"FAIL: {fname} is not in commit {commit}, where clients download it from.")
        if hashlib.sha256(blob).hexdigest() != want:
            sys.exit(f"FAIL: {fname} in commit {commit} is not the signed one (clients would refuse to install it)"
                     + (", and it is stored with CRLF line ends, which clients hash as they are" if b"\r\n" in blob else "")
                     + ". Run `release` again, from a commit that holds the files you sign.")
    print(f"OK: commit {commit[:12]}: client.py, client.html and {len(m['files'])} files match, the files clients download")
    if _git("merge-base", "--is-ancestor", commit, "HEAD", check=False).returncode != 0:
        print(f"NOTE: commit {commit[:12]} is not an ancestor of HEAD: push it with the manifest, and merge without squashing or "
              "rebasing, or clients cannot download from it once the branch is gone.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-key"); g.add_argument("--out", required=True); g.set_defaults(fn=cmd_gen_key)
    r = sub.add_parser("release"); r.add_argument("--key", default="~/release.pem")
    r.set_defaults(fn=cmd_release)
    v = sub.add_parser("verify"); v.set_defaults(fn=cmd_verify)
    a = ap.parse_args(); a.fn(a)
