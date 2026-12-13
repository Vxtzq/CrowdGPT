# How CrowdGPT signed updates work

CrowdGPT clients update themselves from this repository. To make sure nobody (a hijacked GitHub account, a
bad merge, a stolen token) can push code that runs on your machine, **updates are cryptographically signed**.
A client only installs an update that was signed by the maintainer's private key.

## The idea in 30 seconds

| Piece | What it is | Where it lives |
|---|---|---|
| **Private key** | The maintainer's secret. Only it can create valid signatures. | Maintainer's computer only, passphrase-protected. Never on GitHub. |
| **Public key** | Can *check* a signature but not make one. | Built into `client.py` (`UPDATE_PUBKEYS`). |
| **`docs/version.txt`** | The release manifest: version, SHA-256 of `client.py` and `client.html`, the git commit that holds exactly those files (`commit:`), a `file <path>: <sha256>` line for every other file of the client (everything under `crowdgpt/client/`, plus `crowdgpt/__init__.py` and `crowdgpt/__main__.py`). That list is the whole release. | This repo |
| **`docs/version.txt.sig`** | The signature of `version.txt`. | This repo |

A SHA-256 hash is a fingerprint of a file: change one character and the fingerprint changes completely.
The signature covers `version.txt`, so it covers those fingerprints. It says: *"I approve exactly these file contents."*

Step by step, from signing to every check a client makes: [docs/guides/release-signing.md](docs/guides/release-signing.md).

## What a client does on every update check

1. Download `version.txt` and `version.txt.sig` (always from `main`).
2. Verify the signature with the public key(s) built into the running client. **Invalid or missing: stop.**
3. Check the version is newer than the running one (no downgrades, so an old signed release cannot be replayed).
4. Download `client.py` and `client.html` from the commit the signed manifest names (from `main` when it names none, a release
   signed before that line existed) and check each matches the SHA-256 in the signed manifest. **Mismatch: stop.**
5. Install (with backup and rollback), then restart.
6. On start, `client.py` checks whether the files next to it are exactly those a signed manifest of its version lists.
   Only to finish an update (the updater leaves that manifest as `crowdgpt/release-pending.txt`, or there is no
   package yet) does it download the files the signed manifest lists, a `file <path>: <sha256>` line each, from the
   commit that manifest names, and check each against its SHA-256 before writing any of them. **Mismatch, or an unsafe
   path: stop.** The commit is only used if it is exactly 40 lowercase hex digits; anything else counts as absent. It
   is not what makes the files trustworthy (the hashes are), it makes them stay downloadable: a commit never changes.
   Anything else is a development build and is used as it is, never changed.
   While it does, an update screen shows the progress in the window or, with `--web`, at the web UI's address. That
   page is a constant inside `client.py` (so the manifest pins it) and loads nothing from the network or the disk. With
   `--web` it is served by a small standard-library server on the host and port the web UI will use, never a wider
   one, until the fetch ends. It answers GET only and needs no token, because it has nothing to protect: the step, the
   file count and the version, no path, no account data, no error text, and nothing that acts on the client.

An attacker who edits `client.py` breaks the hash. If they also edit the hash in `version.txt`, the signature breaks.
To pass both they would need the private key.

## Why not just trust the hash?

Hashes in the same repo as the code protect against corrupted downloads, not attackers: whoever can change the code
can change the hash too. The signature is the part an attacker cannot forge.

## Two keys

`UPDATE_PUBKEYS` lists a **main** key and a **recovery** key. A client accepts a release signed by either.
The recovery key stays offline and is only used if the main key is lost or stolen (a release signed with it can
drop the compromised key from the list). Keys must be in clients *before* they are needed.

## For the maintainer: releasing

```bash
pip install cryptography                      # on your own computer only
python3 scripts/sign_release.py gen-key --out ~/release.pem     # once
python3 scripts/sign_release.py gen-key --out ~/recovery.pem    # once; store it offline
# paste both printed lines into UPDATE_PUBKEYS in client.py

# every release:
#   1. bump CLIENT_VERSION in client.py (the only version number; the package has none of its own), on a branch that
#      is merged without squashing or rebasing (or on main itself)
#   2. python3 scripts/sign.py            (one command, two commits: commits the release files if they differ from HEAD,
#                                          writes that commit's id as `commit:`, signs, self-verifies, then commits
#                                          docs/version.txt and its .sig on top; asks for the passphrase once; pushes nothing)
#   3. git push                           (both commits, together)
```

The signing script refuses, before committing anything, when other changes are staged (they would end up in the release commit),
when git does not track a file of the client's folders, or when the key's public half is not in `UPDATE_PUBKEYS`.

**Keep the signed commit reachable.** Clients download the release's files from it, so it must be pushed and stay on GitHub: merge
the two commits as they are (no squash, no rebase, which would give them other ids), or push them straight to `main`.

**Merge nothing into a signed file (`client.py`, `client.html`, `crowdgpt/client/`, `crowdgpt/__init__.py`, `crowdgpt/__main__.py`) until the
next release.** The signed commit protects one thing: a client that *updates* with this layout gets exactly the signed files from that commit,
whatever `main` holds by then. It does not protect what reads `main`: `install.sh` and `install.bat` clone `main`, and a checkout decides
release or development build from `docs/version.txt` in its own working tree, so a signed file changed on `main` after signing makes every
fresh install and `git pull` a development build (updates go from `auto` to `ask`, with a notice) until the next release; and clients that
predate the commit still download `client.py` and `client.html` from `main`, so any change there, even one character, makes them (safely)
refuse the update until you sign again. `scripts/sign_release.py verify`, which CI runs on `main` with the full history, fails for the same
reason: on a signed file that differs from its hash, and on one whose bytes at the signed commit are not the signed ones (hashes are of the
committed bytes, which is what a client downloads; a file stored with CRLF is refused). The manifest lists every file git tracks in the
client's folders (`crowdgpt/client/`) plus `crowdgpt/__init__.py` and `crowdgpt/__main__.py`; a file there that git does not track stops the
signing, and one that was deleted or renamed since HEAD is removed by the release commit.

If checks fail on the push that updates `docs/version.txt.sig`, the release images are skipped.
After fixing the checks, go to **Actions → xpu-cuda-cpu-images → Run workflow**, select `main`, and leave
`skip_checks` off to publish the current signed release.

## What this does and does not protect against

Protects against: a compromised GitHub account/token, a malicious or mistaken commit to `main`, tampering of the
download in transit. Pushing to the repo is no longer enough to deliver an in-app update.

Does **not** protect against: theft of the private key *and* its passphrase; a malicious change that the
maintainer reviews carelessly and then signs; clients older than the first signed release (they still trust `main`
until they update once); other code paths such as `install.sh` / `install.bat` or `trust_remote_code`.

## For users

At every start the client compares its own files (`client.py`, `client.html`, the `crowdgpt` package) with the signed
manifest it has on disk, without the network. `--doctor` shows the result on the `package` line, and a start in `dev` mode logs
one line naming the files. `release` means every file is the signed one. `dev` means some file differs: expected in a checkout
you edit, a reason to run `--repair` (below) if you did not change anything. `unknown` means there is no signed manifest of this version on
disk to compare with. The check reports and nothing else: it never blocks a start, downloads or rewrites a file. A manifest
counts only if its signature verifies with the keys in `client.py`, so editing it cannot make changed files pass as a release;
like every check a program runs on itself, it does not detect a changed `client.py` that lies about the result.

### Repair

`python client.py --repair` puts back every file that differs from the signed release; the dashboard's dev-mode notice has a
**Repair** button that does the same after a confirmation, then restarts the client. It is the only thing, apart from an update,
that replaces a differing file, and it runs only when you ask: a start never repairs anything, so a checkout you edit is left alone.

What it trusts: the manifest it downloads at that moment, and only if its signature verifies with the keys in `client.py`. The manifest kept on disk is not used, so an old or replaced copy cannot decide what "released" means. Every
file is downloaded and checked against its SHA-256 in that manifest before any file is written; a mismatch stops the repair with
nothing changed. What it does not trust: the files on disk, the download server, and the network. If the signed release is newer
than the client, repairing means installing that release, and it says so. If the release cannot be read, or is older than the
client (a development build), it changes nothing and says why.

What it replaces is kept next to the new file as `<name>.bak` (one copy, overwritten by the next repair or update), so running
it by mistake on edited code loses nothing. A `.bak` file is never loaded, compared or uploaded. The button is refused while a
round is training, waits for an upload in flight, and in the web UI needs the access token like every other action. Limit: a
repair is run by the `client.py` on disk. If that file was replaced by something hostile, do not expect it to repair itself:
reinstall.

Nothing to do. If an update is refused you'll see `Update refused: ...` in the log and the client keeps running
the version you have. Setting `UPDATE_PUBKEYS = []` makes a client refuse all updates.

# Prebuilt Docker images

CI checks the maintainer's signed release manifest and the client files it covers before publishing
release images. Cosign signs each image digest using the GitHub Actions workflow identity.
Anyone who can push changes to `main` can modify the publishing workflow or its checks
and get CI to sign an image without the maintainer's release key.

Cosign verification is a separate step from `docker pull`. With Docker Buildx and Cosign installed,
these commands verify the CPU release and pull the same digest.

```bash
IMAGE=ghcr.io/vxtzq/crowdgpt
DIGEST=$(docker buildx imagetools inspect --format '{{.Manifest.Digest}}' "$IMAGE:cpu-latest")
cosign verify "$IMAGE@$DIGEST" -a channel=release \
  --certificate-identity "https://github.com/Vxtzq/CrowdGPT/.github/workflows/xpu-cuda-cpu-images.yml@refs/heads/main" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  && docker pull "$IMAGE@$DIGEST"
```

Manual test builds can be published after failed checks. They use separate tags and are signed with
`channel=test`.

# The web UI

`crowdgpt --web` (and `CROWDGPT_WEB=1` in Docker) serves the dashboard over plain HTTP, so whoever can open the
page can start and stop training and log the client in or out. It binds to `127.0.0.1` by default. On any other
address it asks for a random token under the default `auto` mode, saved owner-only in `checkpoints/web_token`. It also
rejects requests whose `Host` or `Origin` it doesn't recognise, which blocks DNS-rebinding and cross-site requests
from other web pages. Neither your account token nor the web token is ever sent to the page in events. There is no TLS: to reach
it from another machine, prefer an SSH tunnel or a TLS reverse proxy over binding to the network. `CROWDGPT_WEB_AUTH=none`
off loopback turns all of this off except the Host check. Details: [DOCKER.md](./DOCKER.md#5-web-ui).
