# How CrowdGPT signed updates work

CrowdGPT clients update themselves from this repository. To make sure nobody (a hijacked GitHub account, a
bad merge, a stolen token) can push code that runs on your machine, **updates are cryptographically signed**.
A client only installs an update that was signed by one of the maintainers' private keys.

## The idea in 30 seconds

| Piece | What it is | Where it lives |
|---|---|---|
| **Private key** | A maintainer's secret. Only a listed key can create valid signatures. | That maintainer's computer only, passphrase-protected. Never on GitHub. |
| **Public key** | Can *check* a signature but not make one. | Built into `client.py` (`UPDATE_PUBKEYS`). |
| **`docs/version.txt`** | The release manifest: version, SHA-256 of `client.py` and `client.html`, a `file <path>: <sha256>` line for every other file of the client (everything under `crowdgpt/client/`, plus `crowdgpt/__init__.py` and `crowdgpt/__main__.py`). That list is the whole release. | This repo |
| **`docs/version.txt.sig`** | The signature of `version.txt`. | This repo |

A SHA-256 hash is a fingerprint of a file: change one character and the fingerprint changes completely.
The signature covers `version.txt`, so it covers those fingerprints. It says: *"I approve exactly these file contents."*

Step by step, from signing to every check a client makes: [docs/guides/release-signing.md](docs/guides/release-signing.md).

## What a client does on every update check

1. Download `version.txt` and `version.txt.sig`.
2. Verify the signature with the public key(s) built into the running client. **Invalid or missing: stop.**
3. Check the version is newer than the running one (no downgrades, so an old signed release cannot be replayed).
4. Download `client.py` and `client.html` and check each matches the SHA-256 in the signed manifest. **Mismatch: stop.**
5. Install (with backup and rollback), then restart.
6. On start, `client.py` checks whether the files next to it are exactly those a signed manifest of its version lists.
   Only to finish an update (the updater leaves that manifest as `crowdgpt/release-pending.txt`, or there is no
   package yet) does it download the files the signed manifest lists, a `file <path>: <sha256>` line each, and check
   each against its SHA-256 before writing any of them. **Mismatch, or an unsafe path: stop.**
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

## The keys

`UPDATE_PUBKEYS` lists a **main** key, a **recovery** key and a second maintainer's **release** key. A client
accepts a release signed by any of them. The recovery key stays offline and is only used if the main key is lost or
stolen (a release signed with it can drop the compromised key from the list). Keys must be in clients *before* they
are needed. Until 1 January 2027 the list also holds a temporary release key, which clients ignore after the time
set for it in `UPDATE_PUBKEY_EXPIRES`.

Every key on the list can sign any release, including one that drops the other keys, so a key is only added for
someone trusted as much as the maintainer. A new maintainer runs `gen-key` on their own computer and sends only the
printed public key line. It goes into `UPDATE_PUBKEYS` in a release signed with a key clients already trust, and
releases signed with the new key install on clients from that release on.

## For the maintainer: releasing

```bash
pip install cryptography                      # on your own computer only
python3 scripts/sign_release.py gen-key --out ~/release.pem     # once
python3 scripts/sign_release.py gen-key --out ~/recovery.pem    # once; store it offline
# paste both printed lines into UPDATE_PUBKEYS in client.py

# every release, on `main`:
#   1. bump CLIENT_VERSION in client.py (the only version number; the package has none of its own)
#   2. python3 scripts/sign.py            (lists and hashes the client files, signs, self-verifies; asks for the passphrase once;
#                                          commits and pushes nothing)
#   3. git add -A client.py client.html crowdgpt docs/version.txt docs/version.txt.sig && git commit
#   4. git push --atomic origin main main:release     (one push: `main` and a fast-forward of `release` to that same commit)
```

**Two branches.** `main` is the development branch: every pull request, the maintainer's included, targets it, and a release is
prepared on it. `release` holds releases only: every commit on it is a signed release (its `docs/version.txt` and `.sig` match its
files), it only ever moves by fast-forward to a release commit of `main`, and nothing else is pushed to it. Clients update from the
tip of `release`, and `install.sh` / `install.bat` clone it. A checkout of `main` is normally a development build: its signed files
differ from the manifest until the next release is signed; a checkout of `release` is `release`. The signature check
(`scripts/sign_release.py verify`) runs in CI on pushes to `release` and on pull requests that target it, and not on `main`. `release` must exist before installers that clone it are on `main` (it was created at 4.26 and has not moved since; it fast-forwards to the release that ships this change): a fresh install from it before the next release is a 4.36 client reading `main`, which migrates at the next release.

**Push the release commit to `main` and to `release` in one atomic push** (`git push --atomic origin main main:release`: both refs
move or neither does), so that `release` never lags behind `main`'s release commit and never holds changed files with the old manifest,
or the new manifest without its files (the commit that moves it is the one that carries both). Two separate pushes leave a gap: a
4.36 client that checks between them installs the new `client.py` and `client.html` from `main`, then reads only `release`, which still
describes the old version, and it retries for about 9 minutes and refuses to start until `release` is pushed. The retries of a client that updates
(about 9 minutes) only cover the CDN's lag after a push; they do not cover a `release` that is left out of step. A signed file changed
on `release` without a new signature makes every fresh install and `git pull` a development build and makes updating clients refuse the update; for a package file it is worse:
a client that has just updated `client.py` cannot fetch its package and does not start until the next signed release. The
manifest lists every file git tracks in the client's folders (`crowdgpt/client/`) plus `crowdgpt/__init__.py` and
`crowdgpt/__main__.py`; a file there that git does not track stops the signing, a file deleted or renamed since HEAD is left out of
the manifest (commit its removal with the release), and a file git would store with CRLF line ends is refused (`.gitattributes`
keeps those files LF), because clients hash the bytes they download.

**Old clients (4.36 and earlier) read `main`.** They were installed when `main` held the releases. Such a client fetches only
`main`'s `docs/version.txt` and `.sig`, `client.py` and `client.html` (checked by hash); the rest of its package then comes from
`release`. So it updates as long as `main`'s manifest, `client.py` and `client.html` are the release's: right after a release
commit, until a pull request changes one of those files (a pull request that touches only other files, the package included,
does not close the window). There is no need to freeze `main`; hold off changes to `client.py`, `client.html` and `docs/version.txt*` for
a while after a release, to give old clients time. The first release with this layout is made that way, and every old client that
checks in that time updates and reads `release` from then on. One that misses it stays on its version until a later release,
or until it is reinstalled (the installers clone `release`). Reinstalling over an install whose `client.py` or `client.html` the client has updated in place stops with "Local changes detected" (those updates count as local changes): if you edited nothing, run `git -C <dir> stash` (or `git -C <dir> checkout -- .`) and rerun the installer, or delete the folder and install again.
A checkout the installer is run from that sits on `main` is a development build: the installer warns, stays on `main`, and tells you to `git checkout release` to follow the releases. The exception is an old install: a clean checkout on `main` whose commit `release` contains (`git merge-base --is-ancestor HEAD origin/release`; unreleased commits are not in `release`, so a checkout with work not yet released stays on `main`; a clean checkout at or behind the latest release commit, a developer's included, is switched too, and `git checkout main` takes it back) counts as the installer's own, so rerunning the installer from inside it switches it to `release`.

If checks fail on the push that updates `docs/version.txt.sig`, the release images are skipped.
After fixing the checks, go to **Actions → xpu-cuda-cpu-images → Run workflow**, select `release`, and leave
`skip_checks` off to publish the current signed release.

## What this does and does not protect against

Protects against: a compromised GitHub account/token, a malicious or mistaken commit to `main` or `release`, tampering of the
download in transit. Pushing to the repo is no longer enough to deliver an in-app update.

Does **not** protect against: theft of a listed private key *and* its passphrase; a malicious change that a
maintainer reviews carelessly and then signs; clients older than the first signed release (they still trust `main`
until they update once); other code paths such as `install.sh` / `install.bat`.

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

What it replaces is kept next to the new file as `<name>.bak` (one copy, overwritten by the next repair or update; an update
does not copy a file that already is the new one), so running it by mistake on edited code loses nothing. The training
rounds delete the `.bak` and `.new` files older than 24 hours, next to `client.py` and in `crowdgpt/client/` (recursively; a
`.bak` elsewhere under `crowdgpt/` is yours and is left alone), so a copy lives about a day after it was made (a file `--repair` sets
aside is dated when it is set aside). A `.bak` file is never loaded, compared or uploaded. The button is refused while a
round is training, waits for an upload in flight, and in the web UI needs the access token like every other action. Limit: a
repair is run by the `client.py` on disk. If that file was replaced by something hostile, do not expect it to repair itself:
reinstall.

Nothing to do. If an update is refused you'll see `Update refused: <reason>` in the log (a warning) and the client keeps
running the version you have. The reasons are: the manifest signature does not verify, the manifest gives no valid SHA-256 for
`client.py` and `client.html`, a downloaded file does not match its hash, `client.py` does not compile or does not say it is
the announced version, `client.html` is not a page or lacks its placeholders, or the files could not be installed. "Update
now" in the dashboard shows the same reason, and says "No newer release" when there was nothing to refuse. A network error is
not a refusal: it is logged at info level as `Update check: ...` and the next check tries again. Setting `UPDATE_PUBKEYS = []`
makes a client refuse all updates ("this client holds no update key").

# Prebuilt Docker images

CI checks the maintainer's signed release manifest and the client files it covers before publishing
release images. Cosign signs each image digest using the GitHub Actions workflow identity.
Anyone who can push changes to `release` can modify the publishing workflow or its checks
and get CI to sign an image without the maintainer's release key.

Cosign verification is a separate step from `docker pull`. With Docker Buildx and Cosign installed,
these commands verify the CPU release and pull the same digest.

```bash
IMAGE=ghcr.io/vxtzq/crowdgpt
DIGEST=$(docker buildx imagetools inspect --format '{{.Manifest.Digest}}' "$IMAGE:cpu-latest")
cosign verify "$IMAGE@$DIGEST" -a channel=release \
  --certificate-identity "https://github.com/Vxtzq/CrowdGPT/.github/workflows/xpu-cuda-cpu-images.yml@refs/heads/release" \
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
