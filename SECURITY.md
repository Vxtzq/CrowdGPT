# How CrowdGPT signed updates work

CrowdGPT clients update themselves from this repository. To make sure nobody (a hijacked GitHub account, a
bad merge, a stolen token) can push code that runs on your machine, **updates are cryptographically signed**.
A client only installs an update that was signed by the maintainer's private key.

## The idea in 30 seconds

| Piece | What it is | Where it lives |
|---|---|---|
| **Private key** | The maintainer's secret. Only it can create valid signatures. | Maintainer's computer only, passphrase-protected. Never on GitHub. |
| **Public key** | Can *check* a signature but not make one. | Built into `client.py` (`UPDATE_PUBKEYS`). |
| **`docs/version.txt`** | The release manifest: version, SHA-256 of `client.py`, SHA-256 of `client.html`, expiry date. | This repo |
| **`docs/version.txt.sig`** | The signature of `version.txt`. | This repo |

A SHA-256 hash is a fingerprint of a file: change one character and the fingerprint changes completely.
The signature covers `version.txt`, so it covers those fingerprints. It says: *"I approve exactly these file contents."*

## What a client does on every update check

1. Download `version.txt` and `version.txt.sig`.
2. Verify the signature with the public key(s) built into the running client. **Invalid or missing: stop.**
3. Check the signed `expires:` date hasn't passed (stops replay of an old release).
4. Check the version is newer than the running one (no downgrades).
5. Download `client.py` and `client.html` and check each matches the SHA-256 in the signed manifest. **Mismatch: stop.**
6. Install (with backup and rollback), then restart.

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
python3 tools/sign_release.py gen-key --out ~/release.pem     # once
python3 tools/sign_release.py gen-key --out ~/recovery.pem    # once; store it offline
# paste both printed lines into UPDATE_PUBKEYS in client.py

# every release:
#   1. bump CLIENT_VERSION in client.py
#   2. python3 sign.py            (hashes both files, signs, self-verifies; asks for the passphrase once)
#   3. git add client.py client.html docs/version.txt docs/version.txt.sig && git commit && git push
```

**Merge nothing into `client.py` / `client.html` after signing.** Any change, even one character, invalidates the
signature and clients will (safely) refuse the update until you sign again.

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

# Crowd research units

`--research` is opt-in. The coordinator sends small paired experiments (a baseline and a candidate configuration of a
built-in toy model), and the client never receives code. A unit is JSON. The client accepts it only if both checks pass:

1. Its Ed25519 signature, over the exact bytes received, checks against a key pinned in `RESEARCH_PUBKEYS`. That key
   is used only for research. It is not an update key, so a leaked research key cannot ship a client. With no key
   pinned, research is off.
2. The client's own allowlist validator accepts every field. Architecture, optimizer and schedule are enums that map
   to code in `client.py`. Every other field is a bounded number. Unknown keys, booleans posing as numbers, NaN and
   infinity, duplicate JSON keys and oversized models are all rejected. So a compromised research key can still only
   ask for a built-in model with bounded settings.

Training data is named only by its SHA-256. The client builds the download URL from that hash, checks the hash and
reads the file as raw `uint16` token ids. Results are plain finite numbers, and nothing is pickled in either direction.
