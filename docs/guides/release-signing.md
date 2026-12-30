# How a release is signed and checked

A release is a list of files and their hashes, signed by the maintainer. This guide follows that
list from the maintainer's machine to every check a client makes against it: when it updates, at
every start, and when someone asks for a repair.

Paths are relative to the repository root. Line numbers are those of the commit that last changed
this file; the name next to each link is what to search for if they have moved. Terminal output
comes from a real run with a throwaway key on a copy of the repository.

Related: [SECURITY.md](../../SECURITY.md) for the threat model and the keys,
[autoupdate.md](autoupdate.md) for the update itself, [dev-mode.md](dev-mode.md) and
[repair-mode.md](repair-mode.md) for what happens when files differ from the release.

## The process

```mermaid
flowchart TD
    subgraph M["On the maintainer's machine"]
        A["1. Bump CLIENT_VERSION"] --> B["2. sign.py: list the files,<br/>hash them, sign the manifest"]
        B --> C["3. verify: check it as a client would"]
        C --> D["4. Commit on main, push main<br/>and release in one atomic push"]
    end
    subgraph CL["On every client"]
        E["5. Update check: signature,<br/>newer version, client.py and client.html hashes"]
        F["6. Start: release, update to finish,<br/>or development build"]
        G["7. Finish an update: fetch the listed files,<br/>each against its hash"]
        H["8. Every start: compare the files<br/>with the manifest on disk"]
        I["9. On request only: repair"]
    end
    D --> E
    E --> F
    F -- "update to finish" --> G
    G --> H
    F -- "release or development build" --> H
    H -. "dev mode, the user asks" .-> I
```

## What a release is

`docs/version.txt`, the manifest, and `docs/version.txt.sig`, its Ed25519 signature. A real one,
from the throwaway run (147 `file` lines, shortened here):

```
4.24
sha256_clientpy: 503fdc654521be20ea91b101fd9d30cfed21620a90db21c545fc0e981dbaf7d6
sha256_clienthtml: e3412ac6429382a17a1fa67257a6ecac44f68b41198d9fad4abd7eaca2005425
root: crowdgpt/client/
file crowdgpt/__init__.py: 6eaad66fef4e3a9e3390292bba071ef5484595b99d3eee8865c8903910a0db9d
file crowdgpt/__main__.py: 001c0e672c6ddf87da284b0c15caecf2732938c0b62efae46e9628a6e1c1b526
file crowdgpt/client/__init__.py: 3c80c18436a9d1245eb43d12bad0369c24d40a662381fcf3bf4f313d232dbb68
...
file crowdgpt/client/training/trainstep.py: 7b1b540a7cc4cb6abd6a965c254d3bf844d602519d77203246ce937b273e7a1f
...
```

| Line | Meaning |
|---|---|
| first line | The version. It must equal `CLIENT_VERSION` in the signed `client.py`. |
| `sha256_clientpy`, `sha256_clienthtml` | The two files the updater installs. Every client ever released reads these two keys. |
| `root: <folder>/` | A folder the release owns whole. See below. |
| `file <path>: <sha256>` | Every other file of the release, one line each, inside a root folder or not. This list is the whole release: the client fetches exactly these files and judges release or development build by them. |
| `crowdgpt-rs: <tree>` | The git tree of `crowdgpt_rs/` whose binaries this release uses. The CI publishes one binary per tree and platform in the `crowdgpt-rs` prerelease, named `crowdgpt-rs-<first 12 of the tree>-<platform>`. |
| `crowdgpt-rs <platform>: <sha256>` | The hash of that binary for `linux-x86_64` and `macos-aarch64`, computed by the signing script from the published file. A client on that platform downloads it next to `client.py` and keeps it only with this hash (`crowdgpt/client/device/rs_release.py`). |
| `expires` | Only in releases signed before this branch. Clients no longer read it: an old release cannot be installed anyway, since only a newer version is, and a date would stop updates, first installs and `--repair` whenever no release is signed for a while. |

Every hash is the SHA-256 of the file as the repository stores it, which is what a client downloads
from `release`: with line ends `\n`. `.gitattributes` keeps `*.py`, `client.html` and the manifest LF in
the repository and in every checkout, so a checkout on Windows hashes the same. The signing script
turns Windows line ends into `\n` before it hashes, as a client does when it compares its own copy,
and refuses a file that git would store with CRLF: its stored bytes could not be both signed and recognised.

**Which files.** The manifest alone says: `client.py` names no path of a release. The signing script
decides, with two settings in `scripts/sign_release.py`: `ROOTS`, the folders whose every file is
signed (`crowdgpt/client/`), and `FILES`, single files signed as well (`crowdgpt/__init__.py`,
`crowdgpt/__main__.py`). The rest of `crowdgpt/` (`ng/`, `hivemind/`, `research/`) is not client
code and is not signed. Python caches (`__pycache__/`, `*.pyc`), the copies a repair keeps
(`*.bak`) and unfinished writes (`*.new`) never belong to a release.

**What a root is for.** The `file` lines say what a release contains, and nothing about a file they
do not list. A root folder settles that for one place: in it, every file must be a listed one.
Outside the root folders, a file nobody listed is none of the release's business.

| A file the manifest does not list | In a root folder (`crowdgpt/client/core/new_module.py`) | Anywhere else (`crowdgpt/extra.py`, `crowdgpt/ng/`, `checkpoints/`) |
|---|---|---|
| Start (step 6) and dev-mode check (step 8) | A change: a development build, state `dev`, the file named | Ignored |
| Finishing an update (step 7) | Removed if the previous release had it with that hash, otherwise kept | Removed in the same case, otherwise not looked at |
| `--repair` (step 9) | Set aside as `<name>.bak` | Ignored |

A listed file is checked wherever it is: `crowdgpt/__init__.py` edited is `dev` as much as a file
in `crowdgpt/client/`. Without root folders, a module added to `crowdgpt/client/` would go
unnoticed; and scanning everything next to `client.py` instead would count checkpoints and data,
so every install would be a development build.

**Which paths a manifest may name.** `_signed_path` accepts only a relative path made of letters,
digits, `_`, `.`, `-` and `/`, with no empty, `.` or `..` segment, that is not one of the excluded
names nor `client.py` or `client.html` (they have their own keys). `_parse_manifest` refuses the
whole manifest when a `file` or `root` line breaks this, a `root` is not a folder (ending with
`/`), a path is named twice, or a hash is malformed. A signed manifest is already trusted; this check means even a
signing mistake cannot make a client write outside its folder.

Clients from before the `file` lines read them as keys they do not know, and ignore them. The same
goes for the `crowdgpt-rs` lines in clients from before them.

Code: `_signed_path` at [L220](../../client.py#L220) and `_signed_files_on_disk` at
[L229](../../client.py#L229) in client.py; `_parse_manifest` at
[L250](../../client.py#L250).

## 1. Bump `CLIENT_VERSION`

`CLIENT_VERSION` in `client.py` is the client's only version number. The package has none of its
own: `crowdgpt.client.__version__` returns `CLIENT_VERSION`, and `pyproject.toml` reads it.

## 2. Sign

```bash
python3 scripts/sign.py                 # the same as: python3 scripts/sign_release.py release
```

The key defaults to `~/release.pem` (`--key` to change it). The script then:

1. reads `CLIENT_VERSION` from `client.py`, and stops if `client.html` is missing;
2. lists every file in the `ROOTS` folders, adds `FILES`, and compares that list with
   `git ls-files`. It stops if one of `FILES` is missing, if a file in a root folder is not tracked
   by git (what is signed must be what is pushed), or if a path is one a client would refuse. A
   tracked file that is gone, deleted or renamed away since HEAD, belongs to the release: it is
   left out of the manifest, the script says so, and you commit its removal with the release;
   it also stops if git would store a file with CRLF line ends, before asking for the key;
3. hashes `client.py`, `client.html` and every listed file, and writes one `root:` line per folder
   of `ROOTS` and one `file` line per file, sorted;
4. takes the tree of `crowdgpt_rs/` at HEAD, downloads the binary of each platform the CI built from
   it and hashes it, for the `crowdgpt-rs` lines. It stops, before asking for the key, when
   `crowdgpt_rs/` has changes that are not committed or a binary of that tree is not published yet
   (push `main` and wait for the crowdgpt-rs workflow). `--without-crowdgpt-rs` signs without these
   lines, and every client then keeps the crowdgpt-rs it has;
5. asks for the key's passphrase once, and stops if the key's public half is not in
   `UPDATE_PUBKEYS` in `client.py`: clients would reject the release;
6. writes `docs/version.txt` and `docs/version.txt.sig`;
7. runs step 3 on what it just wrote.

It commits and pushes nothing: the files and the manifest are committed together in step 4.

```
Signed release 4.24
4.24
sha256_clientpy: 503fdc65...
sha256_clienthtml: e3412ac6...
root: crowdgpt/client/
file crowdgpt/__init__.py: 6eaad66f...
...

signing key: fGrkHBqnBSa6NYhX1Ypoc2zQU+yfTyOLtmtpv0wXyE8=
OK: 147 files listed and matching
OK: release 4.24 verifies under the keys embedded in client.py.
Now, on `main`: git add -A client.py client.html crowdgpt docs/version.txt docs/version.txt.sig && git commit, git push --atomic origin main main:release (one push: main and a fast-forward of release to that commit; nothing else is ever pushed to `release`).
```

The script does not import the client. It runs the part of `client.py` that holds the Ed25519
check, the path rules, the folder scan and the manifest parser (`_client_manifest_code`), so the
files it lists and the paths it accepts are found exactly as a client finds them.

Code: `cmd_release` in [scripts/sign_release.py](../../scripts/sign_release.py#L156),
`_release_files` at [L65](../../scripts/sign_release.py#L65),
`_client_manifest_code` at [L56](../../scripts/sign_release.py#L56), `ROOTS` and `FILES` at
[L32](../../scripts/sign_release.py#L32).

## 3. Verify

```bash
python3 scripts/sign_release.py verify
```

It checks the files as they are now against the signed manifest, with the client's own code:

| Check | Message when it fails |
|---|---|
| `UPDATE_PUBKEYS` is not empty | `FAIL: UPDATE_PUBKEYS in client.py is empty.` |
| The signature verifies under one of those keys | `FAIL: docs/version.txt.sig does not verify against the keys in client.py.` |
| `client.py` and `client.html` have their signed hashes | ``FAIL: client.py/client.html changed after signing (hash mismatch). Run `release` again.`` |
| The files in the manifest's root folders, plus its other `file` lines, are exactly its `file` lines | `FAIL: the manifest and the folder list different files (...)` |
| Each file has its signed hash | ``FAIL: <path> changed after signing (hash mismatch). Run `release` again.`` |
| The manifest's version is `CLIENT_VERSION` | `FAIL: version.txt and CLIENT_VERSION disagree.` |
| With `crowdgpt-rs` lines, each platform has a valid hash | ``FAIL: the manifest names a crowdgpt-rs tree without a valid hash for every platform. Run `release` again.`` |
| The `crowdgpt-rs` tree is HEAD's `crowdgpt_rs/` | ``FAIL: the manifest names crowdgpt-rs tree <tree>, but HEAD's crowdgpt_rs/ is <tree>. Run `release` again.`` |

It reads the root folders and single files from the manifest, as a client does, and prints a `NOTE`
when they differ from `ROOTS` and `FILES` in the script. It also stops, as signing does, when git and
the folder disagree about which files exist.

CI runs it, and fails, on every push to `release`, when the workflow is run by hand or called on `release`,
and on every pull request that targets `release` (`.github/workflows/checks.yml`): `release` holds signed
releases only. It does not run on `main`, nor on pull requests that target it: there the files are expected
to differ from the manifest until the next release is signed. Nor does it run in a fork, which cannot sign
a release. It also runs before publishing release images
(`.github/workflows/xpu-cuda-cpu-images.yml`, `.github/workflows/rocm-images.yml`). It needs git,
which a checkout in CI has.

Code: `cmd_verify` in [scripts/sign_release.py](../../scripts/sign_release.py#L193).

## 4. Commit on `main`, push `main` and `release` together

The repository has two long-lived branches:

| Branch | What it is | What lands on it |
|---|---|---|
| `main` | The development branch. A checkout is normally a development build ([dev-mode.md](dev-mode.md)): the signed files change before the next release is signed. Every pull request targets it. | Pull requests, the maintainer's included, and the release commit. |
| `release` | Releases only. Every commit on it is a signed release: its `docs/version.txt` and `.sig` match its files, and `scripts/sign_release.py verify` passes on it. Clients, `install.sh`, `install.bat` and the release images use it; a checkout of it is in the state `release`. | Nothing but a release commit of `main`, by fast-forward. |

`release` must exist before installers that clone it are on `main`: it was created at 4.26 and has not moved since (4.27 to 4.36 were signed on `main` only); it fast-forwards to the release that ships this change ([CD-085](../for-agents/decision-records/CD-085-merge-and-release-together.md)). A fresh install from it before the next release is a 4.36 client reading `main`, which migrates at the next release.

A release is prepared on `main`, once it holds everything the release should contain:

1. bump `CLIENT_VERSION` (step 1) and sign (step 2: `python3 scripts/sign.py`);
2. commit `client.py`, `client.html`, `crowdgpt` and the two `docs/version.txt*` files together, with
   `git add -A client.py client.html crowdgpt docs/version.txt docs/version.txt.sig` so that a deleted or
   renamed file is committed too (step 3 passes on that commit);
3. `git push --atomic origin main main:release`: one push that moves `main` and fast-forwards `release` to
   that same commit. Atomic means both refs move or neither does, so `release` never lags behind `main`'s
   release commit. Two separate pushes leave a gap: a 4.36 client that checks between them installs the
   new `client.py` and `client.html` from `main` and then reads only `release`, which still describes the
   old version, so it retries for about 9 minutes and refuses to start until `release` is pushed.

Nothing else is ever pushed to `release`: a change to a signed file that is not accompanied by a new
signature breaks it for clients:

- `client.py` or `client.html` changed: updating clients refuse the update until the next release.
- A package file changed: a client that has just installed the new `client.py` cannot fetch its
  package. It retries for about 9 minutes and does not start until the next release.
- A file added in a root folder: no harm to updates, but every checkout and install that has it
  is a development build (step 8) until the next release lists it.

`release` only ever receives a commit that carries the files and the manifest together, so it never
holds the files without the manifest, or the manifest without the files. The retries of step 7 only wait
out the CDN's lag of a few minutes after a push; they are not meant for a `release` that stays out of step.

**Clients up to 4.36 read `main`.** They were installed when `main` held the releases. Such a client
fetches only `main`'s `docs/version.txt` and `.sig`, `client.py` and `client.html` (checked by hash); the rest of
its package then comes from `release`. So it updates as long as `main`'s manifest, `client.py` and
`client.html` are the release's: right after a release commit, until a pull request changes one of those
files (a pull request that touches only other files, the package included, does not close the window).
There is no need to freeze `main`; hold off changes to `client.py`, `client.html` and `docs/version.txt*`
for a while after a release, to give old clients time. That window is the accepted migration path, and the
first release with this layout is made as above for that reason. An old client that updates reads
`release` from then on. One that misses the window stays on its version until a later release, or until it
is reinstalled (the installers clone `release`).

**The first release with this layout is made together with its merge** ([CD-085](../for-agents/decision-records/CD-085-merge-and-release-together.md)).
Clients up to 4.36 also download `crowd_dash.py` and the four `mx250_*.py` modules from the root of
`main` the first time they need them, and this layout moves them into the package. Between the merge
and the release those downloads fail: no overview data, and low-VRAM mode (NVIDIA cards with about 2 GB)
cannot start, so those cards cannot train. Merge, sign and push the release in one sitting. Two more
things wait on that push:

- The changelog workflow verifies the last signed commit with `scripts/sign_release.py`. Until the
  release is pushed, that commit is the old layout's (which has `tools/sign_release.py`), so the
  workflow fails.
- Rebuild the standalone installer binaries from the merged `installer.py`
  (`python3 scripts/build_installer.py`) and replace the assets on the GitHub release. The binaries
  published before this change download `main.zip`, which becomes a development build that never
  updates as soon as `main` moves past the release. The new ones download `release.zip`.

Reinstalling over an install whose `client.py` or `client.html` the client has updated in place stops with "Local changes detected" (those updates count as local changes): if you edited nothing, run `git -C <dir> stash` (or `git -C <dir> checkout -- .`) and rerun the installer, or delete the folder and install again. A checkout the installer is run from that sits on `main` is a development build: the installer warns, stays on `main`, and tells you to `git checkout release` to follow the releases. The exception is an old install: a clean checkout on `main` whose commit `release` contains (`git merge-base --is-ancestor HEAD origin/release`; unreleased commits are not in `release`, so a checkout with work not yet released stays on `main`; a clean checkout at or behind the latest release commit, a developer's included, is switched too, and `git checkout main` takes it back) counts as the installer's own, so rerunning the installer from inside it switches it to `release`.

## 5. The update check

A running client reads `docs/version.txt` and its signature from `release`, and installs nothing
unless:

1. the signature verifies under a key in its own `UPDATE_PUBKEYS`;
2. both hashes, and every `file` line's hash and path, are well formed;
3. the version is newer than its own (never a downgrade, so an old signed release cannot be replayed);
4. the downloaded `client.py` and `client.html` have the signed hashes, `client.py` compiles and
   declares that version, and the page has the dashboard's placeholders.

It then replaces the two files (keeping `.bak` copies) and leaves the manifest it installed from
next to them as `crowdgpt/release-pending.txt` with its signature: the handoff to the new
`client.py`. Details: steps 2 to 7 of [autoupdate.md](autoupdate.md).

Code: `_fetch_remote_version` in [client.py](../../client.py#L298),
`_download_new_client` at [L382](../../client.py#L382),
`_apply_update` at [L410](../../client.py#L410).

## 6. Every start: release, update to finish, or development build

Before importing anything of its own, `client.py` decides from the disk alone, with no network:

| Case | What is on disk | What it does |
|---|---|---|
| A release | A signed manifest of its own version (`crowdgpt/release.txt`, kept by the last install, or `docs/version.txt` in a checkout), every file it lists, each with its hash, and no other file in its root folders. | Imports the package. |
| An update to finish | The handoff `crowdgpt/release-pending.txt` of its own version, or no `crowdgpt/client/` at all (the first update from a single-file client). | Step 7. |
| A development build | Anything else: files edited, missing or added, a manifest of another version, or none. | Uses the files as they are. Nothing is fetched, changed or refused. |

A manifest on disk counts only if its signature verifies under the keys in `client.py`.

Code: `_must_fetch` and `_release_matches` near `_ensure_package` in
[client.py](../../client.py#L814); `_signed_manifest` at [L447](../../client.py#L447) and
`_local_release` at [L463](../../client.py#L463).

## 7. Finish an update

1. Read the signed manifest again. It must be of this version (a newer one hands over to that
   release's `client.py`, as in step 5) and must list files.
2. For each `file` line: skip the file if the copy on disk already has the hash; otherwise download
   it from `release`, compare it with the hash, and check that it compiles if it is Python.
3. Hold everything in memory. One failure and nothing is written; the attempt is retried after 5,
   15, 30, 60, 120 and 300 seconds.
4. Write each file under a temporary name, flush it to disk, rename it into place.
5. Remove a file the previous release listed and this one does not, only if it still has the hash
   that release gave it. Any other file stays: it is someone's work.
6. Keep the manifest as `crowdgpt/release.txt` with its signature, after every file, so an
   interrupted run leaves no record of a finished install. Then remove the handoff.

Code: `_install_package` in [client.py](../../client.py#L865), `_save_release`
at [L488](../../client.py#L488).

## 8. Every start: compare the files with the release

Once the package is imported, the client hashes `client.py`, `client.html`, every listed file and
every file in the root folders, and compares them with the signed manifest of its version on disk. About 3 ms.

| State | Meaning |
|---|---|
| `release` | Every listed file has its hash, and the root folders hold no other file. |
| `dev` | A listed file differs or is missing, or a root folder holds a file the manifest does not list. The client says so once, shows a notice in the dashboard, and offers updates instead of installing them. |
| `unknown` | No signed manifest of this version on disk. |

It reports and nothing else. `--doctor` shows it on the `package` line. See
[dev-mode.md](dev-mode.md).

Code: `_package_state` in
[crowdgpt/client/core/package_state.py](../../crowdgpt/client/core/package_state.py#L21).

## 9. On request only: repair

`python client.py --repair`, or the Repair button of the dev-mode notice. It reads the signed
manifest online at that moment (never the copy on disk), checks every download against it before
writing anything, puts back each file that differs, and keeps what it replaces as `<name>.bak`.
A file in a root folder that the release does not list is set aside as `<name>.bak` too. It changes
nothing for a client whose version no release describes. See [repair-mode.md](repair-mode.md).

Code: `_repair` in [client.py](../../client.py#L959).

## What each check refuses

| Check | Refuses | Where |
|---|---|---|
| Signature | A manifest no key in `client.py` signed | steps 3, 5, 6, 7, 8, 9 |
| Version | A downgrade; a manifest of another version for this client's files | steps 3, 5, 6, 7, 8 |
| Path rules | A manifest naming an absolute path, one with `..`, `client.py` as a `file`, or a `root` that is not a folder | everywhere a manifest is read |
| File hash | Any file whose bytes are not the signed ones | steps 3, 5, 7, 9 |
| Exact list | A listed file missing, or a root folder holding a file the manifest does not list | steps 2, 3 (stop); 6, 8 (development build, reported, never changed) |

Nothing a client runs comes from anywhere but a file whose hash a signed manifest gives, except in
a development build, which runs the files its developer put there.

## SENECA Lab desktop updates

The client pins a separate Ed25519 public key in `crowdgpt/client/app/lab_update.py`.
It can authorise executable Lab packages that run with the user's permissions.
Only the desktop v1 Lab verifier accepts this delegation. Keep the key out of
`client.py` and the CrowdGPT release key list. Permanent CrowdGPT keys retain
their existing Lab authority. Temporary keys remain excluded.

Before shipping a client that adds or changes the key, confirm its fingerprint
with the SENECA maintainer through an independent channel. The SHA-256 of the
32 raw public key bytes is `0ac3e402f2a1ab0a47d56babfac8798fb3958ffd80a02e40e8a380b9c0573f47`.
Rotation or revocation requires a signed CrowdGPT client release. Updated clients
recheck cached manifests and fall back to a trusted package if a key is removed.
Older clients keep their original trust list.

For each compatible Lab release, review the code, test the desktop bridge and
publish `SENECA-Lab.zip` at the matching tag in `seneca-lm/seneca-lm`. Download it
again and compare its SHA-256 with the tested package. For example, for
`lab-v1.0.0-beta.4.15`, run this from a reviewed client checkout with
`cryptography` installed and an encrypted PEM stored outside both repositories.

```sh
python -I scripts/sign_lab_update.py 4.15 SENECA-Lab.zip --key /secure/lab.pem
```

The offline tool signs and verifies the manifest. Publish only `desktop-v1.json`
at the root of the SENECA repository's `lab-updates` branch. Renew the manifest
within 30 days using the same ZIP bytes. Any change to the package requires a
higher version, including a rollback to earlier code.

## What has and has not been exercised

- The real `sign_release.py release` and `verify` were run with a throwaway key on a copy of the
  repository: 147 files, both checks passing. A single-file install then fetched the package from a
  local server serving that copy, and its next start was a `release` without the network.
- The real `client.py` of that signed copy started offline as a `release`; as a development build
  with a file edited (`crowdgpt/__init__.py` too), a file added in `crowdgpt/client/`, a file
  deleted, and `CLIENT_VERSION` raised; and still as a `release` with a file added outside the root
  folder (`crowdgpt/extra.py`).
- The handoff, the removal of files a release dropped, the path rules and the refusals are
  covered by the tests in `tests/test_client/` (`test_package.py`, `test_package_fetch.py`,
  `test_package_state.py`, `test_repair.py`).
- Not done: signing with the real key, a CI run of `verify` on this format, Windows and macOS.
