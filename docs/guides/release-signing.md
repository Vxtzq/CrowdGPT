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
        A["1. Bump CLIENT_VERSION"] --> B["2. sign.py: commit the files, list and hash them,<br/>sign the manifest, commit it on top"]
        B --> C["3. verify: check it as a client would,<br/>the working tree and the signed commit"]
        C --> D["4. Push both commits"]
    end
    subgraph CL["On every client"]
        E["5. Update check: signature, newer version,<br/>client.py and client.html from the signed commit, hashes"]
        F["6. Start: release, update to finish,<br/>or development build"]
        G["7. Finish an update: fetch the listed files<br/>from the signed commit, each against its hash"]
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
from the throwaway run (150 `file` lines, shortened here; the version and hashes are those of the
checkout at the time):

```
4.26
sha256_clientpy: 608caa1216b5f326ad2978f937b2b362fab3d2cbceedc16f8ff7ea8b0a7a0ab0
sha256_clienthtml: c229a1d2bbec6baebd818c5e5d305083cb0e1dc73d1f0187bba0649a36a2a66c
commit: 738cd2f3dbcd4ca07fe5ab690ee6850765c54068
root: crowdgpt/client/
file crowdgpt/__init__.py: 6eaad66fef4e3a9e3390292bba071ef5484595b99d3eee8865c8903910a0db9d
file crowdgpt/__main__.py: 001c0e672c6ddf87da284b0c15caecf2732938c0b62efae46e9628a6e1c1b526
file crowdgpt/client/__init__.py: 3c80c18436a9d1245eb43d12bad0369c24d40a662381fcf3bf4f313d232dbb68
...
file crowdgpt/client/training/trainstep.py: 199467541f023516ffe2e6c48eba313bebd9efd9dcb287698533e5d130ae50c1
...
```

| Line | Meaning |
|---|---|
| first line | The version. It must equal `CLIENT_VERSION` in the signed `client.py`. |
| `sha256_clientpy`, `sha256_clienthtml` | The two files the updater installs. Every client ever released reads these two keys. |
| `commit: <40 hex>` | The git commit that holds exactly the signed files. A client downloads every file of the release from it (`https://raw.githubusercontent.com/Vxtzq/CrowdGPT/<commit>/<path>`), so a change merged into `main` after signing cannot make a hash fail. The manifest itself is still read from `main`. Only exactly 40 lowercase hex digits count: anything else (a short id, capitals, a branch name, a path) is read as if the line were absent, and a second `commit:` line makes both absent. A manifest without it (a release signed before it existed) has its files downloaded from `main`, as before. |
| `root: <folder>/` | A folder the release owns whole. See below. |
| `file <path>: <sha256>` | Every other file of the release, one line each, inside a root folder or not. This list is the whole release: the client fetches exactly these files and judges release or development build by them. |
| `expires` | Only in releases signed before this branch. Clients no longer read it: an old release cannot be installed anyway, since only a newer version is, and a date would stop updates, first installs and `--repair` whenever no release is signed for a while. |

Every hash is the SHA-256 of the file as git stores it at the signed commit, byte for byte: the bytes a
client downloads from `raw.githubusercontent.com/.../<commit>/<path>` and hashes as they are. The repository
stores these files with LF (`.gitattributes` says `text eol=lf` for `*.py`, `client.html` and the manifest),
and `release` refuses a file that would be committed with CRLF, because a client compares its own copy
with Windows line ends turned into `\n` (so a Windows checkout still matches) and a blob with CRLF could
not be both what is downloaded and what is recognised on disk.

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
| Start (step 6) and dev-mode check (step 8) | A change: a development build, `dev`, the file named | Ignored |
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

Clients from before the `file` lines and the `commit:` line read them as keys they do not know, and
ignore them (`_parse_manifest` of the released `client.py` keeps every `key: value` line it does not
use), so a manifest with the new lines is still a valid one for them: they install `client.py` and
`client.html` from `main`, as they always did.

Code: `_signed_path` and `_signed_files_on_disk` in
[client.py](../../client.py#L231); `_parse_manifest` at
[L252](../../client.py#L252), `_release_base`, the one place that builds the download address from a
manifest, just below it.

## 1. Bump `CLIENT_VERSION`

`CLIENT_VERSION` in `client.py` is the client's only version number. The package has none of its
own: `crowdgpt.client.__version__` returns `CLIENT_VERSION`, and `pyproject.toml` reads it.

## 2. Sign

```bash
python3 scripts/sign.py                 # the same as: python3 scripts/sign_release.py release
```

One command, two commits, no push. The key defaults to `~/release.pem` (`--key` to change it). The
script:

1. reads `CLIENT_VERSION` from `client.py`, and stops if `client.html` is missing;
2. lists every file in the `ROOTS` folders, adds `FILES`, and compares that list with
   `git ls-files`. It stops if one of `FILES` is missing, if a file in a root folder is not tracked
   by git (what is signed must be what is pushed), or if a path is one a client would refuse. A
   tracked file of a root folder that is gone is not a stop: **a release that deletes or renames a
   release file is allowed, and the deletion belongs to it** (see the next point);
3. stops if anything outside the release files is staged: it would end up in the release commit.
   A release file deleted or renamed since HEAD (`rm`, `git rm` or `git mv`, staged or not) counts as
   one of the release files, so it is not "other". Edits that are not staged stay where they are and
   are not committed;
4. asks for the key's passphrase once, and stops if the key's public half is not in
   `UPDATE_PUBKEYS` in `client.py`: clients would reject the release. It also stops when a release
   file would be committed with CRLF line ends (tried in a throw-away git index, so nothing real is
   touched; `.gitattributes` makes git store LF, so this only happens where it does not apply).
   Steps 1 to 4 happen before anything is committed;
5. **commits the release files** (`client.py`, `client.html`, the roots and files it signs, and the
   removal of the ones that are gone) if they differ from HEAD, as `release <version>: client files`.
   When they already equal HEAD there is nothing to commit and HEAD is the signed commit;
6. hashes `client.py`, `client.html` and every listed file as committed there (`git show
   <commit>:<path>`, byte for byte, which is what clients download), and writes the version, the
   hashes, a `commit:` line with the id of that commit, one `root:` line per folder of `ROOTS` and
   one `file` line per file, sorted;
7. writes `docs/version.txt` and `docs/version.txt.sig`, and runs step 3 of this guide on what it
   just wrote;
8. **commits those two files on top**, as `release <version>: signed manifest`.

```
Committed the release files: 1 changed (crowdgpt/client/training/trainstep.py).
Signed release 4.26
4.26
sha256_clientpy: 608caa12...
sha256_clienthtml: c229a1d2...
commit: 738cd2f3dbcd4ca07fe5ab690ee6850765c54068
root: crowdgpt/client/
file crowdgpt/__init__.py: 6eaad66f...
...

signing key: Rhksie8BIRnfRDo9ahz8dwaA6W+bT1oJXD5LfWTfG00=
OK: working tree: 150 files listed and matching
OK: commit 738cd2f3dbcd: client.py, client.html and 150 files match, the files clients download
OK: release 4.26 verifies under the keys embedded in client.py.
Committed the manifest on top of 738cd2f3dbcd. Clients download the release's files from that commit.
Now push both commits together:  git push
     The signed commit must stay reachable on GitHub: push the branch as it is, and merge it without squashing or
     rebasing (or push straight to main). Until the next release, clients that still fetch client.py and
     client.html from main need those two files unchanged there.
```

The script does not import the client. It runs the part of `client.py` that holds the Ed25519
check, the path rules, the folder scan and the manifest parser (`_client_manifest_code`), so the
files it lists and the paths it accepts are found exactly as a client finds them.

Code: `cmd_release` in [scripts/sign_release.py](../../scripts/sign_release.py#L200),
`_release_files` at [L64](../../scripts/sign_release.py#L64),
`_commit_release`, which commits the release files and refuses what would be swept in, at
[L99](../../scripts/sign_release.py#L99), `_client_manifest_code` at
[L55](../../scripts/sign_release.py#L55), `ROOTS` and `FILES` at
[L31](../../scripts/sign_release.py#L31).

## 3. Verify

```bash
python3 scripts/sign_release.py verify
```

It checks the files against the signed manifest, with the client's own code, in two places and
says which it checked:

- **the working tree**, the files as they are now (`OK: working tree: ...`), as it always did;
- **the signed commit**, the files at the commit the manifest names (`git show <commit>:<path>`),
  which are what clients download (`OK: commit ...`). Their bytes are hashed as stored: no line-end
  conversion, because a client makes none on a download. Only when that commit is in the repository:
  a shallow checkout does not have it, and the script says so with a `NOTE` and checks the working
  tree alone. A manifest without a `commit:` line (an old release) gets a `NOTE` too.

| Check | Message when it fails |
|---|---|
| `UPDATE_PUBKEYS` is not empty | `FAIL: UPDATE_PUBKEYS in client.py is empty.` |
| The signature verifies under one of those keys | `FAIL: docs/version.txt.sig does not verify against the keys in client.py.` |
| `client.py` and `client.html` have their signed hashes | ``FAIL: client.py/client.html changed after signing (hash mismatch). Run `release` again.`` |
| The files in the manifest's root folders, plus its other `file` lines, are exactly its `file` lines | `FAIL: the manifest and the folder list different files (...)` |
| Each file has its signed hash | ``FAIL: <path> changed after signing (hash mismatch). Run `release` again.`` |
| The manifest's version is `CLIENT_VERSION` | `FAIL: version.txt and CLIENT_VERSION disagree.` |
| A `commit:` line is one a client would use | ``FAIL: the manifest's `commit:` line is not 40 lowercase hex digits ...`` |
| Each signed file is in the commit and has its signed hash there, byte for byte | `FAIL: <path> is not in commit <id>, ...` / `FAIL: <path> in commit <id> is not the signed one ...` (with `, and it is stored with CRLF line ends` when that is why) |
| The commit is an ancestor of HEAD | `NOTE:` only: a squash or a rebase gave the commit an id that is no longer in the history |

It reads the root folders and single files from the manifest, as a client does, and prints a `NOTE`
when they differ from `ROOTS` and `FILES` in the script. It also stops, as signing does, when git and
the folder disagree about which files exist.

CI runs it on every push to `main` in `.github/workflows/checks.yml`, not on pull requests, since
contributors cannot sign. That checkout has the whole history (`fetch-depth: 0`), so **CI checks the
signed commit as well as the working tree**. The image workflows reuse that job
(`xpu-cuda-cpu-images.yml` calls `checks.yml`, and so does `rocm-images.yml`), which is what stands
before publishing. Only the `publish` job of `rocm-images.yml` runs `verify` again on its own, with a
shallow checkout: there the commit is not available and the script says so with a `NOTE`, which is
fine, since `checks.yml` has checked it. The working-tree check also means that CI **fails on a
signed file changed on `main` after signing**, and that is wanted: see step 4 for what that change
does to installs.

Code: `cmd_verify` in [scripts/sign_release.py](../../scripts/sign_release.py#L253), `_verify_commit`
at [L285](../../scripts/sign_release.py#L285).

## 4. Push both commits, and keep the signed one reachable

```bash
git push                                # the release commit and the manifest commit, together
```

Both commits go up together: a client that sees the new manifest on `main` must find its commit on
GitHub. Clients download the release's files from the signed commit, so it has to stay there:
merge the two commits as they are (a merge commit or a fast-forward; no squash and no rebase, which
give commits new ids and leave the signed one out of the history), or push them straight to `main`.
`verify` notes a commit that is not an ancestor of HEAD.

**Still merge nothing into a signed file until the next release** (`client.py`, `client.html`,
`crowdgpt/client/`, `crowdgpt/__init__.py`, `crowdgpt/__main__.py`). The commit protects one thing:
a client that **updates** with this layout gets exactly the signed files, whatever `main` holds by
then. It does not protect everything that reads `main`:

- **Clients with the `commit:` mechanism that update** (the release that introduced it and later)
  download `client.py`, `client.html` and the package from the signed commit. A change merged into
  `main` afterwards does not make their update fail or install other bytes.
- **Fresh installs and checkouts from `main`.** `install.sh` and `install.bat` clone `main`, and a
  checkout decides release or development build from `docs/version.txt` in its own working tree
  (`_local_release` and `_release_matches`, step 8 below, and [autoupdate.md](autoupdate.md)). A signed file
  changed on `main` after signing no longer has its hash there, so **every fresh install and every
  `git pull` is a development build until the next release**: updates go from `auto` to `ask`, and
  the dashboard shows the development notice. CI's `verify` fails on `main` for the same reason.
- **Clients that predate the commit** (every already-released one, single-file or not) download
  `client.py` and `client.html` from `main` (`CLIENT_URL` and `HTML_URL` of their `client.py`) and
  compare them with the signed hashes. A change merged into `client.py` or `client.html` after
  signing makes them refuse the update until the next release, for as long as such clients exist.
  They never download a package file from `main`: they install the signed `client.py`, and that one
  fetches the package from the commit.
- A file added in a root folder: no harm to updates, but every checkout and install that has it
  is a development build (step 8) until the next release lists it.
- A release signed without `commit:` (before it existed) is downloaded from `main` by every client:
  for it, merge nothing into any signed file after signing, as before: a package file changed on
  `main` no longer matches its hash, and a client that updates retries for about 9 minutes and does
  not start until the next release.

## 5. The update check

A running client reads `docs/version.txt` and its signature from `main` (the manifest is always
read from there), and installs nothing unless:

1. the signature verifies under a key in its own `UPDATE_PUBKEYS`;
2. both hashes, and every `file` line's hash and path, are well formed;
3. the version is newer than its own (never a downgrade, so an old signed release cannot be replayed);
4. the downloaded `client.py` and `client.html`, taken from the commit the manifest names (from
   `main` when it names none), have the signed hashes, `client.py` compiles and declares that
   version, and the page has the dashboard's placeholders.

It then replaces the two files (keeping `.bak` copies) and leaves the manifest it installed from
next to them as `crowdgpt/release-pending.txt` with its signature: the handoff to the new
`client.py`, which carries the commit. Details: steps 2 to 7 of [autoupdate.md](autoupdate.md).

Code: `_fetch_remote_version` in [client.py](../../client.py#L306),
`_download_new_client` at [L330](../../client.py#L330),
`_apply_update` at [L347](../../client.py#L347).

## 6. Every start: release, update to finish, or development build

Before importing anything of its own, `client.py` decides from the disk alone, with no network:

| Case | What is on disk | What it does |
|---|---|---|
| A release | A signed manifest of its own version (`crowdgpt/release.txt`, kept by the last install, or `docs/version.txt` in a checkout), every file it lists, each with its hash, and no other file in its root folders. | Imports the package. |
| An update to finish | The handoff `crowdgpt/release-pending.txt` of its own version, or no `crowdgpt/client/` at all (the first update from a single-file client). | Step 7. |
| A development build | Anything else: files edited, missing or added, a manifest of another version, or none. | Uses the files as they are. Nothing is fetched, changed or refused. |

A manifest on disk counts only if its signature verifies under the keys in `client.py`.

Code: `_must_fetch` and `_release_matches` near `_ensure_package` in
[client.py](../../client.py#L827); `_signed_manifest` at [L428](../../client.py#L428) and
`_local_release` at [L454](../../client.py#L454).

## 7. Finish an update

1. Take the signed manifest of the release to finish. When the handoff names a commit, that is the
   handoff itself: the release the old client was told to install, used as it is and not read online,
   so the version installed is exactly that signed release even if a newer one has been published
   since. Otherwise (a handoff from a release signed before `commit:`, or no handoff at all: the
   first update from a single-file client) the manifest is read online again. It must be of this
   version and list files; a newer one hands over to that release's `client.py`, as in step 5. This
   last case is only a fallback for old manifests: with a commit the files of this version are never
   gone, so there is no newer release to wait out. A commit can still be gone for another reason (a
   squash or rebase merge gave it a new id, or it was never pushed): when the last retry under a
   handoff commit has failed, the client reads the live manifest once and installs that instead when
   it is a newer release (its `client.py` takes over, as above) or the same version at another commit,
   and otherwise gives up as before. Code: `_live_release_instead_of_handoff`.
2. For each `file` line: skip the file if the copy on disk already has the hash; otherwise download
   it from the commit the manifest names (from `main` when it names none), compare it with the
   hash, and check that it compiles if it is Python.
3. Hold everything in memory. One failure and nothing is written; the attempt is retried after 5,
   15, 30, 60, 120 and 300 seconds.
4. Write each file under a temporary name, flush it to disk, rename it into place.
5. Remove a file the previous release listed and this one does not, only if it still has the hash
   that release gave it. Any other file stays: it is someone's work.
6. Keep the manifest as `crowdgpt/release.txt` with its signature, after every file, so an
   interrupted run leaves no record of a finished install. Then remove the handoff.

Code: `_install_package` in [client.py](../../client.py#L883), `_handoff_release`
at [L433](../../client.py#L433), `_save_release` at [L478](../../client.py#L478).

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
manifest online at that moment (never the copy on disk), downloads every file from the commit that
manifest names (from `main` when it names none), checks every download against it before
writing anything, puts back each file that differs, and keeps what it replaces as `<name>.bak`.
A file in a root folder that the release does not list is set aside as `<name>.bak` too. It changes
nothing for a client whose version no release describes. See [repair-mode.md](repair-mode.md).

Code: `_repair` in [client.py](../../client.py#L981).

## What each check refuses

| Check | Refuses | Where |
|---|---|---|
| Signature | A manifest no key in `client.py` signed | steps 3, 5, 6, 7, 8, 9 |
| Version | A downgrade; a manifest of another version for this client's files | steps 3, 5, 6, 7, 8 |
| Path rules | A manifest naming an absolute path, one with `..`, `client.py` as a `file`, or a `root` that is not a folder | everywhere a manifest is read |
| File hash | Any file whose bytes are not the signed ones | steps 3, 5, 7, 9 |
| Commit | A `commit:` line that is not exactly 40 lowercase hex digits (read as absent, so never part of a URL, and `verify` fails on it); files at the commit that are not the signed ones; at signing, other staged changes, untracked files in a root, a key clients do not trust | steps 2, 3 (stop); 5, 7, 9 (as absent) |
| Exact list | A listed file missing, or a root folder holding a file the manifest does not list | steps 2, 3 (stop); 6, 8 (development build, reported, never changed) |

Nothing a client runs comes from anywhere but a file whose hash a signed manifest gives, except in
a development build, which runs the files its developer put there.

## What has and has not been exercised

- The real `sign_release.py release` and `verify` were run with a throwaway key on a copy of the
  repository: 147 files, both checks passing. A single-file install then fetched the package from a
  local server serving that copy, and its next start was a `release` without the network.
- The real `client.py` of that signed copy started offline as a `release`; as a development build
  with a file edited (`crowdgpt/__init__.py` too), a file added in `crowdgpt/client/`, a file
  deleted, and `CLIENT_VERSION` raised; and still as a `release` with a file added outside the root
  folder (`crowdgpt/extra.py`).
- The `commit:` line: `release` was run for real in scratch git repositories (throwaway key): two
  commits, `commit:` the first one's id, refusals of staged changes, untracked files and an unknown key,
  deletions and renames of release files (staged or not) committed with the release, a file that would
  be stored with CRLF refused, and `verify` against the commit, byte for byte
  (`tests/test_scripts/test_sign_release.py`). A release signed that
  way was served over HTTP from a local server, under `/<commit>/` and `/main/` with a change merged
  into `main` after signing, and a single-file install fetched its package from `/<commit>/` only,
  then started as a `release` without the network (`tests/test_e2e/test_commit_install.py`). The handoff
  with and without a commit, the fallback to the live manifest when the handoff's commit is gone, and
  `--repair` from the commit, are in `tests/test_client/test_release_commit.py`.
- The handoff, the removal of files a release dropped, the path rules and the refusals are
  covered by the tests in `tests/test_client/` (`test_package.py`, `test_package_fetch.py`,
  `test_package_state.py`, `test_repair.py`).
- Not done: signing with the real key, pushing a signed release to GitHub and downloading from
  `raw.githubusercontent.com/.../<commit>/` (the commit address is assumed to be served for any commit of
  the repository, as GitHub does today), a CI run of `verify` on this format, Windows and macOS.
