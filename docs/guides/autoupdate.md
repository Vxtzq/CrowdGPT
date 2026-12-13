# How the client updates itself

A CrowdGPT client updates without the volunteer doing anything: it finds a new signed release,
replaces its entry point, restarts, and then fetches the rest of its code. This guide follows one
update from start to finish.

Paths are relative to the repository root. Line numbers are those of the commit that last changed
this file; the name next to each link is what to search for if they have moved. Terminal output and
screenshots come from real runs against a locally signed release (the release address and the
public key in `client.py` replaced by local ones, nothing else).

Related: [dev-mode.md](dev-mode.md) for what happens when files differ from the release,
[repair-mode.md](repair-mode.md) for putting a damaged install back, and
[release-signing.md](release-signing.md) for how a release is signed and every check made
against it, and [SECURITY.md](../../SECURITY.md) for the keys.

## The process

```mermaid
flowchart TD
    A["1. A maintainer signs a release<br/>docs/version.txt + .sig, naming a commit"] --> B["2. A running client looks for a release<br/>at start and between rounds"]
    B --> C{"3. Is it allowed to update?<br/>policy, CROWDGPT_NO_UPDATE, dev mode"}
    C -- "off, or not approved" --> B
    C -- yes --> D["4. Read the manifest and verify its signature"]
    D --> E["5. Download client.py and client.html<br/>from the signed commit, check both against the manifest"]
    E --> F["6. Replace the two files, keep .bak copies,<br/>leave the handoff manifest"]
    F --> G["7. Restart"]
    G --> H["8. The new client.py checks its package<br/>before importing it"]
    H -- "release: exactly the files<br/>its signed manifest lists" --> I2
    H -- "anything else:<br/>development build, left alone" --> I2
    H -- "handoff of step 6,<br/>or no package at all" --> I["9. Show the update screen"]
    I --> J["10. Download each package file from the signed commit,<br/>check each against the manifest"]
    J -- "a download fails" --> K["11. Wait and try again<br/>5, 15, 30, 60, 120, 300 s"]
    K --> J
    J --> L["12. Write the files, then keep the manifest,<br/>remove the handoff"]
    L --> I2["Import the package"]
    I2 --> M["13. Compare the files on disk with the release:<br/>release, dev or unknown"]
    M --> N["14. Start"]
```

Steps 2 to 7 are done by the client that is running, the old one. Steps 8 to 14 are done by the
new `client.py`. That split is why the update has two halves: an installed client only knows how
to replace `client.py` and `client.html`, so the new `client.py` has to fetch everything else
itself.

## 1. A maintainer signs a release

A release is the git commit named in `docs/version.txt` when it is signed. That file, the
manifest, lists the version, a hash for `client.py`, one for `client.html`, that commit, one `file`
line for every other file of the client. Its shape, with made-up values:

```
4.24
sha256_clientpy: 9f2c...e41a
sha256_clienthtml: 07b1...c9d0
commit: 3b9d0c1e5a7f4d2b8c6e0a1f9d7b5c3e1a2f4d6b
root: crowdgpt/client/
file crowdgpt/__init__.py: 41d0...7a3e
file crowdgpt/client/core/config.py: 5e3c...1b77
file crowdgpt/client/training/rounds.py: 3a1f...88d2
...
```

`docs/version.txt.sig` is its Ed25519 signature. The public keys are in `client.py`.

**The commit.** `commit:` is the id of the commit that holds exactly the signed files. One command
(`python3 scripts/sign_release.py release`) commits the release files if they differ from HEAD,
writes that commit's id into the manifest, signs it, and commits the manifest and its signature
on top; both commits are then pushed. A client reads the manifest from `main`, but downloads every
file of the release from that commit: `https://raw.githubusercontent.com/Vxtzq/CrowdGPT/<commit>/<path>`
for `client.py`, `client.html` and each package file. A commit never changes, so what `main` has
become since does not matter, and a release's files stay available after the next one is published.
The id is only used if it is exactly 40 lowercase hex digits; anything else is read as absent and
the files then come from `main`, which is also what a release signed before the line existed gets.

The `file` lines are the whole list of the release. A `root:` line (`root: crowdgpt/client/`) names
a folder the release owns whole: a file in it that the manifest does not list makes a development
build. The signing script writes both, from `ROOTS` (folders) and `FILES` (single files, here
`crowdgpt/__init__.py` and `crowdgpt/__main__.py`) in `scripts/sign_release.py`, caches excluded,
and stops if git does not track a file. `client.py` names no path of the release, and refuses a
manifest with an unsafe path or a root that is not a folder. Clients from before these lines (the `file`
and `root:` lines, and `commit:`) read them as unknown keys and ignore them. Every line, and
each check made against it: [release-signing.md](release-signing.md).

Code: `cmd_release` and `_release_files` in [scripts/sign_release.py](../../scripts/sign_release.py);
`_signed_path` in [client.py](../../client.py#L222), and `_parse_manifest`, which reads the `file`
and `root:` lines and the `commit:` line, at [L252](../../client.py#L252); `_release_base`, which turns
a manifest into the address its files are downloaded from, just below it. Procedure:
[SECURITY.md](../../SECURITY.md).

## 2. A running client looks for a release

The client checks in two places:

- **At start**, in headless mode, before training: `_check_at_start`, called by `main` in
  [crowdgpt/client/app/cli.py](../../crowdgpt/client/app/cli.py#L50). With the policy `ask` it only
  says in the log that a newer release is available and how to install it. The desktop window
  does the same from its warm-up thread, [app/hw_warmup.py](../../crowdgpt/client/app/hw_warmup.py#L58).
- **Between two rounds**, never during one and never while an upload is in flight:
  `_check_updates_between_rounds` in
  [app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L89).

Both end in `check_for_update` in [client.py](../../client.py#L381). `--no-update` turns all of
this off (a launcher or a container then manages the files).

## 3. Is it allowed to update?

Three things can stop an update before anything is downloaded.

**The update policy**, chosen once in the desktop window or set with `CROWDGPT_UPDATE_POLICY`:

| Policy | What happens when a release is found |
|---|---|
| `auto` | It is installed. The default in headless, web and Docker. |
| `ask` | The dashboard announces it; nothing is installed until "Update now" is pressed. |
| `off` | Nothing. |
| not chosen yet (desktop) | Nothing until the question in the window is answered. |

**Turning updates off.** `CROWDGPT_NO_UPDATE=1` (or `--no-update`) stops every update check.
ROCm builds of PyTorch update like the others since 4.24 (#257). Up to 4.23 they updated only with
`CROWDGPT_ROCM_AUTOUPDATE=1`; that variable is now deprecated: the client logs a warning once when it
is set, and on ROCm only `0` is read, as `CROWDGPT_NO_UPDATE=1`.

**Dev mode.** When the files on disk differ from the signed release (see step 13), `auto` behaves
as `ask`, wherever it was set. An update would overwrite the edited files, so it is offered and
never installed unasked. The client says so once at start:

```
[INFO] dev mode: 1 file(s) differ from the signed release 4.23 (crowdgpt/client/training/trainstep.py); they are used as they are, and updates are offered, never installed unasked
```

See [dev-mode.md](dev-mode.md).

Code: `_update_mode`, `_no_update_env` and `_dev_mode` in
[app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L23).

## 4. Read the manifest and verify its signature

The client downloads `docs/version.txt` and its signature (always from `main`: it is where the
newest release is announced), and checks the signature against the keys it carries. A manifest that fails the check, or carries a malformed hash or path, is
treated as if there were none. Then the version is compared: only a version newer than the
running one is an update. A downgrade is never installed.

Code: `_fetch_remote_version` in [client.py](../../client.py#L306), `_verify_manifest` at
[L243](../../client.py#L243), `ed25519_verify` at [L198](../../client.py#L198).

## 5. Download `client.py` and `client.html`

Both files are downloaded from the commit the manifest names (from `main` when it names none) and
each is compared with its hash in the manifest. The new `client.py` must also compile and declare
the announced version, and the page must look like the dashboard. One failed check and nothing is
installed.

Code: `_download_new_client` in [client.py](../../client.py#L330).

## 6. Replace the two files

The current files are copied to `client.py.bak` and `client.html.bak`, the new ones are written
under a temporary name, then renamed into place. If anything fails half-way the copies are put
back.

An update is these two files. `_apply_update` refuses fewer than two and ignores anything after
them.

It then leaves the signed manifest it installed from next to them, as
`crowdgpt/release-pending.txt` with its signature: the handoff that tells the new `client.py` it
has an update to finish (step 8) and, through its `commit:` line, which release that is.

Code: `_apply_update` in [client.py](../../client.py#L347).

## 7. Restart

The client starts itself again with the same arguments. When the update landed between two
rounds, the new process logs back in and resumes training by itself.

Code: `_restart_self` in [client.py](../../client.py#L388).

## 8. The new `client.py` checks its package

From here on it is the new `client.py` that runs. Before importing any of its own code it decides,
from the disk alone, which of three cases it is in:

| Case | What is on disk | What it does |
|---|---|---|
| A release | A signed manifest of its own version (`crowdgpt/release.txt`, kept by step 12, or `docs/version.txt` in a checkout), every file it lists with its hash, and no other file in its root folders. | Imports the package and goes on to step 13. |
| An update to finish | The handoff of step 6, a signed manifest of its own version; or no `crowdgpt/client/` folder at all (the first update from a single-file client, whose updater writes no handoff). | Goes on with step 9. A handoff that names a commit is the release to install (step 10). |
| A development build | Anything else: edited, missing or added files, a manifest of another version, or none. | Uses the files as they are. Nothing is fetched, changed or refused, and the network is not used. |

The signed manifest is the only record of which release the files are: the package carries no
version number of its own (`crowdgpt.client.__version__` simply returns `CLIENT_VERSION`).

A development build is meant to hold work in progress, so this step never stops it: a module
refactored away, a file added, a `CLIENT_VERSION` raised before the release is signed, no network.
If the code itself cannot run, the error is Python's own, at import. Step 13 then says how the files
differ from the release, and [repair-mode.md](repair-mode.md) puts them back when asked.

Code: `_ensure_package` in [client.py](../../client.py#L827), `_must_fetch` and `_release_matches`
just below it, `_local_release` at [L454](../../client.py#L454), `PENDING_FILE` at
[L407](../../client.py#L407).

## 9. Show the update screen

Downloading the package takes a moment, and the dashboard cannot be shown yet: its code is in the
package being fetched. So `client.py` shows a small screen of its own where the interface will be.

In the desktop window:

<img src="../screenshots/update-screen-desktop-downloading.png" width="420" alt="The client's own window while it downloads its package: file 19 of 145">

In the browser, when the client runs with `--web`, at the address the web UI will use:

<img src="../screenshots/update-screen-web-downloading.png" width="560" alt="The browser at the web UI's address while the client downloads its package: file 19 of 145">

In a terminal (`--headless`, Docker logs) the same steps are printed as plain lines:

```
[update] CrowdGPT is getting the files of version 4.23.
[update] Checking the new version.
[update] progress is also shown at http://127.0.0.1:33821/
[update] Downloading file 1 of 145.
[update] Downloading file 15 of 145.
[update] Downloading file 29 of 145.
```

The screen is a constant inside `client.py`, loads nothing from the network or the disk, and
shows the step, the counts and the version only. On a normal start none of this exists: no
window, no port, no import.

**Language.** The screen speaks English, French, Spanish, German or Turkish, the languages of the
dashboard. The page picks one itself from the language list of the browser (`navigator.languages`;
in the desktop window, the language of the system, which Qt WebEngine reports): the first entry
whose primary subtag is one of the five (`fr-CA` gives French, `es-419` Spanish), English when none
is. There is no setting to save and no option; nothing about the choice is sent anywhere, and the
web status server stays GET-only. Every sentence on the page is translated, and the status carries,
next to its English `text` and `reason`, a message key for each (`key`, `reason_key`, such as
`step_downloading` or `reason_download`) that the page looks up in its single dictionary
(`UPD_I18N`). A key the page does not know is shown in the English of the status. The terminal
`[update]` lines stay English.

Code: `_package_progress` in [client.py](../../client.py#L612) receives every step;
`_update_screen_mode` at [L665](../../client.py#L665) picks desktop, web or terminal;
`_update_screen_desktop` at [L755](../../client.py#L755) and `_update_screen_serve` at
[L694](../../client.py#L694) show it.

## 10. Download and check each package file

Which manifest it works from depends on the handoff of step 6:

- **The handoff names a commit.** The handoff is the signed manifest of the release the old client
  was told to install, so it is used as it is, and the manifest is not read online at all. The
  version installed is exactly that signed release, even if a newer one has been published since
  (the next update check, step 2, finds that one and installs it in the normal way).
- **The handoff names no commit** (the release was signed before the line existed), **or there is
  no handoff** (the first update from a single-file client). The client reads the manifest online
  again (step 4) and requires it to describe its own version.

For each file the manifest's `file` lines list (145 of them when the pictures here were taken) it then:

1. skips the file if the copy on disk already has the right hash;
2. downloads it from the commit the manifest names, `raw.githubusercontent.com/Vxtzq/CrowdGPT/<commit>/<path>`,
   or from `main` when it names none;
3. compares it with its hash in the manifest;
4. checks that it compiles, for a Python file.

Everything is held in memory. Nothing is written until all of them have passed.

The next case exists for old manifests only. When there is no commit to go by and the manifest read
online describes a version **newer** than this `client.py`, the files of this version are no longer on
`main`. The client then installs the newer release's `client.py` and `client.html` (steps 5 to 7;
from that release's commit, if it names one) and starts over from step 8. This one path does not
consult the update policy, because the client cannot start otherwise. With a commit in the handoff
it never arises for that reason: the files of the release are still there.

A commit can nevertheless be gone from GitHub (a squash or rebase merge gave it a new id, or it was
never pushed). Retrying it for ever would help nobody, so when the last attempt under a handoff
commit has failed (about 9 minutes), the client reads the live manifest once, verified like every
other. If it is a newer release, the path above runs (its `client.py` replaces this one, which fetches
its own package); if it is the same version with a different manifest, that is another commit to
download the same version from, it is installed from there, against its own signed hashes. The same
manifest, or an older release, or no manifest, changes nothing: the start fails as before.
Code: `_live_release_instead_of_handoff`.

Code: `_install_package` in [client.py](../../client.py#L883); the handoff it works from, `_handoff_release`,
at [L433](../../client.py#L433); `_release_base` at [L287](../../client.py#L287) builds the address.

## 11. A download fails: wait and try again

A network error, an HTTP error, a truncated file or a hash that does not match all end the
attempt without writing anything. The client waits and tries again, keeping the files that had
already passed: after 5, 15, 30, 60, 120 and 300 seconds. The pauses add up to about 9 minutes,
enough to outlast the moment after a release when GitHub's cache has not yet served the new
commit's files (and, for a release without a commit, when `main` and the published manifest do not
yet agree).

<img src="../screenshots/update-screen-web-waiting.png" width="560" alt="The update screen while the client waits before a new try, with the reason">

```
[update] Downloading file 57 of 145.
[update] A file could not be downloaded. Please check the internet connection. Trying again in 5 seconds (try 1 of 6).
[update] Checking the new version.
[update] Downloading file 60 of 145.
```

The screen and the `[update]` lines never show the technical error, only one of a few plain
sentences. The error itself goes to the log.

After the last try the client exits. The screen and the terminal say that nothing needs to be
repaired: the next start repeats step 8, and files that were already correct on disk are not
downloaded again.

Code: the loop in `_ensure_package` and `_PACKAGE_RETRY_DELAYS` in
[client.py](../../client.py#L800); the plain sentences in `_UPDATE_REASONS` at
[L588](../../client.py#L588).

## 12. Write the files

Each file is written under a temporary name, flushed to disk, then renamed into place.

A file the previous release listed and this one does not is removed, if it still has the hash
that release gave it; a file no release lists is someone's work and stays.

Then the manifest that was just used is saved next to the package as `crowdgpt/release.txt` with
its signature. It is written after every file, because it is what says the package is this
version's: a run that is interrupted before it leaves no manifest of this version, so the next
start redoes the check of step 8 (and downloads only the files that still differ). Steps 8 and 13
read it. Once it is written, the handoff of step 6 is removed. If it cannot be written, the client
still starts, and the next start reads the signed release again. `client.py` then imports the package: only now does anything outside `client.py`
execute.

```
[update] Downloading file 144 of 145.
[update] Saving the new files.
[update] Update finished. CrowdGPT is starting.
```

In the desktop window the client now restarts once more, so that the normal start-up opens the
real window. In web mode the update screen's server stops, the real web UI takes the same port,
and the page reloads itself:

<img src="../screenshots/update-screen-web-after.png" width="560" alt="The same browser tab once the real web UI answered">

Code: the end of `_install_package` and `_save_release` in [client.py](../../client.py#L478).

## 13. Compare the files on disk with the release

At every start, update or not, the client hashes `client.py`, `client.html` and the package files
and compares them with a signed manifest of its version on disk: the one saved in step 12, or `docs/version.txt` in
a checkout. This needs no network and takes about 3 ms.

| State | Meaning | Consequence |
|---|---|---|
| `release` | Every file matches. | None. |
| `dev` | A listed file differs or is missing, or a root folder holds a file the manifest does not list. | Dev mode: the files are used as they are, one log line, a notice in the dashboard, and step 3 offers updates instead of installing them. |
| `unknown` | No signed manifest of this version on disk, so nothing to compare with: a development build (step 8), for example one whose `CLIENT_VERSION` was raised. | None. |

The manifest on disk is only believed if its signature verifies with the keys in `client.py`.
This step never downloads or changes a file. Putting differing files back is a separate, explicit
action: see [repair-mode.md](repair-mode.md).

Code: `_package_state` in
[crowdgpt/client/core/package_state.py](../../crowdgpt/client/core/package_state.py#L21) and
`_local_release` in [client.py](../../client.py#L454), called from
[client.py](../../client.py#L454) once the package is imported.

## 14. Start

The client runs as before.

Code: the lines after `_ensure_package()` in [client.py](../../client.py#L1055).

## What is trusted, in short

- **`client.py`** is trusted through its hash in the signed manifest, checked by the previous
  client before it is installed.
- **Every other file** is trusted through its own hash in that manifest, checked by `client.py`
  before it is written.
- **Nothing is executed before it is verified**: the update screen is part of `client.py` for
  that reason.
- **The coordinator plays no part**: code only arrives through the signed release.

## What a maintainer must keep in mind

- Bump `CLIENT_VERSION` in `client.py`: it is the client's only version number. The package has
  none of its own. Which release the files on disk are is recorded by the signed manifest kept
  next to them (step 12), and the new `client.py` knows it has to fetch its package because no
  manifest of its version is there yet (step 8). It finds out by reading that file, since importing
  a package of the wrong version is what it is trying to avoid.

  A checkout that raises `CLIENT_VERSION` before the release is signed is a development build
  (step 8): it starts with its files as they are, online or not.
- A file added to `crowdgpt/client/` is signed and fetched with the next release without being
  listed anywhere: the signing script lists every file git tracks in the root folders. A file
  there that git does not track stops the signing.
- After signing, push the two commits the signing script made together, and keep the signed commit
  reachable (merge without squashing or rebasing, or push to `main` directly). Merging into `main`
  after signing then does not break an *update* of a client of this layout: its `client.py`,
  `client.html` and package files all come from the signed commit. It does not protect what reads
  `main`: a fresh install or checkout of `main` decides release or development build by the files in
  its own working tree (step 8), so a signed file changed there makes it a development build; and
  clients that predate the `commit:` line still download `client.py` and `client.html` from `main` and
  compare them with the signed hashes (a change makes them refuse the update); they never fetch a
  package file from `main`. So until the next release **merge nothing into a signed file**. A release
  signed without a commit keeps the old rule for every file: a package file changed on `main` after signing no longer matches
  its hash, and a client that updates cannot fetch its package, retries for about 9 minutes and then
  does not start until the next signed release.
- A release whose package fails to import on some platform cannot be fixed by a later release,
  since step 2 runs after the import. Those machines need `--repair` or a reinstall.

## Where the files of a release are downloaded from

**Decided: from the signed commit.** The manifest carries `commit: <id>` and clients download every
file of the release at that commit, while the manifest itself is still read from `main`. This
replaces downloading each file from `main`, where a file changed after signing could no longer be
fetched, and where the "newer release" case of step 10 existed only because `main` stops serving a
release's files once the next one is published.

Two other ways were considered and not chosen: a **version tag** `v<version>` that clients download
from (the same effect, but one more thing to create and keep in step, and a tag can be moved), and a
**release branch** fast-forwarded at each release (it moves, so an older release's files are not
kept). A commit id is fixed by its content and sits inside the signed manifest, so it needs no extra
step beyond the signing command.

## What has and has not been exercised

- Steps 8 to 14 were run end to end from a single-file install against a locally signed release,
  including injected network faults, in terminal, web and desktop (Qt offscreen) modes. That run
  predates the manifest listing the files and step 8 deciding from the disk alone. Since then:
  a release signed with the real script (147 files) was fetched by a single-file install from a
  local server in terminal mode, and the next start was a release without the network; and the
  real `client.py` from a signed checkout started offline as a release, and as a development
  build with a file edited, added, or `CLIENT_VERSION` raised. The handoff of step 6 and the
  removal of files in step 12 are covered by the tests only.
- The signed commit: a release signed by the real `sign_release.py` in a scratch repository (throwaway
  key) was served by a local HTTP server under `/<commit>/` and `/main/`, with a change committed on
  top after signing; a single-file install fetched its package from `/<commit>/` only (the manifest
  from `/main/`), installed exactly the signed files, and its next start was a `release` without the
  network. The handoff with a commit (finished from that commit while a newer manifest is online, with
  no manifest read at all) and without one (the old rule), and `--repair` from the commit, are in
  `tests/test_client/test_release_commit.py`. Nothing was fetched from `raw.githubusercontent.com` by
  commit address.
- Steps 2 to 7 are upstream's existing updater, changed only to drop its third file. They were
  not re-run end to end here from an older client version.
- Nothing was run against the real release address, on Windows or on macOS. Everything here was
  exercised on one Linux machine. A set of virtual machines covering the platforms the client
  supports (Windows, macOS, Linux with NVIDIA, AMD and Intel GPUs, and no GPU) would let these
  same scenarios be replayed everywhere before a release.
