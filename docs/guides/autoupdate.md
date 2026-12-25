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
    A["1. A maintainer signs a release<br/>docs/version.txt + .sig"] --> B["2. A running client looks for a release<br/>at start and between rounds"]
    B --> C{"3. Is it allowed to update?<br/>policy, CROWDGPT_NO_UPDATE, dev mode"}
    C -- "off, or not approved" --> B
    C -- yes --> D["4. Read the manifest and verify its signature"]
    D --> E["5. Download client.py and client.html,<br/>check both against the manifest"]
    E --> F["6. Replace the two files, keep .bak copies,<br/>leave the handoff manifest"]
    F --> G["7. Restart"]
    G --> H["8. The new client.py checks its package<br/>before importing it"]
    H -- "release: exactly the files<br/>its signed manifest lists" --> I2
    H -- "anything else:<br/>development build, left alone" --> I2
    H -- "handoff of step 6,<br/>or no package at all" --> I["9. Show the update screen"]
    I --> J["10. Download each package file,<br/>check each against the manifest"]
    J -- "a download fails" --> K["11. Wait and try again<br/>5, 15, 30, 60, 120, 300 s"]
    K --> J
    J --> L["12. Write the files, then keep the manifest,<br/>remove the handoff"]
    L --> G2["Check optional GPU packages on supported updates"]
    G2 --> I2["Import the package"]
    I2 --> M["13. Compare the files on disk with the release:<br/>release, dev or unknown"]
    M --> N["14. Start"]
```

Steps 2 to 7 are done by the client that is running, the old one. Steps 8 to 14 are done by the
new `client.py`. That split is why the update has two halves: an installed client only knows how
to replace `client.py` and `client.html`, so the new `client.py` has to fetch everything else
itself.

## 1. A maintainer signs a release

A release is a commit on the `release` branch, which only receives signed releases: the maintainer prepares it on
`main` (the development branch), signs it, then pushes `main` and that commit to `release` in one atomic push
(`git push --atomic origin main main:release`: both refs move or neither, so `release` never lags behind `main`'s
release commit). Clients read `release`, never `main`. `docs/version.txt`, the
manifest, lists the version, a hash for `client.py`, one for `client.html`, one `file` line for
every other file of the client. Its shape, with made-up values:

```
4.24
sha256_clientpy: 9f2c...e41a
sha256_clienthtml: 07b1...c9d0
file crowdgpt/__init__.py: 41d0...7a3e
file crowdgpt/client/core/config.py: 5e3c...1b77
file crowdgpt/client/training/rounds.py: 3a1f...88d2
...
```

`docs/version.txt.sig` is its Ed25519 signature. The public keys are in `client.py`.

The `file` lines are the whole list of the release. A `root:` line (`root: crowdgpt/client/`) names
a folder the release owns whole: a file in it that the manifest does not list makes a development
build. The signing script writes both, from `ROOTS` (folders) and `FILES` (single files, here
`crowdgpt/__init__.py` and `crowdgpt/__main__.py`) in `scripts/sign_release.py`, caches excluded,
and stops if git does not track a file. `client.py` names no path of the release, and refuses a
manifest with an unsafe path or a root that is not a folder. Clients from before these lines read them as unknown keys and ignore them. Every line, and
each check made against it: [release-signing.md](release-signing.md).

Code: `cmd_release` and `_release_files` in [scripts/sign_release.py](../../scripts/sign_release.py);
`_signed_path` in [client.py](../../client.py#L220), and `_parse_manifest`, which reads the `file`
and `root:` lines, at [L250](../../client.py#L250). Procedure:
[SECURITY.md](../../SECURITY.md).

## 2. A running client looks for a release

The client checks in three places:

- **At start**, in headless mode, before training: `_check_at_start`, called by `main` in
  [crowdgpt/client/app/cli.py](../../crowdgpt/client/app/cli.py#L50). With the policy `ask` it only
  says in the log that a newer release is available and how to install it; with `auto` it installs it and restarts.
  The desktop window and the web UI do the same from their warm-up thread,
  [app/hw_warmup.py](../../crowdgpt/client/app/hw_warmup.py#L58): `ask` shows the notice, `auto` installs and
  restarts. Nothing is looked for while an upload or a repair runs. If one begins during the check, the release
  is installed anyway: the warm-up waits for the upload, then restarts, and a repair ends by restarting the
  client itself. If a round began, the release is marked as waiting for a restart, and the next round boundary
  restarts without downloading it again. Pressing Start while a restart waits restarts into the new version,
  which then trains.
- **Between two rounds**, never during one: `_check_updates_between_rounds` in
  [app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L155). The task that just ended is
  usually still uploading and a restart would kill the upload, so a release that is ready waits for it,
  then installs and restarts, with the files it had already downloaded and checked (a release is fetched once, not again after the wait). Stop, or stop after the current task, ends the wait and installs nothing.
  Without a `stop` (called outside the training loops) a running upload leaves the update for later.
  A release installed earlier by this process (the warm-up above, or a restart that was put off) is not
  downloaded again: the check restarts at once, whatever the policy says.
- **When the coordinator refuses the version (HTTP 426)** in a headless or terminal-dashboard run:
  `_on_update_required` does the between-rounds check once more before the run ends with exit code 7 (`auto`
  installs and restarts; `ask` logs how to install it; `--no-update` and `off` do nothing). In `ask`, the
  `update_available` event of the between-rounds check is logged as well, with the same text as the start-up line.
- **While the desktop window is open and nothing trains**: `_idle_update_start` in the same module, started
  by the window. After 60 s and then every 30 minutes it looks for a newer release and shows the update
  notice (`ask`, once per version) or, with `auto`, installs it and restarts. A release already installed and
  waiting for its restart is restarted into instead of being offered or downloaded again. Nothing is looked for or installed
  while a round trains, an upload runs or a repair runs, and those are checked again right before the install
  ([CD-087](../for-agents/decision-records/CD-087-auto-installs-while-idle.md)). Dev mode makes `auto` behave as `ask`.

The first two end in `check_for_update` in [client.py](../../client.py#L487), which takes a newer release from `_newer_release` and installs it with the manifest that read verified; the idle look does the same with `auto` and only offers with `ask`. `--no-update` turns all of
this off (a launcher or a container then manages the files).

## 3. Is it allowed to update?

Three things can stop an update before anything is downloaded.

**The update policy**, chosen once in the desktop window or set with `CROWDGPT_UPDATE_POLICY`:

| Policy | What happens when a release is found |
|---|---|
| `auto` | It is installed and the client restarts: at start, between rounds, and while the window is idle. The default in headless, web and Docker. |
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
[app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L66).

## 4. Read the manifest and verify its signature

The client downloads `docs/version.txt` and its signature, and checks the signature against the
keys it carries. A manifest that fails the check, or carries a malformed hash or path, is
treated as if there were none. Then the version is compared: only a version newer than the
running one is an update. A downgrade is never installed.

Code: `_fetch_remote_version` in [client.py](../../client.py#L298), `_verify_manifest` at
[L241](../../client.py#L241), `ed25519_verify` at [L195](../../client.py#L195).

## 5. Download `client.py` and `client.html`

Both files are downloaded and each is compared with its hash in the manifest. The new `client.py`
must also compile and declare the announced version, and the page must look like the dashboard.
One failed check and nothing is installed.

Code: `_download_new_client` in [client.py](../../client.py#L382).

## 6. Replace the two files

The current files are copied to `client.py.bak` and `client.html.bak` (dated at that moment), the new ones are
written under a temporary name, then renamed into place. If anything fails half-way the copies are put
back. A file that already is the new one is neither copied nor written, so installing the same release twice
never overwrites the copy of the real previous version; with both files in place only the handoff is checked.
The copies are one generation, and the training rounds delete those older than 24 hours (the cache clean-up in
`transfer/hf_cache.py` runs from `training/rounds.py`, not at start): next to `client.py`, and in `crowdgpt/client/`
for the ones `--repair` makes. A file `--repair` sets aside as `<name>.bak` is dated when it is set aside, and a `.bak`
elsewhere under `crowdgpt/` is not touched.

One writer at a time: `_apply_update`, `check_for_update`, `_install_package` and `_repair` take `_UPDATE_LOCK` in
`client.py` without waiting. A second caller logs "an update is already in progress; nothing done" and gets
"nothing done" back (`False` for an update, a `RuntimeError` for a repair); "Update now" shows it as
`Update refused: an update or repair is already in progress`. The lock is re-entrant (`check_for_update` and `_repair`
install through `_apply_update`), and a repair also holds `_REPAIR_RUNNING`, which the dashboard, the warm-up and
the between-rounds check look at before they start. The handoff is put back after a failure only by the call that
had reached it, so a failing call cannot delete the one a successful call wrote. An install or a repair reads its
file list from the manifest of the release it fetched (`_release_files`), not from the globals that the next read
(the notice of `ask`, for one) overwrites.

An update is these two files. `_apply_update` refuses fewer than two and ignores anything after
them.

It then leaves the signed manifest it installed from next to them, as
`crowdgpt/release-pending.txt` with its signature: the handoff that tells the new `client.py` it
has an update to finish (step 8).

Code: `_apply_update` in [client.py](../../client.py#L410).

## 7. Restart

The client starts itself again with the same arguments. When the update landed between two
rounds, the new process logs back in and resumes training by itself.

Once an update is installed, the client always restarts as soon as nothing would be cut. It never
restarts over a round, and it waits for an upload in flight (an upload that begins after the
install is waited for too) unless the user pressed Stop. Outside the training loop that wait gives
up after 10 minutes, and the restart stays pending. A repair ends either by restarting the client
itself or by telling the user it was not done. When an update was installed before and the repair was
not done, it then restarts into that update once the upload ends; a repair refused because a round
trains leaves it to the round boundary. Start, while a restart is pending, restarts into
the new version, which then trains. The installed release is remembered
for the life of the process (`_RESTART_PENDING` in `update_policy.py`), so no path downloads it
a second time, and only one thread restarts (`_RESTARTING`): on Windows a second restart would
start a second client.

Code: `_restart_self` in [client.py](../../client.py#L500); `_restart_when_free` and `_restart_now` in
[app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L46).

## 8. The new `client.py` checks its package

From here on it is the new `client.py` that runs. Before importing any of its own code it decides,
from the disk alone, which of three cases it is in:

| Case | What is on disk | What it does |
|---|---|---|
| A release | A signed manifest of its own version (`crowdgpt/release.txt`, kept by step 12, or `docs/version.txt` in a checkout), every file it lists with its hash, and no other file in its root folders. | Imports the package and goes on to step 13. |
| An update to finish | The handoff of step 6, a signed manifest of its own version; or no `crowdgpt/client/` folder at all (the first update from a single-file client, whose updater writes no handoff). | Goes on with step 9. |
| A development build | Anything else: edited, missing or added files, a manifest of another version, or none. | Uses the files as they are. Nothing is fetched, changed or refused, and the network is not used. |

The signed manifest is the only record of which release the files are: the package carries no
version number of its own (`crowdgpt.client.__version__` simply returns `CLIENT_VERSION`).

A development build is meant to hold work in progress, so this step never stops it: a module
refactored away, a file added, a `CLIENT_VERSION` raised before the release is signed, no network.
If the code itself cannot run, the error is Python's own, at import. Step 13 then says how the files
differ from the release, and [repair-mode.md](repair-mode.md) puts them back when asked.

When the imports of a release install raise because of the package itself (a module of `crowdgpt/` that does not
import on this platform), the files are the release's own and `--repair` would
restore the same ones. So, when `client.py` is the entry point, it looks for a newer signed release
(`_fix_broken_package`): if the signed manifest is strictly newer than `CLIENT_VERSION` it does what step 10's
newer-release case does (downloads `client.py` and `client.html`, installs them with the handoff of step 6,
restarts), and the newer client fetches its own package. Otherwise (the same version, no network, a bad
signature, a failed download) it prints one line saying why no fix was applied and the original error is raised, with
its traceback. It cannot loop, since it only restarts into a newer version.
The error must be the package's: an `ImportError` that names a library outside `crowdgpt` (torch, pywebview, a
third-party module the package imports) is the machine's and is left alone; an `ImportError` naming a `crowdgpt` module
or a `SyntaxError` in its files is the package's; any other error counts if package code was running in its traceback.
A development build is never touched, and the network is not used for it: `client.py`, `client.html` and the package
files must all match a signed manifest of this version, as step 13 judges. `--no-update`, `CROWDGPT_NO_UPDATE=1` and an
"off" policy, from `CROWDGPT_UPDATE_POLICY` or the saved choice in `checkpoints/update_policy.json`, stop it; "ask" does
not, because a client that cannot start is no update to ask about
([CD-086](../for-agents/decision-records/CD-086-broken-release-fixed-by-the-next.md)).

Code: `_ensure_package` in [client.py](../../client.py#L895), `_must_fetch` and `_release_matches`
just below it, `_local_release` at [L543](../../client.py#L543), `PENDING_FILE` at
[L525](../../client.py#L525).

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

Code: `_package_progress` in [client.py](../../client.py#L703) receives every step;
`_update_screen_mode` at [L756](../../client.py#L756) picks desktop, web or terminal;
`_update_screen_desktop` at [L846](../../client.py#L846) and `_update_screen_serve` at
[L785](../../client.py#L785) show it.

## 10. Download and check each package file

The client reads the manifest again (step 4) and requires it to describe its own version. For
each file its `file` lines list (145 of them when the pictures here were taken) it then:

1. skips the file if the copy on disk already has the right hash;
2. downloads it from `release`;
3. compares it with its hash in the manifest;
4. checks that it compiles, for a Python file.

Everything is held in memory. Nothing is written until all of them have passed.

If the manifest describes a version **newer** than this `client.py`, the files of this version
are no longer on `release`. The client then installs the newer release's `client.py` and
`client.html` (steps 5 to 7) and starts over from step 8. This one path does not consult the
update policy, because the client cannot start otherwise.

Code: `_install_package` in [client.py](../../client.py#L946).

## 11. A download fails: wait and try again

A network error, an HTTP error, a truncated file or a hash that does not match all end the
attempt without writing anything. The client waits and tries again, keeping the files that had
already passed: after 5, 15, 30, 60, 120 and 300 seconds. The pauses add up to about 9 minutes,
enough to outlast the moment after a release when `release` and the published manifest do not yet
agree.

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
[client.py](../../client.py#L895); the plain sentences in `_UPDATE_REASONS` at
[L679](../../client.py#L679).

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

Code: the end of `_install_package` and `_save_release` in [client.py](../../client.py#L568).

### Optional GPU packages

When finishing a signed update, the new client can add missing Triton and
FLA packages to a Full or Everything installation. This happens after the
client files have been verified and before the client imports PyTorch.
The update screen shows when it is installing GPU packages. Normal launches
make no package downloads. Set `CROWDGPT_AUTO_FLA=0` to skip this step and
ignore any packages the updater previously added.

The client checks the installer's `.installed-version` receipt and the
app's own `.venv`. It skips source checkouts, shared Python installations,
Flash installs, CPU and explicitly selected Burn backends, disabled
updates and `CROWD_V1_7_DISABLE_FLA=1`. The update also skips downloads
when `PIP_NO_INDEX=1` or a custom `PIP_INDEX_URL` is set.

- On x86-64 Windows and Linux with NVIDIA compute capability 8 or newer,
  a missing Triton wheel is installed only for PyTorch `2.14.1+cu130`.
  The pinned Windows download is about 73 MB and the Linux download is
  about 248 MB. If no pinned wheel matches the Python version, this step
  fails safely.
- With a compatible Triton already installed, CUDA and Linux ROCm can get
  missing `fla-core`, `einops` and `packaging` wheels. ROCm keeps its own
  Triton. Existing packages take precedence. The helper requires PyTorch
  2.7 or later. For ROCm with PyTorch 2.9 and Triton 3.5 it selects
  `fla-core==0.5.2`, which completed full-context training on an R9700.
  Other supported combinations use `fla-core==0.6.2`.
- The signed helper pins the versions and SHA-256 hashes of the wheels
  from PyPI. It installs them into a temporary directory, tests the imports
  in a separate process and only then makes the directory available to
  CrowdGPT. It does not upgrade PyTorch. A failure leaves the signed
  client usable and can be retried on the next signed update.

The coordinator still assigns a kernel and precision. A successful import
does not guarantee an FLA assignment or a specific speed on a given GPU.
For a v1.7 cross-check task, look for `[COHORT] DeltaNet` in the log.
`advertised=fla assigned=torch` means the client offered FLA and the
coordinator chose PyTorch for this task. All peers must use that choice.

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
`_local_release` in [client.py](../../client.py#L543), called from
[client.py](../../client.py#L1243) once the package is imported.

## 14. Start

The client runs as before.

Code: the lines after `_ensure_package()` in [client.py](../../client.py#L1210); `_fix_broken_package` at [L1176](../../client.py#L1176), `_is_release_install` at [L1131](../../client.py#L1131).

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
- Work goes to `main`, and `release` receives nothing but signed releases, fast-forwarded from `main`.
  A file changed on `release` without a new signature no longer matches its hash: updating clients refuse
  a changed `client.py` or `client.html`, and a client that updates cannot fetch a changed package
  file: it retries for about 9 minutes and then does not start until the next signed release. The
  retries cover the CDN's lag after a push, not a `release` left out of step. A checkout of `main` is
  normally a development build (see [dev-mode.md](dev-mode.md)).
- A release whose package fails to import on some platform is fixed by the next release: see the end of
  step 8. A broken release is therefore not a reason to hurry a release out, but the fix has to be a newer
  version than the broken one.

## Decisions

**Where are the files of a release downloaded from? From `release`, which only receives signed
releases.** Every file is downloaded from the tip of `release`; since each commit on it is a signed
release, the files there are the ones the manifest signed, and the "newer release" case of step 10
covers the moment when the next release has replaced them. Development happens on `main`, which
clients never read. Considered as alternatives: a version tag per release, and a commit id in the
signed manifest.

**Clients up to 4.36 read `main`**, the branch that held the releases before `release` existed, and
their `client.py` cannot be changed from here. Such a client fetches only `main`'s `docs/version.txt`
and `.sig`, `client.py` and `client.html` (by hash); its package then comes from `release`. So it
updates as long as `main`'s manifest, `client.py` and `client.html` are the release's: right after a
release commit, until a pull request changes one of those files (pull requests touching other files,
the package included, do not close the window). `main` need not be frozen; changes to `client.py`,
`client.html` and `docs/version.txt*` are held off for a while after a release, to give old clients
time. The first release with this layout is made that way. A client that updates reads `release` from
then on; one that misses the window stays on its version until a later release, or until it is
reinstalled (reinstalling over an install the client updated in place needs the install folder reset first, see
[SECURITY.md](../../SECURITY.md)). The release is pushed to both branches in one atomic push (`git push --atomic origin main
main:release`): with two pushes, a 4.36 client checking in between would install the new `client.py`
from `main`, read only `release`, which still describes the old version, and refuse to start for about
9 minutes until `release` is pushed.

## What has and has not been exercised

- Steps 8 to 14 were run end to end from a single-file install against a locally signed release,
  including injected network faults, in terminal, web and desktop (Qt offscreen) modes. That run
  predates the manifest listing the files and step 8 deciding from the disk alone. Since then:
  a release signed with the real script (147 files) was fetched by a single-file install from a
  local server in terminal mode, and the next start was a release without the network; and the
  real `client.py` from a signed checkout started offline as a release, and as a development
  build with a file edited, added, or `CLIENT_VERSION` raised. The handoff of step 6 and the
  removal of files in step 12 are covered by the tests only.
- Steps 2 to 7 are upstream's existing updater, changed only to drop its third file. They were
  not re-run end to end here from an older client version.
- Nothing was run against the real release address, on Windows or on macOS. Everything here was
  exercised on one Linux machine. A set of virtual machines covering the platforms the client
  supports (Windows, macOS, Linux with NVIDIA, AMD and Intel GPUs, and no GPU) would let these
  same scenarios be replayed everywhere before a release.
