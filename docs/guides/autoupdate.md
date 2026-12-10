# How the client updates itself

A CrowdGPT client updates without the volunteer doing anything: it finds a new signed release,
replaces its entry point, restarts, and then fetches the rest of its code. This guide follows one
update from start to finish.

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the name next to each link is what to search for if they have moved. Terminal output and
screenshots come from real runs against a locally signed release (the release address and the
public key in `client.py` replaced by local ones, nothing else).

Related: [dev-mode.md](dev-mode.md) for what happens when files differ from the release,
[repair-mode.md](repair-mode.md) for putting a damaged install back, and
[SECURITY.md](../../SECURITY.md) for how a release is signed.

## The process

```mermaid
flowchart TD
    A["1. A maintainer signs a release<br/>docs/version.txt + .sig"] --> B["2. A running client looks for a release<br/>at start and between rounds"]
    B --> C{"3. Is it allowed to update?<br/>policy, ROCm guard, dev mode"}
    C -- "off, or not approved" --> B
    C -- yes --> D["4. Read the manifest and verify its signature"]
    D --> E["5. Download client.py and client.html,<br/>check both against the manifest"]
    E --> F["6. Replace the two files, keep .bak copies"]
    F --> G["7. Restart"]
    G --> H["8. The new client.py checks its package<br/>before importing it"]
    H -- "package of its own version" --> I2
    H -- "missing or another version" --> I["9. Show the update screen"]
    I --> J["10. Download each package file,<br/>check each against the manifest"]
    J -- "a download fails" --> K["11. Wait and try again<br/>5, 15, 30, 60, 120, 300 s"]
    K --> J
    J --> L["12. Write the files, the version file last"]
    L --> I2["Import the package"]
    I2 --> M["13. Compare the files on disk with the release:<br/>release, dev or unknown"]
    M --> N["14. Start"]
```

Steps 2 to 7 are done by the client that is running, the old one. Steps 8 to 14 are done by the
new `client.py`. That split is why the update has two halves: an installed client only knows how
to replace `client.py` and `client.html`, so the new `client.py` has to fetch everything else
itself.

## 1. A maintainer signs a release

A release is whatever is on the `main` branch when `docs/version.txt` is signed. That file, the
manifest, lists the version, a hash for `client.py`, one for `client.html`, one for every file of
the `crowdgpt/client/` package, and an expiry date. Its shape, with made-up values:

```
4.24
sha256_clientpy: 9f2c...e41a
sha256_clienthtml: 07b1...c9d0
sha256_pkg_client_core_config: 5e3c...1b77
sha256_pkg_client_training_rounds: 3a1f...88d2
...
expires: 2027-06-05
```

`docs/version.txt.sig` is its Ed25519 signature. The public keys are in `client.py`.

Code: `cmd_release` in [scripts/sign_release.py](../../scripts/sign_release.py); the list of
package files it pins is `PACKAGE_FILES` in [client.py](../../client.py#L208). Procedure:
[SECURITY.md](../../SECURITY.md).

## 2. A running client looks for a release

The client checks in two places:

- **At start**, in headless mode, before training: `main` in
  [crowdgpt/client/app/cli.py](../../crowdgpt/client/app/cli.py#L46). The desktop window does the
  same from its warm-up thread, [app/hw_warmup.py](../../crowdgpt/client/app/hw_warmup.py#L58).
- **Between two rounds**, never during one and never while an upload is in flight:
  `_check_updates_between_rounds` in
  [app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L59).

Both end in `check_for_update` in [client.py](../../client.py#L397). `--no-update` turns all of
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

**The ROCm guard.** On an AMD ROCm build of PyTorch the client does not update unless
`CROWDGPT_ROCM_AUTOUPDATE=1`.

Why: it dates from the commit that added ROCm support (`10c034e`, October 2026). ROCm machines
then ran a locally patched `client.py`, and the guard came with this comment: "Keep this local ROCm
compatibility fix from being silently overwritten. Opt in to upstream updates with
CROWDGPT_ROCM_AUTOUPDATE=1." The ROCm support has since become part of the released client, and
the comment and its log line are gone, but the guard is still there. The Docker images set the
variable to 1, so containers update. An install made with `install.sh` does not set it, so a ROCm
volunteer outside Docker gets no update, automatic or approved, and nothing says so. Whether the
guard should still exist is a question for the maintainers; it is not changed here.

**Dev mode.** When the files on disk differ from the signed release (see step 13), `auto` behaves
as `ask`, wherever it was set. An update would overwrite the edited files, so it is offered and
never installed unasked. The client says so once at start:

```
[INFO] dev mode: 1 file(s) differ from the signed release 4.23 (crowdgpt/client/training/trainstep.py); they are used as they are, and updates are offered, never installed unasked
```

See [dev-mode.md](dev-mode.md).

Code: `_update_mode`, `_update_blocked` and `_dev_mode` in
[app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L21).

## 4. Read the manifest and verify its signature

The client downloads `docs/version.txt` and its signature, and checks the signature against the
keys it carries. A manifest that fails the check, has expired, or carries a malformed hash is
treated as if there were none. Then the version is compared: only a version newer than the
running one is an update. A downgrade is never installed.

Code: `_fetch_remote_version` in [client.py](../../client.py#L316), `_verify_manifest` at
[L291](../../client.py#L291), `ed25519_verify` at [L190](../../client.py#L190).

## 5. Download `client.py` and `client.html`

Both files are downloaded and each is compared with its hash in the manifest. The new `client.py`
must also compile and declare the announced version, and the page must look like the dashboard.
One failed check and nothing is installed.

Code: `_download_new_client` in [client.py](../../client.py#L348).

## 6. Replace the two files

The current files are copied to `client.py.bak` and `client.html.bak`, the new ones are written
under a temporary name, then renamed into place. If anything fails half-way the copies are put
back.

An update is these two files. `_apply_update` refuses fewer than two and ignores anything after
them.

Code: `_apply_update` in [client.py](../../client.py#L364).

## 7. Restart

The client starts itself again with the same arguments. When the update landed between two
rounds, the new process logs back in and resumes training by itself.

Code: `_restart_self` in [client.py](../../client.py#L405).

## 8. The new `client.py` checks its package

From here on it is the new `client.py` that runs. Before importing any of its own code it looks at
the `crowdgpt/client/` folder next to it:

- the version in `crowdgpt/client/__init__.py` is its own, and
- every file of `PACKAGE_FILES` is there.

If both hold, which is every normal start, a checkout and a fresh install, it imports the package
and goes on to step 13 without touching the network. Right after an update neither holds: the old client
delivered `client.py` and `client.html` only.

Code: `_ensure_package` in [client.py](../../client.py#L707), `_package_version` at
[L414](../../client.py#L414).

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

Code: `_package_progress` in [client.py](../../client.py#L518) receives every step;
`_update_screen_mode` at [L613](../../client.py#L570) picks desktop, web or terminal;
`_update_screen_desktop` at [L703](../../client.py#L660) and `_update_screen_serve` at
[L642](../../client.py#L599) show it.

## 10. Download and check each package file

The client reads the manifest again (step 4) and requires it to describe its own version. For
each package file (145 of them when the pictures here were taken) it then:

1. skips the file if the copy on disk already has the right hash;
2. downloads it from `main`;
3. compares it with its hash in the manifest;
4. checks that it compiles.

Everything is held in memory. Nothing is written until all of them have passed.

If the manifest describes a version **newer** than this `client.py`, the files of this version
are no longer on `main`. The client then installs the newer release's `client.py` and
`client.html` (steps 5 to 7) and starts over from step 8. This one path does not consult the
update policy, because the client cannot start otherwise.

Code: `_install_package` in [client.py](../../client.py#L738).

## 11. A download fails: wait and try again

A network error, an HTTP error, a truncated file or a hash that does not match all end the
attempt without writing anything. The client waits and tries again, keeping the files that had
already passed: after 5, 15, 30, 60, 120 and 300 seconds. The pauses add up to about 9 minutes,
enough to outlast the moment after a release when `main` and the published manifest do not yet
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
[client.py](../../client.py#L705); the plain sentences in `_update_reason` at
[L547](../../client.py#L504).

## 12. Write the files

Each file is written under a temporary name, flushed to disk, then renamed into place.
`crowdgpt/client/__init__.py`, the file that carries the version, is written last. A run that is
interrupted here leaves a package that still fails the check of step 8, so the next start redoes
the fetch.

The manifest that was just used is saved next to the package as `crowdgpt/release.txt` with its
signature. Step 13 reads it. `client.py` then imports the package: only now does anything outside
`client.py` execute.

```
[update] Downloading file 144 of 145.
[update] Saving the new files.
[update] Update finished. CrowdGPT is starting.
```

In the desktop window the client now restarts once more, so that the normal start-up opens the
real window. In web mode the update screen's server stops, the real web UI takes the same port,
and the page reloads itself:

<img src="../screenshots/update-screen-web-after.png" width="560" alt="The same browser tab once the real web UI answered">

Code: the end of `_install_package` and `_save_release` in [client.py](../../client.py#L426).

## 13. Compare the files on disk with the release

At every start, update or not, the client hashes `client.py`, `client.html` and the package files
and compares them with a signed manifest on disk: the one saved in step 12, or `docs/version.txt` in
a checkout. This needs no network and takes about 3 ms.

| State | Meaning | Consequence |
|---|---|---|
| `release` | Every file matches. | None. |
| `dev` | At least one differs or is missing from the manifest. | Dev mode: the files are used as they are, one log line, a notice in the dashboard, and step 3 offers updates instead of installing them. |
| `unknown` | No signed manifest of this version on disk. | None. |

The manifest on disk is only believed if its signature verifies with the keys in `client.py`.
This step never downloads or changes a file. Putting differing files back is a separate, explicit
action: see [repair-mode.md](repair-mode.md).

Code: `_package_state` in
[crowdgpt/client/core/package_state.py](../../crowdgpt/client/core/package_state.py#L38) and
`_local_release` at [L20](../../crowdgpt/client/core/package_state.py#L20), called from
[client.py](../../client.py#L911) once the package is imported.

## 14. Start

The client runs as before.

Code: the lines after `_ensure_package()` in [client.py](../../client.py#L885).

## What is trusted, in short

- **`client.py`** is trusted through its hash in the signed manifest, checked by the previous
  client before it is installed.
- **Every other file** is trusted through its own hash in that manifest, checked by `client.py`
  before it is written.
- **Nothing is executed before it is verified**: the update screen is part of `client.py` for
  that reason.
- **The coordinator plays no part**: code only arrives through the signed release.

## What a maintainer must keep in mind

- Bump `CLIENT_VERSION` in `client.py` and `__version__` in `crowdgpt/client/__init__.py`
  together; the signing script refuses a release where they differ.

  Why two numbers: they say the same thing about two things that arrive at different moments.
  `client.py` is replaced first, by the old client (step 6), and carries the new number. The
  package is still the old one at that point and carries the old number. That disagreement is
  exactly how the new `client.py` knows it has to fetch its package (step 8), and it has to find
  out by reading a file, since importing a package of the wrong version is what it is trying to
  avoid. In a released install the two are always equal; they only differ during the minute
  between steps 7 and 12. Keeping them equal by hand in the source is the redundant part: the
  signing script could write the package's number itself instead of only checking it.
- A module added to the package must be added to `PACKAGE_FILES`, or it is neither signed nor
  fetched. A test fails when the list and the folder disagree.
- After signing, merge nothing into `client.py`, `client.html` or `crowdgpt/client/` until the
  next release. A package file changed on `main` after signing no longer matches its hash, and a
  client that updates cannot fetch its package: it retries for about 9 minutes and then does not
  start until the next signed release.
- A release whose package fails to import on some platform cannot be fixed by a later release,
  since step 2 runs after the import. Those machines need `--repair` or a reinstall.

## Open questions

**Should the signing step sign every Python file it finds, so that the client takes the list of
expected files from the signed manifest instead of a list written in `client.py`?**

Today `PACKAGE_FILES` in `client.py` names each file. The signing script hashes exactly those, and
the client fetches exactly those. A module that is added to the folder but not to the list is
neither signed nor fetched, and only a test notices.

- For: nothing to keep in step by hand. The manifest is signed, so a list taken from it is as
  trustworthy as the hashes already are.
- What it needs: the manifest must carry real paths. Its keys are derived from the path with the
  slashes removed (`sha256_pkg_client_training_rounds`), which cannot be turned back into a path.
  So the manifest format changes, and old and new clients must both be able to read what is
  published during the transition.
- To settle: what "every Python file" covers (the package only, or also `scripts/` and tests,
  which a volunteer does not need), and how a file removed from a release is removed from an
  install.

This is related to another choice about the manifest, where the package is fetched from: both are
best decided together. Neither is implemented.

## What has and has not been exercised

- Steps 8 to 14 were run end to end from a single-file install against a locally signed release,
  including injected network faults, in terminal, web and desktop (Qt offscreen) modes.
- Steps 2 to 7 are upstream's existing updater, changed only to drop its third file. They were
  not re-run end to end here from an older client version.
- Nothing was run against the real release address, on Windows or on macOS. Everything here was
  exercised on one Linux machine. A set of virtual machines covering the platforms the client
  supports (Windows, macOS, Linux with NVIDIA, AMD and Intel GPUs, and no GPU) would let these
  same scenarios be replayed everywhere before a release.
