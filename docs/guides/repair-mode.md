# Repairing an install

A repair puts back every file of the client that differs from the signed release. It is the only
way a differing file gets replaced outside an update, and it only ever runs because someone asked
for it: with `python client.py --repair`, or with the **Repair** button of the dashboard.

Paths are relative to the repository root. Line numbers are those of the commit that last changed this
file; the name next to each link is what to search for if they have moved. Terminal output and
screenshots come from real runs against a locally signed release (the release address and the
public key in `client.py` replaced by local ones, nothing else).

Related: [dev-mode.md](dev-mode.md) for how the client notices that files differ, and
[autoupdate.md](autoupdate.md) for the update itself.

## When to use it

An install can end up with files that are not the released ones without anyone editing them: an
antivirus or a "cleaner" rewrote a file, a sync or backup tool restored older copies, the disk
corrupted one, or someone ran `git pull` in the install folder. The client then reports dev mode
and stops installing updates on its own, because it cannot tell this apart from a developer's
edits. A repair is the one-step way back.

A developer who edited files on purpose does not run it.

## The process

```mermaid
flowchart TD
    T["0. At every start the client compares its files<br/>with the signed manifest it has on disk"] --> T2{"Do any differ?"}
    T2 -- "no, or nothing to compare with" --> T3["No notice, no Repair button"]
    T2 -- "yes: dev mode" --> T4["The dashboard shows the dev-mode notice.<br/>It carries the Repair button unless<br/>a launcher manages the files"]
    T4 --> A2["1b. Repair button in the dashboard"]
    A1["1a. python client.py --repair<br/>always available, whatever the state"] --> C
    A2 --> B["2. Confirmation, and checks:<br/>not while training, not during an upload,<br/>not when a launcher manages the files"]
    B -- refused --> X["Nothing changes;<br/>the reason is shown"]
    B -- confirmed --> C["3. Read the signed release from the network<br/>and verify its signature"]
    C --> D{"4. Which release is it?"}
    D -- "unreadable, older,<br/>or without package hashes" --> X
    D -- "newer than this client" --> N["5b. Install that release's client.py and client.html;<br/>it then restores its own files"]
    D -- "this client's version" --> E["5a. Download every file that differs or is missing,<br/>check each against the manifest"]
    E -- "a download fails" --> R["6. Wait and try again;<br/>give up with nothing written"]
    R --> E
    E --> F["7. Write the files, keeping each replaced one as name.bak"]
    F --> G["8. Save the manifest that was used"]
    G --> H1["9a. Command line: report and exit"]
    G --> H2["9b. Dashboard: report and restart"]
    N --> H1
    N --> H2
```

There is no separate "repair mode". The state is dev mode; a repair is the action that leaves it.

## 0. What makes the Repair button appear

The button is not the start of anything: it is a consequence of what the client found at start.

**The trigger is dev mode.** Each time it starts, the client hashes `client.py`, `client.html` and
every package file and compares them with a signed manifest it has on disk (the one saved by the
last download or repair, else `docs/version.txt`). The state is `dev`, and the notice appears,
when all of these hold:

1. a manifest is on disk whose signature verifies with the keys in `client.py`;
2. that manifest describes this client's version;
3. at least one file differs from its hash in the manifest, is missing, or is not listed in it.

If 1 or 2 fails the state is `unknown`; if 3 fails it is `release`. In both there is no notice and
no button. The full description is in [dev-mode.md](dev-mode.md).

**Inside the notice, the Repair button is shown when both of these hold:**

| Condition | Why |
|---|---|
| The client was not started with `--no-update` | Then a launcher or a container owns the files, and replacing them is its job. The notice is still shown, without the button. |
| The client offers the repair action to this page | In the desktop window it always does. In the web UI the action is on the list of permitted calls and sits behind the access token. |

**The button is shown but disabled** while the page shows training, from Start until the client
reports idle again, with the hint "Stop training first", and while a repair is already running.

**The button disappears** once a repair has succeeded (the client is about to restart), and the
whole notice disappears when it is closed, until the page is loaded again.

`python client.py --repair` has no such conditions. It is always available, including when the
state is `release` or `unknown`; it then compares with the release on the network and reports
"Nothing to repair" if everything matches.

Code: the state in
[crowdgpt/client/core/package_state.py](../../crowdgpt/client/core/package_state.py#L21); it reaches
the page through `_package_state_js` in
[crowdgpt/client/app/webpage.py](../../crowdgpt/client/app/webpage.py#L20); the conditions are
`canRepair` and `renderDevNotice` in [client.html](../../client.html).

## 1a. From the command line

```
python client.py --repair
uv run crowdgpt --repair
```

`client.py` recognises the option itself, before it imports the package. So a repair works even
when the package is so damaged that the client cannot start:

```
normal start: exit status 1 (SyntaxError: source code string cannot contain null bytes)
[repair] Reading the signed release.
[repair] Saving the new files.
[repair] Repaired: 2 file(s) restored from the signed release 4.23 (crowdgpt/__init__.py, crowdgpt/client/core/launcher.py). The previous copies are kept next to them as <name>.bak.
```

It prints plain lines, opens no window and no port, and does not start training.

Code: the lines before `_ensure_package()` in [client.py](../../client.py#L1178), `_repair_cli` at
[L1067](../../client.py#L1067); the option is declared for `--help` in
[crowdgpt/client/app/arguments.py](../../crowdgpt/client/app/arguments.py).

## 1b. From the dashboard

When the conditions of step 0 hold, the dashboard shows a notice with the number of files that
differ, the list on demand, and a **Repair** button:

<img src="../screenshots/dashboard-dev-notice.png" width="640" alt="Dashboard with the dev-mode notice, three differing files listed, and the Repair button">

Code: the notice and its texts in [client.html](../../client.html) (`renderDevNotice`); the state
reaches the page through `_package_state_js` in
[app/webpage.py](../../crowdgpt/client/app/webpage.py#L20); the method the button calls is
`Api.repair` in [app/api_updates.py](../../crowdgpt/client/app/api_updates.py#L66), listed in
`WEB_API_METHODS` in [app/web_app.py](../../crowdgpt/client/app/web_app.py#L64).

## 2. Confirmation and checks (dashboard only)

Pressing the button opens a confirmation that says what will happen:

<img src="../screenshots/dashboard-repair-confirm.png" width="640" alt="Confirmation dialog for the repair, mentioning the .bak copies and the restart">

A repair restarts the client, so it never runs over work in progress:

- **While a round trains**, the button is disabled with the hint "Stop training first". The page
  is not the authority: the client itself refuses a repair as long as its training thread is
  alive, which includes the wait between two rounds and the time between pressing Stop and the
  round really ending.
- **While an upload is in flight**, the repair waits for it, up to 10 minutes, then gives up.
- **When a launcher manages the files** (`--no-update`), it is refused.
- **Training cannot start** while a repair runs, and only one repair runs at a time.

This is the dashboard while a round trains: the Repair button is disabled and the notice says why.
A repair call sent straight to the client's API at that moment was refused by the client itself
(its event stream answered `repair_result {"ok": false, "code": "training"}`):

<img src="../screenshots/dashboard-repair-refused-while-training.png" width="640" alt="Dashboard while a round trains: the Repair button is disabled and the notice says to stop training first">

(The round in this picture is real but runs offline against the repository's fake coordinator,
with the small CPU model of `crowdgpt-offline-round`; its loss means nothing.)

Code: the refusals in `Api.repair`, [app/api_updates.py](../../crowdgpt/client/app/api_updates.py#L66);
`_REPAIR_RUNNING` and `REPAIR_UPLOAD_WAIT` in
[app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L32).

## 3. Read the signed release from the network

The repair downloads the manifest (`docs/version.txt`) and its signature and verifies the
signature with the keys in `client.py`. It never uses the copy of the manifest kept on disk: the
point of a repair is to compare with the real release.

```
[repair] Reading the signed release.
```

Code: `_repair` in [client.py](../../client.py#L1003), `_fetch_remote_version` at
[L199](../../client.py#L199).

## 4. Which release is it?

| The signed release is | What the repair does |
|---|---|
| this client's version | Goes on to step 5a. |
| newer than this client | Says that repairing means installing that version, and does it (step 5b). |
| older than this client | Changes nothing. This is an unreleased or development build that no release describes. |
| unreadable or unsigned | Changes nothing. |
| signed before the package existed | Changes nothing: that release does not describe the `crowdgpt/` folder. |

In the last three cases the repair says why in one sentence and ends with a non-zero status,
without retrying:

```
[repair] The repair was not done: the signed release is version 0.1 and this client is 999.0, an unreleased or development build that no release describes; nothing was changed.
```

## 5a. Download what differs

For each of `client.py`, `client.html` and the package files, the repair compares the copy on disk
with the hash in the manifest. Files that match are left alone. Each file that differs or is
missing is downloaded, compared with its hash, and checked to compile. Everything is held in
memory until all of them have passed.

An undamaged install therefore downloads nothing:

```
[repair] Reading the signed release.
[repair] Nothing to repair: every file matches the signed release 4.23.
```

Code: `_install_package` in [client.py](../../client.py#L869), called with `backup=True`;
`_download_new_client` at [L289](../../client.py#L289) for `client.py` and `client.html`.

## 5b. The release is newer

The files of this client's version are no longer served, so they cannot be restored. The repair
installs the newer release's `client.py` and `client.html`, exactly as an update does, and that
`client.py` then restores its own package files.

```
[repair] Reading the signed release.
[repair] The signed release is version 999.0, newer than this client (4.23): repairing means installing version 999.0.
[repair] client.py and client.html of version 999.0 are installed; it now restores its other files.
[repair] Reading the signed release.
[repair] Saving the new files.
[repair] Repaired: 2 file(s) restored from the signed release 999.0 (crowdgpt/client/__init__.py, crowdgpt/client/training/trainstep.py). The previous copies are kept next to them as <name>.bak.
```

(The test release was numbered 999.0 to be newer than anything real.)

## 6. A download fails

A network error, a missing file or a hash that does not match ends the attempt with nothing
written. The repair waits and tries again with the pauses of an update (5, 15, 30, 60, 120 and
300 seconds), then gives up:

```
[repair] Reading the signed release.
[repair] A file could not be downloaded. Please check the internet connection. Trying again in 1 seconds (try 1 of 2).
[repair] Reading the signed release.
[repair] A file could not be downloaded. Please check the internet connection. Trying again in 1 seconds (try 2 of 2).
[repair] Reading the signed release.
[repair] The repair was not done: could not download crowdgpt/client/training/trainstep.py: 404 Client Error: File not found for url: http://127.0.0.1:48305/crowdgpt/client/training/trainstep.py.
```

(This run used shortened pauses, hence "1 seconds" and "of 2".) The install was byte-for-byte
unchanged afterwards. A file that does not match its hash is refused every time, however often it
is served.

## 7. Write the files, keeping copies

Each file is written under a temporary name, flushed to disk and renamed into place, and the signed
manifest is kept as `crowdgpt/release.txt` after all of them. Before a file that exists is replaced,
it is copied next to itself as
`<name>.bak`:

```
[repair] Repaired: 3 file(s) restored from the signed release 4.23 (client.html, crowdgpt/client/model/rotary.py, crowdgpt/client/training/trainstep.py). The previous copies are kept next to them as <name>.bak.
```

Listing the folder afterwards showed `client.html.bak`, `client.py.bak` and
`crowdgpt/client/training/trainstep.py.bak` (the deleted `rotary.py` had nothing to copy).

So someone who ran a repair by mistake loses nothing. There is one generation of copies: the next
repair overwrites them. A file that was missing has no copy, and `client.py.bak` is written
whenever `client.html` is replaced, because the two are installed together.

A file in a root folder of the release (`crowdgpt/client/`) that the release does not list is set aside the same way: it is
renamed to `<name>.bak`, unless it is a file an older signed release had, which is simply removed.

The `.bak` files are ignored by everything else: they are not package files, not imported, not
compared by the dev-mode check, and listed in `.gitignore` and `.dockerignore`.

## 8. Save the manifest that was used

The manifest the repair verified against is saved as `crowdgpt/release.txt` with its signature.
The next start compares the files with it and reports the state `release`, so the dev-mode notice
is gone and updates install on their own again.

Code: `_save_release` in [client.py](../../client.py#L475).

## 9a. Command line: report and exit

The last line says what was restored, or that there was nothing to repair. The exit status is 0
when the files are the released ones, non-zero when the repair could not be done. Training does
not start; run the client again normally afterwards.

If `client.py` itself was replaced, the process simply ends: the next start uses the restored
file.

## 9b. Dashboard: report and restart

The lines of the repair go to the dashboard's log, an overlay shows that it is running, and the
client then restarts itself. In the web UI the open tab reloads by itself once the restarted client
answers. After the restart the notice is gone:

<img src="../screenshots/dashboard-after-repair.png" width="640" alt="The same browser tab after the repair and restart: the dashboard, no notice">

If the repair fails, nothing restarts and the notice says so.

## What a repair trusts

- **Only the signed manifest read from the network** at that moment. Not the copy on disk, and
  not the files being replaced.
- **Every file is checked against its hash before any file is written.**
- **It never runs by itself.** Nothing at start-up calls it.

## What has and has not been exercised

- `--repair` was run for real against a locally signed release in each case above: nothing to
  repair, a tampered module, a deleted module, a tampered `client.html`, a package that cannot be
  imported, `client.py` itself differing, a newer and an older release, a missing file on the
  server, a wrong hash, and the server stopped.
- The dashboard's repair was run end to end in the web UI with real clicks, and in the desktop
  window on Qt's offscreen platform.
- These runs were on one Linux machine, against a local release. Releases have been signed from
  this layout since 4.37 (4.70 at the time of writing), so a repair now reads a published
  release that describes the `crowdgpt` folder. No run on Windows or macOS is recorded here.

## Nothing else replaces a file

Outside an update, this is the only code that writes a file of the client. A start that finds a
package file missing, edited or added uses the files as they are (step 8 of
[autoupdate.md](autoupdate.md)), and a missing `client.html` is reported, not downloaded: the
desktop window and `--web` exit with a line naming `--repair`.
