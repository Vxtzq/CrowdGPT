# Dev mode

Dev mode is what the client calls the situation where its own files are not the ones of the
signed release. It notices at every start, says so, keeps running with the files as they are, and
stops installing updates on its own so that nothing overwrites them.

It exists for two kinds of people at once: a developer who edited the code and must be able to
run it untouched, and a volunteer whose install got damaged and needs to be told.

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the name next to each link is what to search for if they have moved. Terminal output and
screenshots come from real runs.

Related: [repair-mode.md](repair-mode.md) for putting the released files back, and
[autoupdate.md](autoupdate.md) for the update.

## The process

```mermaid
flowchart TD
    A["1. client.py starts,<br/>checks and imports its package"] --> B["2. Look for a signed manifest on disk:<br/>crowdgpt/release.txt, then docs/version.txt"]
    B --> C{"3. Signature valid,<br/>and for this version?"}
    C -- no --> U["State: unknown<br/>nothing happens"]
    C -- yes --> D["4. Hash client.py, client.html<br/>and every package file"]
    D --> E{"5. Do all hashes match<br/>the manifest?"}
    E -- yes --> R["State: release<br/>nothing happens"]
    E -- no --> F["State: dev"]
    F --> G["6. One log line names the files"]
    F --> H["7. The dashboard shows a notice"]
    F --> I["8. --doctor shows a warning"]
    F --> J["9. Updates are offered,<br/>never installed unasked"]
    F --> K["10. The files are used as they are"]
    K --> L["11. Leaving dev mode:<br/>repair, a signed release of the changes,<br/>or an approved update"]
```

The whole check is local: no network, about 3 ms. It never downloads, rewrites or refuses
anything.

## 1. `client.py` starts and imports its package

As soon as `client.py` has checked and imported its package, it asks the package to judge the
files. This happens on every start that gets that far, in every mode.

Code: the call in [client.py](../../client.py#L1103); `_note_package_state` in
[crowdgpt/client/core/package_state.py](../../crowdgpt/client/core/package_state.py#L32). The whole
check lives in that one module.

## 2. Look for a signed manifest on disk

The client needs something to compare with that it can trust without the network. It looks in two
places, in this order:

1. `crowdgpt/release.txt` and `crowdgpt/release.txt.sig`: the manifest saved by the last package
   download or repair, so it describes exactly what was installed.
2. `docs/version.txt` and `docs/version.txt.sig`: the manifest of a checkout or of a fresh install
   made from the repository.

After a download, both saved files are there:

```
crowdgpt/release.txt
crowdgpt/release.txt.sig
```

Code: `_local_release` in [client.py](../../client.py#L463), which `client.py` also reads before
importing the package (it is how a start knows the package is its own version); the files are written by
`_save_release` in [client.py](../../client.py#L488).

## 3. Signature valid, and for this version?

A manifest is used only if:

- its signature verifies with the public keys inside `client.py`, and
- the version it describes is this client's version.

Otherwise it is ignored and the next place is tried. If neither qualifies the state is `unknown`
and nothing else happens. That is the state of a private copy without `docs/`, and of an install
whose manifest was signed for another version.

Because of the signature, the check cannot be fooled by editing the manifest: a manifest rewritten
to match tampered files, or signed with another key, gives `unknown`, never `release`.

## 4. Hash the files

`client.py`, `client.html` and every package file are hashed the way the release tool hashes
them, with Windows line endings counted as Unix ones, so a checkout converted by git on Windows
does not count as different.

Code: `_package_state` in
[core/package_state.py](../../crowdgpt/client/core/package_state.py#L21).

## 5. Compare

| State | When | What it changes |
|---|---|---|
| `release` | every file matches its hash | nothing |
| `dev` | a file differs, is missing, or is not listed in the manifest | steps 6 to 10 |
| `unknown` | no usable manifest (step 3) | nothing |

The same install, before and after one line was appended to one module:

```
$ python client.py --version
crowdgpt-client 4.23

$ echo "# edited" >> crowdgpt/client/training/trainstep.py
$ python client.py --version
02:51:12 [INFO] dev mode: 1 file(s) differ from the signed release 4.23 (crowdgpt/client/training/trainstep.py); they are used as they are, and updates are offered, never installed unasked
crowdgpt-client 4.23
```

The result is kept in `STATE` and `DIFFERS` in
[core/package_state.py](../../crowdgpt/client/core/package_state.py#L19), which the rest of the client
reads.

## 6. One log line

In dev mode the client logs one line at start with the number of files and the first three names.
`release` and `unknown` log nothing.

A checkout of `main`, the development branch where pull requests merge, is normally a development
build: its signed files change before the next release is signed, so they differ from the
`docs/version.txt` it holds, which still describes the previous release (right after a release commit,
until the next pull request, it is `release` too). A checkout of `release`, which only ever holds signed
releases, is in the state `release`. The example below is a checkout of `main` with the
restructured layout, before it is released: almost everything differs.

```
02:51:11 [INFO] dev mode: 147 file(s) differ from the signed release 4.23 (client.py, client.html, crowdgpt/__init__.py, ...); they are used as they are, and updates are offered, never installed unasked
```

## 7. The dashboard shows a notice

In the desktop window and the web UI, a notice above the dashboard gives the count, the list on
demand, a **Repair** button and a **Close** button:

<img src="../screenshots/dashboard-dev-notice.png" width="640" alt="Dashboard with the dev-mode notice, three differing files listed, and the Repair button">

Closing it hides it until the next start. It does not appear in the `release` and `unknown`
states.

Code: `_package_state_js` in [crowdgpt/client/app/webpage.py](../../crowdgpt/client/app/webpage.py#L21)
passes the state to the page; `renderDevNotice` in [client.html](../../client.html) shows it.

## 8. `--doctor` shows a warning

```
$ python client.py --doctor
  [warn] package: dev mode: 1 file(s) differ from the signed release 4.23 and are used as they are: crowdgpt/client/training/trainstep.py. If you did not change them yourself, put the released files back with: python client.py --repair
```

It is a warning, never a failure: `--doctor` does not exit with an error because of it. With
`--json` the full list is under `client.package`. In the `release` state the same line reads
"match the signed release", and in `unknown` it says that no signed manifest of this version is on
disk.

Code: [crowdgpt/client/app/doctor_report.py](../../crowdgpt/client/app/doctor_report.py#L25).

## 9. Updates are offered, never installed unasked

An update replaces `client.py` and then every package file that differs from the new release,
which would overwrite edited files. So in dev mode an update policy of `auto` behaves as `ask`:

| Policy | Normally | In dev mode |
|---|---|---|
| `auto` (saved, the headless default, or `CROWDGPT_UPDATE_POLICY=auto`) | installs a new release | announces it; installs only when approved |
| `ask` | announces it | unchanged |
| `off` | nothing | unchanged |
| not chosen yet (desktop) | nothing | unchanged |

There is no setting that brings `auto` back in dev mode. An update still happens when it is
explicitly approved ("Update now" in the dashboard).

A headless client has no dashboard to offer it in, so with `ask` it says so once at start, in the
log, with how to install it (`--repair` in dev mode, which keeps the changed files as `.bak`):

```
[WARNING] [update] version 4.25 is available; this client is 4.24. The update policy is 'ask', so nothing was installed: python client.py --repair installs it, keeping your changed files as <name>.bak.
```

Code: `_check_at_start` in
[crowdgpt/client/app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L75).

Code: `_update_mode` and `_dev_mode` in
[crowdgpt/client/app/update_policy.py](../../crowdgpt/client/app/update_policy.py#L23).

## 10. The files are used as they are

Nothing else changes. The client imports the files on disk and trains with them. A developer's
checkout runs exactly as it did before dev mode existed, plus the log line.

A failure inside the check itself (an unreadable file, for instance) is swallowed: the state stays
`unknown` and the client starts.

## 11. Leaving dev mode

| Situation | Way out |
|---|---|
| The files were damaged, or changed by mistake | `python client.py --repair`, or the Repair button: see [repair-mode.md](repair-mode.md). Copies of the replaced files are kept as `<name>.bak`. |
| The changes are wanted and finished | A maintainer signs a release that contains them. Installs of that release are in the `release` state. |
| A newer release exists | Approving the update installs it; the files then match that release. |
| The changes are wanted and still in progress | Nothing to do: dev mode is the right state for a working copy. |

## What dev mode is not

- **Not a security feature.** It compares files with a release; it does not stop a modified client
  from running, and a modified `client.py` can report whatever it likes. Updates are protected by
  the signature checks described in [autoupdate.md](autoupdate.md), which dev mode leaves
  untouched.
- **Not a repair.** It never changes a file.
- **Not able to tell a developer from a damaged install.** Both are "files that differ". That is
  why it tells the user instead of deciding for them.

## Known gaps

- The dashboard notice is in five languages; the translations were not reviewed by native
  speakers.

## What has and has not been exercised

- The three states, the trust rules of step 3, the log line, the doctor line and the update policy
  are covered by `tests/test_client/test_package_state.py`.
- The log lines and the doctor line above are from real runs; the dashboard notice is from a real
  client in the web UI.
- Not run on Windows or macOS.
