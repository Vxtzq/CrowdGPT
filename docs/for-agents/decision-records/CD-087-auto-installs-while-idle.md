# CD-087: with the policy "automatic", the idle window installs a newer release and restarts

- **Status:** proposed
- **Grounding:** stated (decided by the author, 2026-12-20)
- **Open question:** none

## Decision

`_idle_update_start` (the look every 30 minutes while the desktop window is open and nothing trains) no longer only
offers a release. By policy:

- **auto** (not dev mode): `_idle_install` downloads the newer release with `_newer_release`, looks at the guards
  again, installs it with `_apply_update` (the manifest it carries is the handoff) and restarts with
  `_restart_self`. The restart resumes training only if Start was pressed in the two seconds before it.
- **ask**: the update notice, once per version, as before. Nothing is installed.
- **off** and **pending** (not answered yet): no look.
- **dev mode** makes `auto` behave as `ask` in `_update_mode`, wherever the policy came from, so edited files are
  never replaced unasked ([dev-mode.md](../../guides/dev-mode.md)). That is unchanged.

The guards are the ones the look always had: nothing is looked for or installed while a round trains
(`api.thread`), an upload runs (`upload._upload_active`) or a repair runs (`_REPAIR_RUNNING`). They are asked before
the look and again right after the download, just before the install, because the download takes a while and
Start, an upload or a repair may have begun in the meantime; the policy is read again too, in case it was turned
off. A release that fails any check is dropped and the next look starts over.

## Context

Until now the idle look only showed the notice, even under `auto`: the guide said "it never installs and never
restarts by itself". A volunteer who chose "update automatically" and left the window open with training stopped
stayed on the old version until the next round boundary or "Update now".

## Why

- "Automatic" means the user does not want to be asked. The notice under `auto` asked them anyway.
- The reason the idle look did not restart was that the window "would pop up over" what the user was doing. The
  restart opens the window again on its own, as it does for every automatic update, and the web UI's tab reloads
  itself after the restart ([CD-005](CD-005-web-tab-reloads-on-new-process.md)); the user who chose automatic
  accepted that.
- Nothing is lost: a round is never running, an upload is never running, and the release is signed and checked as
  for every other update.

## Alternatives considered

- **Keep notice-only while idle** (the earlier state): the update waits for the next round, and a client that is
  never started again stays old.
- **Install without restarting:** the files on disk would be a newer release than the code in memory, a state the
  rest of the client does not expect (the between-rounds check would then find the same release again).
- **Make it a fourth policy:** a policy per moment of the day is more than the user asked for.

## Consequences

The window can restart by itself while the user is using the computer for something else. This is the cost of
"automatic" and is why it is a policy the user chooses (and `ask` is one click away in the dashboard).

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 2 and the policy table) and [docs/CHANGELOG.md](../../CHANGELOG.md).

## Code

- `_idle_busy`, `_idle_install`, `_idle_update_start` in [update_policy.py](../../../crowdgpt/client/app/update_policy.py).
- Tests: [test_update_while_idle.py](../../../tests/test_client/app/test_update_while_idle.py).
