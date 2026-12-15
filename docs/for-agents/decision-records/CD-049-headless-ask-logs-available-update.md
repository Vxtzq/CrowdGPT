# CD-049: a headless start in `ask` mode logs that an update is available

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `3a4b346`)
- **Open question:** none

## Decision

`_check_at_start` still installs a newer signed release and restarts in `auto`. In `ask` it calls
`_offer_update` once and logs a warning: version X is available, this client is Y, nothing was
installed, and how to install it (`CROWDGPT_UPDATE_POLICY=auto`, or `python client.py --repair` in dev
mode). It installs nothing.

## Why

- A headless client has no dialog to ask in, and before this change the `ask` policy checked nothing,
  so an unattended client never said that a newer release existed.
- `ask` means the user approves the install, so the client reports and leaves the choice to them.

## Alternatives considered

- **Check nothing in `ask` mode:** the previous behaviour.

## Consequences

The check costs one manifest request at start, only in `ask` mode.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 2) and
[docs/guides/dev-mode.md](../../guides/dev-mode.md).

## Code

- [crowdgpt/client/app/update_policy.py:75-87](../../../crowdgpt/client/app/update_policy.py#L75-L87) (`_check_at_start`).
- [crowdgpt/client/app/cli.py:49-51](../../../crowdgpt/client/app/cli.py#L49-L51) (the call).
