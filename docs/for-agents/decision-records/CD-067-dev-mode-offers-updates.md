# CD-067: in dev mode `auto` updates behave as `ask`, and a headless `ask` start says an update exists

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commits `7c4f4b6`, `3a4b346`; the docstrings)
- **Open question:** none

## Decision

When the package state is `dev` and the update mode would be `auto`, `_update_mode` returns `ask`,
wherever the setting came from (saved choice, default or `CROWDGPT_UPDATE_POLICY`). An update is
offered and never installed unasked. A headless start in `ask` mode logs once that a newer signed
release exists and that nothing was installed, naming `python client.py --repair` in dev mode and
`CROWDGPT_UPDATE_POLICY=auto` otherwise.

## Why

- An update replaces `client.py` and every package file that differs from the new release, which would
  overwrite files the volunteer or developer edited.
- There is no setting that brings `auto` back in dev mode; an approved update ("Update now") still works.
- A headless start has no dashboard to offer the update in, so the log line is the only place to say
  it exists. On `main` it said nothing.

Explained in: [docs/guides/dev-mode.md](../../guides/dev-mode.md), "Updates are offered, never installed
unasked"; [docs/guides/autoupdate.md](../../guides/autoupdate.md), "Dev mode".

## Code

- [crowdgpt/client/app/update_policy.py:23-40](../../../crowdgpt/client/app/update_policy.py#L23-L40) (`_update_mode`, `_dev_mode`).
- [crowdgpt/client/app/update_policy.py:75-87](../../../crowdgpt/client/app/update_policy.py#L75-L87) (`_check_at_start`).
