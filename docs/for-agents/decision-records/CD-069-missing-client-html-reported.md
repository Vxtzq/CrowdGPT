# CD-069: a missing `client.html` is reported, not downloaded

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the docstring of `_load_client_html_template`)
- **Open question:** none

## Decision

When `client.html` is missing, unreadable or lacks the placeholders the updater validates,
`_load_client_html_template` returns `None` and logs the path, with the advice to run
`python client.py --repair` (or restore the file from version control). The desktop window and `--web`
then end with status 4. Nothing is downloaded.

## Why

- On `main` a missing `client.html` was downloaded from `main` at start, if its hash matched the signed
  release of that version. A development build could not choose to go without it, and a start changed
  a file nobody asked it to.
- Dev builds are never fetched, modified or stopped by the client. Only finishing an update or an
  explicit `--repair` writes files.

Explained in: [docs/guides/repair-mode.md](../../guides/repair-mode.md), "Nothing else replaces a file".

## Code

- [crowdgpt/client/app/webpage.py:58-73](../../../crowdgpt/client/app/webpage.py#L58-L73) (`_load_client_html_template`).
- The two callers that return status 4: [crowdgpt/client/app/gui.py:125-126](../../../crowdgpt/client/app/gui.py#L125-L126), [crowdgpt/client/app/web_runner.py:44-45](../../../crowdgpt/client/app/web_runner.py#L44-L45).
