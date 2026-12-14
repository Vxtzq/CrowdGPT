# CD-084: the update screen repeats the dashboard's colours instead of sharing them

- **Status:** proposed
- **Grounding:** inferred
- **Open question:** Q027

## Decision

The update screen page, a string constant in `client.py`, repeats eleven of the dashboard's light
and dark colour values from `client.html`, seven under the same names (`--bg`, `--text`, `--border`,
`--accent`, `--accent-dim`, `--warn`, `--err`) and four under shorter ones (`--card`, `--soft`,
`--dim`, `--muted` for `--bg-soft`, `--bg-softer`, `--text-dim`, `--text-muted`). It follows the
saved theme (`crowdgpt-theme` in `localStorage`) or, without one, the browser's dark preference.

## Why

- The screen stands in for the dashboard while the package is fetched, so it has to look like it, in
  light and dark. Commit `8bee9fc` moved it to the dashboard's new light palette when `main` was merged.
- It cannot read the colours from `client.html`: the PR says the screen "is part of `client.py`,
  loads nothing else", and `client.html` may be missing (see [CD-069](CD-069-missing-client-html-reported.md)). That
  the colours are repeated for this reason is not written next to the code.
- No test compares the two palettes, so nothing keeps them from drifting apart.

To find out: whether the repetition is deliberate, and whether a test should check that the colours of
the two files agree.

## Alternatives considered

- **Read the variables from `client.html` at run time:** the page would depend on a second file.
- **A neutral palette that never matches:** the screen would look like a different application.

## Consequences

Changing the dashboard palette in `client.html` does not change the update screen; both have to be
edited. Because the names differ, a search for a dashboard variable name does not find its copy in
`client.py`.

## Code

- [client.py:524-525](../../../client.py#L524-L525) (the `:root` and `.dark` variables).
- [client.py:564-565](../../../client.py#L564-L565) (the theme choice).
- [client.html:6-7](../../../client.html#L6-L7) (the dashboard's `:root` and `body.dark`).
