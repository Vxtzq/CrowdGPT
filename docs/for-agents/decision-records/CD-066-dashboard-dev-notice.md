# CD-066: the dashboard shows a dev-mode notice with the differing files

- **Status:** proposed
- **Grounding:** stated (commit `23b3a19`; the problem in `docs/guides/dev-mode.md`)
- **Open question:** none

## Decision

The page template receives the package state as JSON in `__PACKAGE_STATE__`, with the names escaped.
In dev mode `renderDevNotice` shows a dismissible notice above the overview with the number of
differing files, the list on demand and a Repair button. It shows on every page and in the dashboard's
five languages.

## Why

- Before, the dashboard never said that the running files differ from the signed release, so a
  volunteer could not tell why updates stopped installing by themselves (see
  [CD-067](CD-067-dev-mode-offers-updates.md)).
- The notice only informs. A developer with edited files can dismiss it.
- The names are escaped because they come from files on disk and go into a script string.

Explained in: [docs/guides/dev-mode.md](../../guides/dev-mode.md), "The dashboard shows a notice";
[docs/guides/repair-mode.md](../../guides/repair-mode.md), "What makes the Repair button appear".

## Code

- [crowdgpt/client/app/webpage.py:21-26](../../../crowdgpt/client/app/webpage.py#L21-L26) (`_package_state_js`).
- [client.html:1050-1068](../../../client.html#L1050-L1068) (`_pkg`, `canRepair`, `renderDevNotice`).
- [client.html:527](../../../client.html#L527) (the notice's markup).
