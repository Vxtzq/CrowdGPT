# CD-048: the update screen picks its language from the browser or the system

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `56dbe0c`)
- **Open question:** none

## Decision

The update screen speaks English, French, Spanish, German or Turkish, the dashboard's languages. The
page picks one itself from the browser's language list (the system language in the desktop window),
by primary subtag (`fr-CA` gives French), and English when none matches. There is no setting. The
status keeps its English `text` and `reason` and adds message keys (`key`, `reason_key`) that the page
translates; the terminal `[update]` lines stay English.

## Why

- The screen is the first thing a volunteer sees after an update and would otherwise be English only.
- The dashboard does not save its language, so there is nothing saved to follow before the dashboard
  exists. The browser or system language is the only signal available.
- The status keeps its English `text` and `reason`, which the terminal lines use, and a key the page
  does not know is shown in that English (commit `56dbe0c`; autoupdate.md step 9).

## Alternatives considered

- **English only:** the starting point.
- **A setting for this page:** not added; the dashboard saves no language either.

## Consequences

Every sentence is in one dictionary in the page (`UPD_I18N`); a new language needs it added there. A
test checks every key in every language with the same placeholders.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 9, "Language").

## Code

- [client.py:477-500](../../../client.py#L477-L500) (`UPD_LANGS`, `UPD_I18N`, `updLang`, `updPick` in the page).
- [client.py:535-547](../../../client.py#L535-L547) (`_UPDATE_REASONS`, `_update_reason_key`).
