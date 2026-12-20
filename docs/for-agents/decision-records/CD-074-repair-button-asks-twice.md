# CD-074: the Repair button asks twice and is off while the page shows training

- **Status:** proposed
- **Grounding:** stated (commits `23b3a19` and `85d46ae`; the comments above `renderDevNotice`)
- **Open question:** none

## Decision

The button opens a confirmation that names the `.bak` copies and the restart, and the page calls the
client only after the second click. The button is disabled from Start until the client reports idle,
and says why. `repairResult` turns the client's `repair_result` event into a message, and the page
reloads once the restarted client answers ([CD-005](CD-005-web-tab-reloads-on-new-process.md)).

## Why

- A repair replaces files and restarts the client, so it must never fire by accident (the comment above
  `renderDevNotice`: "it is asked for twice (button, then confirmation)").
- The button is off while training "so nobody goes through the confirmation only to be refused"
  (commit `85d46ae`). The client's own check stays the authority (see
  [CD-065](CD-065-api-repair-refuses-unsafe-moments.md)).

Explained in: [docs/guides/repair-mode.md](../../guides/repair-mode.md), "Confirmation and checks
(dashboard only)" and "Dashboard: report and restart".

## Code

- [client.html:722-726](../../../client.html#L722-L726) (the confirmation).
- [client.html:1069-1075](../../../client.html#L1069-L1075) (`repairResult`).
- [client.html:1077-1085](../../../client.html#L1077-L1085) (the button and confirmation handlers).
