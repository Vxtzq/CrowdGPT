# Decision records

Design decisions taken while changing the client, written down so that agents and future
contributors can see why the code is the way it is before they change it, and so that the
maintainer can confirm or overturn each one.

One file per decision. Each record says what was decided, why, what else was considered, what it
costs, and how sure the reason is. Line links point at the code as it is in the commit that added
the record; when the code moves, update the links with the record.

## Status

| Status | Meaning |
|---|---|
| `proposed` | Written from the code and the discussion of the change. Not yet confirmed by the maintainer. |
| `confirmed` | The maintainer agreed with the decision and its reason. |
| `superseded` | Replaced by a later decision (the record names it). |

## How sure the reason is

| Grounding | Meaning |
|---|---|
| `stated` | The reason is written in the code (a docstring or comment) or in the change's own discussion. |
| `inferred` | The reason follows from how the code behaves, but nobody wrote it down at the time. |
| `not established` | The behaviour is deliberate but its reason is unknown. The record says what to find out. |

Before relying on a `proposed` record, check its grounding. Before changing the code a record
describes, read the record and update or supersede it in the same change.

## Records

| ID | Decision | Status | Grounding | Open question |
|---|---|---|---|---|
| [CD-001](CD-001-package-signed-whole.md) | The package is signed and installed whole; no module is fetched at first use | proposed | stated | Q016 |
| [CD-002](CD-002-apply-update-takes-two-files.md) | `_apply_update` needs `client.py` and `client.html` and ignores anything after them | proposed | not established | Q017 |
| [CD-003](CD-003-update-screen-waits-for-its-port.md) | The browser update screen waits for its port instead of moving to another | proposed | inferred | Q018 |
| [CD-004](CD-004-desktop-update-screen-restarts.md) | The desktop update screen restarts the client to open the real window | proposed | stated | Q019 |
| [CD-005](CD-005-web-tab-reloads-on-new-process.md) | An open web tab reloads only when the client process changed | proposed | stated | Q020 |
| [CD-006](CD-006-docker-copies-the-package.md) | Docker copies the package into the data volume instead of linking it | proposed | stated | Q021 |

The question IDs refer to `docs/review/OPEN_QUESTIONS.md`, the audit of unexplained decisions
proposed in pull request #289. When a record is confirmed, mark its question `resolved` there with
a link to the record.
