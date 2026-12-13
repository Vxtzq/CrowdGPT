# CD-012: `Api` and `TerminalDashboard` are assembled from mixin classes; `--doctor` is three modules

- **Status:** proposed
- **Grounding:** inferred (the commit says what moved, not why mixins)
- **Open question:** Q012

## Decision

The two largest classes of the interfaces are built from mixins, one concern each, each in its own
module: `Api` (`app/jsapi.py`) from `api_devices`, `api_account`, `api_training`, `api_updates`; and
`TerminalDashboard` (`app/tui.py`) from `tui_events`, `tui_panels`, `tui_keys` (with `tui_labels` and
`tui_text` as helpers). `--doctor` is split into `doctor` (the command), `doctor_report` (collects the
checks) and `doctor_probes` (the individual checks).

## Context

Commit `085fcb0` first decided not to split these classes: it "would mean rewriting code rather than
moving it". Commit `7a88cad` then did split them: "their methods move, unchanged, into mixin classes in
their own modules". `f260f2d` split the doctor.

## Why

Inferred: a mixin lets a method move to another file without changing it, because it still reads
`self`. A helper module with plain functions would have meant passing the object around and rewriting
every method, which the first commit had ruled out. The same restriction (move, do not rewrite) applies
to the whole restructure.

To find out: whether the maintainer wants a rule for new code (a new method goes in the mixin of its
concern, a new concern gets a new mixin), and why the doctor is three modules (testability, file
size, or import order).

## Alternatives considered

- **Leave the classes whole:** the first choice in `085fcb0`; they were among the largest blocks of the
  file.
- **Helper modules with functions:** needs a rewrite of the methods.

## Consequences

- The class is in one place only by its base list; a method is found by the module of its concern.

## Code

- [app/jsapi.py:10-104](../../../crowdgpt/client/app/jsapi.py#L10-L104) (`Api`).
- [app/tui.py:21-139](../../../crowdgpt/client/app/tui.py#L21-L139) (`TerminalDashboard`).
- [app/doctor.py:24-30](../../../crowdgpt/client/app/doctor.py#L24-L30) (`run_doctor`).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), `app/`.
