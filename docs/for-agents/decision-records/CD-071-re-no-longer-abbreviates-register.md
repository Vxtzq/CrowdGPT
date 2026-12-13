# CD-071: `--re` stops abbreviating `--register` once `--repair` exists

- **Status:** proposed
- **Grounding:** not established
- **Open question:** Q023

## Decision

The client keeps argparse's default prefix matching. With `--repair` added next to `--register`, `--re`
matches both and argparse refuses it as ambiguous. `--reg` and the full names still work. Nothing was
written to keep the old abbreviation.

## Why

The cause is written down: `--re` was accepted only while `--register` was the one option starting with
`re`. The pull request lists the loss under "Breaking changes" and `docs/CHANGELOG.md` records it. Why
the abbreviation was allowed to go, and not kept (for example by an explicit alias), is not written
anywhere.

To find out: whether the break is accepted on purpose (the abbreviation is rarely used), whether
`README` or `--help` should tell users to write `--reg`, and whether any launcher, script or doc still
passes `--re`.

## Alternatives considered

- **An explicit `--re` alias for `--register`:** keeps old command lines working.
- **Naming the new option so that it does not start with `re`:** `--repair` is the name the guides and
  the dashboard already use.

## Consequences

An old command line with `--re` fails with an argparse error instead of registering.

## Code

- [crowdgpt/client/app/arguments.py:12](../../../crowdgpt/client/app/arguments.py#L12) (`--register`).
- [crowdgpt/client/app/arguments.py:47-48](../../../crowdgpt/client/app/arguments.py#L47-L48) (`--repair`).
