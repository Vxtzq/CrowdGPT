# CD-014: the names of the single-file `client.py` no longer resolve on it

- **Status:** proposed
- **Grounding:** inferred (the commit says what was removed, not why)
- **Open question:** none

## Decision

`client.py` imports every package module under its own name, so code that loads it reaches the client's
code as `client.<module>.<name>`, for example `client.transformer.SotaGPT`. A name of the old single
file (`client.SotaGPT`, `client.DIM`) is not forwarded.

## Context

The first split (`0819910`) kept a compatibility layer: `client.<name>` still resolved moved names, "for
reading, assigning and `mock.patch`", so tools and tests that did `import client` kept working. Commit
`bddad4f` removed it after tests, scripts and experiments (870 uses) were rewritten to name the owning
module.

## Why

Inferred: the package rule is that a name is written `module.name` so that patching it reaches every
caller. A forwarding name on `client` gives each moved name two spellings, and assigning or patching
`client.X` would not change what the module that owns `X` uses. Removing the layer leaves one name per
thing.

To find out: whether this was the reason, and whether the cost to out-of-tree scripts was weighed. The
PR description lists it under "Breaking changes".

## Alternatives considered

- **Keep the forwarding layer:** done first, then removed.
- **Forward by reading only:** not written about anywhere.

## Consequences

- A script outside this repository that does `client.SotaGPT` breaks and must use
  `client.transformer.SotaGPT` or import `crowdgpt.client.model.transformer`.
- Every patch target in the tests names the owning module (`tests: name the owning client module ...`
  commits).

## Code

- [client.py:1140-1145](../../../client.py#L1140-L1145) (the imports that give `client.<module>`).
- [client.py:1154-1155](../../../client.py#L1154-L1155) (the comment describing it).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), the paragraph after the `client.py` list.
