# CD-028: a private copy of the client carries its package and its signed manifest

- **Status:** proposed
- **Grounding:** stated for `private_package` (its docstring); not established for copying the manifest (the docstring's reason contradicts `_must_fetch`)
- **Open question:** Q040

## Decision

`copy_client(dest)` copies `client.py`, the `crowdgpt` package (without `__pycache__`, `release.txt*`,
`release-pending.txt*`) and `docs/version.txt` with its `.sig` into `dest`. `private_package()` gives the
`client.py` loaded inside its block its own instances of the package modules, and puts `sys.modules` and
`sys.path` back afterwards.

## Why

- Each test that loaded a private copy of `client.py` used to copy that one file. With the code in
  `crowdgpt/client/`, a lone `client.py` would try to fetch its package from the network.
- The docstring says that without the manifest the copy would fetch its package. That does not match
  `_must_fetch`: a copy that has its package and no manifest is a development build and fetches
  nothing. At HEAD `docs/version.txt` lists no package file, so the copy starts as a development
  build either way. Not established: why the manifest is copied (perhaps for tests that read it,
  such as dev mode, repair or the update check). To find out: which tests fail without it, and
  whether the docstring should be corrected.
- `client.py` imports its package by name, so without `private_package` a second copy would reuse the
  modules, the state and the stubbed `torch` of the first (docstring).

## Alternatives considered

None written.

## Consequences

The copy skips `release.txt*` and `release-pending.txt*`, so it never reads the checkout's own
install record (`crowdgpt/release.txt`) or handoff (`crowdgpt/release-pending.txt`).

## Code

- [tests/support/client_files.py:17-29](../../../tests/support/client_files.py#L17-L29) (`copy_client`).
- [tests/support/client_files.py:36-52](../../../tests/support/client_files.py#L36-L52) (`private_package`).
- [client.py:857-863](../../../client.py#L857-L863) (`_must_fetch`).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), "Many tests load a private copy".
