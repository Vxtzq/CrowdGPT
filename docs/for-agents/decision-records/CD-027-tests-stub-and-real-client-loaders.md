# CD-027: two loaders for the client in tests: `stub_client` and `real_client`

- **Status:** proposed
- **Grounding:** stated (docstrings of `tests/support/stub_client.py` and `real_client.py`; commit message `439b733`)
- **Open question:** Q039, Q041

## Decision

`tests/support/stub_client.py` loads `client.py` once, from a temporary copy and a temporary working
directory, with `torch`, `torch.nn`, `torch.nn.functional`, `torch.utils`, `torch.utils.checkpoint`,
`numpy`, `requests`, `requests.exceptions` and `webview` replaced by stubs. `tests/support/real_client.py`
loads it the same way with the real `torch` and `numpy`, stubbing only `webview`; its `_REAL` is the
module and its folder, or `None` when torch or numpy is missing.

## Context

Both loaders lived inside test files (`test_coordinator_rejected.py` and `test_ng_codec.py`), and other
tests copied or imported them. They moved to `support/` unchanged, apart from copying the package with
`client_files.copy_client`, since `client.py` no longer holds the code.

## Why

- The stubbed loader needs only the standard library, so most of the suite runs where torch is not
  installed (CI runs the tests with and without torch).
- The temporary copy and working directory are so that the client's `checkpoints/` migration never
  touches a real folder (docstring).
- `real_client` exists for tests that call into real numerics: the delta codecs and the engram-mass
  tests use it, and skip when `_REAL` is `None`.

To find out: a rule for when a new test should use `stub_client` rather than `real_client` (the reason
above suggests: stub when the test does not need torch's numbers).

## Alternatives considered

Importing the loader from the first test file, as before; it made tests depend on each other (see
[CD-026](CD-026-tests-never-import-tests.md)).

## Code

- [tests/support/stub_client.py:39-53](../../../tests/support/stub_client.py#L39-L53) (`_install_stubs`).
- [tests/support/stub_client.py:68-99](../../../tests/support/stub_client.py#L68-L99) (`_load_client`).
- [tests/support/real_client.py:27-68](../../../tests/support/real_client.py#L27-L68) (`_load_real_client`).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), "Tests never import other tests".
