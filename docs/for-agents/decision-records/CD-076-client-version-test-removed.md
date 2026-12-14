# CD-076: no test pins `CLIENT_VERSION`; `test_client_version_is_4_24` is removed

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `aec6ec7`; PR description)
- **Open question:** Q034

## Decision

The test `test_client_version_is_4_24` is deleted. A release needs no test edit for its version number.

## Context

`main` still carries the test. It asserted the version bumped by the commit that added it (`76b20b8`).

## Why

- It only pinned the version of the commit that added it, so it failed at every release (4.29 is out on
  `main` too).
- The capability it came with, the q4 engram delta codec, stays covered through its header by
  `test_headers_advertise_engram_q4_capability`.

To find out: whether `docs/guides/autoupdate.md` (the maintainer's `CLIENT_VERSION` bump) should say that
releases need no test edits.

## Alternatives considered

- **Bump the number in the test at each release:** one more edit per release, for no check.
- **A floor instead of an equality** (`main` 4.28 replaced the test with `test_client_version_is_at_least_4_24`, `>= 4.24`):
  it no longer fails at each release, but it is still a pin of the version number by the code under test, and
  it checks nothing about q4. The capability header test checks the behaviour, so the test stays removed.

## Consequences

Nothing checks that the version is a particular value. `CLIENT_VERSION` is the only version number, so
the bump in `client.py` is the one place it is set.

## Code

- The test that keeps the capability covered: [tests/test_client/transfer/test_engram_q4_codec.py:94](../../../tests/test_client/transfer/test_engram_q4_codec.py#L94) (`test_headers_advertise_engram_q4_capability`).
- The version: [client.py:145](../../../client.py#L145) (`CLIENT_VERSION`).
