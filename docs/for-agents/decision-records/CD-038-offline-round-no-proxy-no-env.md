# CD-038: the offline round bypasses any proxy and drops the caller's `CROWDGPT_*` settings

- **Status:** proposed
- **Grounding:** stated (docstring of `_child_env`; commit message `1411695`)
- **Open question:** Q037

## Decision

`_child_env` builds the client's environment: it removes every `CROWDGPT_*` variable, adds
`127.0.0.1` and `localhost` to `NO_PROXY` and `no_proxy` (keeping hosts already there), and leaves
the proxy variables alone. It then adds its own settings, among them `CROWDGPT_MODELDATA_ENDPOINT`
pointing at the fake coordinator. `--profile-log` still reaches the client because it is an argument
after `--`, which the client turns into its own variable.

## Why

- With `HTTP_PROXY` or `HTTPS_PROXY` set on a developer's machine, `requests` would send the client's
  calls to the fake coordinator on 127.0.0.1 through the proxy (docstring).
- The script's docstring says the child is "given no credentials and the only server it is told about is
  the local one". Dropping `CROWDGPT_*` is what keeps a developer's `CROWDGPT_SERVER`, tokens or
  `CROWDGPT_PROFILE_LOG` from reaching the offline child. The docstring states the aim; that this is the
  reason for each variable is read from it, not written per variable.

## Alternatives considered

None written.

## Consequences

The docs explain the `NO_PROXY` bypass but not that the `CROWDGPT_*` variables are dropped. To find out:
whether that belongs in "A complete round, offline".

## Code

- [scripts/offline_round.py:137-150](../../../scripts/offline_round.py#L137-L150) (`_child_env`).
- [tests/test_e2e/test_offline_round.py:228-252](../../../tests/test_e2e/test_offline_round.py#L228-L252) (`ChildEnvironment`).
- [app/cli.py:25](../../../crowdgpt/client/app/cli.py#L25) (`--profile-log` becomes the variable).
