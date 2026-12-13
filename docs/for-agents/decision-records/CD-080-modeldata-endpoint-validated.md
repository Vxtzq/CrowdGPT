# CD-080: an invalid `CROWDGPT_MODELDATA_ENDPOINT` falls back to the default with one warning at start

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the docstring and comment in `config.py`; commit `1411695`)
- **Open question:** Q029

## Decision

Only `http(s)://host[:port]` is used: a path of `/` at most, no user name, query or fragment. Anything
else (`hf-mirror.com` without a scheme, a value with a path or a login) gives the default
`https://huggingface.co`. The client logs one warning at start-up, from `_warn_about_config`. Importing
`config` logs nothing.

## Why

- A mistyped value would otherwise produce broken download addresses.
- The warning is kept out of the import (`config.py`: "importing this module logs nothing") and emitted
  once from `cli.main`, after file logging is set up.
- Falling back keeps a mistyped optional setting from stopping the client. Why not refuse to start
  instead is not written down; the ruling that invalid values "fall back with one warning" settles the
  behaviour, not that alternative.

To find out: what a user sees when the value is mistyped (only the log line and `docs/CHANGELOG.md`
describe it), and whether the README should say so.

## Alternatives considered

- **Refuse to start on an invalid value:** the user finds the mistake at once; a volunteer whose
  environment holds a stale value could not run the client.
- **Accept any string:** produces the broken addresses above.

## Code

- [crowdgpt/client/core/config.py:11-26](../../../crowdgpt/client/core/config.py#L11-L26) (`_parse_modeldata_endpoint`).
- [crowdgpt/client/core/config.py:31-33](../../../crowdgpt/client/core/config.py#L31-L33) (`MODELDATA_ENDPOINT_WARNING`).
- [crowdgpt/client/app/cli.py:16-18](../../../crowdgpt/client/app/cli.py#L16-L18) (`_warn_about_config`), called at [cli.py:40](../../../crowdgpt/client/app/cli.py#L40).
