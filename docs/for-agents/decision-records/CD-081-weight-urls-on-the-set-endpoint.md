# CD-081: coordinator-named weight URLs may be on the user's model-data endpoint as well as Hugging Face

- **Status:** proposed
- **Grounding:** stated (the docstring of `_require_hf_url`; commit `8bee9fc`; PR description)
- **Open question:** Q030

## Decision

`_require_hf_url` accepts a weight URL whose origin (scheme, host and port, no user name) is
`https://huggingface.co` or, when `CROWDGPT_MODELDATA_ENDPOINT` is set, that endpoint's origin. Any
other host is refused, and the error names both allowed origins.

## Context

The coordinator names the weight URLs. The check came from `main` (#275) and accepted only
`https://huggingface.co`. The port adds the user's endpoint (commit `8bee9fc`).

## Why

- The docstring gives the threat: a wrong or hostile coordinator must not be able to point the client at
  another host, such as one on the user's LAN.
- With only Hugging Face allowed, a user who set `CROWDGPT_MODELDATA_ENDPOINT` (and so serves the weights
  from a mirror or a test server) could not use the weights the coordinator names.
- The user chose that endpoint themselves, so allowing it widens the check only to a host they named
  (inferred; not written in the docstring, the commit or the PR).

To find out: whether `SECURITY.md` should say what the coordinator can and cannot make the client fetch,
and why a user-set endpoint widens that on purpose. No guide records the threat model or the same-origin
rule.

## Alternatives considered

- **Only `https://huggingface.co`:** `main`'s check; a user-set endpoint could not serve the weights
  the coordinator names.
- **Any host:** removes the protection against a hostile coordinator.

## Consequences

A client with the endpoint set trusts that host for weights the coordinator names.

## Code

- [crowdgpt/client/transfer/weights.py:50-63](../../../crowdgpt/client/transfer/weights.py#L50-L63) (`_require_hf_url`).
