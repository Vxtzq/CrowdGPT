# CD-079: the model-data address is one setting, `CROWDGPT_MODELDATA_ENDPOINT`, and `HF_ENDPOINT` is not read

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commits `c43a32a`, `1411695`; the comment above `MODELDATA_ENDPOINT`)
- **Open question:** Q028

## Decision

All seven places that wrote the Hugging Face address now read `config.MODELDATA_ENDPOINT`,
from `CROWDGPT_MODELDATA_ENDPOINT`, default `https://huggingface.co`. They are the token shards
(two), the model and engram addresses used when the coordinator names none (two), the post-round
weight prefetch (two), and the `--doctor` network probe (one). Hugging Face's own `HF_ENDPOINT`
is deliberately not read.

## Context

The address was typed in seven places, so pointing the client at another host (a mirror, or a local
server for tests) meant editing the code. Commit `c43a32a` first made it a setting named `HF_ENDPOINT`.
Commit `1411695` renamed it after the review of the offline round.

## Why

- A mirror set in `HF_ENDPOINT` for other Hugging Face tools must never change where the client
  downloads from (the comment in `config.py`, and commit `1411695`).
- The offline round points the setting at localhost to serve the weights and shards from a fake
  coordinator.
- Unset, nothing changes: the default is the old address.

To find out: whether mirrors are a supported use besides tests, and whether the README and `DOCKER.md`
environment tables should list it (only `docs/TUNING-MODEL-TRAINING.md` mentions it, for the offline round).

## Alternatives considered

- **Read `HF_ENDPOINT`:** the first version. Rejected for the reason above.
- **Keep the address in the code:** needs a code edit to point at a mirror or a test server.

## Consequences

`--doctor` probes the same model-data origin that downloads use, including when
`CROWDGPT_MODELDATA_ENDPOINT` points at a mirror or local test server.

## Code

- [crowdgpt/client/core/config.py:28-33](../../../crowdgpt/client/core/config.py#L28-L33) (`MODELDATA_ENDPOINT`).
- [crowdgpt/client/transfer/dataset.py:39-44](../../../crowdgpt/client/transfer/dataset.py#L39-L44) (token shards).
- [crowdgpt/client/transfer/weights.py:70-71](../../../crowdgpt/client/transfer/weights.py#L70-L71) (default weights).
- [crowdgpt/client/transfer/weights.py:132-139](../../../crowdgpt/client/transfer/weights.py#L132-L139) (post-round prefetch).
- [crowdgpt/client/app/doctor_report.py](../../../crowdgpt/client/app/doctor_report.py) (`--doctor` probe).
