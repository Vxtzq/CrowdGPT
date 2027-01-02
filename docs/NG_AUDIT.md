# Signed records, fingerprints, and audit (P2)

The server side lives in the coordinator's repository (CrowdGPT-Server). The
`orchestrator/` paths below are relative to its `src/crowdgpt_server/`, the tests
to its root. Only `crowdgpt.ng.protocol` is in this repository.

## Node identity and round records

- The server keeps an Ed25519 key at `orchestrator_node_key.pem` (0600).
- It registers a `NodeRecord` (`orchestrator.nodes`) and publishes
  `/api/node` + `/api/nodes`.
- Every round close builds an `ng-1` `RoundRecord`: open/close timestamps,
  model digest, leader, ticket/submission/delta Merkle roots, previous record
  hash, byte counters, code versions.
- The leader signs the canonical payload; the certificate is appended after
  signing. `verify_certificate()` rejects a tampered field or unknown key.
- Key rotation writes `valid_until = now + overlap_s` on the old key; the
  registry resolves both keys during the overlap and only the new one after.
- The server can register a client key sent in `X-Client-Pubkey` and verify a
  signed `StepReceipt` (`ticket_id`, round, base hash, tokens, steps, loss
  samples, fingerprint root, timestamps, nonce). The current client keeps no
  such key and sends neither the header nor a receipt.

## Activation fingerprints

`orchestrator/fingerprints.py` implements the validator side:

- a fixed 1536x64 Gaussian projection;
- one 64-bit SimHash per token;
- 32-token block = 2-byte count + 32*8 bytes = **258 bytes**;
- roots are SHA-256 over blocks.

`orchestrator/validation.py` samples steps deterministically and compares
claimed blocks against a recompute callback. The current client does not
compute fingerprints, so nothing sends a root to check against.

## Audit log

`/api/audit/rounds`, `/api/audit/checkpoint`, `/api/audit/proof`, and
`/api/audit/chain` expose the append-only publications. A client can verify a
published record with `crowdgpt.ng.protocol.verify_round_certificate` and a
leaf with `verify_merkle_proof`; neither requires the server package. `/audit` is a small
HTML page over those endpoints.

Merkle roots are built over sorted leaves that are already SHA-256 hex digests; they
are not hashed again. A layer with an odd count repeats its last node, a parent is
SHA-256 of the two child digests as bytes, and an empty tree has root `sha256(b"")`.
A proof is a list of `{"side": "left"|"right", "hash": ...}` steps, where `side`
says where the sibling sits. `verify_merkle_proof` also accepts the key `position`,
the name the server uses. Roots from servers that hashed each leaf again before the
first layer will not match. `tests/test_ng/test_merkle_vector.py` holds a test vector
(leaves `sha256(b"a")`, `sha256(b"b")`, `sha256(b"c")`) that the server can share.

`public_rounds.jsonl` is copied into the HF
upload folder as `rounds.jsonl`; `CROWDGPT_AUDIT_MIRROR` copies it to an
independent path.

## Adversarial fixtures

`tests/test_orchestrator_adversarial.py` covers implausible loss, a sybil
origin pair, replay of a consumed ticket, duplicate delta content, and a
tampered signed record. The HTTP harness additionally rejects a submitted
loss of `0.001` with `{"reason":"implausible_loss"}`.

## Evidence

When this was written (2026-11-09):

- `CrowdGPT-Server`: 32 passed.
- `Crowdgpt-ng` harness: 12 passed.
