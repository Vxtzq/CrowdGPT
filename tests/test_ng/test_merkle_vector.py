"""Merkle test vector meant to be shared with the server tests."""

import hashlib

from crowdgpt.ng.protocol import merkle_proof, merkle_root, verify_merkle_proof

LEAVES = [hashlib.sha256(x).hexdigest() for x in (b"a", b"b", b"c")]
ROOT = "ca4d6f43563a356ecda2e7aa848c173a1b76209fa09c7dab27b6d4b1e27332e1"
PROOF_A = [
    {"side": "right", "hash": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"},
    {"side": "left", "hash": "749b7ca2a54111005e8fd558804ff78333d14b32de9bb15efb5ab282c4dadc81"},
]


def test_leaves():
    assert LEAVES == [
        "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
        "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d",
        "2e7d2c03a9507ae265ecf5b5356885a53393a2029d241394997265a1a25aefc6",
    ]


def test_root():
    assert merkle_root(LEAVES) == ROOT
    assert merkle_root(list(reversed(LEAVES))) == ROOT
    assert merkle_root([]) == hashlib.sha256(b"").hexdigest()


def test_proof():
    assert merkle_proof(LEAVES, LEAVES[0]) == PROOF_A
    for leaf in LEAVES:
        assert verify_merkle_proof(leaf, merkle_proof(LEAVES, leaf), ROOT)


def test_position_alias():
    old = [{"position": step["side"], "hash": step["hash"]} for step in PROOF_A]
    assert verify_merkle_proof(LEAVES[0], old, ROOT)
    bad = [{"position": "up", "hash": PROOF_A[0]["hash"]}]
    assert not verify_merkle_proof(LEAVES[0], bad, ROOT)
    assert not verify_merkle_proof(LEAVES[0], [{"hash": PROOF_A[0]["hash"]}], ROOT)
    assert not verify_merkle_proof(LEAVES[1], PROOF_A, ROOT)
    both = [{"side": s["side"], "position": "up", "hash": s["hash"]} for s in PROOF_A]
    assert verify_merkle_proof(LEAVES[0], both, ROOT)
