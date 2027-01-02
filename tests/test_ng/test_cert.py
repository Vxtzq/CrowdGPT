"""Round-certificate verification in the client protocol."""

from __future__ import annotations

import unittest

try:
    import cryptography  # noqa: F401
except Exception:  # pragma: no cover
    cryptography = None

from crowdgpt.ng import protocol


@unittest.skipIf(cryptography is None, "cryptography not installed")
class CertificateTests(unittest.TestCase):
    def test_round_certificate_verifies_and_tamper_fails(self):
        private, public = protocol.generate_keypair()
        record = {"round": 7, "leader": "node-a", "aggregate_weights": "a" * 64}
        envelope = protocol.sign_payload(record, private, "node-a")
        cert = {"node": "node-a", "pubkey": public, "sig": envelope["sig"]}
        self.assertTrue(protocol.verify_round_certificate(record, cert))
        tampered = {**record, "aggregate_weights": "b" * 64}
        self.assertFalse(protocol.verify_round_certificate(tampered, cert))

    def test_malformed_certificate_is_rejected(self):
        self.assertFalse(protocol.verify_round_certificate({"round": 1}, {"pubkey": "short", "sig": "short"}))


class RoundRecordProtocolTests(unittest.TestCase):
    def _valid_record(self, **overrides):
        base = {
            "schema": protocol.SCHEMA_VERSION,
            "round": 1,
            "opened_at": "2026-01-01T00:00:00Z",
            "closed_at": "2026-01-01T00:10:00Z",
            "base_weights": "a" * 64,
            "aggregate_weights": "b" * 64,
            "leader": "node-a",
            "witnesses": ["node-b"],
            "tickets_root": "c" * 64,
            "submissions_root": "d" * 64,
            "deltas_root": "e" * 64,
            "prev_record_hash": None,
            "eval": None,
            "bytes": {"down": 10, "up": 20},
            "code_versions": ["4.70"],
            "certificate": [],
        }
        base.update(overrides)
        return base

    def test_from_dict_rejects_non_mapping_bytes_and_certificate_items_with_protocol_error(self):
        for bad_bytes in (123, ["down"], "nope", None):
            with self.subTest(bad_bytes=bad_bytes):
                with self.assertRaises(protocol.ProtocolError):
                    protocol.RoundRecord.from_dict(self._valid_record(bytes=bad_bytes))
        for bad_cert in ([123], ["abc"], [None]):
            with self.subTest(bad_cert=bad_cert):
                with self.assertRaises(protocol.ProtocolError):
                    protocol.RoundRecord.from_dict(self._valid_record(certificate=bad_cert))

    def test_certificate_rejects_duplicate_node_or_pubkey(self):
        cert_a = {"node": "node-a", "pubkey": "1" * 64, "sig": "2" * 128}
        dup_node = {"node": "node-a", "pubkey": "3" * 64, "sig": "4" * 128}
        dup_key = {"node": "node-b", "pubkey": "1" * 64, "sig": "5" * 128}
        distinct = {"node": "node-b", "pubkey": "3" * 64, "sig": "4" * 128}

        rec = protocol.RoundRecord.from_dict(self._valid_record(certificate=[cert_a, distinct]))
        self.assertEqual(len(rec.certificate), 2)
        for certs in ([cert_a, dup_node], [cert_a, dup_key]):
            with self.subTest(certs=certs):
                with self.assertRaises(protocol.ProtocolError):
                    protocol.RoundRecord.from_dict(self._valid_record(certificate=certs))


if __name__ == "__main__":
    unittest.main()
