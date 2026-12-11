"""Client side of crowd research: signed declarative units, built-in code only.

The client trusts no field of a unit until (1) the Ed25519 signature over the
exact received bytes checks against a pinned research key and (2) its own
allowlist validator accepts every field. Units name built-in components by
enum; nothing received is executed, imported or unpickled.

Run:  python3 -m unittest tests.test_research_client -v
"""
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover
    import numpy as np
    import requests  # noqa: F401
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs numpy, requests and torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import client  # noqa: E402


# --------------------------------------------------------------- test signer
def _clamp(h):
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    return a | (1 << 254)


def _encode(P):
    zi = pow(P[2], client._ED_P - 2, client._ED_P)
    x, y = P[0] * zi % client._ED_P, P[1] * zi % client._ED_P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


class Signer:
    def __init__(self, seed=b"\x07" * 32):
        h = hashlib.sha512(seed).digest()
        self.a, self.prefix = _clamp(h), h[32:]
        self.pub = _encode(client._ed_mul(self.a, client._ED_G))

    def sign(self, msg):
        r = int.from_bytes(hashlib.sha512(self.prefix + msg).digest(), "little") % client._ED_L
        R = _encode(client._ed_mul(r, client._ED_G))
        k = int.from_bytes(hashlib.sha512(R + self.pub + msg).digest(), "little") % client._ED_L
        return (R + ((r + k * self.a) % client._ED_L).to_bytes(32, "little")).hex()


SIGNER = Signer()
PUB = [SIGNER.pub.hex()]


def arm(**over):
    a = {"arch": "hybrid_mingru", "d_model": 256, "n_layers": 8, "n_heads": 4,
         "attn_layers": [3, 7], "seq_len": 256, "batch": 16, "lr": 2.4e-3,
         "optimizer": "muon", "schedule": "wsd", "warmup_frac": 0.05}
    a.update(over)
    return a


def unit(**over):
    now = time.time()
    u = {"v": 1, "unit_id": "1" * 32, "experiment_id": "2" * 32, "rung": 0,
         "time_budget_s": 450, "seed": 7, "data_sha256": "a" * 64,
         "arms": {"baseline": arm(), "candidate": arm(lr=3e-3)},
         "issued_at": now, "expires_at": now + 3600, "nonce": "3" * 32}
    u.update(over)
    return u


def signed(doc):
    payload = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return payload, SIGNER.sign(payload)


class SignerSelfTest(unittest.TestCase):
    def test_signatures_verify_with_client_code(self):
        self.assertTrue(client.ed25519_verify(SIGNER.pub, b"m", bytes.fromhex(SIGNER.sign(b"m"))))


# --------------------------------------------------------------- validator
class ArmValidatorTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(client.research_validate_arm(arm())["attn_layers"], [3, 7])

    def test_hostile(self):
        cases = [{"extra": 1}, {"arch": "__import__('os')"}, {"arch": "../x"},
                 {"optimizer": "torch.optim.SGD"}, {"d_model": True}, {"d_model": 257},
                 {"d_model": 10 ** 30}, {"lr": float("nan")}, {"lr": float("inf")}, {"lr": "3e-3"},
                 {"lr": 1.0}, {"attn_layers": [3, 3]}, {"attn_layers": [9]},
                 {"attn_layers": list(range(100))}, {"n_heads": 3}, {"seq_len": {"$ref": "x"}},
                 {"arch": "rope_attn"}]  # rope_attn needs attn_layers == []
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(client.ResearchRejected):
                client.research_validate_arm(arm(**bad))

    def test_missing_key(self):
        a = arm(); del a["lr"]
        with self.assertRaises(client.ResearchRejected):
            client.research_validate_arm(a)

    def test_memory_cap(self):
        with self.assertRaises(client.ResearchRejected):
            client.research_validate_arm(arm(d_model=1024, n_layers=24, n_heads=8, attn_layers=[],
                                             seq_len=1024, batch=64))

    def test_local_vram_cap_is_respected(self):
        with self.assertRaises(client.ResearchRejected):
            client.research_validate_arm(arm(), mem_cap_bytes=256 * 2 ** 20)


class VerifyUnitTest(unittest.TestCase):
    def test_roundtrip(self):
        p, s = signed(unit())
        self.assertEqual(client.research_verify_unit(p, s, pubkeys=PUB)["unit_id"], "1" * 32)

    def test_no_pinned_key_means_disabled(self):
        p, s = signed(unit())
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(p, s, pubkeys=[])

    def test_tamper_and_wrong_key(self):
        p, s = signed(unit())
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(p.replace(b'"lr":0.003', b'"lr":0.004'), s, pubkeys=PUB)
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(p, s, pubkeys=[Signer(b"\x01" * 32).pub.hex()])

    def test_signed_but_hostile_still_rejected(self):
        # A compromised key must still only buy "run a built-in model with bounded numbers".
        for over in ({"script": "print(1)"}, {"data_sha256": "../../etc/passwd"},
                     {"arms": {"baseline": arm(), "candidate": arm(arch="exec")}},
                     {"time_budget_s": 10 ** 6}, {"v": 2}):
            p, s = signed(unit(**over))
            with self.subTest(over=over), self.assertRaises(client.ResearchRejected):
                client.research_verify_unit(p, s, pubkeys=PUB)

    def test_duplicate_keys_and_nan_rejected(self):
        raw = b'{"v":1,"v":1}'
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(raw, SIGNER.sign(raw), pubkeys=PUB)
        raw = b'{"x":NaN}'
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(raw, SIGNER.sign(raw), pubkeys=PUB)

    def test_expired_and_replayed(self):
        p, s = signed(unit(issued_at=1000.0, expires_at=2000.0))
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(p, s, pubkeys=PUB)
        p, s = signed(unit())
        seen = set()
        client.research_verify_unit(p, s, pubkeys=PUB, seen=seen)
        with self.assertRaises(client.ResearchRejected):
            client.research_verify_unit(p, s, pubkeys=PUB, seen=seen)


# --------------------------------------------------------------- data
class ShardTest(unittest.TestCase):
    def test_shard_is_hash_checked_and_cached(self):
        toks = np.arange(5000, dtype=np.uint16)
        blob = toks.tobytes()
        sha = hashlib.sha256(blob).hexdigest()

        class R:
            status_code = 200
            def raise_for_status(self): pass
            def iter_content(self, n): yield blob
            def __enter__(self): return self
            def __exit__(self, *a): pass

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(client.requests, "get", return_value=R()) as get:
            out = client.research_fetch_shard("https://srv", sha, cache_dir=Path(d))
            self.assertTrue(np.array_equal(out, toks))
            self.assertEqual(get.call_args[0][0], f"https://srv/research/data/{sha}")
            client.research_fetch_shard("https://srv", sha, cache_dir=Path(d))
            self.assertEqual(get.call_count, 1)  # cached
            with self.assertRaises(client.ResearchRejected):
                client.research_fetch_shard("https://srv", "b" * 64, cache_dir=Path(d))
            with self.assertRaises(client.ResearchRejected):
                client.research_fetch_shard("https://srv", "../x", cache_dir=Path(d))


# --------------------------------------------------------------- training
TINY = dict(d_model=64, n_layers=2, n_heads=2, seq_len=64, batch=2, warmup_frac=0.1)


class TrainTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tokens = np.random.default_rng(0).integers(0, 500, 40_000).astype(np.uint16)

    def test_every_builtin_combination_trains(self):
        for archname, layers in (("rope_attn", []), ("hybrid_mingru", [1])):
            for opt in client.RESEARCH_OPTIMIZERS:
                for sched in client.RESEARCH_SCHEDULES:
                    a = client.research_validate_arm(arm(arch=archname, attn_layers=layers, optimizer=opt,
                                                         schedule=sched, **TINY))
                    with self.subTest(a=(archname, opt, sched)):
                        r = client.research_run_arm(a, self.tokens, budget_s=1.0, seed=0, device="cpu",
                                                    eval_points=3)
                        self.assertGreater(r["steps"], 0)
                        self.assertEqual(r["tokens"], r["steps"] * 2 * 64)
                        self.assertTrue(1 <= len(r["curve"]) <= 64)
                        self.assertTrue(all(math.isfinite(p["loss"]) for p in r["curve"]))
                        self.assertLessEqual(r["curve"][-1]["t"], 1.0 * 1.1)

    def test_same_seed_same_first_batches(self):
        a = client.research_validate_arm(arm(arch="rope_attn", attn_layers=[], optimizer="adamw", **TINY))
        b1 = client._research_batches(self.tokens, a, seed=3, device="cpu")
        b2 = client._research_batches(self.tokens, a, seed=3, device="cpu")
        self.assertTrue(torch.equal(next(b1)[0], next(b2)[0]))

    def test_run_unit_pairs_both_arms_and_result_shape(self):
        a = arm(arch="rope_attn", attn_layers=[], optimizer="adamw", **TINY)
        u = client.research_validate_unit(unit(arms={"baseline": a, "candidate": dict(a, lr=3e-3)}))
        with mock.patch.object(client, "RESEARCH_RUNGS", (1, 2, 3)), \
                mock.patch.dict(u, {"time_budget_s": 1}):
            r = client.research_run_unit(u, self.tokens, device="cpu")
        self.assertEqual(set(r), {"baseline", "candidate", "device"})
        self.assertEqual(r["device"], "cpu")
        for k in ("baseline", "candidate"):
            self.assertEqual(set(r[k]), {"curve", "tokens", "steps"})
        json.dumps(r, allow_nan=False)  # what gets uploaded is plain finite JSON


class ArmOrderTest(unittest.TestCase):
    """Whichever arm runs first absorbs device warm-up; alternate the order and warm up untimed."""
    def _order(self, seed):
        u = client.research_validate_unit(unit(seed=seed))
        calls = []
        def fake(a, tokens, budget_s, seed, device, **kw):
            calls.append(a["lr"]); return {"curve": [{"t": 1.0, "loss": a["lr"]}], "tokens": 1, "steps": 1}
        with mock.patch.object(client, "research_run_arm", side_effect=fake), \
                mock.patch.object(client, "_research_warmup") as warm:
            r = client.research_run_unit(u, np.zeros(10, np.uint16), device="cpu")
        warm.assert_called_once()
        return calls, r

    def test_order_follows_seed_parity_and_results_stay_keyed(self):
        even, r0 = self._order(6)
        odd, r1 = self._order(7)
        self.assertEqual(even, [2.4e-3, 3e-3])     # baseline first
        self.assertEqual(odd, [3e-3, 2.4e-3])      # candidate first
        for r in (r0, r1):
            self.assertEqual(r["baseline"]["curve"][0]["loss"], 2.4e-3)
            self.assertEqual(r["candidate"]["curve"][0]["loss"], 3e-3)


class NoCodePathsTest(unittest.TestCase):
    def test_research_section_has_no_dynamic_code(self):
        src = Path(client.__file__).read_text(encoding="utf-8")
        start = src.index("# ======== CROWD RESEARCH ========")
        end = src.index("# ======== END CROWD RESEARCH ========")
        block = src[start:end]
        import re
        for banned in (r"(?<![\w.])exec\(", r"(?<![\w.])eval\(", r"(?<![\w.])compile\(", "importlib",
                       "__import__", "pickle", r"torch\.load", r"getattr\(", "subprocess", r"os\.system"):
            self.assertIsNone(re.search(banned, block), banned)


class RunnerTest(unittest.TestCase):
    def test_research_flag_picks_research_runner(self):
        with mock.patch.object(sys, "argv", ["client.py", "--research", "--headless"]):
            args = client.parse_args()
        self.assertIs(client._pick_runner(args), client.run_research)


if __name__ == "__main__":
    unittest.main()
