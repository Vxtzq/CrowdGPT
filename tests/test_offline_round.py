"""The client run through complete rounds offline, against the fake coordinator.

Three parts, from the cheapest to the most complete:

  * the fake coordinator's HTTP behaviour (standard library only);
  * its check of an uploaded delta, on hand-built deltas (numpy);
  * real rounds: tools/offline_round.py starts the unmodified client in a child process with a
    small seeded model on the CPU, and the fake coordinator checks what it uploads (torch);
  * the HF_ENDPOINT setting of client.py that makes those rounds possible (torch).

Run:  python3 -m unittest discover -s tests -v
"""
import concurrent.futures
import gzip
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import fake_coordinator  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - the stub job has no wheels
    np = None
try:
    import torch  # noqa: F401
    import safetensors  # noqa: F401
    _TORCH = np is not None
except Exception:  # pragma: no cover - not installed, or a build whose libraries are missing
    _TORCH = False

MODEL_SIZE, ENGRAM_ROWS, DIM = 40, 7, 4
TASK = {"taskId": "t1", "crossCheck": {"enabled": True, "targetSeed": 5, "targetLocalSteps": 8, "targetBatchSize": 2,
                                       "targetAccumSteps": 4, "targetDeltaCodec": "off"}}


def _bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _delta(base=None, rows=(1, 3), **changes):
    """A dense delta file as the client writes it, for the task above."""
    meta = {"taskId": "t1", "loss": 3.0, "localSteps": 8, "isDelta": True, "weightFormat": "bf16", "hasEngram": bool(rows),
            "engramSparseCount": len(rows), "deltaCodec": "off", "optimizerSteps": 2, "accum": 4, "crossCheckUsed": True,
            "actualSeed": 5, "actualSteps": 8, "actualBatchSize": 2, "lastLoss": 2.5, "lossStd": 0.5, "lossSamples": 8}
    meta.update(changes)
    header = json.dumps(meta).encode()
    base = np.linspace(-1, 1, MODEL_SIZE) if base is None else base
    tail = np.asarray(rows, dtype=np.uint32).tobytes() + _bf16(np.ones(len(rows) * DIM)).tobytes()
    return gzip.compress(struct.pack("<I", len(header)) + header + _bf16(base).tobytes() + tail)


def _request(url, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r: return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.blob = Path(self.tmp.name) / "blob.bin"; self.blob.write_bytes(bytes(range(200)))

    def _start(self, scenario="ok"):
        c = fake_coordinator.FakeCoordinator(TASK, {"/files/blob.bin": self.blob}, (MODEL_SIZE, ENGRAM_ROWS, DIM), scenario=scenario)
        c.start(); self.addCleanup(c.stop)
        return c

    def test_round_status_is_an_open_round_far_from_its_cutoff(self):
        c = self._start()
        status, _h, body = _request(c.url + "/fl/round_status")
        st = json.loads(body)
        self.assertEqual(status, 200)
        self.assertFalse(st["is_aggregating"] or st["in_cooldown"])
        self.assertGreater(st["max_round_hours"] - st["round_elapsed_hours"], 1)

    def test_task_is_served_as_json(self):
        c = self._start()
        status, headers, body = _request(c.url + "/fl/task?format=bf16&skip_weights=true")
        self.assertEqual((status, json.loads(body)), (200, TASK))
        self.assertIn("json", headers["Content-Type"])

    def test_wait_scenario_answers_wait_once(self):
        c = self._start("wait")
        self.assertEqual(json.loads(_request(c.url + "/fl/task")[2]).get("status"), "wait")
        self.assertEqual(json.loads(_request(c.url + "/fl/task")[2]), TASK)

    def test_refusals(self):
        for scenario, code in (("refused", 403), ("update-required", 426)):
            with self.subTest(scenario):
                c = self._start(scenario)
                status, _h, body = _request(c.url + "/fl/task")
                self.assertEqual(status, code)
                self.assertTrue(json.loads(body)["detail"])

    def test_unknown_scenario_is_refused(self):
        with self.assertRaises(ValueError): fake_coordinator.FakeCoordinator(TASK, {}, (1, 1, 1), scenario="nope")

    def test_file_head_gives_size_and_hash_without_a_body(self):
        c = self._start()
        status, headers, body = _request(c.url + "/files/blob.bin", method="HEAD")
        self.assertEqual((status, body, headers["Content-Length"]), (200, b"", "200"))
        self.assertEqual(headers["ETag"].strip('"'), hashlib.sha256(self.blob.read_bytes()).hexdigest())

    def test_file_range(self):
        c = self._start()
        status, headers, body = _request(c.url + "/files/blob.bin", headers={"Range": "bytes=10-19"})
        self.assertEqual((status, body, headers["Content-Range"]), (206, bytes(range(10, 20)), "bytes 10-19/200"))
        status, _h, body = _request(c.url + "/files/blob.bin", headers={"Range": "bytes=190-"})
        self.assertEqual((status, body), (206, bytes(range(190, 200))))
        self.assertEqual(_request(c.url + "/files/blob.bin", headers={"Range": "bytes=200-"})[0], 416)

    def test_unexpected_request_is_recorded_as_a_problem(self):
        c = self._start()
        self.assertEqual(_request(c.url + "/fl/nothing")[0], 404)
        self.assertEqual(c.problems, ["unexpected request: GET /fl/nothing"])

    def test_requests_are_recorded_in_order(self):
        c = self._start()
        for path in ("/fl/round_status", "/fl/task?x=1", "/fl/round_status"): _request(c.url + path)
        self.assertEqual(c.paths(), ["GET /fl/round_status", "GET /fl/task"])
        self.assertEqual(len(c.requests), 3)

    def test_chunk_with_a_wrong_hash_is_refused(self):
        c = self._start()
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps({"chunks": 1}).encode())[2])["uploadId"]
        status, _h, _b = _request(f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index=0", "POST", b"abc", {"X-Chunk-Sha256": "0" * 64})
        self.assertEqual(status, 400)

    def test_finalize_refuses_a_missing_chunk(self):
        c = self._start()
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps({"chunks": 2}).encode())[2])["uploadId"]
        _request(f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index=0", "POST", b"abc", {"X-Chunk-Sha256": hashlib.sha256(b"abc").hexdigest()})
        self.assertEqual(_request(c.url + "/fl/submit/finalize", "POST", json.dumps({"uploadId": upload_id}).encode())[0], 400)

    @unittest.skipIf(np is None, "needs numpy")
    def test_chunked_upload_is_assembled_and_checked(self):
        c = self._start(); raw = _delta(); parts = [raw[:50], raw[50:]]
        plain = gzip.decompress(raw); header = json.loads(plain[4:4 + struct.unpack("<I", plain[:4])[0]])
        init = {**header, "totalBytes": len(raw), "chunkSize": 50, "chunks": 2, "checksum": hashlib.sha256(raw).hexdigest()}
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps(init).encode())[2])["uploadId"]
        for i, part in enumerate(parts):
            status = _request(f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index={i}", "POST", part, {"X-Chunk-Sha256": hashlib.sha256(part).hexdigest()})[0]
            self.assertEqual(status, 200)
        status, _h, body = _request(c.url + "/fl/submit/finalize", "POST", json.dumps({"uploadId": upload_id}).encode())
        self.assertEqual((status, json.loads(body)["accepted"]), (200, True))
        self.assertEqual((c.submissions[0]["via"], c.submissions[0]["problems"]), ("chunked (2 chunks)", []))

    @unittest.skipIf(np is None, "needs numpy")
    def test_direct_upload_503_once(self):
        c = self._start("submit-503")
        self.assertEqual(_request(c.url + "/fl/submit", "POST", _delta(), {"Content-Encoding": "gzip"})[0], 503)
        self.assertEqual(_request(c.url + "/fl/submit", "POST", _delta(), {"Content-Encoding": "gzip"})[0], 200)
        self.assertEqual([s["problems"] for s in c.submissions], [[]])


@unittest.skipIf(np is None, "needs numpy")
class DeltaCheck(unittest.TestCase):
    def _problems(self, raw):
        return fake_coordinator.check_delta(raw, TASK, MODEL_SIZE, ENGRAM_ROWS, DIM)[1]

    def test_a_correct_delta_passes(self):
        report, problems = fake_coordinator.check_delta(_delta(), TASK, MODEL_SIZE, ENGRAM_ROWS, DIM)
        self.assertEqual(problems, [])
        self.assertEqual((report["base"]["entries"], report["engram_rows"], report["meta"]["taskId"]), (MODEL_SIZE, 2, "t1"))

    def test_header_fields_must_match_the_task(self):
        for field, value in (("taskId", "other"), ("actualSeed", 6), ("actualSteps", 7), ("actualBatchSize", 4), ("accum", 8),
                             ("optimizerSteps", 1), ("crossCheckUsed", False)):
            with self.subTest(field):
                self.assertTrue(any(f"header {field} " in p for p in self._problems(_delta(**{field: value}))))

    def test_non_finite_loss_is_reported(self):
        self.assertTrue(any("header loss" in p for p in self._problems(_delta(loss=float("nan")))))

    def test_non_finite_and_empty_deltas_are_reported(self):
        bad = np.linspace(-1, 1, MODEL_SIZE); bad[3] = np.inf
        self.assertIn("the base delta holds NaN or Inf", self._problems(_delta(base=bad)))
        self.assertIn("the base delta is all zeros: training changed nothing", self._problems(_delta(base=np.zeros(MODEL_SIZE))))

    def test_wrong_sizes_are_reported(self):
        self.assertTrue(any("engram tail is" in p for p in self._problems(_delta(base=np.ones(MODEL_SIZE + 1)))))
        self.assertTrue(any("engram tail is" in p for p in self._problems(_delta(engramSparseCount=3))))

    def test_engram_rows_must_exist_and_be_distinct(self):
        self.assertIn("engram tail names a row outside the table", self._problems(_delta(rows=(1, ENGRAM_ROWS))))
        self.assertIn("engram tail repeats a row", self._problems(_delta(rows=(2, 2))))

    def test_garbage_is_reported_not_raised(self):
        self.assertTrue(self._problems(b"not gzip")[0].startswith("not a gzip file"))
        self.assertTrue(self._problems(gzip.compress(struct.pack("<I", 5) + b"{oops"))[0].startswith("unreadable header"))


@unittest.skipUnless(_TORCH, "needs a working torch, numpy and safetensors")
class OfflineRounds(unittest.TestCase):
    """Real rounds with the small model. The three runs are independent processes, started together."""

    @classmethod
    def setUpClass(cls):
        import offline_round
        runs = {"ok": {}, "bad-chunk": {"scenario": "bad-chunk"}, "refused": {"scenario": "refused"}}
        with concurrent.futures.ThreadPoolExecutor(len(runs)) as pool:
            futures = {name: pool.submit(offline_round.run, out=lambda *_: None, show_client=False, **kw) for name, kw in runs.items()}
            cls.results = {name: f.result() for name, f in futures.items()}

    def _passed(self, name):
        result = self.results[name]
        self.assertTrue(result["ok"], "\n".join(result["failures"] + result.get("client_log", [])[-40:]))
        return result

    def test_a_normal_round_goes_through_every_exchange(self):
        result = self._passed("ok")
        want = ["GET /fl/round_status", "GET /fl/task", "HEAD /Vxtzq/Crowd-v1.6/resolve/offline/model_bf16.safetensors",
                "HEAD /Vxtzq/Crowd-v1.6/resolve/offline/engram_bf16.safetensors",
                "GET /Vxtzq/Crowd-v1.6/resolve/offline/model_bf16.safetensors", "GET /Vxtzq/Crowd-v1.6/resolve/offline/engram_bf16.safetensors",
                "HEAD /datasets/offline/shard/resolve/main/chunks/chunk_0000.bin", "GET /datasets/offline/shard/resolve/main/chunks/chunk_0000.bin",
                "POST /fl/submit"]
        seen = [r for r in result["requests"] if r in want]
        self.assertEqual(seen, want)

    def test_the_delta_reports_the_task_it_trained(self):
        sub = self._passed("ok")["submission"]; meta = sub["meta"]
        self.assertEqual((sub["via"], sub["base"]["container"]), ("direct", "SPK2"))
        self.assertEqual((meta["actualSeed"], meta["actualSteps"], meta["actualBatchSize"], meta["accum"], meta["optimizerSteps"]), (1234, 16, 2, 4, 4))
        self.assertEqual(meta["tokensProcessed"], 16 * 2 * 64)
        self.assertGreater(sub["base"]["entries"], 0)
        self.assertGreater(sub["engram_rows"], 0)

    def test_a_lost_chunk_is_sent_again(self):
        result = self._passed("bad-chunk")
        self.assertTrue(result["submission"]["via"].startswith("chunked"))
        self.assertIn("POST /fl/submit/finalize", result["requests"])
        self.assertNotIn("POST /fl/submit", result["requests"])

    def test_two_runs_of_the_same_task_give_the_same_delta(self):
        self.assertEqual(self._passed("ok")["submission"]["payload_sha256"], self._passed("bad-chunk")["submission"]["payload_sha256"])

    def test_a_refused_client_trains_and_uploads_nothing(self):
        result = self._passed("refused")
        self.assertEqual(result["client_exit"], 7)
        self.assertNotIn("submission", result)
        self.assertFalse([r for r in result["requests"] if "resolve" in r or r.startswith("POST")])

    def test_the_run_leaves_nothing_behind(self):
        for result in self.results.values():
            self.assertFalse(Path(result["folder"]).exists())


@unittest.skipUnless(_TORCH, "needs a working torch, numpy and safetensors")
class HfEndpoint(unittest.TestCase):
    """client.py fetches weights and shards from HF_ENDPOINT; unset, nothing changes."""

    @classmethod
    def setUpClass(cls):
        import client
        cls.client = client

    def _allowed(self, url, endpoint="https://huggingface.co"):
        with mock.patch.object(self.client, "HF_ENDPOINT", endpoint):
            try: self.client._require_hf_url(url, "model_bf16.safetensors")
            except RuntimeError: return False
            return True

    def test_default_accepts_only_huggingface_over_https(self):
        for url in ("https://huggingface.co/a/b", "https://huggingface.co:443/a/b"):
            with self.subTest(url): self.assertTrue(self._allowed(url))
        for url in ("http://huggingface.co/a/b", "https://huggingface.co:8443/a/b", "https://user@huggingface.co/a/b",
                    "https://hf.example.com/a/b", "http://127.0.0.1:9/a/b", "https://huggingface.co.evil.net/a/b"):
            with self.subTest(url): self.assertFalse(self._allowed(url))

    def test_default_refusal_message_is_unchanged(self):
        with mock.patch.object(self.client, "HF_ENDPOINT", "https://huggingface.co"):
            with self.assertRaises(RuntimeError) as cm: self.client._require_hf_url("http://127.0.0.1:9/a", "model_bf16.safetensors")
        self.assertEqual(str(cm.exception), "model_bf16.safetensors: weight URL is not on https://huggingface.co, refused: http://127.0.0.1:9/a")

    def test_a_set_endpoint_is_accepted_in_addition_to_huggingface(self):
        endpoint = "http://127.0.0.1:4242"
        self.assertTrue(self._allowed(endpoint + "/a/b", endpoint))
        self.assertTrue(self._allowed("https://huggingface.co/a/b", endpoint))
        for url in ("http://127.0.0.1:4243/a/b", "http://127.0.0.2:4242/a/b", "https://127.0.0.1:4242/a/b"):
            with self.subTest(url): self.assertFalse(self._allowed(url, endpoint))

    def test_the_endpoint_comes_from_the_environment(self):
        # The value is read once, when client.py is imported, so it takes a fresh interpreter.
        def endpoint(**env):
            with tempfile.TemporaryDirectory() as cwd:       # client.py looks at $CWD/checkpoints when it starts
                base = {k: v for k, v in os.environ.items() if k != "HF_ENDPOINT"}
                code = f"import sys; sys.path.insert(0, {str(REPO)!r}); import client; print('ENDPOINT=' + client.HF_ENDPOINT)"
                run = subprocess.run([sys.executable, "-c", code], cwd=cwd, env={**base, **env}, capture_output=True, text=True, timeout=300)
            lines = [line for line in run.stdout.splitlines() if line.startswith("ENDPOINT=")]
            self.assertTrue(lines, run.stdout + run.stderr)
            return lines[-1][len("ENDPOINT="):]
        self.assertEqual(endpoint(), "https://huggingface.co")
        self.assertEqual(endpoint(HF_ENDPOINT=""), "https://huggingface.co")
        self.assertEqual(endpoint(HF_ENDPOINT="http://127.0.0.1:4242/"), "http://127.0.0.1:4242")

    def test_shard_urls_follow_the_endpoint(self):
        ds = object.__new__(self.client.StreamingShardDataset); ds.repo_id = "org/data"; ds.ci = 3; ds._fmt = "chunk_{:04d}.bin"
        with mock.patch.object(self.client, "HF_ENDPOINT", "http://127.0.0.1:4242"):
            self.assertEqual(ds._url(), "http://127.0.0.1:4242/datasets/org/data/resolve/main/chunks/chunk_0003.bin")
        with mock.patch.object(self.client, "HF_ENDPOINT", "https://huggingface.co"):
            self.assertEqual(ds._url(), "https://huggingface.co/datasets/org/data/resolve/main/chunks/chunk_0003.bin")


if __name__ == "__main__":
    unittest.main()
