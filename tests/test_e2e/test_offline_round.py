"""The client run through complete rounds offline, against the fake coordinator.

Three parts, from the cheapest to the most complete:

  * the fake coordinator's HTTP behaviour (standard library only);
  * its check of an uploaded delta, on hand-built deltas (numpy);
  * real rounds: scripts/offline_round.py starts the unmodified client in a child process with a
    small seeded model on the CPU, and the fake coordinator checks what it uploads (torch).

Run:  python3 -m unittest discover -s tests -v
"""

import concurrent.futures
import gzip
import hashlib
import json
import os
import queue
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
from support import fake_coordinator  # noqa: E402
import offline_round  # noqa: E402  (standard library only until it runs a round)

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
TASK = {
    "taskId": "t1",
    "crossCheck": {
        "enabled": True,
        "targetSeed": 5,
        "targetLocalSteps": 8,
        "targetBatchSize": 2,
        "targetAccumSteps": 4,
        "targetDeltaCodec": "off",
    },
}


def _bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _delta(base=None, rows=(1, 3), **changes):
    """A dense delta file as the client writes it, for the task above."""
    meta = {
        "taskId": "t1",
        "loss": 3.0,
        "localSteps": 8,
        "isDelta": True,
        "weightFormat": "bf16",
        "hasEngram": bool(rows),
        "engramSparseCount": len(rows),
        "deltaCodec": "off",
        "optimizerSteps": 2,
        "accum": 4,
        "crossCheckUsed": True,
        "actualSeed": 5,
        "actualSteps": 8,
        "actualBatchSize": 2,
        "lastLoss": 2.5,
        "lossStd": 0.5,
        "lossSamples": 8,
    }
    meta.update(changes)
    header = json.dumps(meta).encode()
    base = np.linspace(-1, 1, MODEL_SIZE) if base is None else base
    tail = np.asarray(rows, dtype=np.uint32).tobytes() + _bf16(np.ones(len(rows) * DIM)).tobytes()
    return gzip.compress(struct.pack("<I", len(header)) + header + _bf16(base).tobytes() + tail)


def _request(url, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.blob = Path(self.tmp.name) / "blob.bin"
        self.blob.write_bytes(bytes(range(200)))

    def _start(self, scenario="ok"):
        c = fake_coordinator.FakeCoordinator(
            TASK, {"/files/blob.bin": self.blob}, (MODEL_SIZE, ENGRAM_ROWS, DIM), scenario=scenario
        )
        c.start()
        self.addCleanup(c.stop)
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
        with self.assertRaises(ValueError):
            fake_coordinator.FakeCoordinator(TASK, {}, (1, 1, 1), scenario="nope")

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
        for path in ("/fl/round_status", "/fl/task?x=1", "/fl/round_status"):
            _request(c.url + path)
        self.assertEqual(c.paths(), ["GET /fl/round_status", "GET /fl/task"])
        self.assertEqual(len(c.requests), 3)

    def test_chunk_with_a_wrong_hash_is_refused(self):
        c = self._start()
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps({"chunks": 1}).encode())[2])[
            "uploadId"
        ]
        status, _h, _b = _request(
            f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index=0", "POST", b"abc", {"X-Chunk-Sha256": "0" * 64}
        )
        self.assertEqual(status, 400)

    def test_finalize_refuses_a_missing_chunk(self):
        c = self._start()
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps({"chunks": 2}).encode())[2])[
            "uploadId"
        ]
        _request(
            f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index=0",
            "POST",
            b"abc",
            {"X-Chunk-Sha256": hashlib.sha256(b"abc").hexdigest()},
        )
        self.assertEqual(
            _request(c.url + "/fl/submit/finalize", "POST", json.dumps({"uploadId": upload_id}).encode())[0], 400
        )

    @unittest.skipIf(np is None, "needs numpy")
    def test_chunked_upload_is_assembled_and_checked(self):
        c = self._start()
        raw = _delta()
        parts = [raw[:50], raw[50:]]
        plain = gzip.decompress(raw)
        header = json.loads(plain[4 : 4 + struct.unpack("<I", plain[:4])[0]])
        init = {
            **header,
            "totalBytes": len(raw),
            "chunkSize": 50,
            "chunks": 2,
            "checksum": hashlib.sha256(raw).hexdigest(),
        }
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps(init).encode())[2])["uploadId"]
        for i, part in enumerate(parts):
            status = _request(
                f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index={i}",
                "POST",
                part,
                {"X-Chunk-Sha256": hashlib.sha256(part).hexdigest()},
            )[0]
            self.assertEqual(status, 200)
        status, _h, body = _request(c.url + "/fl/submit/finalize", "POST", json.dumps({"uploadId": upload_id}).encode())
        self.assertEqual((status, json.loads(body)["accepted"]), (200, True))
        self.assertEqual((c.submissions[0]["via"], c.submissions[0]["problems"]), ("chunked (2 chunks)", []))

    def _chunked_upload(self, c, task_id="t1"):
        """init + the one chunk of a small upload; returns (uploadId, the finalize request's fields)."""
        raw = _delta()
        header = json.loads(gzip.decompress(raw)[4 : 4 + struct.unpack("<I", gzip.decompress(raw)[:4])[0]])
        init = {
            **header,
            "totalBytes": len(raw),
            "chunkSize": len(raw),
            "chunks": 1,
            "checksum": hashlib.sha256(raw).hexdigest(),
        }
        upload_id = json.loads(_request(c.url + "/fl/submit/init", "POST", json.dumps(init).encode())[2])["uploadId"]
        status = _request(
            f"{c.url}/fl/submit/chunk?uploadId={upload_id}&index=0",
            "POST",
            raw,
            {"X-Chunk-Sha256": hashlib.sha256(raw).hexdigest()},
        )[0]
        self.assertEqual(status, 200)
        return upload_id

    def _finalize(self, c, **fields):
        return _request(c.url + "/fl/submit/finalize", "POST", json.dumps(fields).encode())

    @unittest.skipIf(np is None, "needs numpy")
    def test_async_finalize_is_answered_202_and_the_result_comes_from_the_status_poll(self):
        c = self._start()
        upload_id = self._chunked_upload(c)
        status, _h, body = self._finalize(c, uploadId=upload_id, taskId="t1", **{"async": True})
        self.assertEqual(status, 202)
        poll = f"{c.url}/fl/submit/status?uploadId={upload_id}&taskId=t1"
        self.assertEqual(_request(poll)[0], 202)  # still finalizing
        self.assertFalse(c.submissions[0]["collected"])
        status, _h, body = _request(poll)
        self.assertEqual((status, json.loads(body)["accepted"]), (200, True))
        self.assertEqual(_request(poll)[0], 200)  # the result stays available
        sub = c.submissions[0]
        self.assertEqual(
            (len(c.submissions), sub["finalize"], sub["collected"], sub["problems"], c.problems),
            (1, "async", True, [], []),
        )

    @unittest.skipIf(np is None, "needs numpy")
    def test_finalize_without_async_is_answered_at_once(self):
        c = self._start()
        upload_id = self._chunked_upload(c)
        status, _h, body = self._finalize(c, uploadId=upload_id)
        self.assertEqual((status, json.loads(body)["accepted"]), (200, True))
        self.assertEqual(c.submissions[0]["finalize"], "sync")
        self.assertNotIn("GET /fl/submit/status", c.paths())

    @unittest.skipIf(np is None, "needs numpy")
    def test_sync_finalize_scenario_ignores_the_async_flag(self):
        c = self._start("sync-finalize")
        upload_id = self._chunked_upload(c)
        status, _h, body = self._finalize(c, uploadId=upload_id, taskId="t1", **{"async": True})
        self.assertEqual((status, json.loads(body)["accepted"]), (200, True))
        self.assertEqual(c.submissions[0]["finalize"], "sync")

    @unittest.skipIf(np is None, "needs numpy")
    def test_async_finalize_and_status_check_the_task_and_the_upload(self):
        c = self._start()
        upload_id = self._chunked_upload(c)
        self.assertEqual(self._finalize(c, uploadId=upload_id, taskId="other", **{"async": True})[0], 202)
        self.assertEqual(c.problems, ["async finalize names taskId 'other', the task is 't1'"])
        self.assertEqual(_request(f"{c.url}/fl/submit/status?uploadId={upload_id}&taskId=other")[0], 409)
        self.assertEqual(_request(f"{c.url}/fl/submit/status?uploadId={upload_id}")[0], 409)
        self.assertEqual(_request(f"{c.url}/fl/submit/status?uploadId=nope&taskId=t1")[0], 404)
        self.assertEqual(len(c.problems), 3)
        c2 = self._start()
        self.assertEqual(self._finalize(c2, uploadId=self._chunked_upload(c2), **{"async": True})[0], 202)
        self.assertEqual(c2.problems, ["async finalize names taskId None, the task is 't1'"])

    @unittest.skipIf(np is None, "needs numpy")
    def test_direct_upload_503_once(self):
        c = self._start("submit-503")
        self.assertEqual(_request(c.url + "/fl/submit", "POST", _delta(), {"Content-Encoding": "gzip"})[0], 503)
        self.assertEqual(_request(c.url + "/fl/submit", "POST", _delta(), {"Content-Encoding": "gzip"})[0], 200)
        self.assertEqual([s["problems"] for s in c.submissions], [[]])


class ChildEnvironment(unittest.TestCase):
    def test_loopback_never_goes_through_a_proxy(self):
        env = offline_round._child_env({"HTTPS_PROXY": "http://127.0.0.1:9", "ALL_PROXY": "socks5://127.0.0.1:9"})
        self.assertEqual((env["NO_PROXY"], env["no_proxy"]), ("127.0.0.1,localhost",) * 2)
        self.assertEqual(env["HTTPS_PROXY"], "http://127.0.0.1:9")  # left alone: only the bypass is added

    def test_an_existing_no_proxy_is_extended_not_replaced(self):
        for key in ("NO_PROXY", "no_proxy"):
            with self.subTest(key):
                env = offline_round._child_env({key: "intranet.example, localhost"})
                self.assertEqual((env["NO_PROXY"], env["no_proxy"]), ("intranet.example,localhost,127.0.0.1",) * 2)

    def test_crowdgpt_settings_are_dropped_and_extras_added(self):
        env = offline_round._child_env({"CROWDGPT_ENGRAM": "0", "PATH": "/bin"}, {"HTTPS_PROXY": "http://127.0.0.1:9"})
        self.assertEqual(
            (env.get("CROWDGPT_ENGRAM"), env["PATH"], env["HTTPS_PROXY"]), (None, "/bin", "http://127.0.0.1:9")
        )

    def test_requests_skips_the_proxy_for_loopback_with_it(self):
        try:
            import requests
        except ImportError:
            self.skipTest("needs requests")
        env = offline_round._child_env({"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"})
        from unittest import mock

        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(requests.utils.get_environ_proxies("http://127.0.0.1:5000/fl/task"), {})
        with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9"}, clear=True):
            self.assertTrue(requests.utils.get_environ_proxies("http://127.0.0.1:5000/fl/task"))  # without it, it would


@unittest.skipIf(np is None, "needs numpy")
class DeltaCheck(unittest.TestCase):
    def _problems(self, raw):
        return fake_coordinator.check_delta(raw, TASK, MODEL_SIZE, ENGRAM_ROWS, DIM)[1]

    def test_a_correct_delta_passes(self):
        report, problems = fake_coordinator.check_delta(_delta(), TASK, MODEL_SIZE, ENGRAM_ROWS, DIM)
        self.assertEqual(problems, [])
        self.assertEqual(
            (report["base"]["entries"], report["engram_rows"], report["meta"]["taskId"]), (MODEL_SIZE, 2, "t1")
        )

    def test_header_fields_must_match_the_task(self):
        for field, value in (
            ("taskId", "other"),
            ("actualSeed", 6),
            ("actualSteps", 7),
            ("actualBatchSize", 4),
            ("accum", 8),
            ("optimizerSteps", 1),
            ("crossCheckUsed", False),
        ):
            with self.subTest(field):
                self.assertTrue(any(f"header {field} " in p for p in self._problems(_delta(**{field: value}))))

    def test_non_finite_loss_is_reported(self):
        self.assertTrue(any("header loss" in p for p in self._problems(_delta(loss=float("nan")))))

    def test_non_finite_and_empty_deltas_are_reported(self):
        bad = np.linspace(-1, 1, MODEL_SIZE)
        bad[3] = np.inf
        self.assertIn("the base delta holds NaN or Inf", self._problems(_delta(base=bad)))
        self.assertIn(
            "the base delta is all zeros: training changed nothing", self._problems(_delta(base=np.zeros(MODEL_SIZE)))
        )

    def test_wrong_sizes_are_reported(self):
        self.assertTrue(any("engram tail is" in p for p in self._problems(_delta(base=np.ones(MODEL_SIZE + 1)))))
        self.assertTrue(any("engram tail is" in p for p in self._problems(_delta(engramSparseCount=3))))

    def test_engram_rows_must_exist_and_be_distinct(self):
        self.assertIn("engram tail names a row outside the table", self._problems(_delta(rows=(1, ENGRAM_ROWS))))
        self.assertIn("engram tail repeats a row", self._problems(_delta(rows=(2, 2))))

    def test_garbage_is_reported_not_raised(self):
        self.assertTrue(self._problems(b"not gzip")[0].startswith("not a gzip file"))
        self.assertTrue(
            self._problems(gzip.compress(struct.pack("<I", 5) + b"{oops"))[0].startswith("unreadable header")
        )


@unittest.skipUnless(_TORCH, "needs a working torch, numpy and safetensors")
class OfflineRounds(unittest.TestCase):
    """Real rounds with the small model. The four runs are independent processes, started together."""

    @classmethod
    def setUpClass(cls):
        import offline_round

        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.profile_log = Path(cls.tmp.name) / "profile.jsonl"
        # The normal round runs with a proxy in its environment that nothing listens on: it only completes if the
        # launcher keeps 127.0.0.1 off the proxy.
        proxy = {
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        runs = {
            "ok": {"environ": proxy},
            "bad-chunk": {"scenario": "bad-chunk", "client_args": ["--profile-log", str(cls.profile_log)]},
            "sync-finalize": {"scenario": "sync-finalize"},
            "refused": {"scenario": "refused"},
        }
        with concurrent.futures.ThreadPoolExecutor(len(runs)) as pool:
            futures = {
                name: pool.submit(offline_round.run, out=lambda *_: None, show_client=False, **kw)
                for name, kw in runs.items()
            }
            cls.results = {name: f.result() for name, f in futures.items()}

    def _passed(self, name):
        result = self.results[name]
        self.assertTrue(result["ok"], "\n".join(result["failures"] + result.get("client_log", [])[-40:]))
        return result

    def test_a_normal_round_goes_through_every_exchange(self):
        result = self._passed("ok")
        want = [
            "GET /fl/round_status",
            "GET /fl/task",
            "HEAD /Vxtzq/Crowd-v1.6/resolve/offline/model_bf16.safetensors",
            "GET /Vxtzq/Crowd-v1.6/resolve/offline/model_bf16.safetensors",
            "GET /Vxtzq/Crowd-v1.6/resolve/offline/engram_bf16.safetensors",
            "HEAD /datasets/offline/shard/resolve/main/chunks/chunk_0000.bin",
            "GET /datasets/offline/shard/resolve/main/chunks/chunk_0000.bin",
            "POST /fl/submit",
        ]
        seen = [r for r in result["requests"] if r in want]
        self.assertEqual(seen, want)

    def test_the_delta_reports_the_task_it_trained(self):
        sub = self._passed("ok")["submission"]
        meta = sub["meta"]
        self.assertEqual((sub["via"], sub["base"]["container"]), ("direct", "SPK2"))
        self.assertEqual(
            (meta["actualSeed"], meta["actualSteps"], meta["actualBatchSize"], meta["accum"], meta["optimizerSteps"]),
            (1234, 16, 2, 4, 4),
        )
        self.assertEqual(meta["tokensProcessed"], 16 * 2 * 64)
        self.assertGreater(sub["base"]["entries"], 0)
        self.assertGreater(sub["engram_rows"], 0)

    def test_a_lost_chunk_is_sent_again(self):
        result = self._passed("bad-chunk")
        self.assertTrue(result["submission"]["via"].startswith("chunked"))
        self.assertIn("POST /fl/submit/finalize", result["requests"])
        self.assertNotIn("POST /fl/submit", result["requests"])

    def test_the_async_finalize_is_polled_until_its_result(self):
        result = self._passed("bad-chunk")
        self.assertEqual(result["submission"]["finalize"], "async")
        self.assertIn("GET /fl/submit/status", result["requests"])

    def test_a_coordinator_that_finalizes_at_once_is_accepted(self):
        result = self._passed("sync-finalize")
        self.assertEqual(
            (result["submission"]["finalize"], result["submission"]["via"].startswith("chunked")), ("sync", True)
        )
        self.assertNotIn("GET /fl/submit/status", result["requests"])

    def test_a_proxy_in_the_environment_does_not_carry_the_round(self):
        self.assertEqual(self._passed("ok")["submission"]["via"], "direct")

    def test_runs_of_the_same_task_give_the_same_delta(self):
        hashes = {
            name: self._passed(name)["submission"]["payload_sha256"] for name in ("ok", "bad-chunk", "sync-finalize")
        }
        self.assertEqual(len(set(hashes.values())), 1, hashes)

    def test_a_profiled_round_logs_its_sections_and_memory(self):
        result = self._passed("bad-chunk")
        rows = [json.loads(line) for line in self.profile_log.read_text().splitlines()]
        summary = rows[-1]
        self.assertEqual(summary["kind"], "summary")
        self.assertEqual(summary["sections"]["step"]["calls"], 16)
        self.assertEqual(summary["sections"]["forward.block.device"]["calls"], 16 * 2)
        self.assertEqual(summary["sections"]["optimizer"]["calls"], 4)
        for name in ("data", "step.forward", "step.backward", "forward.embed", "forward.loss", "build", "encode"):
            self.assertIn(name, summary["sections"])
        self.assertEqual((summary["facts"]["blocks"], summary["facts"]["precision"]), (2, "fp32"))
        self.assertTrue(any(r["kind"] == "mem" and r.get("rss") for r in rows))
        self.assertTrue(any("[PROFILE]" in line for line in result["client_log"]))

    def test_a_refused_client_trains_and_uploads_nothing(self):
        result = self._passed("refused")
        self.assertEqual(result["client_exit"], 7)
        self.assertNotIn("submission", result)
        self.assertFalse([r for r in result["requests"] if "resolve" in r or r.startswith("POST")])

    def test_the_run_leaves_nothing_behind(self):
        for result in self.results.values():
            self.assertFalse(Path(result["folder"]).exists())


@unittest.skipUnless(hasattr(signal, "SIGHUP"), "SIGHUP is POSIX only")
class SignalHandlers(unittest.TestCase):
    def setUp(self):
        saved = {n: signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGHUP)}
        self.addCleanup(lambda: [signal.signal(n, h) for n, h in saved.items()])

    def test_an_ignored_hangup_stays_ignored_under_nohup(self):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        offline_round._end_on_signals()
        self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        self.assertTrue(callable(signal.getsignal(signal.SIGTERM)))

    def test_a_second_signal_cannot_interrupt_the_clean_up(self):
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        offline_round._end_on_signals()
        with self.assertRaises(SystemExit) as stop:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        self.assertEqual(stop.exception.code, 128 + signal.SIGTERM)
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
        self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)


@unittest.skipUnless(_TORCH and sys.platform.startswith("linux"), "needs a working torch, and /proc to find the client")
class StoppingTheLauncher(unittest.TestCase):
    """SIGTERM to the launcher, say a CI timeout, must not leave the client training in its folder."""

    def _client_pids(self, launcher_pid):
        """Processes started by the launcher that run the client (`offline_round.py _client ...`)."""
        found = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
                with open(f"/proc/{entry}/cmdline", "rb") as f:
                    cmd = f.read().split(b"\0")
            except (OSError, IndexError, ValueError):
                continue
            if ppid == launcher_pid and b"_client" in cmd:
                found.append(int(entry))
        return found

    @staticmethod
    def _alive(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def test_sigterm_stops_the_client_and_removes_the_folder(self):
        # 3000 steps: far longer than the test waits, so the client is still training when the signal arrives.
        proc = subprocess.Popen(
            [sys.executable, "-u", str(REPO / "scripts" / "offline_round.py"), "--steps", "3000", "--timeout", "600"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=REPO,
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        lines = queue.Queue()

        def pump():
            for line in proc.stdout:
                lines.put(line.rstrip("\n"))

        threading.Thread(target=pump, daemon=True).start()
        seen, folder, deadline = [], None, time.monotonic() + 240
        while time.monotonic() < deadline and not any("[train]" in line for line in seen):
            try:
                line = lines.get(timeout=1)
            except queue.Empty:
                self.assertIsNone(proc.poll(), "the launcher ended early:\n" + "\n".join(seen[-30:]))
                continue
            seen.append(line)
            if "Client copied to " in line:
                folder = Path(line.split("Client copied to ", 1)[1])
        self.assertTrue(
            any("[train]" in line for line in seen), "the client never started training:\n" + "\n".join(seen[-30:])
        )
        self.assertTrue(folder and folder.is_dir())
        clients = self._client_pids(proc.pid)
        self.assertTrue(clients, "found no client process")

        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=60)

        self.assertEqual(code, 128 + signal.SIGTERM)
        self.assertFalse([pid for pid in clients if self._alive(pid)], "the client is still running")
        self.assertFalse(folder.exists(), "the temporary folder was left behind")


if __name__ == "__main__":
    unittest.main()
