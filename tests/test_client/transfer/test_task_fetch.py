"""Tests for inline /fl/task weight length checks in task_fetch."""
from __future__ import annotations

import json
import struct
import threading
import unittest
from unittest import mock

from support import stub_client as base

client = base.client

SERVER = "https://coord.example"


def _inline_payload(md: dict, weight_bytes: int) -> bytes:
    raw_md = json.dumps(md).encode("utf-8")
    return struct.pack("<I", len(raw_md)) + raw_md + (b"\x00" * weight_bytes)


class _StreamReply:
    def __init__(self, payload: bytes, content_length: int | None = None):
        self.status_code = 200
        self.headers = {} if content_length is None else {"content-length": str(content_length)}
        self._payload = payload
        self.closed = False

    def iter_content(self, chunk_size: int = 512 * 1024):
        for i in range(0, len(self._payload), chunk_size):
            yield self._payload[i:i + chunk_size]

    def close(self):
        self.closed = True


class _Events:
    def __init__(self):
        self.items = []

    def __call__(self, kind, data):
        self.items.append((kind, data))

    def logs(self):
        return [d for k, d in self.items if k == "log"]


class InlineWeightSizeTest(unittest.TestCase):
    def test_inline_weight_sizes_follow_metadata_and_engram_flag(self):
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True):
            # Crowd-v1.7 exceeds v1.6 EXPECTED_WEIGHT_BYTES.
            bbl, ebl, needed = client.task_fetch._inline_weight_sizes({
                "modelSize": 661_049_233,
                "engramParams": 349_999_616,
            })
            self.assertEqual(bbl, 661_049_233 * 2)
            self.assertEqual(ebl, 349_999_616 * 2)
            self.assertEqual(needed, (661_049_233 + 349_999_616) * 2)
            self.assertGreater(needed, client.config.EXPECTED_WEIGHT_BYTES)

            # Explicit zero engramParams must not fall back to EXPECTED_ENGRAM_SIZE.
            self.assertEqual(
                client.task_fetch._inline_weight_sizes({"modelSize": 1000, "engramParams": 0}),
                (2000, 0, 2000),
            )

            # Missing or boolean keys fall back to config defaults.
            self.assertEqual(
                client.task_fetch._inline_weight_sizes({}),
                (
                    client.config.EXPECTED_MODEL_BYTES,
                    client.config.EXPECTED_ENGRAM_BYTES,
                    client.config.EXPECTED_WEIGHT_BYTES,
                ),
            )
            self.assertEqual(
                client.task_fetch._inline_weight_sizes({"modelSize": True, "engramParams": False}),
                (
                    client.config.EXPECTED_MODEL_BYTES,
                    client.config.EXPECTED_ENGRAM_BYTES,
                    client.config.EXPECTED_WEIGHT_BYTES,
                ),
            )

        with mock.patch.object(client.config, "ENGRAM_ACTIVE", False):
            self.assertEqual(
                client.task_fetch._inline_weight_sizes({"modelSize": 1000, "engramParams": 500}),
                (2000, 1000, 2000),
            )

    def test_fetch_task_accepts_base_only_payload_when_engram_disabled(self):
        md = {"taskId": "t1", "modelSize": 64, "engramParams": 32}
        replies = [_StreamReply(_inline_payload(md, weight_bytes=128))]
        events = _Events()
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", False), \
             mock.patch.object(client.transport, "_get_with_failover", side_effect=replies) as get, \
             mock.patch.object(client.heartbeat, "_sleep_unless_stopped", return_value=False) as sleep:
            got_md, got_wb = client.task_fetch.fetch_task(SERVER, {}, "bf16", threading.Event(), events)
        self.assertEqual(got_md, md)
        self.assertEqual(len(got_wb), 128)
        self.assertEqual(get.call_count, 1)
        sleep.assert_not_called()
        progress_totals = [d["total"] for k, d in events.items if k == "overlay_progress"]
        self.assertTrue(progress_totals)
        self.assertTrue(all(t == client.config.EXPECTED_MODEL_BYTES for t in progress_totals))

    def test_fetch_task_accepts_explicit_zero_engram_params_with_engram_active(self):
        md = {"taskId": "t2", "modelSize": 64, "engramParams": 0}
        replies = [_StreamReply(_inline_payload(md, weight_bytes=128))]
        events = _Events()
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True), \
             mock.patch.object(client.transport, "_get_with_failover", side_effect=replies) as get, \
             mock.patch.object(client.heartbeat, "_sleep_unless_stopped", return_value=False) as sleep:
            got_md, got_wb = client.task_fetch.fetch_task(SERVER, {}, "bf16", threading.Event(), events)
        self.assertEqual(got_md, md)
        self.assertEqual(len(got_wb), 128)
        self.assertEqual(get.call_count, 1)
        sleep.assert_not_called()

    def test_fetch_task_retries_when_larger_model_payload_is_truncated(self):
        # Metadata asks for (120 + 80) * 2 = 400 bytes even when config defaults are smaller.
        md = {"taskId": "t-v17", "modelSize": 120, "engramParams": 80}
        replies = [
            _StreamReply(_inline_payload(md, weight_bytes=350)),
            _StreamReply(_inline_payload(md, weight_bytes=400)),
        ]
        events = _Events()
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True), \
             mock.patch.object(client.config, "EXPECTED_MODEL_SIZE", 100), \
             mock.patch.object(client.config, "EXPECTED_ENGRAM_SIZE", 50), \
             mock.patch.object(client.config, "EXPECTED_MODEL_BYTES", 200), \
             mock.patch.object(client.config, "EXPECTED_ENGRAM_BYTES", 100), \
             mock.patch.object(client.config, "EXPECTED_WEIGHT_BYTES", 300), \
             mock.patch.object(client.transport, "_get_with_failover", side_effect=replies) as get, \
             mock.patch.object(client.heartbeat, "_sleep_unless_stopped", return_value=False) as sleep:
            got_md, got_wb = client.task_fetch.fetch_task(SERVER, {}, "bf16", threading.Event(), events)
        self.assertEqual(got_md, md)
        self.assertEqual(len(got_wb), 400)
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once()
        self.assertEqual(sleep.call_args.args[1], 10)
        self.assertTrue(any("inline truncated at 350/400" in m for m in events.logs()), events.logs())

    def test_fetch_task_retries_when_base_only_payload_is_truncated(self):
        md = {"taskId": "t3", "modelSize": 64, "engramParams": 32}
        replies = [
            _StreamReply(_inline_payload(md, weight_bytes=100)),
            _StreamReply(_inline_payload(md, weight_bytes=128)),
        ]
        events = _Events()
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", False), \
             mock.patch.object(client.transport, "_get_with_failover", side_effect=replies) as get, \
             mock.patch.object(client.heartbeat, "_sleep_unless_stopped", return_value=False) as sleep:
            got_md, got_wb = client.task_fetch.fetch_task(SERVER, {}, "bf16", threading.Event(), events)
        self.assertEqual(got_md, md)
        self.assertEqual(len(got_wb), 128)
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once()
        self.assertEqual(sleep.call_args.args[1], 10)
        self.assertTrue(any("inline truncated at 100/128" in m for m in events.logs()), events.logs())

    def test_rounds_inline_decode_respects_zero_engram_params(self):
        class _FakeHB:
            def __init__(self, *args, **kwargs):
                self.tid = None
                self.rejected = None

            def start(self):
                pass

            def should_stop(self):
                return False

            def close(self):
                return None

        class _FakeTensor:
            def __init__(self, n):
                self._n = n

            def numel(self):
                return self._n

        for engram_params, weight_bytes, expected_slices in (
            (0, 128, [(0, 128)]),
            (32, 192, [(0, 128), (128, 64)]),
        ):
            with self.subTest(engram_params=engram_params):
                md = {"taskId": f"t-{engram_params}", "modelSize": 64, "engramParams": engram_params}
                decoded = []

                def fake_decode(buf, offset, nbytes):
                    decoded.append((offset, nbytes))
                    return _FakeTensor(nbytes // 2)

                with mock.patch.object(client.config, "ENGRAM_ACTIVE", True), \
                     mock.patch.object(client.config, "USE_HF_WEIGHTS", False), \
                     mock.patch.object(client.device_state, "train_backend", "CPU"), \
                     mock.patch.object(client.round_wait, "wait_for_round", return_value={"current_round": 1}), \
                     mock.patch.object(client.heartbeat, "HeartbeatManager", _FakeHB), \
                     mock.patch.object(client.task_fetch, "fetch_task_metadata", return_value=md), \
                     mock.patch.object(client.task_fetch, "fetch_task", return_value=(md, memoryview(bytes(weight_bytes)))), \
                     mock.patch.object(client.dense_delta, "_bf16_from_bytes", side_effect=fake_decode), \
                     mock.patch.object(client.round_autocast, "resolve", return_value=(False, None, True)), \
                     mock.patch.object(client.dataset, "StreamingShardDataset"), \
                     mock.patch.object(client.batch_sizing, "recommend_batch_size", return_value=1), \
                     mock.patch.object(client.offload_plan, "decide", return_value=False), \
                     mock.patch.object(client.model_build, "build_with_oom_retry", return_value=(None, 1)):
                    client.rounds.run_single_round_wrapper(SERVER, "tok", threading.Event(), _Events())
                self.assertEqual(decoded, expected_slices)

    def test_rounds_hf_weights_respect_zero_engram_params(self):
        class _FakeHB:
            def __init__(self, *args, **kwargs):
                self.tid = None
                self.rejected = None

            def start(self):
                pass

            def should_stop(self):
                return False

            def close(self):
                return None

        class _FakeTensor:
            def __init__(self, n):
                self._n = n

            def numel(self):
                return self._n

        # Explicit engramParams=0: HF (iw, None) is complete, no coordinator fallback.
        md_zero = {
            "taskId": "t-hf-zero",
            "modelSize": 64,
            "engramParams": 0,
            "weights": {"source": "huggingface"},
        }
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True), \
             mock.patch.object(client.config, "USE_HF_WEIGHTS", True), \
             mock.patch.object(client.device_state, "train_backend", "CPU"), \
             mock.patch.object(client.round_wait, "wait_for_round", return_value={"current_round": 1}), \
             mock.patch.object(client.heartbeat, "HeartbeatManager", _FakeHB), \
             mock.patch.object(client.task_fetch, "fetch_task_metadata", return_value=md_zero), \
             mock.patch.object(client.weights, "fetch_weights_from_hf", return_value=(_FakeTensor(64), None)) as hf_fetch, \
             mock.patch.object(client.hf_cache, "prune_hf_cache") as prune, \
             mock.patch.object(client.task_fetch, "fetch_task") as inline_fetch, \
             mock.patch.object(client.round_autocast, "resolve", return_value=(False, None, True)) as resolve, \
             mock.patch.object(client.dataset, "StreamingShardDataset"), \
             mock.patch.object(client.batch_sizing, "recommend_batch_size", return_value=1), \
             mock.patch.object(client.offload_plan, "decide", return_value=False), \
             mock.patch.object(client.model_build, "build_with_oom_retry", return_value=(None, 1)):
            client.rounds.run_single_round_wrapper(SERVER, "tok", threading.Event(), _Events())
        hf_fetch.assert_called_once()
        self.assertTrue(any("log_fn" in c.kwargs for c in prune.call_args_list), prune.call_args_list)
        inline_fetch.assert_not_called()
        resolve.assert_called_once()

        # Non-zero engramParams with missing HF engram still falls back to coordinator.
        md_engram = {
            "taskId": "t-hf-engram",
            "modelSize": 64,
            "engramParams": 32,
            "weights": {"source": "huggingface"},
        }
        events = _Events()
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True), \
             mock.patch.object(client.config, "USE_HF_WEIGHTS", True), \
             mock.patch.object(client.device_state, "train_backend", "CPU"), \
             mock.patch.object(client.round_wait, "wait_for_round", return_value={"current_round": 1}), \
             mock.patch.object(client.heartbeat, "HeartbeatManager", _FakeHB), \
             mock.patch.object(client.task_fetch, "fetch_task_metadata", return_value=md_engram), \
             mock.patch.object(client.weights, "fetch_weights_from_hf", return_value=(_FakeTensor(64), None)) as hf_fetch, \
             mock.patch.object(client.hf_cache, "prune_hf_cache") as prune, \
             mock.patch.object(client.task_fetch, "fetch_task", return_value=(None, None)) as inline_fetch:
            client.rounds.run_single_round_wrapper(SERVER, "tok", threading.Event(), events)
        hf_fetch.assert_called_once()
        self.assertFalse(any("log_fn" in c.kwargs for c in prune.call_args_list), prune.call_args_list)
        inline_fetch.assert_called_once()
        self.assertTrue(any("Incomplete Hugging Face weights" in m for m in events.logs()), events.logs())



class _StatusReply(_StreamReply):
    def __init__(self, status):
        super().__init__(b"")
        self.status_code = status

    def json(self):
        return {"detail": "no task for this client"}


class FetchTaskRefusalTest(unittest.TestCase):
    def test_a_lasting_4xx_gives_up_after_three_tries(self):
        events = _Events()
        with mock.patch.object(client.transport, "_get_with_failover", side_effect=[_StatusReply(404)] * 10) as get, \
             mock.patch.object(client.heartbeat, "_sleep_unless_stopped", return_value=False):
            got = client.task_fetch.fetch_task(SERVER, {}, "bf16", threading.Event(), events)
        self.assertEqual(got, (None, None))
        self.assertEqual(get.call_count, 3)
        self.assertTrue(any("attempt 3/3" in m for m in events.logs()), events.logs())

    def test_a_5xx_or_429_does_not_count_as_a_refusal(self):
        md = {"taskId": "t9", "modelSize": 64, "engramParams": 0}
        replies = [_StatusReply(404), _StatusReply(404), _StatusReply(429), _StatusReply(502),
                   _StreamReply(_inline_payload(md, weight_bytes=128))]
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", False), \
             mock.patch.object(client.transport, "_get_with_failover", side_effect=replies), \
             mock.patch.object(client.heartbeat, "_sleep_unless_stopped", return_value=False):
            got_md, got_wb = client.task_fetch.fetch_task(SERVER, {}, "bf16", threading.Event(), _Events())
        self.assertEqual(got_md, md)
        self.assertEqual(len(got_wb), 128)


class FetchWithRetryTest(unittest.TestCase):
    """transport._fetch_with_retry, used for the dataset Range reads."""

    def _run(self, statuses):
        class HTTPError(Exception):
            def __init__(self, response):
                super().__init__(f"{response.status_code} error")
                self.response = response

        exc = mock.Mock(HTTPError=HTTPError, ConnectionError=type("CE", (Exception,), {}),
                        Timeout=type("TO", (Exception,), {}))
        replies = []
        for st in statuses:
            r = mock.Mock(status_code=st)
            if st >= 400:
                r.raise_for_status.side_effect = HTTPError(r)
            replies.append(r)
        fake_requests = mock.Mock(exceptions=exc)
        fake_requests.get.side_effect = replies
        with mock.patch.object(client.transport, "requests", fake_requests), \
             mock.patch.object(client.transport, "time", mock.Mock()) as fake_time:
            sleep = fake_time.sleep
            try:
                return client.transport._fetch_with_retry("https://huggingface.co/x"), fake_requests.get.call_count, sleep
            except HTTPError as e:
                return e, fake_requests.get.call_count, sleep

    def test_a_5xx_is_retried(self):
        got, calls, _ = self._run([503, 502, 200])
        self.assertEqual(got.status_code, 200)
        self.assertEqual(calls, 3)

    def test_a_429_is_retried(self):
        got, calls, _ = self._run([429, 200])
        self.assertEqual(got.status_code, 200)
        self.assertEqual(calls, 2)

    def test_a_404_is_not_retried(self):
        got, calls, sleep = self._run([404, 200])
        self.assertEqual(got.response.status_code, 404)
        self.assertEqual(calls, 1)
        sleep.assert_not_called()

    def test_a_lasting_5xx_raises_after_the_last_try(self):
        got, calls, _ = self._run([500] * 5)
        self.assertEqual(got.response.status_code, 500)
        self.assertEqual(calls, 5)


if __name__ == "__main__":
    unittest.main()
