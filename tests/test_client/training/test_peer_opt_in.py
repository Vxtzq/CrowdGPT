"""Check the real metadata request boundary without training or contacting a coordinator."""
import os
import threading
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from support.stub_client import client


class PeerRequestTests(unittest.TestCase):
    def request(self, token="test-token", *, saved=False, override="", use_hf=True,
                engram=True, codec="", engram_codec="q4", container="sk2", metadata=None):
        r = client.rounds
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, CROWDGPT_ASYNC_PEER=override,
                                           CROWDGPT_DELTA_CODEC=codec, CROWDGPT_ENGRAM_CODEC=engram_codec))
            def replace(obj, name, value=None):
                return stack.enter_context(patch.object(obj, name, return_value=value))

            replace(r.training_opts, "load", {"async_peer": saved})
            stack.enter_context(patch.object(r.config, "USE_HF_WEIGHTS", use_hf))
            stack.enter_context(patch.object(r.config, "ENGRAM_ACTIVE", engram))
            stack.enter_context(patch.object(r.delta_codec, "SPARSE_CONTAINER", container))
            replace(r.crowd_v17, "_detect_deltanet_kernel", "fla")
            replace(r.round_wait, "wait_for_round", {"current_round": 3})
            replace(r.heartbeat, "HeartbeatManager", Mock(close=Mock(return_value=None)))
            replace(r.hf_cache, "prune_hf_cache")
            replace(r.accel, "_clear_accel_cache")
            replace(r.heap, "_trim_heap")
            replace(r.heap, "_rss_gb", 0.1)
            fetch = replace(r.task_fetch, "fetch_task_metadata", metadata)
            release = replace(r.transport, "_release_task_on_coordinator")
            parse = replace(r.task_meta, "_parse_task_meta")
            args = ("http://localhost", token, threading.Event(), Mock())
            if metadata is None:
                r.run_single_round_wrapper(*args)
                release.assert_not_called()
            else:
                with self.assertRaises(r.errors.CohortAbort):
                    r.run_single_round_wrapper(*args)
                release.assert_called_once()
                self.assertEqual(release.call_args.args[2], metadata["taskId"])
            parse.assert_not_called()
            return fetch.call_args.args[1].get("X-Client-Async-Peer")

    def test_explicit_opt_in_and_compatible_transport_required(self):
        self.assertEqual(self.request(saved=True), "spk3-peer-v1")
        self.assertEqual(self.request(override="1"), "spk3-peer-v1")
        self.assertIsNone(self.request())
        for change in (dict(override="0"), dict(token=""), dict(use_hf=False), dict(engram=False),
                       dict(codec="dense"), dict(engram_codec="fp16"), dict(container="other")):
            with self.subTest(change=change):
                self.assertIsNone(self.request(saved=True, **change))

    def test_unexpected_peer_task_is_released_before_training(self):
        bad = {"taskId": "assigned", "asyncPeer": {"protocol": "spk3-peer-v1"}}
        self.assertIsNone(self.request(metadata=bad))
        self.assertEqual(self.request(saved=True, metadata=bad), "spk3-peer-v1")
