"""An async upload receipt is not a verification decision."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from support.stub_client import client


class PeerReceiptTest(unittest.TestCase):
    def submit(self, response, mode):
        reply = Mock(status_code=200)
        reply.json.return_value = response
        events = []
        meta = {"taskId": "test", "asyncPeer": {"mode": mode}}
        with tempfile.TemporaryDirectory() as work, patch.object(
            client.upload.chunked_upload, "chunked_submit_delta", return_value=reply
        ), patch.object(client.config, "MAX_DIRECT_UPLOAD_BYTES", 0):
            path = Path(work) / "upload.gz"
            path.write_bytes(b"fixture")
            self.assertTrue(client.upload._upload_delta_file(
                "http://localhost", {}, str(path), path.stat().st_size, meta,
                lambda k, v: events.append((k, v)), threading.Event()))
            self.assertFalse(path.exists())
        self.assertIn(("task_end", {"taskId": "test", "result": "submitted", "detail": ""}), events)
        return " ".join(v for k, v in events if k == "log")

    def test_receipt_means_pending_and_duplicate_ack_does_not_confirm_credit(self):
        for response in ({"verification": "pending"}, {"duplicate": True, "reason": "already_submitted"}):
            with self.subTest(response=response):
                self.assertIn("Waiting for peer verification", self.submit(response, "apply"))
                self.assertIn("No model update or points", self.submit(response, "shadow"))
