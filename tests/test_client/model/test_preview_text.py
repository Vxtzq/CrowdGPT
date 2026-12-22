"""Regression tests for the actual Crowd-v1.7 preview IDs, entirely offline."""
import hashlib
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client

tokenizer = client.tokenizer


class PreviewTextTests(unittest.TestCase):
    def setUp(self):
        state = mock.patch.multiple(tokenizer, TOKENIZER_V17=None, TOKENIZER=mock.Mock(),
                                    PREVIEW_ENABLED=True, _tokenizer_v17_started=False)
        state.start()
        self.addCleanup(state.stop)

    def test_offline_preview_from_first_step_and_visible_whitespace(self):
        with mock.patch.object(tokenizer.threading, "Thread") as thread:
            tokenizer.start_v17_tokenizer_loader()
            decoder = tokenizer.TOKENIZER_V17
            tokenizer.start_v17_tokenizer_loader()
            self.assertIs(decoder, tokenizer.TOKENIZER_V17)
            thread.assert_not_called()
        self.assertEqual(len(decoder), 65536)
        ids = [45015, 29293, 50363, 198, 424, 3192, 325, 20, 424, 298]
        card = tokenizer.preview_text(ids, 220, 279, "v1.7")
        self.assertEqual(card, {"context": "Quote Quick Reply **post g5** of",
                                "target": "␠", "pred": "the", "join_left": False})
        ids = [17, 15, 16, 17, 11, 220, 15, 22, 25, 18]
        card = tokenizer.preview_text(ids, 17, 13, "v1.7")
        self.assertEqual(card, {"context": "2012, 07:3", "target": "2",
                                "pred": ".", "join_left": True})
        self.assertEqual(tokenizer.decode_one(198, "v1.7"), "↵")
        self.assertEqual(tokenizer.decode_one(197, "v1.7"), "⇥")
        self.assertEqual(tokenizer.decode_one(65473, "v1.7"), "<|endoftext|>")
        tokenizer.TOKENIZER.decode.assert_not_called()

    def test_vocabulary_matches_release_and_decodes_split_utf8(self):
        path = Path(tokenizer.__file__).with_name("v17_preview.txt")
        self.assertEqual(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                         "bf170b9e33e5ed6d8d5c87b4da6f5cb960783fbfaa0b28530d4d40a732610ff0")
        decoder = tokenizer._V17PreviewDecoder()
        self.assertEqual(decoder.decode([36667, 44573, 450, 32985, 222]), "这是中文。😀")
        self.assertEqual(decoder.decode([20709, 10320, 30934, 1141, 17513, 0]), "Türkçe Öğreniyorum!")
        self.assertEqual(decoder.decode([3847, 2756, 43604, 197, 4278]), "def example():\n\tpass")
        self.assertEqual(decoder.decode([65472, 17, 65473, 65535]), "2")

    def test_disabled_preview_never_downloads_or_uses_a_cached_tokenizer(self):
        tokenizer.PREVIEW_ENABLED = False
        with mock.patch.object(tokenizer.threading, "Thread") as thread:
            tokenizer.start_v17_tokenizer_loader()
            self.assertIsNone(tokenizer.TOKENIZER_V17)
            thread.assert_not_called()
        tokenizer.TOKENIZER_V17 = mock.Mock()
        self.assertEqual(tokenizer.decode_one(279, "v1.7"), "#279")
        tokenizer.TOKENIZER_V17.decode.assert_not_called()

    def test_burn_preview_uses_v17_vocabulary(self):
        events = []
        parser = client.burn_backend._LineParser(lambda name, data: events.append(data), "v1.7")
        parser.handle('[preview] {"step": 1, "cards": [{"context_ids":[325,27227,18,12,1045,1462,40440,1316,198,198],'
                      '"target_id":198,"pred_id":220,"prob":0.08}]}')
        card = events[0]["cards"][0]
        self.assertEqual((card["context"], card["target"], card["pred"]), ("gtk3-engines-unico", "↵", "␠"))
        self.assertEqual((card["target_id"], card["pred_id"], card["match"], card["prob"]), (198, 220, False, 0.08))

    def test_failed_fallback_can_retry_next_task(self):
        with mock.patch.object(tokenizer, "_load_v17_tokenizer_worker") as worker:
            tokenizer._tokenizer_v17_started = True
            tokenizer._retry_v17_loader()
            worker.assert_called_once_with()
        self.assertFalse(tokenizer._tokenizer_v17_started)
        tokenizer.start_v17_tokenizer_loader()
        self.assertEqual(tokenizer.decode_one(279, "v1.7"), "the")
