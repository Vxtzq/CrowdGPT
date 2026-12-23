"""Loading the tokenizer must never run Python code from a Hugging Face repo.

python -m unittest tests.test_client.model.test_tokenizer_remote_code -v
"""

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


class TokenizerRemoteCodeTest(unittest.TestCase):
    def test_the_loader_turns_repo_code_off(self):
        try:
            import client
        except ImportError as missing:
            self.skipTest(f"needs the client's packages: {missing}")
        calls = []

        class FakeTokenizer:
            @staticmethod
            def from_pretrained(repo, **kw):
                calls.append((repo, kw))
                return range(151669)

        fake = types.ModuleType("transformers")
        fake.AutoTokenizer = FakeTokenizer
        with (
            mock.patch.dict(sys.modules, {"transformers": fake}),
            mock.patch.object(client.tokenizer, "TOKENIZER", None),
        ):
            client.tokenizer._load_tokenizer_worker()
            self.assertIsNotNone(client.tokenizer.TOKENIZER)
        self.assertEqual(calls, [(client.config.TOKENIZER_REPO, {"trust_remote_code": False})])

    def test_no_client_file_turns_it_on(self):
        files = [ROOT / "client.py", *sorted((ROOT / "crowdgpt").rglob("*.py"))]
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            on = [
                node.value.lineno
                for node in ast.walk(tree)
                if isinstance(node, ast.keyword)
                and node.arg == "trust_remote_code"
                and not (isinstance(node.value, ast.Constant) and node.value.value is False)
            ]
            self.assertEqual(on, [], f"{name} lets a repo run its own code at lines {on}")


if __name__ == "__main__":
    unittest.main()
