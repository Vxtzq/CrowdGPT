"""Reproduce the offline Crowd-v1.7 preview table from the released tokenizer.

    python scripts/build_preview_vocab.py path/to/tokenizer.json

Source (Apache-2.0): https://huggingface.co/CrowdGPT/Crowd-v1.7/blob/main/tokenizer.json
Only the ByteLevel vocabulary in token ID order is included. Encoding, merges
and normalisation are unnecessary for displaying predictions.
"""

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "2792c3d10ffa60dac62434643680816f16c758be42615eb28a5122d776cf2ed5"
OUTPUT = Path(__file__).resolve().parents[1] / "crowdgpt/client/model/v17_preview.txt"


def build(source):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("This is not the released Crowd-v1.7 tokenizer.json")
    spec = json.loads(source)
    if spec["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected ByteLevel vocabulary")
    by_id = {i: piece for piece, i in spec["model"]["vocab"].items()}
    for token in spec["added_tokens"]:
        if not token["special"] or token["id"] < 65472:
            raise ValueError("Unexpected special token layout")
        by_id[token["id"]] = token["content"]
    pieces = [by_id[i] for i in range(65536)]
    # ByteLevel escapes all whitespace, so a space is an unambiguous separator.
    text = "".join(" ".join(pieces[i : i + 64]) + "\n" for i in range(0, len(pieces), 64))
    if text.split() != pieces:
        raise ValueError("Unexpected whitespace in vocabulary")
    return text.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    OUTPUT.write_bytes(build(parser.parse_args().tokenizer.read_bytes()))
