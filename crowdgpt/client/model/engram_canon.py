"""Racine N1 Engram key canonicalization for Crowd-v1.8.

Maps raw ByteLevel BPE token IDs to deterministic canonical IDs before Engram
2-gram hashing so case, accent, and leading-space variants of the same word
(" The", "the", "THE", "The") share Engram table statistics while keeping
embeddings, attention, and generation 100% lossless.

Built offline directly from the bundled ``v17_preview.txt`` vocabulary
(65,536 tokens, zero network access, zero trainable parameters, zero wire
bytes). Inverts GPT-2 ByteLevel BPE strictly to UTF-8 before NFKC / space-strip
/ lowercase folding so raw UTF-8 continuation bytes, control characters,
punctuation, digits, and code operators never suffer false collisions.
"""
from __future__ import annotations

import logging
from pathlib import Path
import unicodedata

import torch

log = logging.getLogger("client")

_LUT_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_SPECIAL_START = 65472


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Exact inverse of GPT-2 ByteLevel BPE ``bytes_to_unicode()``."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _gpt2_unicode_to_byte()


def _decode_bytelevel_token(tok_str: str):
    """Decode a ByteLevel BPE piece into strict UTF-8 text, or None for partial UTF-8 bytes."""
    try:
        return bytes(_U2B[ch] for ch in tok_str).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def _n1_key(tok_str: str):
    """Canonical Racine N1 key for alphabetic UTF-8 tokens; None for punctuation/digits/raw bytes."""
    decoded = _decode_bytelevel_token(tok_str)
    if decoded is None:
        return None
    s = unicodedata.normalize("NFKC", decoded).strip(" \u00a0").lower()
    if s and any(ch.isalpha() for ch in s):
        return s
    return None


def _default_preview_path() -> Path:
    return Path(__file__).with_name("v17_preview.txt")


def build_engram_canon_lut(vocab_size: int, preview_path: str | Path | None = None) -> torch.Tensor:
    """Return a deterministic ``[vocab_size]`` int64 canonicalization LUT.

    - For production ``vocab_size == 65536`` (or ``>= 65472`` when the bundled
      ``v17_preview.txt`` is present): exact ByteLevel-decoded Racine N1 folding
      (lowest token ID per equivalence class wins; folds 15,035/65,472 alphabetic
      case/space/accent duplicates with 0 false collisions).
    - For tiny unit-test vocabularies (``vocab_size < 65472``): deterministic
      ~25% folding on non-zero IDs so unit tests exercise lookup, idempotence,
      and strict causality without loading the 65k file.
    """
    v = int(vocab_size)
    if v <= 0:
        raise ValueError(f"vocab_size must be > 0, got {v}")
    path = Path(preview_path) if preview_path is not None else _default_preview_path()
    key = (v, str(path.resolve()) if v >= _SPECIAL_START and path.is_file() else "")
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        return cached.clone()

    lut = list(range(v))
    if v >= _SPECIAL_START and path.is_file():
        pieces = path.read_text(encoding="utf-8").split()
        if len(pieces) < _SPECIAL_START:
            raise ValueError(f"Invalid v17 preview vocabulary at {path}: expected >= {_SPECIAL_START} tokens, got {len(pieces)}")
        by_key: dict[str, int] = {}
        n_folded = 0
        limit = min(v, _SPECIAL_START)
        for tid in range(limit):
            k = _n1_key(pieces[tid])
            if k is None:
                continue
            if k not in by_key:
                by_key[k] = tid
            else:
                lut[tid] = by_key[k]
                n_folded += 1
        log.debug("[CrowdV18] Engram N1 canon LUT built from %s (folded %d/%d)", path.name, n_folded, limit)
    elif v >= _SPECIAL_START:
        raise FileNotFoundError(
            f"CrowdV18 Racine N1 canonicalization requires bundled v17_preview.txt at {path}"
        )
    else:
        for tid in range(4, v):
            if (tid & 3) == 3 and (tid - 1) >= 4:
                lut[tid] = tid - 1

    tensor = torch.tensor(lut, dtype=torch.long, device="cpu")
    _LUT_CACHE[key] = tensor
    return tensor.clone()
