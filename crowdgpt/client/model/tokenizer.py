"""Prediction previews. Crowd-v1.7 ships a decode-only ByteLevel vocabulary."""

import logging
import threading
from pathlib import Path

from crowdgpt.client.core import config

log = logging.getLogger("client")


TOKENIZER = None
_tokenizer_started = False
PREVIEW_EVERY = 10
TOKENIZER_V17 = None
_tokenizer_v17_started = False
_ACTIVE_PREVIEW_VERSION = "v1.6"
TOKENIZER_V17_REPO = "CrowdGPT/Crowd-v1.7"
PREVIEW_ENABLED = True


class _V17PreviewDecoder:
    """Decode the released 65k ID mapping without network access or ML libraries.

    Regenerate v17_preview.txt with scripts/build_preview_vocab.py. Tokens are
    ByteLevel symbols, not Unicode words. Join bytes before decoding UTF-8 so
    characters split across token boundaries survive.
    """

    def __init__(self):
        pieces = Path(__file__).with_name("v17_preview.txt").read_text(encoding="utf-8").split()
        if len(pieces) != 65536 or pieces[65473] != "<|endoftext|>":
            raise ValueError("Invalid Crowd-v1.7 preview vocabulary")
        # ByteLevel maps non-printable bytes to consecutive symbols from U+0100.
        escaped = [i for i in range(256) if not (33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255)]
        inverse = {256 + i: byte for i, byte in enumerate(escaped)}
        self._pieces = [p.translate(inverse).encode("latin-1") for p in pieces]

    def __len__(self):
        return len(self._pieces)

    def decode(self, ids, skip_special_tokens=True):
        limit = 65472 if skip_special_tokens else len(self)
        raw = b"".join(self._pieces[i] for i in ids if 0 <= i < limit)
        return raw.decode("utf-8", errors="replace")


def start_tokenizer_loader():
    global _tokenizer_started
    if _tokenizer_started:
        return
    _tokenizer_started = True
    threading.Thread(target=_load_tokenizer_worker, daemon=True).start()


def start_v17_tokenizer_loader():
    """Have the first preview ready before training, even on offline machines."""
    global TOKENIZER_V17, _tokenizer_v17_started
    if not PREVIEW_ENABLED or TOKENIZER_V17 is not None or _tokenizer_v17_started:
        return
    try:
        TOKENIZER_V17 = _V17PreviewDecoder()
        log.info("Crowd-v1.7 preview vocabulary loaded locally (%d tokens)", len(TOKENIZER_V17))
        return
    except (OSError, ValueError) as exc:
        log.warning("Local v1.7 preview vocabulary unavailable (%s). Trying Hugging Face.", exc)
    _tokenizer_v17_started = True
    threading.Thread(target=_retry_v17_loader, daemon=True).start()


def _retry_v17_loader():
    global _tokenizer_v17_started
    try:
        _load_v17_tokenizer_worker()
    finally:
        # A failed download should not disable previews for all subsequent tasks.
        _tokenizer_v17_started = False


def _load_tokenizer_worker():
    global TOKENIZER
    try:
        from transformers import AutoTokenizer

        candidates = [config.TOKENIZER_REPO, "Qwen/Qwen3-0.6B", "Vxtzq/Crowd-v1.6"]
        for repo in candidates:
            try:
                tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
                if len(tok) >= 151000:
                    TOKENIZER = tok
                    log.info(f"Tokenizer loaded: {repo} ({len(tok)} tokens)")
                    return
            except Exception:
                continue
    except ImportError:
        pass
    TOKENIZER = None


class _RawJsonTokenizerAdapter:
    """Minimal decode-only wrapper around ``tokenizers.Tokenizer`` so v1.7 live previews
    work on ``transformers 4.x`` (which cannot parse ``transformers 5.x`` tokenizer_config.json)
    as well as ``transformers 5.x`` or environments with only ``tokenizers`` installed."""

    def __init__(self, raw_tok):
        self._tok = raw_tok

    def __len__(self):
        return int(self._tok.get_vocab_size())

    def decode(self, ids, skip_special_tokens=True):
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)


def _load_raw_json_tokenizer_file(path: str):
    """Load a Hugging Face ``tokenizer.json`` directly via ``tokenizers.Tokenizer``."""
    from tokenizers import Tokenizer as _RawTokenizer

    return _RawJsonTokenizerAdapter(_RawTokenizer.from_file(str(path)))


def _load_v17_tokenizer_worker():
    global TOKENIZER_V17
    try:
        from transformers import AutoTokenizer

        candidates = [
            (TOKENIZER_V17_REPO, None),
        ]
        for repo, subfolder in candidates:
            try:
                kw = {"trust_remote_code": False}
                if subfolder:
                    kw["subfolder"] = subfolder
                tok = AutoTokenizer.from_pretrained(repo, **kw)
                if len(tok) == 65536:
                    TOKENIZER_V17 = tok
                    log.info(
                        f"Crowd-v1.7 tokenizer loaded: {repo}{('/' + subfolder) if subfolder else ''} ({len(tok)} tokens)"
                    )
                    return
            except Exception:
                continue
    except ImportError:
        pass
    # Fallback for transformers 4.x (e.g. 4.57.6 on older PyTorch/GPU stacks) where
    # tokenizer_config.json saved by transformers 5.x fails AutoTokenizer parsing:
    # load tokenizer.json directly with the Rust `tokenizers` library.
    try:
        from huggingface_hub import hf_hub_download

        raw_candidates = [
            (TOKENIZER_V17_REPO, "tokenizer.json", "model"),
            ("CrowdGPT/CrowdGPT-v2-600B", "tokenizer/tokenizer.json", "dataset"),
        ]
        for repo, filename, repo_type in raw_candidates:
            try:
                local_path = hf_hub_download(repo_id=repo, filename=filename, repo_type=repo_type)
                tok = _load_raw_json_tokenizer_file(local_path)
                if len(tok) == 65536:
                    TOKENIZER_V17 = tok
                    log.info(
                        f"Crowd-v1.7 tokenizer loaded (raw tokenizer.json fallback): {repo}/{filename} ({len(tok)} tokens)"
                    )
                    return
            except Exception:
                continue
    except ImportError:
        pass
    TOKENIZER_V17 = None


def decode_ids(ids, max_chars=220, model_version=None):
    try:
        ids = [int(i) for i in ids]
        ver = str(model_version or _ACTIVE_PREVIEW_VERSION or "v1.6").strip().lower()
        tok = TOKENIZER_V17 if ver in ("v1.7", "1.7") else TOKENIZER
        if PREVIEW_ENABLED and tok is not None:
            s = tok.decode(ids, skip_special_tokens=True)
            if len(ids) == 1 and ver in ("v1.7", "1.7"):
                if not s:
                    s = tok.decode(ids, skip_special_tokens=False)
                if s.isspace():
                    s = (
                        s.replace("\r\n", "\n")
                        .replace("\n", "↵")
                        .replace("\r", "↵")
                        .replace("\t", "⇥")
                        .replace(" ", "␠")
                    )
            s = " ".join(s.split())
            if len(s) > max_chars:
                s = s[:max_chars] + "…"
            return s or "…"
    except Exception:
        pass
    s = " ".join(f"#{int(i)}" for i in ids)
    if len(s) > max_chars:
        s = s[:max_chars] + "…"
    return s


def decode_one(tok_id, model_version=None):
    return decode_ids([tok_id], max_chars=32, model_version=model_version) or "␠"


def preview_text(context, target, prediction, model_version):
    """Display actual pieces, keeping punctuation and word continuations attached."""
    result = {
        "context": decode_ids(context, model_version=model_version),
        "target": decode_one(target, model_version=model_version),
        "pred": decode_one(prediction, model_version=model_version),
    }
    if PREVIEW_ENABLED and model_version == "v1.7" and TOKENIZER_V17 is not None:
        # The renderer normally inserts a space. ByteLevel records the true
        # boundary in the preceding and predicted tokens themselves.
        try:
            prev = TOKENIZER_V17.decode(context[-1:], skip_special_tokens=False)
            piece = TOKENIZER_V17.decode([prediction], skip_special_tokens=False)
            result["join_left"] = not (prev[-1:].isspace() or piece[:1].isspace())
        except Exception:
            pass
    return result
