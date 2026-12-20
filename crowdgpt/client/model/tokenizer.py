"""Background tokenizer load and token decoding for the prediction preview."""

import logging
import threading

from crowdgpt.client.core import config

log = logging.getLogger("client")


TOKENIZER = None
_tokenizer_started = False
PREVIEW_EVERY = 10
TOKENIZER_V17 = None
_tokenizer_v17_started = False
_ACTIVE_PREVIEW_VERSION = "v1.6"
TOKENIZER_V17_REPO = "CrowdGPT/Crowd-v1.7"


def start_tokenizer_loader():
    global _tokenizer_started
    if _tokenizer_started:
        return
    _tokenizer_started = True
    threading.Thread(target=_load_tokenizer_worker, daemon=True).start()


def start_v17_tokenizer_loader():
    """Lazily load the 65k Crowd-v1.7 tokenizer for live previews (only triggered on v1.7 tasks)."""
    global _tokenizer_v17_started
    if _tokenizer_v17_started:
        return
    _tokenizer_v17_started = True
    threading.Thread(target=_load_v17_tokenizer_worker, daemon=True).start()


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
                if 60000 <= len(tok) <= 70000:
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
                if 60000 <= len(tok) <= 70000:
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
        if tok is not None:
            s = tok.decode(ids, skip_special_tokens=True)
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
