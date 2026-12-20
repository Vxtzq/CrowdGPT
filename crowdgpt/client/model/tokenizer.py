"""Background tokenizer load and token decoding for the prediction preview."""
import logging, threading

from crowdgpt.client.core import config

log = logging.getLogger("client")


TOKENIZER = None; _tokenizer_started = False; PREVIEW_EVERY = 10

def start_tokenizer_loader():
    global _tokenizer_started
    if _tokenizer_started: return
    _tokenizer_started = True
    threading.Thread(target=_load_tokenizer_worker, daemon=True).start()

def _load_tokenizer_worker():
    global TOKENIZER
    try:
        from transformers import AutoTokenizer
        candidates = [config.TOKENIZER_REPO, "Qwen/Qwen3-0.6B", "Vxtzq/Crowd-v1.6"]
        for repo in candidates:
            try:
                tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
                if len(tok) >= 151000:
                    TOKENIZER = tok; log.info(f"Tokenizer loaded: {repo} ({len(tok)} tokens)"); return
            except Exception: continue
    except ImportError: pass
    TOKENIZER = None

def decode_ids(ids, max_chars=220):
    try:
        ids = [int(i) for i in ids]
        if TOKENIZER is not None:
            s = TOKENIZER.decode(ids, skip_special_tokens=True); s = ' '.join(s.split())
            if len(s) > max_chars: s = s[:max_chars] + "…"
            return s or "…"
    except Exception: pass
    s = ' '.join(f"#{int(i)}" for i in ids)
    if len(s) > max_chars: s = s[:max_chars] + "…"
    return s

def decode_one(tok_id): return decode_ids([tok_id], max_chars=32) or "␠"
