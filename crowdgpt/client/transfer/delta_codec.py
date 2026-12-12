"""Which delta codec this round uses: local setting, coordinator instruction, or dense."""
import os


# Opt-in 1-bit delta container (see _ngd1_compress). "off" keeps the dense gzip path; a
# coordinator only accepts "ngd1" once it ships the decoder, so this stays opt-in.
DELTA_CODEC = (os.environ.get("CROWDGPT_DELTA_CODEC", "off") or "off").strip().lower()

# The coordinator can dictate the base codec for a round in the task payload
# (`crossCheck.targetDeltaCodec`), so a fleet of 100 volunteers converges on sparse without
# CROWDGPT_DELTA_CODEC being set on every machine.  An explicit local value still wins: the
# person running the box is the one who knows its uplink.  `_effective_codec()` reads this.
_SERVER_CODEC = {"codec": None, "frac": None, "engram_codec": None}
CODEC_CAPABILITY = "sparse"          # advertised as X-Client-Delta-Codec
ENGRAM_CODEC_CAPABILITY = "q4"       # advertised as X-Client-Engram-Codec
ENGRAM_Q4_BLOCK = 128                # per-block symmetric 4-bit quantization group size
ENGRAM_Q4_LEVELS = 7                 # signed levels in [-7, +7], stored as nibble (q + 8)
# Which sparse container to write. "sk2" is the SparseLoCo configuration (chunk-wise top-k
# plus 2-bit values, ~2.25 B/entry); "sk1" is the older global top-k at bf16 (6 B/entry).
# The coordinator picks the decoder from the block magic, so the two sides need no agreement
# in advance and either can be upgraded first.
SPARSE_CONTAINER = (os.environ.get("CROWDGPT_SPARSE_CONTAINER", "sk2") or "sk2").strip().lower()
if SPARSE_CONTAINER not in ("sk1", "sk2"): SPARSE_CONTAINER = "sk2"


def _effective_codec():
    """Which base codec this round uses: explicit local env > server instruction > dense."""
    if os.environ.get("CROWDGPT_DELTA_CODEC"):
        return DELTA_CODEC
    srv = _SERVER_CODEC.get("codec")
    return srv if srv in ("off", "sparse", "ngd1") else "off"


def _effective_engram_codec():
    """Which engram delta codec this round uses: explicit local env > server instruction > bf16.

    Defaults to ``bf16`` when the server does not advertise ``targetEngramCodec`` so an
    updated client stays 100% compatible with an older coordinator during rolling upgrades.
    """
    env_val = (os.environ.get("CROWDGPT_ENGRAM_CODEC", "") or "").strip().lower()
    if env_val in ("bf16", "q4"):
        return env_val
    srv = _SERVER_CODEC.get("engram_codec")
    return srv if srv in ("bf16", "q4") else "bf16"
