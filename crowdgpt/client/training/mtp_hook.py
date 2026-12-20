"""Attaches the optional multi-token prediction objective (crowdgpt.client.training.mtp)."""

_MTP = {"loaded": False, "cfg": None}


def _mtp_config():
    """``CROWDGPT_MTP_TOKENS`` resolved once. None keeps the stock path untouched."""
    if not _MTP["loaded"]:
        try:
            from crowdgpt.client.training import mtp as crowd_mtp

            _MTP["cfg"] = crowd_mtp.config_from_env()
        except Exception as exc:
            # A broken import must not stop a volunteer training next-token only.
            print(f"⚠️ MTP disabled ({exc})", flush=True)
            _MTP["cfg"] = None
        _MTP["loaded"] = True
    return _MTP["cfg"]


def _attach_mtp(model, emit=None):
    """Give the trunk extra prediction depths when the run asked for them."""
    cfg = _mtp_config()
    if cfg is None:
        return None
    try:
        from crowdgpt.client.training import mtp as crowd_mtp

        info = crowd_mtp.attach(model, cfg)
    except Exception as exc:
        if emit:
            emit("log", f"⚠️ MTP could not attach ({exc}); training next-token only")
        return None
    if emit:
        emit("log", f"🔮 MTP active: {info['depths']} extra depth(s), weight {info['weight']}")
    return cfg


def _add_mtp(model, loss, x, y, loss_scale=1.0):
    """Fold the multi-token term into the step's loss (no-op when unattached).

    Only the whole-trunk path can use it: a MOSAIC/SOLO slice has no readout of
    its own, which is the same reason its local objective is auxiliary-head
    based. Deliberately not wrapped in a bare except — a broken auxiliary loss
    should fail the step loudly rather than silently train something else.
    """
    cfg = _mtp_config()
    if cfg is None:
        return loss
    from crowdgpt.client.training import mtp as crowd_mtp

    return loss + crowd_mtp.mtp_loss(model, x, y, cfg) * float(loss_scale)
