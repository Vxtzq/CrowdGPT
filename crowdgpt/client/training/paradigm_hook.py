"""Attaches the alternative training paradigm selected with CROWDGPT_PARADIGM."""

import os

from crowdgpt.client.core import envvars


def _attach_paradigm(model, emit=None):
    """Prepare ``model`` for the selected paradigm. Returns the object, or None.

    Selection is by env/CLI only, so an unset ``CROWDGPT_PARADIGM`` leaves the
    stock backprop round completely unchanged — that is the default path and it
    must stay bit-identical for the existing fleet.
    """
    name = envvars._paradigm_name()
    if not name or name == "backprop":
        return None
    try:
        from crowdgpt.client.training.paradigms import registry as cp

        par = cp.select(
            name,
            solo_modules=int(os.environ.get("CROWDGPT_SOLO_MODULES", "2") or 2),
            relora_rank=int(os.environ.get("CROWDGPT_RELORA_RANK", "8") or 8),
            mosaic_slices=int(os.environ.get("CROWDGPT_MOSAIC_SLICES", "2") or 2),
            mosaic_local_steps=int(
                os.environ.get("CROWDGPT_MOSAIC_LOCAL_STEPS") or cp.ParadigmConfig.mosaic_local_steps
            ),
            dust_population=int(os.environ.get("CROWDGPT_DUST_POPULATION", "16") or 16),
            dust_sigma=float(os.environ.get("CROWDGPT_DUST_SIGMA", "0.01") or 0.01),
        )
        info = par.attach(model)
    except Exception as exc:
        if emit:
            emit("log", f"⚠️ paradigm {name!r} could not attach ({exc}); staying on backprop")
        return None
    model.paradigm_obj = par
    if emit:
        emit("log", f"🧠 paradigm {name} active: {info}")
    return par
