# Async peer checks

An invited PyTorch user can help test asynchronous verification during ordinary
Crowd-v1.7 training. The option starts off. It is separate from the SENECA Lab benchmark.

Sign in, open **Settings → Training → Async peer checks** and enable it.
On the command line, set `CROWDGPT_ASYNC_PEER=1` in the environment before launching
the client. Set it to `0` to force the option off. Remove the variable to use the
saved setting again. Changes in Settings take effect on the next task request.

**Settings → Training → Automatic FLA setup** is independent of peer checks.
Enable it and restart a full, installer-managed Windows or Linux installation
to check for missing FLA and Triton packages. A verified release can install
compatible pinned wheels. Custom package indexes, disabled updates and unmanaged
environments are left alone. With no saved choice the existing update policy
applies. `CROWDGPT_AUTO_FLA` overrides the checkbox. Turning off downloads in
Settings leaves working libraries available.

The client advertises FLA only when compatible with the selected BF16 devices.
A coordinator can still require Torch for a given task. The activity log shows
the advertised and assigned kernels. The client tracks Torch and FLA speeds
separately after eligible training runs. An FLA-only sample cannot size a
Torch fallback. No extra benchmark or change to verification is required.

The coordinator must also enable the experiment and include your account.
Regular tasks still work. You need Hugging Face weights, the engram and the
standard sparse and Q4 codecs. Keep the default codec settings.

- A **trainer** can start before a partner joins.
- A **verifier** trains the same block independently from the pinned checkpoint.
  Verification takes a full training run and has the usual GPU and download costs.
- In **shadow** mode, peer tasks use compute without changing the model or earning points.
- In **apply** mode, a successful upload can remain pending while another device
  works. The coordinator can request a third check if the two results disagree.
  Unverified work can expire without credit.

If the pinned weights cannot be retrieved or the assigned settings cannot be met,
the client gives the task back. The log shows the role, mode and model step for an
async task. Turn the option off to return to ordinary requests after your current task.
