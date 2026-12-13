# CD-045: a failed package fetch is retried after growing pauses

- **Status:** proposed
- **Grounding:** stated (the comment on `_PACKAGE_RETRY_DELAYS`; commit `72a282a`)
- **Open question:** none

## Decision

`_ensure_package` tries again after 5, 15, 30, 60, 120 and 300 seconds, keeping the files already
verified. After the last try (about 9 minutes) it exits with a message saying that nothing needs to be
repaired and that starting again later is enough.

## Why

- After an update the old client is gone, so one failed download would leave the client unable to start.
- The CDN can serve a manifest and files of two different pushes for a few minutes after a release; the
  pauses together outlast that.
- Verified downloads are kept, so a failure at file 70 costs one more request, not 70, and a supervisor
  that restarts the client no longer sends a request per restart.

## Alternatives considered

- **Exit at once on a failure, as before:** left the machine down until someone started it again.

## Consequences

- The retries cover the CDN's lag only, not a `release` that stays out of step with its manifest; that
  client does not start until the next signed release.
- The desktop launchers do not restart the client, so a volunteer has to start it again after the
  retries run out.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 11) and
[docs/guides/release-signing.md](../../guides/release-signing.md) (step 7).

## Code

- [client.py:745-747](../../../client.py#L745-L747) (`_PACKAGE_RETRY_DELAYS`).
- [client.py:749-785](../../../client.py#L749-L785) (`_ensure_package`, the retry loop).
