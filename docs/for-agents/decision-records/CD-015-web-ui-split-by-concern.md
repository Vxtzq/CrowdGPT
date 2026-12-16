# CD-015: the web UI module is cut into eight `web_*` modules

- **Status:** proposed
- **Grounding:** stated (commit message `1b631c5`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

`crowd_web.py` (578 lines) is cut by concern into `web` (start-up and server thread), `web_config`,
`web_auth`, `web_hosts`, `web_login`, `web_sink`, `web_app` and `web_asgi`, all in `crowdgpt/client/app/`.
The `--web` runner that was in `client.py` is `web_runner`.

## Why

- The file held the settings, the access token, the host check, the routes, the login and the event
  fan-out together.
- Tests now name the module that owns what they use or patch (commit message).

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), the `web_*` rows, and
[SECURITY.md](../../../SECURITY.md), "The web UI".

## Code

- [app/web_config.py:43-61](../../../crowdgpt/client/app/web_config.py#L43-L61) (`resolve_web_config`).
- [app/web_auth.py:53-77](../../../crowdgpt/client/app/web_auth.py#L53-L77) (`_TokenGate`).
- [app/web_hosts.py:90-111](../../../crowdgpt/client/app/web_hosts.py#L90-L111) (`_HostGate`).
- [app/web_app.py:110-143](../../../crowdgpt/client/app/web_app.py#L110-L143) (`create_web_app`).
