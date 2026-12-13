# CD-006: Docker copies the package into the data volume

- **Status:** proposed
- **Grounding:** stated (the entrypoint's comments)
- **Open question:** Q021

## Decision

The container runs the client from `/data/client` on the data volume. The files the client's signed
updater replaces (`client.py`, `client.html` and the `crowdgpt` package) are real copies there,
installed from the image only when the image's `CLIENT_VERSION` is newer than the copy's. Everything
else in the image is linked.

## Why

- The client updates itself in place. Its files must be writable and must survive a container
  restart, so they live on the volume as real files.
- A link into the image would point at a read-only layer the updater cannot write, and every new
  container would bring back the image's version, undoing updates.
- The package is part of what the updater replaces (CD-001), so it is copied with `client.py` and
  `client.html`; copying all three together keeps them from different versions.
- Installing from the image only when the image is newer keeps a client that updated itself past the
  image from being rolled back.

## Alternatives considered

- **Link the package like the rest of `/app`:** updates would be lost or impossible.
- **Copy the whole image:** the rest (requirements, scripts) is not updated by the client, so linking
  it keeps the volume small and follows the image.

## Consequences

The `crowdgpt` folder copied includes non-client subpackages (`ng`, `hivemind`, `research`); they are
small and unused by the client at runtime. Whether that is intended is part of Q021.

## Code

- [docker/docker-entrypoint.sh:72-76](../../../docker/docker-entrypoint.sh#L72-L76) (`UPDATABLE`).
- `prepare_client_dir` in [docker/docker-entrypoint.sh](../../../docker/docker-entrypoint.sh).
- Guide: [DOCKER.md](../../../DOCKER.md).
