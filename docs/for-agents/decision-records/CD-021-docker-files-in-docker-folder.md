# CD-021: the Dockerfile and the compose files live in `docker/`

- **Status:** proposed
- **Grounding:** stated (commit message `4e4a0fa`; `docker/run.sh` and the compose file's header)
- **Open question:** Q014

## Decision

`Dockerfile` and the seven `docker-compose*.yml` files moved from the repository root to `docker/`,
where the entrypoint and `run.sh` already were. The compose file builds with `context: ..` and
`dockerfile: docker/Dockerfile`. `docker/run.sh` passes the project name and the root `.env`.

## Why

- The root "keeps only what has to be there" (commit message).
- Compose reads the `.env` next to the compose file, and the moved file sets `name: crowdgpt`. On
  `main` the project, and so the `<project>_crowdgpt-data` volume, was named after the checkout's
  folder. `run.sh` passes `-p <checkout folder>` and `--env-file .env` to keep both (comment in
  `run.sh`, which still says Compose would name the project `docker`).

## Alternatives considered

None written.

## Consequences

- Calling Compose directly now needs `-f docker/docker-compose.yml` (and `-f docker/Dockerfile` for
  builds) plus `--env-file .env` (PR description, "Breaking changes").
- The data volume is `<project>_crowdgpt-data`. The compose file sets `name: crowdgpt`, so a checkout
  whose folder is not named `crowdgpt` must pass `-p <old folder name>` to keep its volume (the header of
  the compose file says so). [DOCKER.md](../../../DOCKER.md) gives the commands but not this volume
  consequence for a user who ran `docker compose up` from the root. To find out: whether that sentence
  should be added to DOCKER.md.

## Code

- [docker/docker-compose.yml:1-11](../../../docker/docker-compose.yml#L1-L11) (header, `name`, `build`).
- [docker/run.sh:167-181](../../../docker/run.sh#L167-L181) (`project_name`, `compose_files`).
- Guide: [DOCKER.md](../../../DOCKER.md).
