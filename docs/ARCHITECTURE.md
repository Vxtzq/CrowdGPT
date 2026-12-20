
<img src="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/refs/heads/main/docs/diagram.jpeg" alt="The CrowdGPT architecture"/>


# System architecture
The CrowdGPT framework is Split into two parts:

- The server
- The client

The server exposes a simple api that allows any compatible client (having a GUI or not) to contribute

## Server architecture
The server acts as a centralized coordinator that assembles all the clients contributions, and merge these on the main model.

## Client architecture
The client is a simple pytorch training loop wrapper that trains the main model on provided data. It then bring back its updates on the main model to the server, which saves these updates after further verification.

The client trains for 1 hour, then sends back the trained model to the server as a weight delta.

**The client is therefore 100% auditable, opensource, and safe to use** (no arbitrary code coming from server is ever executed)

## The project end to end
The parts of the project, what flows between them and where each step is implemented are in
[project-architecture.md](project-architecture.md).

## Repository layout
Where the code, the tests, the scripts and the container files are, and where new code goes, is
described in [repo-architecture.md](repo-architecture.md).

## Website
The public site is `docs/`: GitHub Pages publishes this repository's `main`
branch from `/docs`. The pages there are built from
[jpmlima/CrowdGPT-website](https://github.com/jpmlima/CrowdGPT-website), so
change the text or the code there and copy the result with
`node build.mjs --into <this repository>/docs`. That command only writes the
files of the site. `version.txt`, `version.txt.sig`, `announcement.txt`,
`motd.txt` and the other files in `docs/` are not part of it and are still
edited here.

There used to be a second copy under `website/`. Pages never served it, so a
change made only there passed CI and merged without ever appearing on the site —
which is exactly what happened to the status page. That directory was removed
rather than kept in step by hand; if a second copy is ever reintroduced, the
Pages source has to change with it.
