# CD-039: `pyproject.toml` and `uv.lock` for working from a checkout

- **Status:** proposed
- **Grounding:** stated (commit messages `82a0618`, `35cfa70`, `77d5248`; the comment at the top of `pyproject.toml`; decided in the review of #256)
- **Open question:** none

## Decision

`pyproject.toml` declares the dependencies, one extra per PyTorch build (`cpu`, `cuda`, `rocm`, `xpu`,
each from its own index and declared mutually exclusive), the commands `crowdgpt` and
`crowdgpt-offline-round`, and a `dev` group for the tests. `uv.lock` pins the resolution. Volunteers
still install from `requirements*.txt` and update in place.

## Why

- `pyproject.toml` held tool settings only, so a checkout had no declared dependencies, no pinned
  versions and no commands.
- `torch` is not in the base dependencies: which build to use is the installer's per-machine choice. The
  version has one source, `CLIENT_VERSION` in `client.py`.
- Only an editable install is supported: `client.py` expects `client.html` and `checkpoints/` next to it.
- Intel XPU has an extra (resolved, not run: no Intel GPU on the machine it was written on); DirectML has
  none because its wheels do not resolve under uv.
- Decided in the review of #256: the uv setup is also proposed alone for `main` in #282; this branch keeps
  its copy until one of them lands.

Explained in: [README.md](../../../README.md), "Run locally through UV", and
[docs/repo-architecture.md](../../repo-architecture.md), "Dependencies and tooling".

## Code

- [pyproject.toml:16-41](../../../pyproject.toml#L16-L41) (`[project]`).
- [pyproject.toml:43-50](../../../pyproject.toml#L43-L50) (`[project.optional-dependencies]`).
- [pyproject.toml:53-56](../../../pyproject.toml#L53-L56) (`[project.scripts]`).
- [pyproject.toml:63-67](../../../pyproject.toml#L63-L67) (the `dev` group, `conflicts`).
