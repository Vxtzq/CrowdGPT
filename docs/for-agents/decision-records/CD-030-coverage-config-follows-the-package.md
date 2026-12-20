# CD-030: coverage is matched by path, and reported for `crowdgpt/` and `client.py`

- **Status:** proposed
- **Grounding:** stated (comments in `pyproject.toml`; commit message `017007e`), except the reason for `include` (inferred)
- **Open question:** Q043

## Decision

`[tool.coverage.run]` uses `source = [".", "*/crowdgpt-*-client"]` and `[tool.coverage.paths]` folds the
temporary copies back onto the repository's files. `[tool.coverage.report]` has
`include = ["crowdgpt/*", "client.py"]`, so the report is about the package and the entry point.
Coverage is opt-in: `uv run pytest --cov`.

## Why

- Many tests run a private copy of `client.py` and the package from a temporary folder (the support
  helpers name it `crowdgpt-<kind>-<random>-client`). Matching by path counts those runs and maps them
  back to the real files (comment in `pyproject.toml`; commit `017007e`).
- Inferred: the report is limited to the package and the entry point; no comment or commit gives the
  reason for `include`.
- Not reported: `scripts/` (outside `include`); not measured: `tests/` and `experiments/` (`omit`).

## Alternatives considered

None written.

## Consequences

The pattern must stay in step with the temporary folder names that `tests/support` creates. A renamed
prefix there would drop those runs from the report without an error.

## Code

- [pyproject.toml:119-125](../../../pyproject.toml#L119-L125) (`[tool.coverage.run]`).
- [pyproject.toml:127-129](../../../pyproject.toml#L127-L129) (`[tool.coverage.paths]`).
- [pyproject.toml:131-132](../../../pyproject.toml#L131-L132) (`[tool.coverage.report]`).
