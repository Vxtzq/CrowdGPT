# CD-022: `client_legacy.py` and `install_old.*` are deleted

- **Status:** proposed
- **Grounding:** stated (commit messages `37c46c0` and `925a46d`; the PR description)
- **Open question:** Q015

## Decision

`client_legacy.py` (the v3.2 client, 4,457 lines) and `install_old.sh` / `install_old.bat` are removed.

## Why

- Stated (`37c46c0`): `client_legacy.py` was "an unused v3.2 copy". On `main`, a search of every `.py`,
  `.sh`, `.yml` and `.md` file finds no import of it; the only mention outside the file is a comment
  in `tests/test_weight_cache_status.py` naming a line of it.
- Stated (`925a46d`): `install_old.*` was the previous installer, kept for old AMD cards that need the
  ROCm 6.0 wheels. `installer.py` already detects gfx906 and forces the `rocm6.0` index, strips the
  torch requirement and pins `transformers` to 4.x. The one thing it lacked, the `HSA_OVERRIDE_GFX_VERSION`
  hint, was ported with tests. `install_old.bat` was referenced nowhere; `docs/ROCM_TUNING.md` and
  `requirements_rocm.txt` no longer send gfx906 owners to `install_old.sh`.
- The commit says plainly that this was not run on a gfx906 card: it compares the two installers' code.

## Alternatives considered

None written.

## Consequences

- Only [docs/CHANGELOG.md](../../CHANGELOG.md) and the PR description record the removal; no guide
  mentions it.
- To find out: whether anyone still on the v3.2 client should be pointed anywhere, and whether the
  gfx906 path of `installer.py` has been run on a real card.

## Code

- [installer.py:1237-1241](../../../installer.py#L1237-L1241) (gfx906 selects the `rocm6.0` index).
- [installer.py:1128-1146](../../../installer.py#L1128-L1146) (`_rocm_arch_hint`, the `HSA_OVERRIDE_GFX_VERSION` advice).
