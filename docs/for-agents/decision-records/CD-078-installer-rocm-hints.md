# CD-078: the installer logs why gfx906 uses the rocm6.0 index and which `HSA_OVERRIDE_GFX_VERSION` to try

- **Status:** proposed
- **Grounding:** stated (commit `925a46d`: the hints were ported from `install_old.sh`)
- **Open question:** Q032

## Decision

`installer.py` reads `rocminfo` once (`_rocminfo`) and logs one hint per architecture
(`_rocm_arch_hint`):

- gfx906: why PyTorch comes from the rocm6.0 index, and `HSA_OVERRIDE_GFX_VERSION=9.0.6` to try if torch
  cannot see the GPU.
- gfx103x (RX 6000): `10.3.0`. gfx110x (RX 7000): `11.0.0`.
- gfx120x: nothing.
- No architecture read: a generic line. Any other architecture: a line pointing at AMD's compatibility
  matrix.

## Context

Before, gfx906 cards silently got the rocm6.0 wheels and other AMD cards got no hint, so a PyTorch that
could not see the GPU was a mystery. Commit `925a46d` removed `install_old.sh` and `install_old.bat`,
which `installer.py` already replaced except for this hint.

## Why

- The values are those of `install_old.sh` (9.0.6 for gfx906, 10.3.0, 11.0.0), ported with tests; they
  were not re-derived.
- gfx120x is silent in `install_old.sh` too. The reason is not written.

To find out: whether the overrides were validated on hardware (commit `925a46d` says the port was
checked by comparing the two installers' code, "not run on a gfx906 card"), and why RX 9000 gets no line.

## Alternatives considered

- **Keep `install_old.sh`:** a second installer to maintain.
- **Say nothing for unknown cards:** the state that made a missing GPU a mystery.

## Code

- [installer.py:1114-1123](../../../installer.py#L1114-L1123) (`_rocminfo`).
- [installer.py:1128-1146](../../../installer.py#L1128-L1146) (`_rocm_arch_hint`), called at [installer.py:1236](../../../installer.py#L1236).
- Guide: [docs/ROCM_TUNING.md](../../ROCM_TUNING.md), the gfx906 section.
