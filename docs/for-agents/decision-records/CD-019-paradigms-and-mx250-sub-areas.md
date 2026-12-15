# CD-019: training paradigms and the MX250 path are sub-areas of `training/`

- **Status:** proposed
- **Grounding:** stated (commit message `37c46c0`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

`crowd_paradigm`, `crowd_solo`, `crowd_mosaic`, `crowd_relora` and `crowd_dust` became
`training/paradigms/{registry,solo,mosaic,relora,dust}.py`, and the four `mx250_*` files became
`training/lowmem/mx250/{tiled,head,budget,engram_pages}.py`. The parent folder is named after the
constraint (`lowmem/`), and each device gets its own subfolder (`lowmem/mx250/`).

## Why

- The nine files lay in the root as `crowd_*.py` and `mx250_*.py`; the manifest pinned each `mx250` file
  by name. In the package they are signed with the rest ([CD-001](CD-001-package-signed-whole.md)).
- A new alternative method goes in `paradigms/` and is registered in `registry.py`; support for another
  constrained device goes in `lowmem/<device>/`. The guide says so under "Where new code goes".
- The code is the same apart from import lines and a few references.

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), `training/paradigms/`, `training/lowmem/mx250/`
and "Where new code goes".

## Code

- [training/paradigms/registry.py:76-78](../../../crowdgpt/client/training/paradigms/registry.py#L76-L78) (`select`).
- [training/lowmem/mx250/tiled.py:16-30](../../../crowdgpt/client/training/lowmem/mx250/tiled.py#L16-L30) (`tiled_attention`).
