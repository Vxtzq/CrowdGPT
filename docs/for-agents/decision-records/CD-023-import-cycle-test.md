# CD-023: a test forbids import cycles between package modules

- **Status:** proposed
- **Grounding:** stated (commit messages `0819910`, `bddad4f`, `9ec61f2`)
- **Open question:** none

## Decision

`tests/test_client/test_package.py` reads every package module's top-level imports with `ast` and
orders the modules so that each imports only modules before it. Otherwise it fails and lists the
modules it could not order, with the imports each still waits on. There is no hand-kept list of
modules: the order comes from the imports themselves.

## Why

- Inferred: with 138 modules cut out of one file, a cycle would otherwise show up only as an
  ImportError at start-up.
- The first rule was "one direction only"; commit `bddad4f` relaxed it to "no cycle", because the six
  areas are not layered (`device`, `model` and `training` use each other).
- Only top-level imports are read: an import inside a function is how a deliberate back-reference is
  written.

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), "No import cycle".

## Code

- [tests/test_client/test_package.py:83-102](../../../tests/test_client/test_package.py#L83-L102) (`test_package_modules_do_not_import_each_other_in_a_circle`).
- [client.py:1028-1033](../../../client.py#L1028-L1033) (the imports, one line per area).
