#!/usr/bin/env python3
"""Fail a change that edits the copy of the site nobody publishes.

GitHub Pages for this repository is configured as ``build_type: legacy`` with
``source.branch: main`` and ``source.path: /docs``, so ``docs/`` is the site.
``website/`` holds a second copy of the same pages, and editing only that copy
merges cleanly, passes CI (which tests code, not the served path) and then never
appears on the site — which is exactly what happened to the status page.

This guard does not decide which copy should exist. It only refuses to let a
change land in ``website/`` alone, so the two cannot drift apart silently again:
either mirror the change into ``docs/`` (where it will be served), or delete
``website/`` entirely and have one copy.

Usage::

    python scripts/check_site_sync.py --base origin/main
    python scripts/check_site_sync.py --paths website/status.html docs/index.html

Exit codes: 0 consistent, 1 website/ changed without docs/, 2 the comparison
could not be made (a guard that cannot look must not report success).
"""
from __future__ import annotations

import argparse
import subprocess
import sys

WEBSITE = "website/"
DOCS = "docs/"
#: The all-zero SHA GitHub sends for "there was no previous commit".
ZERO_SHA = "0" * 40

MESSAGE = """\
website/ changed without docs/:
{paths}

GitHub Pages publishes docs/ only (source main:/docs), so a change made only
under website/ merges and then never appears on the site. Do one of:

  * make the same change under docs/ as well, which is what gets served, or
  * delete website/ if it is the stale copy, so there is one source of truth.

If this change genuinely does not affect the site, say so in the commit
message and touch docs/ anyway so the guard can see the intent.
"""


def _under(path: str, prefix: str) -> bool:
    return path == prefix.rstrip("/") or path.startswith(prefix)


def violations(changed) -> list:
    """Paths under website/ when nothing under docs/ changed alongside them.

    Pure and order-preserving, so it can be tested without a repository and the
    message can list exactly the files that made it fail.
    """
    paths = [p.strip() for p in changed if p and p.strip()]
    website = [p for p in paths if _under(p, WEBSITE)]
    docs = [p for p in paths if _under(p, DOCS)]
    return website if website and not docs else []


def _git(args, cwd: str) -> tuple:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                              text=True, check=False)
    except OSError as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def changed_paths(base: str, *, cwd: str = ".") -> list:
    """Files changed between ``base`` and HEAD.

    Tries the three-dot form first (changes since the merge base, which is what
    a pull request means), then the two-dot form for a shallow or unrelated
    history. Raises RuntimeError when neither works, because reporting "no
    changes" on a failed diff is the failure this script exists to prevent.
    """
    for spec in (f"{base}...HEAD", f"{base}..HEAD", base):
        code, out, err = _git(["diff", "--name-only", spec], cwd)
        if code == 0:
            return [line for line in out.splitlines() if line.strip()]
        last = err.strip() or f"git diff exited {code}"
    raise RuntimeError(last)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail a website/ change that has no docs/ counterpart.")
    parser.add_argument("--base", default="origin/main",
                        help="commit or ref to compare HEAD against")
    parser.add_argument("--paths", nargs="*", default=None,
                        help="check these paths instead of asking git "
                             "(used by the tests)")
    parser.add_argument("--cwd", default=".", help="repository to inspect")
    args = parser.parse_args(argv)

    if args.paths is not None:
        changed = list(args.paths)
    elif not args.base or args.base == ZERO_SHA:
        print("no base commit to compare against; nothing to check")
        return 0
    else:
        try:
            changed = changed_paths(args.base, cwd=args.cwd)
        except RuntimeError as exc:
            print(f"could not compare against {args.base!r}: {exc}", file=sys.stderr)
            print("this guard fails closed: fix the base ref and re-run.",
                  file=sys.stderr)
            return 2

    bad = violations(changed)
    if bad:
        print(MESSAGE.format(paths="\n".join(f"  {p}" for p in bad)),
              file=sys.stderr)
        return 1
    print(f"{len(changed)} changed path(s); website/ and docs/ are consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
