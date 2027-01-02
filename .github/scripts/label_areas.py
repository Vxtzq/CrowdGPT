"""Puts area labels on open pull requests from the files they change, see labels.yml.

The areas are in .github/labeler.yml. GitHub blocks pull_request_target in public repositories,
so this runs when their checks start and reads each pull request through the API. It never checks
out their code. A label only goes on; one added by hand stays even if its files are gone.
DRY_RUN=1 prints what would happen and changes nothing.
"""
import json
import os
import re
import subprocess
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "labeler.yml"
QUERY = """query($owner: String!, $name: String!, $endCursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 50, after: $endCursor) {
      pageInfo { hasNextPage endCursor }
      nodes { number labels(first: 50) { nodes { name } } }
    }
  }
}"""


def gh(*args):
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def read_areas(text):
    """{label: [glob, ...]} from labeler.yml (only the changed-files / any-glob-to-any-file form it uses)."""
    areas, label = {}, None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        top = re.fullmatch(r"(['\"]?)([^'\"]+)\1:\s*", line)
        if top and not line[0].isspace():
            label = top.group(2)
            areas[label] = []
            continue
        item = re.fullmatch(r"\s*-\s*(['\"])(.+)\1\s*", line)
        if item and label:
            areas[label].append(item.group(2))
        elif not re.fullmatch(r"\s*-\s*(changed-files|any-glob-to-any-file):\s*", line):
            raise ValueError(f"labeler.yml line not understood: {line!r}")
    return areas


def glob_regex(glob):
    """A glob as actions/labeler reads it: * stays inside one folder, ** crosses folders, dotfiles match."""
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif glob.startswith("**", i):
            out, i = out + ".*", i + 2
        elif glob[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif glob[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(glob[i]), i + 1
    return re.compile(out + r"\Z")


def labels_for(files, areas):
    rules = {label: [glob_regex(g) for g in globs] for label, globs in areas.items()}
    return [label for label, regexes in rules.items() if any(r.match(f) for f in files for r in regexes)]


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    dry = os.environ.get("DRY_RUN") == "1"
    areas = read_areas(CONFIG.read_text(encoding="utf-8"))
    owner, name = repo.split("/")
    out = gh("graphql", "--paginate", "--slurp", "-f", f"query={QUERY}", "-f", f"owner={owner}", "-f", f"name={name}")
    pulls = [pr for page in json.loads(out) for pr in page["data"]["repository"]["pullRequests"]["nodes"]]
    for pr in pulls:
        number = pr["number"]
        files = [line for line in gh(f"repos/{repo}/pulls/{number}/files", "--paginate", "--jq", ".[].filename").splitlines() if line]
        have = {label["name"] for label in pr["labels"]["nodes"]}
        missing = [label for label in labels_for(files, areas) if label not in have]
        if not missing:
            continue
        print(f"#{number} {', '.join(missing)}")
        if not dry:
            gh(f"repos/{repo}/issues/{number}/labels", *[arg for label in missing for arg in ("-f", f"labels[]={label}")])


if __name__ == "__main__":
    main()
