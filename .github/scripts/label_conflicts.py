"""Labels open pull requests that conflict with their base branch, see conflicts.yml.

The label comes off when the conflict is gone. The author gets one comment when it goes on,
unless the pull request is a draft or nobody touched it for two weeks.
DRY_RUN=1 prints what would happen and changes nothing.
"""
import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone

LABEL = "conflicts"
QUIET_AFTER = timedelta(days=14)
COMMENT = "This conflicts with {base} now, please merge {base} into your branch or rebase it when you get the chance."
QUERY = """query($owner: String!, $name: String!, $endCursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 50, after: $endCursor) {
      pageInfo { hasNextPage endCursor }
      nodes { number isDraft mergeable updatedAt baseRefName labels(first: 50) { nodes { name } } }
    }
  }
}"""


def gh(*args):
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def open_pulls(repo):
    owner, name = repo.split("/")
    out = gh("graphql", "--paginate", "--slurp", "-f", f"query={QUERY}", "-f", f"owner={owner}", "-f", f"name={name}")
    return [pr for page in json.loads(out) for pr in page["data"]["repository"]["pullRequests"]["nodes"]]


def plan(pr, now):
    """What to do with one pull request: a list of "label", "comment" and "unlabel"."""
    labelled = LABEL in [label["name"] for label in pr["labels"]["nodes"]]
    if pr["mergeable"] == "MERGEABLE":
        return ["unlabel"] if labelled else []
    if pr["mergeable"] != "CONFLICTING" or labelled:
        return []
    updated = datetime.fromisoformat(pr["updatedAt"].replace("Z", "+00:00"))
    quiet = pr["isDraft"] or now - updated > QUIET_AFTER
    return ["label"] if quiet else ["label", "comment"]


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    dry = os.environ.get("DRY_RUN") == "1"
    # After a push GitHub works out mergeable in the background and says UNKNOWN until it is done.
    for _ in range(6):
        pulls = open_pulls(repo)
        if all(pr["mergeable"] != "UNKNOWN" for pr in pulls):
            break
        time.sleep(10)
    for pr in pulls:
        issue = f"repos/{repo}/issues/{pr['number']}"
        for step in plan(pr, datetime.now(timezone.utc)):
            print(f"#{pr['number']} {step}")
            if dry:
                continue
            if step == "label":
                gh(f"{issue}/labels", "-f", f"labels[]={LABEL}")
            elif step == "comment":
                gh(f"{issue}/comments", "-f", "body=" + COMMENT.format(base=pr["baseRefName"]))
            else:
                gh("-X", "DELETE", f"{issue}/labels/{LABEL}")


if __name__ == "__main__":
    main()
