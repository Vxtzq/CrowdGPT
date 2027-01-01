"""Keeps one open issue per workflow and branch while something in it fails, see alerts.yml.

The issue remembers which jobs failed and closes when each of them has passed. A green run that
skipped them, such as a push to release without a new version, leaves it open.
DRY_RUN=1 prints what would happen and changes nothing.
"""
import json
import os
import re
import subprocess

LABEL = "ci failure"
FAILED = ("failure", "timed_out")
NO_START = "(the workflow did not start)"
MARK = re.compile(r"<!-- jobs (\[.*\]) -->")


def gh(*args):
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def still_failing(before, jobs):
    """Jobs without a pass since they failed, from the ones known before and the jobs of this run."""
    failed = {job["name"] for job in jobs if job["conclusion"] in FAILED}
    passed = {job["name"] for job in jobs if job["conclusion"] == "success"}
    if jobs:
        passed.add(NO_START)
    return sorted((set(before) | failed) - passed)


def remembered(body):
    found = MARK.search(body or "")
    return json.loads(found.group(1)) if found else []


def issue_body(run, jobs):
    lines = "\n".join(f"- {name}" for name in jobs)
    # "-->" in a job name would end the comment early.
    saved = json.dumps(jobs).replace(">", "\\u003e")
    return (f"These jobs of `{run['name']}` fail on `{run['head_branch']}`.\n\n{lines}\n\n"
            f"Last run {run['html_url']}\n\nThis closes by itself when they pass.\n\n<!-- jobs {saved} -->")


def main():
    repo, run_id = os.environ["GITHUB_REPOSITORY"], os.environ["RUN_ID"]
    dry = os.environ.get("DRY_RUN") == "1"
    run = json.loads(gh(f"repos/{repo}/actions/runs/{run_id}"))
    pages = json.loads(gh(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100", "--paginate", "--slurp"))
    jobs = [job for page in pages for job in page["jobs"]]

    title = f"{run['name']} fails on {run['head_branch']}"
    query = f"repos/{repo}/issues?state=open&per_page=100&labels={LABEL.replace(' ', '%20')}"
    issues = [issue for page in json.loads(gh(query, "--paginate", "--slurp")) for issue in page]
    # Anyone can open an issue with this title, only the workflow's own one counts.
    issue = next((i for i in issues if i["title"] == title and i["user"]["login"] == "github-actions[bot]"), None)

    before = remembered(issue["body"]) if issue else []
    if run["conclusion"] != "success" and not jobs:
        before = [*before, NO_START]
    failing = still_failing(before, jobs)

    if not issue and not failing:
        print(f"{title}: nothing to do")
    elif not issue:
        print(f"{title}: open, {failing}")
        if not dry:
            gh(f"repos/{repo}/issues", "-f", f"title={title}", "-f", f"body={issue_body(run, failing)}",
               "-f", f"labels[]={LABEL}")
    elif failing:
        print(f"{title}: #{issue['number']} stays open, {failing}")
        if not dry:
            gh("-X", "PATCH", f"repos/{repo}/issues/{issue['number']}", "-f", f"body={issue_body(run, failing)}")
    else:
        print(f"{title}: close #{issue['number']}")
        if not dry:
            gh(f"repos/{repo}/issues/{issue['number']}/comments", "-f", f"body=Passing again in {run['html_url']}")
            gh("-X", "PATCH", f"repos/{repo}/issues/{issue['number']}", "-f", "state=closed")


if __name__ == "__main__":
    main()
