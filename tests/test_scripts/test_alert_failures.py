"""When .github/scripts/alert_failures.py opens, keeps and closes an issue."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "alert_failures.py"
spec = importlib.util.spec_from_file_location("alert_failures", SCRIPT)
alert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(alert)

URL = "https://github.com/o/r/actions/runs/7"


def job(name, conclusion):
    return {"name": name, "conclusion": conclusion}


def run_main(monkeypatch, conclusion, jobs, issues=()):
    run = {"name": "images", "head_branch": "release", "conclusion": conclusion, "html_url": URL}
    writes = []

    def gh(*args):
        if args[0].endswith("/actions/runs/7"):
            return json.dumps(run)
        if "/jobs?" in args[0]:
            return json.dumps([{"jobs": jobs}])
        if "/issues?" in args[0]:
            return json.dumps([list(issues)])
        writes.append(args)
        return "{}"

    monkeypatch.setattr(alert, "gh", gh)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("RUN_ID", "7")
    monkeypatch.delenv("DRY_RUN", raising=False)
    alert.main()
    return writes


def issue(jobs, login="github-actions[bot]"):
    body = alert.issue_body({"name": "images", "head_branch": "release", "html_url": URL}, jobs)
    return {"number": 5, "title": "images fails on release", "body": body, "user": {"login": login}}


def test_a_failure_opens_one_issue_with_the_failed_jobs(monkeypatch):
    writes = run_main(monkeypatch, "failure", [job("cuda", "failure"), job("cpu", "success")])
    assert len(writes) == 1
    assert writes[0][0] == "repos/o/r/issues"
    assert alert.remembered(writes[0][4]) == ["cuda"]


def test_another_failure_updates_it_without_a_new_issue_or_comment(monkeypatch):
    writes = run_main(monkeypatch, "failure", [job("cuda", "failure"), job("cpu", "timed_out")], [issue(["cuda"])])
    assert [w[:3] for w in writes] == [("-X", "PATCH", "repos/o/r/issues/5")]
    assert alert.remembered(writes[0][4]) == ["cpu", "cuda"]


def test_a_green_run_that_skipped_the_failed_job_does_not_close_it(monkeypatch):
    writes = run_main(monkeypatch, "success", [job("release", "success"), job("cuda", "skipped")], [issue(["cuda"])])
    assert not any("state=closed" in w for w in writes)


def test_it_closes_when_the_failed_job_passes(monkeypatch):
    writes = run_main(monkeypatch, "success", [job("cuda", "success")], [issue(["cuda"])])
    assert "state=closed" in writes[-1]


def test_a_green_run_without_an_issue_does_nothing(monkeypatch):
    assert run_main(monkeypatch, "success", [job("cuda", "success")]) == []


def test_an_issue_somebody_else_opened_is_left_alone(monkeypatch):
    assert run_main(monkeypatch, "success", [job("cuda", "success")], [issue(["cuda"], "someone")]) == []


def test_a_workflow_that_did_not_start_opens_one_and_the_next_start_closes_it(monkeypatch):
    writes = run_main(monkeypatch, "startup_failure", [])
    assert alert.remembered(writes[0][4]) == [alert.NO_START]
    writes = run_main(monkeypatch, "success", [job("cuda", "success")], [issue([alert.NO_START])])
    assert "state=closed" in writes[-1]


def test_a_job_name_cannot_break_the_saved_list():
    names = ["a --> b", 'x "y" ]']
    assert alert.remembered(issue(names)["body"]) == names


def test_every_workflow_it_watches_exists():
    yaml = pytest.importorskip("yaml")
    folder = ROOT / ".github" / "workflows"
    names = {yaml.safe_load(p.read_text(encoding="utf-8"))["name"] for p in folder.glob("*.yml")}
    config = yaml.safe_load((folder / "alerts.yml").read_text(encoding="utf-8"))
    on = config.get("on", config.get(True))   # YAML 1.1 reads "on" as true
    assert set(on["workflow_run"]["workflows"]) <= names
