"""How .github/scripts/label_areas.py reads labeler.yml and matches files."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "label_areas.py"
spec = importlib.util.spec_from_file_location("label_areas", SCRIPT)
label_areas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label_areas)


def test_the_real_config_reads():
    areas = label_areas.read_areas(label_areas.CONFIG.read_text(encoding="utf-8"))
    assert areas and all(areas.values())


def test_a_line_it_does_not_know_is_an_error():
    with pytest.raises(ValueError):
        label_areas.read_areas("ci:\n  - changed-files:\n      - all-globs-to-all-files:\n          - '.github/**'\n")


@pytest.mark.parametrize("glob, path, hit", [
    ("client.py", "client.py", True),
    ("client.py", "tests/client.py", False),
    ("docs/**", "docs/a/b.md", True),
    ("docs/**/*.html", "docs/index.html", True),
    ("docs/**/*.html", "docs/pt/install/index.html", True),
    ("docs/**/*.html", "docs/pt/install/index.md", False),
    ("requirements*.txt", "requirements_cuda.txt", True),
    ("requirements*.txt", "sub/requirements.txt", False),
    ("src/crowdgpt_server/anchor_*.py", "src/crowdgpt_server/anchor_state.py", True),
    ("src/crowdgpt_server/anchor_*.py", "src/crowdgpt_server/x/anchor_state.py", False),
    (".github/**", ".github/workflows/labels.yml", True),
    ("docs/CNAME", "docs/CNAMEx", False),
])
def test_globs_match_like_actions_labeler(glob, path, hit):
    assert bool(label_areas.glob_regex(glob).match(path)) is hit


def test_labels_for():
    areas = {"ci": [".github/**", "scripts/**"], "docker": ["docker/**"], "installer": ["install.sh"]}
    assert label_areas.labels_for(["docker/Dockerfile", "scripts/x.py"], areas) == ["ci", "docker"]
    assert label_areas.labels_for([], areas) == []


def test_main_preserves_spaces_in_changed_file_paths(monkeypatch):
    calls = []

    def fake_gh(*args):
        calls.append(args)
        if args[0] == "graphql":
            return '[{"data":{"repository":{"pullRequests":{"nodes":[{"number":42,"labels":{"nodes":[]}}]}}}}]'
        if args[0] == "repos/o/r/pulls/42/files":
            return "docs/my guide.md\nscripts/run helper.py\n"
        return ""

    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("DRY_RUN", "0")
    monkeypatch.setattr(label_areas, "gh", fake_gh)
    monkeypatch.setattr(label_areas, "read_areas", lambda _t: {"docs": ["docs/**/*.md"], "ci": ["scripts/**/*.py"]})
    label_areas.main()
    label_posts = [c for c in calls if c[0] == "repos/o/r/issues/42/labels"]
    assert len(label_posts) == 1
    assert "labels[]=docs" in label_posts[0] and "labels[]=ci" in label_posts[0]


def test_it_starts_with_a_workflow_that_exists():
    yaml = pytest.importorskip("yaml")
    folder = SCRIPT.parents[1] / "workflows"
    names = {yaml.safe_load(f.read_text(encoding="utf-8"))["name"] for f in folder.glob("*.yml")}
    config = yaml.safe_load((folder / "labels.yml").read_text(encoding="utf-8"))
    on = config.get("on", config.get(True))   # YAML 1.1 reads "on" as true
    assert set(on["workflow_run"]["workflows"]) <= names
