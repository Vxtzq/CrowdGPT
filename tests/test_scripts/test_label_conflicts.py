"""What .github/scripts/label_conflicts.py does with each open pull request."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "label_conflicts.py"
spec = importlib.util.spec_from_file_location("label_conflicts", SCRIPT)
label_conflicts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label_conflicts)

NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("mergeable, labels, draft, updated, steps", [
    ("CONFLICTING", [], False, "2026-12-31T00:00:00Z", ["label", "comment"]),
    ("CONFLICTING", ["conflicts"], False, "2026-12-31T00:00:00Z", []),
    ("CONFLICTING", [], True, "2026-12-31T00:00:00Z", ["label"]),
    ("CONFLICTING", [], False, "2026-12-01T00:00:00Z", ["label"]),
    ("MERGEABLE", ["conflicts"], False, "2026-12-31T00:00:00Z", ["unlabel"]),
    ("MERGEABLE", ["ci"], False, "2026-12-31T00:00:00Z", []),
    ("UNKNOWN", ["conflicts"], False, "2026-12-31T00:00:00Z", []),
])
def test_plan(mergeable, labels, draft, updated, steps):
    pr = {"mergeable": mergeable, "isDraft": draft, "updatedAt": updated,
          "labels": {"nodes": [{"name": name} for name in labels]}}
    assert label_conflicts.plan(pr, NOW) == steps
