import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("check", ROOT / "scripts" / "check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_list_exits_zero_and_names_checks(capsys):
    mod = _load()
    assert mod.main(["--list"]) == 0
    out = capsys.readouterr().out
    for name in ("py_compile", "pip_audit", "sign_verify"):
        assert name in out


def test_missing_tool_is_skip():
    mod = _load()
    check = {"name": "t", "tier": "full", "tool": "__crowdgpt_missing_tool__",
             "required": False, "argv": ["__crowdgpt_missing_tool__"], "hint": "h"}
    status, _ = mod.run_check(check, ROOT, False)
    assert status == "SKIP"


def test_hooks_exist_and_call_check_py():
    for hook in ("pre-commit", "pre-push"):
        text = (ROOT / ".githooks" / hook).read_text(encoding="utf-8")
        assert "scripts/check.py" in text
