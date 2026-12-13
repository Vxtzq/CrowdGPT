#!/usr/bin/env python3
"""Local mirror of CI checks (see .github/workflows/checks.yml job 1).

Stdlib only. Missing tools SKIP locally; CI remains authoritative.
Usage: python scripts/check.py [--fast] [--fix] [--install-hooks] [--list] [--tests]
No args = full tier; --fast = pre-commit tier.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SHELL_SCRIPTS = [
    "install.sh",
    "docker/install-deps.sh",
    "docker/docker-entrypoint.sh",
    "docker/run.sh",
]
COMPOSE_INVOCATIONS = [
    ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.cuda.yml", "config", "-q"],
    ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.cuda-noruntime.yml", "config", "-q"],
    ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.rocm.yml", "config", "-q"],
    ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.xpu.yml", "config", "-q"],
    ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.cpu.yml", "config", "-q"],
    ["docker", "compose", "-f", "docker-compose.rocm-prebuilt.yml", "config", "-q"],
]

# argv is either a single command list, or a list of command lists (run in order).
CHECKS = [
    {"name": "py_compile", "tier": "fast", "tool": None, "required": True,
     "argv": [sys.executable, "-m", "py_compile"], "hint": "run with the project interpreter (python3.11 in CI)"},
    {"name": "yaml_parse", "tier": "fast", "tool": None, "required": False,
     "argv": [sys.executable, "-c", "import yaml"], "hint": "pip install pyyaml"},
    {"name": "shell_syntax", "tier": "fast", "tool": "bash", "required": False,
     "argv": [["bash", "-n", s] for s in SHELL_SCRIPTS],
     "hint": "install Git Bash or WSL on Windows"},
    {"name": "shellcheck", "tier": "fast", "tool": "shellcheck", "required": False,
     "argv": ["shellcheck"] + SHELL_SCRIPTS,
     "hint": "brew install shellcheck (macOS) / apt install shellcheck (Linux) / scoop install shellcheck (Windows)"},
    {"name": "pytest", "tier": "full", "tool": None, "required": False,
     "argv": [sys.executable, "-m", "pytest"],
     "hint": 'pip install fastapi uvicorn httpx pyyaml "opentelemetry-api<1.46" pytest pytest-xdist'},
    {"name": "pip_audit", "tier": "full", "tool": "pip-audit", "required": False,
     "argv": [["pip-audit", "-r", "requirements.txt"],
              ["pip-audit", "-r", "requirements_cuda.txt"],
              # requirements_directml.txt excluded (mirrors CI): torch-directml
              # hard-pins torch==2.4.1, whose 24 known CVEs have no fixed build.
              ["pip-audit", "-r", "requirements_rocm.txt"]],
     "hint": "pip install pip-audit==2.10.1"},
    {"name": "docker_compose_config", "tier": "full", "tool": "docker", "required": False,
     "argv": COMPOSE_INVOCATIONS,
     "hint": "install Docker Desktop (Windows/macOS) or docker-ce (Linux)"},
    {"name": "hadolint", "tier": "full", "tool": "hadolint", "required": False,
     "argv": [["hadolint", "Dockerfile"], ["hadolint", "docker/rocm-base.Dockerfile"]],
     "hint": "brew install hadolint (macOS) / see https://github.com/hadolint/hadolint (Linux/Windows)"},
    {"name": "trivy_fs", "tier": "full", "tool": "trivy", "required": False,
     "argv": ["trivy", "fs", "--severity", "HIGH,CRITICAL", "--exit-code", "1", "."],
     "hint": "see https://aquasecurity.github.io/trivy/ — CI is authoritative for this check"},
    {"name": "sign_verify", "tier": "full", "tool": None, "required": False,
     "argv": [sys.executable, "tools/sign_release.py", "verify"],
     "hint": "python tools/sign_release.py release (maintainer signing key required)"},
]


def _py_files(root):
    try:
        out = subprocess.run(
            ["git", "ls-files", "*.py"], cwd=root, capture_output=True, text=True, timeout=60,
        )
        if out.returncode == 0 and out.stdout.strip():
            return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return [str(p.relative_to(root)) for p in sorted(root.rglob("*.py"))
            if ".git" not in p.parts]


def _run_one(argv, root):
    proc = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=1800)
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output.strip()


def run_check(check, root=None, fix=False):
    """Run one CHECKS entry; return (status, output). Missing tool -> SKIP."""
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    name = check["name"]
    tool = check.get("tool")
    required = bool(check.get("required"))
    argv = check["argv"]
    hint = check.get("hint", "")

    if tool and not shutil.which(tool):
        return "SKIP", f"{tool} not found — install hint: {hint}"

    if name == "yaml_parse":
        try:
            import yaml  # noqa: F401
        except Exception:
            return "SKIP", f"pyyaml not importable — install hint: {hint}"
        files = sorted(root.glob(".github/workflows/*.yml"))
        renovate = root / "renovate.json"
        if renovate.exists():
            import json
            try:
                json.loads(renovate.read_text(encoding="utf-8"))
            except Exception as exc:
                return "FAIL", f"{renovate}: {exc}\nfix hint: {hint}"
        for f in files:
            try:
                yaml.safe_load(f.read_text(encoding="utf-8"))
            except Exception as exc:
                return "FAIL", f"{f}: {exc}\nfix hint: {hint}"
        return "PASS", f"parsed {len(files)} YAML file(s)"

    if name == "pytest":
        try:
            import pytest  # noqa: F401
        except Exception:
            return "SKIP", f"pytest not importable — install hint: {hint}"

    if name == "py_compile":
        files = _py_files(root)
        if not files:
            return "SKIP", "no .py files found"
        outputs = []
        for i in range(0, len(files), 100):
            cmd = [sys.executable, "-m", "py_compile"] + files[i:i + 100]
            code, out = _run_one(cmd, root)
            if code != 0:
                return "FAIL", f"command: {' '.join(cmd[:4])} <{len(files)} files>\n{out}\nfix hint: {hint}"
            if out:
                outputs.append(out)
        return "PASS", "\n".join(outputs)

    commands = argv if (argv and isinstance(argv[0], list)) else [argv]
    if name == "shell_syntax":
        commands = [c for c in commands if (root / c[2]).exists()]
        if not commands:
            return "SKIP", "no shell scripts present"
    # pip_audit: only audit requirement files that are present.
    if name == "pip_audit":
        commands = [c for c in commands if (root / c[2]).exists()]
    outputs = []
    for cmd in commands:
        code, out = _run_one(cmd, root)
        if code != 0:
            if name == "sign_verify" and sys.platform == "win32":
                warn = ("WARN sign_verify (Windows CRLF checkout can false-fail this "
                        "— CI on Linux is authoritative)")
                return "SKIP", f"{warn}\n{out}"
            return "FAIL", f"command: {' '.join(cmd)}\n{out}\nfix hint: {hint}"
        if out:
            outputs.append(out)
    return "PASS", "\n".join(outputs)


def _install_hooks(root):
    root = Path(root)
    try:
        proc = subprocess.run(
            ["git", "config", "core.hooksPath", ".githooks"],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
    except Exception as exc:
        print(str(exc))
        return 1
    if proc.returncode != 0:
        print(((proc.stdout or "") + (proc.stderr or "")).strip())
        return 1
    if sys.platform != "win32":
        for hook in ("pre-commit", "pre-push"):
            p = root / ".githooks" / hook
            if p.exists():
                os.chmod(p, 0o755)
    shown = subprocess.run(
        ["git", "config", "core.hooksPath"], cwd=root, capture_output=True, text=True, timeout=60,
    )
    print((shown.stdout or ".githooks").strip())
    return 0


def _ruff_fix(root):
    pyproject = root / "pyproject.toml"
    has_config = pyproject.exists() and "[tool.ruff]" in pyproject.read_text(encoding="utf-8", errors="ignore")
    if not shutil.which("ruff") or not has_config:
        print("SKIP ruff_fix (ruff or [tool.ruff] config absent — tracked by PR #260)")
        return
    files = _py_files(root)
    for cmd in (["ruff", "check", "--fix"] + files, ["ruff", "format"] + files):
        print(f"run: {' '.join(cmd[:3])} <{len(files)} files>")
        try:
            subprocess.run(cmd, cwd=root, timeout=600)
        except Exception as exc:
            print(f"ruff_fix: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local mirror of CI checks (CI is authoritative).")
    parser.add_argument("--fast", action="store_true", help="pre-commit tier only")
    parser.add_argument("--fix", action="store_true", help="run safe ruff autofixes (if configured), then checks")
    parser.add_argument("--install-hooks", action="store_true", help="git config core.hooksPath .githooks, then exit")
    parser.add_argument("--list", action="store_true", help="list checks and exit without running them")
    parser.add_argument("--tests", action="store_true", help="accepted for interface parity; client full tier already runs pytest")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent

    if args.install_hooks:
        return _install_hooks(root)

    if args.list:
        for c in CHECKS:
            tool = c.get("tool") or ("required" if c.get("required") else "-")
            print(f"{c['name']}\t{c['tier']}\t{tool}\t")
        return 0

    if args.fix:
        _ruff_fix(root)

    selected = [c for c in CHECKS if c["tier"] == "fast"] if args.fast else list(CHECKS)
    # --fix applies to the fast tier pre-checks; a full run fixes then runs everything.
    failed = False
    for check in selected:
        status, output = run_check(check, root, args.fix)
        print(f"{status} {check['name']}")
        if output:
            if status == "FAIL":
                print(output)
            elif status == "SKIP":
                print(output)
            elif "WARN" in output:
                print(output)
        if status == "FAIL":
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
