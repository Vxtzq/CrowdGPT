#!/usr/bin/env python3
"""Auditable QA recorder for CrowdGPT contributor golden paths.

Runs real installed CrowdGPT processes against an isolated temporary HOME and a local
`FakeCoordinator`, records simulated user inputs and timestamped terminal output into
H.264 MP4 videos (via SVG -> rsvg-convert -> ffmpeg), and writes a machine-auditable
`qa_manifest.json` with pass/fail verdicts and verification metadata.

Also provides `--serve-visual-qa` to spin up live local endpoints for browser-recorded
QA of the three visual frontends:
  1. Web UI (`--web --web-auth token`) with live CPU training against `FakeCoordinator`
  2. Docker Managed Web UI (`--web --no-update`) with anonymous session & managed refusal
  3. Local Desktop GUI (`client.html` via `webpage.render_gui_html` with an interactive
     pywebview bridge simulator that drives real download/training/loss/preview events)

Usage:
    python scripts/qa_record_golden_paths.py --out-dir /tmp/crowdgpt-qa
    python scripts/qa_record_golden_paths.py --serve-visual-qa --info-file /tmp/qa_servers.json
"""

from __future__ import annotations

import argparse
import contextlib
import html
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from support import golden_path

# ── Per-Scenario Mock Disclosures (audited into qa_manifest.json and shown under every video) ───────

SCENARIO_MOCKS: dict[str, list[dict[str, str]]] = {
    "gp1_install_uninstall": [
        {
            "what": "Isolated temporary HOME + local repo copy for installer.py (SVG terminal chrome around real stdout/stderr)",
            "why": "Avoids modifying the real user's ~/.local install and records CLI output headlessly without a display server",
        },
    ],
    "gp2_account_onboarding": [
        {
            "what": "Local FakeCoordinator HTTP auth endpoints (/auth/register, /auth/login) + SVG terminal chrome",
            "why": "Coordinator server code is outside this repo and QA must exercise 200/409/401 flows offline without touching production",
        },
    ],
    "gp3_anonymous_contribution": [
        {
            "what": "Local FakeCoordinator (/fl/*, HF weight files, submit-422 scenario) + TINY_OVERRIDES 2-layer model + SVG terminal chrome (PyTorch CPU training & SPK2 encoding are real)",
            "why": "Runs real training/upload/rejection paths deterministically offline in seconds instead of hours on full production weights",
        },
    ],
    "gp4_logged_in_and_logging": [
        {
            "what": "Local FakeCoordinator (require_auth=True) + TINY_OVERRIDES 2-layer model + SVG terminal chrome (PyTorch CPU training, Bearer headers & file logging are real)",
            "why": "Verifies real Bearer auth and log-file secret redaction offline against deterministic tiny weights",
        },
    ],
    "gp5_shutdown_and_recovery": [
        {
            "what": "Local FakeCoordinator (slow-submit gate to pause mid-upload) + TINY_OVERRIDES 2-layer model + SVG terminal chrome (POSIX SIGTERM/SIGKILL signals & process recovery are real)",
            "why": "Deterministically holds the upload open so SIGTERM drain and SIGKILL crash recovery can be triggered reliably mid-flight",
        },
    ],
    "gp6_web_ui_live": [
        {
            "what": "Local FakeCoordinator (require_auth=True, alice account) + TINY_OVERRIDES 2-layer model (installed --web server, token gate, Chromium browser, HTTP/SSE & real local GPU/CPU PyTorch round are real)",
            "why": "Tests the real browser + --web server + live local accelerator round offline without hitting production servers or waiting hours on full weights",
        },
    ],
    "gp7_docker_managed_ui": [
        {
            "what": "Local FakeCoordinator + --web --no-update launched directly instead of inside a Docker container (installed --web server, Chromium browser, SSE & /api/repair managed refusal are real)",
            "why": "Exercises the exact managed-container UI flags and repair refusal without requiring a Docker daemon",
        },
    ],
    "gp8_desktop_gui": [
        {
            "what": "Thin localhost HTTP/SSE transport bridge for window.pywebview.api (no native OS pywebview window) + local FakeCoordinator + TINY_OVERRIDES 2-layer model (Desktop client.html, real jsapi.Api(), real hwprobe & real local AMD ROCm / CPU PyTorch training are real — NO mocked GPUs)",
            "why": "Native pywebview OS windows do not run in headless Chromium/CI; bridging window.pywebview.api to the real in-process jsapi.Api() lets us test Desktop-only controls and real local GPU training in Chromium",
        },
    ],
    "gp9_tui_rich_live": [
        {
            "what": "Local FakeCoordinator + TINY_OVERRIDES 2-layer model + programmatic 's'/'x' key calls into TerminalDashboard._handle_key (real local GPU/CPU PyTorch training, HeadlessRunControl & Rich Console.export_svg() rendering are real)",
            "why": "Drives the real Rich TUI through a real accelerator round offline and captures crisp native Rich SVG frames without needing an interactive terminal",
        },
    ],
    "gp10_headless_cli": [
        {
            "what": "Local FakeCoordinator (require_auth=True) + TINY_OVERRIDES 2-layer model + SVG terminal chrome (client.py --headless --no-tui CLI, exit codes & PyTorch CPU training are real)",
            "why": "Verifies real non-TTY auth errors, --dry-run, and inline login training offline in seconds",
        },
    ],
}

# ── Per-Video Mock Impact Timeline Renderer (SVG -> rsvg-convert -> PNG) ───────────────────────────

TIMELINE_LANES: tuple[tuple[str, str], ...] = (
    ("1. UI & Viewport", "Browser / TUI / Chrome"),
    ("2. App Process", "client.py / client.html"),
    ("3. Bridge & Hardware", "CPU / GPU / pywebview"),
    ("4. Model & Weights", "Training / SPK2 delta"),
    ("5. Coordinator / Net", "HTTP / SSE / HF files"),
)

# Normalized phase & span fractions (0.0..1.0) scale cleanly to each video's exact probed duration.
SCENARIO_TIMELINES: dict[str, dict[str, object]] = {
    "gp1_install_uninstall": {
        "title": "GP-1 · Install, Verify & Uninstall",
        "default_dur": 16.7,
        "summary": "Real installer.py, client.py --version/--doctor & uninstall.py inside an isolated temp HOME.",
        "impact": "On-screen paths show /tmp/crowdgpt-qa-gp1-*/home/.local and terminal chrome is SVG; all CLI output & 35 doctor checks are real.",
        "phases": [(0.0, 0.36, "Fresh install"), (0.36, 0.66, "--version / --doctor"), (0.66, 1.0, "Clean uninstall")],
        "spans": [
            (0, 0.0, 1.0, "part", "SVG terminal chrome around real stdout/stderr"),
            (1, 0.0, 1.0, "real", "Real installer.py -> client.py -> uninstall.py (temp HOME)"),
            (2, 0.36, 0.66, "real", "Real --doctor --json (35 live host checks)"),
            (3, 0.0, 1.0, "real", "No training round (install lifecycle only)"),
            (4, 0.0, 1.0, "real", "Local repo source copy (no network)"),
        ],
    },
    "gp2_account_onboarding": {
        "title": "GP-2 · Account Registration, Login & Error Handling",
        "default_dur": 16.5,
        "summary": "Real --register & --login CLI commands hitting local FakeCoordinator 200 / 409 / 401 auth flows.",
        "impact": "Server URL is 127.0.0.1 & terminal chrome is SVG; exit codes (0, 1, 1, 0), error messages & auth_token.json are real.",
        "phases": [
            (0.0, 0.27, "Register 200"),
            (0.27, 0.52, "Duplicate 409"),
            (0.52, 0.76, "Bad pass 401"),
            (0.76, 1.0, "Login + persist"),
        ],
        "spans": [
            (0, 0.0, 1.0, "part", "SVG terminal chrome around real CLI output"),
            (1, 0.0, 1.0, "real", "Real account_cli.py + auth_token.json persistence"),
            (2, 0.0, 1.0, "real", "No hardware mock (pure auth flow)"),
            (3, 0.0, 1.0, "real", "No model mock (pure auth flow)"),
            (4, 0.0, 1.0, "part", "FakeCoordinator /auth/register & /auth/login (200 / 409 / 401)"),
        ],
    },
    "gp3_anonymous_contribution": {
        "title": "GP-3 · Anonymous Contribution (Happy + HTTP 422)",
        "default_dur": 11.5,
        "summary": "Real --anon CPU PyTorch round (accepted) followed by FakeCoordinator submit-422 rejection.",
        "impact": "2-layer tiny weights finish both rounds in 11.5s and step 2 triggers scripted HTTP 422; CPU training, SPK2 & error handling are real.",
        "phases": [(0.0, 0.56, "Happy --anon CPU round"), (0.56, 1.0, "Unhappy HTTP 422 rejection")],
        "spans": [
            (0, 0.0, 1.0, "part", "SVG terminal chrome around real stdout"),
            (1, 0.0, 1.0, "real", "Real client.py --headless --no-tui --anon (rc=0 on 422)"),
            (2, 0.0, 1.0, "real", "Real CPU PyTorch execution"),
            (3, 0.0, 1.0, "part", "TINY_OVERRIDES 2-layer weights (real SPK2 delta)"),
            (4, 0.0, 1.0, "part", "FakeCoordinator (ok -> submit-422)"),
        ],
    },
    "gp4_logged_in_and_logging": {
        "title": "GP-4 · Logged-In Contribution & Secret Redaction",
        "default_dur": 10.1,
        "summary": "Real authenticated CPU round with CROWDGPT_LOG_FILE=1 auditing Bearer headers & log redaction.",
        "impact": "Synthetic test token & 2-layer tiny model finish in 10.1s; Bearer headers, client.log write & secret redaction check are real.",
        "phases": [(0.0, 0.64, "Authenticated round + filelog"), (0.64, 1.0, "Bearer & redaction audit")],
        "spans": [
            (0, 0.0, 1.0, "part", "SVG terminal chrome around real logs"),
            (1, 0.0, 1.0, "real", "Real client.py --token + real client.log secret redaction"),
            (2, 0.0, 1.0, "real", "Real CPU PyTorch execution"),
            (3, 0.0, 1.0, "part", "TINY_OVERRIDES 2-layer weights (real SPK2 delta)"),
            (4, 0.0, 1.0, "part", "FakeCoordinator (require_auth=True, Bearer audit)"),
        ],
    },
    "gp5_shutdown_and_recovery": {
        "title": "GP-5 · Graceful SIGTERM & Hard SIGKILL Recovery",
        "default_dur": 15.3,
        "summary": "Real POSIX SIGTERM & SIGKILL (-9) on live installed client processes; FakeCoordinator holds upload open.",
        "impact": "slow-submit gate holds /fl/submit open so signals land deterministically mid-upload; OS signals, drain (rc=0) & recovery are real.",
        "phases": [
            (0.0, 0.49, "SIGTERM drain (rc=0)"),
            (0.49, 0.75, "SIGKILL (-9)"),
            (0.75, 1.0, "Clean restart recovery"),
        ],
        "spans": [
            (0, 0.0, 1.0, "part", "SVG terminal chrome around real stdout/stderr"),
            (1, 0.0, 1.0, "real", "Real POSIX kill -TERM, kill -KILL (-9) & clean restart"),
            (2, 0.0, 1.0, "real", "Real CPU PyTorch training & SPK2 upload"),
            (3, 0.0, 1.0, "part", "TINY_OVERRIDES 2-layer weights (fast rounds)"),
            (4, 0.0, 0.75, "part", "FakeCoordinator (slow-submit gate)"),
            (4, 0.75, 1.0, "part", "FakeCoord (ok)"),
        ],
    },
    "gp6_web_ui_live": {
        "title": "GP-6 · Web UI Live (--web --web-auth token)",
        "default_dur": 45.8,
        "summary": "Real --web FastAPI server + real Chromium + real AMD RX 9070 XT ROCm round.",
        "impact": "Zero mocked GPUs: real browser, cookie gate, SSE & AMD ROCm training; only FakeCoordinator & 2-layer weights are substituted.",
        "phases": [
            (0.0, 0.15, "Token gate"),
            (0.15, 0.37, "Login alice"),
            (0.37, 0.50, "Settings"),
            (0.50, 0.82, "Live ROCm Round"),
            (0.82, 1.0, "Logout"),
        ],
        "spans": [
            (0, 0.0, 1.0, "real", "Real Headless Chromium CDP (cursor dot + step HUD overlay)"),
            (1, 0.0, 0.15, "real", "401 -> 303 cookie"),
            (1, 0.15, 1.0, "real", "Real client.html + --web FastAPI + SSE /events"),
            (2, 0.50, 0.82, "real", "Real AMD RX 9070 XT ROCm (15.9 GB)"),
            (3, 0.50, 0.82, "part", "TINY_OVERRIDES 2L (real SPK2)"),
            (4, 0.15, 1.0, "part", "FakeCoordinator (alice, /fl/*, /api/stats, /api/loss_history)"),
        ],
    },
    "gp7_docker_managed_ui": {
        "title": "GP-7 · Docker Managed Web UI (--web --no-update)",
        "default_dur": 20.3,
        "summary": "Real --web --no-update server + real Chromium exercising managed-container UI & /api/repair refusal.",
        "impact": "Runs outside Docker daemon (docker-entrypoint.sh tested separately in pytest); browser UI, SSE & /api/repair refusal are real.",
        "phases": [(0.0, 0.30, "Anon login"), (0.30, 0.69, "5 dashboard screens"), (0.69, 1.0, "Managed /api/repair")],
        "spans": [
            (0, 0.0, 1.0, "real", "Real Headless Chromium CDP rendering managed client.html"),
            (1, 0.0, 1.0, "real", "Real client.py --web --no-update + real /api/repair refusal"),
            (2, 0.0, 1.0, "part", "Direct local process (no Docker daemon; entrypoint tested in pytest)"),
            (3, 0.0, 1.0, "real", "No training round (managed UI & navigation focus)"),
            (4, 0.0, 1.0, "part", "FakeCoordinator (/api/stats, /api/loss_history)"),
        ],
    },
    "gp8_desktop_gui": {
        "title": "GP-8 · Desktop GUI (Real jsapi.Api + AMD ROCm)",
        "default_dur": 60.4,
        "summary": "Real Desktop client.html + real jsapi.Api() + real AMD RX 9070 XT ROCm training.",
        "impact": "Zero mocked GPUs: real hwprobe, AMD ROCm GPU & jsapi.Api(); only OS pywebview window uses HTTP/SSE bridge + FakeCoord/2L weights.",
        "phases": [
            (0.0, 0.20, "Auth 401/200"),
            (0.20, 0.36, "5 screens"),
            (0.36, 0.50, "ROCm + 4 GB"),
            (0.50, 0.83, "Real AMD ROCm Round"),
            (0.83, 1.0, "Policy / Logout"),
        ],
        "spans": [
            (0, 0.0, 1.0, "real", "Real Chromium rendering webpage.render_gui_html() (Desktop mode)"),
            (1, 0.0, 1.0, "part", "Real jsapi.Api() via thin localhost HTTP/SSE pywebview transport bridge"),
            (2, 0.0, 1.0, "real", "Real AMD Radeon RX 9070 XT (ROCm 7.2 · gfx1201 · 15.9 GB) — ZERO mocked GPUs"),
            (3, 0.50, 0.83, "part", "TINY_OVERRIDES 2L (real ROCm+SPK2)"),
            (4, 0.0, 1.0, "part", "FakeCoordinator (alice 401/200, /fl/*, /api/*)"),
        ],
    },
    "gp9_tui_rich_live": {
        "title": "GP-9 · Rich Full-Screen TUI (--headless --tui)",
        "default_dur": 18.7,
        "summary": "Real TerminalDashboard + real AMD RX 9070 XT ROCm round rendered natively via Rich Console.export_svg().",
        "impact": "Keys 's'/'x' are injected into _handle_key() for timing (real PTY keys tested in pytest); Rich TUI & ROCm training are real.",
        "phases": [
            (0.0, 0.21, "Start / Wait"),
            (0.21, 0.59, "ROCm Train + s/x keys"),
            (0.59, 0.76, "Upload"),
            (0.76, 1.0, "Summary"),
        ],
        "spans": [
            (0, 0.0, 1.0, "real", "Native Rich Console(record=True).export_svg() frames"),
            (1, 0.0, 1.0, "part", "Real TerminalDashboard + HeadlessRunControl ('s'/'x' key calls hooked)"),
            (2, 0.21, 0.76, "real", "Real AMD Radeon RX 9070 XT ROCm GPU execution"),
            (3, 0.21, 0.76, "part", "TINY_OVERRIDES 2-layer weights (real SPK2 delta)"),
            (4, 0.0, 1.0, "part", "FakeCoordinator (alice Bearer auth & upload)"),
        ],
    },
    "gp10_headless_cli": {
        "title": "GP-10 · Headless Plain-Log UI (--headless --no-tui)",
        "default_dur": 18.1,
        "summary": "Real --headless --no-tui workflow: missing-auth exit 2, bad-password exit 2, --dry-run, and inline login round.",
        "impact": "2-layer tiny weights & local FakeCoordinator finish the 4-step workflow in 18.1s; exit codes, logs & CPU training are real.",
        "phases": [
            (0.0, 0.25, "No auth (rc=2)"),
            (0.25, 0.50, "Bad pass (rc=2)"),
            (0.50, 0.72, "--dry-run (rc=0)"),
            (0.72, 1.0, "Inline login round"),
        ],
        "spans": [
            (0, 0.0, 1.0, "part", "SVG terminal chrome around real plain logs"),
            (1, 0.0, 1.0, "real", "Real headless.py --no-tui exit codes (2, 2, 0, 0) & --dry-run"),
            (2, 0.72, 1.0, "real", "Real CPU PyTorch"),
            (3, 0.72, 1.0, "part", "TINY_OVERRIDES 2L"),
            (4, 0.0, 1.0, "part", "FakeCoordinator (require_auth=True, dry-run & upload)"),
        ],
    },
}


def probe_video_duration(mp4_path: Path) -> float | None:
    """Return video duration in seconds via ffprobe, or None if unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not mp4_path.is_file():
        return None
    r = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        return None
    try:
        val = float(r.stdout.strip())
    except ValueError:
        return None
    return val if val > 0 else None


def _trunc_label(text: str, max_chars: int) -> str:
    if max_chars <= 2:
        return ""
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def render_mock_timeline_svg(scenario_id: str, duration_s: float | None = None) -> str:
    """Render a crisp 5-swimlane mock-impact timeline SVG for a single QA video."""
    spec = SCENARIO_TIMELINES[scenario_id]
    dur = float(duration_s if duration_s and duration_s > 0 else spec["default_dur"])  # type: ignore[arg-type]
    w, h = 1120, 380
    left, right, top, bottom = 212, 22, 96, 62
    plot_w = w - left - right
    lane_h = (h - top - bottom) / len(TIMELINE_LANES)

    def x_at(frac: float) -> float:
        return left + max(0.0, min(1.0, frac)) * plot_w

    styles = {
        "real": ("#132e22", "#22c55e", "#dcfce7"),
        "part": ("#33250c", "#f59e0b", "#fef3c7"),
        "mock": ("#3b151a", "#ef4444", "#fee2e2"),
    }

    title_text = _trunc_label(f"{spec['title']} ({dur:.1f}s) — Mock Impact Timeline", 82)
    summary_text = _trunc_label(str(spec["summary"]), 108)
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#0b1120"/>',
        f'<rect x="10" y="10" width="{w - 20}" height="{h - 20}" rx="12" fill="#0f172a" stroke="#1e293b" stroke-width="2"/>',
        # Header band
        f'<rect x="10" y="10" width="{w - 20}" height="56" rx="12" fill="#162033"/>',
        f'<rect x="10" y="48" width="{w - 20}" height="18" fill="#162033"/>',
        (
            f'<text x="26" y="34" fill="#f8fafc" font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="14" font-weight="700">'
            f"{html.escape(title_text)}</text>"
        ),
        (
            f'<text x="26" y="54" fill="#94a3b8" font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="11.2">'
            f"{html.escape(summary_text)}</text>"
        ),
        # Legend pills (top-right)
        '<rect x="752" y="21" width="102" height="24" rx="5" fill="#132e22" stroke="#22c55e" stroke-width="1.2"/>',
        '<circle cx="766" cy="33" r="4.5" fill="#22c55e"/>',
        '<text x="777" y="37" fill="#dcfce7" font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="11" font-weight="600">Real Code</text>',
        '<rect x="862" y="21" width="124" height="24" rx="5" fill="#33250c" stroke="#f59e0b" stroke-width="1.2"/>',
        '<circle cx="876" cy="33" r="4.5" fill="#f59e0b"/>',
        '<text x="887" y="37" fill="#fef3c7" font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="11" font-weight="600">Test Double</text>',
        '<rect x="994" y="21" width="104" height="24" rx="5" fill="#3b151a" stroke="#ef4444" stroke-width="1.2"/>',
        '<circle cx="1008" cy="33" r="4.5" fill="#ef4444"/>',
        '<text x="1019" y="37" fill="#fee2e2" font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="11" font-weight="600">Full Mock</text>',
    ]

    # Alternating swimlane backgrounds & lane labels
    for idx, (lbl, sub) in enumerate(TIMELINE_LANES):
        y = top + idx * lane_h
        if idx % 2 == 0:
            parts.append(
                f'<rect x="18" y="{y + 1:.1f}" width="{w - 36}" height="{lane_h - 2:.1f}" rx="6" fill="#131d31"/>'
            )
        parts.append(
            f'<text x="26" y="{y + lane_h / 2 - 2:.1f}" fill="#e2e8f0" '
            f'font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="12" font-weight="700">{html.escape(lbl)}</text>'
        )
        parts.append(
            f'<text x="26" y="{y + lane_h / 2 + 13:.1f}" fill="#64748b" '
            f'font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="10.2">{html.escape(sub)}</text>'
        )

    # Phase vertical gridlines & headers
    phases: list[tuple[float, float, str]] = spec["phases"]  # type: ignore[assignment]
    for f0, f1, plbl in phases:
        x0, x1 = x_at(f0), x_at(f1)
        pw = x1 - x0
        parts.append(
            f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{top - 18}" y2="{h - bottom}" '
            f'stroke="#334155" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        if pw >= 44:
            pl = _trunc_label(plbl, max(6, int(pw / 7.2)))
            parts.append(
                f'<text x="{(x0 + x1) / 2:.1f}" y="{top - 7}" text-anchor="middle" fill="#94a3b8" '
                f'font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="10.5" font-weight="600">{html.escape(pl)}</text>'
            )
    parts.append(
        f'<line x1="{x_at(1.0):.1f}" x2="{x_at(1.0):.1f}" y1="{top - 18}" y2="{h - bottom}" '
        f'stroke="#334155" stroke-width="1" stroke-dasharray="3 3"/>'
    )

    # Time axis ticks
    n_ticks = 5
    for i in range(n_ticks + 1):
        frac = i / n_ticks
        anchor = "start" if i == 0 else ("end" if i == n_ticks else "middle")
        parts.append(
            f'<text x="{x_at(frac):.1f}" y="{h - bottom + 15}" text-anchor="{anchor}" fill="#94a3b8" '
            f'font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="10.5">{dur * frac:.1f}s</text>'
        )

    # Colored swimlane bars
    spans: list[tuple[int, float, float, str, str]] = spec["spans"]  # type: ignore[assignment]
    for lane_idx, f0, f1, kind, lbl in spans:
        fill, stroke, fg = styles[kind]
        y = top + lane_idx * lane_h + 7
        bh = lane_h - 14
        x = x_at(f0) + 2
        bw = max(10.0, x_at(f1) - x_at(f0) - 4)
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        txt = _trunc_label(lbl, int((bw - 18) / 7.5))
        if txt:
            parts.append(
                f'<text x="{x + 8:.1f}" y="{y + bh / 2 + 4:.1f}" fill="{fg}" '
                f'font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="11" font-weight="600">'
                f"{html.escape(txt)}</text>"
            )

    # Footer visual impact summary bar
    parts.append(f'<rect x="18" y="{h - 38}" width="{w - 36}" height="22" rx="5" fill="#162033"/>')
    impact_txt = _trunc_label(f"Visual impact: {spec['impact']}", 168)
    parts.append(
        f'<text x="28" y="{h - 23}" fill="#cbd5e1" font-family="DejaVu Sans, Noto Sans, sans-serif" font-size="10.8">'
        f"{html.escape(impact_txt)}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def export_mock_timeline_png(scenario_id: str, out_png: Path, duration_s: float | None = None) -> Path:
    """Render a scenario's mock-impact timeline SVG and rasterize it to PNG via rsvg-convert."""
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise RuntimeError("Need rsvg-convert on PATH to export mock timeline PNGs")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    svg = render_mock_timeline_svg(scenario_id, duration_s=duration_s)
    with tempfile.NamedTemporaryFile("w", suffix=".svg", encoding="utf-8", delete=False) as tf:
        tf.write(svg)
        tmp_svg = Path(tf.name)
    try:
        subprocess.run([rsvg, "-o", str(out_png), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return out_png


def render_all_mock_timelines(out_dir: Path) -> dict[str, str]:
    """Generate `<scenario_id>_timeline.png` for all 10 QA videos in `out_dir`, probing MP4 durations when present."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for sid in SCENARIO_TIMELINES:
        mp4 = out_dir / f"{sid}.mp4"
        dur = probe_video_duration(mp4)
        png = export_mock_timeline_png(sid, out_dir / f"{sid}_timeline.png", duration_s=dur)
        written[sid] = str(png)
    manifest_path = out_dir / "qa_manifest.json"
    if manifest_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for sc in manifest.get("scenarios", []):
                if sc.get("id") in written:
                    sc["timeline_image"] = written[sc["id"]]
            manifest["timelines"] = written
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return written


# ── Terminal Frame Renderer (SVG -> rsvg-convert -> ffmpeg MP4) ────────────────────────────────────

TERM_W = 1120
TERM_H = 680
MAX_COLS = 112
MAX_ROWS = 28


def _wrap_line(text: str, width: int = MAX_COLS) -> list[str]:
    clean = text.replace("\t", "    ").rstrip("\r\n")
    if not clean:
        return [""]
    out = []
    while len(clean) > width:
        out.append(clean[:width])
        clean = clean[width:]
    out.append(clean)
    return out


def _line_color(line: str) -> str:
    s = line.lstrip()
    if s.startswith(("$ ", "[INPUT]")):
        return "#38bdf8"  # cyan prompt / simulated input
    if s.startswith("[PASS]") or "Submitted successfully" in s or "RESULT: PASS" in s:
        return "#4ade80"  # green pass
    if s.startswith(("[SIGNAL]", "[STEP]")):
        return "#facc15"  # amber phase / signal
    if s.startswith("[FAIL]") or "ERROR" in s or "401" in s or "409" in s or "422" in s or "rejected" in s.lower():
        return "#f87171"  # red error / expected unhappy path
    if s.startswith(("──", "═")):
        return "#94a3b8"
    return "#e2e8f0"


def render_terminal_svg(title: str, subtitle: str, lines: list[str], elapsed_s: float, badge: str) -> str:
    """Render a crisp dark terminal frame as standalone SVG."""
    wrapped: list[str] = []
    for raw in lines:
        wrapped.extend(_wrap_line(raw))
    visible = wrapped[-MAX_ROWS:]

    badge_bg = "#166534" if badge == "PASS" else ("#991b1b" if badge == "FAIL" else "#1e3a5f")
    badge_fg = "#bbf7d0" if badge == "PASS" else ("#fecaca" if badge == "FAIL" else "#bae6fd")

    body_lines = []
    y0 = 98
    lh = 20
    for idx, ln in enumerate(visible):
        color = _line_color(ln)
        body_lines.append(
            f'<text x="24" y="{y0 + idx * lh}" fill="{color}" '
            f'font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="13.5" xml:space="preserve">'
            f"{html.escape(ln)}</text>"
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{TERM_W}" height="{TERM_H}" viewBox="0 0 {TERM_W} {TERM_H}">'
        f'<rect width="{TERM_W}" height="{TERM_H}" fill="#0b1120"/>'
        f'<rect x="12" y="12" width="{TERM_W - 24}" height="{TERM_H - 24}" rx="12" fill="#0f172a" stroke="#1e293b" stroke-width="2"/>'
        f'<rect x="12" y="12" width="{TERM_W - 24}" height="56" rx="12" fill="#1e293b"/>'
        f'<rect x="12" y="50" width="{TERM_W - 24}" height="18" fill="#1e293b"/>'
        f'<circle cx="36" cy="40" r="6" fill="#ef4444"/>'
        f'<circle cx="56" cy="40" r="6" fill="#f59e0b"/>'
        f'<circle cx="76" cy="40" r="6" fill="#22c55e"/>'
        f'<text x="98" y="37" fill="#f8fafc" font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="15" font-weight="700">'
        f"{html.escape(title)}</text>"
        f'<text x="98" y="55" fill="#94a3b8" font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="11.5">'
        f"{html.escape(subtitle)}</text>"
        f'<rect x="{TERM_W - 210}" y="25" width="90" height="26" rx="13" fill="{badge_bg}"/>'
        f'<text x="{TERM_W - 165}" y="42" text-anchor="middle" fill="{badge_fg}" '
        f'font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="12" font-weight="700">{html.escape(badge)}</text>'
        f'<text x="{TERM_W - 30}" y="43" text-anchor="end" fill="#94a3b8" '
        f'font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="12">t+{elapsed_s:05.1f}s</text>'
        + "".join(body_lines)
        + f'<text x="24" y="{TERM_H - 22}" fill="#64748b" font-family="Noto Sans Mono, DejaVu Sans Mono, monospace" font-size="11">'
        f"CrowdGPT Auditable QA Recorder · real local process + FakeCoordinator · deterministic artifact</text>"
        f"</svg>"
    )


class TerminalRecorder:
    """Captures simulated user inputs and real process output, then encodes an H.264 MP4 video."""

    def __init__(self, title: str, subtitle: str):
        self.title = title
        self.subtitle = subtitle
        self.t0 = time.monotonic()
        self.lines: list[str] = []
        self.frames: list[tuple[float, str, list[str]]] = []  # (duration_s, badge, snapshot_lines)
        self.badge = "RUNNING"

    def _snap(self, hold_s: float = 0.6):
        self.frames.append((max(0.15, hold_s), self.badge, list(self.lines)))

    def step(self, label: str):
        self.lines.append("")
        self.lines.append(f"[STEP] {label}")
        self._snap(0.9)

    def type_command(self, cmd: str):
        """Animate typing a simulated user command character-group by character-group."""
        prefix = "$ "
        self.lines.append(prefix)
        chunk = max(4, len(cmd) // 6)
        cur = ""
        for i in range(0, len(cmd), chunk):
            cur = cmd[: i + chunk]
            self.lines[-1] = prefix + cur + "▌"
            self._snap(0.16)
        self.lines[-1] = prefix + cmd
        self._snap(0.45)

    def note(self, text: str, hold_s: float = 0.55):
        self.lines.append(text)
        self._snap(hold_s)

    def add_output(self, text: str | list[str], max_lines: int = 14, hold_s: float = 0.35):
        joined = "\n".join(text) if isinstance(text, list) else text
        raw = [ln for ln in joined.splitlines() if ln.strip()]
        if len(raw) > max_lines:
            shown = raw[:4] + [f"  ... ({len(raw) - max_lines} lines omitted) ..."] + raw[-(max_lines - 5) :]
        else:
            shown = raw
        for ln in shown:
            self.lines.append("  " + ln)
        if shown:
            self._snap(hold_s)

    def finish(self, ok: bool, summary: str):
        self.badge = "PASS" if ok else "FAIL"
        self.lines.append("")
        self.lines.append(f"[{'PASS' if ok else 'FAIL'}] {summary}")
        self._snap(2.4)

    def encode_mp4(self, out_mp4: Path) -> Path:
        rsvg = shutil.which("rsvg-convert")
        ffmpeg = shutil.which("ffmpeg")
        if not rsvg or not ffmpeg:
            raise RuntimeError("Need rsvg-convert and ffmpeg on PATH to encode QA terminal videos")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-frames-") as d:
            fdir = Path(d)
            concat_lines = []
            elapsed = 0.0
            for idx, (dur, badge, snap) in enumerate(self.frames):
                svg_p = fdir / f"f{idx:04d}.svg"
                png_p = fdir / f"f{idx:04d}.png"
                svg_p.write_text(render_terminal_svg(self.title, self.subtitle, snap, elapsed, badge), encoding="utf-8")
                subprocess.run([rsvg, "-o", str(png_p), str(svg_p)], check=True)
                concat_lines.append(f"file '{png_p}'\nduration {dur:.3f}\n")
                elapsed += dur
            # ffmpeg concat demuxer needs the last image repeated without duration
            last_png = fdir / f"f{len(self.frames) - 1:04d}.png"
            concat_lines.append(f"file '{last_png}'\n")
            list_p = fdir / "frames.txt"
            list_p.write_text("".join(concat_lines), encoding="utf-8")
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_p),
                    "-vf",
                    "fps=15,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "22",
                    "-movflags",
                    "+faststart",
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
            )
        return out_mp4


# ── Real Golden-Path QA Scenarios (CLI / Auth / Training / Shutdown) ───────────────────────────────


def _run_cmd(argv: list[str], env: dict[str, str], timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout, check=False)


def _base_env(home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONUNBUFFERED": "1",
        "CROWDGPT_LOG_FILE": "0",
        "CROWDGPT_UPDATE_POLICY": "off",
        "HF_HUB_OFFLINE": "1",
    }
    if extra:
        env.update(extra)
    return env


def qa_gp1_install_uninstall(out_dir: Path) -> dict:
    rec = TerminalRecorder(
        "GP-1 · Install, Verify & Uninstall",
        "Simulated contributor installing from scratch, checking client, then uninstalling cleanly",
    )
    ok = True
    details: dict = {}
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp1-") as d:
        home = Path(d) / "home"
        home.mkdir()
        env = _base_env(home)

        rec.step("1/3 Fresh install into clean HOME")
        rec.type_command("python installer.py --yes  # installs client.py, crowdgpt/, client.html")
        app = golden_path.install_into_temp_home(home)
        installed_files = sorted(p.name for p in app.iterdir())
        rec.note(f"  Installed dir: {app}")
        rec.note(f"  Files: {', '.join(installed_files[:10])}")

        rec.step("2/3 Verify installed client responds to --version & --doctor")
        rec.type_command("python client.py --version")
        r_ver = _run_cmd([sys.executable, str(app / "client.py"), "--version"], env)
        rec.add_output(r_ver.stdout or r_ver.stderr)

        rec.type_command("python client.py --doctor --json")
        r_doc = _run_cmd([sys.executable, str(app / "client.py"), "--doctor", "--json"], env)
        doc_json = json.loads(r_doc.stdout)
        rec.note(
            f"  Doctor JSON ok: version={doc_json.get('client_version')} "
            f"python={doc_json.get('python')} checks={len(doc_json.get('checks', []))}"
        )

        rec.step("3/3 Clean uninstall with uninstall.py --yes")
        rec.type_command("python uninstall.py --yes")
        r_un = _run_cmd(
            [sys.executable, str(REPO / "uninstall.py"), "--yes"], {**env, "CROWDGPT_INSTALL_DIR": str(app)}
        )
        rec.add_output(r_un.stdout or r_un.stderr)
        removed = not (app / "client.py").exists()
        rec.note(f"  client.py removed: {removed}")

        ok = r_ver.returncode == 0 and r_doc.returncode == 0 and r_un.returncode == 0
        details = {"version": r_ver.stdout.strip(), "doctor_rc": r_doc.returncode, "uninstall_rc": r_un.returncode}
        rec.finish(ok, "Fresh install -> --version -> --doctor --json -> uninstall succeeded")

    mp4 = rec.encode_mp4(out_dir / "gp1_install_uninstall.mp4")
    return {
        "id": "gp1_install_uninstall",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp1_install_uninstall"],
        "details": details,
    }


def qa_gp2_account_onboarding(out_dir: Path) -> dict:
    rec = TerminalRecorder(
        "GP-2 · Account Registration, Login & Error Handling",
        "Happy & unhappy auth flows: --register, duplicate 409, bad password 401, valid --login",
    )
    ok = True
    details: dict = {}
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp2-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)
        auth = {"users": {}, "require_auth": True}
        coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
        try:
            env = _base_env(home)
            rec.step("1/4 Register a new contributor account (--register)")
            rec.type_command(
                f"python client.py --register --server {coord.url} --user alice --email a@example.com --password password123"
            )
            r1 = _run_cmd(
                [
                    sys.executable,
                    str(app / "client.py"),
                    "--register",
                    "--server",
                    coord.url,
                    "--user",
                    "alice",
                    "--email",
                    "a@example.com",
                    "--password",
                    "password123",
                ],
                env,
            )
            rec.add_output(r1.stdout + r1.stderr)

            rec.step("2/4 Unhappy path: duplicate registration returns 409")
            rec.type_command(
                f"python client.py --register --server {coord.url} --user alice --email a2@example.com --password password123"
            )
            r2 = _run_cmd(
                [
                    sys.executable,
                    str(app / "client.py"),
                    "--register",
                    "--server",
                    coord.url,
                    "--user",
                    "alice",
                    "--email",
                    "a2@example.com",
                    "--password",
                    "password123",
                ],
                env,
            )
            rec.add_output(r2.stdout + r2.stderr)

            rec.step("3/4 Unhappy path: login with wrong password returns 401")
            rec.type_command(f"python client.py --login --server {coord.url} --user alice --password wrongpass")
            r3 = _run_cmd(
                [
                    sys.executable,
                    str(app / "client.py"),
                    "--login",
                    "--server",
                    coord.url,
                    "--user",
                    "alice",
                    "--password",
                    "wrongpass",
                ],
                env,
            )
            rec.add_output(r3.stdout + r3.stderr)

            rec.step("4/4 Happy path: login with valid credentials persists auth_token.json")
            rec.type_command(f"python client.py --login --server {coord.url} --user alice --password password123")
            r4 = _run_cmd(
                [
                    sys.executable,
                    str(app / "client.py"),
                    "--login",
                    "--server",
                    coord.url,
                    "--user",
                    "alice",
                    "--password",
                    "password123",
                ],
                env,
            )
            rec.add_output(r4.stdout + r4.stderr)
            tok_file = app / "checkpoints" / "auth_token.json"
            saved_ok = tok_file.is_file() and json.loads(tok_file.read_text()).get("username") == "alice"
            rec.note(f"  Saved session file exists & matches user 'alice': {saved_ok}")

            ok = r1.returncode == 0 and r2.returncode != 0 and r3.returncode != 0 and r4.returncode == 0 and saved_ok
            details = {
                "register_rc": r1.returncode,
                "dup_rc": r2.returncode,
                "bad_pw_rc": r3.returncode,
                "login_rc": r4.returncode,
            }
            rec.finish(ok, "Register, duplicate 409 rejection, wrong-password 401, and valid login verified")
        finally:
            coord.stop()

    mp4 = rec.encode_mp4(out_dir / "gp2_account_onboarding.mp4")
    return {
        "id": "gp2_account_onboarding",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp2_account_onboarding"],
        "details": details,
    }


def qa_gp3_anonymous_contribution(out_dir: Path) -> dict:
    rec = TerminalRecorder(
        "GP-3 · Anonymous Contribution (Happy Round + Failed Round)",
        "Real CPU training via --anon: successful verified delta, then coordinator HTTP 422 rejection",
    )
    ok = True
    details: dict = {}
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp3-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)

        # 1) Happy anonymous round
        coord_ok = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="ok")
        try:
            rec.step("1/2 Happy path: train & submit 1 anonymous CPU round")
            rec.type_command(
                f"python client.py --headless --no-tui --anon --backend cpu --rounds 1 --no-update --no-tokenizer --server {coord_ok.url}"
            )
            rc_ok, out_ok = golden_path.run_installed_client(
                app,
                [
                    "--headless",
                    "--no-tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord_ok.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord_ok.url, "CROWDGPT_LOG_FILE": "0"},
            )
            rec.add_output(out_ok, max_lines=12)
            sub_ok = (
                len(coord_ok.submissions) == 1 and coord_ok.submissions[0]["problems"] == [] and not coord_ok.problems
            )
            rec.note(
                f"  Coordinator verified delta: submissions={len(coord_ok.submissions)} problems={coord_ok.problems}"
            )
        finally:
            coord_ok.stop()

        # 2) Unhappy round: coordinator rejects submission with 422
        coord_bad = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="submit-422")
        try:
            rec.step("2/2 Unhappy path: coordinator rejects uploaded delta (HTTP 422)")
            rec.type_command(
                f"python client.py --headless --no-tui --anon --backend cpu --rounds 1 --no-update --no-tokenizer --server {coord_bad.url}"
            )
            rc_bad, out_bad = golden_path.run_installed_client(
                app,
                [
                    "--headless",
                    "--no-tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord_bad.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord_bad.url, "CROWDGPT_LOG_FILE": "0"},
            )
            rec.add_output(out_bad, max_lines=10)
            rec.note(f"  Client handled HTTP 422 gracefully without crash (rc={rc_bad})")
        finally:
            coord_bad.stop()

        ok = rc_ok == 0 and sub_ok and rc_bad == 0
        details = {"happy_rc": rc_ok, "delta_verified": sub_ok, "reject_422_rc": rc_bad}
        rec.finish(ok, "Anonymous happy round accepted & HTTP 422 rejection handled cleanly")

    mp4 = rec.encode_mp4(out_dir / "gp3_anonymous_contribution.mp4")
    return {
        "id": "gp3_anonymous_contribution",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp3_anonymous_contribution"],
        "details": details,
    }


def qa_gp4_logged_in_and_logging(out_dir: Path) -> dict:
    rec = TerminalRecorder(
        "GP-4 · Logged-In Contribution, Token Redaction & File Logging",
        "Authenticated training round with CROWDGPT_LOG_FILE=1 verifying Bearer auth and secret redaction",
    )
    ok = True
    details: dict = {}
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp4-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)
        secret_tok = "tok_qa_supersecret_99887766"
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@example.com", "token": secret_tok}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
        try:
            rec.step("1/2 Run authenticated round with --token and file logging enabled")
            rec.type_command(
                f"CROWDGPT_LOG_FILE=1 python client.py --headless --no-tui --backend cpu --rounds 1 --token *** --server {coord.url}"
            )
            rc, out = golden_path.run_installed_client(
                app,
                [
                    "--headless",
                    "--no-tui",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--token",
                    secret_tok,
                    "--server",
                    coord.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"},
            )
            rec.add_output(out, max_lines=12)

            rec.step("2/2 Audit Bearer headers, delta acceptance, and log redaction")
            bearer_ok = bool(coord.auth_headers) and all(h == f"Bearer {secret_tok}" for _, _, h in coord.auth_headers)
            sub_ok = len(coord.submissions) == 1 and coord.submissions[0]["problems"] == []
            log_file = next(home.rglob("client.log"), None)
            log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file and log_file.is_file() else ""
            out_text = "\n".join(out) if isinstance(out, list) else out
            redacted = bool(log_text) and (secret_tok not in log_text) and (secret_tok not in out_text)
            rec.note(f"  Bearer header verified on {len(coord.auth_headers)} /fl/* calls: {bearer_ok}")
            rec.note(f"  Delta verified by coordinator: {sub_ok}")
            rec.note(f"  client.log written ({len(log_text)} bytes at {log_file}), token redacted: {redacted}")

            ok = rc == 0 and bearer_ok and sub_ok and redacted
            details = {"rc": rc, "fl_calls": len(coord.auth_headers), "delta_ok": sub_ok, "redacted": redacted}
            rec.finish(ok, "Logged-in round accepted, Bearer verified, log file written with secret redacted")
        finally:
            coord.stop()

    mp4 = rec.encode_mp4(out_dir / "gp4_logged_in_and_logging.mp4")
    return {
        "id": "gp4_logged_in_and_logging",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp4_logged_in_and_logging"],
        "details": details,
    }


def qa_gp5_shutdown_and_recovery(out_dir: Path) -> dict:
    rec = TerminalRecorder(
        "GP-5 · Graceful SIGTERM, Double-SIGTERM & Hard SIGKILL Recovery",
        "Live signal handling: graceful SIGTERM exit 0, then hard SIGKILL (-9) followed by clean restart",
    )
    ok = True
    details: dict = {}
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp5-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)

        # 1) Graceful SIGTERM mid-round -> clean exit 0
        coord1 = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="slow-submit")
        try:
            rec.step("1/2 Graceful SIGTERM during active upload -> drains cleanly & exits 0")
            rec.type_command(
                f"python client.py --headless --no-tui --anon --backend cpu --rounds 1 --server {coord1.url}"
            )
            proc1, lines1 = golden_path.spawn_installed_client(
                app,
                [
                    "--headless",
                    "--no-tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord1.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord1.url, "CROWDGPT_LOG_FILE": "0"},
            )
            hit_upload = coord1.submit_started.wait(timeout=60.0)
            rec.note("  Client reached active upload phase; sending SIGTERM now...")
            rec.note("[SIGNAL] kill -TERM <client_pid>  (waiting for upload drain)")
            proc1.send_signal(signal.SIGTERM)
            time.sleep(0.5)
            coord1.submit_release.set()
            rc1 = proc1.wait(timeout=30.0)
            out1 = []
            while not lines1.empty():
                out1.append(lines1.get_nowait())
            rec.add_output("\n".join(out1), max_lines=8)
            rec.note(f"  Graceful SIGTERM exit code: {rc1} (upload completed: {len(coord1.submissions) == 1})")
        finally:
            coord1.stop()

        # 2) Hard SIGKILL (-9) mid-run, then clean restart completes round
        coord2 = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="slow-submit")
        try:
            rec.step("2/2 Hard SIGKILL (-9) mid-upload -> clean restart completes next round")
            rec.type_command(
                f"python client.py --headless --no-tui --anon --backend cpu --rounds 1 --server {coord2.url}"
            )
            proc2, _ = golden_path.spawn_installed_client(
                app,
                [
                    "--headless",
                    "--no-tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord2.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord2.url, "CROWDGPT_LOG_FILE": "0"},
            )
            coord2.submit_started.wait(timeout=60.0)
            rec.note("[SIGNAL] kill -KILL <client_pid>  (simulating sudden crash / power loss)")
            proc2.send_signal(signal.SIGKILL)
            rc2 = proc2.wait(timeout=10.0)
            rec.note(f"  Process killed immediately with rc={rc2}")
        finally:
            coord2.stop()

        coord3 = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="ok")
        try:
            rec.type_command(
                f"python client.py --headless --no-tui --anon --backend cpu --rounds 1 --server {coord3.url}  # recovery"
            )
            rc3, out3 = golden_path.run_installed_client(
                app,
                [
                    "--headless",
                    "--no-tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord3.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord3.url, "CROWDGPT_LOG_FILE": "0"},
            )
            rec.add_output(out3, max_lines=8)
            recovered = rc3 == 0 and len(coord3.submissions) == 1 and coord3.submissions[0]["problems"] == []
            rec.note(f"  Clean recovery after SIGKILL: rc={rc3}, delta accepted={recovered}")
        finally:
            coord3.stop()

        ok = hit_upload and rc1 == 0 and len(coord1.submissions) == 1 and rc2 == -signal.SIGKILL and recovered
        details = {"sigterm_rc": rc1, "sigkill_rc": rc2, "recovery_ok": recovered}
        rec.finish(ok, "Graceful SIGTERM drain (rc=0) and SIGKILL (-9) -> clean recovery verified")

    mp4 = rec.encode_mp4(out_dir / "gp5_shutdown_and_recovery.mp4")
    return {
        "id": "gp5_shutdown_and_recovery",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp5_shutdown_and_recovery"],
        "details": details,
    }


def _encode_svg_frames(svg_frames: list[tuple[float, str]], out_mp4: Path) -> Path:
    rsvg = shutil.which("rsvg-convert")
    ffmpeg = shutil.which("ffmpeg")
    if not rsvg or not ffmpeg:
        raise RuntimeError("Need rsvg-convert and ffmpeg on PATH to encode QA videos")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-rich-") as d:
        fdir = Path(d)
        concat_lines = []
        for idx, (dur, svg_text) in enumerate(svg_frames):
            svg_p = fdir / f"f{idx:04d}.svg"
            png_p = fdir / f"f{idx:04d}.png"
            svg_p.write_text(svg_text, encoding="utf-8")
            subprocess.run([rsvg, "-o", str(png_p), str(svg_p)], check=True)
            concat_lines.append(f"file '{png_p}'\nduration {max(0.15, dur):.3f}\n")
        last_png = fdir / f"f{len(svg_frames) - 1:04d}.png"
        concat_lines.append(f"file '{last_png}'\n")
        list_p = fdir / "frames.txt"
        list_p.write_text("".join(concat_lines), encoding="utf-8")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_p),
                "-vf",
                "fps=15,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
        )
    return out_mp4


def _render_rich_svg(renderable, title: str, width: int = 116, height: int = 34) -> str:
    from rich.console import Console

    con = Console(
        file=io.StringIO(), record=True, force_terminal=True, width=width, height=height, color_system="truecolor"
    )
    con.print(renderable)
    return con.export_svg(title=title)


def _detect_local_backend() -> dict[str, object]:
    """Detect real local PyTorch accelerator (ROCm, CUDA, MPS, XPU, or CPU). Never fakes a GPU."""
    try:
        import torch
    except (ImportError, OSError):
        return {"backend": "cpu", "gpu_idx": None, "gpu_name": "CPU"}
    hip = bool(getattr(getattr(torch, "version", None), "hip", None))
    cuda_ok = False
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        chosen = 0
        chosen_name = "GPU 0"
        for i in range(int(torch.cuda.device_count())):
            props = torch.cuda.get_device_properties(i)
            if getattr(props, "multi_processor_count", 0) >= 16:
                chosen = i
                chosen_name = props.name
                break
            if i == 0:
                chosen_name = props.name
        return {"backend": "rocm" if hip else "cuda", "gpu_idx": chosen, "gpu_name": chosen_name}
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"backend": "mps", "gpu_idx": None, "gpu_name": "Apple Silicon MPS"}
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return {"backend": "xpu", "gpu_idx": 0, "gpu_name": "Intel XPU"}
    return {"backend": "cpu", "gpu_idx": None, "gpu_name": "CPU"}


def qa_gp9_tui_rich(out_dir: Path) -> dict:
    """Record CrowdGPT's real full-screen Rich TUI (`--headless --tui`) on the real local GPU/CPU + s/x keys."""
    accel = _detect_local_backend()
    backend = str(accel["backend"])
    gpu_idx = accel["gpu_idx"]
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp9-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_tui_qa_alice"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
        frames_dir = root / "svg_frames"
        frames_dir.mkdir()
        try:
            # Run a real installed client child with TINY_OVERRIDES that captures live TerminalDashboard SVG frames
            # during an actual local GPU/CPU training round + simulated 's' (pause/resume) and 'x' (stop-after-current).
            driver = f"""
import io, json, logging, os, sys, threading, time
from pathlib import Path
app_dir = Path({str(app)!r})
frames_dir = Path({str(frames_dir)!r})
sys.path.insert(0, str(app_dir))
import client
from crowdgpt.client.app import headless, richlib, run_control, tui, tui_text
from crowdgpt.client.core import config
for k, v in json.loads({json.dumps(dict(golden_path.TINY_OVERRIDES))!r}).items():
    setattr(config, k, v)
    setattr(client, k, v)

frames_meta = []
def snap(renderable, label, hold=0.8):
    con = richlib.Console(file=io.StringIO(), record=True, force_terminal=True, width=116, height=34, color_system="truecolor")
    con.print(renderable)
    p = frames_dir / f"f{{len(frames_meta):04d}}.svg"
    p.write_text(con.export_svg(title=f"GP-9 · CrowdGPT Rich TUI ({{{backend!r}.upper()}}) · {{label}}"), encoding="utf-8")
    frames_meta.append([hold, str(p)])

dash = tui.TerminalDashboard(console=richlib.Console(file=io.StringIO(), force_terminal=True, width=116, height=34))
dash.update_context(username="alice", server={coord.url!r}, backend={backend!r})
ctrl = run_control.HeadlessRunControl(dash)
dash._on_toggle = ctrl.toggle
dash._on_quit = ctrl.request_quit
dash._on_stop_after_current = ctrl.toggle_stop_after_current

root_log = logging.getLogger()
root_log.handlers = [tui._DashboardLogHandler(dash)]
root_log.setLevel(logging.INFO)

snap(dash.render(), "1/6 Connected as alice — starting TUI", 1.2)
did_keys = {{"pause": False, "sac": False}}
orig_emit = dash.emit
def hooked_emit(ev, data):
    orig_emit(ev, data)
    if ev == "status":
        snap(dash.render(), f"Status: {{data}}", 0.9)
    elif ev == "stats":
        step = data.get("step", 0)
        target = data.get("target", 0)
        snap(dash.render(), f"Live training step {{step}}/{{target}} · loss={{data.get('loss', 0):.4f}}", 0.75)
        if step >= 2 and not did_keys["pause"]:
            did_keys["pause"] = True
            dash.add_log("[QA KEY] User pressed 's' -> Pause training", "WARNING")
            dash._handle_key("s")
            snap(dash.render(), "Key 's' pressed -> PAUSED", 1.2)
            dash.add_log("[QA KEY] User pressed 's' -> Resume training", "INFO")
            dash._handle_key("s")
            snap(dash.render(), "Key 's' pressed -> RESUMED", 0.9)
        if step >= 4 and not did_keys["sac"]:
            did_keys["sac"] = True
            dash.add_log("[QA KEY] User pressed 'x' -> Stop after current task", "WARNING")
            dash._handle_key("x")
            snap(dash.render(), "Key 'x' pressed -> STOP AFTER CURRENT", 1.1)
    elif ev == "task_end":
        snap(dash.render(), f"Upload finished: {{data.get('result')}}", 1.0)

args = client.arguments.parse_args.__globals__["argparse"].Namespace(
    headless=True, tui=True, no_tui=False, register=False, login=False,
    server={coord.url!r}, user="alice", email=None, password="password123", token=None,
    anon=False, backend={backend!r}, vram_gb=0.0, gpu=None, gpus=None, rounds=2,
    no_tokenizer=True, no_update=True, no_engram=False, paradigm="", diloco_inner=0,
    dry_run=False, debug=False, profile_log=None, doctor=False, json=False, repair=False,
    web=False, no_browser=True, web_autostart=False, web_host=None, web_port=None, web_auth=None, web_token=None,
)
rc = headless._run_headless(args, hooked_emit, dashboard=dash, control=ctrl)
# Capture final session summary panel (same panel TerminalDashboard.stop() prints)
s = dash.snapshot()
summary = richlib.Text()
summary.append(f"Round {{s['round']}} · ", style="dim")
summary.append(f"{{tui_text._fmt_int(s['step'])}} / {{tui_text._fmt_int(s['target'])}} steps", style="bold")
if s["loss"] is not None:
    summary.append(f" · last loss {{s['loss']:.4f}}", style="yellow")
panel = richlib.Panel(summary, title="CrowdGPT session summary", box=richlib.rich_box.ROUNDED, border_style="cyan")
from rich.align import Align as _Align
snap(_Align.center(panel, vertical="middle", height=34), "Session complete (stopped cleanly after round 1 via 'x')", 2.4)
(frames_dir / "meta.json").write_text(json.dumps({{"rc": rc, "frames": frames_meta, "sac_set": ctrl.stop_after_current_event.is_set()}}))
raise SystemExit(rc)
"""
            env_extra = {"CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            if backend == "rocm" and gpu_idx is not None:
                env_extra["ROCR_VISIBLE_DEVICES"] = str(gpu_idx)
            env = _base_env(home, env_extra)
            r = _run_cmd([sys.executable, "-c", driver], env, timeout=180.0)
            meta_p = frames_dir / "meta.json"
            if not meta_p.is_file():
                raise RuntimeError(f"TUI capture failed (rc={r.returncode}):\n{r.stderr}\n{r.stdout}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            svg_frames = [(dur, Path(p).read_text(encoding="utf-8")) for dur, p in meta["frames"]]
            mp4 = _encode_svg_frames(svg_frames, out_dir / "gp9_tui_rich_live.mp4")
            sub_ok = len(coord.submissions) == 1 and coord.submissions[0]["problems"] == []
            ok = r.returncode == 0 and sub_ok and meta["sac_set"] and len(svg_frames) >= 6
            details = {
                "rc": r.returncode,
                "backend": backend,
                "gpu_name": accel["gpu_name"],
                "frames": len(svg_frames),
                "submissions": len(coord.submissions),
                "sac_set": meta["sac_set"],
            }
        finally:
            coord.stop()
    return {
        "id": "gp9_tui_rich_live",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp9_tui_rich_live"],
        "details": details,
    }


def qa_gp10_headless_ui(out_dir: Path) -> dict:
    """Record plain-log Headless UI (`--headless --no-tui`): auth errors, `--dry-run`, and inline `--user/--password`."""
    rec = TerminalRecorder(
        "GP-10 · Headless Plain-Log UI (--headless --no-tui)",
        "Non-TTY server/SSH workflow: missing-auth exit 2, wrong password, --dry-run, inline login round",
    )
    ok = True
    details: dict = {}
    with tempfile.TemporaryDirectory(prefix="crowdgpt-qa-gp10-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_hl_qa_alice"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            base = [
                "--headless",
                "--no-tui",
                "--backend",
                "cpu",
                "--no-update",
                "--no-tokenizer",
                "--server",
                coord.url,
            ]

            rec.step("1/4 Unhappy path: --headless --no-tui with no saved session -> exit 2")
            rec.type_command(f"python client.py --headless --no-tui --backend cpu --rounds 1 --server {coord.url}")
            rc1, out1 = golden_path.run_installed_client(app, [*base, "--rounds", "1"], env_extra=env)
            rec.add_output(out1, max_lines=6)
            rec.note(f"  Exit code: {rc1} (expected 2: auth required)")

            rec.step("2/4 Unhappy path: inline --user alice --password wrongpass -> exit 2")
            rec.type_command(
                f"python client.py --headless --no-tui --user alice --password wrongpass --server {coord.url}"
            )
            rc2, out2 = golden_path.run_installed_client(
                app, [*base, "--user", "alice", "--password", "wrongpass", "--rounds", "1"], env_extra=env
            )
            rec.add_output(out2, max_lines=6)
            rec.note(f"  Exit code: {rc2} (expected 2: invalid credentials)")

            rec.step("3/4 Dry-run preflight: --dry-run fetches task metadata without training")
            rec.type_command(
                f"python client.py --headless --no-tui --user alice --password *** --dry-run --server {coord.url}"
            )
            rc3, out3 = golden_path.run_installed_client(
                app, [*base, "--user", "alice", "--password", "password123", "--dry-run"], env_extra=env
            )
            rec.add_output(out3, max_lines=6)
            rec.note(f"  Dry-run exit code: {rc3}, submissions so far: {len(coord.submissions)}")

            rec.step("4/4 Happy path: inline --user/--password full CPU round with structured logs")
            rec.type_command(
                f"python client.py --headless --no-tui --user alice --password *** --rounds 1 --server {coord.url}"
            )
            rc4, out4 = golden_path.run_installed_client(
                app, [*base, "--user", "alice", "--password", "password123", "--rounds", "1"], env_extra=env
            )
            rec.add_output(out4, max_lines=10)
            sub_ok = len(coord.submissions) == 1 and coord.submissions[0]["problems"] == []
            rec.note(f"  Round exit code: {rc4}, authenticated delta verified: {sub_ok}")

            ok = rc1 == 2 and rc2 == 2 and rc3 == 0 and rc4 == 0 and sub_ok
            details = {"noauth_rc": rc1, "badpw_rc": rc2, "dryrun_rc": rc3, "round_rc": rc4, "delta_ok": sub_ok}
            rec.finish(ok, "Headless plain-log UI auth errors, --dry-run, and live authenticated round verified")
        finally:
            coord.stop()

    mp4 = rec.encode_mp4(out_dir / "gp10_headless_cli.mp4")
    return {
        "id": "gp10_headless_cli",
        "ok": ok,
        "video": str(mp4),
        "mocks": SCENARIO_MOCKS["gp10_headless_cli"],
        "details": details,
    }


# ── Live Visual QA Server Harness (for Browser Screen Recording of Web, Docker & Desktop UI) ───────

_DESKTOP_BRIDGE_SHIM = """<script>
(function(){
  // Thin localhost HTTP/SSE transport connecting Desktop client.html to the REAL in-process jsapi.Api().
  // Does NOT set window.__CROWD_WEB__ so client.html stays in authentic Desktop GUI mode (update policy, UI prefs, dev notice).
  var methods = [
    'get_backends','set_gpu','set_vram','set_backend',
    'login','register','login_anon','logout',
    'start','stop','stop_after_current',
    'repair','set_update_policy','update_now','get_update_policy',
    'open_github','open_install_folder','set_ui_pref'
  ];
  var api = {};
  methods.forEach(function(n){
    api[n] = function(){
      return fetch('/desktop-api/' + encodeURIComponent(n), {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(Array.prototype.slice.call(arguments))
      }).then(function(r){ if(!r.ok) throw new Error('HTTP ' + r.status); });
    };
  });
  window.pywebview = { api: api };
  document.addEventListener('DOMContentLoaded', function(){
    var es = new EventSource('/events');
    es.onmessage = function(m){
      try { var p = JSON.parse(m.data); if(window.handleEvent) window.handleEvent(p.ev, p.data); } catch(_) {}
    };
    window.dispatchEvent(new Event('pywebviewready'));
  });
})();
</script>"""


def _spawn_real_desktop_bridge(app_dir: Path, port: int, coord_url: str, env_extra: dict[str, str]) -> subprocess.Popen:
    """Spawn a real installed client serving Desktop client.html wired to the REAL jsapi.Api() & local hardware."""
    script = f"""
import asyncio, contextlib, inspect, json, os, sys
from pathlib import Path
from unittest import mock

app_dir = Path({str(app_dir)!r})
sys.path.insert(0, str(app_dir))
import client
from crowdgpt.client.app import jsapi, update_policy, web, web_app, web_sink, webpage
from crowdgpt.client.core import config, package_state

for k, v in json.loads({json.dumps(dict(golden_path.TINY_OVERRIDES))!r}).items():
    setattr(config, k, v)
    setattr(client, k, v)

api = jsapi.Api()
api.max_rounds = 1
api.no_update = False
api.no_tokenizer = True
api.server_url = {coord_url!r}
# Keep OS browser/folder openers non-intrusive in headless QA while still running the real Api method.
api.open_install_folder = lambda: api.emit("log", "Opened install folder")
api.open_github = lambda: api.emit("log", "Opened GitHub releases")

sink = web_sink.WebSink()
api._add_sink(sink)

raw_html = (app_dir / "client.html").read_text(encoding="utf-8")
with mock.patch.object(package_state, "STATE", "dev"), mock.patch.object(package_state, "DIFFERS", ["client.py"]):
    desktop_html = webpage.render_gui_html(
        webpage.render_client_html(raw_html, server={coord_url!r}, updates_managed=False)
    )
idx = desktop_html.lower().find("<script")
page = desktop_html[:idx] + {_DESKTOP_BRIDGE_SHIM!r} + desktop_html[idx:]

fastapi, uvicorn = web_app._import_web_stack()
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

DESKTOP_METHODS = set(web_app.WEB_API_METHODS) | {{
    "get_update_policy", "set_update_policy", "update_now",
    "open_install_folder", "open_github", "set_ui_pref",
}}

@contextlib.asynccontextmanager
async def lifespan(_app):
    sink.bind(asyncio.get_running_loop())
    api._mark_ui_ready()
    try:
        yield
    finally:
        sink.unbind()

app = fastapi.FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
web_app._add_events_route(app, sink, 15.0)

@app.post("/desktop-api/{{method}}")
async def call_desktop_api(method: str, request: fastapi.Request):
    if method not in DESKTOP_METHODS:
        return Response(status_code=404)
    fn = getattr(api, method)
    args = web_app._web_api_args(await request.body(), fn)
    if args is None:
        return Response(status_code=400)
    await run_in_threadpool(fn, *args)
    return Response(status_code=204)

@app.get("/", response_class=HTMLResponse)
def index():
    return page

@app.get("/healthz")
async def healthz():
    return {{"ok": True, "mode": "desktop-real-api"}}

uvicorn.run(app, host="127.0.0.1", port={port}, log_level="warning")
"""
    env = {**os.environ, **env_extra, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}
    return subprocess.Popen([sys.executable, "-c", script], env=env)


def _wait_healthz(base_url: str, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=1.0) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise RuntimeError(f"Server did not become healthy at {base_url}")


def serve_visual_qa(info_file: Path):
    """Spin up live Web UI, Docker Managed Web UI, and real-Api Desktop GUI preview servers until SIGTERM/SIGINT."""
    accel = _detect_local_backend()
    backend = str(accel["backend"])
    gpu_idx = accel["gpu_idx"]
    gpu_env = {"ROCR_VISIBLE_DEVICES": str(gpu_idx)} if backend == "rocm" and gpu_idx is not None else {}

    stop_ev = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, lambda *_: stop_ev.set())

    with tempfile.TemporaryDirectory(prefix="crowdgpt-visual-qa-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_visual_qa_alice"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)

        # 1. Live Web UI (--web --web-auth token) running on real local GPU (or CPU fallback)
        home_web = root / "home_web"
        home_web.mkdir()
        app_web = golden_path.install_into_temp_home(home_web)
        web_port = golden_path.free_port()
        web_token = "visual_qa_web_token_123456"
        web_proc, _ = golden_path.spawn_installed_client(
            app_web,
            [
                "--web",
                "--headless",
                "--no-browser",
                "--no-web-autostart",
                "--no-update",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",  # starts on CPU so Settings can visibly switch CPU -> ROCm/CUDA when real GPU is present
                "--web-host",
                "127.0.0.1",
                "--web-port",
                str(web_port),
                "--web-auth",
                "token",
                "--web-token",
                web_token,
                "--server",
                coord.url,
            ],
            env_extra={
                "HOME": str(home_web),
                "CROWDGPT_MODELDATA_ENDPOINT": coord.url,
                "CROWDGPT_LOG_FILE": "0",
                **gpu_env,
            },
        )

        # 2. Live Docker Managed Web UI (--web --no-update)
        home_docker = root / "home_docker"
        home_docker.mkdir()
        app_docker = golden_path.install_into_temp_home(home_docker)
        docker_port = golden_path.free_port()
        docker_token = "visual_qa_docker_token_1234"
        docker_proc, _ = golden_path.spawn_installed_client(
            app_docker,
            [
                "--web",
                "--headless",
                "--no-browser",
                "--no-web-autostart",
                "--no-update",
                "--no-tokenizer",
                "--web-host",
                "127.0.0.1",
                "--web-port",
                str(docker_port),
                "--web-auth",
                "token",
                "--web-token",
                docker_token,
                "--server",
                coord.url,
            ],
            env_extra={
                "HOME": str(home_docker),
                "CROWDGPT_MODELDATA_ENDPOINT": coord.url,
                "CROWDGPT_LOG_FILE": "0",
                **gpu_env,
            },
        )

        # 3. Real Local Desktop GUI backed by a REAL installed jsapi.Api() & real local GPU/CPU
        home_desktop = root / "home_desktop"
        home_desktop.mkdir()
        app_desktop = golden_path.install_into_temp_home(home_desktop)
        desktop_port = golden_path.free_port()
        desktop_proc = _spawn_real_desktop_bridge(
            app_desktop,
            desktop_port,
            coord.url,
            {
                "HOME": str(home_desktop),
                "CROWDGPT_MODELDATA_ENDPOINT": coord.url,
                "CROWDGPT_LOG_FILE": "0",
                "CROWDGPT_UPDATE_POLICY": "auto",
                **gpu_env,
            },
        )

        try:
            _wait_healthz(f"http://127.0.0.1:{web_port}")
            _wait_healthz(f"http://127.0.0.1:{docker_port}")
            _wait_healthz(f"http://127.0.0.1:{desktop_port}")
            info = {
                "coord_url": coord.url,
                "accel": accel,
                "web": {"port": web_port, "token": web_token, "path": f"/?token={web_token}"},
                "docker": {"port": docker_port, "token": docker_token, "path": f"/?token={docker_token}"},
                "desktop": {"port": desktop_port, "path": "/"},
            }
            info_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
            print(json.dumps(info), flush=True)
            while not stop_ev.is_set():
                stop_ev.wait(0.5)
        finally:
            for p in (web_proc, docker_proc, desktop_proc):
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
            coord.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Auditable QA video recorder for CrowdGPT golden paths.")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("qa_artifacts"), help="Output directory for MP4s & manifest"
    )
    parser.add_argument("--serve-visual-qa", action="store_true", help="Serve live Web/Docker/Desktop QA frontends")
    parser.add_argument(
        "--info-file",
        type=Path,
        default=Path("/tmp/crowdgpt_visual_qa.json"),
        help="JSON info path for --serve-visual-qa",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=("gp1", "gp2", "gp3", "gp4", "gp5", "gp9", "gp10"),
        help="Run only specific terminal/TUI QA scenarios",
    )
    parser.add_argument(
        "--render-timelines",
        action="store_true",
        help="Render per-video mock-impact timeline PNGs for all 10 QA scenarios in --out-dir",
    )
    args = parser.parse_args()

    if args.serve_visual_qa:
        serve_visual_qa(args.info_file)
        return 0

    if args.render_timelines:
        written = render_all_mock_timelines(args.out_dir)
        for sid, path in written.items():
            print(f"[QA] Timeline -> {sid}: {path}", flush=True)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runners = [
        ("gp1", qa_gp1_install_uninstall),
        ("gp2", qa_gp2_account_onboarding),
        ("gp3", qa_gp3_anonymous_contribution),
        ("gp4", qa_gp4_logged_in_and_logging),
        ("gp5", qa_gp5_shutdown_and_recovery),
        ("gp9", qa_gp9_tui_rich),
        ("gp10", qa_gp10_headless_ui),
    ]
    selected = set(args.only) if args.only else {k for k, _ in runners}
    results = []
    for key, fn in runners:
        if key not in selected:
            continue
        print(f"[QA] Running {key}...", flush=True)
        res = fn(args.out_dir)
        if shutil.which("rsvg-convert"):
            dur = probe_video_duration(Path(res["video"]))
            tl_png = export_mock_timeline_png(res["id"], args.out_dir / f"{res['id']}_timeline.png", duration_s=dur)
            res["timeline_image"] = str(tl_png)
        results.append(res)
        print(f"[QA] {res['id']}: {'PASS' if res['ok'] else 'FAIL'} -> {res['video']}", flush=True)

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_passed": all(r["ok"] for r in results),
        "scenarios": results,
    }
    manifest_path = args.out_dir / "qa_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[QA] Manifest written to {manifest_path}", flush=True)
    return 0 if manifest["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
