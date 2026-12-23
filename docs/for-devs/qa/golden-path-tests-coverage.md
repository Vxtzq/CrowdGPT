# Golden-Path Tests & Coverage Review

Snapshot of CrowdGPT's golden-path E2E test suites, measured subprocess-aware coverage on a real
Linux hybrid AMD host (**AMD Radeon RX 9070 XT `gfx1201` + Ryzen 7 9700X iGPU, ROCm 7.2**), and
maintainer hardware/platform gates.

Related:
- [Testing Strategy](testing-strategy.md)
- [Testing Coverage Gaps & Non-Golden-Path Map](testing-coverage-gaps.md)
- [Hardware & OS QA Handoff (for Contributors & Agents)](../../for-agents/hardware-qa-handoff.md)
- [Manual QA Guide](../../guides/manual-qa-golden-paths.md)

---

## 1. Executive Coverage Summary

| Metric | Statements | Share | Notes |
| --- | ---: | ---: | --- |
| **CI-scope Golden-Path E2E** (`crowdgpt/*` + `client.py`) | **7,170 / 17,037** | **39.02%** | Measured with `parallel = true`, `patch = ["subprocess"]` |
| **All-files Golden-Path E2E** (incl. `installer.py`, `uninstall.py`, `burn_gui.py`, `scripts/`) | **8,490 / 23,592** | **36.0%** | +1,553 stmts (+5.8%) vs. initial pre-expansion E2E baseline |
| **Off-Path Tested (Unit-Only)** | **7,683 / 23,592** | **32.6%** | Defensive edge cases, paradigms, `ng/`, `hivemind/`, `scripts/` |
| **Combined Tested (E2E ∪ Unit)** | **16,173 / 23,592** | **68.6%** | Across all tracked Python modules |
| **Untested Gap (0% E2E & 0% Unit)** | **7,419 / 23,592** | **31.4%** | 41.2% (`3,059`) sits inside HW/OS-gated golden paths |

**Latest E2E run on AMD ROCm 7.2 host:** **130 passed**, **23 hardware/platform-gated skipped**, **50 subtests passed** across **11 E2E suites**.

---

## 2. Golden-Path Journey Topology

```mermaid
flowchart LR
    S1["1. Install / Uninstall<br/>installer.py, uninstall.py<br/>install.sh, install.bat, ps1"]
    S2["2. Account Onboarding<br/>--register, --login<br/>200 / 409 / 401 + token file"]
    S3A["3a. Anonymous (--anon)<br/>HF fallback · 503 · 403/422"]
    S3B["3b. Logged-In Round<br/>Bearer · redaction · aborts"]
    S3C["3c. Rich TUI & Headless<br/>POSIX PTY s/x/q · --dry-run"]
    S3D["3d. Visual UI & Parity<br/>Web · Docker · Desktop · 1:1 CLI"]
    S3E["3e. Hardware & Burn<br/>11 HW rigs · Burn GUI/crate"]
    S4["4. Doctor & Logging<br/>--doctor --json · filelog"]
    S5["5. Stop & Crash Recovery<br/>SIGTERM drain · 2x→130 · SIGKILL"]

    S1 --> S2
    S2 --> S3A & S3B & S3C & S3D & S3E
    S3A & S3B & S3C & S3D & S3E --> S4 --> S5
```

---

## 3. Golden-Path E2E Suite Inventory (11 Suites)

| # | Suite (`tests/test_e2e/`) | Contributor Journey Covered | Status on AMD Linux Host |
| ---: | --- | --- | --- |
| 1 | `test_golden_path_install.py` | Fresh install, `--version`, `--doctor`, clean uninstall, cancel, zip-slip protection | All passed live |
| 2 | `test_golden_path_account_onboarding.py` | `--register`, duplicate `409`, wrong password `401`, valid `--login`, saved token reload | All passed live |
| 3 | `test_golden_path_anonymous_contribution.py` | `--anon` CPU round, HF weight fallback, chunked upload, HTTP `422`/`503`/`403` handling | All passed live |
| 4 | `test_golden_path_logged_in_contribution.py` | Authenticated Bearer rounds, `--token`, inline creds, token redaction, aborts | All passed live |
| 5 | `test_golden_path_web_and_tui.py` | Live `--web` server, POSIX PTY Rich TUI (`--headless --tui` with real `s`/`x`/`q` keys), Headless plain-log (`--headless --no-tui`, exit `2`, `--dry-run`) | All passed live |
| 6 | `test_golden_path_frontend_and_parity.py` | Real headless Chromium E2E on Web UI, Docker Managed UI, Desktop GUI + 1-to-1 CLI↔GUI↔Web control parity audit (`tests/support/frontend_driver.mjs`) | All passed live |
| 7 | `test_golden_path_diagnostics_and_logging.py` | `--doctor`, `--doctor --json`, `CROWDGPT_LOG_FILE=1/0`, log rotation & secret redaction | All passed live |
| 8 | `test_golden_path_shutdown_and_recovery.py` | Graceful `SIGTERM` upload drain (`rc=0`), double-`SIGTERM` (`130`), hard `SIGKILL (-9)` crash & clean restart | All passed live |
| 9 | `test_golden_path_gpu_hardware.py` | All **11 contributor hardware setups** (24 tests): CPU, AMD ROCm, Hybrid discrete+iGPU, NVIDIA CUDA, MX250 Low-VRAM, Multi-GPU, Apple MPS, Intel XPU, DirectML, Burn binary, Docker compose hardware overlays | **9 passed (6 subtests), 15 HW-gated skipped** |
| 10 | `test_golden_path_platforms_and_burn.py` | `burn_gui.py` (HTML, host probe, auth gate, log protocol), `crowdgpt_burn` crate (`cargo test`), `install.sh`, `install.bat`, `detect_amd_gpu.ps1`, embedded icons, Win/Mac installer integration, `gui.py` close-drain & native `pywebview` | **7 passed, 8 platform/toolchain-gated skipped** |
| 11 | `test_qa_audit_recorder.py` | Terminal SVG renderer, MP4 encoding, Node syntax check of browser recorder, mandatory per-video mock disclosures, per-video 5-swimlane mock timeline SVG/PNG generation | All 5 passed live |

---

## 4. Per-Section 3-Way Coverage Breakdown

| Section | Total Stmts | Golden-Path E2E | Unit-Only (Off-Path) | Combined Tested | Truly Untested |
| --- | ---: | ---: | ---: | ---: | ---: |
| `client/core` | 783 | **571 (72.9%)** | 130 (16.6%) | 701 (89.5%) | 82 (10.5%) |
| `client/transfer` | 2,276 | **1,334 (58.6%)** | 497 (21.8%) | 1,831 (80.4%) | 445 (19.6%) |
| `client/app` | 4,381 | **2,546 (58.1%)** | 940 (21.5%) | 3,486 (79.6%) | 895 (20.4%) |
| `client/device` | 1,541 | **850 (55.2%)** | 285 (18.5%) | 1,135 (73.7%) | 406 (26.3%) |
| `client/training` | 1,776 | **940 (52.9%)** | 279 (15.7%) | 1,219 (68.6%) | 557 (31.4%) |
| `client/model` | 1,964 | **676 (34.4%)** | 800 (40.7%) | 1,476 (75.2%) | 488 (24.8%) |
| `top-level tools` (`installer`, `uninstall`, `burn_gui`, `sign`) | 2,697 | **890 (33.0%)** | 309 (11.5%) | 1,199 (44.5%) | 1,498 (55.5%) |
| `client.py` | 918 | **234 (25.5%)** | 578 (63.0%) | 812 (88.5%) | 106 (11.5%) |
| `scripts/` | 3,858 | **430 (11.1%)** | 1,936 (50.2%) | 2,366 (61.3%) | 1,492 (38.7%) |
| `client/training/paradigms` | 581 | 19 (3.3%) | 523 (90.0%) | 542 (93.3%) | 39 (6.7%) |
| `ng` | 1,381 | 0 (0.0%) | 785 (56.8%) | 785 (56.8%) | 596 (43.2%) |
| `hivemind` | 912 | 0 (0.0%) | 505 (55.4%) | 505 (55.4%) | 407 (44.6%) |
| `client/training/lowmem` (`mx250`) | 378 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 378 (100.0%) |
| `research` | 146 | 0 (0.0%) | 137 (93.8%) | 137 (93.8%) | 9 (6.2%) |
| **TOTAL** | **23,592** | **8,490 (36.0%)** | **7,683 (32.6%)** | **16,173 (68.6%)** | **7,419 (31.4%)** |

Notable module-level highlights from the real-hardware + Burn/platform expansion:
- `burn_gui.py`: **0% → 54.6% E2E** (`232 / 425 stmts`).
- `crowdgpt/client/app/icons.py`: **12.8% → 30.2% E2E** (`54 / 179 stmts`).
- `crowdgpt/client/model/` (+39 E2E stmts), `client/transfer/` (+28 E2E stmts), and `client/device/` (+11 E2E stmts) via live ROCm `bf16` + `dense` + `chunked` + tight `--vram-gb 1` + hybrid discrete/iGPU auto-selection rounds.

---

## 5. Hardware & Platform Golden-Path Matrix (Maintainer Gates)

| Contributor Rig / Platform | Suite & Test Class | Live on AMD Linux? | Maintainer Gate (`@unittest.skipUnless`) |
| --- | --- | --- | --- |
| CPU-only (`cpu`, `--vram-gb 2`) | `CpuOnlyContributorGoldenPathTests` (2) | **Yes (2/2 pass)** | `FULL_STACK and POSIX` |
| AMD ROCm (`rocm`, 4 GB, 1 GB offload, `bf16`+`dense`+`chunked`) | `AmdRocmGpuGoldenPathTests` (4) | **Yes (4/4 pass)** | `_HAS_ROCM` |
| Hybrid Discrete + iGPU (`--backend auto`, `--doctor --json`) | `HybridDiscreteAndIgpuGoldenPathTests` (2) | **Yes (2/2 pass)** | `_HAS_HYBRID_IGPU` |
| NVIDIA CUDA (`cuda`, `auto`+`bf16`+`chunked`, `--vram-gb 4`) | `NvidiaCudaGpuGoldenPathTests` (3) | Gated skip | `_HAS_CUDA` |
| NVIDIA Low-VRAM / MX250 (`--vram-gb 2`, `CROWDGPT_LOW_VRAM=0`) | `NvidiaLowVramMx250GoldenPathTests` (2) | Gated skip | `_HAS_CUDA` |
| Dual / Multi-GPU (`--gpus 0,1`, `--gpus all`, dual `--gpu N`) | `MultiGpuGoldenPathTests` (3) | Gated skip | `_HAS_MULTI_GPU` (≥2 discrete GPUs) |
| Apple Silicon macOS (`mps`, `auto --vram-gb 4`) | `AppleMpsGpuGoldenPathTests` (2) | Gated skip | `_HAS_MPS` |
| Intel Arc / Data Center (`xpu`, `--vram-gb 4`) | `IntelXpuGpuGoldenPathTests` (2) | Gated skip | `_HAS_XPU` |
| Windows DirectML (`directml`) | `WindowsDirectMlGoldenPathTests` (1) | Gated skip | `_HAS_DIRECTML` |
| Rust Burn GUI + binary + crate | `BurnBackendHardwareGoldenPathTests` + `BurnGuiGoldenPathTests` (5) | **2 live**, 3 gated | `_BURN_BIN`, `_HAS_RUST_195 and CROWDGPT_RUN_RUST_TESTS=1` |
| Docker hardware compose overlays (`cpu`/`cuda`/`cuda-noruntime`/`rocm`/`rocm-prebuilt`/`xpu`) | `DockerHardwareProfileGoldenPathTests` (2, 6 subtests) | **1 live (6 subtests)**, 1 gated | `_HAS_DOCKER_DAEMON` |
| OS Bootstrappers (`install.sh`, `install.bat`, `detect_amd_gpu.ps1`) | `OsInstallerBootstrapGoldenPathTests` (5) | **2 live**, 3 gated | `win32`, `_PWSH_BIN` |
| Cross-Platform Installer & Icons (`icons.py`, `win_icon.py`, Win/Mac) | `CrossPlatformInstallerAndIconsGoldenPathTests` (3) | **1 live**, 2 gated | `darwin`, `win32` |
| Native Desktop Window (`gui.py` drain, exit 4, native `pywebview`) | `NativeDesktopWindowGoldenPathTests` (3) | **2 live**, 1 gated | `_HAS_NATIVE_DISPLAY and _HAS_PYWEBVIEW and CROWDGPT_RUN_NATIVE_GUI_TESTS=1` |

---

## 6. Auditable QA Video Suite (`gp1`–`gp10`)

Every QA scenario produces an H.264 MP4, a matching 5-swimlane mock-impact timeline PNG
(`<id>_timeline.png`), and an audited `qa_manifest.json` entry:

| Clip | Surface & Scenario | Execution on AMD Linux Host |
| --- | --- | --- |
| `gp1_install_uninstall` | Fresh install → `--version` → `--doctor --json` → uninstall | Real CLI in temp `HOME` + SVG chrome |
| `gp2_account_onboarding` | `--register`, duplicate `409`, bad password `401`, valid `--login` | Real CLI + `FakeCoordinator` |
| `gp3_anonymous_contribution` | `--anon` CPU round (accepted) + HTTP `422` rejection | Real CPU PyTorch + `FakeCoordinator` + `TINY_OVERRIDES` |
| `gp4_logged_in_and_logging` | `--token` round + `CROWDGPT_LOG_FILE=1` redaction audit | Real CPU PyTorch + real `client.log` redaction |
| `gp5_shutdown_and_recovery` | Live `SIGTERM` drain (`rc=0`), `SIGKILL (-9)`, clean restart | Real OS signals + `slow-submit` gate |
| `gp6_web_ui_live` | `--web --web-auth token`, login, visible dropdowns, live round, logout | Real Chromium + `--web` + **real AMD RX 9070 XT ROCm** |
| `gp7_docker_managed_ui` | `--web --no-update`, 5 screens, managed footer, `/api/repair` refusal | Real Chromium + `--web --no-update` |
| `gp8_desktop_gui` | Desktop `client.html` + real `jsapi.Api()`, 5 screens, dropdowns, live round, Update modal | Real Chromium + **real `jsapi.Api()` + real AMD ROCm** (thin HTTP/SSE bridge only) |
| `gp9_tui_rich_live` | Full-screen Rich TUI (`--headless --tui`), live stats, `'s'`/`'x'` controls, summary | Native Rich `Console.export_svg()` + **real AMD ROCm** |
| `gp10_headless_cli` | `--headless --no-tui`: no-auth `rc=2`, bad-pw `rc=2`, `--dry-run`, inline login round | Real headless CLI + CPU PyTorch |
