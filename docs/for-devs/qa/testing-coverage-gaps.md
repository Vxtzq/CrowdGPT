# Testing Coverage Gaps & Non-Golden-Path Analysis

Detailed breakdown of the **15,102 tracked Python statements** (`64.0%` of the 23,592-statement
Python codebase) that are **not** executed during the local Linux AMD golden-path E2E run — split
into **unit-covered off-path code (`7,683 stmts`, 32.6%)** and **truly untested code (`7,419 stmts`,
31.4%)** — plus non-Python directories.

Related:
- [Testing Strategy](testing-strategy.md)
- [Golden-Path Tests & Coverage](golden-path-tests-coverage.md)
- [Hardware & OS QA Handoff (for Contributors & Agents)](../../for-agents/hardware-qa-handoff.md)

---

## 1. Four-Bucket Classification of Non-Local-E2E Code

Not all code outside the local Linux AMD E2E run is an actual testing blind spot. Separating it
into 4 buckets clarifies **why** each statement was not hit here:

```mermaid
flowchart LR
    ALL["Non-Local-GP Python<br/>15,102 stmts (64.0%)"]
    B1["1. Other HW / OS (GP-Gated)<br/>3,898 stmts<br/>839 unit · 3,059 untested (78%)"]
    B2["2. Defensive Edge Cases<br/>3,984 stmts<br/>2,378 unit · 1,606 untested (40%)"]
    B3["3. Experimental / NG / Research<br/>3,787 stmts<br/>2,530 unit · 1,257 untested (33%)"]
    B4["4. Maintainer & Bench Scripts<br/>3,433 stmts<br/>1,936 unit · 1,497 untested (44%)"]

    ALL --> B1 & B2 & B3 & B4
```

| Bucket | Files | Non-Local-E2E Stmts | Unit-Covered | Truly Untested | Share of All Untested (`7,419`) | Nature of Gap |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1. Other HW / OS (Golden-Path Gated)** | 38 | 3,898 | 839 (22%) | **3,059 (78%)** | **41.2%** | First-class contributor paths requiring CUDA, MX250, Multi-GPU, MPS, XPU, DirectML, Win/Mac, Burn bin, or native display — **23 gated golden-path tests ready for maintainer rigs** |
| **2. Defensive Edge Cases** | 92 | 3,984 | 2,378 (60%) | **1,606 (40%)** | 21.6% | Self-update/repair rollback, OOM degrade ladder, stall/UI watchdogs, non-default codecs, retry/recovery branches inside `crowdgpt/client/` and `client.py` |
| **3. Experimental / NG / Research** | 18 | 3,787 | 2,530 (67%) | **1,257 (33%)** | 16.9% | `crowdgpt/ng/`, `crowdgpt/hivemind/`, `crowdgpt/research/`, opt-in `--paradigm` modes, and `crowd_v17.py` (outside standard volunteer rounds) |
| **4. Maintainer & Benchmark Scripts** | 21 | 3,433 | 1,936 (56%) | **1,497 (44%)** | 20.2% | Release signing, changelog, moderation, benchmarks, audits, and eval/QA tooling under `scripts/` + `sign.py` |
| **TOTAL** | **169** | **15,102** | **7,683 (50.9%)** | **7,419 (49.1%)** | **100.0%** | — |

**Key takeaway:** **41.2%** of all truly untested Python statements (`3,059 / 7,419`) belong to
**HW/OS-gated golden paths** rather than missing tests — running the existing gated suites on
Windows, macOS, NVIDIA CUDA, Multi-GPU, and Rust Burn runners closes a large fraction of the
repository's untested surface immediately.

---

## 2. Largest Truly Untested Hotspots (Top 14 Files)

Ranked by missed statements (`0% E2E` and `0% unit` on the Linux AMD host):

| Rank | File | Missed Stmts | Unit-Only | Local E2E | Bucket | Why Missed Here / How to Close |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | `installer.py` | **1,100** | 276 | 546 | HW/OS Gated | Windows/macOS paths, GUI installer window, and live network wheel/ROCm downloads |
| 2 | `scripts/qa_record_golden_paths.py` | **444** | 0 | 210 | Script | Live MP4 recording & `--serve-visual-qa` loops (run on demand via CLI, not pytest) |
| 3 | `crowdgpt/ng/protocol.py` | **320** | 207 | 0 | Experimental | Next-gen protocol state/wire branches without unit tests yet |
| 4 | `crowdgpt/client/model/crowd_v17.py` | **206** | 580 | 89 | Experimental | v1.7 optional branches (alternate attention/CUDA paths) |
| 5 | `crowdgpt/hivemind/loss_check.py` | **204** | 156 | 0 | Experimental | Operator-side GPU loss-check error & batch edge paths |
| 6 | `uninstall.py` | **200** | 33 | 112 | HW/OS Gated | Windows/macOS uninstall paths & interactive confirmation prompts |
| 7 | `burn_gui.py` | **193** | 0 | 232 | HW/OS Gated | Live `crowdgpt-burn` subprocess reader & `pywebview` window loop (gated on `_BURN_BIN`) |
| 8 | `crowdgpt/ng/records.py` | **180** | 0 | 0 | Experimental | Completely untested (0% E2E, 0% unit) next-gen record serialization |
| 9 | `crowdgpt/client/app/win_icon.py` | **178** | 0 | 15 | HW/OS Gated | Win32 `ctypes` / `LoadImageW` taskbar icon code (gated on `win32`) |
| 10 | `crowdgpt/hivemind/bridge.py` | **160** | 204 | 0 | Experimental | Hivemind bridge network/error branches |
| 11 | `crowdgpt/client/model/kernels.py` | **155** | 84 | 113 | HW/OS Gated | CUDA/Triton/Metal fused kernel paths not active on ROCm/CPU |
| 12 | `crowdgpt/client/training/rounds.py` | **150** | 14 | 300 | Edge Case | Rare mid-round OOM recovery, cohort timeout, and paradigm-hook branches |
| 13 | `scripts/capture_training_run.py` | **149** | 0 | 0 | Script | Offline trace capture utility (0% tested) |
| 14 | `crowdgpt/client/training/lowmem/mx250/` (`budget.py` 148, `engram_pages.py` 134, `head.py` 61, `tiled.py` 35) | **378** (combined) | 0 | 0 | HW/OS Gated | Requires NVIDIA CUDA GPU with `--vram-gb 2` (covered by `NvidiaLowVramMx250GoldenPathTests`) |

---

## 3. Non-Python & Auxiliary Codebases

Outside the Python statement totals above:

| Area | Path | Current Test Coverage Status |
| --- | --- | --- |
| **Rust Burn backend crate** | `crowdgpt_burn/` | Has its own Rust test suite (~105 tests); runs automatically in CI's cached `rust-tests` job (`.github/workflows/checks.yml`) and opt-in via `pytest` (`CROWDGPT_RUN_RUST_TESTS=1`) |
| **POSIX bootstrap installer** | `install.sh` | Live `bash -n`, `--help`, and unknown-flag checks in `OsInstallerBootstrapGoldenPathTests` |
| **Windows bootstrap installer** | `install.bat` | Live strict-ASCII + CLI contract check on all OSes; live `cmd /c` check gated on `win32` |
| **Windows AMD GPU detector** | `detect_amd_gpu.ps1` | PowerShell `-TestNames` mapping & live `Win32_VideoController` probe gated on `pwsh`/`win32` |
| **Docker hardware overlays** | `docker/docker-compose.*.yml` | All 6 overlays validated statically on all hosts; live `docker compose config` gated on Docker daemon |
| **Research / Eval / Experiments** | `research/`, `experiments/`, `eval/` | Non-contributor R&D assets; outside contributor golden path |

---

## 4. Recommended Prioritized Action Plan

1. **Run existing maintainer-gated golden-path suites on target rigs (closes ~3,059 HW/OS missed stmts with zero new mocks):**
   - **NVIDIA CUDA machine** (runs `NvidiaCudaGpuGoldenPathTests` + `NvidiaLowVramMx250GoldenPathTests` — covers all 378 stmts of `mx250/` + CUDA kernels).
   - **Dual-GPU host** (runs `MultiGpuGoldenPathTests` — covers `multigpu.py`).
   - **Windows + PowerShell & macOS runners** (run `OsInstallerBootstrapGoldenPathTests`, `CrossPlatformInstallerAndIconsGoldenPathTests`, `AppleMpsGpuGoldenPathTests`, `WindowsDirectMlGoldenPathTests` — covers `installer.py`, `uninstall.py`, `win_icon.py`, `install.bat`, `detect_amd_gpu.ps1`).
   - **Rust 1.95+ / Burn build host** (runs `test_rust_burn_crate_test_suite_passes` + `test_burn_gui_drives_real_compiled_burn_binary`).
2. **Highest-ROI runnable-on-Linux-CPU gaps (if targeting pure Python coverage):**
   - Add unit tests for `crowdgpt/ng/records.py` (180 stmts at 0%) and uncovered wire cases in `crowdgpt/ng/protocol.py` (320 missed).
   - Add unit tests for `crowdgpt/hivemind/loss_check.py` (204 missed) and `crowdgpt/hivemind/bridge.py` (160 missed).
   - Add targeted failure-injection tests for `crowdgpt/client/training/rounds.py` (150 missed) and `crowdgpt/client/app/ui_watchdog.py` (103 missed).
3. **CLI ↔ GUI parity follow-up:**
   - The parity audit in `tests/test_e2e/test_golden_path_frontend_and_parity.py` tracks 9 CLI-only flags not yet surfaced in the GUI/Web settings (intentional advanced flags vs. future UI controls).
