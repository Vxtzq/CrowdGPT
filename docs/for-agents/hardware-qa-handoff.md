# Hardware & OS Golden-Path QA Handoff (for Contributors & Coding Agents)

This handoff lets a contributor (or their coding agent) on **NVIDIA CUDA, Low-VRAM / MX250,
Dual/Multi-GPU, Apple Silicon macOS (MPS), Intel Arc (XPU), Windows (PowerShell / DirectML /
installer / Win32 icon), Rust Burn, Docker, or Native Desktop GUI (`pywebview`)** prepare their
environment, run the existing hardware/OS-gated golden-path E2E suites, expand tests where gaps
remain, capture subprocess-aware coverage, and report verifiable results following CrowdGPT's
testing strategy.

Required reading before making any changes:
- [Testing Strategy](../for-devs/qa/testing-strategy.md)
- [Golden-Path Tests & Coverage](../for-devs/qa/golden-path-tests-coverage.md)
- [Testing Coverage Gaps & Non-Golden-Path Map](../for-devs/qa/testing-coverage-gaps.md)
- [Manual QA Guide](../guides/manual-qa-golden-paths.md)

---

## 1. Copy-Paste Starter Prompt for Your Coding Agent

Hand this prompt directly to your coding agent from the root of your CrowdGPT checkout (fill in
the `<...>` placeholder with your actual machine):

```text
Read docs/for-agents/hardware-qa-handoff.md and docs/for-devs/qa/testing-strategy.md first.

My machine is: <OS, CPU, GPU(s), VRAM, driver/ROCm/CUDA/Xcode/Rust versions>.

Your goal:
1. Prepare the local Python/toolchain environment for my real hardware without mocking GPUs or OS runtimes.
2. Verify that CrowdGPT detects my hardware and that the gated tests for my rig in
   tests/test_e2e/test_golden_path_gpu_hardware.py and
   tests/test_e2e/test_golden_path_platforms_and_burn.py actually RUN (not skip).
3. Run those golden-path suites live (and fix any real hardware/OS bugs they uncover, or expand
   coverage for my platform while obeying the strict-minimum-mocks rule).
4. Optionally measure subprocess-aware coverage outside the repo (COVERAGE_FILE in temp dir).
5. Verify `ruff check .` and `ruff format --check .` pass, and produce the structured QA report
   from Section 8 of docs/for-agents/hardware-qa-handoff.md.
```

---

## 2. Non-Negotiable Testing Strategy Rules

Every contributor and agent **must** follow these rules (see
[testing-strategy.md](../for-devs/qa/testing-strategy.md)):

1. **Strict minimum of mocks:**
   - **Allowed test doubles only:** `FakeCoordinator` (`tests/support/fake_coordinator.py`) for
     offline local HTTP coordinator/Hugging Face responses, and `TINY_OVERRIDES` (2-layer model
     geometry in `tests/support/golden_path.py`) so real training rounds complete in seconds
     instead of hours, inside an isolated temporary `HOME`.
   - **Never mock hardware or runtimes:** Do **not** mock `torch.cuda`, `torch.backends.mps`,
     `torch.xpu`, `torch_directml`, GPU drivers, `crowdgpt-burn`, PowerShell/cmd/bash, or native
     OS GUI/installer hooks inside golden-path E2E tests.
2. **Never downgrade or bypass failing real-hardware assertions:**
   - All user-facing hardware and OS surfaces are **first-class golden paths**.
   - If a gated test fails on your real hardware/OS, investigate whether it is a **real product bug**
     in CrowdGPT or a test-harness portability bug. Fix the root cause — never weaken an assertion
     or add a fake mock just to get a green check.
3. **Never import `torch` at module import time in pytest test files:**
   - Keep `golden_path.FULL_STACK` (`importlib.util.find_spec(...)`) and subprocess accelerator
     probes (see `_probe_local_accelerators()` in
     `tests/test_e2e/test_golden_path_gpu_hardware.py`) so `pytest-xdist` workers that also run
     `stub_client` unit tests never collide with C-extension imports.
4. **Respect CI job budgets and gating:**
   - Every hardware/OS/toolchain-specific test must be cleanly gated with
     `@unittest.skipUnless(...)` and a clear reason string so stubbed CPU CI (`checks` on
     Ubuntu/Windows) and CPU-torch CI (`unit-tests-torch`) skip it cleanly and stay within budget.
   - Expensive native-window or Rust compilation tests must stay opt-in via environment variables
     (`CROWDGPT_RUN_NATIVE_GUI_TESTS=1`, `CROWDGPT_RUN_RUST_TESTS=1`).
5. **Keep the repository clean and formatted:**
   - Write coverage artifacts, logs, and QA videos **outside** the git checkout (e.g. `/tmp` or
     `$env:TEMP`). Never commit `.coverage*` files or MP4s.
   - Run `ruff check .` and `ruff format --check .` (pinned `ruff==0.17.6` in `pyproject.toml`).
   - If you fix a user-facing file (e.g. `client.py`, `crowdgpt/**`, `installer.py`, `uninstall.py`,
     `burn_gui.py`, `detect_amd_gpu.ps1`), check `python scripts/changelog.py needs-note` and add a
     concise note in `changes/next/` (see `changes/README.md`).

---

## 3. Step-by-Step Environment Setup by Hardware / OS

Always start from the target branch (`git status -sb` clean) and install the matching real stack:

| Rig / Platform | Environment Setup | Hardware Verification Command |
| --- | --- | --- |
| **NVIDIA CUDA** (single GPU, Low-VRAM/MX250, or Multi-GPU) | `uv sync --extra cuda` | `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"` |
| **AMD ROCm on Linux** (single, hybrid iGPU, or Multi-GPU) | `uv sync --extra rocm` | `uv run python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"` |
| **Apple Silicon macOS (MPS)** | `uv sync --extra cpu` (macOS PyTorch includes MPS) | `uv run python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"` |
| **Intel Arc / Data Center (XPU)** | `uv sync --extra xpu` | `uv run python -c "import torch; print(torch.__version__, hasattr(torch, 'xpu') and torch.xpu.is_available())"` |
| **Windows + PowerShell + DirectML** | Run `install.bat` (or create a Python 3.11 venv with `requirements.txt` + `torch-directml` + `pytest pytest-cov httpx pyyaml cryptography`) | `python -c "import torch_directml; print(torch_directml.is_available(), torch_directml.device_name(0))"` |
| **Rust Burn binary & crate** (`crowdgpt_burn/`) | Install Rust `>= 1.95`, then `cargo build --release --manifest-path crowdgpt_burn/Cargo.toml` and add `crowdgpt_burn/target/release` to `PATH` | `rustc --version && crowdgpt-burn --version` |
| **Docker hardware overlays** | Ensure Docker Engine + Compose v2 daemon is running and accessible by your user | `docker info --format '{{.ServerVersion}}' && docker compose version` |
| **Native Desktop GUI (`pywebview`)** | Active graphical session (`DISPLAY`/`WAYLAND_DISPLAY` on Linux, or Windows/macOS desktop) with `pywebview` installed (`uv sync --extra <backend>`) | `uv run python -c "import webview; print(webview.__file__)"` |

---

## 4. Target Test Matrix (What Must Run Live on Your Rig)

Run with `-n 0 -v -rs` first so you can inspect every `PASSED` vs `SKIPPED` reason directly.
**Verify that the test class for your rig shows `PASSED`, not `SKIPPED`.**

| Rig / Platform | Command to Run Live | Expected Live Classes / Tests | Key Currently-Uncovered Code Lit Up |
| --- | --- | --- | --- |
| **NVIDIA CUDA** (1 GPU) | `uv run pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py -k "NvidiaCuda or NvidiaLowVram" -v -rs` | `NvidiaCudaGpuGoldenPathTests` (3) + `NvidiaLowVramMx250GoldenPathTests` (2) — **5 passed** | `crowdgpt/client/training/lowmem/mx250/{budget,engram_pages,head,tiled}.py` (378 stmts), CUDA paths in `kernels.py`, `hardware.py`, `vram_budget.py` |
| **Dual / Multi-GPU** (≥2 discrete CUDA or ROCm GPUs) | `uv run pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py -k "MultiGpu" -v -rs` | `MultiGpuGoldenPathTests` (3) — **3 passed** | `crowdgpt/client/training/multigpu.py`, `--gpus 0,1`, `--gpus all`, concurrent `--gpu N` locking |
| **Apple Silicon macOS** | `uv run pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py tests/test_e2e/test_golden_path_platforms_and_burn.py -k "AppleMps or macos" -v -rs` | `AppleMpsGpuGoldenPathTests` (2) + `test_macos_installer_integration_in_temp_home` (1) — **3 passed** | MPS backend selection & unified-memory cap, macOS `.app` bundle & `icns` paths in `installer.py` |
| **Intel Arc / XPU** | `uv run pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py -k "IntelXpu" -v -rs` | `IntelXpuGpuGoldenPathTests` (2) — **2 passed** | XPU detection/training paths in `hardware.py`, `accel.py`, `backend_setup.py` |
| **Windows (OS, PowerShell, icons, DirectML)** | `pytest -n 0 tests/test_e2e/test_golden_path_platforms_and_burn.py tests/test_e2e/test_golden_path_gpu_hardware.py -k "install_bat or detect_amd_gpu or windows_installer or DirectMl" -v -rs` | `test_install_bat_help_and_unknown_flag_on_windows`, `test_detect_amd_gpu_ps1_*` (2), `test_windows_installer_integration_and_win_icon`, `WindowsDirectMlGoldenPathTests` (1 if `torch-directml`) | `install.bat`, `detect_amd_gpu.ps1`, `crowdgpt/client/app/win_icon.py` (178 missed stmts), Windows branches in `installer.py` & `uninstall.py`, DirectML backend |
| **Rust Burn binary + crate** | `PATH="$PWD/crowdgpt_burn/target/release:$PATH" CROWDGPT_RUN_RUST_TESTS=1 uv run pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py tests/test_e2e/test_golden_path_platforms_and_burn.py -k "Burn" -v -rs` | `BurnBackendHardwareGoldenPathTests` (1) + `BurnGuiGoldenPathTests` (4) — **5 passed** (incl. 117 Rust crate tests + live `crowdgpt-burn` subprocess in `burn_gui.py`) | `burn_gui.py` live subprocess/reader loop (~193 missed stmts), `crowdgpt_burn/` |
| **Docker Daemon** | `uv run pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py -k "Docker" -v -rs` | `DockerHardwareProfileGoldenPathTests` (2 tests, 6 compose overlays) — **2 passed** | Live `docker compose config` resolution across all 6 hardware overlays |
| **Native Desktop GUI (`pywebview`)** | `CROWDGPT_RUN_NATIVE_GUI_TESTS=1 uv run pytest -n 0 tests/test_e2e/test_golden_path_platforms_and_burn.py -k "NativeDesktopWindow" -v -rs` | `NativeDesktopWindowGoldenPathTests` (3) — **3 passed** | Live `gui.run_gui()` window launch/teardown + `webviewlib` integration |

> **Full E2E sanity pass on your rig:** After verifying your target class runs live, run the full
> E2E directory to confirm no regressions on your OS/accelerator:
> ```bash
> uv run pytest -n 0 tests/test_e2e/ -v -rs
> ```

---

## 5. Measuring Subprocess-Aware Coverage on Your Rig

`pyproject.toml` configures `parallel = true`, `patch = ["subprocess"]`, and `[tool.coverage.paths]`
so child processes installed into temporary `HOME` directories fold back onto repository source files.

### Linux / macOS (bash)
```bash
COV=/tmp/crowdgpt_hw_e2e.cov
rm -f "${COV}"*
COVERAGE_FILE="$COV" uv run python -m coverage run \
  -m pytest -n 0 tests/test_e2e/test_golden_path_gpu_hardware.py \
                 tests/test_e2e/test_golden_path_platforms_and_burn.py -v -rs
COVERAGE_FILE="$COV" uv run python -m coverage combine
COVERAGE_FILE="$COV" uv run python -m coverage report --sort=cover
COVERAGE_FILE="$COV" uv run python -m coverage json -o /tmp/crowdgpt_hw_e2e.json
```

### Windows (PowerShell)
```powershell
$env:COVERAGE_FILE = Join-Path $env:TEMP "crowdgpt_hw_e2e.cov"
Remove-Item "$($env:COVERAGE_FILE)*" -ErrorAction SilentlyContinue
python -m coverage run -m pytest -n 0 `
  tests/test_e2e/test_golden_path_gpu_hardware.py `
  tests/test_e2e/test_golden_path_platforms_and_burn.py -v -rs
python -m coverage combine
python -m coverage report --sort=cover
python -m coverage json -o (Join-Path $env:TEMP "crowdgpt_hw_e2e.json")
```

Attach or paste the per-file coverage diff for the files your rig targets (e.g. `mx250/*.py`,
`multigpu.py`, `win_icon.py`, `installer.py`, `uninstall.py`, `burn_gui.py`, `gui.py`, `kernels.py`)
so we can refresh [golden-path-tests-coverage.md](../for-devs/qa/golden-path-tests-coverage.md) and
[testing-coverage-gaps.md](../for-devs/qa/testing-coverage-gaps.md).

---

## 6. Guidelines for Writing New Hardware/OS Golden-Path Tests

If your rig exposes an uncovered contributor workflow (for example: Windows Flash/Full real
`install.bat` flow, macOS `crowdgpt-uninstall --keep-data`, NVIDIA CUDA Triton/bf16 kernel checks,
Windows `win_icon.apply_windows_icon` with a real HWND, or live `crowdgpt-burn` completing a full
tiny round against `FakeCoordinator`):

1. **Reuse `tests/support/golden_path.py`:**
   - `golden_path.install_into_temp_home(home)`
   - `golden_path.build_tiny_artifacts(root)` (cached per worker)
   - `golden_path.start_coordinator(cfg, weights, shard, geometry, ...)`
   - `golden_path.run_installed_client(...)` / `golden_path.spawn_installed_client(...)`
2. **Gate cleanly on actual host capabilities:**
   - Use `@unittest.skipUnless(...)` backed by a lightweight probe (never importing `torch` in the
     parent worker).
   - Verify the test still skips cleanly in the stubbed CI environment (no `torch`/`requests`/`numpy`):
     ```bash
     uv run --isolated --no-project --python 3.11 \
       --with fastapi --with uvicorn --with httpx --with pyyaml \
       --with "opentelemetry-api<1.46" --with pytest --with pytest-xdist \
       python -m pytest tests/test_e2e/ -q
     ```
3. **Verify formatting, linting, and compilation before opening a PR:**
   ```bash
   git ls-files '*.py' | xargs python -m py_compile
   uv run ruff check .
   uv run ruff format --check .
   ```

---

## 7. Optional: Recording Auditable QA Videos on Your Hardware

If you also want to record visual QA proof on your hardware (see
[manual-qa-golden-paths.md](../guides/manual-qa-golden-paths.md)):

```bash
OUT=/tmp/crowdgpt_qa_videos
uv run python scripts/qa_record_golden_paths.py --out-dir "$OUT"
# For browser clips (GP-6 Web UI, GP-7 Docker Managed, GP-8 Desktop GUI):
uv run python scripts/qa_record_golden_paths.py --serve-visual-qa --info-file "$OUT/info.json" &
node scripts/qa_record_browser.mjs --info "$OUT/info.json" --out-dir "$OUT"
uv run python scripts/qa_record_golden_paths.py --render-timelines --out-dir "$OUT"
```

Every scenario must keep explicit `"mocks"` disclosures in `qa_manifest.json` and pass
`tests/test_e2e/test_qa_audit_recorder.py`.

---

## 8. Structured QA Handoff Report Template

When finishing a run on your hardware (whether opening a PR or commenting on an issue/PR), include
this report so maintainers can merge results cleanly:

```markdown
### Hardware / OS QA Report
- **OS & Arch:** <e.g. Windows 11 24H2 x86_64 / macOS 15.3 arm64 / Ubuntu 24.04 x86_64>
- **GPU(s) & Driver:** <e.g. RTX 4090 24 GB, NVIDIA 570.x / Apple M3 Max 36 GB / Arc A770 16 GB>
- **Runtimes:** Python <ver>, PyTorch <ver+backend>, Rust <ver or N/A>, Docker <ver or N/A>
- **Commit / Branch:** `<short-sha>` (`<branch>`)

#### Live Test Results (`pytest -n 0 ... -v -rs`)
- **Command:** `<exact command>`
- **Summary:** `<X passed, Y skipped, Z failed in Ts>`
- **Target classes confirmed LIVE (not skipped):**
  - `<ClassName>`: `<N/N passed>`

#### Coverage Highlights (if measured)
- `crowdgpt/...`: `<before%> -> <after%>` (`<covered>/<total>` stmts)

#### Bugs Found / Fixes Added
- <None, or link to commit/issue with exact traceback & root cause>

#### Checks
- `ruff check .`: pass / N/A
- `ruff format --check .`: pass / N/A
- Stubbed CI simulation: pass / N/A
```
