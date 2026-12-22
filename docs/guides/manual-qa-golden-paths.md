# Manual QA guide: reproducing the contributor golden paths

This guide explains how QA testers and developers can manually reproduce every CrowdGPT
contributor golden path locally — **without a GPU, without a production account, and without
touching the real coordinator or Hugging Face**.

Every run uses an isolated temporary `HOME` and a localhost stand-in coordinator
([tests/support/fake_coordinator.py](../../tests/support/fake_coordinator.py)), so your real
install, saved session, cached weights, and logs are never modified.

Related: [dev-mode.md](dev-mode.md), [repair-mode.md](repair-mode.md), and
[autoupdate.md](autoupdate.md).

## How the local QA sandbox works

```mermaid
flowchart LR
    FC["FakeCoordinator on 127.0.0.1<br/>/auth/*, /fl/*, /api/* + tiny weights & shard<br/>Seeded user: alice / password123"]
    W["Live Web UI (--web --web-auth token)<br/>Real installed client.py + CPU training + SSE"]
    D["Docker Managed UI (--web --no-update)<br/>Real installed client.py + managed restrictions"]
    G["Desktop GUI preview<br/>Real client.html + simulated pywebview bridge"]
    C["CLI / TUI processes<br/>install, --register, --login, --headless, SIGTERM/SIGKILL"]

    W <-->|"real HTTP + Bearer + SSE"| FC
    D <-->|"real HTTP + SSE"| FC
    C <-->|"real HTTP + Bearer"| FC
    G -.->|"rendered from client.html<br/>(simulated GPU/training events)"| FC
```

| Surface | What is real | What is simulated |
|---|---|---|
| **Web UI (GP-6)** | Installed `client.py --web`, `_TokenGate` 401/303 cookie auth, real login against `FakeCoordinator`, live SSE stream, real 8-step CPU PyTorch training & `SPK2` delta verification | Tiny 2-layer model weights & local `FakeCoordinator` |
| **Docker Managed UI (GP-7)** | Installed `client.py --web --no-update`, token auth, all 5 screens, managed footer, `/api/repair` refusal (`code="managed"`) | Local `FakeCoordinator` (no Docker daemon needed for UI checks) |
| **Desktop GUI (GP-8)** | Real `client.html` rendered via `webpage.render_gui_html` in dev mode, all screens, dialogs, charts, and controls | `window.pywebview.api` bridge (synthetic CUDA / 2× RTX 4090 / download / step events) |
| **CLI, Auth, Training & Signals (GP-1–GP-5)** | Real `installer.py`, `uninstall.py`, `client.py` processes, real HTTP auth, real CPU PyTorch rounds, real POSIX `SIGTERM` / `SIGKILL` signals | Tiny 2-layer model weights & local `FakeCoordinator` |

---

## Prerequisites

From the repository root, install the Python dependencies with CPU PyTorch (no GPU required):

```bash
uv sync --extra cpu
```

> If you already have a local virtual environment (for example `.venv/bin/python` with `torch`,
> `safetensors`, `requests`, `fastapi`, `uvicorn`, `rich`), substitute `.venv/bin/python` wherever
> `uv run python` appears below.

Optional tools — only needed if you also want to **record MP4 audit videos**:

- **CLI video recording (GP-1–GP-5):** `rsvg-convert` (`librsvg2-bin`) and `ffmpeg`
- **Browser video recording (GP-6–GP-8):** Node.js 22+ (for built-in `WebSocket`/`fetch`),
  `ffmpeg`, and a Chromium/Chrome binary (auto-detected, or set `CROWDGPT_QA_CHROME=/path/to/chrome`)

---

## Part 1: Interactive browser QA (`--serve-visual-qa`)

One command spins up a local `FakeCoordinator` (pre-seeded with the `alice` account) and all three
visual frontends at the same time in a temporary directory.

### 1. Start the local QA servers

```bash
uv run python scripts/qa_record_golden_paths.py --serve-visual-qa
```

Wait 3–5 seconds until it prints a single JSON line with the live ports and tokens (and writes the
same JSON to `/tmp/crowdgpt_visual_qa.json`, or a custom path via `--info-file`):

```json
{
  "coord_url": "http://127.0.0.1:43210",
  "web":     {"port": 54091, "token": "visual_qa_web_token_123456", "path": "/?token=visual_qa_web_token_123456"},
  "docker":  {"port": 53261, "token": "visual_qa_docker_token_1234", "path": "/?token=visual_qa_docker_token_1234"},
  "desktop": {"port": 60309, "path": "/"}
}
```

Leave this terminal running while you test. Press `Ctrl+C` when finished to cleanly terminate all
servers and delete the temporary directory.

**Pre-seeded account on `coord_url`:**

| Field | Value |
|---|---|
| Server address | The `coord_url` printed above (e.g. `http://127.0.0.1:43210`) |
| Username | `alice` |
| Password | `password123` |
| Email | `a@example.com` |
| Bearer token | `tok_visual_qa_alice` |

> `FakeCoordinator` runs with `require_auth=True` in `--serve-visual-qa`, so signed-in sessions
> (`alice` or a newly registered user) can submit training rounds, while unauthenticated `/fl/*`
> requests are rejected with HTTP `401`.

---

### 2. GP-6 — Web UI user (`--web --web-auth token`, logged-in `alice` + live CPU round)

1. **Verify the token gate (unhappy path):**
   - Open `http://127.0.0.1:<web.port>/` (without `?token=`).
   - Confirm you land on the HTTP `401` token prompt rather than the dashboard.
2. **Unlock the Web UI:**
   - Paste `visual_qa_web_token_123456` into the token field and click **Open** (or visit
     `http://127.0.0.1:<web.port>/?token=visual_qa_web_token_123456`).
   - Confirm the page redirects (`303`), sets an `HttpOnly` session cookie, and renders the login
     screen.
   - If the version/MOTD notice popup (`#motd-overlay`) appears, click its close button
     (`#motd-close`) to dismiss it.
3. **Verify invalid login feedback (optional unhappy path):**
   - Fill **Server address** = `<coord_url>`, **Username** = `alice`, **Password** = `wrongpass`.
   - Click **Sign in** and confirm an invalid-credentials error is shown without leaving the login
     view.
4. **Sign in as `alice`:**
   - Change **Password** to `password123` and click **Sign in**.
   - Confirm the dashboard opens (`#view-dashboard`) and shows `alice` in the user chip.
5. **Configure hardware & navigate screens:**
   - Open **Settings** in the left navigation bar, select **CPU** as backend, and change the VRAM
     limit (for example, `4 GB`).
   - Click through **Contributions**, **Network**, and **Leaderboard**, then return to **Overview**.
6. **Run a real local CPU training round:**
   - Click **Start training**.
   - Confirm live SSE updates appear as the client downloads the tiny weights from `coord_url`,
     trains 8 CPU steps (showing step counter, loss, and tokens/sec), uploads the `SPK2` delta
     with `alice`'s `Bearer` token, and returns to **Idle**.
   - Because the QA Web server launches with `--rounds 1`, clicking **Start training** again starts
     another fresh round.
7. **Log out:**
   - Open **Settings** → **Log out**.
   - Confirm you return to the login screen (`#view-login`).

---

### 3. GP-7 — Docker managed Web UI (`--web --no-update`)

1. **Open the managed Web UI:**
   - Visit `http://127.0.0.1:<docker.port>/?token=visual_qa_docker_token_1234` and dismiss any
     version notice popup.
2. **Continue anonymously:**
   - Click **Continue anonymously** (`#btn-anon`) and confirm the dashboard loads.
3. **Verify all 5 screens:**
   - Navigate through **Overview**, **Contributions**, **Network**, **Leaderboard**, and
     **Settings**.
4. **Verify managed container restrictions:**
   - Confirm the footer shows `Updates managed by the launcher`.
   - Confirm the Desktop update policy button (`#btn-upd`) is **not** rendered.
5. **Verify `/api/repair` refusal (optional, in browser DevTools Console):**
   ```js
   const orig = window.handleEvent;
   window.handleEvent = (ev, d) => { if (ev === 'repair_result') console.log('repair_result:', d); orig(ev, d); };
   await fetch('/api/repair', { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: '[]' });
   ```
   - Confirm the console logs `repair_result: { ok: false, code: "managed", ... }`.

---

### 4. GP-8 — Local Desktop GUI (`client.html` Desktop mode)

> This endpoint serves the real rendered Desktop `client.html` with an in-page `window.pywebview`
> simulator so you can verify Desktop-only UI controls and multi-GPU states in any browser without
> needing NVIDIA hardware or a native `pywebview` window.

1. **Open the Desktop preview:**
   - Visit `http://127.0.0.1:<desktop.port>/` and dismiss any version notice popup.
2. **Verify auth error & screen toggle:**
   - Enter `alice` / `wrongpass` → click **Sign in** → confirm error message appears.
   - Click **Create account** (`#go-to-register`) and switch back via **Sign in** (`#go-to-login`).
3. **Sign in & navigate all 5 screens:**
   - Sign in with `alice` / `password123`.
   - Confirm live network stats and merge history populate, then visit **Contributions**,
     **Network**, **Leaderboard**, and **Settings**.
4. **Test multi-GPU & backend selectors:**
   - In **Settings**, switch backend to **CUDA**, set VRAM limit to **4 GB**, and toggle the
     second simulated GPU checkbox (`#gpu-select input[value="1"]`).
5. **Test live visual feedback during training:**
   - Return to **Overview**, switch the loss chart tab to **Live**, and click **Start training**.
   - Confirm the download overlay progresses (`0% → 100%`), followed by step progress, live
     prediction cards, and live SVG loss chart updates.
6. **Test Stop-after-current & Stop confirmation modal:**
   - Click **Stop after current** (`#btn-stop-after-current`) and verify it toggles on.
   - Click **Stop** (`#btn-stop`) → confirm the confirmation modal opens → click **Keep training**
     (`#stop-keep`) to verify training continues → click **Stop** again → confirm **Stop**
     (`#stop-yes`) returns the client to idle.
7. **Test Desktop update settings & logout:**
   - Click the update policy button (`#btn-upd`) and select **Ask me first**.
   - Open **Settings** → **Log out** and confirm return to the login screen.

---

## Part 2: Manual CLI, Auth, Training, TUI & Signal QA (GP-1 to GP-5)

### Fast single-round CLI check (`crowdgpt-offline-round`)

To run one complete anonymous CPU training round against a local `FakeCoordinator` with zero setup:

```bash
uv run crowdgpt-offline-round
```

To manually test unhappy coordinator scenarios, pass `--scenario`:

```bash
uv run crowdgpt-offline-round --scenario submit-422      # coordinator rejects uploaded delta (HTTP 422)
uv run crowdgpt-offline-round --scenario submit-503      # direct upload 503 -> chunked async fallback
uv run crowdgpt-offline-round --scenario hf-fallback     # HF 500 -> inline coordinator weight stream
uv run crowdgpt-offline-round --scenario wait            # coordinator replies "wait for peers" first
uv run crowdgpt-offline-round --scenario bad-chunk       # first upload chunk 500 -> retried cleanly
uv run crowdgpt-offline-round --scenario refused         # HTTP 403 refusal -> exits without training
uv run crowdgpt-offline-round --scenario update-required # HTTP 426 outdated client -> exits cleanly
```

Pass `--help` to list every scenario, `--profile full` to use cached full-size weights, or
`-- --tui` to forward extra flags to `client.py`.

---

### Manual walkthrough of GP-1 to GP-5 in an isolated install folder

The client stores `checkpoints/` and `logs/` next to `client.py`
([crowdgpt/client/core/storage.py](../../crowdgpt/client/core/storage.py)). To keep your checkout
and real `~/.local/share/crowdgpt` untouched, first copy the client into a disposable folder:

```bash
export QA_HOME="$(mktemp -d /tmp/crowdgpt-manual-qa-XXXXXX)"
export QA_APP="$QA_HOME/.local/share/crowdgpt"
mkdir -p "$QA_APP"
cp client.py client.html uninstall.py "$QA_APP/"
cp -R crowdgpt "$QA_APP/crowdgpt"
export CROWDGPT_UPDATE_POLICY=off
```

#### GP-1 — Install, `--version`, `--doctor --json` & Uninstall

```bash
# 1) Verify installed client version and read-only diagnostics
HOME="$QA_HOME" CROWDGPT_LOG_FILE=0 uv run python "$QA_APP/client.py" --version
HOME="$QA_HOME" CROWDGPT_LOG_FILE=0 uv run python "$QA_APP/client.py" --doctor --json

# 2) Dry-run uninstall preview against the disposable install
HOME="$QA_HOME" CROWDGPT_INSTALL_DIR="$QA_APP" uv run python uninstall.py --dry-run
```

Check that `--version` exits `0`, `--doctor --json` outputs valid JSON with `client_version`,
`python`, and `checks`, and `uninstall.py --dry-run` lists `$QA_APP` and exits `0`. (Run
`uninstall.py --yes` at the very end of your session if you also want to verify actual removal.)

#### GP-2 — Account onboarding against the local `FakeCoordinator`

With `--serve-visual-qa` running in Terminal 1, export its `coord_url` in Terminal 2:

```bash
export COORD_URL="http://127.0.0.1:<coord_port>"   # copy coord_url from Terminal 1

# 1) Register a new contributor -> exit 0
HOME="$QA_HOME" CROWDGPT_LOG_FILE=0 uv run python "$QA_APP/client.py" --register \
  --server "$COORD_URL" --user bob --email b@example.com --password password123

# 2) Duplicate registration (unhappy path) -> HTTP 409, non-zero exit
HOME="$QA_HOME" CROWDGPT_LOG_FILE=0 uv run python "$QA_APP/client.py" --register \
  --server "$COORD_URL" --user bob --email b2@example.com --password password123

# 3) Wrong password (unhappy path) -> HTTP 401, non-zero exit
HOME="$QA_HOME" CROWDGPT_LOG_FILE=0 uv run python "$QA_APP/client.py" --login \
  --server "$COORD_URL" --user alice --password wrongpass

# 4) Valid login -> exit 0, saves $QA_APP/checkpoints/auth_token.json
HOME="$QA_HOME" CROWDGPT_LOG_FILE=0 uv run python "$QA_APP/client.py" --login \
  --server "$COORD_URL" --user alice --password password123
cat "$QA_APP/checkpoints/auth_token.json"
```

#### GP-3 & GP-4 — Logged-in round, Bearer auth & secret-redacted file logging (`CROWDGPT_LOG_FILE=1`)

Because `--serve-visual-qa` serves the **tiny 2-layer model** for fast CPU training, launch the
disposable copy through `scripts/offline_round.py _client` so the client uses the matching tiny
model dimensions against `COORD_URL`:

```bash
TINY_CFG='{"DIM":32,"N_LAYERS":2,"N_HEADS":4,"N_KV_HEADS":2,"HEAD_DIM":8,"MLP_HIDDEN":64,"MAX_SEQ_LEN":64,"ENG_NUM_BUCKETS":4099}'

HOME="$QA_HOME" \
CROWDGPT_MODELDATA_ENDPOINT="$COORD_URL" \
CROWDGPT_LOG_FILE=1 \
CROWDGPT_UPDATE_POLICY=off \
HF_HUB_OFFLINE=1 \
uv run python scripts/offline_round.py _client "$QA_APP" "$TINY_CFG" \
  --headless --no-tui --backend cpu --rounds 1 \
  --no-update --no-tokenizer \
  --token tok_visual_qa_alice \
  --server "$COORD_URL"
```

After exit `0`, verify that `$QA_APP/logs/client.log` was written with mode `0600` and never
leaked the token:

```bash
ls -l "$QA_APP/logs/client.log"
grep -F "tok_visual_qa_alice" "$QA_APP/logs/client.log" && echo "FAIL: token leaked!" || echo "PASS: token redacted"
```

#### GP-5 — Interactive Rich TUI (`--tui`), graceful `SIGTERM` & hard `SIGKILL` recovery

1. **Interactive Rich TUI (`--headless --tui`):** run the command from GP-4 with `--tui` instead of
   `--no-tui` and `--rounds 2`. While running, test the keyboard shortcuts:
   - `s` or `Space`: pause / resume
   - `x`: toggle **Stop after current round**
   - `q` or `Ctrl+C`: quit gracefully (exit `0`)
2. **Graceful `SIGTERM` mid-round:** launch with `--rounds 2` (or in a separate terminal while a
   round is running) and send `kill -TERM <pid>`. Confirm the process exits cleanly with code `0`
   (if an upload is already in flight, it drains the upload first; sending a second `SIGTERM`
   forces immediate exit `130`).
3. **Hard `SIGKILL` crash & clean recovery:** send `kill -KILL <pid>` mid-round, then re-run the
   same `--rounds 1` command against `$QA_APP` and confirm it completes cleanly with exit `0`.

Clean up the temporary directory when done:

```bash
rm -rf "$QA_HOME"
```

---

## Part 3: Automated E2E tests & auditable MP4 video recording

### Run the full golden-path E2E test suite

```bash
uv run pytest tests/test_e2e/
```

### Record all 5 CLI/terminal audit videos + `qa_manifest.json` (GP-1–GP-5)

```bash
uv run python scripts/qa_record_golden_paths.py --out-dir /tmp/crowdgpt-qa
# Or run specific golden paths only:
uv run python scripts/qa_record_golden_paths.py --out-dir /tmp/crowdgpt-qa --only gp1 gp4
```

This writes `gp1_install_uninstall.mp4` through `gp5_shutdown_and_recovery.mp4` plus a
machine-readable `/tmp/crowdgpt-qa/qa_manifest.json` containing pass/fail verdicts and metadata.

### Record all 3 browser audit videos (GP-6–GP-8)

```bash
# Terminal 1: start FakeCoordinator + Web UI + Docker UI + Desktop GUI
uv run python scripts/qa_record_golden_paths.py \
  --serve-visual-qa --info-file /tmp/crowdgpt_visual_qa.json

# Terminal 2: drive headless Chromium over CDP with visible cursor & step HUD
node scripts/qa_record_browser.mjs \
  --info /tmp/crowdgpt_visual_qa.json --out-dir /tmp/crowdgpt-qa
# Or record a single frontend:
node scripts/qa_record_browser.mjs \
  --info /tmp/crowdgpt_visual_qa.json --out-dir /tmp/crowdgpt-qa --only gp6_web_ui_live
```

This writes `gp6_web_ui_live.mp4`, `gp7_docker_managed_ui.mp4`, and `gp8_desktop_gui.mp4`.

---

## Golden-path reference matrix

| ID | Contributor task | Video artifact | Automated E2E test file |
|---|---|---|---|
| **GP-1** | Install, `--version`, `--doctor --json`, uninstall | `gp1_install_uninstall.mp4` | [test_golden_path_install.py](../../tests/test_e2e/test_golden_path_install.py), [test_golden_path_diagnostics_and_logging.py](../../tests/test_e2e/test_golden_path_diagnostics_and_logging.py) |
| **GP-2** | Account onboarding (`--register`, 409, 401, `--login`) | `gp2_account_onboarding.mp4` | [test_golden_path_account_onboarding.py](../../tests/test_e2e/test_golden_path_account_onboarding.py) |
| **GP-3** | Anonymous contribution (`--anon` happy round + HTTP 422) | `gp3_anonymous_contribution.mp4` | [test_golden_path_anonymous_contribution.py](../../tests/test_e2e/test_golden_path_anonymous_contribution.py) |
| **GP-4** | Logged-in contribution, Bearer audit & redacted `client.log` | `gp4_logged_in_and_logging.mp4` | [test_golden_path_logged_in_contribution.py](../../tests/test_e2e/test_golden_path_logged_in_contribution.py) |
| **GP-5** | Graceful `SIGTERM` drain, double `SIGTERM`, `SIGKILL` recovery & TUI | `gp5_shutdown_and_recovery.mp4` | [test_golden_path_shutdown_and_recovery.py](../../tests/test_e2e/test_golden_path_shutdown_and_recovery.py), [test_golden_path_web_and_tui.py](../../tests/test_e2e/test_golden_path_web_and_tui.py) |
| **GP-6** | Web UI user (`--web --web-auth token`, live CPU round & logout) | `gp6_web_ui_live.mp4` | [test_golden_path_frontend_and_parity.py](../../tests/test_e2e/test_golden_path_frontend_and_parity.py) |
| **GP-7** | Docker managed Web UI (`--web --no-update`, 5 screens, repair refused) | `gp7_docker_managed_ui.mp4` | [test_golden_path_frontend_and_parity.py](../../tests/test_e2e/test_golden_path_frontend_and_parity.py) |
| **GP-8** | Local Desktop GUI (`client.html` Desktop mode + CLI/GUI parity) | `gp8_desktop_gui.mp4` | [test_golden_path_frontend_and_parity.py](../../tests/test_e2e/test_golden_path_frontend_and_parity.py) |

---

## Troubleshooting

- **Version notice popup hides the login screen:** click the close button (`#motd-close`) on the
  notice banner; `qa_record_browser.mjs` dismisses it automatically before interacting.
- **`No Chromium/Chrome binary found` when recording browser videos:** install Chromium or point
  `CROWDGPT_QA_CHROME=/path/to/chromium` before running `node scripts/qa_record_browser.mjs`.
- **`rsvg-convert` or `ffmpeg` not found when recording CLI videos:** install `librsvg2-bin` and
  `ffmpeg` (not needed for interactive `--serve-visual-qa` or `pytest`).
- **Port already in use or stale servers:** `--serve-visual-qa` picks ephemeral localhost ports
  automatically; if a previous run was killed with `-9`, check for lingering `client.py --web`
  processes and terminate them.
