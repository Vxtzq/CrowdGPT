#!/usr/bin/env bash
# ============================================================
# CrowdGPT GUI bootstrap installer — v6
#
# Bootstrap responsibilities (small on purpose):
#   1. git + uv
#   2. clone / sync repo (from SCRIPT_DIR, cwd-safe)
#   3. find logo files, pass to installer.py
#   4. download Python 3.11 (python-build-standalone)
#   5. installer venv + PyQt6 WebEngine + qtpy
#   6. verify Qt backend imports
#   7. launch installer.py (GUI or headless)
#
# All install logic lives in installer.py and streams to the GUI.
#
# v6 vs v5:
#   - BASH_SOURCE unbound fix: use ${BASH_SOURCE+x} set-test
#   - every failure path pauses with a readable message
# ============================================================

if [ -z "${BASH_VERSION:-}" ]; then
    echo "ERROR: This script requires bash, not sh."
    echo "  Run:  bash $0 $*"
    exit 1
fi

set -Eeuo pipefail

REPO_URL="https://github.com/Vxtzq/CrowdGPT.git"
INSTALLER_URL="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/installer.py"
REPO_DIR="CrowdGPT"
BACKEND_OVERRIDE=""
LAUNCH=1
INTEGRATE=1
HEADLESS=0
DEBUG=0
KEEP_OPEN=0
DIR_EXPLICIT=0
OWNED=0   # 1: the checkout is the installer's own folder (not the one the script was run from)

if [ -t 1 ]; then
    BOLD=$'\033[1m'; RED=$'\033[31m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; BLUE=$'\033[34m'; RESET=$'\033[0m'
else
    BOLD=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; RESET=""
fi

pause_if_interactive() {
    if [[ -t 0 ]]; then
        echo
        read -r -p "Press Enter to close..." _ || true
    fi
}

log()  { printf '\n%s[INFO]%s %s\n' "$BLUE" "$RESET" "$*"; }
ok()   { printf '%s[ OK ]%s %s\n' "$GREEN" "$RESET" "$*"; }
warn() { printf '%s[WARN]%s %s\n' "$YELLOW" "$RESET" "$*" >&2; }
die()  { printf '\n%s[FAIL]%s %s\n' "$RED" "$RESET" "$*" >&2; pause_if_interactive; exit 1; }

trap 'rc=$?; printf "\n%s[FAIL]%s failed near line %s (exit %s)\n" "$RED" "$RESET" "$LINENO" "$rc" >&2; pause_if_interactive; exit $rc' ERR
INSTALLER_TMP=""
cleanup_installer_tmp() { if [[ -n "${INSTALLER_TMP:-}" ]]; then rm -f "$INSTALLER_TMP" || true; fi; }
trap cleanup_installer_tmp EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            [[ -n "${2:-}" ]] || die "--backend requires a value (nvidia|amd|intel|apple|cpu)"
            BACKEND_OVERRIDE="$2"; shift 2 ;;
        --dir)
            [[ -n "${2:-}" ]] || die "--dir requires a path"
            REPO_DIR="$2"; DIR_EXPLICIT=1; shift 2 ;;
        --no-launch)    LAUNCH=0; shift ;;
        --no-integrate) INTEGRATE=0; shift ;;
        --headless)     HEADLESS=1; shift ;;
        --debug)        DEBUG=1; shift ;;
        --keep-open)    KEEP_OPEN=1; shift ;;
        --help|-h)
            cat <<EOF
CrowdGPT installer (GUI bootstrap)

Options:
  --backend <name>   Force: nvidia | amd | intel | apple | cpu
  --dir <path>       Directory to install into (default: ./CrowdGPT)
  --no-launch        Install only, don't start the client
  --no-integrate     Skip desktop / command integration
  --headless         Skip GUI, use text-mode installer
  --debug            Enable set -x tracing
  --keep-open        Pause before exit even on success
EOF
            exit 0
            ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done

[[ "$DEBUG" -eq 1 ]] && set -x

echo
echo "============================================================"
echo "               CrowdGPT Installer (GUI)"
echo "============================================================"
echo

# ── 1. git ──
# On a Mac without Command Line Tools /usr/bin/git is only a stub that opens the install dialog.
if [[ "$(uname -s)" == "Darwin" ]] && ! xcode-select -p >/dev/null 2>&1; then
    xcode-select --install >/dev/null 2>&1 || true  # the dialog may already be open
    die "Install the Xcode Command Line Tools (dialog opened), then rerun"
fi
if ! command -v git >/dev/null 2>&1; then
    log "Installing git..."
    if [[ "$(uname -s)" == "Darwin" ]]; then
        command -v brew >/dev/null 2>&1 && brew install git || die "Install git and rerun"
    else
        if   command -v apt-get >/dev/null 2>&1; then sudo apt-get update && sudo apt-get install -y git
        elif command -v dnf     >/dev/null 2>&1; then sudo dnf install -y git
        elif command -v pacman  >/dev/null 2>&1; then sudo pacman -Sy --noconfirm git
        elif command -v zypper  >/dev/null 2>&1; then sudo zypper --non-interactive install git
        else die "Unsupported package manager. Install git manually and rerun."
        fi
    fi
fi
ok "git: $(git --version | awk '{print $3}')"

# ── 2. resolve repo (SAFE under set -u, script-dir first) ──
SCRIPT_DIR="$PWD"
if [[ -n "${BASH_SOURCE+x}" ]]; then
    _self="${BASH_SOURCE[0]:-}"
    if [[ -n "$_self" ]] && [[ -f "$_self" ]]; then
        SCRIPT_DIR="$( cd -- "$( dirname -- "$_self" )" >/dev/null 2>&1 && pwd )" || SCRIPT_DIR="$PWD"
    fi
fi

if [[ "$DIR_EXPLICIT" -eq 1 ]]; then
    if [[ ! -d "$REPO_DIR/.git" ]]; then
        [[ -e "$REPO_DIR" ]] && die "$REPO_DIR exists but is not a git repo."
        log "Cloning $REPO_URL into $REPO_DIR ..."
        git clone -b release "$REPO_URL" "$REPO_DIR" || die "git clone failed"
    else
        OWNED=1
    fi
elif [[ -f "$SCRIPT_DIR/client.py" && -d "$SCRIPT_DIR/.git" ]]; then
    REPO_DIR="$SCRIPT_DIR"
elif [[ -f "client.py" && -d ".git" ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$REPO_DIR/.git" ]]; then
    OWNED=1
else
    [[ -e "$REPO_DIR" ]] && die "$REPO_DIR exists but is not a git repo."
    log "Cloning $REPO_URL into $REPO_DIR ..."
    git clone -b release "$REPO_URL" "$REPO_DIR" || die "git clone failed"
fi
cd "$REPO_DIR"

# `release` holds the signed releases; `main` is the development branch. An install the installer made
# (an earlier one cloned `main`) follows `release`; a checkout the script was run from, or any other
# branch, is left on what it is. Rerunning the installer from inside an old install (cd ~/CrowdGPT && bash
# install.sh) must not turn it into a development build: a checkout on `main` whose HEAD is an ancestor of
# origin/release is an old install (it sits on an old release commit; unreleased work is not in
# `release`), so it counts as the installer's own.
git fetch --all --prune --tags || die "git fetch failed"
BRANCH="$(git symbolic-ref --quiet --short HEAD 2>/dev/null || echo release)"
if [[ "$OWNED" -eq 0 && "$BRANCH" == "main" ]] \
   && git merge-base --is-ancestor HEAD origin/release 2>/dev/null; then
    OWNED=1
fi
SWITCH=0
if [[ "$OWNED" -eq 1 && "$BRANCH" == "main" ]]; then BRANCH=release; SWITCH=1; fi
if [[ "$OWNED" -eq 0 && "$BRANCH" == "main" ]]; then
    warn "$REPO_DIR is on 'main', the development branch: it is a development build and never updates itself."
    warn "Installs follow 'release', the branch of signed releases. To switch: git -C '$REPO_DIR' checkout release, then rerun."
    warn "Continuing on 'main'."
fi
log "Syncing to origin/$BRANCH..."
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    if [[ "$OWNED" -eq 1 ]]; then
        die "Local changes detected in $REPO_DIR.
  Files the client updated itself (client.py, client.html) count as local changes.
  If you did not edit anything, run:  git -C '$REPO_DIR' stash   (or: git -C '$REPO_DIR' checkout -- .)
  and rerun this installer, or delete '$REPO_DIR' and install again.
  If you did edit files, commit or stash your changes first."
    fi
    die "Local changes detected in $REPO_DIR. Commit or stash them before installing."
fi
if [[ "$SWITCH" -eq 1 ]]; then
    log "Switching $REPO_DIR from main to release, the branch of signed releases (git -C '$REPO_DIR' checkout main goes back)."
    git checkout -q -B "$BRANCH" "origin/$BRANCH" || die "git checkout of $BRANCH failed (is the release branch published?)"
fi
git reset --hard "origin/$BRANCH" || die "git reset failed"
ok "Synced to $(git log -1 --format='%h %s')"
# Set by tests/test_install/test_install_sync.py to run only the git part above; unset for users.
if [[ -n "${CROWDGPT_INSTALL_SYNC_ONLY:-}" ]]; then exit 0; fi

# ── 3. installer.py + logo discovery ──
INSTALLER_PY="$PWD/installer.py"
if [[ "$BRANCH" == "release" ]]; then
    log "Fetching the latest installer script from main ..."
    INSTALLER_TMP="$(mktemp "${TMPDIR:-/tmp}/crowdgpt-installer.XXXXXX.py")"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$INSTALLER_URL" -o "$INSTALLER_TMP" || true
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$INSTALLER_TMP" "$INSTALLER_URL" || true
    fi
    if [[ -s "$INSTALLER_TMP" ]] && grep -q -- '--logo-dark' "$INSTALLER_TMP"; then
        INSTALLER_PY="$INSTALLER_TMP"
        ok "Using the latest installer.py from main"
    else
        warn "Could not fetch the latest installer.py from main; using the repository copy."
        rm -f "$INSTALLER_TMP" || true
        INSTALLER_TMP=""
    fi
fi
if [[ ! -f "$INSTALLER_PY" ]]; then
    die "installer.py not found in $PWD

  The repo must contain installer.py. Fix with one of:
    git -C '$PWD' pull origin $BRANCH
    rm -rf '$PWD' && bash $0 --dir '$REPO_DIR'   # fresh clone"
fi
ok "installer.py found"

if ! grep -q -- '--logo-dark' "$INSTALLER_PY"; then
    die "installer.py is outdated (no --logo-dark flag).

  This bootstrap passes --logo / --logo-dark to installer.py.
  Pull the latest installer.py (it must contain:
    p.add_argument(\"--logo\", ...)
    p.add_argument(\"--logo-dark\", ...)
  ) then rerun."
fi

LOGO_LIGHT=""
LOGO_DARK=""
for cand in docs/logo-app.svg docs/logo-app.png docs/logo-black.svg; do
    if [[ -f "$PWD/$cand" ]]; then LOGO_LIGHT="$PWD/$cand"; break; fi
done
for cand in docs/logo-app.svg docs/logo-app.png docs/logo-white.svg; do
    if [[ -f "$PWD/$cand" ]]; then LOGO_DARK="$PWD/$cand"; break; fi
done

if [[ -z "$LOGO_LIGHT" ]]; then
    warn "No logo found under docs/ — installer will show the 'C' fallback."
    warn "Expected: docs/logo-app.svg (or .png), or docs/logo-black/white.svg"
elif [[ "$LOGO_LIGHT" == *"logo-black"* || "$LOGO_LIGHT" == *"logo-white"* ]]; then
    warn "Only monochrome logo found ($(basename "$LOGO_LIGHT"))."
    warn "Add docs/logo-app.svg for a proper full-colour logo."
else
    ok "Logo: ${LOGO_LIGHT#$PWD/}"
fi
[[ -n "$LOGO_DARK" && "$LOGO_DARK" != "$LOGO_LIGHT" ]] && ok "Dark logo: ${LOGO_DARK#$PWD/}"

# ── 4. uv ──
if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        die "Need curl or wget to bootstrap uv"
    fi
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv installed but not on PATH"
ok "uv: $(uv --version | awk '{print $2}')"

# ── 5. Python 3.11 ──
log "Fetching Python 3.11 ..."
uv python install 3.11 >/dev/null 2>&1 || die "Failed to download Python 3.11 via uv"
ok "Python 3.11 ready"

if [[ "$HEADLESS" -eq 0 ]] && [[ "$(uname -s)" != "Darwin" ]] \
    && [[ -z "${DISPLAY:-}" ]] && [[ -z "${WAYLAND_DISPLAY:-}" ]]; then
    warn "No display detected — using headless installer; skipping the GUI runtime."
    HEADLESS=1
fi

# ── 6. Installer venv + WebView ──
INSTALLER_VENV="$PWD/.installer-venv"
log "Creating installer venv at $INSTALLER_VENV ..."
rm -rf "$INSTALLER_VENV"
uv venv --python 3.11 --clear "$INSTALLER_VENV" >/dev/null 2>&1 \
    || die "Failed to create installer venv"

WEBVIEW_OK=0
if [[ "$HEADLESS" -eq 1 ]]; then
    log "Headless install: skipping the WebView runtime."
elif [[ "$(uname -s)" == "Darwin" ]]; then
    log "Installing pywebview for the macOS cocoa backend..."
    uv pip install --python "$INSTALLER_VENV/bin/python" --quiet pywebview \
        || die "Failed to install pywebview"
    WEBVIEW_OK=1
else
    log "Downloading WebView runtime (PyQt6 + WebEngine + qtpy, ~208 MB)..."
    uv pip install --python "$INSTALLER_VENV/bin/python" --quiet \
        pywebview "pywebview[qt]" qtpy pyqt6 pyqt6-webengine \
        || warn "WebView dependencies unavailable; continuing in headless mode"

    # ── 7. Verify Qt backend ──
    if "$INSTALLER_VENV/bin/python" - <<'PY' >/dev/null 2>&1
from qtpy import QtCore
from PyQt6 import QtWidgets, QtWebEngineWidgets
from PyQt6.QtSvg import QSvgRenderer
import webview.platforms.qt
print("qt-ok")
PY
    then
        WEBVIEW_OK=1
        ok "Qt WebEngine OK"
    else
        warn "Qt WebEngine could not load in this environment."
        warn "Common missing system libs on Debian / Ubuntu:"
        warn "  sudo apt install -y \\"
        warn "      libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \\"
        warn "      libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 \\"
        warn "      libxcb-xinerama0 libxcb-xkb1 libegl1 libgl1"
        warn "Continuing in headless mode (full install still runs)."
    fi
fi

# ── 8. Decide GUI vs headless ──
ARGS=( --repo-dir "$PWD" )
[[ -n "$BACKEND_OVERRIDE" ]] && ARGS+=( --backend "$BACKEND_OVERRIDE" )
[[ "$LAUNCH"    -eq 0 ]] && ARGS+=( --no-launch )
[[ "$INTEGRATE" -eq 0 ]] && ARGS+=( --no-integrate )
[[ -n "$LOGO_LIGHT" ]] && ARGS+=( --logo "$LOGO_LIGHT" )
[[ -n "$LOGO_DARK"  ]] && ARGS+=( --logo-dark "$LOGO_DARK" )

if [[ "$HEADLESS" -eq 0 ]]; then
    if [[ "$WEBVIEW_OK" -ne 1 ]]; then
        warn "No working WebView backend — switching to headless mode."
        HEADLESS=1
    elif [[ "$(uname -s)" != "Darwin" ]] \
        && [[ -z "${DISPLAY:-}" ]] \
        && [[ -z "${WAYLAND_DISPLAY:-}" ]]; then
        warn "No display detected — switching to headless mode."
        HEADLESS=1
    fi
fi
[[ "$HEADLESS" -eq 1 ]] && ARGS+=( --headless )

# ── 9. Launch ──
echo
log "Launching: $INSTALLER_VENV/bin/python $INSTALLER_PY ${ARGS[*]}"
echo

rc=0
"$INSTALLER_VENV/bin/python" "$INSTALLER_PY" "${ARGS[@]}" || rc=$?

if [[ $rc -ne 0 ]]; then
    echo
    warn "installer.py exited with code $rc"
    warn "Re-run in debug mode for a detailed trace:"
    warn "  bash $0 --debug --keep-open ${ARGS[*]}"
    warn "Or headless (writes readable log even without a display):"
    warn "  bash $0 --headless ${ARGS[*]} 2>&1 | tee /tmp/crowdgpt-install.log"
fi

rm -rf "$INSTALLER_VENV" >/dev/null 2>&1 || true

if [[ $rc -ne 0 ]] || [[ "$KEEP_OPEN" -eq 1 ]]; then
    pause_if_interactive
fi

exit $rc
