#!/usr/bin/env bash
# Portable launcher for crowdgpt-rs.
#
# On Linux the CUDA user-space libraries (libcublas, libnvrtc) are loaded at
# runtime, either from the system CUDA toolkit or from an existing CrowdGPT
# Python virtualenv. ROCm needs no extra setup: libamdhip64, libhipblas and
# libhiprtc are found automatically (ROCM_PATH / HIP_PATH or /opt/rocm/lib).
# On macOS the binary runs directly using the system Metal framework.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/target/release/crowdgpt-rs"

if [ ! -x "$BIN" ]; then
  echo "run.sh: $BIN not found; run 'cargo build --release' first" >&2
  exit 1
fi

if [ "$(uname -s)" != "Linux" ]; then
  exec "$BIN" "$@"
fi

# Build a list of candidate library directories. LD_LIBRARY_PATH is only
# extended when CUDA support libraries are actually present.
DIRS=""
add_lib_dir() {
  [ -d "$1" ] || return 0
  case ":$DIRS:" in
    *":$1:"*) ;;
    *) DIRS="$DIRS:$1" ;;
  esac
}

# 1) Explicit override: a directory containing cublas/nvrtc (e.g. the
#    site-packages/nvidia directory from pip packages).
if [ -n "${CROWDGPT_NVIDIA_DIR:-}" ]; then
  for d in "$CROWDGPT_NVIDIA_DIR"/*/lib; do add_lib_dir "$d"; done
fi
# 2) CrowdGPT Python venv, if present (kept compatible with the official client).
VENV_NV="${CROWDGPT_VENV_NVIDIA:-}"
if [ -z "$VENV_NV" ]; then
  for d in "$HOME"/.local/share/crowdgpt/.venv/lib/python3.*/site-packages/nvidia; do
    [ -d "$d" ] && VENV_NV="$d" && break
  done
  VENV_NV="${VENV_NV:-$HOME/.local/share/crowdgpt/.venv/lib/python3/site-packages/nvidia}"
fi
for d in "$VENV_NV"/*/lib; do add_lib_dir "$d"; done
# 3) System CUDA toolkit.
for base in /opt/cuda /usr/local/cuda /usr; do
  add_lib_dir "$base/lib64"
  add_lib_dir "$base/lib"
done

SHIM="$DIR/target/libshim"
mkdir -p "$SHIM"
if [ -d "$VENV_NV/cuda_nvrtc/lib" ] && [ -d "$VENV_NV/cublas/lib" ]; then
  ln -sf "$VENV_NV/cuda_nvrtc/lib/libnvrtc.so.12" "$SHIM/libnvrtc.so"
  ln -sf "$VENV_NV/cublas/lib/libcublas.so.12" "$SHIM/libcublas.so"
  ln -sf "$VENV_NV/cublas/lib/libcublasLt.so.12" "$SHIM/libcublasLt.so"
  DIRS="$SHIM$DIRS"
fi

if [ -n "$DIRS" ]; then
  export LD_LIBRARY_PATH="${DIRS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# The binary would otherwise link the venv libraries itself and start again.
export CROWDGPT_RS_CUDA_LIBS="${CROWDGPT_RS_CUDA_LIBS:-run.sh}"
exec "$BIN" "$@"
