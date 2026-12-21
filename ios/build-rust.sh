#!/bin/bash
# Builds the Rust client (CrowdGPTCore) as a static library for the iPad or the
# simulator, and puts it where the Xcode project links it:
#   ios/build/rust/<iphoneos|iphonesimulator>/libcrowdgpt_core.a
#
# Xcode runs this before compiling the app (the "Build Rust client" phase). It also runs
# by hand: ./ios/build-rust.sh [iphoneos|iphonesimulator]
set -euo pipefail

IOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM="${1:-${PLATFORM_NAME:-iphoneos}}"
DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-17.0}"

case "$PLATFORM" in
  iphoneos) TARGET=aarch64-apple-ios ;;
  iphonesimulator) TARGET=aarch64-apple-ios-sim ;;
  *) echo "error: unknown platform $PLATFORM (iphoneos or iphonesimulator)" >&2; exit 1 ;;
esac

# Xcode's run-script environment has a minimal PATH: look where Rust usually is.
export PATH="$HOME/.cargo/bin:/etc/profiles/per-user/$USER/bin:/run/current-system/sw/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found. Install Rust (https://rustup.rs) and build again." >&2
  exit 1
fi
if command -v rustup >/dev/null 2>&1 && ! rustup target list --installed | grep -qx "$TARGET"; then
  echo "error: Rust has no $TARGET target yet. Run: rustup target add $TARGET" >&2
  exit 1
fi

OUT="$IOS_DIR/build/rust/$PLATFORM"
mkdir -p "$OUT"

# Xcode sets SDKROOT and friends for the iPad; cargo's build scripts run on the Mac, so
# they must not see them. The cc crate finds the iOS SDK itself through xcrun.
clean_env=(
  HOME="$HOME"
  USER="${USER:-}"
  PATH="$PATH"
  TERM="${TERM:-dumb}"
  IPHONEOS_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
  CARGO_TARGET_DIR="$IOS_DIR/CrowdGPTCore/target"
)
[ -n "${DEVELOPER_DIR:-}" ] && clean_env+=(DEVELOPER_DIR="$DEVELOPER_DIR")
[ -n "${RUSTUP_TOOLCHAIN:-}" ] && clean_env+=(RUSTUP_TOOLCHAIN="$RUSTUP_TOOLCHAIN")
env -i "${clean_env[@]}" cargo build \
  --manifest-path "$IOS_DIR/CrowdGPTCore/Cargo.toml" \
  --lib --release --target "$TARGET"

LIB="$IOS_DIR/CrowdGPTCore/target/$TARGET/release/libcrowdgpt_core.a"
# Copy only when it changed, so Xcode doesn't relink for nothing.
if ! cmp -s "$LIB" "$OUT/libcrowdgpt_core.a"; then
  cp "$LIB" "$OUT/libcrowdgpt_core.a"
fi
echo "Rust client ready: $OUT/libcrowdgpt_core.a"
