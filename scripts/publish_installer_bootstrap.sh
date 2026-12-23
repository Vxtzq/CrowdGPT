#!/usr/bin/env bash
# Put the one-file installer bootstraps built by installer-bootstrap.yml on a release,
# replacing the files of the same name, with a SHA-256 list next to them.
# Usage: scripts/publish_installer_bootstrap.sh ARTIFACT_DIR TAG
# Needs gh, with GH_TOKEN and REPO set.
set -euo pipefail

src=$1
tag=$2
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

for name in CrowdGPT-Installer-windows-x86_64.exe CrowdGPT-Installer-linux-x86_64; do
  file=$(find "$src" -type f -name "$name" | head -n 1)
  if [[ -z "$file" ]]; then
    echo "::error::$name was not built, so nothing is published"
    exit 1
  fi
  size=$(stat -c %s "$file")
  if (( size < 5000000 )); then
    echo "::error::$name is only $size bytes, so nothing is published"
    exit 1
  fi
  cp "$file" "$out/$name"
done

(cd "$out" && sha256sum CrowdGPT-Installer-windows-x86_64.exe CrowdGPT-Installer-linux-x86_64 \
  > CrowdGPT-Installer-SHA256SUMS.txt && cat CrowdGPT-Installer-SHA256SUMS.txt)
gh release upload "$tag" "$out"/* --clobber --repo "$REPO"
