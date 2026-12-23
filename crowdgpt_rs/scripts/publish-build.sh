#!/usr/bin/env bash
# Publishes one binary the crowdgpt-rs workflow built on the crowdgpt-rs prerelease.
#
#   scripts/publish-build.sh PLATFORM FILE
#
# PLATFORM is linux-x86_64 or macos-aarch64. Needs GH_TOKEN, REPO (owner/name), SHA (the
# commit FILE was built from) and TREE (git rev-parse SHA:crowdgpt_rs). The binary goes up as
# crowdgpt-rs-<first 12 of TREE>-PLATFORM with its .commit and, last, its .sha256, which marks
# it complete. A complete binary is never replaced, since a signed client release may name
# its hash. Builds of older trees are removed, except the newest KEEP (default 20) and the one
# the signed release on the release branch names.
set -euo pipefail

platform=${1:?usage: publish-build.sh PLATFORM FILE}
file=${2:?usage: publish-build.sh PLATFORM FILE}
: "${REPO:?}" "${SHA:?}" "${TREE:?}"
keep=${KEEP:-20}
tag=crowdgpt-rs
case "$platform" in
  linux-x86_64 | macos-aarch64) ;;
  *) echo "unknown platform $platform" >&2; exit 1 ;;
esac
if ! [[ "$TREE" =~ ^[0-9a-f]{40}$ ]]; then
  echo "TREE is not a git tree id" >&2
  exit 1
fi
short=${TREE:0:12}
name="crowdgpt-rs-$short-$platform"

if [ ! -f "$file" ]; then
  echo "$file is missing, nothing published" >&2
  exit 1
fi
size=$(stat -c %s "$file")
if [ "$size" -lt 1000000 ]; then
  echo "$file is only $size bytes, nothing published" >&2
  exit 1
fi

out=$(mktemp -d)
cp "$file" "$out/$name"
(cd "$out" && sha256sum "$name" > "$name.sha256")
echo "$SHA" > "$out/$name.commit"
cp LICENSE "$out/crowdgpt-rs-LICENSE.txt"

notes="Builds of crowdgpt_rs/ from the main branch of https://github.com/$REPO, made by GitHub Actions (GPL-3.0, see crowdgpt-rs-LICENSE.txt).

Each file is named after the git tree of crowdgpt_rs/ it was built from. NAME.commit names a commit with that tree and NAME.sha256 holds the SHA-256 sum. linux-x86_64 is for Linux with an NVIDIA or AMD card (glibc 2.35 or newer) and macos-aarch64 for Macs with Apple silicon. The newest $keep versions are kept, and the one the current signed client release uses."

if ! gh release view "$tag" --repo "$REPO" > /dev/null 2>&1; then
  if ! gh release create "$tag" --repo "$REPO" --target "$SHA" --prerelease --latest=false \
    --title "crowdgpt-rs builds" --notes "$notes" > /dev/null; then
    # The other platform's job may have made it meanwhile.
    if ! gh release view "$tag" --repo "$REPO" > /dev/null 2>&1; then
      echo "could not create $tag, nothing published" >&2
      exit 1
    fi
  fi
fi
id=$(gh api "repos/$REPO/releases/tags/$tag" --jq .id)
assets() { gh api --paginate "repos/$REPO/releases/$id/assets" --jq '.[] | "\(.id) \(.created_at) \(.name)"'; }

if assets | awk '{print $3}' | grep -qx "$name.sha256"; then
  echo "$name is already published, left as it is"
else
  gh release upload "$tag" "$out/$name" "$out/$name.commit" "$out/crowdgpt-rs-LICENSE.txt" \
    --clobber --repo "$REPO"
  gh release upload "$tag" "$out/$name.sha256" --clobber --repo "$REPO"
  echo "published $name from $SHA"
fi

# The tree the signed release names, from its manifest on the release branch.
signed=$(gh api "repos/$REPO/contents/docs/version.txt?ref=release" --jq .content 2> /dev/null |
  base64 -d 2> /dev/null | sed -n 's/^crowdgpt-rs: *\([0-9a-f]\{12\}\).*/\1/p;T;q' || true)
listing=$(assets)
newest=$(printf '%s\n' "$listing" | awk '$3 ~ /^crowdgpt-rs-[0-9a-f]{12}-/ {print $2, substr($3, 13, 12)}' |
  sort -r | awk -v k="$keep" '!seen[$2]++ { if (n++ < k) print $2 }')
keepers=$(printf '%s\n%s\n%s\n' "$newest" "$short" "$signed")
printf '%s\n' "$listing" | while read -r asset_id _ asset; do
  case "$asset" in
    crowdgpt-rs-????????????-*) ;;
    *) continue ;;
  esac
  if ! printf '%s\n' "$keepers" | grep -qx "${asset:12:12}"; then
    gh api -X DELETE "repos/$REPO/releases/assets/$asset_id" > /dev/null
    echo "removed $asset"
  fi
done
