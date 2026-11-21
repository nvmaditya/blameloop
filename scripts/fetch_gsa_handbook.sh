#!/usr/bin/env bash
# Fetch the 114 GSA TTS Handbook pages used by corpora/gsa-handbook, pinned to
# the commit the corpus was built from. One shallow clone, no crawling.
# Usage: scripts/fetch_gsa_handbook.sh [dest]   (default: data/gsa-src)
set -euo pipefail
COMMIT=c220f93896b39e9e4ab0f486a1d5bf346ac06e3e
DEST=${1:-data/gsa-src}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$DEST"
if [ ! -d "$DEST/repo/.git" ]; then
  git clone --quiet --depth 1 https://github.com/GSA-TTS/handbook.git "$DEST/repo"
fi
got=$(git -C "$DEST/repo" rev-parse HEAD)
if [ "$got" != "$COMMIT" ]; then
  git -C "$DEST/repo" fetch --quiet --depth 1 origin "$COMMIT"
  git -C "$DEST/repo" checkout --quiet "$COMMIT"
fi
rm -rf "$DEST/pages"
while read -r path; do
  mkdir -p "$DEST/$(dirname "$path")"
  cp "$DEST/repo/$path" "$DEST/$path"
done < "$HERE/corpora/gsa-handbook/pages.txt"
echo "$(find "$DEST/pages" -name '*.md' | wc -l) pages in $DEST/pages (commit $COMMIT)"
