#!/usr/bin/env bash
# Fetch the PostHog handbook pages used by corpora/posthog-handbook, pinned to
# the commit the corpus was built from. One shallow, sparse, blob-less clone of
# github.com/PostHog/posthog.com (only contents/handbook is checked out), no
# crawling. The /contents/ folder of that repository is MIT-licensed (see its
# LICENSE file and corpora/posthog-handbook/SOURCE.md).
# Usage: scripts/fetch_posthog_handbook.sh [dest]   (default: data/posthog-src)
# The pages land in <dest>/pages (the realcorpus.pages_dir of
# configs/posthog-handbook.yaml), named as under contents/handbook.
set -euo pipefail
COMMIT=bf0145c7d998c01b68f169d5ea7b7a6a7d996854
DEST=${1:-data/posthog-src}
HERE=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=contents/handbook/
mkdir -p "$DEST"
if [ ! -d "$DEST/repo/.git" ]; then
  git clone --quiet --depth 1 --filter=blob:none --sparse \
    https://github.com/PostHog/posthog.com.git "$DEST/repo"
  git -C "$DEST/repo" sparse-checkout set contents/handbook
fi
got=$(git -C "$DEST/repo" rev-parse HEAD)
if [ "$got" != "$COMMIT" ]; then
  git -C "$DEST/repo" fetch --quiet --depth 1 --filter=blob:none origin "$COMMIT"
  git -C "$DEST/repo" checkout --quiet "$COMMIT"
fi
rm -rf "$DEST/pages"
while read -r path; do
  rel=${path#"$PREFIX"}
  mkdir -p "$DEST/pages/$(dirname "$rel")"
  cp "$DEST/repo/$path" "$DEST/pages/$rel"
done < "$HERE/corpora/posthog-handbook/pages.txt"
n=$(find "$DEST/pages" -name '*.md' -o -name '*.mdx' | wc -l)
echo "$n pages in $DEST/pages (commit $COMMIT)"
