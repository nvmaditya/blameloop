"""Keep the published runs durable.

    uv run python scripts/archive_runs.py records   # docs/runs/: small records, tracked in git
    uv run python scripts/archive_runs.py pack      # dist/: full runs + caches, for a release
    uv run python scripts/archive_runs.py unpack ARCHIVE   # restore results/ and .cache/llm/

``records`` copies each published run's ``manifest.json``, ``summary.json`` and
``report.md`` into ``docs/runs/<phase>/<run id>/``. They hold every number in the
docs, and ``scripts/make_figures.py`` draws the figures from them.

``pack`` writes ``dist/ragrt-runs-<tag>.tar.gz``: the full run folders (records,
attack archives, failures) and consistent copies of the response and embedding
caches, plus ``SHA256SUMS`` inside the archive. With it unpacked, every published
run re-runs from the cache with ``--set llm.cache.mode=replay``: no API key, no
local model, no cost (see docs/reproducing.md).

``unpack`` checks every checksum before it writes anything, and refuses to
overwrite existing caches unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RECORDS = ROOT / "docs" / "runs"
CACHE = ROOT / ".cache" / "llm"

CHAIN = {"baseline": "base", "attack": "atk", "inject": "inj", "analyze": "ana", "repair": "rep"}
SYSTEMS = ("v3", "vh", "vs", "gh", "gs", "g2h")  # see docs/results.md for what each one is
EXTRA = (
    ("agree", "agree-claude"),
    ("agree", "agree-g6h-sonnet"),
    ("realcorpus", "gsa-build-1"),
    ("realcorpus", "gsa-build-v2"),
)
RECORD_FILES = ("manifest.json", "summary.json", "report.md")
CACHES = ("responses.sqlite", "embeddings.sqlite")


def published() -> list[tuple[str, str]]:
    runs = [(phase, f"{p}-{suffix}") for p in SYSTEMS for phase, suffix in CHAIN.items()]
    return runs + list(EXTRA)


def records() -> int:
    missing = []
    for phase, run in published():
        src = RESULTS / phase / run
        if not src.is_dir():
            missing.append(f"{phase}/{run}")
            continue
        dst = RECORDS / phase / run
        dst.mkdir(parents=True, exist_ok=True)
        for name in RECORD_FILES:
            if (src / name).is_file():
                shutil.copyfile(src / name, dst / name)
    print(f"wrote {RECORDS.relative_to(ROOT)} ({len(published()) - len(missing)} runs)")
    if missing:
        print("missing (not written):", ", ".join(missing), file=sys.stderr)
    return 1 if missing else 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack(tag: str) -> int:
    out = ROOT / "dist" / f"ragrt-runs-{tag}.tar.gz"
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for phase, run in published():
            src = RESULTS / phase / run
            if not src.is_dir():
                print(f"missing run {phase}/{run}", file=sys.stderr)
                return 1
            shutil.copytree(src, stage / "results" / phase / run)
        for name in CACHES:  # the sqlite backup API gives a consistent copy
            (stage / ".cache" / "llm").mkdir(parents=True, exist_ok=True)
            src_db = sqlite3.connect(f"file:{CACHE / name}?mode=ro", uri=True)
            dst_db = sqlite3.connect(stage / ".cache" / "llm" / name)
            try:
                src_db.backup(dst_db)
            finally:
                dst_db.close()  # closed, so the staged file can be read and removed
                src_db.close()
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        sums = "".join(f"{_sha256(p)}  {p.relative_to(stage).as_posix()}\n" for p in files)
        with tarfile.open(out, "w:gz", compresslevel=9) as tar:
            data = sums.encode("utf-8")
            info = tarfile.TarInfo("SHA256SUMS")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            for p in files:
                tar.add(p, arcname=p.relative_to(stage).as_posix())
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    print(f"sha256 {_sha256(out)}")
    return 0


def unpack(archive: Path, force: bool) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(stage, filter="data")
        bad = []
        for line in (stage / "SHA256SUMS").read_text("utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            if _sha256(stage / rel) != digest:
                bad.append(rel)
        if bad:
            print("checksum mismatch:", ", ".join(bad), file=sys.stderr)
            return 1
        clash = [n for n in CACHES if (CACHE / n).exists()]
        if clash and not force:
            print(f"{CACHE.relative_to(ROOT)} already has {', '.join(clash)}; "
                  "pass --force to replace it", file=sys.stderr)  # fmt: skip
            return 1
        for rel in (stage / "SHA256SUMS").read_text("utf-8").splitlines():
            path = rel.split("  ", 1)[1]
            (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / path, ROOT / path)
    print("restored results/ and .cache/llm/ (checksums verified)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("records")
    p = sub.add_parser("pack")
    p.add_argument("--tag", default="m6.1-durable")
    u = sub.add_parser("unpack")
    u.add_argument("archive", type=Path)
    u.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "records":
        return records()
    if a.cmd == "pack":
        return pack(a.tag)
    return unpack(a.archive, a.force)


if __name__ == "__main__":
    sys.exit(main())
