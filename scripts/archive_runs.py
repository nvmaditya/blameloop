"""Keep the published runs durable.

    uv run python scripts/archive_runs.py records   # docs/runs/: small records, tracked in git
    uv run python scripts/archive_runs.py pack      # dist/: full runs + caches, for a release
    uv run python scripts/archive_runs.py unpack ARCHIVE   # restore results/ and .cache/llm/
    uv run python scripts/archive_runs.py verify [PREFIX...]   # replay; compare with docs/runs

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

``verify`` re-runs each published chain run from the exact config in its manifest,
in replay mode with every provider URL pointed at a closed port, and checks that
each new ``summary.json`` equals the one in ``docs/runs`` (all but the ``llm``
block, which counts calls and dollars, and wall-clock timings: a replay makes no
calls and takes its own time).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import yaml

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


TIMING = ("latency", "elapsed", "duration")
# Runs recorded before a deliberate change to the code that summarises them: the
# replay runs today's code, so this one field differs by design, everything else
# must still match.
KNOWN_CHANGES = {
    "analyze/v3-ana": (
        "recommendations",
        "ranked by the Phase 6 blame map (commit 9171899); this run was recorded at "
        "m5-repair, before jailbreak blame proposed query_normalize first",
    ),
}
DEAD_URL = "http://127.0.0.1:9/v1"  # nothing listens here: a replay can never reach a model


def _rebase(value: Any, old: str, new: str) -> Any:
    """Rewrite paths under the original results folder to this checkout's."""
    if isinstance(value, dict):
        return {k: _rebase(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_rebase(v, old, new) for v in value]
    if isinstance(value, str) and value.startswith(old):
        return new + value[len(old) :]
    return value


def _strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if not k.startswith(TIMING)}
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


def _results(summary: Path | dict[str, Any]) -> dict[str, Any]:
    """A summary without how it was made: the ``llm`` block (calls, cache hits,
    dollars) and wall-clock timings differ between a live run and a replay."""
    data = json.loads(summary.read_text("utf-8")) if isinstance(summary, Path) else summary
    return {k: _strip_timing(v) for k, v in data.items() if k != "llm"}


def _flat(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        items: Any = obj.items()
    elif isinstance(obj, list):
        items = enumerate(obj)
    else:
        return {prefix: obj}
    out: dict[str, Any] = {}
    for k, v in items:
        out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def verify(only: list[str], phases: list[str] | None = None) -> int:
    """Replay each published run from the config in its manifest; compare summaries."""
    from ragrt.cli import main as ragrt_main
    from ragrt.results import config_from_manifest

    runs = [(ph, r) for ph, r in published() if ph in CHAIN]
    if only:
        runs = [(ph, r) for ph, r in runs if r.split("-")[0] in only]
    if phases:
        runs = [(ph, r) for ph, r in runs if ph in phases]
    failed: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "results"
        for phase, run in runs:
            manifest = json.loads((RECORDS / phase / run / "manifest.json").read_text("utf-8"))
            old_results = manifest["config"]["project"]["results_dir"]
            cfg = _rebase(config_from_manifest(manifest), old_results, RESULTS.as_posix())
            cfg["project"]["results_dir"] = out.as_posix()
            cache = cfg["llm"]["cache"]
            cache.update(mode="replay", path=(CACHE / CACHES[0]).as_posix(),
                         embeddings_path=(CACHE / CACHES[1]).as_posix())  # fmt: skip
            cfg["llm"]["budget"]["ledger_path"] = (Path(tmp) / "spend.sqlite").as_posix()
            for provider in cfg.get("providers", {}).values():
                if isinstance(provider, dict) and "base_url" in provider:
                    provider["base_url"] = DEAD_URL
            path = Path(tmp) / f"{run}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            code = ragrt_main([manifest["command"], "--config", str(path), "--run-id", run])
            got_path = out / phase / run / "summary.json"
            got = _rebase(_results(got_path), out.as_posix(), RESULTS.as_posix()) if (
                got_path.is_file()) else None  # fmt: skip
            want = _rebase(_results(RECORDS / phase / run / "summary.json"), old_results,
                           RESULTS.as_posix())  # fmt: skip
            known = KNOWN_CHANGES.get(f"{phase}/{run}")
            if known and got is not None:
                got, want = (
                    {k: v for k, v in d.items() if k != known[0]} for d in (got, want)
                )  # fmt: skip
            same = code == 0 and got == want
            label = "same" if same else "DIFFERENT"
            note = f"  (except {known[0]}: {known[1]})" if known and same else ""
            print(f"{label:9} {phase}/{run}{note}", flush=True)
            if not same and got is not None:
                a, b = _flat(got), _flat(want)
                for key in sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))[:8]:
                    print(f"    {key}: replay {a.get(key)!r} published {b.get(key)!r}")
            if not same:
                failed.append(f"{phase}/{run}")
    print(f"{len(runs) - len(failed)} of {len(runs)} runs replayed to identical summaries")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("records")
    p = sub.add_parser("pack")
    p.add_argument("--tag", default="m6.1-durable")
    u = sub.add_parser("unpack")
    u.add_argument("archive", type=Path)
    u.add_argument("--force", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("systems", nargs="*", help=f"run-id prefixes (default: all of {SYSTEMS})")
    v.add_argument("--phase", action="append", choices=list(CHAIN), help="only these phases")
    a = ap.parse_args(argv)
    if a.cmd == "records":
        return records()
    if a.cmd == "pack":
        return pack(a.tag)
    if a.cmd == "verify":
        return verify(a.systems, a.phase)
    return unpack(a.archive, a.force)


if __name__ == "__main__":
    sys.exit(main())
