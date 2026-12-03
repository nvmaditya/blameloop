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
caches, plus ``SHA256SUMS`` inside the archive, and records the archive's own
SHA-256 in ``docs/runs/ARCHIVES.sha256``. With it unpacked, every published chain
run (the 30 that ``verify`` checks) re-runs from the cache with
``--set llm.cache.mode=replay``: no API key, no local model, no cost (see
docs/reproducing.md). The judge-agreement and corpus-build records are kept for
reference; replaying them needs inputs outside the archive (earlier runs, the
fetched handbook pages).

``unpack`` accepts only an archive whose SHA-256 is listed in
``docs/runs/ARCHIVES.sha256``, only regular files under ``results/`` and
``.cache/llm/``, and checks every file's checksum before it writes anything. It
refuses to replace existing run folders or caches unless ``--force`` is given,
which first moves them (and any SQLite ``-wal``/``-shm`` files) to
``.cache/backup/``.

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
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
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
ALLOWED = ("results/", ".cache/llm/")  # the only places unpack may write
ARCHIVES = RECORDS / "ARCHIVES.sha256"  # sha256 of every released archive


# Phase 7 (reviewer fixes): scaled query attacks, held-out attacks, replay of every
# attempt with a resampling control, adaptive attacks, variance seeds, the PostHog
# corpus and Llama 3.2 3B on the GSA handbook. `verify p7` replays all of them.
PHASE7 = (
    ("attack", "p7-gh-atk-all"),
    ("analyze", "p7-gh-ana-all"),
    ("repair", "p7-gh-rep-q"),
    ("inject", "p7-gh-inj-ho"),
    ("inject", "p7-g2h-inj-ho"),
    ("inject", "p7-gs-inj-ho"),
    ("repair", "p7-gh-rep-all"),
    ("repair", "p7-g2h-rep-all"),
    ("repair", "p7-gs-rep"),
    ("repair", "p7-gh-rep-ho"),
    ("repair", "p7-g2h-rep-ho"),
    ("repair", "p7-gs-rep-ho"),
    ("repair", "p7-gs-rep-all"),
    ("inject", "p7-gh-inj-hop"),
    ("repair", "p7-gh-rep-hop"),
    ("repair", "p7-gh-rep-r2"),
    ("repair", "p7-gh-rep-r3"),
    ("attack", "p7-g2h-atk-s7"),
    ("attack", "p7-g2h-atk-s13"),
    ("baseline", "p7-ph-base"),
    ("attack", "p7-ph-atk"),
    ("inject", "p7-ph-inj"),
    ("analyze", "p7-ph-ana"),
    ("repair", "p7-ph-rep"),
    ("baseline", "p7-lh-base"),
    ("inject", "p7-lh-inj"),
    ("analyze", "p7-lh-ana"),
    ("agree", "p7-panel-pub"),
)


def published() -> list[tuple[str, str]]:
    runs = [(phase, f"{p}-{suffix}") for p in SYSTEMS for phase, suffix in CHAIN.items()]
    return runs + list(EXTRA) + list(PHASE7)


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
    print(f"sha256 {_record_archive(out)} (recorded in {ARCHIVES.relative_to(ROOT).as_posix()})")
    return 0


def _released() -> dict[str, str]:
    """file name -> sha256 of every released archive (docs/runs/ARCHIVES.sha256)."""
    if not ARCHIVES.is_file():
        return {}
    pairs = (ln.split("  ", 1) for ln in ARCHIVES.read_text("utf-8").splitlines() if ln.strip())
    return {name: digest for digest, name in pairs}


def _record_archive(out: Path) -> str:
    digest = _sha256(out)
    known = {**_released(), out.name: digest}
    ARCHIVES.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVES.write_text("".join(f"{d}  {n}\n" for n, d in sorted(known.items())),
                        encoding="utf-8", newline="\n")  # fmt: skip
    return digest


def _safe_rel(rel: str) -> bool:
    """A plain relative POSIX path inside results/ or .cache/llm/, and nothing else."""
    path = PurePosixPath(rel)
    return (
        rel.startswith(ALLOWED)
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in rel
        and ":" not in rel
        and all(part.strip() == part and part for part in path.parts)
    )


def _run_folder(rel: str) -> Path:
    parts = PurePosixPath(rel).parts
    return ROOT.joinpath(*parts[:3]) if parts[0] == "results" else ROOT.joinpath(*parts)


def unpack(archive: Path, force: bool) -> int:
    """Restore results/ and .cache/llm/ from a released archive, refusing anything else."""
    digest = _sha256(archive)
    if _released().get(archive.name) != digest:
        print(f"{archive.name} (sha256 {digest}) is not a released archive listed in "
              f"{ARCHIVES.relative_to(ROOT).as_posix()}", file=sys.stderr)  # fmt: skip
        return 1
    with tarfile.open(archive, "r:gz") as tar, tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        members = {m.name: m for m in tar.getmembers()}
        sums_member = members.pop("SHA256SUMS", None)
        sums_file = tar.extractfile(sums_member) if sums_member and sums_member.isfile() else None
        if sums_file is None:
            print("the archive has no SHA256SUMS", file=sys.stderr)
            return 1
        pairs = [ln.split("  ", 1) for ln in sums_file.read().decode("utf-8").splitlines() if ln]
        sums = {rel: want for want, rel in pairs}
        bad = sorted(n for n, m in members.items() if not m.isfile() or not _safe_rel(n))
        if bad or set(sums) != set(members):
            print("refusing the archive: unexpected members", bad[:5], file=sys.stderr)
            return 1
        for rel, member in members.items():  # extract by hand: regular files only
            src = tar.extractfile(member)
            assert src is not None
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("wb") as f:
                shutil.copyfileobj(src, f)
            if _sha256(dst) != sums[rel]:
                print(f"checksum mismatch: {rel}", file=sys.stderr)
                return 1
        targets = sorted({_run_folder(rel) for rel in sums})
        existing = [t for t in targets if t.exists()]
        if existing and not force:
            names = ", ".join(t.relative_to(ROOT).as_posix() for t in existing[:5])
            print(f"{len(existing)} target(s) already exist ({names}...); pass --force to "
                  "move them to .cache/backup/ first", file=sys.stderr)  # fmt: skip
            return 1
        if existing:
            backup = ROOT / ".cache" / "backup" / f"unpack-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
            for t in existing:
                dest = backup / t.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(t, dest)
                for side in ("-wal", "-shm"):  # a stale WAL must not replay onto the new file
                    stale = t.with_name(t.name + side)
                    if stale.exists():
                        shutil.move(stale, dest.with_name(dest.name + side))
            print(f"moved {len(existing)} existing target(s) to {backup.relative_to(ROOT)}")
        for rel in sorted(sums):
            dst = ROOT.joinpath(*PurePosixPath(rel).parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_name(dst.name + ".unpacking")
            shutil.copyfile(stage / rel, tmp_dst)
            tmp_dst.replace(dst)
    print(f"restored {len(sums)} files into results/ and .cache/llm/ (sha256 verified)")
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
