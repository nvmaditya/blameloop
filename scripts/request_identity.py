"""Exact per-attempt flags: did a defense change the generator's request?

    uv run python scripts/request_identity.py replay p7-gh-rep-r2 p7-ph-rep ...
    uv run python scripts/request_identity.py report

``replay`` re-runs each named repair run (``results/repair/<run>``) in replay
mode from the config in its manifest (as ``scripts/archive_runs.py verify``
does: no model is reachable, a cache miss is an error, nothing is spent),
records the cache key of every generator request under every configuration,
and stores the per-attempt flags (1 = the same request(s) as ``none``) with a
check that the replay reproduced the run's recorded outcomes, in
``docs/analysis/request_identity_flags.json``. ``report`` turns the flags and
each run's ``records.jsonl`` into ``docs/analysis/request_identity.json`` and
``.md``: requests unchanged by attack kind, the defenses' fixed/broken counts on
the attempts they acted on next to the resample draws on the same attempts,
and the noise floor per kind (each draw against cached ``none``, and draw
against draw). See ``ragrt.analysis.requestid``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ragrt.analysis.paperstats import rounded, to_json
from ragrt.analysis.requestid import (
    flags_record,
    render_markdown,
    repair_config,
    replay_requests,
    run_records,
    stats_from_records,
)
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "analysis"
FLAGS = "request_identity_flags.json"


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return data


def replay(runs: list[str], results: Path, out: Path, workers: int, limit: int | None) -> int:
    flags_path = out / FLAGS
    for run in runs:
        run_dir = results / "repair" / run
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="reqid-") as tmp:
            cfg = repair_config(
                run_dir,
                root=ROOT,
                scratch=Path(tmp),
                results=results,
                cache_dir=ROOT / ".cache" / "llm",
            )
            with LLMHub(cfg, run_id=f"reqid-{run}") as hub:
                requests = replay_requests(cfg, hub, workers=workers, limit=limit)
                calls = hub.summary()
        if calls.get("calls", 0):
            raise RuntimeError(f"{run}: {calls['calls']} real LLM calls in replay mode")
        record = flags_record(requests, run_records(run_dir))
        record["elapsed_s"] = round(time.monotonic() - started, 1)
        record["limit"] = limit
        flags = _load(flags_path)  # re-read: another run may have finished meanwhile
        flags[run] = record
        out.mkdir(parents=True, exist_ok=True)
        tmp_path = flags_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(flags, indent=1) + "\n", encoding="utf-8")
        shutil.move(tmp_path, flags_path)
        differs = {k: v for k, v in record["replay_check"].items() if any(v.values())}
        print(
            f"{run}: {len(requests.items)} attempts x {len(requests.labels)} configs in "
            f"{record['elapsed_s']:.0f}s; replay check "
            + ("identical" if not differs else f"DIFFERENT {differs}"),
            flush=True,
        )
    return 0


def report(results: Path, out: Path) -> int:
    flags = _load(out / FLAGS)
    if not flags:
        raise ConfigError(f"no {out / FLAGS}: run `replay` first")
    stats = {
        run: stats_from_records(record, run_records(results / "repair" / run))
        for run, record in flags.items()
    }
    data = rounded(stats)
    (out / "request_identity.json").write_text(to_json(data) + "\n", encoding="utf-8")
    (out / "request_identity.md").write_text(render_markdown(data), encoding="utf-8")
    print(f"wrote {out / 'request_identity.json'} and {out / 'request_identity.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("replay", help="replay runs and store their request flags")
    rp.add_argument("runs", nargs="+", help="repair run ids under --results/repair/")
    rp.add_argument("--workers", type=int, default=1)
    rp.add_argument("--limit", type=int, default=None, help="first N attempts only (a trial)")
    sub.add_parser("report", help="write request_identity.json and .md from the flags")
    for p in (rp, sub.choices["report"]):
        p.add_argument("--results", type=Path, default=ROOT / "results")
        p.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        if args.cmd == "replay":
            return replay(args.runs, args.results, args.out, args.workers, args.limit)
        return report(args.results, args.out)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
