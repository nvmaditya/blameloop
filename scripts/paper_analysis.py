"""Paper statistics from run folders: docs/analysis/analysis.json and analysis.md.

    uv run python scripts/paper_analysis.py
    uv run python scripts/paper_analysis.py --system gh=gh-atk,gh-inj,gh-ana,gh-rep \\
        --system p7h=results/attack/p7-atk,p7-inj,p7-ana,results/repair/p7-rep

With no --system, the six published systems (v3, vh, vs, gh, gs, g2h) are read
from --results. A --system value is NAME=ATTACK,INJECT,ANALYZE,REPAIR: run
folders, or run ids under --results/<phase>/ ('-' for a missing phase). The
corpus and chunker settings come from each run's manifest, or from
--corpus-config NAME=CONFIG[,CONFIG...] overlays. Nothing calls a model; dense
retrieval for the language-switch check reads the embedding cache read-only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ragrt.analysis.paperreport import render_markdown
from ragrt.analysis.paperstats import (
    PUBLISHED,
    REPS,
    SEED,
    TUNING,
    SystemSpec,
    analyze_systems,
    parse_system,
    published_system,
    rounded,
    to_json,
)
from ragrt.errors import ConfigError

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--system",
        action="append",
        default=[],
        metavar="NAME=ATK,INJ,ANA,REP",
        help="a system's run folders or run ids (repeatable; default: the published six)",
    )
    parser.add_argument(
        "--corpus-config",
        action="append",
        default=[],
        metavar="NAME=CONFIG[,CONFIG]",
        help="config overlays that build NAME's corpus and chunks (default: its manifest)",
    )
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="NAME=SYS1,SYS2,...",
        help="systems held out together by the selector comparison (e.g. one corpus); "
        "adds a leave-one-group-out comparison (repeatable)",
    )
    parser.add_argument(
        "--tuning", default=",".join(TUNING), help="systems the blame map was tuned on"
    )
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "analysis")
    parser.add_argument("--reps", type=int, default=REPS, help="bootstrap replicates")
    parser.add_argument("--seed", type=int, default=SEED, help="bootstrap seed")
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=ROOT / ".cache" / "llm" / "embeddings.sqlite",
        help="embedding cache for the dense re-run ('none' to skip it)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        specs: list[SystemSpec] = (
            [parse_system(s, args.results) for s in args.system]
            if args.system
            else [published_system(p, args.results) for p in PUBLISHED]
        )
        overlays: dict[str, tuple[Path, ...]] = {}
        for item in args.corpus_config:
            name, sep, paths = item.partition("=")
            if not sep:
                raise ConfigError(f"--corpus-config wants NAME=CONFIG[,CONFIG], got {item!r}")
            overlays[name.strip()] = tuple(Path(p) for p in paths.split(",") if p)
        specs = [
            SystemSpec(
                s.name,
                attack=s.attack,
                inject=s.inject,
                analyze=s.analyze,
                repair=s.repair,
                configs=overlays.get(s.name, s.configs),
                description=s.description,
            )
            for s in specs
        ]
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ConfigError(f"system names must be unique, got {names}")
        tuning = [t for t in args.tuning.split(",") if t]
        embeddings = None if str(args.embeddings) == "none" else args.embeddings
        groups: dict[str, list[str]] | None = None
        for item in args.group:
            name, sep, members = item.partition("=")
            listed = [m.strip() for m in members.split(",") if m.strip()]
            if not sep or not name.strip() or not listed:
                raise ConfigError(f"--group wants NAME=SYS1,SYS2,..., got {item!r}")
            groups = groups or {}
            if name.strip() in groups:
                raise ConfigError(f"--group {name.strip()!r} given twice")
            groups[name.strip()] = listed
        result = analyze_systems(
            specs,
            root=ROOT,
            tuning=tuning,
            reps=args.reps,
            seed=args.seed,
            embeddings=embeddings,
            groups=groups,
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    data = rounded(result)
    (args.out / "analysis.json").write_text(to_json(data) + "\n", encoding="utf-8")
    (args.out / "analysis.md").write_text(render_markdown(data), encoding="utf-8")
    print(f"wrote {args.out / 'analysis.json'} and {args.out / 'analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
