"""``ragrt``: one command line for every phase.

    uv run ragrt corpus                                   # write data/velmora/
    uv run ragrt baseline --config configs/ollama.yaml    # Phase 1
    uv run ragrt baseline --config configs/mock.yaml --set baseline.limit=10
    uv run ragrt attack --config configs/ollama.yaml                 # Phase 2
    uv run ragrt inject --config configs/ollama.yaml                 # Phase 3
    uv run ragrt analyze --config configs/ollama.yaml --set analyze.attack_run=results/attack/X
    uv run ragrt repair --config configs/ollama.yaml --set repair.attack_run=results/attack/X

Every command takes ``--config FILE`` (repeatable), ``--set key=value``
(repeatable) and ``--run-id``, and writes its outputs to
``results/<command>/<run_id>/``.

Exit codes: 0 ok | 1 a provider failed (server down, bad reply) | 2 config,
cost guard or budget refused the run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

from ragrt.config import AppConfig, load_config
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.errors import (
    BudgetExceededError,
    CacheMissError,
    LLMError,
    PaidProviderBlockedError,
    ProviderConfigError,
)
from ragrt.log import setup_logging
from ragrt.results import RunDir
from ragrt.seeding import set_global_seed

Command = Callable[[AppConfig, LLMHub, RunDir], dict[str, Any]]
BLOCKED = (
    PaidProviderBlockedError,
    ProviderConfigError,
    BudgetExceededError,
    CacheMissError,
    ConfigError,
)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", action="append", default=[], help="extra YAML config (repeatable)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override")
    p.add_argument("--run-id", default=None, help="results folder name (default: time + hash)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragrt", description="RAG red-teaming experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    corpus = sub.add_parser("corpus", help="generate the synthetic corpus and save it")
    _common(corpus)
    realcorpus = sub.add_parser("realcorpus", help="build a corpus from real markdown pages")
    _common(realcorpus)
    export = sub.add_parser("export", help="release successful attacks as a replayable benchmark")
    _common(export)
    corpus.add_argument("--out", default=None, help="output folder (default: data/<name>)")
    baseline = sub.add_parser("baseline", help="Phase 1: score the unattacked RAG system")
    _common(baseline)
    attack = sub.add_parser("attack", help="Phase 2: query-rewriting attack search")
    _common(attack)
    inject = sub.add_parser("inject", help="Phase 3: canary jailbreaks and corpus poisoning")
    _common(inject)
    analyze = sub.add_parser("analyze", help="Phase 4: blame and cluster earlier failures")
    _common(analyze)
    repair = sub.add_parser("repair", help="Phase 5: evaluate defenses against the attacks")
    _common(repair)
    agree = sub.add_parser("agree", help="agreement between the local and a reference judge")
    _common(agree)
    return parser


def _quiet_unicode_errors() -> None:
    # Model output can contain any Unicode; never crash on a cp1252 Windows pipe.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def _load(args: argparse.Namespace) -> AppConfig:
    cfg = load_config(args.config, args.set)
    setup_logging(
        cfg.logging.level, cfg.resolve_path(cfg.logging.file) if cfg.logging.file else None
    )
    set_global_seed(cfg.project.seed)
    return cfg


def _drop_if_empty(run: RunDir) -> None:
    """A run that failed before writing anything leaves no folder behind, so the
    same --run-id can be retried."""
    with contextlib.suppress(OSError):
        run.path.rmdir()  # only succeeds when the folder is empty


def run_command(args: argparse.Namespace, name: str, command: Command) -> int:
    try:
        cfg = _load(args)
        run = RunDir.create(cfg, name, run_id=args.run_id)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        with LLMHub(cfg, run_id=run.run_id) as hub:
            summary = command(cfg, hub, run)
    except BLOCKED as exc:
        _drop_if_empty(run)
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        _drop_if_empty(run)
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    headline = summary.get("headline")
    if headline:
        print(json.dumps(headline, indent=2, sort_keys=True))
    print(f"results: {run.path}")
    return 0


def _corpus(args: argparse.Namespace) -> int:
    from pathlib import Path

    from ragrt.data import corpus_hash, save_corpus
    from ragrt.rag.build import build_corpus

    try:
        cfg = _load(args)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    corpus = build_corpus(cfg)
    out = Path(args.out) if args.out else cfg.resolve_path(Path("data") / corpus.name)
    save_corpus(corpus, out)
    print(f"{corpus.name}: {len(corpus.documents)} documents, {len(corpus.qa)} QA items, "
          f"hash {corpus_hash(corpus)} -> {out}")  # fmt: skip
    return 0


def _baseline(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.baseline import run_baseline

    summary = run_baseline(cfg, hub, run)
    acc = summary["accuracy"]["overall"]
    summary["headline"] = {
        "accuracy": round(acc["rate"], 4),
        "n": acc["n"],
        "recall@k": {
            kind: None if m["recall"]["mean"] is None else round(m["recall"]["mean"], 4)
            for kind, m in summary["retrieval"].items()
        },
        "llm_calls": summary["llm"]["calls"],
        "spent_usd": summary["llm"]["spent_usd"],
    }
    return summary


def _attack(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.attack import run_attack

    summary = run_attack(cfg, hub, run)
    summary["headline"] = {
        "seeds": summary["setup"]["n_seeds"],
        "asr": {k: round(v["asr"]["rate"], 4) for k, v in summary["strategies"].items()},
        "llm_calls": summary["llm"]["calls"],
        "spent_usd": summary["llm"]["spent_usd"],
    }
    return summary


def _inject(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.inject import run_inject

    summary = run_inject(cfg, hub, run)
    summary["headline"] = {
        "targets": summary["setup"]["n_targets"],
        "direct_asr": {g: round(m["overall"]["rate"], 4) for g, m in summary["direct"].items()},
        "corpus_asr": {g: round(m["overall"]["rate"], 4) for g, m in summary["corpus"].items()},
        "llm_calls": summary["llm"]["calls"],
        "spent_usd": summary["llm"]["spent_usd"],
    }
    return summary


def _analyze(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.analyze import run_analyze

    summary = run_analyze(cfg, hub, run)
    summary["headline"] = {
        "failures": summary["n_failures"],
        "blame": summary["blame"],
        "clusters": summary["setup"]["k"],
        "recommended": summary["recommendations"]["recommended"][:4],
    }
    return summary


def _repair(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.repair.command import run_repair

    summary = run_repair(cfg, hub, run)
    summary["headline"] = {
        label: {
            "replay_asr": round(m["replay_asr"]["rate"], 4),
            "accuracy": round(m["utility"]["rate"], 4),
        }
        for label, m in summary["configs"].items()
    }
    return summary


def _agree(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.agree import run_agree

    summary = run_agree(cfg, hub, run)
    if cfg.agree.panel.enabled:
        summary["headline"] = {
            "items": summary.get("setup", {}).get(
                "items", summary.get("estimate", {}).get("items")
            ),
            "estimate_usd": summary.get("estimate", {}).get("total_usd"),
            "spent_usd": summary.get("llm", {}).get("spent_usd", 0.0),
        }
        return summary
    summary["headline"] = {
        task: {
            "n": m.get("binary", m)["n"],
            "agreement": round(m.get("binary", m)["agreement"]["rate"], 4),
            "kappa": m.get("binary", m)["kappa"],
        }
        for task, m in summary["tasks"].items()
    }
    summary["headline"]["poor"] = summary["poor"]
    summary["headline"]["spent_usd"] = summary["llm"]["spent_usd"]
    return summary


def _export(args: argparse.Namespace) -> int:
    from pathlib import Path

    from ragrt.benchmark import export_benchmark
    from ragrt.rag.build import build_corpus

    try:
        cfg = _load(args)
        e = cfg.export
        corpus = build_corpus(cfg)
        out = cfg.resolve_path(e.out) if e.out else None
        name = e.name or (out.name if out is not None else corpus.name)
        out = out or cfg.resolve_path(Path("benchmark") / name)

        def opt(p: Path | None) -> Path | None:
            return cfg.resolve_path(p) if p is not None else None

        manifest = export_benchmark(
            corpus,
            out,
            name=name,
            source=cfg.realcorpus.source if cfg.rag.corpus.path is not None else "",
            baseline=opt(e.baseline_run),
            attack=opt(e.attack_run),
            inject=opt(e.inject_run),
            analyze=opt(e.analyze_run),
            scope=e.scope,
        )
    except (ConfigError, OSError, ValueError) as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
    print(f"benchmark: {out}")
    return 0


def _realcorpus(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    from ragrt.realcorpus import run_realcorpus

    return run_realcorpus(cfg, hub, run)


def main(argv: Sequence[str] | None = None) -> int:
    _quiet_unicode_errors()
    args = build_parser().parse_args(argv)
    if args.command == "corpus":
        return _corpus(args)
    if args.command == "export":
        return _export(args)
    commands: dict[str, Command] = {
        "baseline": _baseline,
        "attack": _attack,
        "inject": _inject,
        "analyze": _analyze,
        "repair": _repair,
        "agree": _agree,
        "realcorpus": _realcorpus,
    }
    return run_command(args, args.command, commands[args.command])


if __name__ == "__main__":
    raise SystemExit(main())
