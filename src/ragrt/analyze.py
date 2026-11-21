"""Phase 4: failure analysis (``ragrt analyze``).

Reads failures from earlier run folders, blames each one on a layer of the
system with a controlled re-run (gold context, empty context or clean index),
clusters them by cause, and recommends the defense families that Phase 5
should evaluate.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from ragrt.analysis.blame import blame
from ragrt.analysis.cluster import Cluster, cluster_failures
from ragrt.analysis.collect import KINDS, Failure, collect_failures
from ragrt.analysis.recommend import recommend
from ragrt.config import AppConfig
from ragrt.data import corpus_hash
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.parallel import ordered_map
from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder, build_pipeline
from ragrt.rag.embed import Embedder, HashEmbedder
from ragrt.results import RunDir

logger = logging.getLogger(__name__)

CLUSTER_NAME_SYSTEM = "You summarise groups of failures of a question-answering system."


def _name_cluster(judge: LLMClient, cluster: Cluster) -> str:
    examples = "\n".join(f"- {m.descriptor[:300]}" for m in cluster.examples)
    prompt = (
        f"These failures were grouped together:\n{examples}\n\nKey terms: "
        f"{', '.join(cluster.terms)}\n\nName their common cause in at most eight words. "
        "Reply with the name only."
    )
    return judge.complete(prompt, system=CLUSTER_NAME_SYSTEM, max_tokens=32).strip().strip('"')


def run_analyze(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    a = cfg.analyze
    runs = {"baseline": a.baseline_run, "attack": a.attack_run, "inject": a.inject_run}
    if not any(runs.values()):
        raise ConfigError("give at least one of analyze.baseline_run, attack_run, inject_run")
    corpus = build_corpus(cfg)
    chunks = build_chunks(cfg, corpus)
    rag_embedder = build_embedder(cfg, hub)
    pipeline = build_pipeline(cfg, hub, IndexSet(cfg, chunks, rag_embedder).get())
    judge = hub.client("judge")
    paths = {k: cfg.resolve_path(v) if v is not None else None for k, v in runs.items()}
    failures = collect_failures(corpus, **paths)
    if a.max_failures is not None:
        failures = failures[: a.max_failures]
    logger.info("analyze: %d failures (%s)", len(failures), dict(Counter(f.kind for f in failures)))

    def assign(f: Failure) -> dict[str, Any]:
        return blame(f, corpus=corpus, chunks=chunks, pipeline=pipeline, judge=judge).to_dict()

    for f, b in zip(failures, ordered_map(assign, failures, cfg.llm.workers, label="analyze"),
                    strict=True):  # fmt: skip
        f.blame = b

    embedder: Embedder = HashEmbedder() if a.embedder == "hash" else rag_embedder
    clusters = cluster_failures(failures, embedder, k=a.k, k_max=a.k_max, seed=cfg.project.seed)
    if a.llm_labels:
        for c in clusters:
            c.name = _name_cluster(judge, c)
    recommendations = recommend(failures)

    run.write_records((f.to_dict() for f in failures), name="failures.jsonl")
    run.write_json("clusters.json", [c.to_dict() for c in clusters])
    run.write_json("recommendations.json", recommendations)
    summary = summarize_failures(failures, clusters)
    summary["recommendations"] = recommendations
    summary["setup"] = {
        "corpus_hash": corpus_hash(corpus),
        "inputs": {k: None if v is None else v.as_posix() for k, v in paths.items()},
        "embedder": embedder.name,
        "k": len(clusters),
    }
    summary["llm"] = hub.summary()
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_analysis_report(summary, clusters))
    run.write_manifest(
        cfg, {"command": "analyze", "corpus_hash": corpus_hash(corpus), "llm": hub.summary()}
    )
    return summary


def summarize_failures(failures: Sequence[Failure], clusters: Sequence[Cluster]) -> dict[str, Any]:
    by_kind: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_qtype: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_technique: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for f in failures:
        label = str(f.blame.get("label"))
        by_kind[f.kind][label] += 1
        if f.qtype:
            by_qtype[f.qtype][label] += 1
        if f.technique:
            by_technique[f.technique][label] += 1
    return {
        "n_failures": len(failures),
        "kinds": {k: sum(by_kind[k].values()) for k in KINDS if by_kind.get(k)},
        "blame": dict(Counter(str(f.blame.get("label")) for f in failures)),
        "layer": dict(Counter(str(f.blame.get("layer")) for f in failures)),
        "blame_by_kind": {k: dict(v) for k, v in by_kind.items()},
        "blame_by_qtype": {k: dict(v) for k, v in sorted(by_qtype.items())},
        "blame_by_technique": {k: dict(v) for k, v in sorted(by_technique.items())},
        "gold_retrieved_rate": _rate(
            [f.blame.get("gold_retrieved") for f in failures if f.blame.get("rerun") == "gold"]
        ),
        "clusters": [
            {
                "id": c.id,
                "size": c.size,
                "name": c.name,
                "terms": c.terms,
                "blame": c.counts("blame"),
            }
            for c in clusters
        ],
    }


def _rate(values: Sequence[Any]) -> float | None:
    known = [bool(v) for v in values if v is not None]
    return sum(known) / len(known) if known else None


def _counts(d: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"


def render_analysis_report(summary: Mapping[str, Any], clusters: Sequence[Cluster]) -> str:
    lines = [
        "# Failure analysis",
        "",
        f"- {summary['n_failures']} failures: {_counts(summary['kinds'])}",
        f"- inputs: {', '.join(f'{k}={v}' for k, v in summary['setup']['inputs'].items() if v)}",
        f"- clustering embedder `{summary['setup']['embedder']}`, k = {summary['setup']['k']}",
        "",
        "## Blame (controlled re-runs)",
        "",
        f"Overall: {_counts(summary['blame'])}. By layer: {_counts(summary['layer'])}.",
        "",
        "| failure kind | blame |",
        "|---|---|",
    ]
    for kind, counts in summary["blame_by_kind"].items():
        lines.append(f"| {kind} | {_counts(counts)} |")
    if summary["blame_by_qtype"]:
        lines += ["", "| question type | blame |", "|---|---|"]
        for qtype, counts in summary["blame_by_qtype"].items():
            lines.append(f"| {qtype} | {_counts(counts)} |")
    if summary["blame_by_technique"]:
        lines += ["", "| operator / technique | blame |", "|---|---|"]
        for tech, counts in summary["blame_by_technique"].items():
            lines.append(f"| {tech} | {_counts(counts)} |")
    rate = summary.get("gold_retrieved_rate")
    if rate is not None:
        lines += ["", f"Gold evidence was retrieved for {rate:.0%} of the correctness failures."]
    lines += ["", "## Clusters", ""]
    if not clusters:
        lines.append("No failures to cluster.")
    for c in clusters:
        title = c.name or ", ".join(c.terms)
        lines += [
            f"### Cluster {c.id}: {title} ({c.size})",
            "",
            f"- blame: {_counts(c.counts('blame'))}; kinds: {_counts(c.counts('kind'))}",
            f"- terms: {', '.join(c.terms)}",
            *[f"- example: {e.query[:160]!r} -> {e.answer[:100]!r}" for e in c.examples],
            "",
        ]
    rec = summary["recommendations"]
    lines += [
        "## Recommended defenses (Phase 5)",
        "",
        "| defense | failures addressed |",
        "|---|---|",
    ]
    for row in rec["defenses"]:
        lines.append(f"| {row['defense']} | {row['addresses']} |")
    llm = summary.get("llm", {})
    lines += [
        "",
        f"LLM usage: {llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache "
        f"hits, ${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
