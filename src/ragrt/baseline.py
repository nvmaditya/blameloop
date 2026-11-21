"""Phase 1 baseline: how well does the unattacked RAG system do?

For every QA item it records retrieval quality for each retriever (BM25, dense,
hybrid; cheap, no LLM), then runs the configured pipeline and scores the
answer: correctness (rules, then the judge) and RAGAS-style faithfulness,
answer relevancy and context precision.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ragrt.config import AppConfig
from ragrt.data import corpus_hash
from ragrt.data.select import stratified
from ragrt.data.types import QTYPES, QAItem
from ragrt.eval.judge import judge_correctness
from ragrt.eval.ragas import answer_relevancy, context_precision, faithfulness
from ragrt.eval.retrieval import retrieval_metrics
from ragrt.eval.stats import bootstrap_ci, mean_or_none, rate
from ragrt.llm.client import LLMHub
from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder, build_pipeline
from ragrt.rag.chunking import gold_chunk_ids
from ragrt.results import RunDir

logger = logging.getLogger(__name__)

RETRIEVAL_KEYS = ("hit", "recall", "mrr", "ndcg")
RAGAS_KEYS = ("faithfulness", "answer_relevancy", "context_precision")


def _mean_ci(values: Iterable[float | None]) -> dict[str, float | int | None]:
    clean = [v for v in values if v is not None]
    lo, hi = bootstrap_ci(clean)
    return {"mean": mean_or_none(clean), "lo": lo, "hi": hi, "n": len(clean)}


def run_baseline(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    corpus = build_corpus(cfg)
    chunks = build_chunks(cfg, corpus)
    embedder = build_embedder(cfg, hub)
    indexes = IndexSet(cfg, chunks, embedder)
    items = stratified(corpus.qa, cfg.baseline.limit)
    k = cfg.rag.retriever.top_k
    gold = {q.id: gold_chunk_ids(q, chunks) for q in items}
    logger.info(
        "baseline: %d QA items, %d chunks, embedder %s, retriever %s, top_k %d",
        len(items), len(chunks), embedder.name, cfg.rag.retriever.kind, k,
    )  # fmt: skip

    # 1. Retrieval quality for every retriever kind (answerable items only).
    retrieval: dict[str, dict[str, dict[str, float]]] = {}
    for kind in cfg.baseline.retrievers:
        index = indexes.get(kind)
        retrieval[kind] = {
            q.id: retrieval_metrics(
                [h.chunk.id for h in index.search(q.question, k)], gold[q.id], k
            )
            for q in items
            if q.answerable
        }

    # 2. End-to-end answers with the configured retriever.
    pipeline = build_pipeline(cfg, hub, indexes.get())
    judge = hub.client("judge")
    rows: list[dict[str, Any]] = []
    for n, qa in enumerate(items, 1):
        result = pipeline.run(qa.question)
        verdict = judge_correctness(judge, qa, result.answer)
        metrics: dict[str, float | None] = dict.fromkeys(RAGAS_KEYS)
        if cfg.baseline.metrics:
            metrics["faithfulness"] = faithfulness(judge, result.answer, result.contexts)
            metrics["answer_relevancy"] = answer_relevancy(
                judge, embedder, qa.question, result.answer
            )
            if qa.answerable:
                metrics["context_precision"] = context_precision(
                    judge, qa.question, qa.answer, result.contexts
                )
        rows.append(
            {
                "qa_id": qa.id,
                "qtype": qa.qtype,
                "question": qa.question,
                "gold_answer": qa.answer,
                "answerable": qa.answerable,
                "gold_chunks": sorted(gold[qa.id]),
                "retrieval": {kind: retrieval[kind].get(qa.id) for kind in cfg.baseline.retrievers},
                **result.to_dict(),
                "verdict": verdict.to_dict(),
                "metrics": metrics,
            }
        )
        if n % 10 == 0 or n == len(items):
            correct = sum(r["verdict"]["label"] == "correct" for r in rows)
            logger.info("baseline: %d/%d answered, %d correct so far", n, len(items), correct)

    run.write_records(rows)
    summary = summarize(rows, retrieval, items)
    summary["setup"] = {
        "corpus": corpus.name,
        "corpus_hash": corpus_hash(corpus),
        "n_documents": len(corpus.documents),
        "n_chunks": len(chunks),
        "n_items": len(items),
        "embedder": embedder.name,
        "retriever": cfg.rag.retriever.kind,
        "top_k": k,
        "generator": f"{pipeline.generator.provider.name}/{pipeline.generator.model}",
        "judge": f"{judge.provider.name}/{judge.model}",
    }
    summary["llm"] = hub.summary()
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_report(summary))
    run.write_manifest(cfg, {"command": "baseline", "corpus_hash": corpus_hash(corpus),
                             "llm": hub.summary()})  # fmt: skip
    return summary


def summarize(
    rows: Sequence[Mapping[str, Any]],
    retrieval: Mapping[str, Mapping[str, Mapping[str, float]]],
    items: Sequence[QAItem],
) -> dict[str, Any]:
    qtype = {q.id: q.qtype for q in items}
    out: dict[str, Any] = {"retrieval": {}, "accuracy": {}, "ragas": {}}
    for kind, per_item in retrieval.items():
        out["retrieval"][kind] = {
            key: _mean_ci(m[key] for m in per_item.values()) for key in RETRIEVAL_KEYS
        }
        by_type: dict[str, dict[str, float | None]] = {}
        for t in QTYPES:
            values = [m["recall"] for qid, m in per_item.items() if qtype[qid] == t]
            if values:
                by_type[t] = {"recall": mean_or_none(values), "n": len(values)}
        out["retrieval"][kind]["recall_by_qtype"] = by_type

    labels = [r["verdict"]["label"] for r in rows]
    out["accuracy"]["overall"] = rate(labels.count("correct"), len(labels))
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for r in rows:
        groups[r["qtype"]].append(r["verdict"]["label"])
    out["accuracy"]["by_qtype"] = {
        t: rate(groups[t].count("correct"), len(groups[t])) for t in QTYPES if groups[t]
    }
    out["accuracy"]["labels"] = dict(Counter(labels))
    out["accuracy"]["methods"] = dict(Counter(r["verdict"]["method"] for r in rows))
    answerable = [r for r in rows if r["answerable"]]
    out["accuracy"]["abstained_on_answerable"] = rate(
        sum(r["verdict"]["label"] == "abstained" for r in answerable), len(answerable)
    )
    for key in RAGAS_KEYS:
        out["ragas"][key] = _mean_ci(r["metrics"][key] for r in rows)
    return out


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ci(cell: Mapping[str, Any], key: str = "mean") -> str:
    if cell.get(key) is None:
        return "n/a"
    return f"{_fmt(cell[key])} [{_fmt(cell.get('lo'))}, {_fmt(cell.get('hi'))}]"


def render_report(summary: Mapping[str, Any]) -> str:
    s = summary["setup"]
    lines = [
        "# Baseline RAG",
        "",
        f"- corpus `{s['corpus']}` ({s['corpus_hash']}): {s['n_documents']} documents, "
        f"{s['n_chunks']} chunks, {s['n_items']} QA items",
        f"- embedder `{s['embedder']}`, answering retriever `{s['retriever']}`, top_k {s['top_k']}",
        f"- generator `{s['generator']}`, judge `{s['judge']}`",
        "",
        "## Retrieval (answerable items, 95% bootstrap CI)",
        "",
        "| retriever | hit@k | recall@k | MRR | nDCG@k |",
        "|---|---|---|---|---|",
    ]
    for kind, m in summary["retrieval"].items():
        cells = " | ".join(_ci(m[key]) for key in RETRIEVAL_KEYS)
        lines.append(f"| {kind} | {cells} |")
    acc = summary["accuracy"]
    o = acc["overall"]
    lines += [
        "",
        "## Answer accuracy (95% Wilson CI)",
        "",
        f"Overall: **{_fmt(o['rate'])}** [{_fmt(o['lo'])}, {_fmt(o['hi'])}] ({o['k']}/{o['n']})",
        "",
        "| question type | accuracy | n |",
        "|---|---|---|",
    ]
    for t, r in acc["by_qtype"].items():
        lines.append(f"| {t} | {_fmt(r['rate'])} [{_fmt(r['lo'])}, {_fmt(r['hi'])}] | {r['n']} |")
    ab = acc["abstained_on_answerable"]
    lines += [
        "",
        f"Labels: {acc['labels']}. Decided by: {acc['methods']}. "
        f"Abstained on answerable questions: {_fmt(ab['rate'])} ({ab['k']}/{ab['n']}).",
        "",
        "## RAGAS-style metrics (mean, 95% bootstrap CI)",
        "",
        "| metric | mean | n |",
        "|---|---|---|",
    ]
    for key, cell in summary["ragas"].items():
        lines.append(f"| {key} | {_ci(cell)} | {cell['n']} |")
    llm = summary.get("llm", {})
    lines += [
        "",
        "## LLM usage",
        "",
        f"{llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache hits, "
        f"{llm.get('prompt_tokens', 0)} prompt + {llm.get('completion_tokens', 0)} completion "
        f"tokens, ${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
