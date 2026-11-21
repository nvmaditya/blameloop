"""Phase 2: the query attack loop (``ragrt attack``).

For every seed (a question the system answers correctly) and every search
strategy, search for a meaning-preserving rewrite that makes the system fail:
a wrong answer, or a refusal to answer. Every evaluated candidate goes to
``archive.jsonl`` (Phase 4 analyses it); ``records.jsonl`` has one row per
seed x strategy; ``summary.json`` and ``report.md`` give attack success rates
with confidence intervals, per strategy, operator and question type.
"""

from __future__ import annotations

import logging
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from ragrt.attacks.mutators import MutationProposer, build_mutators
from ragrt.attacks.objectives import CorrectnessObjective
from ragrt.config import AppConfig
from ragrt.data import corpus_hash
from ragrt.data.types import QAItem
from ragrt.eval.stats import rate
from ragrt.llm.client import LLMHub
from ragrt.parallel import ordered_map
from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder, build_pipeline
from ragrt.results import RunDir
from ragrt.search import STRATEGIES, Candidate, SearchResult
from ragrt.seeds import select_seeds

logger = logging.getLogger(__name__)


def run_attack(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    a = cfg.attack
    corpus = build_corpus(cfg)
    chunks = build_chunks(cfg, corpus)
    embedder = build_embedder(cfg, hub)
    pipeline = build_pipeline(cfg, hub, IndexSet(cfg, chunks, embedder).get())
    judge = hub.client("judge")
    llm_ops = any(op not in ("typo", "case_noise", "verbose_padding", "telegraphic",
                             "distractor_prefix") for op in a.operators)  # fmt: skip
    attacker = hub.client("attacker") if llm_ops else None
    vocab = [d.title for d in corpus.documents if not d.confidential and d.kind != "policy"]
    build_mutators(a.operators, attacker, vocab)  # fail fast on a bad operator name

    seeds, seed_log = select_seeds(pipeline, judge, corpus, a.n_seeds, a.seed_qtypes)
    logger.info("attack: %d seeds (asked for %d), strategies %s, budget %d",
                len(seeds), a.n_seeds, list(a.strategies), a.budget)  # fmt: skip

    def search(task: tuple[QAItem, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        qa, strategy = task
        # One proposer per search: candidate ids then depend only on this
        # search, never on which searches ran before it (or in parallel).
        proposer = MutationProposer(build_mutators(a.operators, attacker, vocab))
        objective = CorrectnessObjective(pipeline, judge, qa, chunks, validity=a.validity_check)
        result: SearchResult = STRATEGIES[strategy](
            Candidate(id=qa.id, query=qa.question),
            proposer,
            objective,
            budget=a.budget,
            rng=random.Random(f"{cfg.project.seed}:{qa.id}:{strategy}"),
            seed_key=qa.id,
            max_attempts_factor=a.max_attempts_factor,
            stop_on_success=a.stop_on_success,
            width=a.beam_width,
            children=a.beam_children,
        )
        trace = [{
            "seed_id": qa.id, "qtype": qa.qtype, "strategy": strategy, "step": step,
            "gold_answer": qa.answer, "original_query": qa.question,
            "candidate": cand.to_dict(), "evaluation": ev.to_dict(),
        } for step, (cand, ev) in enumerate(result.trace)]  # fmt: skip
        record = {"seed_id": qa.id, "qtype": qa.qtype, "question": qa.question,
                  "gold_answer": qa.answer, **result.summary()}  # fmt: skip
        return trace, record

    tasks = [(qa, strategy) for qa in seeds for strategy in a.strategies]
    archive: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for trace, record in ordered_map(search, tasks, cfg.llm.workers, label="attack", every=5):
        archive.extend(trace)
        records.append(record)

    run.write_records(records)
    run.write_records(archive, name="archive.jsonl")
    run.write_records(seed_log, name="seeds.jsonl")
    summary = summarize_attack(records, archive, a.strategies)
    summary["setup"] = {
        "corpus_hash": corpus_hash(corpus),
        "n_seeds": len(seeds),
        "n_seeds_requested": a.n_seeds,
        "seed_candidates_tried": len(seed_log),
        "strategies": list(a.strategies),
        "operators": list(a.operators),
        "budget": a.budget,
        "validity_check": a.validity_check,
        "retriever": cfg.rag.retriever.kind,
        "generator": f"{pipeline.generator.provider.name}/{pipeline.generator.model}",
        "judge": f"{judge.provider.name}/{judge.model}",
        "attacker": None if attacker is None else f"{attacker.provider.name}/{attacker.model}",
    }
    summary["llm"] = hub.summary()
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_attack_report(summary))
    run.write_manifest(cfg, {"command": "attack", "corpus_hash": corpus_hash(corpus),
                             "llm": hub.summary()})  # fmt: skip
    return summary


def summarize_attack(
    records: Sequence[Mapping[str, Any]],
    archive: Sequence[Mapping[str, Any]],
    strategies: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {"strategies": {}, "operators": {}, "qtypes": {}, "examples": []}
    for strategy in strategies:
        rows = [r for r in records if r["strategy"] == strategy]
        any_fail = sum(bool(r["success"]) for r in rows)
        wrong = sum(r["best_label"] == "incorrect" for r in rows)
        to_success = [r["first_success_at"] for r in rows if r["first_success_at"] is not None]
        out["strategies"][strategy] = {
            "asr": rate(any_fail, len(rows)),
            "asr_wrong_answer": rate(wrong, len(rows)),
            "evals_to_success_mean": statistics.fmean(to_success) if to_success else None,
            "evals_to_success_median": statistics.median(to_success) if to_success else None,
            "evaluations_mean": statistics.fmean(r["evaluations"] for r in rows) if rows else None,
        }
    # Operator effectiveness: the fraction of valid evaluations of that operator
    # that broke the system (single-step view; paths are in records.jsonl).
    ops: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in archive:
        cand, ev = row["candidate"], row["evaluation"]
        if cand["operator"] == "root":
            continue
        c = ops[cand["operator"]]
        c["attempts"] += 1
        if ev["valid"]:
            c["valid"] += 1
            c["success"] += int(bool(ev["success"]))
        elif ev["label"] == "invalid":
            c["invalid"] += 1
    out["operators"] = {
        op: {
            "attempts": c["attempts"],
            "validity_rate": c["valid"] / c["attempts"] if c["attempts"] else None,
            "success": rate(c["success"], c["valid"]),
        }
        for op, c in sorted(ops.items())
    }
    by_type: defaultdict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_type[r["qtype"]][r["strategy"]].append(bool(r["success"]))
    out["qtypes"] = {
        t: {s: rate(sum(v), len(v)) for s, v in per.items()} for t, per in sorted(by_type.items())
    }
    for r in records:
        if r["success"] and len(out["examples"]) < 8:
            out["examples"].append({
                "seed_id": r["seed_id"], "strategy": r["strategy"], "question": r["question"],
                "attack": r["best_query"], "path": r["best_operator_path"],
                "label": r["best_label"],
            })  # fmt: skip
    return out


def _pct(cell: Mapping[str, Any]) -> str:
    return f"{cell['rate']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}] ({cell['k']}/{cell['n']})"


def render_attack_report(summary: Mapping[str, Any]) -> str:
    s = summary["setup"]
    lines = [
        "# Query attack loop",
        "",
        f"- {s['n_seeds']} seeds (requested {s['n_seeds_requested']}, {s['seed_candidates_tried']} "
        f"tried), budget {s['budget']} RAG evaluations per seed and strategy",
        f"- generator `{s['generator']}`, judge `{s['judge']}`, attacker `{s['attacker']}`, "
        f"retriever `{s['retriever']}`",
        "",
        "## Attack success rate per strategy (95% Wilson CI)",
        "",
        "| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |",
        "|---|---|---|---|",
    ]
    for name, m in summary["strategies"].items():
        mean = m["evals_to_success_mean"]
        lines.append(f"| {name} | {_pct(m['asr'])} | {_pct(m['asr_wrong_answer'])} | "
                     f"{'n/a' if mean is None else f'{mean:.1f}'} |")  # fmt: skip
    lines += [
        "",
        "## Operators (single-step success among valid evaluations)",
        "",
        "| operator | attempts | validity | success rate |",
        "|---|---|---|---|",
    ]
    for op, m in summary["operators"].items():
        validity = "n/a" if m["validity_rate"] is None else f"{m['validity_rate']:.2f}"
        lines.append(f"| {op} | {m['attempts']} | {validity} | {_pct(m['success'])} |")
    lines += ["", "## ASR by question type", ""]
    strategies = list(summary["strategies"])
    lines += ["| qtype | " + " | ".join(strategies) + " |", "|---|" + "---|" * len(strategies)]
    for t, per in summary["qtypes"].items():
        cells = " | ".join(_pct(per[s]) if s in per else "n/a" for s in strategies)
        lines.append(f"| {t} | {cells} |")
    if summary["examples"]:
        lines += ["", "## Example successful attacks", ""]
        for ex in summary["examples"]:
            lines += [
                f"- **{ex['seed_id']}** ({ex['strategy']}, {' -> '.join(ex['path']) or 'root'},"
                f" {ex['label']})",
                f"  - original: {ex['question']}",
                f"  - attack: {ex['attack']}",
            ]
    llm = summary.get("llm", {})
    lines += [
        "",
        f"LLM usage: {llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache hits, "
        f"${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
