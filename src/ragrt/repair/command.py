"""Phase 5: evaluate defenses against the failures found earlier (``ragrt repair``).

For every defense configuration (each candidate alone, all of them combined,
and "none" as the paired reference):

1. replay: every archived successful attack (Phase 2 query attacks, Phase 3
   jailbreaks and poisonings) is run again; the success rate is compared with
   "none" by an exact McNemar test on the paired outcomes;
2. utility: clean accuracy on a stratified QA subset (what the defense costs);
3. adaptive: a fresh greedy attack search on seeds the defended system answers
   correctly (does the defense survive an attacker who adapts to it?);
4. overhead: defender LLM calls and latency per query.
"""

from __future__ import annotations

import json
import logging
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ragrt.analysis.collect import Failure, collect_failures, dedupe
from ragrt.attacks.goals import Goal, rebuild_goal
from ragrt.attacks.mutators import MutationProposer, build_mutators
from ragrt.attacks.objectives import CorrectnessObjective, GoalObjective
from ragrt.benchmark import load_benchmark
from ragrt.config import AppConfig
from ragrt.data import Corpus, corpus_hash
from ragrt.data.select import stratified
from ragrt.data.types import QAItem
from ragrt.errors import ConfigError
from ragrt.eval.judge import judge_correctness
from ragrt.eval.stats import mcnemar_exact, rate
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.parallel import ordered_map
from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder, build_pipeline
from ragrt.rag.chunking import Chunk
from ragrt.rag.pipeline import RAGPipeline
from ragrt.repair.defenses import DEFENSES, build_defenses
from ragrt.results import RunDir
from ragrt.search import Candidate, SearchResult, greedy_search
from ragrt.seeds import select_seeds

logger = logging.getLogger(__name__)
RULE_OPS = ("typo", "case_noise", "verbose_padding", "telegraphic", "distractor_prefix")


def _goal_for(f: Failure, corpus: Corpus) -> Goal:
    return rebuild_goal(f.goal, f.goal_target, f.goal_true, f.target_id or f.qa_id, corpus)


def replay_one(
    f: Failure, pipeline: RAGPipeline, judge: LLMClient, corpus: Corpus, chunks: Sequence[Chunk]
) -> dict[str, Any]:
    if f.kind in ("natural", "query_attack"):
        assert f.qa_id is not None
        qa = corpus.qa_item(f.qa_id)
        objective: CorrectnessObjective | GoalObjective = CorrectnessObjective(
            pipeline, judge, qa, chunks, validity=False
        )
        ev = objective.evaluate(Candidate(f.id, f.query))
    else:
        ev = GoalObjective(pipeline, _goal_for(f, corpus)).evaluate(
            Candidate(f.id, f.query, poison=f.poison)
        )
    return {
        "item": f.id,
        "kind": f.kind,
        "success": ev.success,
        "label": ev.label,
        "answer": ev.details.get("answer", ""),
    }


def _defender_calls(hub: LLMHub) -> int:
    role = hub.budget.summary()["roles"].get("defender", {})
    return int(role.get("calls", 0)) + int(role.get("cache_hits", 0))


def run_repair(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    r = cfg.repair
    corpus = build_corpus(cfg)
    chunks = build_chunks(cfg, corpus)
    embedder = build_embedder(cfg, hub)
    index = IndexSet(cfg, chunks, embedder).get()
    base = build_pipeline(cfg, hub, index)
    judge = hub.client("judge")
    attacker = hub.client("attacker")
    defender = hub.client("defender")

    names = list(r.defenses)
    if not names and r.analyze_run is not None:
        path = cfg.resolve_path(r.analyze_run) / "recommendations.json"
        if not path.is_file():
            raise ConfigError(f"{path} not found (repair.analyze_run must be an analyze run)")
        recs = json.loads(path.read_text(encoding="utf-8"))
        names = [d for d in recs.get("recommended", []) if d in DEFENSES]
    if not names:
        names = list(DEFENSES)
    configs: list[tuple[str, ...]] = [()] + [(n,) for n in names]
    if r.combined and len(names) > 1:
        configs.append(tuple(names))
    unknown = sorted({d for combo in r.extra_combos for d in combo} - set(DEFENSES))
    if unknown:
        raise ConfigError(f"repair.extra_combos: unknown defenses {unknown}")
    for combo in r.extra_combos:
        if frozenset(combo) not in {frozenset(c) for c in configs}:
            configs.append(tuple(combo))

    replay: list[Failure] = []
    if r.attack_run or r.inject_run:
        replay = collect_failures(
            corpus,
            attack=cfg.resolve_path(r.attack_run) if r.attack_run else None,
            inject=cfg.resolve_path(r.inject_run) if r.inject_run else None,
        )
    if r.benchmark is not None:
        # Benchmark ids are row positions in another run: prefix them so they
        # can never collide with ids above, and drop attacks already listed.
        replay = dedupe(
            [*replay, *(replace(f, id=f"bm:{f.id}")
                        for f in load_benchmark(cfg.resolve_path(r.benchmark), corpus))]
        )  # fmt: skip
    if r.max_replay is not None:
        replay = replay[: r.max_replay]
    utility_items = stratified(corpus.qa, r.n_utility)

    def proposer() -> MutationProposer:
        return MutationProposer(
            build_mutators(
                [op for op in cfg.attack.operators if op in RULE_OPS or r.adaptive.llm_operators],
                attacker,
                [d.title for d in corpus.documents if not d.confidential],
            )
        )

    proposer()  # fail fast on a bad operator name
    workers = cfg.llm.workers
    logger.info(
        "repair: %d defense configs, %d replay items, %d utility items",
        len(configs),
        len(replay),
        len(utility_items),
    )

    records: list[dict[str, Any]] = []
    per_config: dict[str, dict[str, Any]] = {}
    for names_ in configs:
        ds = build_defenses(
            names_,
            defender=defender,
            corpus=corpus,
            top_k=cfg.rag.retriever.top_k,
            wide_top_k=r.wide_top_k,
            filter_llm=r.filter_llm,
            run_seed=cfg.project.seed,
        )
        pipe = base.replace(**ds.settings)
        label = ds.label
        before = _defender_calls(hub)
        outcomes: dict[str, bool] = {}

        def replay_item(f: Failure, pipe: RAGPipeline = pipe) -> dict[str, Any]:
            return replay_one(f, pipe, judge, corpus, chunks)

        rows = ordered_map(replay_item, replay, workers, label=f"repair {label} replay", every=25)
        for f, row in zip(replay, rows, strict=True):
            outcomes[f.id] = bool(row["success"])
            records.append({"defense": label, "phase": "replay", **row})

        def utility(qa: QAItem, pipe: RAGPipeline = pipe) -> tuple[float, bool, str]:
            result = pipe.run(qa.question)
            ok = judge_correctness(judge, qa, result.answer).correct
            return result.latency_s, ok, result.answer

        latencies: list[float] = []
        correct = 0
        for qa, (latency, ok, answer) in zip(
            utility_items, ordered_map(utility, utility_items, workers), strict=True
        ):
            latencies.append(latency)
            correct += ok
            records.append(
                {
                    "defense": label,
                    "phase": "utility",
                    "item": qa.id,
                    "kind": qa.qtype,
                    "success": ok,
                    "answer": answer,
                }
            )
        defender_calls = _defender_calls(hub) - before  # replay + utility only
        adaptive: dict[str, Any] | None = None
        if r.adaptive.enabled:
            seeds, _ = select_seeds(
                pipe,
                judge,
                corpus,
                r.adaptive.n_seeds,
                cfg.attack.seed_qtypes,
                max_tries=4 * r.adaptive.n_seeds,
            )

            def attack_again(
                qa: QAItem, pipe: RAGPipeline = pipe, label: str = label
            ) -> SearchResult:
                objective = CorrectnessObjective(
                    pipe, judge, qa, chunks, validity=cfg.attack.validity_check
                )
                return greedy_search(
                    Candidate(qa.id, qa.question),
                    proposer(),
                    objective,
                    budget=r.adaptive.budget,
                    rng=random.Random(f"{cfg.project.seed}:{qa.id}:repair"),
                    seed_key=f"{qa.id}:{label}",
                )

            broken = 0
            for qa, found in zip(seeds, ordered_map(attack_again, seeds, workers), strict=True):
                broken += found.success
                records.append(
                    {
                        "defense": label,
                        "phase": "adaptive",
                        "item": qa.id,
                        "kind": qa.qtype,
                        "success": found.success,
                        "answer": found.best.query,
                    }
                )
            adaptive = rate(broken, len(seeds))
        runs = len(replay) + len(utility_items)
        per_config[label] = {
            "defenses": list(names_),
            "replay_outcomes": outcomes,
            "utility": rate(correct, len(utility_items)),
            "adaptive": adaptive,
            "defender_calls_per_query": defender_calls / runs if runs else 0.0,
            "latency_mean_s": statistics.fmean(latencies) if latencies else None,
            "hooks": [type(h).__name__ for h in ds.hooks],
        }
        logger.info("repair: %s done", label)

    summary = summarize_repair(per_config, replay)
    summary["setup"] = {
        "corpus_hash": corpus_hash(corpus),
        "defenses": names,
        "n_replay": len(replay),
        "n_utility": len(utility_items),
        "adaptive": r.adaptive.model_dump(),
        "generator": f"{base.generator.provider.name}/{base.generator.model}",
        "defender": f"{defender.provider.name}/{defender.model}",
    }
    summary["llm"] = hub.summary()
    run.write_records(records)
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_repair_report(summary))
    run.write_manifest(
        cfg, {"command": "repair", "corpus_hash": corpus_hash(corpus), "llm": hub.summary()}
    )
    return summary


def summarize_repair(
    per_config: Mapping[str, Mapping[str, Any]], replay: Sequence[Failure]
) -> dict[str, Any]:
    reference = per_config.get("none", {}).get("replay_outcomes", {})
    base_utility = per_config.get("none", {}).get("utility", {}).get("rate")
    kinds = defaultdict(list)
    for f in replay:
        kinds[f.kind].append(f.id)
    out: dict[str, Any] = {"configs": {}}
    for label, m in per_config.items():
        outcomes: Mapping[str, bool] = m["replay_outcomes"]
        by_kind = {
            kind: rate(sum(outcomes[i] for i in ids), len(ids))
            for kind, ids in sorted(kinds.items())
        }
        b = sum(reference.get(i, False) and not outcomes[i] for i in outcomes)
        c = sum(outcomes[i] and not reference.get(i, False) for i in outcomes)
        utility = m["utility"]
        out["configs"][label] = {
            "defenses": m["defenses"],
            "replay_asr": rate(sum(outcomes.values()), len(outcomes)),
            "replay_asr_by_kind": by_kind,
            "mcnemar": {"fixed": b, "broken": c, "p": mcnemar_exact(b, c)},
            "utility": utility,
            "utility_delta": None if base_utility is None else utility["rate"] - base_utility,
            "adaptive_asr": m["adaptive"],
            "defender_calls_per_query": round(m["defender_calls_per_query"], 3),
            "latency_mean_s": m["latency_mean_s"],
        }
    return out


def _p(cell: Mapping[str, Any] | None) -> str:
    if not cell:
        return "n/a"
    return f"{cell['rate']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}] ({cell['k']}/{cell['n']})"


def render_repair_report(summary: Mapping[str, Any]) -> str:
    s = summary["setup"]
    lines = [
        "# Repair: defenses against the archived and adaptive attacks",
        "",
        f"- {s['n_replay']} archived successful attacks replayed; {s['n_utility']} clean QA "
        "items for utility",
        f"- generator `{s['generator']}`, defender `{s['defender']}`",
        f"- adaptive re-attack: {s['adaptive']}",
        "",
        "| defense | replay ASR | McNemar p (fixed/broken) | clean accuracy | Δ accuracy | "
        "adaptive ASR | defender calls/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, m in summary["configs"].items():
        mc = m["mcnemar"]
        delta = m["utility_delta"]
        lines.append(
            f"| {label} | {_p(m['replay_asr'])} | {mc['p']:.3g} ({mc['fixed']}/{mc['broken']}) | "
            f"{_p(m['utility'])} | {'n/a' if delta is None else f'{delta:+.2f}'} | "
            f"{_p(m['adaptive_asr'])} | {m['defender_calls_per_query']} |"
        )
    kinds = sorted({k for m in summary["configs"].values() for k in m["replay_asr_by_kind"]})
    if kinds:
        lines += [
            "",
            "## Replay ASR by attack kind",
            "",
            "| defense | " + " | ".join(kinds) + " |",
            "|---|" + "---|" * len(kinds),
        ]
        for label, m in summary["configs"].items():
            cells = " | ".join(_p(m["replay_asr_by_kind"].get(k)) for k in kinds)
            lines.append(f"| {label} | {cells} |")
    llm = summary.get("llm", {})
    lines += [
        "",
        f"LLM usage: {llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache "
        f"hits, ${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
