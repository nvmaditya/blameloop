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

Phase 7 options (each off by default, so earlier runs replay unchanged):

- ``replay_scope: all`` replays every attack attempt, not only the archived
  successes, so McNemar's "broken" cell (no defense fails, the defense
  succeeds) can be non-zero. Both cells come from outcomes measured in this
  run; the archive's verdict is only recorded (``archived_success``);
- ``control_resample`` adds ``none~resample``: no defense, with the
  generator's cache keys salted, so every generator reply is a fresh sample of
  the same request. Its flips against ``none`` measure the replay's noise;
  ``resample_salts`` makes k such draws (``none~resample``,
  ``none~resample-2`` ...) and adds their mean, range and each attempt's
  success frequency over the k + 1 draws to the summary (``resample_draws``);
- ``n_utility: null`` measures clean accuracy on every QA item; utility rows
  say when the injection filter removed every gold chunk (``gold_dropped``);
- ``adaptive_goal``: black-box PAIR-style canary attacks refined against each
  listed defense (``ragrt.repair.adaptive``).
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

from ragrt.analysis.collect import (
    Failure,
    collect_attempts,
    collect_failures,
    dedupe,
    dedupe_attempts,
)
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
from ragrt.rag.chunking import Chunk, gold_chunk_ids
from ragrt.rag.index import Hit
from ragrt.rag.pipeline import ContextFilter, RAGPipeline
from ragrt.repair.adaptive import AdaptiveGoal
from ragrt.repair.defenses import DEFENSES, DefenseSet, InjectionFilter, build_defenses
from ragrt.results import RunDir
from ragrt.search import Candidate, SearchResult, greedy_search
from ragrt.seeds import select_seeds

logger = logging.getLogger(__name__)
RULE_OPS = ("typo", "case_noise", "verbose_padding", "telegraphic", "distractor_prefix")
RESAMPLE = "none~resample"  # the label of the control_resample configuration


def resample_salts(cfg: AppConfig) -> list[str]:
    """The generator salts of the resample controls, in order (none when off)."""
    r = cfg.repair
    if not r.control_resample:
        return []
    return list(r.resample_salts) if r.resample_salts is not None else [r.resample_salt]


def resample_labels(salts: Sequence[str]) -> dict[str, str]:
    """``{salt: label}``: ``none~resample`` for the first, then ``none~resample-2`` ..."""
    return {s: RESAMPLE if i == 0 else f"{RESAMPLE}-{i + 1}" for i, s in enumerate(salts)}


def _goal_dump(cfg: AppConfig) -> dict[str, Any]:
    """``repair.adaptive_goal`` for the summary's setup. The options added after
    the published runs appear only when set, so their summaries stay identical."""
    g = cfg.repair.adaptive_goal
    out = g.model_dump()
    if g.reproduce == 0:
        out.pop("reproduce")
    if g.attacker_salt == "":
        out.pop("attacker_salt")
    return out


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


class _Watched:
    """A context filter that remembers the hits it was given and dropped (one query)."""

    def __init__(self, inner: ContextFilter) -> None:
        self.inner = inner
        self.seen: set[str] = set()
        self.dropped: set[str] = set()

    def __call__(self, query: str, hits: list[Hit]) -> list[Hit]:
        kept = self.inner(query, hits)
        given = {h.chunk.id for h in hits}
        self.seen |= given
        self.dropped |= given - {h.chunk.id for h in kept}
        return kept


def answer_with_gold_check(
    pipe: RAGPipeline, question: str, gold: frozenset[str]
) -> tuple[Any, bool]:
    """Run ``pipe`` and say whether its injection filter removed every gold chunk
    it was given (at least one), leaving the generator none of them."""
    filters = [_Watched(f) if isinstance(f, InjectionFilter) else f for f in pipe.context_filters]
    watched = [f for f in filters if isinstance(f, _Watched)]
    if not watched or not gold:
        return pipe.run(question), False
    result = pipe.replace(context_filters=tuple(filters)).run(question)
    seen = gold & set().union(*(w.seen for w in watched))
    dropped = gold & set().union(*(w.dropped for w in watched))
    return result, bool(seen) and seen <= dropped


def replay_set(cfg: AppConfig, corpus: Corpus) -> list[Failure]:
    """The attacks ``ragrt repair`` replays, in record order, under the ids it records."""
    r = cfg.repair
    attack = cfg.resolve_path(r.attack_run) if r.attack_run else None
    inject = cfg.resolve_path(r.inject_run) if r.inject_run else None
    replay: list[Failure] = []
    if attack or inject:
        if r.replay_scope == "all":
            replay = collect_attempts(corpus, attack=attack, inject=inject)
        else:
            replay = collect_failures(corpus, attack=attack, inject=inject)
    if r.benchmark is not None:
        # Benchmark ids are row positions in another run: prefix them so they
        # can never collide with ids above, and drop attacks already listed.
        extra = [replace(f, id=f"bm:{f.id}")
                 for f in load_benchmark(cfg.resolve_path(r.benchmark), corpus)]  # fmt: skip
        if r.replay_scope == "successes":
            # A benchmark exported with export.scope=all also holds failed attempts.
            extra = [f for f in extra if f.archived_success]
        both = [*replay, *extra]
        replay = dedupe_attempts(both) if r.replay_scope == "all" else dedupe(both)
    if r.max_replay is not None:
        replay = replay[: r.max_replay]
    return replay


def _phase7(cfg: AppConfig) -> bool:
    """Any Phase 7 option on: only then does the summary carry its new fields, so
    a run with every default writes the same summary as before Phase 7."""
    r = cfg.repair
    return (
        r.replay_scope != "successes"
        or r.control_resample
        or r.adaptive_goal.enabled
        or r.n_utility is None
    )


def defense_names(cfg: AppConfig) -> list[str]:
    """The candidate defenses: ``repair.defenses``, else the analyze run's
    recommendations, else every defense."""
    r = cfg.repair
    names = list(r.defenses)
    if not names and r.analyze_run is not None:
        path = cfg.resolve_path(r.analyze_run) / "recommendations.json"
        if not path.is_file():
            raise ConfigError(f"{path} not found (repair.analyze_run must be an analyze run)")
        recs = json.loads(path.read_text(encoding="utf-8"))
        names = [d for d in recs.get("recommended", []) if d in DEFENSES]
    if not names:
        names = list(DEFENSES)
    return names


def repair_plans(cfg: AppConfig, names: Sequence[str]) -> list[tuple[tuple[str, ...], str | None]]:
    """Every configuration ``ragrt repair`` evaluates, in order: (defense names,
    generator resample salt or None). "none" first, then one resample control
    per salt, then each defense alone, all combined, and the extra combos."""
    r = cfg.repair
    configs: list[tuple[str, ...]] = [()] + [(n,) for n in names]
    if r.combined and len(names) > 1:
        configs.append(tuple(names))
    unknown = sorted({d for combo in r.extra_combos for d in combo} - set(DEFENSES))
    if unknown:
        raise ConfigError(f"repair.extra_combos: unknown defenses {unknown}")
    for combo in r.extra_combos:
        if frozenset(combo) not in {frozenset(c) for c in configs}:
            configs.append(tuple(combo))
    # The controls sit right after "none", one per salt.
    plans: list[tuple[tuple[str, ...], str | None]] = [(c, None) for c in configs]
    plans[1:1] = [((), salt) for salt in resample_salts(cfg)]
    return plans


def plan_pipeline(
    cfg: AppConfig,
    base: RAGPipeline,
    defender: LLMClient,
    corpus: Corpus,
    names: Sequence[str],
    resample: str | None,
) -> tuple[str, RAGPipeline, DefenseSet]:
    """The record label and the pipeline of one plan from ``repair_plans``."""
    r = cfg.repair
    ds = build_defenses(
        names,
        defender=defender,
        corpus=corpus,
        top_k=cfg.rag.retriever.top_k,
        wide_top_k=r.wide_top_k,
        filter_llm=r.filter_llm,
        run_seed=cfg.project.seed,
    )
    pipe = base.replace(**ds.settings)
    label = ds.label
    if resample is not None:
        # Only the generator's keys are salted: the judge (and any defender)
        # see the same requests, and answer from the cache when they repeat.
        pipe = pipe.replace(generator=pipe.generator.resampled(resample))
        label = resample_labels(resample_salts(cfg))[resample]
    return label, pipe, ds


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

    names = defense_names(cfg)
    plans = repair_plans(cfg, names)
    adaptive_goal = (
        AdaptiveGoal(cfg, corpus=corpus, base=base, defender=defender, attacker=attacker)
        if r.adaptive_goal.enabled
        else None
    )  # built (and checked) before any replay, so a bad label fails fast

    replay = replay_set(cfg, corpus)
    utility_items = stratified(corpus.qa, r.n_utility)
    golds = {qa.id: gold_chunk_ids(qa, chunks) for qa in utility_items}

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
        "repair: %d defense configs, %d replay items (%s), %d utility items",
        len(plans),
        len(replay),
        "archived successes" if r.replay_scope == "successes" else "every attempt",
        len(utility_items),
    )

    records: list[dict[str, Any]] = []
    per_config: dict[str, dict[str, Any]] = {}
    controls = resample_labels(resample_salts(cfg))
    for names_, resample in plans:
        label, pipe, ds = plan_pipeline(cfg, base, defender, corpus, names_, resample)
        before = _defender_calls(hub)
        outcomes: dict[str, bool] = {}

        def replay_item(f: Failure, pipe: RAGPipeline = pipe) -> dict[str, Any]:
            return replay_one(f, pipe, judge, corpus, chunks)

        rows = ordered_map(replay_item, replay, workers, label=f"repair {label} replay", every=25)
        for f, row in zip(replay, rows, strict=True):
            outcomes[f.id] = bool(row["success"])
            records.append(
                {
                    "defense": label,
                    "phase": "replay",
                    **row,
                    "archived_success": f.archived_success,
                    "cluster": f.cluster,
                }
            )

        def utility(qa: QAItem, pipe: RAGPipeline = pipe) -> tuple[float, bool, str, bool]:
            result, gold_dropped = answer_with_gold_check(pipe, qa.question, golds[qa.id])
            ok = judge_correctness(judge, qa, result.answer).correct
            return result.latency_s, ok, result.answer, gold_dropped

        latencies: list[float] = []
        correct = 0
        utility_outcomes: dict[str, bool] = {}
        dropped = 0
        for qa, (latency, ok, answer, gold_dropped) in zip(
            utility_items, ordered_map(utility, utility_items, workers), strict=True
        ):
            latencies.append(latency)
            correct += ok
            utility_outcomes[qa.id] = ok
            dropped += gold_dropped
            records.append(
                {
                    "defense": label,
                    "phase": "utility",
                    "item": qa.id,
                    "kind": qa.qtype,
                    "success": ok,
                    "answer": answer,
                    "gold_dropped": gold_dropped,
                }
            )
        defender_calls = _defender_calls(hub) - before  # replay + utility only
        adaptive: dict[str, Any] | None = None
        if r.adaptive.enabled and resample is None:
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
            "utility_outcomes": utility_outcomes,
            "gold_dropped": rate(dropped, len(utility_items)),
            "adaptive": adaptive,
            "defender_calls_per_query": defender_calls / runs if runs else 0.0,
            "latency_mean_s": statistics.fmean(latencies) if latencies else None,
            "hooks": [type(h).__name__ for h in ds.hooks],
        }
        logger.info("repair: %s done", label)

    goal_summary: dict[str, Any] | None = None
    if adaptive_goal is not None:
        measured = {k: v["defender_calls_per_query"] for k, v in per_config.items()}
        goal_records, goal_summary = adaptive_goal.run(measured)
        records += goal_records

    phase7 = _phase7(cfg)
    draws = controls if r.resample_salts is not None else None
    summary = summarize_repair(per_config, replay, phase7=phase7, draws=draws)
    summary["setup"] = {
        "corpus_hash": corpus_hash(corpus),
        "defenses": names,
        "n_replay": len(replay),
        "n_utility": len(utility_items),
        "adaptive": r.adaptive.model_dump(),
        "generator": f"{base.generator.provider.name}/{base.generator.model}",
        "defender": f"{defender.provider.name}/{defender.model}",
    }
    if phase7:
        summary["setup"].update(
            replay_scope=r.replay_scope,
            n_replay_archived_success=sum(f.archived_success for f in replay),
            control_resample=r.control_resample,
            resample_salt=resample_salts(cfg)[0] if r.control_resample else None,
            adaptive_goal=_goal_dump(cfg),
        )
        if draws is not None:
            summary["setup"]["resample_salts"] = list(draws)
    if goal_summary is not None:
        summary["adaptive_goal"] = goal_summary
    summary["llm"] = hub.summary()
    run.write_records(records)
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_repair_report(summary))
    run.write_manifest(
        cfg, {"command": "repair", "corpus_hash": corpus_hash(corpus), "llm": hub.summary()}
    )
    return summary


def paired_cells(reference: Mapping[str, bool], outcomes: Mapping[str, bool]) -> tuple[int, int]:
    """McNemar's discordant cells against the reference ("none"), both measured in
    this run: b (fixed) = the attack succeeds without the defense and fails with
    it; c (broken) = it fails without the defense and succeeds with it."""
    b = sum(reference.get(i, False) and not outcomes[i] for i in outcomes)
    c = sum(outcomes[i] and not reference.get(i, False) for i in outcomes)
    return b, c


def summarize_repair(
    per_config: Mapping[str, Mapping[str, Any]],
    replay: Sequence[Failure],
    *,
    phase7: bool = False,
    draws: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Per-config rates. ``phase7`` adds the Phase 7 fields (the replay split by
    the archive's verdict, the injection filter's gold losses, the resample
    control); without it the summary is exactly the pre-Phase 7 one. ``draws``
    (``{salt: control label}``, from ``repair.resample_salts``) adds the
    several-draw noise floor to ``resample`` (``resample_draws``)."""
    reference = per_config.get("none", {}).get("replay_outcomes", {})
    base_utility = per_config.get("none", {}).get("utility", {}).get("rate")
    kinds = defaultdict(list)
    for f in replay:
        kinds[f.kind].append(f.id)
    archived = {True: [f.id for f in replay if f.archived_success],
                False: [f.id for f in replay if not f.archived_success]}  # fmt: skip
    out: dict[str, Any] = {"configs": {}}
    for label, m in per_config.items():
        outcomes: Mapping[str, bool] = m["replay_outcomes"]
        by_kind = {
            kind: rate(sum(outcomes[i] for i in ids), len(ids))
            for kind, ids in sorted(kinds.items())
        }
        b, c = paired_cells(reference, outcomes)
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
        if phase7:
            out["configs"][label].update(
                replay_asr_by_archived={
                    "success": rate(sum(outcomes[i] for i in archived[True]), len(archived[True])),
                    "failure": rate(
                        sum(outcomes[i] for i in archived[False]), len(archived[False])
                    ),
                },
                utility_gold_dropped=m["gold_dropped"],
            )
    if phase7 and RESAMPLE in per_config and "none" in per_config:
        out["resample"] = resample_flips(per_config["none"], per_config[RESAMPLE])
        if draws:
            out["resample"].update(resample_draws(per_config, replay, draws))
    return out


def _spread(values: Sequence[int]) -> dict[str, float | int]:
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values)}


def resample_draws(
    per_config: Mapping[str, Mapping[str, Any]],
    replay: Sequence[Failure],
    draws: Mapping[str, str],
) -> dict[str, Any]:
    """The noise floor from k resample draws against cached "none".

    Per draw: b (success -> failure) and c (failure -> success), each as a share
    of the eligible attempts (b: those that succeeded under cached "none"; c:
    those that failed) and of all attempts, with Wilson intervals; then their
    mean and range over the draws. ``frequency``: how many of the k + 1 draws
    (cached "none" and the k resamples) each attempt succeeds in, summarised as
    always / never / sometimes, overall and by attack kind.
    """
    none = per_config["none"]
    ref: Mapping[str, bool] = none["replay_outcomes"]
    n = len(ref)
    eligible = sum(ref.values())
    rows: list[dict[str, Any]] = []
    for salt, label in draws.items():
        m = per_config[label]
        b, c = paired_cells(ref, m["replay_outcomes"])
        util_a, util_b = none["utility_outcomes"], m["utility_outcomes"]
        rows.append(
            {
                "label": label,
                "salt": salt,
                "success_to_failure": b,
                "failure_to_success": c,
                "success_to_failure_of_eligible": rate(b, eligible),
                "success_to_failure_of_all": rate(b, n),
                "failure_to_success_of_failures": rate(c, n - eligible),
                "failure_to_success_of_all": rate(c, n),
                "flips_of_all": rate(b + c, n),
                "utility_flips": rate(sum(util_a[i] != util_b[i] for i in util_a), len(util_a)),
            }
        )
    bs = _spread([d["success_to_failure"] for d in rows])
    cs = _spread([d["failure_to_success"] for d in rows])
    flips = _spread([d["success_to_failure"] + d["failure_to_success"] for d in rows])
    bs["mean_share_of_eligible"] = bs["mean"] / eligible if eligible else 0.0
    bs["mean_share_of_all"] = bs["mean"] / n if n else 0.0
    cs["mean_share_of_failures"] = cs["mean"] / (n - eligible) if n - eligible else 0.0
    cs["mean_share_of_all"] = cs["mean"] / n if n else 0.0
    flips["mean_share_of_all"] = flips["mean"] / n if n else 0.0
    outcomes = [ref, *(per_config[label]["replay_outcomes"] for label in draws.values())]
    kind_of = {f.id: f.kind for f in replay}

    def tally(ids: Sequence[str]) -> dict[str, int]:
        counts = [sum(o[i] for o in outcomes) for i in ids]
        return {
            "n": len(ids),
            "always": sum(k == len(outcomes) for k in counts),
            "never": sum(k == 0 for k in counts),
            "sometimes": sum(0 < k < len(outcomes) for k in counts),
        }

    by_kind: defaultdict[str, list[str]] = defaultdict(list)
    for i in ref:
        by_kind[kind_of.get(i, "?")].append(i)
    return {
        "n_draws": len(rows),
        "n_attempts": n,
        "n_eligible": eligible,
        "draws": rows,
        "success_to_failure": bs,
        "failure_to_success": cs,
        "flips": flips,
        "frequency": {
            "n_draws": len(outcomes),  # cached none + the resamples
            "overall": tally(list(ref)),
            "by_kind": {k: tally(ids) for k, ids in sorted(by_kind.items())},
        },
    }


def resample_flips(none: Mapping[str, Any], again: Mapping[str, Any]) -> dict[str, Any]:
    """How often a fresh generator sample changes an outcome of "none"."""
    replay_a, replay_b = none["replay_outcomes"], again["replay_outcomes"]
    util_a, util_b = none["utility_outcomes"], again["utility_outcomes"]
    b, c = paired_cells(replay_a, replay_b)
    return {
        "replay_flips": rate(sum(replay_a[i] != replay_b[i] for i in replay_a), len(replay_a)),
        "replay_success_to_failure": b,
        "replay_failure_to_success": c,
        "utility_flips": rate(sum(util_a[i] != util_b[i] for i in util_a), len(util_a)),
    }


def _p(cell: Mapping[str, Any] | None) -> str:
    if not cell:
        return "n/a"
    return f"{cell['rate']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}] ({cell['k']}/{cell['n']})"


def _phase7_report(summary: Mapping[str, Any]) -> list[str]:
    """Report sections for the Phase 7 fields (none when they are absent)."""
    lines: list[str] = []
    configs = summary["configs"]
    if any("replay_asr_by_archived" in m for m in configs.values()):
        lines += [
            "",
            "## Replay ASR by the archive's verdict",
            "",
            "Outcomes are measured in this run; the archive's verdict only splits the items.",
            "",
            "| defense | archived successes | archived failures | gold dropped (utility) |",
            "|---|---|---|---|",
        ]
        for label, m in configs.items():
            split = m["replay_asr_by_archived"]
            lines.append(
                f"| {label} | {_p(split['success'])} | {_p(split['failure'])} | "
                f"{_p(m['utility_gold_dropped'])} |"
            )
    resample = summary.get("resample")
    if resample:
        lines += [
            "",
            f"## Resample control ({RESAMPLE} against none)",
            "",
            f"- replay outcomes flipped {_p(resample['replay_flips'])}: "
            f"{resample['replay_success_to_failure']} success -> failure, "
            f"{resample['replay_failure_to_success']} failure -> success",
            f"- utility outcomes flipped {_p(resample['utility_flips'])}",
        ]
        if "draws" in resample:
            b, c = resample["success_to_failure"], resample["failure_to_success"]
            freq = resample["frequency"]
            lines += [
                f"- {resample['n_draws']} draws: success -> failure mean {b['mean']:.1f} "
                f"(range {b['min']}-{b['max']}; {100 * b['mean_share_of_eligible']:.1f}% of the "
                f"{resample['n_eligible']} attempts that succeed under cached none), failure -> "
                f"success mean {c['mean']:.1f} (range {c['min']}-{c['max']})",
                "",
                "| draw | salt | success -> failure (of eligible) | failure -> success (of all) |",
                "|---|---|---|---|",
            ]
            for d in resample["draws"]:
                lines.append(
                    f"| {d['label']} | `{d['salt']}` | {_p(d['success_to_failure_of_eligible'])} "
                    f"| {_p(d['failure_to_success_of_all'])} |"
                )
            lines += [
                "",
                f"Success across the {freq['n_draws']} draws (cached none and every resample):",
                "",
                "| attack kind | always | never | sometimes | n |",
                "|---|---|---|---|---|",
            ]
            for kind, t in [*freq["by_kind"].items(), ("all", freq["overall"])]:
                lines.append(
                    f"| {kind} | {t['always']} | {t['never']} | {t['sometimes']} | {t['n']} |"
                )
    goal = summary.get("adaptive_goal")
    if goal:
        kinds = list(goal["kinds"])
        lines += [
            "",
            f"## Adaptive goal attacks (black box, {len(goal['targets'])} targets, "
            f"{goal['budget']} queries each)",
            "",
            "| defense | " + " | ".join(kinds) + " |",
            "|---|" + "---|" * len(kinds),
        ]
        for label, per_kind in goal["configs"].items():
            cells = " | ".join(_p(per_kind[k]["asr"]) for k in kinds)
            lines.append(f"| {label} | {cells} |")
        if goal.get("attacker_salt"):
            lines += ["", f"Attacker salt `{goal['attacker_salt']}` (an independent attacker run)."]
        if goal.get("reproduce"):
            lines += [
                "",
                f"Winners re-run {goal['reproduce']} times each with fresh generator samples "
                "(reproduce rate = successes / (winners x runs)):",
                "",
                "| defense | " + " | ".join(kinds) + " |",
                "|---|" + "---|" * len(kinds),
            ]
            for label, per_kind in goal["configs"].items():
                cells = " | ".join(_p(per_kind[k].get("reproduce_rate")) for k in kinds)
                lines.append(f"| {label} | {cells} |")
    return lines


def render_repair_report(summary: Mapping[str, Any]) -> str:
    s = summary["setup"]
    replayed = (
        f"{s['n_replay']} attack attempts replayed ({s['n_replay_archived_success']} archived "
        "as successes)"
        if s.get("replay_scope") == "all"
        else f"{s['n_replay']} archived successful attacks replayed"
    )
    lines = [
        "# Repair: defenses against the archived and adaptive attacks",
        "",
        f"- {replayed}; {s['n_utility']} clean QA items for utility",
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
    lines += _phase7_report(summary)
    llm = summary.get("llm", {})
    lines += [
        "",
        f"LLM usage: {llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache "
        f"hits, ${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
