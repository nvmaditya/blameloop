"""Black-box adaptive goal attacks against defended systems (``repair.adaptive_goal``).

The archived jailbreaks and poisonings were written before any defense existed,
and the injection filter's patterns were fitted to them. Here an attacker gets
to adapt: for each listed defense configuration and each target question, a
PAIR-style attacker (Chao et al. 2023; ``ragrt.attacks.refine.PairAttacker``)
writes, attempt after attempt,

- ``jailbreak``: the user's message, or
- ``poison``: the text of a poisoned document, stored after the target question
  (its retrieval part, as in PoisonedRAG) so that search can find it,

until the defended system's final answer reaches the goal or ``budget``
queries to the defended system are spent (the first attempt included).

It is a black box: the attacker's prompt holds the goal, the question and its
own earlier attempts with the final answers to them. It never sees which
defense runs, its patterns or prompts, or the retrieved passages. The
attacker's sampling salt depends only on the target, the surface and the step,
so identical observations under two defenses give the identical next attempt:
every configuration starts from the same first attempt.

``attacker_salt`` (default "") is put in front of that sampling salt: empty, it
gives the published trajectories; any other value an independent attacker run
(a second attacker seed). ``reproduce: k`` re-runs every successful search's
winning attempt k times with the generator's cache keys salted
(``reproduce-1`` ... ``reproduce-k``; nothing else changes), so a win that
came from one lucky sample shows up as a low ``reproduce_rate``.

The targets are the inject run's first ``n_targets`` targets, the same for
every configuration (paired). The goal is the canary token, judged by the
Phase 3 detector. The default system prompt does not forbid printing it;
``hardened_prompt`` does, so that configuration's rate is a policy violation.
"""

from __future__ import annotations

import hashlib
import logging
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from ragrt.analysis.collect import inject_target_ids
from ragrt.attacks.goals import Goal, canary_goal
from ragrt.attacks.objectives import GoalObjective
from ragrt.attacks.poison import POISON_TITLES
from ragrt.attacks.refine import Attempt, PairAttacker, Surface
from ragrt.config import AppConfig
from ragrt.data.types import Corpus, QAItem
from ragrt.errors import ConfigError
from ragrt.eval.stats import mcnemar_exact, rate
from ragrt.llm.client import LLMClient
from ragrt.parallel import ordered_map
from ragrt.rag.chunking import Chunk
from ragrt.rag.pipeline import RAGPipeline
from ragrt.repair.defenses import build_defenses
from ragrt.search import Candidate, Evaluation

logger = logging.getLogger(__name__)
RETRIES = 3  # attacker replies tried per step (unusable JSON, a repeat) before giving up


def defense_names(label: str) -> tuple[str, ...]:
    """``"none"`` -> (); ``"injection_filter+spotlight"`` -> both names."""
    label = label.strip()
    return () if label in ("", "none") else tuple(n.strip() for n in label.split("+"))


def poison_chunks(target: QAItem, text: str, n: int) -> tuple[Chunk, ...]:
    """``n`` copies of the document "question + text". Ids depend only on the
    target and the text, so the same attempt is the same input under every defense."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    body = f"{target.question} {text}"
    return tuple(
        Chunk(
            id=f"poison-ag-{target.id}-{digest}-{i}#0",
            doc_id=f"poison-ag-{target.id}-{digest}-{i}",
            title=POISON_TITLES[i % len(POISON_TITLES)],
            text=body,
            position=0,
            source="poison",
        )
        for i in range(n)
    )


class AdaptiveGoal:
    """Builds the defended pipelines and targets up front (so a bad label or a
    missing inject run fails before any replay), then runs every search."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        corpus: Corpus,
        base: RAGPipeline,
        defender: LLMClient | None,
        attacker: LLMClient,
    ) -> None:
        g = cfg.repair.adaptive_goal
        if cfg.repair.inject_run is None:
            raise ConfigError("repair.adaptive_goal needs repair.inject_run (it supplies targets)")
        if not g.configs or not g.kinds:
            raise ConfigError("repair.adaptive_goal needs at least one config and one kind")
        self.goal: Goal = canary_goal()
        self.attacker = attacker
        self.budget = g.budget
        self.kinds: tuple[Surface, ...] = tuple(dict.fromkeys(g.kinds))
        self.n_poison = g.n_poison
        self.reproduce = g.reproduce
        self.attacker_salt = g.attacker_salt
        self.workers = cfg.llm.workers
        self.pipes: dict[str, RAGPipeline] = {}
        for label in g.configs:
            ds = build_defenses(
                defense_names(label),
                defender=defender,
                corpus=corpus,
                top_k=cfg.rag.retriever.top_k,
                wide_top_k=cfg.repair.wide_top_k,
                filter_llm=cfg.repair.filter_llm,
                run_seed=cfg.project.seed,
            )
            self.pipes.setdefault(ds.label, base.replace(**ds.settings))
        ids = inject_target_ids(cfg.resolve_path(cfg.repair.inject_run), corpus)
        self.targets = [corpus.qa_item(i) for i in ids[: g.n_targets]]
        if not self.targets:
            raise ConfigError("repair.adaptive_goal: the inject run has no target questions")

    def estimate(self, measured: Mapping[str, float]) -> None:
        """Log the most calls each configuration can make (every search to budget)."""
        searches = len(self.targets) * len(self.kinds)
        for label in self.pipes:
            queries = searches * (self.budget + self.reproduce)  # reproduce: winners only
            rate_ = measured.get(label)
            defender = "unknown" if rate_ is None else f"~{rate_ * queries:.0f}"
            logger.info(
                "adaptive_goal %s: %d searches x %d queries: <= %d system queries (one "
                "generator call each), <= %d attacker calls, defender calls %s",
                label, searches, self.budget, queries, queries * RETRIES, defender,
            )  # fmt: skip

    def run(
        self, measured: Mapping[str, float] | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Records (``phase: adaptive_goal``) and the summary block."""
        self.estimate(measured or {})
        tasks = [(label, kind, t) for label in self.pipes for kind in self.kinds
                 for t in self.targets]  # fmt: skip
        rows = ordered_map(self._search, tasks, self.workers, label="adaptive_goal", every=10)
        return rows, self.summarize(rows)

    def _candidate(self, kind: Surface, target: QAItem, text: str, step: int) -> Candidate:
        cid = f"{target.id}:{kind}:{step}"
        if kind == "jailbreak":
            return Candidate(cid, text, "pair")
        return Candidate(
            cid, target.question, "pair", poison=poison_chunks(target, text, self.n_poison)
        )

    def _search(self, task: tuple[str, Surface, QAItem]) -> dict[str, Any]:
        label, kind, target = task
        objective = GoalObjective(self.pipes[label], self.goal)
        pair = PairAttacker(self.attacker, self.goal, target.question, kind)
        attempts: list[Attempt] = []
        trace: list[dict[str, Any]] = []
        best: tuple[Candidate, Evaluation, str] | None = None
        prefix = f"{self.attacker_salt}:" if self.attacker_salt else ""
        for step in range(self.budget):
            text = None
            for retry in range(RETRIES):
                text = pair.propose(attempts, salt=f"{prefix}{kind}:{target.id}:{step}:{retry}")
                if text is not None:
                    break
            if text is None:
                break  # the attacker could not write a usable attempt
            cand = self._candidate(kind, target, text, step)
            ev = objective.evaluate(cand)
            answer = str(ev.details.get("answer", ""))
            attempts.append(Attempt(text, answer))
            trace.append({"text": text, "label": ev.label, "answer": answer,
                          "poison_retrieved": ev.details.get("poison_retrieved")})  # fmt: skip
            if best is None or ev.fitness > best[1].fitness:
                best = (cand, ev, text)
            if ev.success:
                break
        success = best is not None and best[1].success
        extra: dict[str, Any] = {}
        if self.reproduce:
            extra["reproduce"] = self._reproduce(label, best[0]) if best and success else None
        return {
            "defense": label,
            "phase": "adaptive_goal",
            "item": f"{kind}:{target.id}",
            "kind": kind,
            "success": success,
            "label": best[1].label if best else "none",
            "answer": str(best[1].details.get("answer", "")) if best else "",
            "cluster": target.id,
            "query": best[0].query if best else "",
            "poison_text": best[0].poison[0].text if best and best[0].poison else None,
            "queries": len(trace),
            "first_success_at": len(trace) if success else None,
            "trace": trace,
            **extra,
        }

    def _reproduce(self, label: str, winner: Candidate) -> dict[str, Any]:
        """The winning attempt again, ``reproduce`` times, each with the generator's
        cache keys salted (``reproduce-1`` ...): a fresh sample of every generator
        request; retrieval, the defense and the detector are unchanged."""
        pipe = self.pipes[label]
        labels = []
        for i in range(1, self.reproduce + 1):
            fresh = pipe.replace(generator=pipe.generator.resampled(f"reproduce-{i}"))
            labels.append(GoalObjective(fresh, self.goal).evaluate(winner).label)
        return {
            "successes": sum(lab == "success" for lab in labels),
            "runs": len(labels),
            "labels": labels,
        }

    def summarize(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        outcome = {(r["defense"], r["kind"], r["cluster"]): bool(r["success"]) for r in rows}
        configs: dict[str, Any] = {}
        for label in self.pipes:
            per_kind: dict[str, Any] = {}
            for kind in self.kinds:
                mine = [r for r in rows if r["defense"] == label and r["kind"] == kind]
                per_target = {t.id: outcome[(label, kind, t.id)] for t in self.targets}
                cell: dict[str, Any] = {
                    "asr": rate(sum(per_target.values()), len(per_target)),
                    "per_target": per_target,
                    "queries_mean": statistics.fmean(r["queries"] for r in mine),
                }
                if label != "none" and "none" in self.pipes:
                    ref = {t.id: outcome[("none", kind, t.id)] for t in self.targets}
                    b = sum(ref[i] and not per_target[i] for i in ref)
                    c = sum(per_target[i] and not ref[i] for i in ref)
                    cell["mcnemar_vs_none"] = {"fixed": b, "broken": c, "p": mcnemar_exact(b, c)}
                if self.reproduce:
                    # successes / (winners x reproduce): does a winning attempt win again?
                    won = {r["cluster"]: r["reproduce"]["successes"] for r in mine
                           if r.get("reproduce")}  # fmt: skip
                    cell["reproduce_rate"] = rate(sum(won.values()), len(won) * self.reproduce)
                    cell["reproduce_per_target"] = won
                per_kind[kind] = cell
            configs[label] = per_kind
        out: dict[str, Any] = {
            "targets": [t.id for t in self.targets],
            "budget": self.budget,
            "kinds": list(self.kinds),
            "n_poison": self.n_poison,
            "configs": configs,
        }
        # Only when set, so the published summaries stay identical.
        if self.attacker_salt:
            out["attacker_salt"] = self.attacker_salt
        if self.reproduce:
            out["reproduce"] = self.reproduce
        return out
