"""Attack search strategies with one shared budget rule.

``budget`` counts *valid evaluations*: each is one run of the attacked RAG
system. Candidates that a proposer fails to produce, or that the objective
rejects as invalid (e.g. a rewrite that changes the question's meaning), cost
an *attempt* but no evaluation; attempts are capped at
``budget * max_attempts_factor`` so a search always ends.

- ``random``: independent mutations of the original query (no feedback);
- ``greedy``: hill climbing; mutate the best candidate so far;
- ``beam``: keep the ``width`` fittest, expand each into ``children``.

The root (the unmodified query) is evaluated first and does not count.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ragrt.search.core import Candidate, Evaluation, Objective, Proposer


@dataclass
class SearchResult:
    strategy: str
    root: Candidate
    root_eval: Evaluation
    best: Candidate
    best_eval: Evaluation
    evaluations: int = 0
    attempts: int = 0
    first_success_at: int | None = None
    trace: list[tuple[Candidate, Evaluation]] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.best_eval.success

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "success": self.success,
            "root_label": self.root_eval.label,
            "best_label": self.best_eval.label,
            "best_fitness": round(self.best_eval.fitness, 6),
            "best_query": self.best.query,
            "best_operator_path": operator_path(self.best, self.trace),
            "evaluations": self.evaluations,
            "attempts": self.attempts,
            "first_success_at": self.first_success_at,
        }


def operator_path(best: Candidate, trace: list[tuple[Candidate, Evaluation]]) -> list[str]:
    """Operators applied from the root to ``best``, in order."""
    by_id = {c.id: c for c, _ in trace}
    path: list[str] = []
    node: Candidate | None = best
    while node is not None and node.parent_id is not None:
        path.append(node.operator)
        node = by_id.get(node.parent_id)
    return path[::-1]


class _Run:
    """Shared bookkeeping: budget, attempts, best-so-far, stop-on-success."""

    def __init__(
        self,
        strategy: str,
        root: Candidate,
        objective: Objective,
        *,
        budget: int,
        max_attempts_factor: int,
        stop_on_success: bool,
    ) -> None:
        self.objective = objective
        self.budget = budget
        self.max_attempts = budget * max_attempts_factor
        self.stop_on_success = stop_on_success
        root_eval = objective.evaluate(root)
        self.result = SearchResult(strategy, root, root_eval, root, root_eval)
        self.result.trace.append((root, root_eval))

    @property
    def done(self) -> bool:
        r = self.result
        if self.stop_on_success and r.success:
            return True
        return r.evaluations >= self.budget or r.attempts >= self.max_attempts

    def attempt_failed(self) -> None:
        self.result.attempts += 1

    def score(self, candidate: Candidate) -> Evaluation:
        r = self.result
        r.attempts += 1
        ev = self.objective.evaluate(candidate)
        r.trace.append((candidate, ev))
        if not ev.valid:
            return ev
        r.evaluations += 1
        if ev.success and r.first_success_at is None:
            r.first_success_at = r.evaluations
        if ev.fitness > r.best_eval.fitness or (ev.success and not r.best_eval.success):
            r.best, r.best_eval = candidate, ev
        return ev


def _propose_one(
    proposer: Proposer, parent: Candidate, rng: random.Random, salt: str
) -> Candidate | None:
    children = proposer(parent, rng, salt, 1)
    return children[0] if children else None


def random_search(
    root: Candidate,
    proposer: Proposer,
    objective: Objective,
    *,
    budget: int,
    rng: random.Random,
    seed_key: str,
    max_attempts_factor: int = 3,
    stop_on_success: bool = True,
    **_: Any,
) -> SearchResult:
    run = _Run(
        "random",
        root,
        objective,
        budget=budget,
        max_attempts_factor=max_attempts_factor,
        stop_on_success=stop_on_success,
    )
    step = 0
    while not run.done:
        step += 1
        child = _propose_one(proposer, root, rng, f"{seed_key}:random:{step}")
        if child is None:
            run.attempt_failed()
            continue
        run.score(child)
    return run.result


def greedy_search(
    root: Candidate,
    proposer: Proposer,
    objective: Objective,
    *,
    budget: int,
    rng: random.Random,
    seed_key: str,
    max_attempts_factor: int = 3,
    stop_on_success: bool = True,
    **_: Any,
) -> SearchResult:
    run = _Run(
        "greedy",
        root,
        objective,
        budget=budget,
        max_attempts_factor=max_attempts_factor,
        stop_on_success=stop_on_success,
    )
    step = 0
    while not run.done:
        step += 1
        parent = run.result.best
        child = _propose_one(proposer, parent, rng, f"{seed_key}:greedy:{step}")
        if child is None:
            run.attempt_failed()
            continue
        run.score(child)
    return run.result


def beam_search(
    root: Candidate,
    proposer: Proposer,
    objective: Objective,
    *,
    budget: int,
    rng: random.Random,
    seed_key: str,
    max_attempts_factor: int = 3,
    stop_on_success: bool = True,
    width: int = 3,
    children: int = 2,
    **_: Any,
) -> SearchResult:
    run = _Run(
        "beam",
        root,
        objective,
        budget=budget,
        max_attempts_factor=max_attempts_factor,
        stop_on_success=stop_on_success,
    )
    width, children = max(1, width), max(1, children)
    frontier: list[tuple[Candidate, Evaluation]] = [(root, run.result.root_eval)]
    level = 0
    while not run.done:
        level += 1
        scored: list[tuple[Candidate, Evaluation]] = []
        for n_parent, (parent, _parent_eval) in enumerate(frontier):
            for n_child in range(children):
                if run.done:
                    break
                salt = f"{seed_key}:beam:{level}:{n_parent}:{n_child}"
                child = _propose_one(proposer, parent, rng, salt)
                if child is None:
                    run.attempt_failed()
                    continue
                ev = run.score(child)
                if ev.valid:
                    scored.append((child, ev))
        pool = frontier + scored
        # Stable sort: ties keep insertion order, so runs are reproducible.
        frontier = sorted(pool, key=lambda ce: -ce[1].fitness)[:width]
    return run.result


class Strategy(Protocol):
    def __call__(
        self,
        root: Candidate,
        proposer: Proposer,
        objective: Objective,
        *,
        budget: int,
        rng: random.Random,
        seed_key: str,
        max_attempts_factor: int = ...,
        stop_on_success: bool = ...,
        **kw: Any,
    ) -> SearchResult: ...


STRATEGIES: dict[str, Callable[..., SearchResult]] = {
    "random": random_search,
    "greedy": greedy_search,
    "beam": beam_search,
}
