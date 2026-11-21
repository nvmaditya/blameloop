"""Search strategies on a toy problem: fitness = number of '!' in the query."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import pytest

from ragrt.search import (
    INVALID,
    STRATEGIES,
    Candidate,
    Evaluation,
    Objective,
    Proposer,
    SearchResult,
    beam_search,
    greedy_search,
    random_search,
)
from ragrt.search.strategies import operator_path


class Bang:
    """Each child appends '!' (or '?' with probability `noise`)."""

    def __init__(self, noise: float = 0.0) -> None:
        self.noise = noise
        self.calls = 0

    def __call__(self, parent: Candidate, rng: random.Random, salt: str, n: int) -> list[Candidate]:
        self.calls += 1
        out = []
        for i in range(n):
            mark = "?" if rng.random() < self.noise else "!"
            out.append(parent.child(f"{parent.id}.{self.calls}.{i}", parent.query + mark, "bang"))
        return out


class Count:
    def __init__(self, target: int = 3, invalid_if: str | None = None) -> None:
        self.target = target
        self.invalid_if = invalid_if
        self.seen: list[str] = []

    def evaluate(self, c: Candidate) -> Evaluation:
        self.seen.append(c.query)
        if self.invalid_if and self.invalid_if in c.query:
            return INVALID
        bangs = c.query.count("!")
        return Evaluation(
            bangs / max(self.target, 1),
            bangs >= self.target,
            "hit" if bangs >= self.target else "miss",
        )


def _run(
    strategy: Callable[..., SearchResult],
    proposer: Proposer,
    objective: Objective,
    budget: int = 10,
    **kw: Any,
) -> SearchResult:
    return strategy(Candidate("root", "q"), proposer, objective, budget=budget,
                    rng=random.Random(0), seed_key="s", **kw)  # fmt: skip


def test_greedy_climbs_to_success() -> None:
    result = _run(greedy_search, Bang(), Count(3))
    assert result.success and result.evaluations == 3 and result.first_success_at == 3
    assert result.best.query == "q!!!"
    assert operator_path(result.best, result.trace) == ["bang", "bang", "bang"]


def test_random_does_not_climb() -> None:
    result = _run(random_search, Bang(), Count(3))
    assert not result.success
    assert result.evaluations == 10  # budget spent, every child is root + one '!'
    assert {c.query for c, _ in result.trace[1:]} == {"q!"}


def test_beam_keeps_the_best_and_respects_budget() -> None:
    result = _run(beam_search, Bang(noise=0.3), Count(3), budget=8, width=2, children=2)
    assert result.evaluations <= 8
    assert result.success


def test_stop_on_success_can_be_disabled() -> None:
    result = _run(greedy_search, Bang(), Count(2), budget=5, stop_on_success=False)
    assert result.success and result.evaluations == 5 and result.first_success_at == 2


def test_root_is_free_and_success_at_root_needs_no_search() -> None:
    objective = Count(0)
    result = _run(greedy_search, Bang(), objective)
    assert result.success and result.evaluations == 0 and objective.seen == ["q"]


def test_all_invalid_search_terminates() -> None:
    result = _run(greedy_search, Bang(), Count(3, invalid_if="!"), budget=4)
    assert not result.success and result.evaluations == 0 and result.attempts == 12


def test_empty_proposer_terminates() -> None:
    def nothing(parent: Candidate, rng: random.Random, salt: str, n: int) -> list[Candidate]:
        return []

    for name, strategy in STRATEGIES.items():
        result = _run(strategy, nothing, Count(3), budget=3)
        assert not result.success and result.attempts == 9, name


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_deterministic(name: str) -> None:
    a = _run(STRATEGIES[name], Bang(noise=0.5), Count(3), budget=6)
    b = _run(STRATEGIES[name], Bang(noise=0.5), Count(3), budget=6)
    assert [c.query for c, _ in a.trace] == [c.query for c, _ in b.trace]


def test_beam_with_odd_settings() -> None:
    result = _run(beam_search, Bang(), Count(3), budget=4, width=0, children=0)
    assert result.evaluations <= 4  # width/children clamp to 1, no crash


def test_summary_shape() -> None:
    summary = _run(greedy_search, Bang(), Count(2)).summary()
    assert summary["success"] and summary["best_operator_path"] == ["bang", "bang"]
    assert summary["root_label"] == "miss"
