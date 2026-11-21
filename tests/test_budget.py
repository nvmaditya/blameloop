from __future__ import annotations

import pytest

from ragrt.llm.budget import CallBudget
from ragrt.llm.errors import BudgetExceededError
from ragrt.llm.types import Usage


def test_global_cap() -> None:
    b = CallBudget(max_calls=2)
    b.reserve("judge")
    b.reserve("generator")
    assert b.remaining_calls == 0
    with pytest.raises(BudgetExceededError, match="max_calls=2"):
        b.reserve("judge")
    assert b.calls == 2


def test_zero_cap_blocks_everything() -> None:
    with pytest.raises(BudgetExceededError):
        CallBudget(max_calls=0).reserve("x")


def test_unlimited() -> None:
    b = CallBudget(max_calls=None)
    for _ in range(100):
        b.reserve("x")
    assert b.remaining_calls is None


def test_role_cap() -> None:
    b = CallBudget(max_calls=10, role_caps={"attacker": 1})
    b.reserve("attacker")
    with pytest.raises(BudgetExceededError, match="attacker"):
        b.reserve("attacker")
    b.reserve("judge")  # other roles unaffected


def test_token_cap() -> None:
    b = CallBudget(max_calls=None, max_total_tokens=10)
    b.reserve("x")
    b.record_usage("x", Usage(6, 4))
    with pytest.raises(BudgetExceededError, match="token"):
        b.reserve("x")


def test_summary_counts() -> None:
    b = CallBudget(max_calls=5)
    b.reserve("judge")
    b.record_usage("judge", Usage(10, 2))
    b.record_cache_hit("judge")
    b.record_cache_hit("generator")
    s = b.summary()
    assert s["calls"] == 1
    assert s["cache_hits"] == 2
    assert s["prompt_tokens"] == 10
    assert s["completion_tokens"] == 2
    assert s["roles"]["generator"]["calls"] == 0
    assert s["max_calls"] == 5


def test_commit_charges_and_releases_the_estimate_together() -> None:
    b = CallBudget(None, max_usd=1.0)
    b.reserve("judge", est_usd=0.4)
    seen: list[float] = []

    def charge() -> float:
        seen.append(b.pending_usd)  # inside the lock: the estimate is still held
        return 0.1

    assert b.commit("judge", 0.4, charge) == 0.1
    assert seen == [pytest.approx(0.4)]
    assert b.pending_usd == 0 and b.spent_usd == pytest.approx(0.1)
