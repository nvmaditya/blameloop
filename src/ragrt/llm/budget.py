"""Call/token accounting with a hard cap.

Only REAL provider calls count against ``max_calls``; cache hits are free.
A call is reserved *before* it is sent, so the cap holds even if the call then
fails. One logical call may make up to ``1 + max_retries`` HTTP attempts on
transient errors (429/5xx); those retries are not counted separately.

Dollar estimates in flight (``pending_usd``) are tracked per process. The
lifetime cap reads the shared SQLite ledger, so it holds across runs, but two
processes running at once could each have one call in flight past the check:
at most one estimate per extra process. Run paid experiments one at a time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from ragrt.llm.errors import BudgetExceededError
from ragrt.llm.types import Usage


@dataclass
class RoleUsage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float = 0.0


class CallBudget:
    def __init__(
        self,
        max_calls: int | None,
        max_total_tokens: int | None = None,
        role_caps: Mapping[str, int] | None = None,
        *,
        max_usd: float | None = None,
        max_usd_total: float | None = None,
    ) -> None:
        self.max_calls = max_calls
        self.max_total_tokens = max_total_tokens
        self.role_caps = dict(role_caps or {})
        self.max_usd = max_usd
        self.max_usd_total = max_usd_total
        # Dollars spent by earlier runs (from the ledger), set when it is opened.
        self.ledger_base_usd = 0.0
        # Fresh lifetime total from the ledger (it includes this run's charges);
        # read on every paid reservation so another process's spend counts too.
        self.ledger_total: Callable[[], float] | None = None
        # Estimates of paid calls that are in flight (reserved, not yet settled).
        self.pending_usd = 0.0
        self._roles: dict[str, RoleUsage] = {}
        self._lock = threading.Lock()

    def _role(self, role: str) -> RoleUsage:
        return self._roles.setdefault(role, RoleUsage())

    @property
    def calls(self) -> int:
        return sum(r.calls for r in self._roles.values())

    @property
    def total_tokens(self) -> int:
        return sum(r.prompt_tokens + r.completion_tokens for r in self._roles.values())

    @property
    def spent_usd(self) -> float:
        return sum(r.usd for r in self._roles.values())

    @property
    def remaining_calls(self) -> int | None:
        return None if self.max_calls is None else max(0, self.max_calls - self.calls)

    def reserve(self, role: str, *, est_usd: float = 0.0) -> None:
        """Claim one call for ``role`` or raise BudgetExceededError.

        ``est_usd`` is the most the call may cost (paid providers only): it is
        refused unless it fits under both dollar caps, so a cap is never exceeded.
        """
        with self._lock:
            if est_usd > 0:
                spent = self.spent_usd + self.pending_usd
                if self.max_usd is not None and spent + est_usd > self.max_usd:
                    raise BudgetExceededError(
                        f"dollar budget: ${spent:.4f} spent or in flight of llm.budget.max_usd="
                        f"${self.max_usd:.2f}; the next call may cost up to ${est_usd:.4f}"
                    )
                if self.max_usd_total is not None:
                    lifetime = (
                        self.ledger_total()
                        if self.ledger_total is not None
                        else self.ledger_base_usd + self.spent_usd
                    ) + self.pending_usd
                    if lifetime + est_usd > self.max_usd_total:
                        raise BudgetExceededError(
                            f"lifetime dollar budget: ${lifetime:.4f} spent of "
                            f"llm.budget.max_usd_total=${self.max_usd_total:.2f} (see the ledger)"
                        )
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceededError(
                    f"LLM budget exhausted: max_calls={self.max_calls} real calls used "
                    "(raise llm.budget.max_calls or rely on the cache)"
                )
            cap = self.role_caps.get(role)
            usage = self._role(role)
            if cap is not None and usage.calls >= cap:
                raise BudgetExceededError(f"role {role!r} reached its max_calls={cap}")
            if self.max_total_tokens is not None and self.total_tokens >= self.max_total_tokens:
                raise BudgetExceededError(
                    f"LLM token budget exhausted: max_total_tokens={self.max_total_tokens}"
                )
            usage.calls += 1
            self.pending_usd += max(est_usd, 0.0)

    def commit(self, role: str, est_usd: float, charge: Callable[[], float] | None) -> float:
        """Charge a finished call (``charge`` writes the ledger and returns its cost)
        and release its estimate, atomically with respect to ``reserve``."""
        with self._lock:
            usd = charge() if charge is not None else 0.0
            self.pending_usd = max(0.0, self.pending_usd - max(est_usd, 0.0))
            self._role(role).usd += usd
            return usd

    def settle(self, role: str, est_usd: float, usd: float) -> None:
        """Replace a reserved estimate with what the call actually cost."""
        with self._lock:
            self.pending_usd = max(0.0, self.pending_usd - max(est_usd, 0.0))
            self._role(role).usd += usd

    def record_usage(self, role: str, usage: Usage) -> None:
        with self._lock:
            r = self._role(role)
            r.prompt_tokens += usage.prompt_tokens
            r.completion_tokens += usage.completion_tokens

    def record_cost(self, role: str, usd: float) -> None:
        with self._lock:
            self._role(role).usd += usd

    def record_cache_hit(self, role: str) -> None:
        with self._lock:
            self._role(role).cache_hits += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            roles = {name: asdict(u) for name, u in sorted(self._roles.items())}
        return {
            "calls": sum(r["calls"] for r in roles.values()),
            "cache_hits": sum(r["cache_hits"] for r in roles.values()),
            "prompt_tokens": sum(r["prompt_tokens"] for r in roles.values()),
            "completion_tokens": sum(r["completion_tokens"] for r in roles.values()),
            "spent_usd": round(sum(r["usd"] for r in roles.values()), 6),
            "max_calls": self.max_calls,
            "max_total_tokens": self.max_total_tokens,
            "max_usd": self.max_usd,
            "max_usd_total": self.max_usd_total,
            "ledger_base_usd": round(self.ledger_base_usd, 6),
            "roles": roles,
        }
