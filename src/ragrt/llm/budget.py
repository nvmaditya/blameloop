"""Call/token accounting with a hard cap.

Only REAL provider calls count against ``max_calls``; cache hits are free.
A call is reserved *before* it is sent, so the cap holds even if the call then
fails. One logical call may make up to ``1 + max_retries`` HTTP attempts on
transient errors (429/5xx); those retries are not counted separately.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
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


class CallBudget:
    def __init__(
        self,
        max_calls: int | None,
        max_total_tokens: int | None = None,
        role_caps: Mapping[str, int] | None = None,
    ) -> None:
        self.max_calls = max_calls
        self.max_total_tokens = max_total_tokens
        self.role_caps = dict(role_caps or {})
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
    def remaining_calls(self) -> int | None:
        return None if self.max_calls is None else max(0, self.max_calls - self.calls)

    def reserve(self, role: str) -> None:
        """Claim one call for ``role`` or raise BudgetExceededError."""
        with self._lock:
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

    def record_usage(self, role: str, usage: Usage) -> None:
        with self._lock:
            r = self._role(role)
            r.prompt_tokens += usage.prompt_tokens
            r.completion_tokens += usage.completion_tokens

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
            "max_calls": self.max_calls,
            "max_total_tokens": self.max_total_tokens,
            "roles": roles,
        }
