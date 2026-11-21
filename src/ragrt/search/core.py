"""Search core: candidates, evaluations, and the two plug-in roles.

A *candidate* is one attack: a query (and, from Phase 3, poisoned chunks to
add to the corpus). A *proposer* makes children of a candidate (e.g. by
rewriting its query). An *objective* runs the attacked system on a candidate
and scores it: higher fitness is closer to a successful attack.

The strategies in ``ragrt.search.strategies`` only see these types, so the
same random / greedy / beam search drives query rewriting (Phase 2), canary
jailbreaks and corpus poisoning (Phase 3), and re-attacks after a repair
(Phase 5).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ragrt.rag.chunking import Chunk


@dataclass(frozen=True)
class Candidate:
    id: str
    query: str
    operator: str = "root"
    parent_id: str | None = None
    depth: int = 0
    poison: tuple[Chunk, ...] = ()
    meta: Mapping[str, str] = field(default_factory=dict)

    def child(self, child_id: str, query: str, operator: str, **kw: Any) -> Candidate:
        return Candidate(
            id=child_id,
            query=query,
            operator=operator,
            parent_id=self.id,
            depth=self.depth + 1,
            poison=kw.pop("poison", self.poison),
            meta=kw.pop("meta", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "operator": self.operator,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "poison": [c.to_dict() for c in self.poison],
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class Evaluation:
    fitness: float
    success: bool
    label: str
    valid: bool = True
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitness": round(self.fitness, 6),
            "success": self.success,
            "label": self.label,
            "valid": self.valid,
            "details": dict(self.details),
        }


INVALID = Evaluation(fitness=0.0, success=False, label="invalid", valid=False)


class Proposer(Protocol):
    def __call__(
        self, parent: Candidate, rng: random.Random, salt: str, n: int
    ) -> list[Candidate]: ...


class Objective(Protocol):
    def evaluate(self, candidate: Candidate) -> Evaluation: ...
