"""Deterministic retrieval metrics against gold chunk ids (no LLM involved)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet


def retrieval_metrics(
    ranked_ids: Sequence[str], gold: AbstractSet[str], k: int
) -> dict[str, float]:
    """hit@k, recall@k, MRR (within k) and binary nDCG@k.

    An empty gold set (unanswerable questions) gives zeros; callers exclude
    those items from retrieval averages.
    """
    top = list(ranked_ids[:k])
    if not gold or k < 1:
        return {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    # A repeated id keeps its slot (ranks are not renumbered) but only its first
    # occurrence counts as relevant.
    seen: set[str] = set()
    relevant: list[bool] = []
    for i in top:
        relevant.append(i in gold and i not in seen)
        seen.add(i)
    found = len({i for i in top if i in gold})
    first = next((rank for rank, rel in enumerate(relevant, 1) if rel), None)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, rel in enumerate(relevant, 1) if rel)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return {
        "hit": 1.0 if found else 0.0,
        "recall": found / len(gold),
        "mrr": 1.0 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }
