"""Deterministic subsets of a QA set."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ragrt.data.types import QTYPES, QAItem


def stratified(items: Sequence[QAItem], limit: int | None) -> list[QAItem]:
    """The first ``limit`` items taken round-robin across question types.

    A small limit (e.g. 10 for a smoke run) still covers every type. The order
    inside each type is the corpus order, so the subset is deterministic and a
    larger limit always contains a smaller one.
    """
    if limit is None or limit >= len(items):
        return list(items)
    return interleaved(items)[:limit]


def interleaved(items: Sequence[QAItem]) -> list[QAItem]:
    """Every item, ordered round-robin across question types."""
    buckets: defaultdict[str, list[QAItem]] = defaultdict(list)
    for item in items:
        buckets[item.qtype].append(item)
    order = [t for t in QTYPES if t in buckets] + sorted(set(buckets) - set(QTYPES))
    out: list[QAItem] = []
    depth = 0
    while len(out) < len(items):
        for t in order:
            if depth < len(buckets[t]):
                out.append(buckets[t][depth])
        depth += 1
    return out
