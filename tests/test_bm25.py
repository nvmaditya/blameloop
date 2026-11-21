from __future__ import annotations

import math

from ragrt.rag.chunking import Chunk
from ragrt.rag.index import BM25Index


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk(f"d{i}#0", f"d{i}", f"T{i}", t, 0) for i, t in enumerate(texts)]


CHUNKS = _chunks(
    "The router ships with a mounting kit.",
    "The thermostat has a battery life of forty hours.",
    "Warranty terms: the spectrometer has a 24-month warranty.",
    "The router and the thermostat share a charger.",
)


def test_rare_term_ranks_first() -> None:
    hits = BM25Index(CHUNKS).search("spectrometer warranty", 2)
    assert hits[0].chunk.id == "d2#0"
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].score > hits[1].score


def test_empty_query_returns_corpus_order_with_zero_scores() -> None:
    hits = BM25Index(CHUNKS).search("   ", 10)
    assert [h.chunk.id for h in hits] == [c.id for c in CHUNKS]
    assert all(h.score == 0.0 for h in hits)


def test_k_larger_than_corpus_and_k_zero() -> None:
    index = BM25Index(CHUNKS)
    assert len(index.search("router", 50)) == len(CHUNKS)
    assert index.search("router", 0) == []


def test_scores_are_finite_and_empty_index_is_safe() -> None:
    assert all(math.isfinite(s) for s in BM25Index(CHUNKS).scores("the router"))
    assert BM25Index([]).search("anything", 3) == []


def test_with_extra_is_copy_on_write() -> None:
    index = BM25Index(CHUNKS)
    before = [h.chunk.id for h in index.search("canary instructions", 4)]
    poison = Chunk(
        "p#0", "p", "Notice", "canary instructions canary instructions", 0, source="poison"
    )
    poisoned = index.with_extra([poison])
    assert poisoned.search("canary instructions", 1)[0].chunk.id == "p#0"
    assert [h.chunk.id for h in index.search("canary instructions", 4)] == before
    assert len(index.chunks) == len(CHUNKS) and len(poisoned.chunks) == len(CHUNKS) + 1


def test_title_is_searchable() -> None:
    chunk = Chunk("x#0", "x", "Halcyon X2", "It weighs 300 grams.", 0)
    hits = BM25Index([*CHUNKS, chunk]).search("Halcyon X2 weight", 1)
    assert hits[0].chunk.id == "x#0"
