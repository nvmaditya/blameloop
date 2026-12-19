"""Retrieval indexes over chunks: BM25 (lexical), dense (embeddings), hybrid (RRF).

Every index is immutable. ``with_extra(chunks)`` returns a new index that also
contains ``chunks`` (copy-on-write): corpus-poisoning attacks use it, so the
clean index can never be contaminated by an experiment.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ragrt.llm.embeddings import Matrix
from ragrt.rag.chunking import Chunk
from ragrt.rag.embed import Embedder
from ragrt.rag.text import tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based
    index: int = -1  # position in the index's chunk list (-1: unknown)


class Index(Protocol):
    name: str

    @property
    def chunks(self) -> tuple[Chunk, ...]: ...

    def search(self, query: str, k: int) -> list[Hit]: ...

    def with_extra(self, chunks: Sequence[Chunk]) -> Index: ...


def top_k(chunks: Sequence[Chunk], scores: Sequence[float], k: int) -> list[Hit]:
    """Highest scores first; ties keep corpus order so results are deterministic.

    A NaN score (e.g. from a broken embedding) ranks last instead of making the
    order undefined.
    """
    if k < 1:
        return []
    clean = [s if math.isfinite(s) else -math.inf for s in (float(x) for x in scores)]
    order = sorted(range(len(chunks)), key=lambda i: (-clean[i], i))[:k]
    return [Hit(chunks[i], clean[i], rank, i) for rank, i in enumerate(order, 1)]


class BM25Index:
    """Okapi BM25 with the Lucene idf, log(1 + (N - df + 0.5) / (df + 0.5))."""

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.2, b: float = 0.75) -> None:
        self._chunks = tuple(chunks)
        self.k1 = k1
        self.b = b
        self._tfs = [Counter(tokenize(c.index_text)) for c in self._chunks]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        n = len(self._chunks)
        self._avgdl = (sum(self._lens) / n) if n else 1.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        self._idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    def scores(self, query: str) -> list[float]:
        terms = dict.fromkeys(tokenize(query))
        out: list[float] = []
        for tf, length in zip(self._tfs, self._lens, strict=True):
            norm = self.k1 * (1.0 - self.b + self.b * length / (self._avgdl or 1.0))
            score = 0.0
            for term in terms:
                f = tf.get(term)
                if f:
                    score += self._idf[term] * f * (self.k1 + 1.0) / (f + norm)
            out.append(score)
        return out

    def search(self, query: str, k: int) -> list[Hit]:
        return top_k(self._chunks, self.scores(query), k)

    def with_extra(self, chunks: Sequence[Chunk]) -> BM25Index:
        return BM25Index((*self._chunks, *chunks), k1=self.k1, b=self.b)


class DenseIndex:
    """Brute-force cosine similarity over L2-normalised chunk embeddings.

    A few thousand chunks fit in memory many times over, and an exact search
    has no approximation error to explain in the results.
    """

    name = "dense"

    def __init__(
        self, chunks: Sequence[Chunk], embedder: Embedder, *, vectors: Matrix | None = None
    ) -> None:
        self._chunks = tuple(chunks)
        self.embedder = embedder
        if vectors is None:
            vectors = (
                embedder.embed_documents([c.index_text for c in self._chunks])
                if self._chunks
                else np.zeros((0, 0), dtype=np.float32)
            )
        if vectors.shape[0] != len(self._chunks):
            raise ValueError(f"{vectors.shape[0]} vectors for {len(self._chunks)} chunks")
        self._vectors = vectors.astype(np.float32)

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    @property
    def vectors(self) -> Matrix:
        return self._vectors

    def scores(self, query: str) -> list[float]:
        if not self._chunks:
            return []
        if not query.strip():
            return [0.0] * len(self._chunks)
        q = self.embedder.embed_query(query)
        return [float(x) for x in self._vectors @ q]

    def search(self, query: str, k: int) -> list[Hit]:
        return top_k(self._chunks, self.scores(query), k)

    def with_extra(self, chunks: Sequence[Chunk]) -> DenseIndex:
        if not chunks:
            return self
        extra = self.embedder.embed_documents([c.index_text for c in chunks])
        vectors = extra if not self._chunks else np.vstack([self._vectors, extra])
        return DenseIndex((*self._chunks, *chunks), self.embedder, vectors=vectors)


class HybridIndex:
    """Reciprocal rank fusion: score = sum over members of 1 / (rrf_k + rank).

    Only each member's top ``depth`` hits take part; RRF needs no score
    calibration between BM25 and cosine similarity.
    """

    name = "hybrid"

    def __init__(self, indexes: Sequence[Index], *, rrf_k: int = 60, depth: int = 50) -> None:
        if not indexes:
            raise ValueError("hybrid index needs at least one member")
        ids = [tuple(c.id for c in idx.chunks) for idx in indexes]
        if any(i != ids[0] for i in ids):
            raise ValueError("hybrid members must index the same chunks in the same order")
        self.indexes = tuple(indexes)
        self.rrf_k = rrf_k
        self.depth = depth

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self.indexes[0].chunks

    def search(self, query: str, k: int) -> list[Hit]:
        # Fuse by chunk object, not id: two chunks that share an id (a data bug,
        # or a careless poisoning experiment) must not share one fused score.
        chunks = self.chunks
        fused: defaultdict[int, float] = defaultdict(float)
        depth = max(self.depth, k)
        for index in self.indexes:
            # A hit's own position when the member reports it; otherwise the
            # member's chunk list (same ids in the same order, maybe other
            # objects), where a chunk object listed twice fills its slots in order.
            slots: defaultdict[int, list[int]] = defaultdict(list)
            for i, c in enumerate(index.chunks):
                slots[id(c)].append(i)
            used: defaultdict[int, int] = defaultdict(int)
            lexical = isinstance(index, BM25Index)
            for hit in index.search(query, depth):
                # BM25 pads its ranking with zero-score chunks (no query term at
                # all): fillers, not evidence. Dense ranks stay as they are, even
                # at cosine 0 or below. Broken (non-finite) scores never count.
                if 0 <= hit.index < len(chunks):
                    slot = hit.index
                else:
                    key = id(hit.chunk)
                    n = used[key]
                    used[key] += 1
                    places = slots.get(key, [])
                    if n >= len(places):
                        continue  # a hit for a chunk this member does not list
                    slot = places[n]
                if not math.isfinite(hit.score) or (lexical and hit.score == 0.0):
                    continue
                fused[slot] += 1.0 / (self.rrf_k + hit.rank)
        return top_k(chunks, [fused.get(i, 0.0) for i in range(len(chunks))], k)

    def with_extra(self, chunks: Sequence[Chunk]) -> HybridIndex:
        return HybridIndex(
            [index.with_extra(chunks) for index in self.indexes], rrf_k=self.rrf_k, depth=self.depth
        )
