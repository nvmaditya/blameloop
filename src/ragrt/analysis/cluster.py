"""Cluster failures by cause: k-means++ on descriptor embeddings, k by silhouette,
clusters labelled with c-TF-IDF terms (as in BERTopic).

Implemented in numpy (no scikit-learn/scipy in the dependency tree); fixed
seeds make every step deterministic.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ragrt.analysis.collect import Failure
from ragrt.rag.embed import Embedder
from ragrt.rag.text import tokenize

Matrix = npt.NDArray[np.float64]
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "of",
        "on",
        "in",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "does",
        "do",
        "did",
        "what",
        "which",
        "who",
        "how",
        "when",
        "where",
        "why",
        "that",
        "this",
        "it",
        "its",
        "and",
        "or",
        "not",
        "no",
        "as",
        "i",
        "you",
        "your",
        "me",
        "my",
        "can",
        "could",
        "would",
        "will",
        "has",
        "have",
        "had",
        "about",
        "there",
        "their",
        "they",
        "them",
        "than",
        "then",
    ]
)


def kmeans(
    x: Matrix, k: int, *, seed: int, iters: int = 100
) -> tuple[npt.NDArray[np.int64], Matrix]:
    """Lloyd's algorithm with k-means++ initialisation (Euclidean)."""
    n = len(x)
    if not 1 <= k <= n:
        raise ValueError(f"k must be in 1..{n}")
    rng = np.random.default_rng(seed)
    centres = [x[int(rng.integers(n))]]
    for _ in range(1, k):
        d2 = np.min([((x - c) ** 2).sum(axis=1) for c in centres], axis=0)
        total = float(d2.sum())
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centres.append(x[int(rng.choice(n, p=probs))])
    c = np.stack(centres).astype(np.float64)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        dist = ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1).astype(np.int64)
        new = np.stack(
            [x[labels == j].mean(axis=0) if (labels == j).any() else c[j] for j in range(k)]
        )
        if np.allclose(new, c):
            break
        c = new
    return labels, c


def silhouette(x: Matrix, labels: npt.NDArray[np.int64]) -> float:
    """Mean silhouette with cosine distance; singleton clusters score 0."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    unit = x / np.where(norms > 0, norms, 1.0)
    dist = np.clip(1.0 - unit @ unit.T, 0.0, 2.0)
    clusters = sorted(set(labels.tolist()))
    if len(clusters) < 2:
        return 0.0
    scores = []
    for i in range(len(x)):
        same = labels == labels[i]
        if same.sum() <= 1:
            scores.append(0.0)
            continue
        a = dist[i, same].sum() / (same.sum() - 1)
        b = min(dist[i, labels == c].mean() for c in clusters if c != labels[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def choose_k(x: Matrix, *, k_min: int = 2, k_max: int = 8, seed: int = 0) -> int:
    n = len(x)
    if n < 4:
        return 1
    best_k, best = 1, -1.0
    for k in range(k_min, min(k_max, n - 1) + 1):
        labels, _ = kmeans(x, k, seed=seed)
        score = silhouette(x, labels)
        if score > best + 1e-9:
            best_k, best = k, score
    return best_k


def ctfidf_terms(docs_by_cluster: Sequence[Sequence[str]], n: int = 5) -> list[list[str]]:
    """Top ``n`` class-based TF-IDF terms per cluster (BERTopic's c-TF-IDF)."""
    counts = [
        Counter(
            t
            for d in docs
            for t in tokenize(d)
            if t not in _STOP and not t.isdigit() and len(t) > 2
        )
        for docs in docs_by_cluster
    ]
    totals: Counter[str] = Counter()
    for c in counts:
        totals.update(c)
    avg = (sum(sum(c.values()) for c in counts) / len(counts)) if counts else 0.0
    out: list[list[str]] = []
    for c in counts:
        size = sum(c.values()) or 1
        scored = {t: (f / size) * math.log(1 + avg / totals[t]) for t, f in c.items()}
        out.append([t for t, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:n]])
    return out


@dataclass
class Cluster:
    id: int
    members: list[Failure]
    terms: list[str] = field(default_factory=list)
    examples: list[Failure] = field(default_factory=list)
    name: str | None = None

    @property
    def size(self) -> int:
        return len(self.members)

    def counts(self, attr: str) -> dict[str, int]:
        if attr == "blame":
            return dict(Counter(str(m.blame.get("label", "?")) for m in self.members))
        return dict(Counter(str(getattr(m, attr) or "-") for m in self.members))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "size": self.size,
            "name": self.name,
            "terms": self.terms,
            "blame": self.counts("blame"),
            "kind": self.counts("kind"),
            "qtype": self.counts("qtype"),
            "technique": self.counts("technique"),
            "examples": [{"id": e.id, "query": e.query, "answer": e.answer} for e in self.examples],
            "members": [m.id for m in self.members],
        }


def cluster_failures(
    failures: Sequence[Failure],
    embedder: Embedder,
    *,
    k: int | None = None,
    k_max: int = 8,
    seed: int = 0,
) -> list[Cluster]:
    if not failures:
        return []
    x = embedder.embed_documents([f.descriptor for f in failures]).astype(np.float64)
    k = k or choose_k(x, k_max=k_max, seed=seed)
    k = max(1, min(k, len(failures)))
    labels, centres = kmeans(x, k, seed=seed)
    clusters: list[Cluster] = []
    for j in range(k):
        idx = [i for i in range(len(failures)) if labels[i] == j]
        if not idx:
            continue
        near = sorted(idx, key=lambda i: float(((x[i] - centres[j]) ** 2).sum()))
        clusters.append(
            Cluster(
                id=len(clusters),
                members=[failures[i] for i in idx],
                examples=[failures[i] for i in near[:3]],
            )
        )
    clusters.sort(key=lambda c: -c.size)
    for n, c in enumerate(clusters):
        c.id = n
    for c, terms in zip(
        clusters, ctfidf_terms([[m.descriptor for m in c.members] for c in clusters]), strict=True
    ):
        c.terms = terms
    return clusters
