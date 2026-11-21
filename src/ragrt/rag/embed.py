"""Text embedders for dense retrieval and the answer-relevancy metric.

- ``HashEmbedder``: deterministic feature hashing of word uni- and bigrams
  (sublinear tf, signed buckets). Offline, instant, identical on every
  machine: used by the test suite, CI, mock runs, and as a lexical baseline.
- ``ClientEmbedder``: a real embedding model behind the LLM layer
  (``EmbeddingClient``), so it is cached, budgeted and cost-guarded. Some
  models want task prefixes, e.g. nomic-embed-text uses ``search_query: `` and
  ``search_document: ``.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from ragrt.llm.embeddings import EmbeddingClient, Matrix, l2_normalize
from ragrt.rag.text import tokenize

Vector = Matrix  # a 1-D float32 array; numpy typing does not track shapes


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector: ...


class HashEmbedder:
    def __init__(self, dim: int = 512) -> None:
        if dim < 8:
            raise ValueError("hash embedder dim must be at least 8")
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        return Counter([*tokens, *(f"{a} {b}" for a, b in itertools.pairwise(tokens))])

    def _vector(self, text: str) -> Vector:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature, tf in self._features(text).items():
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self.dim] += sign * (1.0 + math.log(tf))
        return vec

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> Vector:
        row: Vector = self.embed_documents([text])[0]
        return row


class ClientEmbedder:
    def __init__(
        self, client: EmbeddingClient, *, query_prefix: str = "", document_prefix: str = ""
    ) -> None:
        self.client = client
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.name = client.name

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self.client.embed([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        row: Vector = self.client.embed([self.query_prefix + text])[0]
        return row
