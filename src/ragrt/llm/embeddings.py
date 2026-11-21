"""Embedding calls with the same guarantees as chat calls: cache, budget, cost guard.

    client = hub.embedding_client("ollama", "nomic-embed-text")
    vectors = client.embed(["first text", "second text"])   # (2, dim) float32

Each text is cached on its own (key = provider, model, text), so re-embedding a
corpus after adding one document embeds only that document. Cache misses are
sent in batches; each batch is one real call against the budget (role
``embed``). Vectors are L2-normalised so a dot product is cosine similarity.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ragrt.config import CacheMode
from ragrt.llm.budget import CallBudget
from ragrt.llm.cache import BUSY_TIMEOUT_S
from ragrt.llm.errors import (
    CacheError,
    CacheMissError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from ragrt.llm.pricing import CostMeter
from ragrt.llm.providers.base import Provider
from ragrt.llm.types import Usage

logger = logging.getLogger(__name__)

EMBED_CACHE_SCHEMA_VERSION = 1
EMBED_ROLE = "embed"
Matrix = npt.NDArray[np.float32]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    key        TEXT PRIMARY KEY,
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    vector     BLOB NOT NULL,
    created_at TEXT NOT NULL
)
"""


def embedding_key(provider: str, model: str, text: str) -> str:
    identity = {"v": EMBED_CACHE_SCHEMA_VERSION, "provider": provider, "model": model, "text": text}
    blob = json.dumps(identity, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


def l2_normalize(matrix: npt.NDArray[np.floating[Any]]) -> Matrix:
    """Row-wise unit length; all-zero rows stay zero (never NaN).

    Computed in float64 so huge components cannot overflow to an all-zero row.
    """
    wide = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(wide, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (wide / safe).astype(np.float32)


class EmbeddingCache:
    """key -> float32 vector, in one SQLite file (thread-safe)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_S, check_same_thread=False)
            with self._lock:
                self._conn.execute(_SCHEMA)
                self._conn.commit()
        except (OSError, sqlite3.Error) as exc:
            raise CacheError(f"cannot open embedding cache at {path}: {exc}") from exc

    def get_many(self, keys: Sequence[str]) -> dict[str, npt.NDArray[np.float32]]:
        out: dict[str, npt.NDArray[np.float32]] = {}
        try:
            with self._lock:
                for start in range(0, len(keys), 500):  # SQLite parameter limit
                    batch = list(keys[start : start + 500])
                    marks = ",".join("?" * len(batch))
                    rows = self._conn.execute(
                        f"SELECT key, dim, vector FROM embeddings WHERE key IN ({marks})", batch
                    ).fetchall()
                    for key, dim, blob in rows:
                        vec = np.frombuffer(blob, dtype=np.float32)
                        if vec.shape == (dim,):
                            out[str(key)] = vec.copy()
        except sqlite3.Error as exc:
            raise CacheError(f"cannot read embedding cache {self.path}: {exc}") from exc
        return out

    def put_many(
        self, items: Mapping[str, npt.NDArray[np.float32]], provider: str, model: str
    ) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        rows = [
            (k, provider, model, int(v.shape[0]), v.astype(np.float32).tobytes(), now)
            for k, v in items.items()
        ]
        try:
            with self._lock:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?, ?)", rows
                )
                self._conn.commit()
        except sqlite3.Error as exc:
            raise CacheError(f"cannot write embedding cache {self.path}: {exc}") from exc

    def dims(self, provider: str, model: str) -> set[int]:
        """Vector lengths already stored for this provider/model (normally one)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT dim FROM embeddings WHERE provider = ? AND model = ?",
                (provider, model),
            ).fetchall()
        return {int(r[0]) for r in rows}

    def __len__(self) -> int:
        with self._lock:
            (count,) = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(count)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class EmbeddingClient:
    """Embeds texts with one provider/model through the cache and the budget."""

    def __init__(
        self,
        *,
        provider: Provider,
        model: str,
        cache: EmbeddingCache | None,
        cache_mode: CacheMode,
        budget: CallBudget,
        batch_size: int = 32,
        meter: CostMeter | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.provider = provider
        self.model = model
        self.cache = cache
        self.cache_mode = cache_mode
        self.budget = budget
        self.batch_size = batch_size
        self.meter = meter  # paid embedding models only
        # The model's vector length: from the cache if it has seen this model,
        # else from the first batch. A different length afterwards is refused
        # before anything is written, so the cache never mixes lengths.
        self.dim: int | None = None
        if cache is not None:
            known = cache.dims(provider.name, model)
            if len(known) > 1:
                raise ProviderResponseError(
                    f"{provider.name}/{model}: the embedding cache holds vectors of lengths "
                    f"{sorted(known)}; clear it for this model"
                )
            self.dim = next(iter(known), None)

    @property
    def name(self) -> str:
        return f"{self.provider.name}/{self.model}"

    def embed(self, texts: Sequence[str]) -> Matrix:
        if isinstance(texts, str):
            raise TypeError("embed() takes a sequence of texts, not one string")
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        keys = [embedding_key(self.provider.name, self.model, t) for t in texts]
        found: dict[str, npt.NDArray[np.float32]] = {}
        mode = self.cache_mode
        if self.cache is not None and mode in ("readwrite", "replay"):
            found = self.cache.get_many(sorted(set(keys)))
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in found:
                missing.setdefault(key, text)
        hits = len(keys) - sum(1 for k in keys if k in missing)
        for _ in range(hits):
            self.budget.record_cache_hit(EMBED_ROLE)
        if missing and mode == "replay":
            raise CacheMissError(
                f"replay mode: {len(missing)} text(s) not in the embedding cache for "
                f"{self.name}; run once with llm.cache.mode=readwrite"
            )
        pending = list(missing.items())
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            found.update(self._embed_batch(batch))
        dims = {found[k].shape[0] for k in keys}
        if len(dims) != 1:
            raise ProviderResponseError(
                f"{self.name}: cached and new vectors have different lengths {sorted(dims)}; "
                "clear the embedding cache for this model"
            )
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def _embed_batch(self, batch: list[tuple[str, str]]) -> dict[str, npt.NDArray[np.float32]]:
        texts = [text for _, text in batch]
        est = self.meter.estimate(sum(len(t) for t in texts), 0) if self.meter else 0.0
        self.budget.reserve(EMBED_ROLE, est_usd=est)
        try:
            result = self.provider.embed(self.model, texts)
        except (ProviderUnavailableError, ProviderResponseError) as exc:
            charged = 0.0
            if self.meter is not None and est and exc.maybe_billed:
                charged = self.meter.charge_unknown(EMBED_ROLE, self.model, est)
            self.budget.settle(EMBED_ROLE, est, charged)
            raise
        except Exception:
            self.budget.settle(EMBED_ROLE, est, 0.0)
            raise
        usage = Usage(result.prompt_tokens, 0)
        self.budget.record_usage(EMBED_ROLE, usage)
        meter = self.meter
        self.budget.commit(
            EMBED_ROLE,
            est,
            (lambda: meter.charge(EMBED_ROLE, self.model, usage)) if meter is not None else None,
        )
        if len(result.vectors) != len(batch):
            raise ProviderResponseError(
                f"{self.name}: asked for {len(batch)} vectors, got {len(result.vectors)}"
            )
        raw = np.asarray(result.vectors, dtype=np.float64)
        if raw.ndim != 2 or not np.isfinite(raw).all():
            raise ProviderResponseError(f"{self.name}: vectors are not a finite matrix")
        if self.dim is not None and raw.shape[1] != self.dim:
            raise ProviderResponseError(
                f"{self.name}: got vectors of length {raw.shape[1]}, but this model's are "
                f"{self.dim} long (cached); did the server switch models?"
            )
        if (np.linalg.norm(raw, axis=1) == 0).any():
            raise ProviderResponseError(f"{self.name}: the server returned an all-zero vector")
        self.dim = raw.shape[1]
        matrix = l2_normalize(raw)
        new = {key: matrix[i] for i, (key, _) in enumerate(batch)}
        if self.cache is not None and self.cache_mode in ("readwrite", "refresh"):
            try:
                self.cache.put_many(new, self.provider.name, self.model)
            except CacheError:
                logger.exception("%s: could not write embeddings to cache", self.name)
        return new
