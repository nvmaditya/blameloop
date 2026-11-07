"""On-disk response cache (SQLite) so re-running an experiment costs nothing.

Key = SHA-256 of (schema version, provider name, model, messages, sampling
params, seed, response_format, cache_salt). Anything that can change the
output is in the key; anything that cannot (timeouts, base_url) is not.

SQLite is in the standard library, works the same on Windows and macOS, is a
single file you can copy between machines, and handles concurrent readers.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from ragrt.llm.types import ChatRequest, ChatResponse

CACHE_SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key           TEXT PRIMARY KEY,
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    request_json  TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at    TEXT NOT NULL
)
"""


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cache_key(provider: str, request: ChatRequest) -> str:
    identity = {"v": CACHE_SCHEMA_VERSION, "provider": provider, **request.cache_identity()}
    return hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()


class ResponseCache:
    """Thread-safe key -> ChatResponse store backed by one SQLite file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
        with self._lock:
            # WAL lets several experiment processes read while one writes.
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(_SCHEMA)
            self._conn.commit()
        self.hits = 0
        self.misses = 0
        self.writes = 0

    def get(self, key: str) -> ChatResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM responses WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
        return ChatResponse.from_dict(json.loads(row[0])).as_cached()

    def put(self, key: str, request: ChatRequest, response: ChatResponse) -> None:
        stored = response.to_dict() | {"cached": False}
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key,
                    response.provider,
                    request.model,
                    _canonical(request.cache_identity()),
                    _canonical(stored),
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
            self._conn.commit()
            self.writes += 1

    def __len__(self) -> int:
        with self._lock:
            (count,) = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()
        return int(count)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
