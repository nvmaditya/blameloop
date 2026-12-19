"""On-disk response cache (SQLite) so re-running an experiment costs nothing.

Key = SHA-256 of (schema version, provider name, model, messages, sampling
params, seed, response_format, cache_salt, and a resample salt when one is
set). Anything that can change the output is in the key; anything that cannot
(timeouts, base_url) is not. A resample salt (``LLMClient.resampled``) is the
one deliberate exception: it changes only the key, to draw a fresh reply to
an identical request.
Model weights are identified by the server alias, which by convention names
the quantisation (e.g. ``llama-3.2-3b-instruct-q4_k_m``): change the alias
when you change the GGUF file.

SQLite is in the standard library, works the same on Windows and macOS, is a
single file you can copy between machines, and handles concurrent readers.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from ragrt.llm.errors import CacheError
from ragrt.llm.types import ChatRequest, ChatResponse

CACHE_SCHEMA_VERSION = 1
BUSY_TIMEOUT_S = 30.0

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
    # ensure_ascii: any string (even a lone UTF-16 surrogate from a truncated
    # emoji) becomes plain ASCII JSON, so hashing and SQLite never choke on it.
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def cache_key(provider: str, request: ChatRequest) -> str:
    identity = {"v": CACHE_SCHEMA_VERSION, "provider": provider, **request.cache_identity()}
    return hashlib.sha256(_canonical(identity).encode("ascii")).hexdigest()


class ResponseCache:
    """Thread-safe key -> ChatResponse store backed by one SQLite file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_S, check_same_thread=False)
            with self._lock:
                self._enable_wal()
                self._conn.execute(_SCHEMA)
                self._conn.commit()
        except (OSError, sqlite3.Error) as exc:
            raise CacheError(f"cannot open response cache at {path}: {exc}") from exc
        self.hits = 0
        self.misses = 0
        self.writes = 0
        # Single flight: with llm.workers > 1, identical requests can be in
        # flight at once. The first caller makes the call; the others wait for
        # its answer instead of calling (and paying) again and getting a
        # different sample than the one the cache keeps.
        self._inflight: dict[str, threading.Event] = {}
        self._inflight_lock = threading.Lock()

    def claim(self, key: str) -> threading.Event | None:
        """None: the caller owns ``key`` and must ``release`` it after its call.
        An Event: another caller is fetching ``key``; wait on it, then read."""
        with self._inflight_lock:
            event = self._inflight.get(key)
            if event is None:
                self._inflight[key] = threading.Event()
            return event

    def release(self, key: str) -> None:
        with self._inflight_lock:
            event = self._inflight.pop(key, None)
        if event is not None:
            event.set()

    def _enable_wal(self) -> None:
        """WAL lets several experiment processes read while one writes.

        Switching a fresh file to WAL needs an exclusive lock and fails at once
        with "database is locked" (it ignores the busy timeout) when two
        processes create the cache together, so retry with backoff.
        """
        deadline = time.monotonic() + BUSY_TIMEOUT_S
        delay = 0.02
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                busy = "locked" in str(exc) or "busy" in str(exc)
                if not busy or time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.5)

    def get(self, key: str) -> ChatResponse | None:
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT response_json FROM responses WHERE key = ?", (key,)
                ).fetchone()
                if row is None:
                    self.misses += 1
                    return None
                self.hits += 1
        except sqlite3.Error as exc:
            raise CacheError(f"cannot read response cache {self.path}: {exc}") from exc
        return ChatResponse.from_dict(json.loads(row[0])).as_cached()

    def put(self, key: str, request: ChatRequest, response: ChatResponse) -> None:
        stored = response.to_dict() | {"cached": False}
        try:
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
        except sqlite3.Error as exc:
            raise CacheError(f"cannot write response cache {self.path}: {exc}") from exc

    def __len__(self) -> int:
        with self._lock:
            (count,) = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()
        return int(count)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
