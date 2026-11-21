"""Persistent record of every paid call: what it cost, when, for which run.

The ledger is how the lifetime cap (``llm.budget.max_usd_total``) survives
across runs and processes: each paid call adds a row, and a new run starts
from the sum of all earlier rows. It is a plain SQLite file, so it can be
inspected with any SQLite tool (``SELECT SUM(usd) FROM spend``).
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from ragrt.llm.cache import BUSY_TIMEOUT_S
from ragrt.llm.errors import CacheError
from ragrt.llm.types import Usage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spend (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                TEXT NOT NULL,
    run_id            TEXT NOT NULL,
    provider          TEXT NOT NULL,
    model             TEXT NOT NULL,
    role              TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    usd               REAL NOT NULL
)
"""


class SpendLedger:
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
            raise CacheError(f"cannot open spend ledger at {path}: {exc}") from exc

    def record(
        self, *, provider: str, model: str, role: str, usage: Usage, usd: float, run_id: str
    ) -> None:
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT INTO spend (ts, run_id, provider, model, role, prompt_tokens,"
                    " completion_tokens, usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        datetime.now(UTC).isoformat(timespec="seconds"),
                        run_id,
                        provider,
                        model,
                        role,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        float(usd),
                    ),
                )
                self._conn.commit()
        except sqlite3.Error as exc:
            raise CacheError(f"cannot write spend ledger {self.path}: {exc}") from exc

    def total_usd(self) -> float:
        with self._lock:
            (total,) = self._conn.execute("SELECT COALESCE(SUM(usd), 0) FROM spend").fetchone()
        return float(total)

    def by_model(self) -> dict[str, float]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT provider || '/' || model, SUM(usd) FROM spend GROUP BY 1 ORDER BY 1"
            ).fetchall()
        return {str(k): float(v) for k, v in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
