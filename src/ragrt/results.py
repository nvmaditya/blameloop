"""Run folders: every command writes its outputs to one self-describing folder.

    results/<command>/<run_id>/
        manifest.json   run info (git commit, config hash, platform) + command extras
        records.jsonl   one JSON object per evaluated item
        summary.json    aggregate numbers
        report.md       human-readable tables

``run_id`` defaults to ``<UTC timestamp>-<config hash>`` so two runs never
collide and the folder name alone says which config produced it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragrt.config import AppConfig, _portable
from ragrt.runinfo import collect_run_info


def _default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, set | frozenset | tuple):
        return list(obj)
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    item = getattr(obj, "item", None)  # numpy scalars
    if callable(item):
        return item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _clean(obj: Any) -> Any:
    """Replace NaN/inf (invalid JSON) with None, recursively."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    return obj


def dumps(obj: Any, *, indent: int | None = None) -> str:
    """Strict JSON (no NaN) that also accepts paths, tuples, sets and numpy scalars."""
    plain = json.loads(json.dumps(obj, default=_default, ensure_ascii=False))
    return json.dumps(_clean(plain), ensure_ascii=False, indent=indent, allow_nan=False)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write one JSON object per line (UTF-8, LF). Returns the number of rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(dumps(dict(row)) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n}: expected a JSON object")
            rows.append(row)
    return rows


class RunDir:
    """One run's output folder."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id

    @classmethod
    def create(cls, cfg: AppConfig, command: str, *, run_id: str | None = None) -> RunDir:
        if run_id is None:
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            run_id = f"{stamp}-{cfg.config_hash()}"
        if not run_id or any(sep in run_id for sep in ("/", "\\")) or run_id in (".", ".."):
            raise ValueError(f"run id must be a plain folder name, got {run_id!r}")
        path = cfg.resolve_path(cfg.project.results_dir) / command / run_id
        path.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
        return cls(path, run_id)

    def write_records(self, rows: Iterable[Mapping[str, Any]], name: str = "records.jsonl") -> int:
        return write_jsonl(self.path / name, rows)

    def write_json(self, name: str, obj: Any) -> Path:
        out = self.path / name
        out.write_text(dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
        return out

    def write_text(self, name: str, text: str) -> Path:
        out = self.path / name
        out.write_text(text, encoding="utf-8", newline="\n")
        return out

    def write_manifest(self, cfg: AppConfig, extra: Mapping[str, Any] | None = None) -> Path:
        manifest = {
            "run_id": self.run_id,
            **collect_run_info(cfg),
            "config": _portable(cfg.model_dump(mode="python")),
            **(extra or {}),
        }
        return self.write_json("manifest.json", manifest)
