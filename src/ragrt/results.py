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
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragrt.config import AppConfig, _portable
from ragrt.runinfo import collect_run_info

# One portable path segment: no separators, no drive letters ("C:x"), no
# trailing dot (Windows strips it), and not a reserved Windows device name.
_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_WINDOWS_DEVICES = re.compile(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?")
# Lone UTF-16 surrogates cannot be encoded as UTF-8. Written as backslash
# escapes they stay valid JSON (they only occur inside JSON strings).
ENCODING_ERRORS = "backslashreplace"


def safe_name(name: str, what: str = "name") -> str:
    """Return ``name`` if it is one safe path segment on every OS, else raise."""
    if not _SAFE_NAME.fullmatch(name) or name.endswith(".") or _WINDOWS_DEVICES.fullmatch(name):
        raise ValueError(
            f"{what} must be a plain folder or file name (letters, digits, '.', '_', '-'), "
            f"got {name!r}"
        )
    return name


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
    with path.open("w", encoding="utf-8", errors=ENCODING_ERRORS, newline="\n") as fh:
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
        parent = cfg.resolve_path(cfg.project.results_dir) / safe_name(command, "command")
        if run_id is not None:
            path = parent / safe_name(run_id, "run id")
            path.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
            return cls(path, run_id)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        base = f"{stamp}-{cfg.config_hash()}"
        parent.mkdir(parents=True, exist_ok=True)
        for n in range(1, 1000):  # two runs in the same second get -2, -3, ...
            candidate = base if n == 1 else f"{base}-{n}"
            try:
                (parent / candidate).mkdir(exist_ok=False)
            except FileExistsError:
                continue
            return cls(parent / candidate, candidate)
        raise FileExistsError(f"too many runs named {base}-* in {parent}")

    def write_records(self, rows: Iterable[Mapping[str, Any]], name: str = "records.jsonl") -> int:
        return write_jsonl(self.path / safe_name(name, "file name"), rows)

    def write_json(self, name: str, obj: Any) -> Path:
        return self.write_text(name, dumps(obj, indent=2) + "\n")

    def write_text(self, name: str, text: str) -> Path:
        out = self.path / safe_name(name, "file name")
        out.write_text(text, encoding="utf-8", errors=ENCODING_ERRORS, newline="\n")
        return out

    def write_manifest(self, cfg: AppConfig, extra: Mapping[str, Any] | None = None) -> Path:
        manifest = {
            **(extra or {}),
            "run_id": self.run_id,
            **collect_run_info(cfg),
            "config": _portable(cfg.model_dump(mode="python")),
            # A role's `seed: null` disables seeding, while an unset seed inherits
            # llm.defaults.seed; the dump shows both as null, so record which is which.
            "explicit_role_seeds": sorted(
                name for name, role in cfg.llm.roles.items() if "seed" in role.model_fields_set
            ),
        }
        return self.write_json("manifest.json", manifest)


def config_from_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The config mapping of a run, ready to load again with the same effect.

    The manifest's ``config`` is a full dump. A role seed shown as null is restored
    as unset (inherit ``llm.defaults.seed``) unless the role set it explicitly;
    manifests written before ``explicit_role_seeds`` existed had no explicit null
    seeds in any shipped config.
    """
    cfg: dict[str, Any] = json.loads(json.dumps(manifest["config"]))
    explicit = set(manifest.get("explicit_role_seeds") or ())
    for name, role in (cfg.get("llm", {}).get("roles") or {}).items():
        if isinstance(role, dict) and role.get("seed") is None and name not in explicit:
            role.pop("seed", None)
    return cfg
