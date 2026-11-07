"""Run manifest: who/what/where produced a result. Saved next to every result file."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragrt import __version__
from ragrt.config import AppConfig


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def collect_run_info(config: AppConfig | None = None) -> dict[str, Any]:
    root = config.root if config is not None else Path.cwd()
    status = _git(root, "status", "--porcelain")
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "ragrt_version": __version__,
        "python": platform.python_version(),
        "implementation": sys.implementation.name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }
    if config is not None:
        info["config_hash"] = config.config_hash()
        info["seed"] = config.project.seed
    return info
