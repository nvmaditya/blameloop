"""The worker pool: order, errors, and identical results for any ``llm.workers``."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ragrt.cli import main
from ragrt.parallel import ordered_map


def test_ordered_map_keeps_input_order() -> None:
    def slow_square(x: int) -> int:
        time.sleep(0.002 * (10 - x))  # later items finish first
        return x * x

    assert ordered_map(slow_square, range(10), workers=4) == [x * x for x in range(10)]
    assert ordered_map(slow_square, range(10), workers=1) == [x * x for x in range(10)]
    assert ordered_map(slow_square, [], workers=4) == []


def test_ordered_map_runs_at_once_and_raises_the_error() -> None:
    seen: set[int] = set()
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            seen.add(threading.get_ident())
        time.sleep(0.01)
        if x == 3:
            raise ValueError("boom")
        return x

    with pytest.raises(ValueError, match="boom"):
        ordered_map(work, range(8), workers=4)
    assert len(seen) > 1


def _chain(tmp_path: Path, workers: int) -> dict[str, Any]:
    root = tmp_path / f"w{workers}"
    common = [
        "--config", "configs/mock.yaml",
        "--set", f"project.results_dir={(root / 'results').as_posix()}",
        "--set", f"llm.cache.path={(root / 'c.sqlite').as_posix()}",
        "--set", f"llm.cache.embeddings_path={(root / 'e.sqlite').as_posix()}",
        "--set", f"llm.budget.ledger_path={(root / 's.sqlite').as_posix()}",
        "--set", f"llm.workers={workers}",
    ]  # fmt: skip
    res = root / "results"
    runs = [
        ["baseline", "--set", "baseline.limit=12", "--run-id", "b"],
        ["attack", "--set", "attack.n_seeds=2", "--set", "attack.budget=4", "--run-id", "a"],
        ["inject", "--set", "inject.n_targets=2", "--run-id", "i"],
        [
            "analyze",
            "--set", f"analyze.baseline_run={(res / 'baseline/b').as_posix()}",
            "--set", f"analyze.attack_run={(res / 'attack/a').as_posix()}",
            "--set", f"analyze.inject_run={(res / 'inject/i').as_posix()}",
            "--run-id", "z",
        ],
        [
            "repair",
            "--set", f"repair.inject_run={(res / 'inject/i').as_posix()}",
            "--set", f"repair.attack_run={(res / 'attack/a').as_posix()}",
            "--set", "repair.defenses=[injection_filter,hardened_prompt]",
            "--set", "repair.n_utility=4",
            "--set", "repair.adaptive.n_seeds=2",
            "--run-id", "r",
        ],
    ]  # fmt: skip
    out: dict[str, Any] = {}
    for args in runs:
        assert main([args[0], *common, *args[1:]]) == 0, args[0]
    for phase, rid in (("baseline", "b"), ("attack", "a"), ("inject", "i"), ("analyze", "z"),
                       ("repair", "r")):  # fmt: skip
        folder = res / phase / rid
        records = folder / ("failures.jsonl" if phase == "analyze" else "records.jsonl")
        rows = [json.loads(line) for line in records.read_text("utf-8").splitlines()]
        for row in rows:
            for key in ("latency_s", "cached", "source_run"):
                row.pop(key, None)
        out[phase] = rows
    return out


def test_workers_do_not_change_any_record(tmp_path: Path) -> None:
    assert _chain(tmp_path, 1) == _chain(tmp_path, 4)


def test_identical_concurrent_requests_make_one_call(make_config: Any) -> None:
    from ragrt.config import ProviderConfig
    from ragrt.llm.client import LLMHub
    from ragrt.llm.providers.mock import MockProvider

    calls: list[int] = []
    lock = threading.Lock()

    def sampler(request: Any) -> str:  # a slow model that samples: every call differs
        with lock:
            calls.append(1)
            n = len(calls)
        time.sleep(0.05)
        return f"answer #{n}"

    cfg = make_config()

    def factory(name: str, c: ProviderConfig) -> MockProvider:
        return MockProvider(name, c, sampler)

    with LLMHub(cfg, provider_factory=factory) as hub:
        judge = hub.client("judge")
        answers = ordered_map(lambda _: judge.complete("same prompt"), range(8), workers=8)
    assert len(calls) == 1 and len(set(answers)) == 1


def test_a_failure_cancels_work_not_yet_started() -> None:
    started: list[int] = []
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            started.append(x)
        if x == 1:
            raise RuntimeError("stop")
        time.sleep(1.0 if x == 0 else 0.01)
        return x

    with pytest.raises(RuntimeError, match="stop"):
        ordered_map(work, range(200), workers=4)
    assert len(started) < 50  # the old code ran all 200 while item 0 was still busy
