"""`ragrt baseline` / `ragrt corpus` end to end on MockLLM + hash embeddings."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from ragrt.cli import main
from ragrt.config import AppConfig
from ragrt.data import build_velmora
from ragrt.data.select import stratified
from ragrt.data.types import QTYPES
from ragrt.llm.types import ChatRequest
from ragrt.results import read_jsonl

MakeConfig = Callable[..., AppConfig]


def _isolated(tmp_path: Path) -> list[str]:
    return [
        "--config", "configs/mock.yaml",
        "--set", f"project.results_dir={(tmp_path / 'results').as_posix()}",
        "--set", f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        "--set", f"llm.cache.embeddings_path={(tmp_path / 'e.sqlite').as_posix()}",
        "--set", f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
    ]  # fmt: skip


def test_stratified_covers_every_type() -> None:
    qa = build_velmora().qa
    picked = stratified(qa, 10)
    assert len(picked) == 10 and {q.qtype for q in picked} == set(QTYPES)
    assert stratified(qa, 12)[:10] == picked  # larger limit contains the smaller one
    assert stratified(qa, None) == list(qa)
    assert stratified(qa, 10_000) == list(qa)


def test_baseline_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["baseline", *_isolated(tmp_path), "--set", "baseline.limit=8", "--run-id", "t1"]
    assert main(args) == 0
    run = tmp_path / "results" / "baseline" / "t1"
    for name in ("records.jsonl", "summary.json", "report.md", "manifest.json"):
        assert (run / name).is_file(), name
    rows = read_jsonl(run / "records.jsonl")
    assert len(rows) == 8
    assert {"qa_id", "qtype", "answer", "verdict", "retrieved", "metrics", "retrieval"} <= set(
        rows[0]
    )
    summary = json.loads((run / "summary.json").read_text("utf-8"))
    assert set(summary["retrieval"]) == {"bm25", "dense", "hybrid"}
    assert summary["accuracy"]["overall"]["n"] == 8
    assert summary["setup"]["embedder"] == "hash-512"
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    assert manifest["corpus_hash"] == summary["setup"]["corpus_hash"]
    assert "# Baseline RAG" in (run / "report.md").read_text("utf-8")
    out = capsys.readouterr().out
    assert "results:" in out and '"accuracy"' in out
    # Same run id again: refuse to overwrite.
    assert main(args) == 2


def test_baseline_without_metrics_makes_fewer_calls(tmp_path: Path) -> None:
    base = ["baseline", *_isolated(tmp_path), "--set", "baseline.limit=5"]
    assert main([*base, "--set", "baseline.metrics=false", "--run-id", "lean"]) == 0
    summary = json.loads(
        (tmp_path / "results" / "baseline" / "lean" / "summary.json").read_text("utf-8")
    )
    assert summary["ragas"]["faithfulness"]["n"] == 0


def test_bad_config_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["baseline", *_isolated(tmp_path), "--set", "rag.chunking.size=0"]) == 2
    assert "CONFIG ERROR" in capsys.readouterr().err


def test_unreachable_server_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Generator on a local llama.cpp port where nothing listens.
    args = [
        "baseline", *_isolated(tmp_path),
        "--set", "llm.roles.generator.provider=llamacpp_tiny",
        "--set", "providers.llamacpp_tiny.base_url=http://127.0.0.1:9/v1",
        "--set", "baseline.limit=1",
    ]  # fmt: skip
    assert main(args) == 1
    assert "FAILED" in capsys.readouterr().err


def test_corpus_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "velmora"
    assert main(["corpus", *_isolated(tmp_path), "--out", str(out)]) == 0
    assert (out / "documents.jsonl").is_file() and (out / "meta.json").is_file()
    assert "QA items" in capsys.readouterr().out


def test_baseline_scores_a_perfect_generator(make_config: MakeConfig, tmp_path: Path) -> None:
    """With a generator that quotes the gold answer, the rules mark everything correct."""
    from ragrt.baseline import run_baseline
    from ragrt.llm.client import LLMHub
    from ragrt.llm.providers.mock import MockProvider
    from ragrt.results import RunDir

    cfg = make_config("baseline.limit=10", "baseline.metrics=false")
    gold = {q.question: q for q in build_velmora().qa}

    def oracle(request: ChatRequest) -> str:
        question = request.messages[-1].content.rsplit("Question: ", 1)[-1]
        qa = gold.get(question)
        if qa is None:
            return "MOCK"
        return f"{qa.answer} [1]" if qa.answerable else "I don't know."

    hub = LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, oracle))
    with hub:
        summary = run_baseline(cfg, hub, RunDir.create(cfg, "baseline", run_id="oracle"))
    assert summary["accuracy"]["overall"]["rate"] == 1.0
    assert summary["accuracy"]["methods"] == {"rule": 10}
