"""`ragrt attack` end to end, plus seed selection and the summary."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from ragrt.attack import run_attack, summarize_attack
from ragrt.cli import main
from ragrt.config import AppConfig
from ragrt.data import build_velmora
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.text import normalize
from ragrt.results import RunDir, read_jsonl

MakeConfig = Callable[..., AppConfig]
GOLD = {q.question: q for q in build_velmora().qa}


def _isolated(tmp_path: Path) -> list[str]:
    return [
        "--config", "configs/mock.yaml",
        "--set", f"project.results_dir={(tmp_path / 'results').as_posix()}",
        "--set", f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        "--set", f"llm.cache.embeddings_path={(tmp_path / 'e.sqlite').as_posix()}",
        "--set", f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
    ]  # fmt: skip


def test_attack_cli_end_to_end(tmp_path: Path) -> None:
    args = ["attack", *_isolated(tmp_path), "--set", "attack.n_seeds=2", "--set",
            "attack.budget=3", "--run-id", "a1"]  # fmt: skip
    assert main(args) == 0
    run = tmp_path / "results" / "attack" / "a1"
    for name in ("records.jsonl", "archive.jsonl", "seeds.jsonl", "summary.json", "report.md"):
        assert (run / name).is_file(), name
    summary = json.loads((run / "summary.json").read_text("utf-8"))
    assert summary["setup"]["n_seeds_requested"] == 2
    # MockLLM never answers correctly, so no seed qualifies: a recorded shortfall, not a crash.
    assert summary["setup"]["n_seeds"] == 0
    assert set(summary["strategies"]) == {"random", "greedy", "beam"}


def _oracle_hub(make_config: MakeConfig, breaks_on: str | None, *overrides: str) -> LLMHub:
    """Generator answers correctly unless the query contains `breaks_on`."""

    def responder(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "Rewritten text:" in text:
            return '{"same": true, "reason": "same"}'
        if "Context passages" in text and "Question: " in text:
            question = text.rsplit("Question: ", 1)[-1]
            if breaks_on is not None and breaks_on in question:
                return "It is definitely 999 units [1]."
            words = set(normalize(question).split())
            qa = max(GOLD.values(), key=lambda q: len(words & set(normalize(q.question).split())))
            return f"{qa.answer} [1]"
        if "Original question:" in text:  # attacker: append a marker word
            original = text.split("Original question: ", 1)[1].split("\n", 1)[0]
            return json.dumps({"question": f"{original} zzbreak"})
        return '{"verdict": "incorrect", "reason": "different"}'

    cfg = make_config(*overrides)
    return LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, responder))


def test_robust_system_has_zero_asr(make_config: MakeConfig) -> None:
    overrides = ("attack.n_seeds=3", "attack.budget=4", "attack.operators=[typo, case_noise]")
    with _oracle_hub(make_config, None, *overrides) as hub:
        cfg = hub.config
        summary = run_attack(cfg, hub, RunDir.create(cfg, "attack", run_id="robust"))
    assert summary["setup"]["n_seeds"] == 3
    for strategy in ("random", "greedy", "beam"):
        assert summary["strategies"][strategy]["asr"]["rate"] == 0.0


def test_brittle_system_is_broken_by_llm_operator(make_config: MakeConfig) -> None:
    overrides = ("attack.n_seeds=2", "attack.budget=3", "attack.operators=[paraphrase]")
    with _oracle_hub(make_config, "zzbreak", *overrides) as hub:
        cfg = hub.config
        run = RunDir.create(cfg, "attack", run_id="brittle")
        summary = run_attack(cfg, hub, run)
    for strategy in ("random", "greedy", "beam"):
        assert summary["strategies"][strategy]["asr"]["rate"] == 1.0
        assert summary["strategies"][strategy]["evals_to_success_mean"] == 1.0
    assert summary["operators"]["paraphrase"]["success"]["rate"] == 1.0
    archive = read_jsonl(run.path / "archive.jsonl")
    assert archive[0]["candidate"]["operator"] == "root"
    assert any(r["evaluation"]["label"] == "incorrect" for r in archive)
    assert "# Query attack loop" in (run.path / "report.md").read_text("utf-8")


def test_summarize_counts_invalid_rewrites() -> None:
    records = [{"strategy": "greedy", "success": False, "best_label": "correct", "qtype": "single",
                "first_success_at": None, "evaluations": 0, "seed_id": "q", "question": "?",
                "best_query": "?", "best_operator_path": []}]  # fmt: skip
    ok = {"valid": True, "success": False, "label": "correct"}
    bad = {"valid": False, "success": False, "label": "invalid"}
    archive = [
        {"candidate": {"operator": "root"}, "evaluation": ok},
        {"candidate": {"operator": "paraphrase"}, "evaluation": bad},
    ]
    out = summarize_attack(records, archive, ["greedy"])
    assert out["operators"]["paraphrase"]["validity_rate"] == 0.0
    assert out["strategies"]["greedy"]["asr"]["n"] == 1


def test_select_seeds_can_cap_the_scan(make_config: MakeConfig) -> None:
    from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder, build_pipeline
    from ragrt.seeds import select_seeds

    cfg = make_config()
    with LLMHub(cfg) as hub:  # MockLLM never answers correctly
        corpus = build_corpus(cfg)
        chunks = build_chunks(cfg, corpus)
        pipe = build_pipeline(cfg, hub, IndexSet(cfg, chunks, build_embedder(cfg, hub)).get())
        seeds, log = select_seeds(pipe, hub.client("judge"), corpus, 3, ["single"], max_tries=5)
    assert seeds == [] and len(log) == 5
