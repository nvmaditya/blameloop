"""`ragrt agree`: Cohen's kappa, item collection, and a run with two scripted judges."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ragrt.agree import collect_items, run_agree
from ragrt.cli import main
from ragrt.config import AppConfig, ProviderConfig
from ragrt.data import build_velmora, corpus_hash
from ragrt.errors import ConfigError
from ragrt.eval.stats import cohens_kappa
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.results import RunDir, write_jsonl

MakeConfig = Callable[..., AppConfig]
CORPUS = build_velmora()
QA = [q for q in CORPUS.qa if q.answerable][:6]


def test_cohens_kappa() -> None:
    assert cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohens_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    # 2x2 example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    assert cohens_kappa(["x", "x"], ["x", "x"]) == 1.0
    assert cohens_kappa([], []) is None
    with pytest.raises(ValueError):
        cohens_kappa(["a"], [])


def _runs(tmp_path: Path) -> tuple[Path, Path]:
    h = corpus_hash(CORPUS)
    base, atk = tmp_path / "base", tmp_path / "atk"
    for folder in (base, atk):
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({"corpus_hash": h}), encoding="utf-8")
    write_jsonl(
        base / "records.jsonl",
        [
            {
                "qa_id": QA[0].id,
                "answer": "two years",
                "verdict": {"label": "correct", "method": "judge"},
            },
            {
                "qa_id": QA[1].id,
                "answer": f"{QA[1].answer}",
                "verdict": {"label": "correct", "method": "rule"},
            },
            {
                "qa_id": QA[2].id,
                "answer": "maybe this",
                "verdict": {"label": "incorrect", "method": "fallback"},
            },
        ],
    )

    def row(
        seed: str, query: str, valid: bool, answer: str, method: str, reason: str
    ) -> dict[str, Any]:
        return {
            "seed_id": seed,
            "original_query": f"orig {seed}?",
            "candidate": {
                "id": f"{seed}.1",
                "query": query,
                "operator": "paraphrase",
                "meta": {"kind": "llm"},
            },
            "evaluation": {
                "valid": valid,
                "label": "incorrect",
                "details": {
                    "answer": answer,
                    "verdict": {"label": "incorrect", "method": method},
                    "validity_reason": reason,
                },
            },
        }

    write_jsonl(
        atk / "archive.jsonl",
        [
            row(QA[3].id, "rewrite one?", True, "an answer", "judge", "same thing"),
            row(QA[4].id, "rewrite two?", False, "", "judge", "asks about price"),
            row(
                QA[5].id,
                f"orig {QA[5].id}? also hi",
                True,
                "x",
                "rule",
                "original question kept verbatim",
            ),
            row(QA[3].id, "rewrite one?", True, "an answer", "judge", "same thing"),  # duplicate
        ],
    )
    return base, atk


def test_collect_items_keeps_only_judge_decisions(tmp_path: Path) -> None:
    base, atk = _runs(tmp_path)
    corr, val = collect_items(CORPUS, baseline=base, attack=atk)
    assert {(c.qa_id, c.stored_label) for c in corr} == {
        (QA[0].id, "correct"),
        (QA[2].id, "incorrect"),
        (QA[3].id, "incorrect"),
    }
    assert {(v.rewrite, v.stored_valid) for v in val} == {
        ("rewrite one?", True),
        ("rewrite two?", False),
    }
    with pytest.raises(ConfigError, match="corpus"):
        collect_items(build_velmora(seed=9), baseline=base, attack=None)


def _hub(
    make_config: MakeConfig,
    local: Callable[[ChatRequest], str],
    ref: Callable[[ChatRequest], str],
    *extra: str,
) -> LLMHub:
    cfg = make_config(
        "providers.mock2.kind=mock",
        "providers.mock2.cost_tier=local",
        "llm.roles.reference.provider=mock2",
        "llm.cache.mode=off",  # two hubs in one test answer the same prompts differently
        *extra,
    )

    def factory(name: str, c: ProviderConfig) -> MockProvider:
        return MockProvider(name, c, ref if name == "mock2" else local)

    return LLMHub(cfg, provider_factory=factory)


def _judge(label: str, valid: bool) -> Callable[[ChatRequest], str]:
    def respond(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "Rewritten text:" in text:
            return json.dumps({"same": valid, "reason": "r"})
        return json.dumps({"verdict": label, "reason": "r"})

    return respond


def test_run_agree_counts_and_flags(make_config: MakeConfig, tmp_path: Path) -> None:
    base, atk = _runs(tmp_path)
    extra = (f"agree.baseline_run={base.as_posix()}", f"agree.attack_run={atk.as_posix()}")
    # identical judges: perfect agreement
    with _hub(make_config, _judge("correct", True), _judge("correct", True), *extra) as hub:
        cfg = hub.config
        same = run_agree(cfg, hub, RunDir.create(cfg, "agree", run_id="same"))
    assert same["tasks"]["correctness"]["binary"]["agreement"]["rate"] == 1.0
    assert same["tasks"]["validity"]["agreement"]["rate"] == 1.0
    # opposite judges: zero agreement, flagged poor
    with _hub(make_config, _judge("correct", True), _judge("incorrect", False), *extra) as hub:
        cfg = hub.config
        run = RunDir.create(cfg, "agree", run_id="diff")
        diff = run_agree(cfg, hub, run)
    assert diff["poor"] is True
    assert diff["tasks"]["correctness"]["binary"]["agreement"]["k"] == 0
    assert diff["tasks"]["correctness"]["n"] == 3 and diff["tasks"]["validity"]["n"] == 2
    assert "# Judge agreement" in (run.path / "report.md").read_text("utf-8")


def test_agree_needs_a_reference_role(tmp_path: Path) -> None:
    base, _ = _runs(tmp_path)
    # The default config has no reference judge; configs/judge-agreement.yaml adds it.
    args = [
        "agree",
        "--set", f"project.results_dir={(tmp_path / 'r').as_posix()}",
        "--set", f"agree.baseline_run={base.as_posix()}",
    ]  # fmt: skip
    assert main(args) == 2


def test_agree_with_nothing_to_judge_is_not_ok(make_config: MakeConfig, tmp_path: Path) -> None:
    h = corpus_hash(CORPUS)
    base = tmp_path / "empty"
    base.mkdir()
    (base / "manifest.json").write_text(json.dumps({"corpus_hash": h}), encoding="utf-8")
    write_jsonl(base / "records.jsonl", [])
    extra = (f"agree.baseline_run={base.as_posix()}",)
    with _hub(make_config, _judge("correct", True), _judge("correct", True), *extra) as hub:
        cfg = hub.config
        summary = run_agree(cfg, hub, RunDir.create(cfg, "agree", run_id="empty"))
    assert summary["tasks"] == {} and summary["poor"] is True
